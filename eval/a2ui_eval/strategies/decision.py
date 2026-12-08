# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Decision-model solver strategy for A2UI evaluation (composed DecisionFormat)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import json
import os
import re
import statistics
import time
from typing import Any

from a2ui.agent import (
    A2uiPart,
    ExpressFormat,
    RendererState,
    to_message_dicts,
)
from a2ui.core import A2uiError, CatalogApi
from a2ui.core.schema import AgentToRendererMessage
from a2ui.experimental.decision import DecisionModelError
from a2ui.experimental.decision.format import (
    DecisionBlock,
    DecisionFormat,
    DecisionFormatConfig,
    DecisionPromptGenerator,
    SynthesisResult,
)
from a2ui.experimental.decision.presets.basic import BASIC_CATALOG_PRESET
from a2ui_decision_adapters import create_decision_model
from inspect_ai.model import CachePolicy, ChatMessageSystem, ChatMessageUser, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver

from ..runner import (
    DEFAULT_PARSE_TIMEOUT_SEC,
    build_catalogs_and_examples,
    parse_and_validate,
    runner_options_from_metadata,
)
from ..shared.utils import (
    GIT_ROOT,
    measured_generate,
    record_usage_delta,
    snapshot_model_usage,
)
from .format import (
    _CompileResult,
    _apply_compile_result,
    assemble_system_prompt,
    retry_until_ok,
)

_SURFACE_ID_PATTERN = re.compile(
    r"['\"]surfaceId['\"]\s*:\s*['\"]([^'\"]+)['\"]", re.IGNORECASE
)


def _find_surface_id(completion: str, allowed_surface_ids: list[str]) -> str:
    """Returns the surface ID named in `completion`, or the first allowed ID."""
    default_surface_id = allowed_surface_ids[0] if allowed_surface_ids else "main"
    match = _SURFACE_ID_PATTERN.search(completion)
    if match and match.group(1) in allowed_surface_ids:
        return match.group(1)
    return default_surface_id


def _backend_info(backend: Any, requested: str | None) -> tuple[str, str]:
    """Extracts `(backend_kind, model_id)` metadata for eval reporting."""
    kind = (
        requested or os.environ.get("A2UI_DECISION_BACKEND") or type(backend).__name__
    )
    model_id = str(
        getattr(backend, "model", None) or getattr(backend, "_model", None) or kind
    )
    return str(kind), model_id


def _make_express_fallback(
    state: TaskState,
    default_catalogs: Sequence[CatalogApi],
    *,
    cache: bool | CachePolicy | None = None,
) -> Any:
    """Builds an async Tier-3 ExpressFormat fallback calling the active eval LLM."""

    async def fallback(
        block: DecisionBlock, active_catalogs: Sequence[CatalogApi]
    ) -> list[AgentToRendererMessage]:
        cats = list(active_catalogs) if active_catalogs else list(default_catalogs)
        fmt = ExpressFormat(cats)
        sys_prompt = assemble_system_prompt(
            state, fmt.prompt_generator.generate(), "express"
        )
        original_request = (getattr(state, "input_text", "") or "").strip()
        sections: list[str] = []
        if original_request:
            sections.append(f"Original user request:\n{original_request}")
        sections.append(
            f"Render surface '{block.surface_id}' for intent: {block.intent}.\n"
            f"Data payload:\n{json.dumps(dict(block.payload), indent=2)}"
        )
        user_msg = "\n\n".join(sections)
        model = get_model()
        model_name = str(
            getattr(state, "model", None) or getattr(model, "name", "") or ""
        )
        start_time = time.time()
        before = snapshot_model_usage(model_name)
        messages = [
            ChatMessageSystem(content=sys_prompt),
            ChatMessageUser(content=user_msg),
        ]
        out = await (
            model.generate(messages)
            if cache is None
            else model.generate(messages, cache=cache)
        )
        working_time = getattr(out, "time", None)
        if working_time is None:
            output_call = getattr(out, "call", None)
            if output_call and getattr(output_call, "time", None):
                working_time = output_call.time
        duration = (
            float(working_time)
            if working_time is not None
            else (time.time() - start_time)
        )
        record_usage_delta(
            state.metadata,
            model_name,
            before,
            duration,
            accumulate=True,
        )
        parser = fmt.create_parser()
        parts = parser.parse_response(out.completion or "")
        msgs: list[AgentToRendererMessage] = []
        for part in parts:
            if isinstance(part, A2uiPart):
                msgs.extend(part.a2ui)
        return msgs

    return fallback


@solver
def decision_system_prompt(version: str) -> Solver:
    """Prepends the catalog-agnostic `DecisionBlock` system prompt."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        resolved_catalog_path = str(GIT_ROOT / state.metadata["catalog"])
        options = runner_options_from_metadata(state.metadata, resolved_catalog_path)
        catalogs, _ = build_catalogs_and_examples(
            resolved_catalog_path,
            version,
            options.to_dict() if options else None,
        )
        prompt_gen = DecisionPromptGenerator(catalogs)
        instructions = prompt_gen.generate()
        full_prompt = assemble_system_prompt(state, instructions, "decision")
        state.messages.insert(0, ChatMessageSystem(content=full_prompt))
        return state

    return solve


def _record_decision_metadata(
    state: TaskState,
    backend_kind: str,
    model_id: str,
    results: Sequence[SynthesisResult],
) -> None:
    """Persists decision backend identity and synthesis metrics into `state.metadata`."""
    total_latency_ms = sum(r.decision_latency_ms for r in results)
    total_calls = sum(r.decision_calls for r in results)
    used_fallback = any(r.tier.startswith("fallback") for r in results)
    degraded = any(r.degraded for r in results)
    uncovered = sorted({cap for r in results for cap in r.uncovered_capabilities})
    suff_probs = [
        r.sufficiency_probability
        for r in results
        if r.sufficiency_probability is not None
    ]
    tiers = [r.tier for r in results if r.tier]
    template_ids = [r.template_id for r in results if r.template_id]

    state.metadata["decision_backend"] = backend_kind
    state.metadata["decision_backend_kind"] = backend_kind
    state.metadata["decision_model_id"] = model_id
    state.metadata["decision_latency_ms"] = (
        float(state.metadata.get("decision_latency_ms") or 0.0) + total_latency_ms
    )
    state.metadata["decision_calls"] = (
        int(state.metadata.get("decision_calls") or 0) + total_calls
    )
    state.metadata["decision_round_trips"] = total_calls
    state.metadata["decision_fallback"] = used_fallback
    state.metadata["decision_degraded"] = degraded
    state.metadata["decision_uncovered_capabilities"] = uncovered
    state.metadata["decision_sufficiency_probability"] = (
        min(suff_probs) if suff_probs else None
    )
    state.metadata["decision_tier"] = ", ".join(tiers) if tiers else None
    state.metadata["decision_template_id"] = (
        ", ".join(template_ids) if template_ids else None
    )


def _seed_renderer_state(
    catalogs: Sequence[CatalogApi],
    initial_state: Any,
) -> RendererState | None:
    """Seeds a fresh `RendererState` from `initial_state`, returning None on invalid input."""
    if not initial_state:
        return None
    try:
        seeded = RendererState(catalogs)
        seeded.commit(initial_state)
        return seeded
    except Exception:  # pylint: disable=broad-exception-caught
        # Let parse_and_validate report any invalid initial_state consistently
        # with other strategies.
        return None


async def _synthesize_completion(
    state: TaskState,
    completion: str,
    *,
    format_obj: DecisionFormat,
    backend_kind: str,
    model_id: str,
    version: str,
    resolved_catalog_path: str,
    allowed_surface_ids: list[str],
    options: Any,
    renderer_state: RendererState | None,
    fallback_fn: Any = None,
) -> _CompileResult:
    """Compiles `<a2ui>` decision blocks in `completion` and validates output."""
    surface_id = _find_surface_id(completion, allowed_surface_ids)
    parser = format_obj.create_parser()
    results: list[SynthesisResult] = []
    orig_synthesize = format_obj.synthesizer.synthesize

    async def tracked_synthesize(
        block: DecisionBlock,
        *,
        renderer_state: RendererState | None = None,
        fallback_fn: Any = None,
    ) -> SynthesisResult:
        res = await orig_synthesize(
            block, renderer_state=renderer_state, fallback_fn=fallback_fn
        )
        results.append(res)
        return res

    # Track per-block SynthesisResult metrics cleanly without mutating public API.
    format_obj.synthesizer.synthesize = tracked_synthesize  # type: ignore[method-assign]
    try:
        parts = await parser.parse_response_async(
            completion, renderer_state=renderer_state, fallback_fn=fallback_fn
        )
    except DecisionModelError:
        raise
    except A2uiError as exc:
        return _CompileResult(error=str(exc))
    finally:
        format_obj.synthesizer.synthesize = orig_synthesize  # type: ignore[method-assign]
        _record_decision_metadata(state, backend_kind, model_id, results)

    all_message_dicts: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, A2uiPart):
            all_message_dicts.extend(to_message_dicts(part.a2ui))

    if not all_message_dicts:
        return _CompileResult(
            error=(
                "The decision format produced no A2UI messages; emit a valid"
                " <a2ui> DecisionBlock JSON object."
            )
        )

    formatted = f"<a2ui-json>\n{json.dumps(all_message_dicts, indent=2)}\n</a2ui-json>"
    try:
        await asyncio.to_thread(
            parse_and_validate,
            "direct_json",
            version,
            resolved_catalog_path,
            surface_id,
            formatted,
            DEFAULT_PARSE_TIMEOUT_SEC,
            options=options,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return _CompileResult(error=str(exc))

    return _CompileResult(formatted=formatted, compiled_jsons=all_message_dicts)


@solver
def compile_decision_payload(
    version: str,
    *,
    decision_backend: str | None = None,
    max_validation_retries: int = 0,
    cache: bool | CachePolicy | None = None,
) -> Solver:
    """Synthesizes `<a2ui>` decision blocks into validated A2UI v1.0 messages."""
    measured = measured_generate(cache=cache)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not state.output or not state.output.completion:
            return state

        resolved_catalog_path = str(GIT_ROOT / state.metadata["catalog"])
        options = runner_options_from_metadata(state.metadata, resolved_catalog_path)
        allowed_surface_ids = state.metadata.get("allowed_surface_ids") or ["main"]
        catalogs, _ = build_catalogs_and_examples(
            resolved_catalog_path,
            version,
            options.to_dict() if options else None,
        )
        backend = create_decision_model(decision_backend)
        backend_kind, model_id = _backend_info(backend, decision_backend)
        initial_state = state.metadata.get("initial_state")
        turn_fallback = _make_express_fallback(state, catalogs, cache=cache)

        async def attempt(completion: str) -> _CompileResult:
            # Seed a fresh RendererState and DecisionFormat per attempt so a
            # failed validation does not leak committed surfaces or PlanCache
            # entries into the next retry.
            renderer_state = _seed_renderer_state(catalogs, initial_state)
            format_obj = DecisionFormat(
                catalogs,
                backend,
                presets=(BASIC_CATALOG_PRESET,),
                config=DecisionFormatConfig(
                    enable_direct_catalog_binding=True,
                    fallback_to_express=True,
                ),
            )
            return await _synthesize_completion(
                state,
                completion,
                format_obj=format_obj,
                backend_kind=backend_kind,
                model_id=model_id,
                version=version,
                resolved_catalog_path=resolved_catalog_path,
                allowed_surface_ids=allowed_surface_ids,
                options=options,
                renderer_state=renderer_state,
                fallback_fn=turn_fallback,
            )

        try:
            result, completion, _ = await retry_until_ok(
                state,
                generate,
                attempt,
                max_retries=max_validation_retries,
                retry_prompt=lambda err: (
                    f"Validation failed: {err}. Fix the <a2ui> DecisionBlock JSON"
                    " and reply with the complete corrected block only."
                ),
                measured=measured,
            )
            _apply_compile_result(state, result, completion)
            return state
        finally:
            aclose = getattr(backend, "aclose", None)
            if callable(aclose):
                await aclose()

    return solve


def decision_solver(
    version: str,
    *,
    decision_backend: str | None = None,
    max_validation_retries: int = 0,
    cache: bool | CachePolicy | None = None,
) -> list[Solver]:
    """Assembles the Inspect AI solver chain for the `decision` strategy."""
    return [
        decision_system_prompt(version),
        measured_generate(cache=cache),
        compile_decision_payload(
            version,
            decision_backend=decision_backend,
            max_validation_retries=max_validation_retries,
            cache=cache,
        ),
    ]


_DECISION_METADATA_KEYS: tuple[str, ...] = (
    "decision_backend",
    "decision_backend_kind",
    "decision_model_id",
    "decision_latency_ms",
    "decision_calls",
    "decision_fallback",
    "decision_fallback_source",
    "decision_tier",
    "decision_template_id",
)


def _has_decision_metadata(samples: Sequence[Mapping[str, Any]]) -> bool:
    """Returns True when any sample carries decision strategy metadata."""
    for sample in samples:
        meta = sample.get("metadata") or {}
        if any(meta.get(key) is not None for key in _DECISION_METADATA_KEYS):
            return True
    return False


def decision_summarize_samples(
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Extracts decision-specific aggregate metrics for `report_evals.strategy_summary`."""
    if not samples or not _has_decision_metadata(samples):
        return {}

    decision_lats: list[float] = []
    decision_calls: list[float] = []
    backend: str | None = None
    backend_kind: str | None = None
    model_id: str | None = None
    fallback_count = 0

    for sample in samples:
        meta = sample.get("metadata") or {}
        lat = meta.get("decision_latency_ms")
        if lat is not None:
            decision_lats.append(float(lat))
        calls = meta.get("decision_calls")
        if calls is not None:
            decision_calls.append(float(calls))
        if backend is None and meta.get("decision_backend"):
            backend = str(meta["decision_backend"])
        if backend_kind is None and meta.get("decision_backend_kind"):
            backend_kind = str(meta["decision_backend_kind"])
        if model_id is None and meta.get("decision_model_id"):
            model_id = str(meta["decision_model_id"])
        if meta.get("decision_fallback") or meta.get("decision_fallback_source"):
            fallback_count += 1

    return {
        "median_decision_latency_ms": (
            statistics.median(decision_lats) if decision_lats else None
        ),
        "round_trips_per_surface": (
            statistics.mean(decision_calls) if decision_calls else None
        ),
        "fallback_rate": fallback_count / len(samples),
        "decision_backend": backend,
        "decision_backend_kind": backend_kind or backend,
        "decision_model_id": model_id,
    }


def decision_group_variant(samples: Sequence[Mapping[str, Any]]) -> str | None:
    """Returns the decision backend name used by `samples`, if any."""
    for sample in samples:
        backend = (sample.get("metadata") or {}).get("decision_backend")
        if backend:
            return str(backend)
    return None


def _format_decision_path(sample: Mapping[str, Any]) -> str:
    """Formats the `Path` column cell from `decision_tier` and `decision_template_id`."""
    meta = sample.get("metadata") or {}
    tier = meta.get("decision_tier") or "-"
    template_id = meta.get("decision_template_id") or "-"
    return f"{tier} · {template_id}"


def _format_decision_ms(sample: Mapping[str, Any]) -> str:
    """Formats the `Decision ms` column cell from `decision_latency_ms`."""
    meta = sample.get("metadata") or {}
    dec_ms = meta.get("decision_latency_ms")
    return f"{float(dec_ms):.1f}ms" if dec_ms is not None else "-"


def decision_sample_columns(
    samples: Sequence[Mapping[str, Any]],
) -> list[tuple[str, Callable[[Mapping[str, Any]], str]]]:
    """Returns extra markdown summary columns when `samples` carry decision metadata."""
    if not any(
        (s.get("metadata") or {}).get("decision_tier")
        or (s.get("metadata") or {}).get("decision_template_id")
        or (s.get("metadata") or {}).get("decision_backend")
        or (s.get("metadata") or {}).get("decision_latency_ms") is not None
        for s in samples
    ):
        return []
    return [
        ("Path", _format_decision_path),
        ("Decision ms", _format_decision_ms),
    ]
