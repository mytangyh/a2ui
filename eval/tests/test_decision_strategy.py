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

"""Unit tests for the composed `decision` eval strategy and compare_strategies CLI."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from a2ui_eval.runner import SUPPORTED_STRATEGIES, validate_strategy
from a2ui_eval.strategies import STRATEGY_OPTION_KEYS, get_solver
import tasks

BIN_DIR = Path(__file__).resolve().parents[1] / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import compare_strategies  # noqa: E402
import report_evals  # noqa: E402


def test_decision_strategy_registered_and_valid() -> None:
    assert "decision" in SUPPORTED_STRATEGIES
    assert "decision_backend" in STRATEGY_OPTION_KEYS
    validate_strategy("decision")
    solvers = get_solver("decision", "1.0", decision_backend="mock")
    assert len(solvers) == 3


def test_tasks_accept_decision_backend_on_v1_0_and_v0_9_1() -> None:
    t1 = tasks.a2ui_v1_0_eval(
        strategy="decision", dataset="decision_v1_0", decision_backend="mock"
    )
    assert t1 is not None
    t09 = tasks.a2ui_v0_9_1_eval(
        strategy="express", dataset="core_v0_9_1", decision_backend=None
    )
    assert t09 is not None


def test_report_evals_strategy_summary_and_compare_table() -> None:
    fake_log = {
        "samples": [
            {
                "scores": {
                    "a2ui_scorer": {"value": 1.0},
                    "measured_model_graded_qa": {"value": "C"},
                },
                "metadata": {
                    "decision_backend": "gemini",
                    "decision_backend_kind": "gemini",
                    "decision_model_id": "gemini-decision-1",
                    "decision_latency_ms": 220.0,
                    "decision_round_trips": 2,
                    "decision_fallback": False,
                },
                "model_usage": {
                    "google/gemini-3.6-flash": {
                        "input_tokens": 1700,
                        "output_tokens": 800,
                    }
                },
                "total_time": 8.5,
            }
        ]
    }
    summary = report_evals.strategy_summary(fake_log)
    assert summary["algorithmic_pass_rate"] == 1.0
    assert summary["combined_pass_rate"] == 1.0
    assert summary["fallback_rate"] == 0.0

    fallback_log = {
        "samples": [
            {"scores": {}, "metadata": {"decision_fallback": True}},
            {"scores": {}, "metadata": {"decision_fallback": False}},
        ]
    }
    assert report_evals.strategy_summary(fallback_log)["fallback_rate"] == 0.5
    table = compare_strategies.render_markdown_table(
        [
            {
                "version": "1.0",
                "strategy": "decision",
                "decision_backend": "gemini",
                "total_samples": 1,
                "algorithmic_pass_rate": 1.0,
                "judge_pass_rate": 1.0,
                "combined_pass_rate": 1.0,
                "median_input_tokens": 1700.0,
                "median_output_tokens": 800.0,
                "median_duration_seconds": 8.5,
                "median_decision_latency_ms": 220.0,
                "cached": False,
            }
        ]
    )
    assert "| `decision` | `1.0` | `gemini` |" in table


def test_decision_fallback_prefix_detection_and_degraded_metadata() -> None:
    fake_log = {
        "samples": [
            {
                "scores": {
                    "a2ui_scorer": {"value": 1.0},
                    "measured_model_graded_qa": {"value": "C"},
                },
                "metadata": {
                    "decision_backend": "gemini",
                    "decision_fallback": True,
                    "decision_degraded": False,
                    "decision_uncovered_capabilities": ["DateTimeInput"],
                    "decision_sufficiency_probability": 0.9,
                },
            },
            {
                "scores": {
                    "a2ui_scorer": {"value": 1.0},
                    "measured_model_graded_qa": {"value": "C"},
                },
                "metadata": {
                    "decision_backend": "gemini",
                    "decision_fallback": False,
                    "decision_degraded": True,
                    "decision_uncovered_capabilities": ["Modal"],
                    "decision_sufficiency_probability": 0.4,
                },
            },
        ]
    }
    summary = report_evals.strategy_summary(fake_log)
    assert summary["fallback_rate"] == 0.5
    assert "fallback_full_catalog".startswith("fallback")
    assert "fallback_pruned_catalog".startswith("fallback")


def test_express_fallback_includes_original_user_request(monkeypatch: Any) -> None:
    import asyncio
    from types import SimpleNamespace

    from a2ui.core.basic_catalog import BasicCatalog
    from a2ui.experimental.decision.format import DecisionBlock
    from a2ui_eval.strategies import decision as decision_mod

    captured_messages: list[Any] = []

    class _FakeModel:
        async def generate(self, messages: list[Any]) -> Any:
            captured_messages.extend(messages)
            return SimpleNamespace(completion="")

    monkeypatch.setattr(decision_mod, "get_model", lambda: _FakeModel())
    fake_state = SimpleNamespace(
        input_text="Build a flight booker with departure DateTimeInput and seat picker",
        metadata={"allowed_surface_ids": ["main"]},
    )
    basic = BasicCatalog("v1.0")
    fallback = decision_mod._make_express_fallback(fake_state, [basic])  # type: ignore[arg-type]
    block = DecisionBlock(
        surface_id="main",
        intent="Book a flight",
        payload={"origin": "SFO"},
    )
    asyncio.run(fallback(block, [basic]))
    assert len(captured_messages) == 2
    sys_content = str(captured_messages[0].content)
    user_content = str(captured_messages[1].content)
    assert "main" in sys_content
    assert (
        "Build a flight booker with departure DateTimeInput and seat picker"
        in user_content
    )
    assert "Book a flight" in user_content
    assert '"origin": "SFO"' in user_content
