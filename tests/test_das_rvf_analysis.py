import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "das_rvf" / "analyze_webshop_eval.py"
SPEC = importlib.util.spec_from_file_location("analyze_webshop_eval", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def _rows(method, values):
    return [
        {
            "method": method,
            "checkpoint_step": 100,
            "task_id": str(index),
            "success": value,
            "raw_reward": value * 0.5,
            "num_actions": 3.0,
            "invalid_action_rate": 0.0,
            "ineffective_action_rate": 0.0,
            "timeout": 0.0,
            "latency_ms": 10.0,
            "response_tokens": 20.0,
        }
        for index, value in enumerate(values)
    ]


def test_paired_bootstrap_uses_task_level_pairs_and_is_reproducible():
    rows = _rows("fixed", [0, 0, 1, 1]) + _rows("adaptive", [1, 0, 1, 1])

    first = analysis.paired_bootstrap(
        rows,
        candidate="adaptive",
        reference="fixed",
        checkpoint_step=100,
        iterations=1_000,
        seed=2026,
    )
    second = analysis.paired_bootstrap(
        rows,
        candidate="adaptive",
        reference="fixed",
        checkpoint_step=100,
        iterations=1_000,
        seed=2026,
    )

    assert first == second
    assert first["num_paired_tasks"] == 4
    assert first["metrics"]["success"]["difference"] == pytest.approx(0.25)


def test_aggregate_tasks_requires_exact_generation_seeds():
    record = {
        "method": "fixed",
        "checkpoint_step": 100,
        "task_id": "a",
        "generation_seed": 2024,
        **{metric: 0.0 for metric in analysis.METRICS},
    }

    with pytest.raises(ValueError, match="generation seeds"):
        analysis.aggregate_tasks([record], [2024, 2025, 2026])


def test_percentile_interpolates_boundaries():
    assert analysis.percentile([0.0, 1.0], 0.25) == pytest.approx(0.25)

