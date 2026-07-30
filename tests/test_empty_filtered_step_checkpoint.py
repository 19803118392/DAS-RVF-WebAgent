from types import SimpleNamespace
from unittest.mock import Mock
import time

import pytest
import torch

from ragen.trainer.agent_trainer import (
    RayAgentTrainer,
    _scalarize_metric_tensors,
)


def _trainer(*, global_steps=20, test_freq=10, save_freq=5):
    trainer = RayAgentTrainer.__new__(RayAgentTrainer)
    trainer.global_steps = global_steps
    trainer.val_reward_fn = object()
    trainer.start_time = time.time()
    trainer.train_time_total = 3.0
    trainer.eval_time_total = 4.0
    trainer.collapse_time_total = 5.0
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(test_freq=test_freq, save_freq=save_freq)
    )
    trainer._validate = Mock(return_value={"val-env/WebShop/success": 0.25})
    trainer._save_checkpoint = Mock()
    return trainer


def test_final_empty_step_runs_validation_and_checkpoint():
    trainer = _trainer()
    metrics = {"rollout/empty_after_filter": 1.0}
    timing_raw = {}

    last_val_metrics = trainer._run_empty_step_boundaries(
        metrics,
        timing_raw,
        is_last_step=True,
    )

    trainer._validate.assert_called_once_with()
    trainer._save_checkpoint.assert_called_once_with()
    assert last_val_metrics == {"val-env/WebShop/success": 0.25}
    assert metrics["val-env/WebShop/success"] == 0.25
    assert timing_raw["testing"] >= 0
    assert timing_raw["save_checkpoint"] >= 0
    assert metrics["timing_s/eval_total"] >= 4.0
    assert metrics["timing_s/total"] >= 0


def test_non_boundary_empty_step_skips_validation_and_checkpoint():
    trainer = _trainer(global_steps=17)

    last_val_metrics = trainer._run_empty_step_boundaries(
        {},
        {},
        is_last_step=False,
    )

    trainer._validate.assert_not_called()
    trainer._save_checkpoint.assert_not_called()
    assert last_val_metrics is None


def test_scalar_filter_metrics_are_console_loggable():
    vector = torch.tensor([1.0, 2.0])

    metrics = _scalarize_metric_tensors(
        {
            "rollout/adaptive_top_p": torch.tensor(0.82),
            "rollout/reward_vector": vector,
        }
    )

    assert metrics["rollout/adaptive_top_p"] == pytest.approx(0.82)
    assert metrics["rollout/reward_vector"] is vector
