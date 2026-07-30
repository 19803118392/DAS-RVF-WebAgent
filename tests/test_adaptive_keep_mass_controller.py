import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch


try:
    from verl import DataProto as _DataProto  # noqa: F401
except Exception:
    sys.modules.pop("verl", None)
    verl_stub = types.ModuleType("verl")
    verl_stub.DataProto = object
    sys.modules["verl"] = verl_stub

MODULE_PATH = Path(__file__).parents[1] / "ragen" / "trainer" / "rollout_filter.py"
SPEC = importlib.util.spec_from_file_location("rollout_filter_standalone", MODULE_PATH)
rollout_filter = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rollout_filter
SPEC.loader.exec_module(rollout_filter)

AdaptiveKeepMassConfig = rollout_filter.AdaptiveKeepMassConfig
AdaptiveKeepMassController = rollout_filter.AdaptiveKeepMassController


def test_schedule_endpoints():
    controller = AdaptiveKeepMassController(AdaptiveKeepMassConfig())
    assert controller.phase_cap(1) == pytest.approx(0.98)
    assert controller.phase_cap(10) == pytest.approx(0.98)
    assert controller.phase_cap(35) == pytest.approx(0.89)
    assert controller.phase_cap(60) == pytest.approx(0.80)


def test_signal_support_and_top_p_response():
    config = AdaptiveKeepMassConfig(warmup_steps=1, anneal_end_step=11, ema_decay=0.0)
    concentrated = AdaptiveKeepMassController(config).update(
        torch.tensor([1.0, 0.0, 0.0, 0.0]), 2
    )
    distributed = AdaptiveKeepMassController(config).update(torch.ones(4), 2)
    assert concentrated["support"] == pytest.approx(0.25)
    assert distributed["support"] == pytest.approx(1.0)
    assert concentrated["top_p"] < distributed["top_p"]


def test_zero_variance_does_not_update_ema():
    controller = AdaptiveKeepMassController(AdaptiveKeepMassConfig())
    result = controller.update(torch.zeros(8), 1)
    assert result["all_zero"] is True
    assert controller.ema_support == 0.0
    assert controller.valid_signal_batches == 0
    assert controller.zero_variance_batches == 1


def test_state_round_trip_is_strict_about_step(tmp_path):
    source = AdaptiveKeepMassController(AdaptiveKeepMassConfig(ema_decay=0.5))
    source.update(torch.tensor([1.0, 2.0, 3.0]), 20)
    state = source.state_dict()
    state_path = tmp_path / "adaptive_filter_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    restored = AdaptiveKeepMassController(AdaptiveKeepMassConfig(ema_decay=0.5))
    restored.load_state_dict(
        json.loads(state_path.read_text(encoding="utf-8")), expected_global_step=20
    )
    assert restored.state_dict() == state
    with pytest.raises(ValueError, match="mismatch"):
        restored.load_state_dict(state, expected_global_step=21)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_value": 0.99, "max_value": 0.98},
        {"warmup_steps": 10, "anneal_end_step": 10},
        {"ema_decay": 1.0},
        {"eps": 0.0},
        {"mode": "unknown"},
    ],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        AdaptiveKeepMassController(AdaptiveKeepMassConfig(**kwargs))
