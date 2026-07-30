"""Export WebShop rollout objects to the DAS-RVF business JSONL schema."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


REQUIRED_FIELDS = (
    "method",
    "checkpoint_step",
    "task_id",
    "env_seed",
    "generation_seed",
    "success",
    "raw_reward",
    "num_actions",
    "invalid_action_rate",
    "ineffective_action_rate",
    "timeout",
    "latency_ms",
    "response_tokens",
)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value if isinstance(value, list) else list(value)


def _metric(metrics: Dict[str, Any], suffix: str, default: float = 0.0) -> float:
    for key, value in metrics.items():
        if key == suffix or key.endswith(f"/{suffix}"):
            try:
                return float(value)
            except (TypeError, ValueError):
                return default
    return default


def _trajectory_actions(history: Iterable[Dict[str, Any]]) -> List[str]:
    actions: List[str] = []
    for turn in history:
        for action in turn.get("actions", []) or []:
            actions.append(str(action).strip().lower())
    return actions


def classify_failure(
    history: Iterable[Dict[str, Any]], success: bool, timeout: bool
) -> Optional[str]:
    """Assign one deterministic, interview-friendly WebShop failure category."""

    if success:
        return None
    history = list(history)
    actions = _trajectory_actions(history)
    if any(turn.get("manager_invalid_action") for turn in history) or not actions:
        return "format_error"
    if any(turn.get("info", {}).get("action_is_valid") is False for turn in history):
        return "invalid_click"

    searches = [action for action in actions if action.startswith("search[")]
    normalized_searches = [re.sub(r"\s+", " ", action) for action in searches]
    if len(searches) > 2 or len(set(normalized_searches)) < len(normalized_searches):
        return "search_loop"

    buy_positions = [i for i, action in enumerate(actions) if action == "click[buy now]"]
    if buy_positions:
        pre_buy_clicks = [
            action.startswith("click[")
            and action not in {
                "click[buy now]",
                "click[back to search]",
                "click[next >]",
                "click[< prev]",
            }
            for action in actions[: buy_positions[0]]
        ]
        pre_buy_click_count = sum(bool(value) for value in pre_buy_clicks)
        option_visible = any(
            "size" in str(turn.get("state", "")).split("We must buy a product", 1)[0].lower()
            or "color" in str(turn.get("state", "")).split("We must buy a product", 1)[0].lower()
            for turn in history
        )
        # Reaching a product normally consumes the first non-navigation click;
        # a visible option with no later click is an attribute omission.
        if option_visible and pre_buy_click_count <= 1:
            return "attribute_missing"
        return "premature_purchase"
    if timeout:
        return "timeout"
    return "other"


def _response_token_counts(rollouts: Any, count: int) -> List[int]:
    batch = getattr(rollouts, "batch", None)
    if batch is None:
        return [0] * count
    mask = None
    for key in ("response_mask", "loss_mask"):
        try:
            mask = batch.get(key)
        except Exception:
            mask = batch[key] if key in batch else None
        if mask is not None:
            break
    if mask is None:
        return [0] * count
    totals = mask.sum(dim=-1)
    return [int(value) for value in _as_list(totals)]


def build_records(
    rollouts: Any,
    *,
    method: str,
    checkpoint_step: int,
    generation_seed: int,
) -> List[Dict[str, Any]]:
    non_tensor = getattr(rollouts, "non_tensor_batch", None) or {}
    histories = _as_list(non_tensor.get("history"))
    metrics_list = _as_list(non_tensor.get("metrics"))
    task_ids = _as_list(non_tensor.get("task_ids"))
    env_seeds = _as_list(non_tensor.get("env_seeds"))
    count = len(histories)
    if not count:
        raise ValueError("rollouts do not contain validation histories")
    for name, values in {
        "metrics": metrics_list,
        "task_ids": task_ids,
        "env_seeds": env_seeds,
    }.items():
        if len(values) != count:
            raise ValueError(f"rollout {name} length {len(values)} does not match histories {count}")

    meta = getattr(rollouts, "meta_info", None) or {}
    per_episode_latency_ms = 1000.0 * float(meta.get("eval_wall_time_s", 0.0)) / count
    token_counts = _response_token_counts(rollouts, count)
    records = []
    for index, (history, metrics) in enumerate(zip(histories, metrics_list)):
        metrics = metrics or {}
        success = bool(_metric(metrics, "success"))
        timeout = bool(_metric(metrics, "timeout", _metric(metrics, "truncated")))
        validity = _metric(metrics, "action_is_valid", 1.0)
        effectiveness = _metric(metrics, "action_is_effective", 1.0)
        num_actions = int(_metric(metrics, "num_actions"))
        invalid_count = _metric(metrics, "invalid_action_count", -1.0)
        ineffective_count = _metric(metrics, "ineffective_action_count", -1.0)
        invalid_rate = (
            invalid_count / num_actions if invalid_count >= 0.0 and num_actions else 1.0 - validity
        )
        ineffective_rate = (
            ineffective_count / num_actions
            if ineffective_count >= 0.0 and num_actions
            else 1.0 - effectiveness
        )
        raw_reward = _metric(
            metrics,
            "episodic_return",
            _metric(metrics, "traj_sum/raw_reward", 0.0),
        )
        safe_history = _json_safe(history)
        record = {
            "method": method,
            "checkpoint_step": int(checkpoint_step),
            "task_id": _json_safe(task_ids[index]),
            "env_seed": int(env_seeds[index]),
            "generation_seed": int(generation_seed),
            "success": int(success),
            "raw_reward": raw_reward,
            "num_actions": num_actions,
            "invalid_action_rate": min(max(invalid_rate, 0.0), 1.0),
            "ineffective_action_rate": min(max(ineffective_rate, 0.0), 1.0),
            "timeout": int(timeout),
            "truncated": int(bool(_metric(metrics, "truncated"))),
            "latency_ms": per_episode_latency_ms,
            "response_tokens": token_counts[index] if index < len(token_counts) else 0,
            "failure_type": classify_failure(safe_history, success, timeout),
            "trajectory": safe_history,
        }
        records.append(record)
    return records


def write_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for record in records:
            missing = [field for field in REQUIRED_FIELDS if field not in record]
            if missing:
                raise ValueError(f"record is missing required fields: {missing}")
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def export_rollouts_jsonl(
    rollouts: Any,
    path: str | Path,
    *,
    method: str,
    checkpoint_step: int,
    generation_seed: int,
) -> Path:
    return write_jsonl(
        build_records(
            rollouts,
            method=method,
            checkpoint_step=checkpoint_step,
            generation_seed=generation_seed,
        ),
        path,
    )
