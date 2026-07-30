#!/usr/bin/env python3
"""Extract stability, resource, and DAS-RVF controller metrics from run logs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


KEYS = {
    "grad_norm": ("actor/grad_norm", "actor/grad_norm_before_clip", "grad_norm"),
    "kl": ("actor/kl_loss", "critic/kl", "kl"),
    "entropy": ("actor/entropy",),
    "top_p": ("rollout/adaptive_top_p",),
    "phase_cap": ("rollout/adaptive_phase_cap",),
    "support": ("rollout/signal_support",),
    "support_ema": ("rollout/signal_support_ema",),
    "kept_ratio": ("rollout/filter_kept_ratio",),
    "zero_variance_ratio": ("rollout/zero_variance_group_ratio",),
    "empty_updates": ("rollout/empty_updates_total",),
    "peak_memory_gb": ("system/driver_peak_memory_gb", "perf/max_memory_allocated_gb"),
    "train_total_s": ("timing_s/train_total",),
    "step_time_s": ("timing_s/train_step", "timing_s/step"),
}
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


def values_for(text: str, aliases) -> list[float]:
    for alias in aliases:
        pattern = rf"[\"']?{re.escape(alias)}[\"']?\s*[:=]\s*{NUMBER}"
        values = [float(value) for value in re.findall(pattern, text)]
        if values:
            return values
    return []


def analyze(path: Path, gpus: int) -> tuple[dict, list[dict]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    series = {name: values_for(text, aliases) for name, aliases in KEYS.items()}
    grad_values = series["grad_norm"]
    grad_median = median(grad_values) if grad_values else None
    grad_mad = (
        median(abs(value - grad_median) for value in grad_values)
        if grad_values
        else None
    )
    threshold = grad_median + 3.0 * grad_mad if grad_values else None
    spikes = sum(value > threshold for value in grad_values) if grad_values else 0
    total_s = series["train_total_s"][-1] if series["train_total_s"] else None
    summary = {
        "log": str(path),
        "gpus": gpus,
        "train_total_s": total_s,
        "gpu_hours": total_s * gpus / 3600.0 if total_s is not None else None,
        "peak_memory_gb": max(series["peak_memory_gb"]) if series["peak_memory_gb"] else None,
        "grad_norm_observations": len(grad_values),
        "grad_norm_median": grad_median,
        "grad_norm_mad": grad_mad,
        "grad_spike_threshold": threshold,
        "grad_spike_count": spikes,
        "nan_or_inf_detected": bool(re.search(r"(?<![A-Za-z])(nan|inf)(?![A-Za-z])", text, re.I)),
        "oom_detected": "out of memory" in text.lower(),
    }
    length = max((len(values) for values in series.values()), default=0)
    curves = []
    for index in range(length):
        row = {"observation": index + 1}
        for name, values in series.items():
            row[name] = values[index] if index < len(values) else ""
        curves.append(row)
    return summary, curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/training_report"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for log_path in args.logs:
        summary, curves = analyze(log_path, args.gpus)
        summaries.append(summary)
        curve_path = args.output_dir / f"{log_path.stem}_curves.csv"
        if curves:
            with curve_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(curves[0]))
                writer.writeheader()
                writer.writerows(curves)
    with (args.output_dir / "resource_and_stability.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (args.output_dir / "resource_and_stability.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
