#!/usr/bin/env python3
"""Aggregate WebShop JSONL, run paired bootstrap, and render a failure report."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Dict, Iterable, List, Sequence, Tuple


METRICS = (
    "success",
    "raw_reward",
    "num_actions",
    "invalid_action_rate",
    "ineffective_action_rate",
    "timeout",
    "latency_ms",
    "response_tokens",
)
REQUIRED = {
    "method",
    "checkpoint_step",
    "task_id",
    "env_seed",
    "generation_seed",
    *METRICS,
}


def read_records(paths: Iterable[Path]) -> List[dict]:
    records: List[dict] = []
    seen = set()
    for path in sorted(paths):
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                missing = REQUIRED.difference(record)
                if missing:
                    raise ValueError(f"{path}:{line_number} missing {sorted(missing)}")
                key = (
                    record["method"],
                    int(record["checkpoint_step"]),
                    str(record["task_id"]),
                    int(record["generation_seed"]),
                )
                if key in seen:
                    raise ValueError(f"duplicate evaluation row: {key}")
                seen.add(key)
                records.append(record)
    if not records:
        raise ValueError("no JSONL evaluation records found")
    return records


def aggregate_tasks(
    records: Sequence[dict], expected_seeds: Sequence[int]
) -> Tuple[List[dict], Dict[Tuple[str, int, str], List[dict]]]:
    groups: Dict[Tuple[str, int, str], List[dict]] = defaultdict(list)
    for record in records:
        groups[(record["method"], int(record["checkpoint_step"]), str(record["task_id"]))].append(record)

    expected = set(expected_seeds)
    task_rows = []
    for (method, step, task_id), rows in sorted(groups.items()):
        actual = {int(row["generation_seed"]) for row in rows}
        if expected and actual != expected:
            raise ValueError(
                f"{method}/step{step}/task{task_id} has generation seeds {sorted(actual)}, "
                f"expected {sorted(expected)}"
            )
        row = {"method": method, "checkpoint_step": step, "task_id": task_id}
        for metric in METRICS:
            row[metric] = fmean(float(item[metric]) for item in rows)
        task_rows.append(row)
    return task_rows, groups


def summarize(task_rows: Sequence[dict]) -> List[dict]:
    groups: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for row in task_rows:
        groups[(row["method"], int(row["checkpoint_step"]))].append(row)
    summaries = []
    for (method, step), rows in sorted(groups.items()):
        summary = {"method": method, "checkpoint_step": step, "num_tasks": len(rows)}
        for metric in METRICS:
            values = [float(row[metric]) for row in rows]
            summary[metric] = fmean(values)
        summaries.append(summary)
    return summaries


def percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires non-empty values")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def paired_bootstrap(
    task_rows: Sequence[dict],
    *,
    candidate: str,
    reference: str,
    checkpoint_step: int,
    iterations: int,
    seed: int,
) -> dict:
    selected = {
        (row["method"], str(row["task_id"])): row
        for row in task_rows
        if int(row["checkpoint_step"]) == checkpoint_step
        and row["method"] in {candidate, reference}
    }
    candidate_tasks = {
        task for method, task in selected if method == candidate
    }
    reference_tasks = {
        task for method, task in selected if method == reference
    }
    common = sorted(candidate_tasks.intersection(reference_tasks))
    if not common:
        raise ValueError("candidate and reference have no paired tasks")
    if candidate_tasks != reference_tasks:
        raise ValueError(
            f"unpaired tasks: candidate={len(candidate_tasks)}, reference={len(reference_tasks)}, common={len(common)}"
        )

    rng = random.Random(seed)
    output = {
        "candidate": candidate,
        "reference": reference,
        "checkpoint_step": checkpoint_step,
        "num_paired_tasks": len(common),
        "bootstrap_iterations": iterations,
        "bootstrap_seed": seed,
        "metrics": {},
    }
    for metric in ("success", "raw_reward"):
        differences = [
            float(selected[(candidate, task)][metric])
            - float(selected[(reference, task)][metric])
            for task in common
        ]
        estimates = []
        for _ in range(iterations):
            estimates.append(
                fmean(differences[rng.randrange(len(differences))] for _ in differences)
            )
        estimates.sort()
        output["metrics"][metric] = {
            "difference": fmean(differences),
            "ci95_low": percentile(estimates, 0.025),
            "ci95_high": percentile(estimates, 0.975),
        }
    return output


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_failure_counts(path: Path, records: Sequence[dict]) -> None:
    counts = Counter(
        (record["method"], int(record["checkpoint_step"]), record.get("failure_type") or "success")
        for record in records
    )
    rows = [
        {"method": method, "checkpoint_step": step, "failure_type": failure, "count": count}
        for (method, step, failure), count in sorted(counts.items())
    ]
    write_csv(path, rows)


def write_failure_html(path: Path, records: Sequence[dict], max_cases: int = 80) -> None:
    failures = [record for record in records if not int(record["success"])]
    failures.sort(key=lambda row: (row["method"], row["checkpoint_step"], str(row["task_id"])))
    cards = []
    for record in failures[:max_cases]:
        trajectory = json.dumps(record.get("trajectory", []), ensure_ascii=False, indent=2)
        cards.append(
            "<details><summary>"
            f"{html.escape(str(record['method']))} step {int(record['checkpoint_step'])} · "
            f"task {html.escape(str(record['task_id']))} · "
            f"{html.escape(str(record.get('failure_type', 'other')))}</summary>"
            f"<pre>{html.escape(trajectory)}</pre></details>"
        )
    document = f"""<!doctype html>
<meta charset="utf-8"><title>DAS-RVF WebShop failure trajectories</title>
<style>body{{font:15px system-ui;max-width:1100px;margin:30px auto;padding:0 20px}}
details{{margin:10px 0;border:1px solid #ddd;padding:10px;border-radius:8px}}
pre{{white-space:pre-wrap;background:#f7f7f7;padding:12px;max-height:520px;overflow:auto}}</style>
<h1>DAS-RVF WebShop failure trajectories</h1>
<p>Showing {min(len(failures), max_cases)} of {len(failures)} failed trajectories. Categories are deterministic heuristics.</p>
{''.join(cards)}"""
    path.write_text(document, encoding="utf-8")


def write_summary_svg(path: Path, summaries: Sequence[dict]) -> None:
    rows = sorted(summaries, key=lambda row: (int(row["checkpoint_step"]), row["method"]))
    width = max(720, 90 * len(rows) + 160)
    height = 430
    chart_height = 280
    baseline_y = 330
    bar_width = 52
    gap = 30
    bars = []
    for index, row in enumerate(rows):
        value = float(row["success"])
        bar_height = value * chart_height
        x = 100 + index * (bar_width + gap)
        y = baseline_y - bar_height
        label = f"{row['method']}@{row['checkpoint_step']}"
        bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="{bar_width}" height="{bar_height:.1f}" fill="#2878b5"/>'
            f'<text x="{x + bar_width/2}" y="{y - 7:.1f}" text-anchor="middle" font-size="12">{value:.3f}</text>'
            f'<text transform="translate({x + bar_width/2},{baseline_y + 16}) rotate(35)" font-size="11">{html.escape(label)}</text>'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/><text x="24" y="30" font-size="20" font-family="sans-serif">WebShop success rate (256 tasks × 3 seeds)</text>
<line x1="80" y1="50" x2="80" y2="{baseline_y}" stroke="#333"/><line x1="80" y1="{baseline_y}" x2="{width-20}" y2="{baseline_y}" stroke="#333"/>
<text x="34" y="55" font-size="12">1.0</text><text x="34" y="{baseline_y+4}" font-size="12">0.0</text>{''.join(bars)}</svg>"""
    path.write_text(svg, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate", default="adaptive")
    parser.add_argument("--reference", default="fixed")
    parser.add_argument("--checkpoint-step", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--expected-tasks", type=int, default=256)
    parser.add_argument("--generation-seeds", default="2024,2025,2026")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_seeds = [int(seed) for seed in args.generation_seeds.split(",") if seed]
    records = read_records(args.input_dir.glob("*.jsonl"))
    task_rows, _ = aggregate_tasks(records, expected_seeds)
    summaries = summarize(task_rows)
    if args.expected_tasks:
        bad = [row for row in summaries if int(row["num_tasks"]) != args.expected_tasks]
        if bad:
            raise ValueError(f"expected {args.expected_tasks} tasks per method/step; mismatches: {bad}")
    comparison = paired_bootstrap(
        task_rows,
        candidate=args.candidate,
        reference=args.reference,
        checkpoint_step=args.checkpoint_step,
        iterations=args.bootstrap,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary.csv", summaries)
    write_csv(args.output_dir / "per_task_aggregates.csv", task_rows)
    write_failure_counts(args.output_dir / "failure_counts.csv", records)
    write_failure_html(args.output_dir / "failure_trajectories.html", records)
    write_summary_svg(args.output_dir / "success_rate.svg", summaries)
    (args.output_dir / "paired_bootstrap.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "records": len(records),
        "task_aggregates": len(task_rows),
        "generation_seeds": expected_seeds,
        "outputs": sorted(path.name for path in args.output_dir.iterdir()),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
