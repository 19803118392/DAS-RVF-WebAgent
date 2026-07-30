import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "das_rvf" / "analyze_training_logs.py"
SPEC = importlib.util.spec_from_file_location("analyze_training_logs", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_gradient_spike_and_gpu_hours(tmp_path):
    log_path = tmp_path / "run.log"
    log_path.write_text(
        "\n".join(
            [
                "actor/grad_norm: 1",
                "actor/grad_norm: 1",
                "actor/grad_norm: 1",
                "actor/grad_norm: 10",
                "timing_s/train_total: 3600",
                "perf/max_memory_allocated_gb: 71.5",
            ]
        ),
        encoding="utf-8",
    )

    summary, curves = analysis.analyze(log_path, gpus=1)
    assert summary["grad_spike_count"] == 1
    assert summary["gpu_hours"] == 1.0
    assert summary["peak_memory_gb"] == 71.5
    assert curves[3]["grad_norm"] == 10.0
