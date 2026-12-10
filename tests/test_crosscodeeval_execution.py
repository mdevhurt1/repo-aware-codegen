"""Check telemetry parsing and avoid regenerating completed GPU evaluations."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

EXECUTION = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_crosscodeeval.py"))


def test_gpu_usage_parses_device_memory(monkeypatch):
    calls = []

    def query(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="0, 3456, 40\n")

    monkeypatch.setattr(EXECUTION["subprocess"], "run", query)
    assert EXECUTION["gpu_usage"]() == [
        {"gpu_index": 0, "total_used_mib": 3456, "utilization_pct": 40}
    ]
    assert "--query-gpu=index,memory.used,utilization.gpu" in calls[0]


def test_execution_skips_completed_runs(tmp_path, monkeypatch):
    monkeypatch.setitem(EXECUTION["main"].__globals__, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    for budget in (512, 4096):
        run = tmp_path / "outputs" / f"cce_n{budget}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text("{}")
        config = {
            "model": {"name": "deepseek-ai/deepseek-coder-1.3b-base", "quant": "4bit"},
            "methods": ["none", "bm25_long"],
            "output_dir": "outputs",
        }
        (tmp_path / "configs" / f"cce_n{budget}.yaml").write_text(json.dumps(config))
    monkeypatch.setattr(
        EXECUTION["subprocess"],
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="GPU, 12288, driver"),
    )

    def unexpected_launch(*args, **kwargs):
        raise AssertionError("A completed run must not launch inference")

    monkeypatch.setattr(EXECUTION["subprocess"], "Popen", unexpected_launch)
    EXECUTION["main"]()
