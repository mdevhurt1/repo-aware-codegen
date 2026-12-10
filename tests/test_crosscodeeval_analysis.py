"""Held-out statistics must pair by task ID and never accept incomplete cells."""

import json
import runpy
from pathlib import Path

import pytest

ANALYSIS = runpy.run_path(str(Path(__file__).parents[1] / "scripts/analyze_crosscodeeval.py"))


def make_run(root, budget, duplicate=False, missing=False, change_baseline=False):
    run = root / f"cce_n{budget}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(
        json.dumps(
            {
                "model": {"name": "deepseek-ai/deepseek-coder-1.3b-base", "quant": "4bit"},
                "data": {"dataset": "crosscodeeval"},
                "methods": ["none", "bm25_long"],
                "budgets": [budget],
            }
        )
    )
    summary = {"num_examples": 2, "num_methods": 2, "num_budgets": 1, "total_predictions": 4}
    (run / "summary.json").write_text(json.dumps(summary))
    base = [
        {
            "example_id": i,
            "budget": budget,
            "method": "none",
            "es": score,
            "em": False,
            "prediction": "base",
            "context_tokens": 0,
            "gen_seconds": 0.5,
        }
        for i, score in (("a", 10), ("b", 80))
    ]
    context = [
        {
            **row,
            "method": "bm25_long",
            "es": row["es"] + 5,
            "em": True,
            "context_tokens": 20,
            "gen_seconds": 1.0,
        }
        for row in reversed(base)
    ]
    if change_baseline:
        base[0]["prediction"] = "different"
    rows = base + context
    if duplicate:
        rows.append(rows[0])
    if missing:
        rows.pop()
    (run / "predictions.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    return run


def test_statistics_pair_ids_despite_different_row_order(tmp_path):
    path = make_run(tmp_path, 512)
    result, _ = ANALYSIS["analyze_run"](path, ["a", "b"], 512)
    assert result["paired"]["es_gain"] == (5.0, 5.0, 5.0)
    assert result["paired"]["em_wins"] == 2
    assert result["paired"]["em_losses"] == 0
    assert result["paired"]["em_gain_pp"] == 100
    assert result["paired"]["em_mcnemar_p"] == 0.5


@pytest.mark.parametrize("invalid", ["duplicate", "missing"])
def test_rejects_invalid_prediction_cells(tmp_path, invalid):
    path = make_run(tmp_path, 512, **{invalid: True})
    with pytest.raises(ValueError, match="duplicate|frozen sample"):
        ANALYSIS["analyze_run"](path, ["a", "b"], 512)


def test_rejects_results_from_the_wrong_model(tmp_path):
    path = make_run(tmp_path, 512)
    config = json.loads((path / "config.yaml").read_text())
    config["model"]["name"] = "deepseek-ai/deepseek-coder-5.7bmqa-base"
    (path / "config.yaml").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="unexpected model"):
        ANALYSIS["analyze_run"](path, ["a", "b"], 512)


@pytest.mark.parametrize("change_baseline", [False, True])
def test_baseline_consistency_holm_and_report(tmp_path, change_baseline):
    make_run(tmp_path, 512)
    make_run(tmp_path, 4096, change_baseline=change_baseline)
    report = ANALYSIS["analyze"](tmp_path, ["a", "b"])
    assert report["baseline_identical_across_budgets"] is not change_baseline
    assert report["baseline_identical_count"] == (1 if change_baseline else 2)
    assert [r["paired"]["em_mcnemar_p_holm"] for r in report["runs"]] == [1.0, 1.0]
    destination = tmp_path / "report"
    ANALYSIS["write_report"](report, destination)
    saved = json.loads((destination / "results.json").read_text())
    assert saved["n"] == 2
    assert (destination / "paired_results.csv").exists()
    assert (destination / "table_crosscodeeval.tex").exists()
    assert "No-context predictions" in (destination / "findings.md").read_text()
