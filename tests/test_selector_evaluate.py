"""The `python -m rac.selector.evaluate outputs/` command: table, JSON and Pareto figure."""

import json
import sys

import pytest
from selector_synthetic import as_arrays, make_dataset, make_prediction_rows, write_jsonl

from rac.selector import evaluate as command
from rac.selector.policy import evaluate


def make_root(tmp_path, with_predictions=True):
    root = tmp_path / "outputs"
    (root / "selector" / "training").mkdir(parents=True)
    dataset = make_dataset()
    (root / "selector" / "dataset.json").write_text(json.dumps(dataset))
    if with_predictions:
        rows = make_prediction_rows(dataset, "lr", "arm", 0, 0.1)
        for seed, scale in ((0, 0.1), (1, 0.2), (2, 1.0)):
            rows += make_prediction_rows(dataset, "gbt", "gate", seed, scale)
        write_jsonl(root / "selector" / "training" / "predictions.jsonl", rows)
    return root


@pytest.fixture(scope="module")
def results():
    dataset = make_dataset()
    selectors = {"lr_arm": {0: as_arrays(make_prediction_rows(dataset, "lr", "arm", 0, 0.1))}}
    return evaluate(dataset, selectors, lambdas=[0.0, 1e-3, 1e-1], matched_arm="a:256", n_boot=50)


def test_policy_table_lists_reference_policies_and_selectors(results):
    table = command.policy_table_tex(results)
    assert r"\begin{table}" in table and r"\end{table}" in table
    assert "No context" in table
    for name in ("a:256", "a:512", "b:256"):
        assert command.arm_label(name) in table
    assert command.arm_label("bm25_long:512") == "BM25 long @512"
    assert "Random arm" in table and "oracle" in table.lower()
    assert "lr\\_arm" in table
    # The selector row carries its matched-cost ES and its paired difference with an interval.
    matched = results["selectors"]["lr_arm"]["matched_cost"]["es"]
    assert f"{matched:.1f}" in table
    diff = results["selectors"]["lr_arm"]["vs_best_fixed"]["lambda_zero"]
    assert f"{diff['diff']:+.2f}" in table


def test_main_writes_json_and_table_under_the_outputs_root(tmp_path, capsys):
    root = make_root(tmp_path)

    written = command.main([str(root), "--matched-arm", "a:256", "--n-boot", "50", "--no-figure"])

    assert set(written) == {"results", "table"}
    saved = json.loads((root / "selector" / "evaluation" / "policies.json").read_text())
    assert set(saved["selectors"]) == {"lr_arm", "gbt_gate"}
    assert saved["selectors"]["gbt_gate"]["seeds"] == [0, 1, 2]
    assert saved["matched_cost"]["arm"] == "a:256"
    assert (
        (root / "report" / "tables" / "selector_policies.tex")
        .read_text()
        .startswith(r"\begin{table}")
    )
    out = capsys.readouterr().out
    assert "lr_arm" in out and "gbt_gate" in out


def test_main_reports_reference_policies_when_no_selector_output_exists(tmp_path, capsys):
    root = make_root(tmp_path, with_predictions=False)

    command.main([str(root), "--matched-arm", "a:256", "--n-boot", "50", "--no-figure"])

    saved = json.loads((root / "selector" / "evaluation" / "policies.json").read_text())
    assert saved["selectors"] == {}
    assert "no selector predictions" in capsys.readouterr().out


def test_main_accepts_explicit_dataset_and_prediction_paths(tmp_path):
    root = make_root(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "selector" / "dataset.json").rename(elsewhere / "d.json")
    (root / "selector" / "training" / "predictions.jsonl").rename(elsewhere / "p.jsonl")

    command.main(
        [
            str(root),
            "--dataset",
            str(elsewhere / "d.json"),
            "--predictions",
            str(elsewhere / "p.jsonl"),
            "--matched-arm",
            "a:256",
            "--n-boot",
            "50",
            "--no-figure",
        ]
    )

    saved = json.loads((root / "selector" / "evaluation" / "policies.json").read_text())
    assert "lr_arm" in saved["selectors"]


def test_pareto_figure_writes_pdf_and_png(tmp_path, results):
    pytest.importorskip("matplotlib")
    paths = command.pareto_figure(results, tmp_path / "fig_selector_pareto")
    assert [p.suffix for p in paths] == [".pdf", ".png"]
    assert all(p.stat().st_size > 0 for p in paths)


def test_main_without_matplotlib_skips_the_figure_and_says_so(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path)
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    written = command.main([str(root), "--matched-arm", "a:256", "--n-boot", "50"])

    assert "figure" not in written
    assert not (root / "report" / "figures").exists()
    assert "matplotlib" in capsys.readouterr().out
