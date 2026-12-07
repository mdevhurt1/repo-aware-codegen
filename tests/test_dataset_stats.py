"""Dataset statistics use exact samples, real token counts, and complete arms."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rac.eval import dataset_stats as stats
from rac.types import Example, Snippet


class CharacterTokenizer:
    init_kwargs = {"_commit_hash": "tokenizer-test-revision"}

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": list(text)}


@pytest.fixture
def sample():
    first = Example(
        example_id="sample:0",
        repo_name="one",
        file_path="x.py",
        context=[Snippet("a", "a.py", "ab\nc\n"), Snippet("b", "b.py", "x")],
        import_statement="THIS_IS_NOT_THE_PREFIX",
        cropped_code=" a ",
        next_line=" z\n",
        gold_snippet_index=0,
        level="2k",
    )
    second = replace(
        first,
        example_id="sample:1",
        repo_name="two",
        context=[],
        cropped_code="abcd",
        next_line="q",
        level="4k",
    )
    return [first, second]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def prediction_rows():
    return [
        {"example_id": "sample:0", "method": "bm25_long", "budget": 512, "context_tokens": 100},
        {"example_id": "sample:1", "method": "bm25_long", "budget": 512, "context_tokens": 200},
    ]


def test_known_counts_preserve_whitespace_and_exclude_special_tokens(sample):
    report = stats.describe(sample, CharacterTokenizer())
    assert report["examples"] == 2
    assert report["repositories"] == 2
    assert report["mean_candidates"] == 1
    assert report["median_candidates"] == 1
    assert report["mean_snippet_tokens"] == 3
    assert report["mean_snippet_lines"] == 1.5
    assert report["mean_prefix_tokens"] == 3.5
    assert report["mean_target_tokens"] == 2
    assert report["level_shares"] == {"2k": 0.5, "4k": 0.5}


def test_empty_candidates_have_undefined_snippet_means(sample):
    report = stats.describe([sample[1]], CharacterTokenizer())
    assert report["mean_candidates"] == 0
    assert report["mean_snippet_tokens"] is None
    assert report["mean_snippet_lines"] is None


def test_repeated_snippets_count_as_candidate_occurrences(sample):
    repeated = replace(sample[0], example_id="sample:2")
    report = stats.describe(sample + [repeated], CharacterTokenizer())
    assert report["snippet_occurrences"] == 4
    assert report["mean_snippet_tokens"] == 3


def test_sample_order_is_preserved(sample):
    assert stats.select_examples(sample, ["sample:1", "sample:0"]) == list(reversed(sample))


@pytest.mark.parametrize("ids", [[], ["sample:0", "sample:0"], ["missing"], [True]])
def test_invalid_samples_fail(sample, ids):
    with pytest.raises(ValueError):
        stats.select_examples(sample, ids)


def test_duplicate_source_ids_fail(sample):
    with pytest.raises(ValueError, match="Duplicate source"):
        stats.select_examples([sample[0], sample[0]], ["sample:0"])


def test_context_means_count_each_sample_once(tmp_path):
    path = tmp_path / "predictions.jsonl"
    rows = prediction_rows()
    write_rows(path, rows + [rows[0], dict(rows[0], example_id="other")])
    report = stats.context_usage([path, path], ["sample:0", "sample:1"])
    assert report == [
        {
            "method": "bm25_long",
            "budget": 512,
            "examples": 2,
            "mean_context_tokens": 150,
        }
    ]


def test_incomplete_prediction_arm_fails(tmp_path):
    path = tmp_path / "predictions.jsonl"
    write_rows(path, prediction_rows()[:1])
    with pytest.raises(ValueError, match="missing 1 sample predictions"):
        stats.context_usage([path], ["sample:0", "sample:1"])


def test_conflicting_duplicate_costs_fail(tmp_path):
    path = tmp_path / "predictions.jsonl"
    rows = prediction_rows()
    write_rows(path, rows + [dict(rows[0], context_tokens=99)])
    with pytest.raises(ValueError, match="conflicting context costs"):
        stats.context_usage([path], ["sample:0", "sample:1"])


def test_excluded_methods_skip_partial_arms_but_others_stay_strict(tmp_path):
    path = tmp_path / "predictions.jsonl"
    partial = dict(prediction_rows()[0], method="oracle", context_tokens=7)
    write_rows(path, prediction_rows() + [partial])
    ids = ["sample:0", "sample:1"]
    with pytest.raises(ValueError, match="oracle/512: missing 1"):
        stats.context_usage([path], ids)
    report = stats.context_usage([path], ids, exclude_methods=["oracle"])
    assert [row["method"] for row in report] == ["bm25_long"]
    write_rows(path, prediction_rows()[:1] + [partial])
    with pytest.raises(ValueError, match="bm25_long/512: missing 1"):
        stats.context_usage([path], ids, exclude_methods=["oracle"])


@pytest.mark.parametrize("excluded", ["oracle", [""], [1], ["oracle", "oracle"]])
def test_invalid_excluded_methods_fail(tmp_path, excluded):
    path = tmp_path / "predictions.jsonl"
    write_rows(path, prediction_rows())
    with pytest.raises(ValueError, match="exclude_methods"):
        stats.context_usage([path], ["sample:0", "sample:1"], exclude_methods=excluded)


@pytest.mark.parametrize("tokens", [-1, 513, True, 1.5])
def test_invalid_token_counts_fail_with_line_number(tmp_path, tokens):
    path = tmp_path / "predictions.jsonl"
    write_rows(path, [dict(prediction_rows()[0], context_tokens=tokens)])
    with pytest.raises(ValueError, match=r"predictions.jsonl:1:"):
        stats.context_usage([path], ["sample:0"])


def test_none_cannot_use_context_tokens(tmp_path):
    path = tmp_path / "predictions.jsonl"
    write_rows(path, [dict(prediction_rows()[0], method="none")])
    with pytest.raises(ValueError, match="none must use zero"):
        stats.context_usage([path], ["sample:0"])


def manifest_inputs(tmp_path):
    (tmp_path / "ids.json").write_text(json.dumps(["sample:0", "sample:1"]), encoding="utf-8")
    manifest = {
        "tokenizer": {"pretrained_model_name_or_path": "test-tokenizer"},
        "splits": [
            {
                "name": "test_sample&",
                "dataset": "repobench",
                "split": "cross_file_first",
                "revision": "a" * 40,
                "samples": ["ids.json"],
                "predictions": [],
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest


def test_manifest_loads_shared_dataset_once_and_resolves_paths(tmp_path, monkeypatch, sample):
    path, manifest = manifest_inputs(tmp_path)
    write_rows(tmp_path / "predictions.jsonl", prediction_rows())
    manifest["splits"][0]["predictions"] = ["predictions*.jsonl"]
    manifest["splits"].append(dict(manifest["splits"][0], name="second"))
    path.write_text(json.dumps(manifest), encoding="utf-8")
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        return sample

    monkeypatch.setattr(stats.repobench, "load_examples", load)
    report = stats.build_report(path, CharacterTokenizer())
    assert len(calls) == 1
    assert calls[0]["revision"] == "a" * 40
    assert len(report["splits"]) == 2
    assert report["splits"][0]["context_usage"][0]["mean_context_tokens"] == 150
    assert report["tokenizer_commit"] == "tokenizer-test-revision"
    latex, usage = stats.tables(report["splits"])
    assert r"test\_sample\&" in latex
    assert r"bm25\_long" in usage
    assert "50.00" in latex


def test_manifest_exclude_methods_reach_context_usage(tmp_path, monkeypatch, sample):
    path, manifest = manifest_inputs(tmp_path)
    partial = dict(prediction_rows()[0], method="oracle", context_tokens=7)
    write_rows(tmp_path / "predictions.jsonl", prediction_rows() + [partial])
    manifest["splits"][0]["predictions"] = ["predictions.jsonl"]
    manifest["splits"][0]["exclude_methods"] = ["oracle"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(stats.repobench, "load_examples", lambda **kwargs: sample)
    report = stats.build_report(path, CharacterTokenizer())
    assert [row["method"] for row in report["splits"][0]["context_usage"]] == ["bm25_long"]
    assert report["splits"][0]["source"]["exclude_methods"] == ["oracle"]


def test_unmatched_prediction_glob_fails(tmp_path, monkeypatch, sample):
    path, manifest = manifest_inputs(tmp_path)
    manifest["splits"][0]["predictions"] = ["missing*.jsonl"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(stats.repobench, "load_examples", lambda **kwargs: sample)
    with pytest.raises(ValueError, match="matched no files"):
        stats.build_report(path, CharacterTokenizer())


def test_crosscodeeval_uses_existing_loader_and_explicit_sample(tmp_path):
    path, manifest = manifest_inputs(tmp_path)
    row = {
        "metadata": {"task_id": "task:0", "repository": "test/repo", "file": "x.py"},
        "prompt": "x = ",
        "groundtruth": "42",
    }
    write_rows(tmp_path / "cce.jsonl", [row])
    (tmp_path / "ids.json").write_text('["task:0"]', encoding="utf-8")
    manifest["splits"] = [
        {
            "name": "CCE",
            "dataset": "crosscodeeval",
            "path": "cce.jsonl",
            "samples": ["ids.json"],
        }
    ]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    report = stats.build_report(path, CharacterTokenizer())
    result = report["splits"][0]["statistics"]
    assert result["examples"] == 1
    assert result["level_shares"] == {"unknown": 1}
    assert result["mean_snippet_tokens"] is None


def test_cli_writes_json_and_both_tables_without_model_inference(tmp_path, monkeypatch, sample):
    path, _ = manifest_inputs(tmp_path)
    monkeypatch.setattr(stats.repobench, "load_examples", lambda **kwargs: sample)
    loader = SimpleNamespace(from_pretrained=lambda **kwargs: CharacterTokenizer())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=loader))
    output = tmp_path / "tables"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dataset_stats",
            "--manifest",
            str(path),
            "--output-dir",
            str(output),
        ],
    )
    stats.main()
    report = json.loads((output / "dataset_stats.json").read_text(encoding="utf-8"))
    assert report["splits"][0]["statistics"]["examples"] == 2
    for name in ("dataset_stats.tex", "context_tokens.tex"):
        assert (output / name).read_text(encoding="utf-8").endswith("\\end{tabular}\n")
