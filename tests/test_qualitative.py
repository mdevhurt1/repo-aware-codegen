"""Selection rules in scripts/qualitative.py: identifiers, the cause line, and the pick."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "qualitative.py"
_SPEC = importlib.util.spec_from_file_location("qualitative", _PATH)
qualitative = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qualitative)


def test_identifiers_skip_strings_keywords_and_self():
    names = qualitative.identifiers('return self.run(f"Open {url}", key=cls)')
    assert names == {"run", "key"}


def test_last_lines_drops_leading_blanks():
    code = "a = 1\n\n\nb = 2\nc = 3\n"
    assert qualitative.last_lines(code, k=4) == "b = 2\nc = 3"


def test_context_spans_marks_the_cut_unit():
    units = ["one\ntwo", "three", "four"]
    text = "one\ntwo\nthr"  # third unit cut off by the budget
    assert qualitative.context_spans(units, text) == [(0, "one\ntwo"), (1, "thr")]


def test_find_cause_prefers_a_verbatim_copy():
    spans = [(0, "def load(path):\n    x = load(path, strict=True)")]
    cause = qualitative.find_cause(spans, "x = load(path, strict=True)", "x = open(path)", "")
    assert cause["mechanism"] == "copy"
    assert cause["lines"] == ["    x = load(path, strict=True)"]


def test_find_cause_prefers_a_definition_absent_from_the_file():
    spans = [
        (0, "result = helper(a)\n"),
        (1, "def helper(a, b):\n    return a"),
    ]
    cause = qualitative.find_cause(spans, "y = helper(a, b)", "y = a", prompt="a = 1\nb = 2")
    assert cause["mechanism"] == "definition"
    assert cause["defines"] == "helper"
    assert cause["rank"] == 1
    assert cause["only_from_context"] == ["helper"]


def test_find_cause_none_when_nothing_new_was_retrieved():
    spans = [(0, "def other():\n    pass")]
    assert qualitative.find_cause(spans, "y = helper(a)", "y = a", "") is None


def _entry(repo, mechanism, order, swing=10.0):
    cause = {"mechanism": mechanism, "only_from_context": ["x"], "score": 2}
    return {
        "repo": repo,
        "cause": cause,
        "es_context": 100.0,
        "es_none": 100.0 - swing,
        "order": order,
    }


def test_pick_rotates_mechanisms_and_repeats_no_repo():
    entries = [
        _entry("r1", "copy", 0, swing=90),
        _entry("r1", "definition", 1),
        _entry("r2", "copy", 2),
        _entry("r3", "usage", 3),
    ]
    chosen = qualitative.pick(entries, 3)
    assert [(e["repo"], e["cause"]["mechanism"]) for e in chosen] == [
        ("r1", "definition"),
        ("r2", "copy"),
        ("r3", "usage"),
    ]
