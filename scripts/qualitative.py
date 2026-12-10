"""Pick worked completions where cross-file context fixed or misled the next line.

Usage: python scripts/qualitative.py [--budget 4096] [--fixed 3] [--misled 2]

Compares BM25 long at one budget against no context on the 2,000 examples
(cff_500_seed0 + cff_extra1500_seed1) and keeps the exact-match flips:
fixed (no context wrong, BM25 right) and misled (no context right, BM25 wrong).
For each flip it rebuilds the BM25 context and looks for the retrieved line that
explains the change: the line carrying the identifiers the BM25 prediction has and
the no-context prediction lacks. Flips are ranked by a fixed rule, so the same
prediction files always give the same examples. Writes qualitative.md and
qualitative.json under outputs/report/.
"""

from __future__ import annotations

import argparse
import json
import keyword
import re
from pathlib import Path

RUNS = Path("outputs")
OUT = Path("outputs/report")
SAMPLES = [Path("data/samples/cff_500_seed0.json"), Path("data/samples/cff_extra1500_seed1.json")]
SAMPLE_RUNS = ["s500", "extra1500"]
REVISION = "8a7cf0c8942cc1aa066bf261839650ac55a2ff79"
MODEL = "deepseek-ai/deepseek-coder-1.3b-base"
PREFIX_LINES = 5
MAX_LINE = 100  # readability: skip flips whose target or predictions run longer than this

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
STRING = re.compile(r"""[rbufRBUF]{0,2}("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""")
DEFINES = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
IGNORED = {"self", "cls"}
MECHANISMS = ("definition", "copy", "usage")  # order of preference when picking


def identifiers(text: str) -> set[str]:
    """Names in a line of code, leaving out string contents, keywords, self and cls."""
    code = STRING.sub(" ", text)
    return {t for t in IDENT.findall(code) if not keyword.iskeyword(t) and t not in IGNORED}


def last_lines(code: str, k: int = PREFIX_LINES) -> str:
    """The last k lines before the cursor, without leading blank lines."""
    lines = code.rstrip("\n").splitlines()[-k:]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines)


def read_method(runs: Path, run: str, method: str) -> dict[str, dict]:
    path = runs / run / "predictions.jsonl"
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {r["example_id"]: r for r in rows if r["method"] == method}


def load_predictions(
    runs: Path, method: str, budget: int
) -> tuple[dict[str, dict], dict[str, dict]]:
    """(no-context rows, method rows) keyed by example_id over both samples."""
    none: dict[str, dict] = {}
    context: dict[str, dict] = {}
    for run in SAMPLE_RUNS:
        context |= read_method(runs, f"{run}_n{budget}", method)
        # `none` ignores the budget, so the runs store it once, at N=512.
        none |= read_method(runs, f"{run}_n512", "none")
    return none, context


def flips(ids, none, context):
    fixed = [i for i in ids if context[i]["em"] and not none[i]["em"]]
    misled = [i for i in ids if none[i]["em"] and not context[i]["em"]]
    return fixed, misled


def context_spans(units: list[str], text: str, sep: str = "\n") -> list[tuple[int, str]]:
    """(rank, unit text as it appears in `text`) for every ranked unit that made the cut."""
    spans, start = [], 0
    for rank, unit in enumerate(units):
        if start >= len(text):
            break
        spans.append((rank, text[start : start + len(unit)]))
        start += len(unit) + len(sep)
    return spans


def find_cause(spans, with_context: str, without: str, prompt: str):
    """The retrieved line that best explains why `with_context` differs from `without`.

    New identifiers are those in the context prediction but not in the no-context one.
    A line scores one point per new identifier it holds, two if the identifier is absent
    from the in-file prompt (so only the retrieval could have supplied it), and a bonus
    if it defines one of them. Ties go to the higher-ranked snippet, then the earlier line.
    A retrieved line holding the whole context prediction wins outright: the model copied it.
    Returns None when no retrieved line holds a new identifier.
    """
    new = identifiers(with_context) - identifiers(without)
    if not new:
        return None
    in_file = identifiers(prompt)
    for rank, unit in spans:
        for line in unit.splitlines():
            if with_context.strip() in line:
                hits = sorted(identifiers(line) & new)
                return {
                    "rank": rank,
                    "lines": [line],
                    "mechanism": "copy",
                    "identifiers": hits,
                    "only_from_context": [h for h in hits if h not in in_file],
                    "defines": None,
                    "score": 0,
                }
    best = None
    for rank, unit in spans:
        lines = unit.splitlines()
        for number, line in enumerate(lines):
            hits = identifiers(line) & new
            if not hits:
                continue
            score = sum(1 if h in in_file else 2 for h in hits)
            defined = DEFINES.match(line)
            if defined and defined.group(1) in hits:
                score += 3
            else:
                defined = None
            key = (score, -rank, -number)
            if best is None or key > best[0]:
                best = (key, rank, number, lines, sorted(hits), defined)
    if best is None:
        return None
    (score, _, _), rank, number, lines, hits, defined = best
    shown = [lines[number]]
    # A signature that wraps onto the next line reads better whole.
    if number + 1 < len(lines) and lines[number].rstrip().endswith(("(", ",")):
        shown.append(lines[number + 1])
    return {
        "rank": rank,
        "lines": shown,
        "mechanism": "definition" if defined else "usage",
        "identifiers": hits,
        "only_from_context": [h for h in hits if h not in in_file],
        "defines": defined.group(1) if defined else None,
        "score": score,
    }


def sort_key(entry):
    """Prefer causes only retrieval could supply, then defining lines, then bigger ES swings."""
    cause = entry["cause"]
    swing = abs(entry["es_context"] - entry["es_none"])
    return (not cause["only_from_context"], -cause["score"], -swing, entry["order"])


def readable(entry) -> bool:
    texts = [entry["target"], entry["none"], entry["with_context"]]
    return all(t.strip() and "\n" not in t.strip() and len(t.strip()) <= MAX_LINE for t in texts)


def pick(entries, k):
    """Top k, taking the best of each mechanism in turn, at most one per repository."""
    queues = {
        m: sorted((e for e in entries if e["cause"]["mechanism"] == m), key=sort_key)
        for m in MECHANISMS
    }
    chosen, repos = [], set()
    while len(chosen) < k and any(queues.values()):
        for mechanism in MECHANISMS:
            queue = queues[mechanism]
            while queue and queue[0]["repo"] in repos:
                queue.pop(0)
            if queue and len(chosen) < k:
                entry = queue.pop(0)
                chosen.append(entry)
                repos.add(entry["repo"])
    return chosen


def why(kind, entry) -> str:
    """One templated sentence from the cause; the template depends on the mechanism."""
    cause = entry["cause"]
    names = cause["only_from_context"] or cause["identifiers"]
    listed = ", ".join(f"`{h}`" for h in names)
    where = f"The rank-{cause['rank'] + 1} snippet, from `{cause['path']}`,"
    unseen = (
        "which the file and its imports never mention"
        if cause["only_from_context"]
        else ("which the file names but never shows")
    )
    if kind == "fixed":
        if cause["mechanism"] == "copy":
            return f"{where} contains the gold line word for word, and the model copied it."
        if cause["mechanism"] == "definition":
            return (
                f"{where} defines `{cause['defines']}`, {unseen}, "
                "and the model completed the line from it."
            )
        return f"{where} uses {listed}, {unseen}, and the model followed it to the gold line."
    instead = "instead of the line it predicted correctly without context"
    if cause["mechanism"] == "copy":
        return f"{where} contains the predicted line, and the model copied it {instead}."
    if cause["mechanism"] == "definition":
        return f"{where} defines `{cause['defines']}`, and the model reached for it {instead}."
    return f"{where} uses {listed}, and the model followed it {instead}."


def render(picks, counts, method, budget) -> str:
    out = [
        "# Qualitative examples",
        "",
        f"BM25 long at N={budget} against no context on the 2,000 cross_file_first examples. "
        f"Of the exact-match flips, {counts['fixed']} were fixed by the context and "
        f"{counts['misled']} misled by it. Examples are chosen by rule from the prediction "
        f"files (`python scripts/qualitative.py --budget {budget}`); the reasoning is in "
        "`sort_key` and `find_cause`.",
        "",
    ]
    for kind in ("fixed", "misled"):
        for e in picks[kind]:
            c = e["cause"]
            out += [
                f"## {kind}: {e['repo']} ({e['example_id']})",
                "",
                f"File: `{e['file']}`",
                "",
                "```python",
                e["last_lines"],
                "```",
                "",
                f"- Gold: `{e['target'].strip()}`",
                f"- No context: `{e['none'].strip()}` (ES {e['es_none']:.0f})",
                f"- BM25 long, N={budget}: `{e['with_context'].strip()}`"
                f" (ES {e['es_context']:.0f})",
                f"- Retrieved (rank {c['rank'] + 1} of {e['snippets_in_context']}, `{c['path']}`):",
                "",
                "```python",
                *c["lines"],
                "```",
                "",
                f"Why: {e['why']}",
                "",
            ]
    return "\n".join(out)


def main() -> None:
    from transformers import AutoTokenizer

    from rac.context import bm25 as bm25_rank
    from rac.context import build_context
    from rac.data.repobench import load_examples

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--fixed", type=int, default=3)
    parser.add_argument("--misled", type=int, default=2)
    parser.add_argument("--runs", type=Path, default=RUNS, help="run directories")
    parser.add_argument("--out", type=Path, default=OUT, help="where qualitative.md goes")
    args = parser.parse_args()
    method = "bm25_long"

    ids = [i for path in SAMPLES for i in json.loads(path.read_text())]
    none, context = load_predictions(args.runs, method, args.budget)
    fixed, misled = flips(ids, none, context)
    wanted = set(fixed) | set(misled)
    examples = {
        e.example_id: e
        for e in load_examples("cross_file_first", REVISION)
        if e.example_id in wanted
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    candidates = {"fixed": [], "misled": []}
    for kind, chosen in (("fixed", fixed), ("misled", misled)):
        for order, i in enumerate(chosen):
            ex = examples[i]
            entry = {
                "example_id": i,
                "order": order,
                "repo": ex.repo_name,
                "file": ex.file_path,
                "last_lines": last_lines(ex.cropped_code),
                "target": ex.next_line,
                "none": none[i]["prediction"],
                "with_context": context[i]["prediction"],
                "es_none": none[i]["es"],
                "es_context": context[i]["es"],
            }
            if not readable(entry):
                continue
            units = [s.snippet for s in ex.context]
            ranked = [index for index, _ in bm25_rank.rank(ex, units)]
            text = build_context(ex, method, args.budget, tokenizer)
            spans = context_spans([units[r] for r in ranked], text)
            prompt = ex.import_statement + "\n" + ex.cropped_code
            cause = find_cause(spans, entry["with_context"], entry["none"], prompt)
            if cause is None:
                continue
            cause["path"] = ex.context[ranked[cause["rank"]]].path
            entry["cause"] = cause
            entry["snippets_in_context"] = len(spans)
            gold = ranked.index(ex.gold_snippet_index)
            entry["gold_rank"] = gold + 1 if gold < len(spans) else None
            candidates[kind].append(entry)

    picks = {
        "fixed": pick(candidates["fixed"], args.fixed),
        "misled": pick(candidates["misled"], args.misled),
    }
    for kind in picks:
        for entry in picks[kind]:
            entry["why"] = why(kind, entry)
    counts = {
        "fixed": len(fixed),
        "misled": len(misled),
        "fixed_with_cause": len(candidates["fixed"]),
        "misled_with_cause": len(candidates["misled"]),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "qualitative.md").write_text(render(picks, counts, method, args.budget))
    report = {"method": method, "budget": args.budget, "counts": counts, "picks": picks}
    (args.out / "qualitative.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(counts))
    print(f"wrote {args.out / 'qualitative.md'} and {args.out / 'qualitative.json'}")


if __name__ == "__main__":
    main()
