"""Reproducible dataset descriptions and observed context-token usage."""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from rac.context.tokens import count_tokens
from rac.data import crosscodeeval, repobench
from rac.types import Example


def select_examples(examples: list[Example], ids: list[str]) -> list[Example]:
    """Select an exact frozen sample, rejecting missing or duplicate IDs."""
    if not ids or any(not isinstance(key, str) or not key for key in ids):
        raise ValueError("Sample IDs must be nonempty strings in a nonempty list.")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs (including overlapping sample files).")
    indexed = {}
    for example in examples:
        if example.example_id in indexed:
            raise ValueError(f"Duplicate source example: {example.example_id}")
        indexed[example.example_id] = example
    missing = set(ids) - indexed.keys()
    if missing:
        raise ValueError(f"Missing source examples: {sorted(missing)[:5]}")
    return [indexed[key] for key in ids]


def describe(examples: list[Example], tokenizer: Any) -> dict:
    """Count raw fields without special tokens, stripping, or truncation.

    Snippet means weight each candidate occurrence equally, including repeats
    across tasks. Prefix means use cropped_code only, excluding separate imports.
    An empty snippet has zero lines. A trailing newline adds no extra line.
    """
    if not examples:
        raise ValueError("Cannot describe an empty sample.")
    if len({example.example_id for example in examples}) != len(examples):
        raise ValueError("Duplicate example IDs in sample.")
    candidates = [len(example.context) for example in examples]
    snippets = [item.snippet for example in examples for item in example.context]
    levels = Counter(example.level for example in examples)
    return {
        "examples": len(examples),
        "repositories": len({example.repo_name for example in examples}),
        "mean_candidates": mean(candidates),
        "median_candidates": median(candidates),
        "snippet_occurrences": len(snippets),
        "mean_snippet_tokens": (
            mean(count_tokens(text, tokenizer) for text in snippets) if snippets else None
        ),
        "mean_snippet_lines": mean(len(text.splitlines()) for text in snippets)
        if snippets
        else None,
        "mean_prefix_tokens": mean(
            count_tokens(example.cropped_code, tokenizer) for example in examples
        ),
        "mean_target_tokens": mean(
            count_tokens(example.next_line, tokenizer) for example in examples
        ),
        "level_shares": {level: count / len(examples) for level, count in sorted(levels.items())},
    }


def context_usage(paths: list[Path], ids: list[str], exclude_methods: list[str] = ()) -> list[dict]:
    """Average each observed method/budget over the exact sample once.

    Files must describe a single compatible experiment family/model. Identical
    duplicate costs collapse; conflicting costs fail rather than get averaged.
    Every observed method/budget must cover the entire requested sample, except
    methods named in exclude_methods, whose rows are ignored (e.g. arms that
    were only run on part of a pooled sample).
    """
    wanted = set(ids)
    if not wanted or len(wanted) != len(ids):
        raise ValueError("Provide nonempty, unique sample IDs.")
    excluded = list(exclude_methods)
    if (
        not isinstance(exclude_methods, (list, tuple))
        or any(not isinstance(method, str) or not method for method in excluded)
        or len(set(excluded)) != len(excluded)
    ):
        raise ValueError("exclude_methods must be a list of unique nonempty strings.")
    groups: dict[tuple[str, int], dict[str, int]] = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    key = row["example_id"]
                    if key not in wanted or row["method"] in excluded:
                        continue
                    method, budget, tokens = row["method"], row["budget"], row["context_tokens"]
                    if not isinstance(method, str) or not method:
                        raise ValueError("method must be a nonempty string")
                    if type(budget) is not int or budget < 0:
                        raise ValueError("budget must be a nonnegative integer")
                    if type(tokens) is not int or not 0 <= tokens <= budget:
                        raise ValueError("context_tokens must be an integer within budget")
                    if method == "none" and tokens != 0:
                        raise ValueError("none must use zero context tokens")
                    group = groups[method, budget]
                    if key in group and group[key] != tokens:
                        raise ValueError(f"conflicting context costs: {key}/{method}/{budget}")
                    group[key] = tokens
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if paths and not groups:
        raise ValueError("Prediction files contain no rows for the requested sample.")
    result = []
    for (method, budget), values in sorted(groups.items()):
        missing = wanted - values.keys()
        if missing:
            raise ValueError(f"{method}/{budget}: missing {len(missing)} sample predictions")
        result.append(
            {
                "method": method,
                "budget": budget,
                "examples": len(values),
                "mean_context_tokens": mean(values.values()),
            }
        )
    return result


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def tables(splits: list[dict]) -> tuple[str, str]:
    """Render compact tables with splits as columns and measurements as rows."""
    names = [latex_escape(split["name"]) for split in splits]
    lines = [r"\begin{tabular}{l" + "r" * len(splits) + "}", r"\hline"]
    lines.append("Statistic & " + " & ".join(names) + r" \\")
    lines.append(r"\hline")
    fields = [
        ("Repositories", "repositories"),
        ("Examples", "examples"),
        ("Candidates (mean)", "mean_candidates"),
        ("Candidates (median)", "median_candidates"),
        ("Snippet tokens (mean)", "mean_snippet_tokens"),
        ("Snippet lines (mean)", "mean_snippet_lines"),
        ("Prefix tokens (mean)", "mean_prefix_tokens"),
        ("Target tokens (mean)", "mean_target_tokens"),
    ]
    for label, key in fields:
        values = [split["statistics"][key] for split in splits]
        cells = ["--" if value is None else f"{value:.2f}" for value in values]
        if key in {"repositories", "examples"}:
            cells = [str(value) for value in values]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    levels = sorted({level for split in splits for level in split["statistics"]["level_shares"]})
    for level in levels:
        shares = [100 * split["statistics"]["level_shares"].get(level, 0) for split in splits]
        lines.append(
            "Level "
            + latex_escape(level)
            + r" (\%) & "
            + " & ".join(f"{share:.2f}" for share in shares)
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    usage = [
        r"\begin{tabular}{llrrr}",
        r"\hline",
        r"Split & Method & Budget & Examples & Mean tokens \\",
        r"\hline",
    ]
    for split in splits:
        for row in split["context_usage"]:
            usage.append(
                f"{latex_escape(split['name'])} & {latex_escape(row['method'])} & "
                f"{row['budget']} & {row['examples']} & {row['mean_context_tokens']:.2f} " + r"\\"
            )
    usage.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n", "\n".join(usage) + "\n"


def build_report(manifest_path: Path, tokenizer: Any) -> dict:
    """Load explicitly named datasets/samples; resolve paths beside the manifest."""
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    names = [split["name"] for split in manifest["splits"]]
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Provide named splits.")
    if len(set(names)) != len(names):
        raise ValueError("Split names must be unique.")
    loaded = {}
    result = []
    for spec in manifest["splits"]:
        dataset = spec["dataset"]
        if dataset == "repobench":
            revision = spec["revision"]
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                raise ValueError("RepoBench requires a pinned 40-character dataset revision.")
            key = (dataset, spec["split"], revision)
            if key not in loaded:
                loaded[key] = repobench.load_examples(split=spec["split"], revision=revision)
        elif dataset == "crosscodeeval":
            key = (dataset, str((base / spec["path"]).resolve()))
            if key not in loaded:
                loaded[key] = crosscodeeval.load_examples(key[1])
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
        ids = []
        if not spec["samples"]:
            raise ValueError("Every split needs explicit frozen sample files.")
        for sample in spec["samples"]:
            values = json.loads((base / sample).read_text(encoding="utf-8"))
            if not isinstance(values, list):
                raise ValueError("Sample files must contain JSON lists of IDs.")
            ids.extend(values)
        examples = select_examples(loaded[key], ids)
        paths = set()
        for pattern in spec.get("predictions", []):
            matches = glob.glob(str(base / pattern))
            if not matches:
                raise ValueError(f"Prediction pattern matched no files: {pattern}")
            paths.update(Path(path).resolve() for path in matches)
        result.append(
            {
                "name": spec["name"],
                "source": spec,
                "prediction_files": [str(path) for path in sorted(paths)],
                "statistics": describe(examples, tokenizer),
                "context_usage": context_usage(sorted(paths), ids, spec.get("exclude_methods", [])),
            }
        )
    return {
        "tokenizer": manifest["tokenizer"],
        "tokenizer_commit": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "definitions": {
            "tokens": "No special tokens; original field whitespace preserved.",
            "snippets": "Candidate occurrences, not unique snippets; empty means are null.",
            "lines": "Python splitlines; empty text has zero lines.",
            "prefix": "cropped_code only; excludes separate import_statement.",
            "levels": "Observed level shares, including unknown for CrossCodeEval.",
            "context_usage": (
                "Observed token costs; every listed arm covers the entire sample. "
                "Methods in a split's exclude_methods are omitted."
            ),
        },
        "splits": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/report/tables"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(**manifest["tokenizer"])
    report = build_report(args.manifest, tokenizer)
    stats_table, usage_table = tables(report["splits"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset_stats.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "dataset_stats.tex").write_text(stats_table, encoding="utf-8")
    (args.output_dir / "context_tokens.tex").write_text(usage_table, encoding="utf-8")
    print(f"Wrote statistics for {len(report['splits'])} samples to {args.output_dir}")


if __name__ == "__main__":
    main()
