"""Paired held-out CrossCodeEval analysis, separate from RepoBench report data.

Usage: python scripts/analyze_crosscodeeval.py
Requires completed outputs/cce_n{512,4096}; no dataset download or GPU is needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

import yaml

from rac.eval.stats import mcnemar_em, paired_bootstrap_es

BUDGETS = (512, 4096)


def analyze_run(run_dir, ids, budget):
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    if (
        config["model"] != {"name": "deepseek-ai/deepseek-coder-1.3b-base", "quant": "4bit"}
        or config["data"]["dataset"] != "crosscodeeval"
        or config["methods"] != ["none", "bm25_long"]
        or config["budgets"] != [budget]
    ):
        raise ValueError(f"{run_dir}: unexpected model, dataset, methods, or budget")
    summary = json.loads((run_dir / "summary.json").read_text())
    expected = {
        "num_examples": len(ids),
        "num_methods": 2,
        "num_budgets": 1,
        "total_predictions": 2 * len(ids),
    }
    if summary != expected:
        raise ValueError(f"{run_dir}: unexpected summary {summary}")
    table = {"none": {}, "bm25_long": {}}
    for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        method, example_id = row["method"], row["example_id"]
        if method not in table or row["budget"] != budget:
            raise ValueError(f"{run_dir}: unexpected method/budget")
        if example_id in table[method]:
            raise ValueError(f"{run_dir}: duplicate prediction {method}/{example_id}")
        if (
            not isinstance(row["em"], bool)
            or not isinstance(row["prediction"], str)
            or not 0 <= row["es"] <= 100
            or not math.isfinite(row["gen_seconds"])
            or row["gen_seconds"] < 0
            or not 0 <= row["context_tokens"] <= budget
            or (method == "none" and row["context_tokens"] != 0)
        ):
            raise ValueError(f"{run_dir}: invalid metrics for {method}/{example_id}")
        table[method][example_id] = row
    if any(set(cell) != set(ids) for cell in table.values()):
        raise ValueError(f"{run_dir}: predictions do not match the frozen sample")
    metrics = {}
    for method, cell in table.items():
        rows = [cell[i] for i in ids]
        metrics[method] = {
            "n": len(ids),
            "em_pct": 100 * st.mean(r["em"] for r in rows),
            "es": st.mean(r["es"] for r in rows),
            "median_gen_seconds": st.median(r["gen_seconds"] for r in rows),
            "mean_context_tokens": st.mean(r["context_tokens"] for r in rows),
        }
    base, context = ([table[m][i] for i in ids] for m in ("none", "bm25_long"))
    paired = {
        "es_gain": paired_bootstrap_es(
            [r["es"] for r in context], [r["es"] for r in base], n_boot=10_000, seed=0
        ),
        "em_gain_pp": metrics["bm25_long"]["em_pct"] - metrics["none"]["em_pct"],
        "em_mcnemar_p": mcnemar_em([r["em"] for r in context], [r["em"] for r in base]),
        "em_wins": sum(r["em"] and not b["em"] for r, b in zip(context, base, strict=True)),
        "em_losses": sum(b["em"] and not r["em"] for r, b in zip(context, base, strict=True)),
    }
    return {"budget": budget, "metrics": metrics, "paired": paired}, table


def analyze(outputs, ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Frozen sample must contain unique, nonempty IDs")
    results, tables = [], []
    for budget in BUDGETS:
        result, table = analyze_run(outputs / f"cce_n{budget}", ids, budget)
        resource_path = outputs / f"cce_n{budget}_resources.json"
        result["resources"] = (
            json.loads(resource_path.read_text()) if resource_path.exists() else {}
        )
        results.append(result)
        tables.append(table)
    # Exact EM tests form a two-budget family; ES intervals remain pointwise.
    running = 0.0
    for rank, result in enumerate(sorted(results, key=lambda r: r["paired"]["em_mcnemar_p"])):
        running = max(running, min(1.0, (len(results) - rank) * result["paired"]["em_mcnemar_p"]))
        result["paired"]["em_mcnemar_p_holm"] = running
    identical = sum(
        all(
            tables[0]["none"][i][key] == tables[1]["none"][i][key]
            for key in ("prediction", "em", "es")
        )
        for i in ids
    )
    return {
        "dataset": "CrossCodeEval Python BM25 RG-1",
        "n": len(ids),
        "model": "deepseek-ai/deepseek-coder-1.3b-base",
        "quant": "4bit",
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 0,
        "baseline_identical_across_budgets": identical == len(ids),
        "baseline_identical_count": identical,
        "runs": results,
    }


def write_report(report, destination):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    flat = []
    lines = [
        "# CrossCodeEval held-out results",
        "",
        f"DeepSeek-Coder-1.3B-Base, 4-bit, on the frozen {report['n']} Python examples. "
        "Candidates are the official reference-free BM25 RG-1 pool; our BM25 method "
        "reranks these chunks rather than searching the original repositories.",
        "",
        "Scores use the project's existing metrics: EM compares whitespace-separated "
        "tokens, and ES is RapidFuzz ratio on raw strings on the 0-100 scale.",
        "",
        "ES gain is BM25 long minus no context, paired by task ID, with 10,000 "
        "example-level bootstrap resamples (seed 0), and pointwise 95% percentile "
        "intervals. EM uses exact McNemar tests, Holm-adjusted across the two budgets. "
        "An interval containing zero does not establish equivalence.",
        "",
        f"No-context predictions and scores match across budgets on "
        f"{report['baseline_identical_count']}/{report['n']} examples.",
        "",
        "| N | Method | EM % | ES | ES gain [95% CI] | Median generation s |",
        "|---:|---|---:|---:|---|---:|",
    ]
    latex = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\begin{tabular}{rlrrrr}",
        r"\hline $N$ & Method & EM (\%) & ES & $\Delta$ES (95\% CI) & Time (s) " + chr(92) * 2,
        r"\hline",
    ]
    for run in report["runs"]:
        budget, paired = run["budget"], run["paired"]
        for method, metrics in run["metrics"].items():
            delta = paired["es_gain"] if method == "bm25_long" else None
            gain = f"{delta[0]:+.2f} [{delta[1]:+.2f}, {delta[2]:+.2f}]" if delta else "--"
            name = "BM25 long" if method == "bm25_long" else "No context"
            values = [
                budget,
                name,
                f"{metrics['em_pct']:.1f}",
                f"{metrics['es']:.2f}",
                gain,
                f"{metrics['median_gen_seconds']:.3f}",
            ]
            lines.append("| " + " | ".join(map(str, values)) + " |")
            latex.append(" & ".join(map(str, values)) + " " + chr(92) * 2)
            flat.append(
                {
                    "budget": budget,
                    "method": method,
                    **metrics,
                    "es_gain": delta[0] if delta else "",
                    "es_gain_low": delta[1] if delta else "",
                    "es_gain_high": delta[2] if delta else "",
                    **{k: v if delta else "" for k, v in paired.items() if k != "es_gain"},
                }
            )
    latex += [
        r"\hline\end{tabular}",
        rf"\caption{{Held-out CrossCodeEval Python on {report['n']} frozen examples with 4-bit "
        r"DeepSeek-Coder-1.3B. Gains are paired against no context; intervals are pointwise "
        r"95\% bootstrap intervals. Time is median generation seconds per example.}",
        r"\label{tab:crosscodeeval}",
        r"\end{table*}",
    ]
    (destination / "table_crosscodeeval.tex").write_text("\n".join(latex) + "\n")
    with (destination / "paired_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    lines += ["", "## Paired tests and resource measurements", ""]
    for run in report["runs"]:
        paired, resources = run["paired"], run["resources"]
        low, high = paired["es_gain"][1:]
        es_finding = (
            "The ES interval is entirely positive."
            if low > 0
            else "The ES interval is entirely negative."
            if high < 0
            else "The ES interval includes zero."
        )
        lines += [
            f"- N={run['budget']}: EM gain {paired['em_gain_pp']:+.2f} percentage points; "
            f"wins/losses {paired['em_wins']}/{paired['em_losses']}; "
            f"McNemar p={paired['em_mcnemar_p']:.5g}, "
            f"Holm p={paired['em_mcnemar_p_holm']:.5g}.",
            f"  Peak sampled total GPU memory: "
            f"{resources.get('peak_sampled_total_gpu_mib', 'unavailable')} MiB. "
            f"GPU model, capacity (MiB), driver: {resources.get('hardware', 'unavailable')}.",
            "  BM25 mean context tokens used: "
            f"{run['metrics']['bm25_long']['mean_context_tokens']:.1f}. {es_finding}",
        ]
    lines += [
        "",
        "GPU memory is total device usage, including other applications, sampled "
        "every 10 seconds. Process-specific VRAM is not measured. Generation timing "
        "excludes model loading, retrieval, and other end-to-end costs. "
        "Bootstrap samples are individual examples, not repository clusters.",
        "",
        "These results use a different benchmark from RepoBench and are not pooled with it. "
        "Both budgets reuse the same held-out sample; results are not independent replications.",
        "",
        "Reproduce: `python scripts/run_crosscodeeval.py` then "
        "`python scripts/analyze_crosscodeeval.py` from the repository root. "
        "Completed runs are skipped. Raw rows and predictions remain Git-ignored.",
    ]
    (destination / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--sample", type=Path, default=Path("data/samples/cce_500_seed0.json"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report/crosscodeeval"))
    args = parser.parse_args()
    report = analyze(args.outputs, json.loads(args.sample.read_text()))
    write_report(report, args.report_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
