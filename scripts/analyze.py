"""Turn the run directories into report data: results.json, CSV tables, and LaTeX tables.

Usage: python scripts/analyze.py

Run this any time: it reports only what has finished, and lists what has not.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np

from rac.eval.stats import mcnemar_em, paired_bootstrap_es

OUT = Path("outputs/report")
RUNS = Path("outputs")
M1 = RUNS / "m1_n512" / "predictions.jsonl"
BUDGETS = [256, 512, 1024, 2048, 4096]
LABEL = {
    "none": "No context",
    "bm25_long": "BM25 long",
    "bm25_short": "BM25 short",
    "oracle_long": "Oracle (BM25 long)",
    "oracle_short": "Oracle (BM25 short)",
    "oracle": "Gold only (variant)",
    "signatures": "Signature map",
}
# shared model context methods (signatures TBD)
MODEL_METHODS = [
    "bm25_long",
    "bm25_short",
    "signatures",
    "oracle_long",
]

def read_rows(pattern):
    rows = []
    for path in sorted(RUNS.glob(f"{pattern}/predictions.jsonl")):
        complete = (path.parent / "summary.json").exists()
        if complete:
            rows += [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def index(rows):
    """{(method, budget): {example_id: row}}; `none` is copied to every budget missing it."""
    table = collections.defaultdict(dict)
    for row in rows:
        table[row["method"], row["budget"]][row["example_id"]] = row
    return table

def get_baseline(table, ids, budgets=BUDGETS):
    """Return the first complete no-context cell."""
    for budget in budgets:
        cell = table.get(("none", budget))
        if cell and all(i in cell for i in ids):
            return cell

    raise ValueError("No complete no-context baseline found")

def bootstrap_mean(values, n_boot=10_000, seed=0):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def method_row(cell, baseline, ids):
    rows = [cell[i] for i in ids]
    em = [r["em"] for r in rows]
    es = [r["es"] for r in rows]
    seconds = [r["gen_seconds"] for r in rows]
    tokens = [r["context_tokens"] for r in rows]
    result = {
        "n": len(ids),
        "em_pct": bootstrap_mean([100.0 * x for x in em]),
        "es": bootstrap_mean(es),
        "median_seconds": st.median(seconds),
        "median_seconds_ci": [
            float(x)
            for x in np.percentile(
                np.median(
                    np.asarray(seconds)[
                        np.random.default_rng(0).integers(0, len(seconds), (2000, len(seconds)))
                    ],
                    axis=1,
                ),
                [2.5, 97.5],
            )
        ],
        "mean_context_tokens": st.mean(tokens),
        "median_context_tokens": st.median(tokens),
        "empty_predictions": sum(not r["prediction"].strip() for r in rows),
    }
    if baseline is not None:
        base = [baseline[i] for i in ids]
        wins = sum(r["em"] and not b["em"] for r, b in zip(rows, base, strict=True))
        losses = sum(b["em"] and not r["em"] for r, b in zip(rows, base, strict=True))
        result["es_vs_none"] = paired_bootstrap_es(es, [b["es"] for b in base])
        result["em_vs_none_p"] = mcnemar_em(em, [b["em"] for b in base])
        result["em_wins"], result["em_losses"] = wins, losses
        gain = result["es_vs_none"][0]
        mean_tokens = result["mean_context_tokens"]
        result["es_gain_per_1k_tokens"] = 1000 * gain / mean_tokens if mean_tokens else None
        changed = sum(r["prediction"] != b["prediction"] for r, b in zip(rows, base, strict=True))
        result["prediction_changed"] = changed
    return result


def sweep(table, ids, budgets=BUDGETS):
    """Every method x budget against the same-example no-context run, Holm-corrected per budget."""
    results = {}
    none = next((table["none", b] for b in budgets if ("none", b) in table), None)
    methods = sorted({m for m, _ in table if m != "none"}, key=list(LABEL).index)
    for budget in budgets:
        cells = {}
        for method in methods:
            cell = table.get((method, budget))
            if cell and all(i in cell for i in ids):
                cells[method] = method_row(cell, none, ids)
        if cells:
            adjusted = holm([c["em_vs_none_p"] for c in cells.values()])
            for cell, p in zip(cells.values(), adjusted, strict=True):
                cell["em_vs_none_p_holm"] = p
            results[budget] = cells
    if none:
        results["none"] = method_row(none, None, ids)
    return results


def pairs(table, ids, comparisons):
    results = []
    for (a, budget_a), (b, budget_b) in comparisons:
        cell_a, cell_b = table.get((a, budget_a)), table.get((b, budget_b))
        if not cell_a or not cell_b or not all(i in cell_a and i in cell_b for i in ids):
            continue
        x, y = [cell_a[i] for i in ids], [cell_b[i] for i in ids]
        es = paired_bootstrap_es([r["es"] for r in x], [r["es"] for r in y])
        p = mcnemar_em([r["em"] for r in x], [r["em"] for r in y])
        results.append(
            {
                "a": a,
                "budget_a": budget_a,
                "b": b,
                "budget_b": budget_b,
                "n": len(ids),
                "es_diff": es,
                "em_p": p,
                "only_a": sum(r["em"] and not s["em"] for r, s in zip(x, y, strict=True)),
                "only_b": sum(s["em"] and not r["em"] for r, s in zip(x, y, strict=True)),
            }
        )
    return results


def selector_labels(table, ids, budgets):
    """Pass 2 labels per the plan: highest ES, ties to the option with fewest context tokens."""
    methods = ["none", "bm25_long", "bm25_short", "signatures"]
    labels = {}
    for i in ids:
        options = []
        none = next(table["none", b][i] for b in budgets if ("none", b) in table)
        options.append(("none", 0, none))
        for method in methods[1:]:
            for budget in budgets:
                cell = table.get((method, budget))
                if cell and i in cell:
                    options.append((method, budget, cell[i]))
        best = max(r["es"] for *_, r in options)
        winners = [o for o in options if o[2]["es"] == best]
        method, budget, row = min(winners, key=lambda o: (o[2]["context_tokens"], o[1]))
        labels[i] = {
            "method": method,
            "budget": budget,
            "es": row["es"],
            "em": row["em"],
            "tokens": row["context_tokens"],
            "tied_with_none": none["es"] == best,
            "none_strictly_best": sum(o[2]["es"] == best for o in options) == 1
            and none["es"] == best,
        }
    fixed = {}
    for method in methods[1:]:
        for budget in budgets:
            cell = table.get((method, budget))
            if cell and all(i in cell for i in ids):
                fixed[f"{method}@{budget}"] = st.mean(cell[i]["es"] for i in ids)
    best_fixed = max(fixed, key=fixed.get) if fixed else None
    return {
        "labels": labels,
        "counts": collections.Counter(
            f"{v['method']}@{v['budget']}" if v["method"] != "none" else "none"
            for v in labels.values()
        ).most_common(),
        "hindsight_es": st.mean(v["es"] for v in labels.values()),
        "hindsight_em_pct": 100 * st.mean(v["em"] for v in labels.values()),
        "hindsight_mean_tokens": st.mean(v["tokens"] for v in labels.values()),
        "best_fixed": best_fixed,
        "best_fixed_es": fixed.get(best_fixed),
        "none_is_a_best_choice": sum(v["tied_with_none"] for v in labels.values()),
        "none_strictly_best": sum(v["none_strictly_best"] for v in labels.values()),
    }


def by_level(table, method, budget, ids, examples):
    """ES and EM gain over no context by RepoBench length bucket."""
    order = ["2k", "4k", "8k", "12k", "16k", "24k", "32k", "64k", "128k"]
    none = next(table["none", b] for b in BUDGETS if ("none", b) in table)
    cell = table.get((method, budget))
    if not cell:
        return {}
    out = {}
    for level in order:
        chosen = [i for i in ids if examples[i].level == level]
        if len(chosen) >= 10:
            es, low, high = paired_bootstrap_es(
                [cell[i]["es"] for i in chosen], [none[i]["es"] for i in chosen]
            )
            out[level] = {
                "n": len(chosen),
                "none_es": st.mean(none[i]["es"] for i in chosen),
                "es_gain": es,
                "low": low,
                "high": high,
            }
    return out


def qualitative(table, ids, examples, method="bm25_long", budget=512):
    """Short, readable worked completions, chosen by rule so nothing is cherry-picked by hand."""
    none = next(table["none", b] for b in BUDGETS if ("none", b) in table)
    cell = table.get((method, budget))
    picks = {"fixed": [], "misled": [], "both_wrong_context_closer": []}
    if not cell:
        return picks
    for i in ids:
        ex, a, b = examples[i], cell[i], none[i]
        entry = {
            "example_id": i,
            "repo": ex.repo_name,
            "file": ex.file_path,
            "last_lines": "\n".join(ex.cropped_code.rstrip("\n").splitlines()[-4:]),
            "target": ex.next_line,
            "none": b["prediction"],
            "with_context": a["prediction"],
            "es_none": b["es"],
            "es_context": a["es"],
            "gold_identifier": ex.context[ex.gold_snippet_index].identifier,
            "gold_in_context": None,
        }
        if a["em"] and not b["em"]:
            picks["fixed"].append(entry)
        elif b["em"] and not a["em"]:
            picks["misled"].append(entry)
        elif not a["em"] and not b["em"] and a["es"] - b["es"] >= 25:
            picks["both_wrong_context_closer"].append(entry)
    return picks


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def latex_main_table(results, budget, path, caption, label):
    lines = [
        r"\begin{table}[t]",
        r"\begin{center}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{|l|c|c|c|c|}",
        r"\hline",
        r"Method & EM (\%) & ES & $\Delta$ES vs none & Time (s) \\",
        r"\hline\hline",
    ]

    def fmt(name, cell, delta):
        em, es = cell["em_pct"], cell["es"]
        return (
            f"{name} & {em[0]:.1f} [{em[1]:.1f}, {em[2]:.1f}]"
            f" & {es[0]:.1f} [{es[1]:.1f}, {es[2]:.1f}]"
            f" & {delta} & {cell['median_seconds']:.2f} \\\\"
        )

    lines.append(fmt("No context", results["none"], "--"))
    for method, cell in results[budget].items():
        d = cell["es_vs_none"]
        lines.append(fmt(LABEL[method], cell, f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"))
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\end{center}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def mib(text):
    """An nvidia-smi memory field as an int, or None where it printed [N/A] (Windows WDDM)."""
    try:
        return int(text.strip())
    except ValueError:
        return None


def gpu_by_run():
    """Peak GPU memory per run, from the sampler's clock times and the queue's start/done lines.

    A field nvidia-smi could not read is left out: total_mib or process_mib stays None for a run
    whose samples never carried a number.
    """
    log, samples = Path("outputs/progress.log"), Path("outputs/gpu.csv")
    if not log.exists() or not samples.exists():
        return {}

    def clock(text, state):
        h, m, s = (int(x) for x in text.split(":"))
        now = h * 3600 + m * 60 + s
        state["day"] += now < state["last"]
        state["last"] = now
        return now + 86400 * state["day"]

    spans, opened, state = {}, {}, {"day": 0, "last": 0}
    for line in log.read_text().splitlines():
        parts = line.split()
        when = clock(parts[0], state)
        if parts[1] == "start":
            opened[parts[2]] = when
        elif parts[1] == "done" and parts[2] in opened:
            spans[parts[2]] = (opened[parts[2]], when)
    peaks = {}
    state = {"day": 0, "last": 0}
    for line in samples.read_text().splitlines():
        fields = line.split(",", 3)
        if len(fields) < 4:
            continue
        when = clock(fields[0], state)
        total = mib(fields[1])
        per_process = [
            mib(app.rsplit(",", 1)[1])
            for app in fields[3].split(";")
            if "enpm703" not in app and app.count(",") == 2
        ]
        ours = sum(per_process) if None not in per_process else None
        for name, (start, stop) in spans.items():
            if start <= when <= stop:
                peak = peaks.setdefault(name, {"total_mib": None, "process_mib": None})
                for key, value in (("total_mib", total), ("process_mib", ours)):
                    if value is not None:
                        peak[key] = max(peak[key] or 0, value)
    return peaks


def latex_sweep_table(results, path, caption, label):
    """Delta ES against no context for every method and budget, in one column."""
    budgets = [b for b in BUDGETS if b in results]
    methods = [m for m in LABEL if any(m in results[b] for b in budgets)]
    lines = [
        r"\begin{table}[t]",
        r"\begin{center}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{|l|" + "c" * len(budgets) + "|}",
        r"\hline",
        "Method & " + " & ".join(str(b) for b in budgets) + r" \\",
        r"\hline\hline",
    ]
    for method in methods:
        cells = [
            f"{results[b][method]['es_vs_none'][0]:+.2f}" if method in results[b] else "--"
            for b in budgets
        ]
        lines.append(f"{LABEL[method]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\end{center}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def latex_model_table(small, large, budget, path, caption, label):
    lines = [
        r"\begin{table*}[t]",
        r"\begin{center}",
        r"\small",
        r"\begin{tabular}{llcccc}",
        r"\hline",
        r"Method & Model & EM (\%) & ES & "
        r"$\Delta$ES (95\% CI) & Time (s) \\",
        r"\hline",
    ]

    methods = ["none"] + [
        m for m in MODEL_METHODS
        if m in small.get(budget, {})
        and m in large.get(budget, {})
    ]

    for method in methods:
        for model, sweep_data in (
            ("1.3B", small),
            ("5.7B", large),
        ):
            cell = (
                sweep_data["none"]
                if method == "none"
                else sweep_data[budget][method]
            )

            delta = "--"

            if method != "none":
                d = cell["es_vs_none"]
                delta = (
                    f"{d[0]:+.2f} "
                    f"[{d[1]:+.2f}, {d[2]:+.2f}]"
                )

            lines.append(
                f"{LABEL[method]} & {model} & "
                f"{cell['em_pct'][0]:.1f} "
                f"[{cell['em_pct'][1]:.1f}, "
                f"{cell['em_pct'][2]:.1f}] & "
                f"{cell['es'][0]:.1f} "
                f"[{cell['es'][1]:.1f}, "
                f"{cell['es'][2]:.1f}] & "
                f"{delta} & "
                f"{cell['median_seconds']:.2f} \\\\"
            )

        lines.append(r"\hline")

    lines += [
        r"\end{tabular}",
        r"\end{center}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table*}",
    ]

    path.write_text("\n".join(lines) + "\n")


def compare_context_gains(small, large, ids):
    """Compare paired context gains between model sizes.

    Positive gain_diff means the larger model benefits more
    from repository context.
    """
    small_none = get_baseline(small, ids)
    large_none = get_baseline(large, ids)

    results = []

    for budget in BUDGETS:
        for method in MODEL_METHODS:
            small_cell = small.get((method, budget))
            large_cell = large.get((method, budget))

            if not small_cell or not large_cell:
                continue

            if not all(
                i in small_cell and i in large_cell
                for i in ids
            ):
                continue

            small_gains = np.array([
                small_cell[i]["es"] - small_none[i]["es"]
                for i in ids
            ])

            large_gains = np.array([
                large_cell[i]["es"] - large_none[i]["es"]
                for i in ids
            ])

            results.append({
                "method": method,
                "budget": budget,
                "n": len(ids),
                "gain_1p3b": bootstrap_mean(small_gains),
                "gain_5p7b": bootstrap_mean(large_gains),
                "gain_diff": bootstrap_mean(
                    large_gains - small_gains
                ),
            })

    return results


def write_model_comparison(report, path):
    small = report["sweep_500"]
    large = report["sweep_large_500"]
    rows = []

    for comparison in report["context_gain_comparison"]:
        method = comparison["method"]
        budget = comparison["budget"]

        s = small[budget][method]
        large = large[budget][method]

        rows.append([
            method,
            budget,
            comparison["n"],
            s["es"][0],
            large["es"][0],
            *comparison["gain_1p3b"],
            *comparison["gain_5p7b"],
            *comparison["gain_diff"],
            s["em_pct"][0],
            large["em_pct"][0],
            s["median_seconds"],
            large["median_seconds"],
            large["median_seconds"] / s["median_seconds"],
        ])

    header = [
        "method",
        "budget",
        "n",
        "es_1p3b",
        "es_5p7b",
        "gain_1p3b",
        "gain_1p3b_low",
        "gain_1p3b_high",
        "gain_5p7b",
        "gain_5p7b_low",
        "gain_5p7b_high",
        "gain_diff",
        "gain_diff_low",
        "gain_diff_high",
        "em_1p3b",
        "em_5p7b",
        "median_seconds_1p3b",
        "median_seconds_5p7b",
        "generation_time_ratio",
    ]

    write_csv(path, header, rows)


def checked_index(rows):
    """Validate model-analysis inputs without changing the shared index helper."""
    seen = set()
    for row in rows:
        key = (row["method"], row["budget"], row["example_id"])
        if key in seen:
            raise ValueError(f"Duplicate prediction: {key}")
        seen.add(key)
    return index(rows)



def read_large_rows():
    """Load completed 5.7B runs, including signatures, and reject duplicate predictions."""
    rows = read_rows("large500_n*") + read_rows("large_sig500_n*")
    checked_index(rows)
    return rows


def model_deliverables(report, small, large, ids):
    """Reproducible model comparison from local predictions, independent of dataset access."""
    checked_index(read_rows("s500_n*") + read_rows("sig500_n*"))
    checked_index(read_large_rows())
    OUT.mkdir(parents=True, exist_ok=True)
    tables = OUT / "tables"
    tables.mkdir(exist_ok=True)
    if len(ids) != len(set(ids)):
        raise ValueError("Frozen sample contains duplicate IDs")
    validation = []
    for name, table in (("1.3B", small), ("5.7B", large)):
        baseline = get_baseline(table, ids)
        for (method, budget), cell in sorted(table.items()):
            if set(cell) != set(ids):
                raise ValueError(f"{name}: unexpected example coverage in {method}@{budget}")
            if method == "none" and any(
                (cell[i]["prediction"], cell[i]["em"], cell[i]["es"])
                != (baseline[i]["prediction"], baseline[i]["em"], baseline[i]["es"])
                for i in ids
            ):
                raise ValueError(f"{name}: no-context predictions differ between budgets")
            validation.append(
                {
                    "model": name,
                    "method": method,
                    "budget": budget,
                    "n": len(cell),
                    "exact_sample_match": True,
                }
            )
    report["model_validation"] = validation
    report["context_gain_comparison"] = compare_context_gains(small, large, ids)
    comparisons = [
        ((a, b), (c, b))
        for b in BUDGETS
        for a, c in (
            ("bm25_long", "bm25_short"),
            ("bm25_long", "signatures"),
            ("bm25_short", "signatures"),
            ("oracle_long", "bm25_long"),
            ("oracle_long", "bm25_short"),
            ("oracle_long", "signatures"),
        )
    ]
    report["pairs_large_500"] = pairs(large, ids, comparisons)
    report["model_ranking_pairs"] = {
        "1.3B": pairs(small, ids, comparisons),
        "5.7B": report["pairs_large_500"],
    }
    report["gpu_by_run"] = gpu_by_run()
    write_model_comparison(report, tables / "model_comparison.csv")
    # Detailed per-budget tables preserve the existing N=512 table for compatibility.
    for budget in BUDGETS:
        if budget not in report["sweep_500"] or budget not in report["sweep_large_500"]:
            continue
        latex_model_table(
            report["sweep_500"],
            report["sweep_large_500"],
            budget,
            tables / f"table_model_n{budget}.tex",
            rf"Model comparison at $N={budget}$ on the same frozen 500 examples. "
            r"Brackets are 95\% bootstrap intervals; $\Delta$ES is paired "
            r"against each model's own baseline. Time is median generation seconds.",
            f"tab:model_n{budget}",
        )

    def fmt(d):
        return f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{rlccc}",
        r"\hline",
        r"$N$ & Method & $\Delta$ES 1.3B & $\Delta$ES 5.7B & Gain difference \\",
        r"\hline",
    ]
    md = [
        "# Model size comparison: completed 500-example runs",
        "",
        "## Scope and statistical method",
        "",
        "Both models use 4-bit quantization on the same frozen 500 cross_file_first examples. "
        "All observed cells match the frozen sample exactly; duplicate predictions are rejected. "
        "No-context predictions are checked for consistency wherever repeated. The 5.7B "
        "baseline at N=512 is reused across budgets; it has no cross-file context.",
        "",
        "ES uses the 0–100 scale. Intervals are percentile bootstrap intervals from 10,000 "
        "resamples of example IDs (seed 0). Gain difference is computed per example as "
        "(5.7B method − 5.7B baseline) − (1.3B method − 1.3B baseline), then bootstrapped. "
        "Intervals are pointwise, without adjustment across budgets or methods; examples are "
        "resampled individually, not by repository. An interval crossing zero does not "
        "establish equivalence.",
        "",
        "## Does context gain shrink or grow?",
        "",
        "| Budget | Method | Gain 1.3B (95% CI) | Gain 5.7B (95% CI) | Difference (95% CI) |",
        "|---:|---|---|---|---|",
    ]
    for c in report["context_gain_comparison"]:
        values = [fmt(c[k]) for k in ("gain_1p3b", "gain_5p7b", "gain_diff")]
        lines.append(f"{c['budget']} & {LABEL[c['method']]} & " + " & ".join(values) + r" \\")
        md.append(f"| {c['budget']} | {LABEL[c['method']]} | " + " | ".join(values) + " |")
    lines += [
        r"\hline\end{tabular}",
        r"\caption{Paired ES gains over each model's own no-context baseline on the same "
        r"500 examples. Brackets are pointwise 95\% bootstrap intervals (10,000 resamples). "
        r"Gain difference is 5.7B minus 1.3B.}",
        r"\label{tab:model_budget_gains}",
        r"\end{table*}",
    ]
    (tables / "table_model_budget_gains.tex").write_text("\n".join(lines) + "\n")
    diffs = report["context_gain_comparison"]
    significant = [c for c in diffs if c["gain_diff"][1] > 0 or c["gain_diff"][2] < 0]
    md += [
        "",
        f"Gain-difference intervals excluding zero: {len(significant)} of {len(diffs)}. "
        "These exploratory pointwise findings do not establish a general model-size effect.",
        "",
        *[f"- {LABEL[c['method']]} at N={c['budget']}: {fmt(c['gain_diff'])}."
          for c in significant],
        "",
        "For each method, budgets whose gain-difference interval includes zero: "
        + "; ".join(
            f"{LABEL[m]}: " + ", ".join(str(c['budget']) for c in diffs
                if c['method'] == m and c['gain_diff'][1] <= 0 <= c['gain_diff'][2])
            for m in MODEL_METHODS if any(c['method'] == m for c in diffs)) + ".",
        "",
        "## Does the method ranking hold?",
        "",
        "The oracle is a gold-informed reference, not a guaranteed bound per example. "
        "The following comparisons use the same 500 examples for each model.",
        "",
        "An interval containing zero does not establish equivalence, including short ~ signatures. "
        "The report's 2,000-example 1.3B ranking should not be assumed on this smaller sample.",
        "",
        *[f"- 5.7B {LABEL[a]} minus {LABEL[b]}: " + "; ".join(
            description + (", ".join(str(p['budget_a']) for p in
                report['model_ranking_pairs']['5.7B'] if p['a'] == a and p['b'] == b
                and predicate(p['es_diff'])) or "none")
            for description, predicate in (
                ("positive interval at N=", lambda d: d[1] > 0),
                ("negative interval at N=", lambda d: d[2] < 0),
                ("interval includes zero at N=", lambda d: d[1] <= 0 <= d[2]))) + "."
          for a, b in (("bm25_long", "bm25_short"), ("bm25_long", "signatures"),
                       ("bm25_short", "signatures"), ("oracle_long", "bm25_long"),
                       ("oracle_long", "bm25_short"), ("oracle_long", "signatures"))],
        "",
        "| Model | Budget | Comparison | ES difference (95% CI) |",
        "|---|---:|---|---|",
    ]
    ranking_rows = []
    for model, ps in report["model_ranking_pairs"].items():
        for p in ps:
            md.append(
                f"| {model} | {p['budget_a']} | {LABEL[p['a']]} − {LABEL[p['b']]} | "
                f"{fmt(p['es_diff'])} |"
            )
            ranking_rows.append([model, p["budget_a"], p["a"], p["b"], *p["es_diff"], p["em_p"]])
    write_csv(
        tables / "model_ranking_pairs.csv",
        ["model", "budget", "a", "b", "es_diff", "low", "high", "em_p_unadjusted"],
        ranking_rows,
    )
    md += [
        "",
        "## EM, generation time, and GPU memory",
        "",
        "Generation time is the recorded model.generate duration per completion, excluding "
        "retrieval and model loading. No-context is listed once per model. "
        "Timing ratios are descriptive; runs were sequential and conditions may differ. "
        "The new signature runs were collected in a later session, so timing and GPU-memory "
        "differences cannot be attributed to context representation alone.",
        "",
        "| Model | Budget | Method | EM % | Median generation seconds |",
        "|---|---:|---|---:|---:|",
    ]
    for model, key in (("1.3B", "sweep_500"), ("5.7B", "sweep_large_500")):
        s = report[key]
        base = s["none"]
        md.append(
            f"| {model} | — | No context | {base['em_pct'][0]:.1f} | {base['median_seconds']:.3f} |"
        )
        for b in BUDGETS:
            for m in MODEL_METHODS:
                if m in s.get(b, {}):
                    c = s[b][m]
                    md.append(
                        f"| {model} | {b} | {LABEL[m]} | {c['em_pct'][0]:.1f} | "
                        f"{c['median_seconds']:.3f} |"
                    )
    md += ["", "| 5.7B run | Peak sampled total GPU memory (MiB) |", "|---|---:|"]
    memory_rows = []
    for prefix in ("large500", "large_sig500"):
        for b in BUDGETS:
            run = f"{prefix}_n{b}"
            peak = report["gpu_by_run"].get(run, {})
            memory_rows.append([run, b, peak.get("total_mib"), peak.get("process_mib")])
            md.append(f"| {run} | {peak.get('total_mib') or 'unavailable'} |")
    write_csv(tables / "model_gpu_memory.csv",
              ["run", "budget", "total_mib", "process_mib"], memory_rows)
    row_end = chr(92) * 2
    gpu_tex = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\begin{tabular}{lrr}",
        r"\hline Run & $N$ & Peak total GPU (MiB) " + row_end,
        r"\hline",
    ]
    gpu_tex += [
        f"{'Signatures' if run.startswith('large_sig') else 'Core'} & {b} & "
        f"{total if total is not None else '--'} " + row_end
        for run, b, total, _ in memory_rows
    ]
    gpu_tex += [
        r"\hline\end{tabular}",
        r"\caption{5.7B peak sampled total GPU usage during each run, including other "
        r"applications. Process memory is unavailable; these are not isolated model "
        r"VRAM requirements.}",
        r"\label{tab:model_gpu_memory}",
        r"\end{table}",
    ]
    (tables / "table_model_gpu_memory.tex").write_text("\n".join(gpu_tex) + "\n")
    md += [
        "",
        "Memory is the maximum sampled nvidia-smi total usage during each run's start/done "
        "interval, including other apps. Process memory is unavailable under Windows WDDM. "
        "These measurements do not establish isolated VRAM requirements or prove the model fits "
        "within 8 GiB. Sampling may miss transient peaks.",
        "",
        "## Deliverables and reproduction",
        "",
        "Run `python scripts/analyze.py --models-only` then `python scripts/figures.py` "
        "from the repository root. This path needs local predictions, not the dataset or a GPU. "
        "The default analysis command also regenerates these deliverables.",
        "",
        "- [All-budget gains table](tables/table_model_budget_gains.tex)",
        "- [Detailed comparison CSV](tables/model_comparison.csv)",
        "- [Ranking comparisons](tables/model_ranking_pairs.csv)",
        "- [GPU measurements](tables/model_gpu_memory.csv)",
        "- [Paired gains figure](figures/fig16_model_delta.png)",
        "- [EM comparison](figures/fig17_model_em.png)",
        "- [Generation time comparison](figures/fig18_model_time.png)",
        "- [Difference in context gains](figures/fig19_model_gain_difference.png)",
        "",
        "Each new figure has PDF, PNG, and a LaTeX inclusion snippet alongside it. "
        "Detailed LaTeX tables are in tables/table_model_n{budget}.tex. "
        "For inclusion from docs/report, set \\graphicspath to the generated figures directory, "
        "or adjust the snippet's image path. The main report source is unchanged.",
    ]
    (OUT / "model_size_findings.md").write_text("\n".join(md) + "\n", encoding="utf-8")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-only",
        action="store_true",
        help="Analyze model sizes using local predictions only (no dataset load).",
    )
    args = parser.parse_args()
    if args.models_only:
        report_path = OUT / "results.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        ids = json.loads(Path("data/samples/cff_500_seed0.json").read_text())
        small = checked_index(read_rows("s500_n*") + read_rows("sig500_n*"))
        large = checked_index(read_large_rows())
        report["sweep_500"] = sweep(small, ids)
        report["sweep_large_500"] = sweep(large, ids)
        model_deliverables(report, small, large, ids)
        report_path.write_text(json.dumps(report, indent=1, default=str))
        return
    
    from rac.data.repobench import load_examples

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    revision = "8a7cf0c8942cc1aa066bf261839650ac55a2ff79"
    all_first = {e.example_id: e for e in load_examples("cross_file_first", revision)}
    ids_500 = json.loads(Path("data/samples/cff_500_seed0.json").read_text())
    report = {"status": {}}

    core_rows = read_rows("s500_n*") + read_rows("sig500_n*")
    core = index(core_rows)

    # Determinism: the same config and examples as the Milestone run.
    repro = {}
    if M1.exists():
        m1 = index(json.loads(line) for line in M1.read_text().splitlines())
        for key in m1:
            if key in core:
                same = sum(m1[key][i]["prediction"] == core[key][i]["prediction"] for i in ids_500)
                repro[f"{key[0]}@{key[1]}"] = {"identical": same, "of": len(ids_500)}
    report["determinism_vs_m1"] = repro

    report["sweep_500"] = sweep(core, ids_500)

    budgets_done = [b for b in BUDGETS if b in report["sweep_500"]]
    compare = []
    for budget in budgets_done:
        compare += [
            (("bm25_long", budget), ("bm25_short", budget)),
            (("oracle", budget), ("bm25_long", budget)),
            (("oracle_long", budget), ("bm25_long", budget)),
            (("oracle_short", budget), ("bm25_short", budget)),
            (("signatures", budget), ("bm25_long", budget)),
            (("signatures", budget), ("bm25_short", budget)),
        ]
    for method in ("bm25_long", "bm25_short", "oracle_long"):
        for low, high in zip(budgets_done, budgets_done[1:], strict=False):
            compare.append(((method, high), (method, low)))
    report["pairs_500"] = pairs(core, ids_500, compare)
    if budgets_done:
        report["levels_bm25_long"] = {
            str(b): by_level(core, "bm25_long", b, ids_500, all_first) for b in budgets_done
        }
        report["selector_500"] = selector_labels(core, ids_500, budgets_done)
        report["qualitative"] = qualitative(core, ids_500, all_first)

    # Other samples and models, if they have finished.
    extra_ids = Path("data/samples/cff_extra1500_seed1.json")
    if extra_ids.exists():
        extra_rows = read_rows("extra1500_n*") + read_rows("sigextra1500_n*")
        if extra_rows:
            ids_extra = json.loads(extra_ids.read_text())
            ids_2000 = ids_500 + ids_extra
            union = index(core_rows + extra_rows)
            report["sweep_2000"] = sweep(union, ids_2000)
            report["sweep_extra_only"] = sweep(index(extra_rows), ids_extra)
            report["levels_2000"] = {
                str(b): by_level(union, "bm25_long", b, ids_2000, all_first) for b in (512, 2048)
            }
            report["levels_extra_only"] = {
                str(b): by_level(union, "bm25_long", b, ids_extra, all_first) for b in (512, 2048)
            }
            report["pairs_2000"] = pairs(
                union,
                ids_2000,
                [
                    c
                    for b in BUDGETS
                    for c in (
                        (("bm25_long", b), ("bm25_short", b)),
                        (("oracle_long", b), ("bm25_long", b)),
                        (("signatures", b), ("bm25_long", b)),
                        (("signatures", b), ("bm25_short", b)),
                    )
                ],
            )
    rand_rows = read_rows("rand500_n512")
    if rand_rows:
        ids = json.loads(Path("data/samples/crf_500_seed0.json").read_text())
        report["sweep_random_500"] = sweep(index(rand_rows), ids, budgets=[512])
    large_rows = read_large_rows()
    if large_rows:
        large = index(large_rows)
        report["sweep_large_500"] = sweep(large, ids_500)
        cross = []
        for (method, budget), cell in large.items():
            small = core.get((method, budget))
            if small and all(
                i in cell and i in small for i in ids_500
            ):
                es = paired_bootstrap_es(
                    [cell[i]["es"] for i in ids_500], [small[i]["es"] for i in ids_500]
                )
                cross.append(
                    {
                        "method": method,
                        "budget": budget,
                        "es_large_minus_small": es,
                        "em_p": mcnemar_em(
                            [cell[i]["em"] for i in ids_500], [small[i]["em"] for i in ids_500]
                        ),
                    }
                )
        report["large_vs_small"] = cross
        report["pairs_large_500"] = pairs(
            large,
            ids_500,
            [
                ((a, b), (c, b))
                for b in BUDGETS
                for a, c in (
                    ("bm25_long", "bm25_short"),
                    ("bm25_long", "signatures"),
                    ("bm25_short", "signatures"),
                    ("oracle_long", "bm25_long"),
                    ("oracle_long", "bm25_short"),
                    ("oracle_long", "signatures"),
                )
            ],
        )
        report["context_gain_comparison"] = compare_context_gains(
            core, large, ids_500
        )
        report["status"]["budgets_done_large_500"] = [
            b for b in BUDGETS
            if b in report["sweep_large_500"]
        ]

    gpu = Path("outputs/gpu.csv")
    if gpu.exists():
        used = [
            mib(line.split(",")[1]) for line in gpu.read_text().splitlines() if line.count(",") >= 2
        ]
        used = [u for u in used if u is not None]
        report["gpu_total_used_mib_peak"] = max(used) if used else None
    report["gpu_by_run"] = gpu_by_run()
    report["status"]["budgets_done_500"] = budgets_done
    report["status"]["runs_complete"] = sorted(p.parent.name for p in RUNS.glob("*/summary.json"))
    if large_rows:
        model_deliverables(report, core, large, ids_500)
    (OUT / "results.json").write_text(json.dumps(report, indent=1, default=str))

    # Flat tables for the report authors.
    rows = []
    for sweep_name in (
        "sweep_500",
        "sweep_extra_only",
        "sweep_2000",
        "sweep_large_500",
        "sweep_random_500",
    ):
        for budget, cells in report.get(sweep_name, {}).items():
            if budget == "none":
                c = cells
                rows.append(
                    [
                        sweep_name,
                        "none",
                        "",
                        c["n"],
                        *[round(x, 3) for x in c["em_pct"]],
                        *[round(x, 3) for x in c["es"]],
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        round(c["median_seconds"], 3),
                        0,
                        "",
                        c["empty_predictions"],
                    ]
                )
                continue
            for method, c in cells.items():
                d = c["es_vs_none"]
                rows.append(
                    [
                        sweep_name,
                        method,
                        budget,
                        c["n"],
                        *[round(x, 3) for x in c["em_pct"]],
                        *[round(x, 3) for x in c["es"]],
                        *[round(x, 3) for x in d],
                        round(c["em_vs_none_p"], 5),
                        round(c["em_vs_none_p_holm"], 5),
                        c["em_wins"],
                        c["em_losses"],
                        round(c["median_seconds"], 3),
                        round(c["mean_context_tokens"], 1),
                        round(c["es_gain_per_1k_tokens"], 3),
                        c["empty_predictions"],
                    ]
                )
    write_csv(
        OUT / "tables" / "all_results.csv",
        [
            "experiment",
            "method",
            "budget",
            "n",
            "em_pct",
            "em_low",
            "em_high",
            "es",
            "es_low",
            "es_high",
            "es_vs_none",
            "es_vs_none_low",
            "es_vs_none_high",
            "em_p",
            "em_p_holm",
            "em_wins",
            "em_losses",
            "median_seconds",
            "mean_context_tokens",
            "es_gain_per_1k_tokens",
            "empty_predictions",
        ],
        rows,
    )
    if 512 in report["sweep_500"] and "none" in report["sweep_500"]:
        latex_main_table(
            report["sweep_500"],
            512,
            OUT / "tables" / "table_n512.tex",
            "Results at $N=512$ on the frozen sample of 500 \\texttt{cross\\_file\\_first} "
            "examples with "
            "DeepSeek-Coder-1.3B. Brackets are 95\\% bootstrap intervals; $\\Delta$ES is paired "
            "against no context on the same examples. Oracle places the gold snippet first, "
            "then fills "
            "the budget with the named BM25 rule; the gold-only variant stops after the gold "
            "snippet. Time is median generation seconds.",
            "tab:n512",
        )
    if budgets_done:
        latex_sweep_table(
            report["sweep_500"],
            OUT / "tables" / "table_sweep.tex",
            r"Paired $\Delta$ES against no context by budget $N$ on the frozen sample of 500 "
            r"\texttt{cross\_file\_first} examples with DeepSeek-Coder-1.3B.",
            "tab:sweep",
        )
    if report.get("sweep_2000"):
        latex_sweep_table(
            report["sweep_2000"],
            OUT / "tables" / "table_sweep_n2000.tex",
            r"Paired $\Delta$ES against no context by budget $N$ on 2,000 "
            r"\texttt{cross\_file\_first} examples (the frozen 500 plus 1,500 more) with "
            r"DeepSeek-Coder-1.3B.",
            "tab:sweep2000",
        )
    if report.get("sweep_large_500"):
        latex_sweep_table(
            report["sweep_large_500"],
            OUT / "tables" / "table_sweep_5p7b.tex",
            r"Paired $\Delta$ES against no context by budget $N$ with DeepSeek-Coder-5.7B "
            r"(500 examples).",
            "tab:sweep5p7",
        )
        write_model_comparison(
            report,
            OUT / "tables" / "model_comparison.csv",
        )
    if (
        512 in report["sweep_500"]
        and 512 in report.get("sweep_large_500", {})
    ):
        latex_model_table(
            report["sweep_500"],
            report["sweep_large_500"],
            512,
            OUT / "tables" / "table_model_comparison.tex",
            r"Model comparison at budget $N=512$ on the frozen sample of 500 "
            r"\texttt{cross\_file\_first} examples with DeepSeek-Coder-1.3B and "
            r"DeepSeek-Coder-5.7B. $\Delta$ES is paired against each model's "
            r"own no-context baseline. Time is median generation time per example.",
            "tab:model_comparison"
        )
    print("budgets done:", budgets_done, "runs:", report["status"]["runs_complete"])


if __name__ == "__main__":
    main()
