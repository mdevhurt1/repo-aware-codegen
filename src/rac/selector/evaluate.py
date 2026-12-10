"""
Write the policy table and the Pareto figure: python -m rac.selector.evaluate outputs/.

Reads <root>/selector/dataset.json and every <root>/selector/training*/predictions.jsonl,
then writes

    <root>/selector/evaluation/policies.json       everything, for the report scripts
    <root>/report/tables/selector_policies.tex     the policy table
    <root>/report/figures/fig_selector_pareto.pdf  ES against tokens (and .png for review)

Run it any time: without selector output it reports the reference policies alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rac.selector.policy import (
    DEFAULT_LAMBDAS,
    DEFAULT_MATCHED_ARM,
    evaluate,
    load_dataset,
    load_predictions,
)

METHOD_LABEL = {
    "none": "No context",
    "bm25_long": "BM25 long",
    "bm25_short": "BM25 short",
    "signatures": "Signature map",
}
POLICY_LABEL = {"random_arm": "Random arm (expected)", "oracle_choice": "Per-example oracle"}

METHOD_COLOR = {"bm25_long": "#2a78d6", "bm25_short": "#eb6834", "signatures": "#1baf7a"}
METHOD_MARKER = {"bm25_long": "o", "bm25_short": "s", "signatures": "D"}
SELECTOR_COLORS = ["#7b3fb3", "#b5176e", "#8a6d1f", "#1f7a8c", "#c0392b", "#2c3e50"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _tex(text: str) -> str:
    return text.replace("_", r"\_")


def arm_label(arm: str) -> str:
    """bm25_long:512 -> BM25 long @512; none -> No context; unknown arms as written."""
    method, _, budget = arm.partition(":")
    label = METHOD_LABEL.get(method, _tex(method))
    return f"{label} @{budget}" if budget else label


def policy_table_tex(results: dict) -> str:
    """One row per reference policy and per selector: ES, tokens and the two headline numbers."""
    best = results["best_fixed_arm"]
    matched = results["matched_cost"]
    lines = [
        r"\begin{table}[t]",
        r"\begin{center}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{|l|c|c|c|c|}",
        r"\hline",
        r"Policy & ES & Tokens & ES at matched cost & $\Delta$ES vs best fixed \\",
        r"\hline\hline",
    ]
    for policy in results["reference"]:
        name = policy["name"]
        label = POLICY_LABEL.get(name) or arm_label(name)
        if name == best:
            label = rf"\textbf{{{label}}}"
        lines.append(f"{label} & {policy['es']:.1f} & {policy['tokens']:,.0f} & -- & -- \\\\")
    if results["selectors"]:
        lines.append(r"\hline")
    for name, selector in results["selectors"].items():
        zero = selector["curve"][0]
        versus = selector["vs_best_fixed"]["lambda_zero"]
        cost = selector["matched_cost"]
        matched_text = f"{cost['es']:.1f}" + ("" if cost["within_curve"] else r"$^{*}$")
        lines.append(
            f"{_tex(name)} ($\\lambda = 0$) & {zero['es']:.1f} & {zero['tokens']:,.0f}"
            f" & {matched_text}"
            f" & {versus['diff']:+.2f} [{versus['ci_low']:+.2f}, {versus['ci_high']:+.2f}] \\\\"
        )
    seeds = sorted({len(s["seeds"]) for s in results["selectors"].values()} - {1})
    seed_note = (
        f" Multi-seed selectors are means over {', '.join(map(str, seeds))} seeds." if seeds else ""
    )
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\end{center}",
        r"\caption{Policies on the "
        f"{results['n_examples']:,} examples, pooled over {results['n_folds']} repository-grouped "
        "test folds. Tokens are mean cross-file context tokens actually used. Matched cost is "
        f"the token level of {arm_label(matched['arm'])} ({matched['tokens']:,.0f} tokens); a "
        "selector's ES there is read off its $\\lambda$ sweep ($^{*}$: outside the sweep's "
        "token range). The last column is a paired bootstrap, 95\\% interval, of the selector "
        f"at $\\lambda = 0$ minus the best fixed arm (bold).{seed_note}}}",
        r"\label{tab:selector_policies}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def pareto_figure(results: dict, stem: Path) -> list[Path]:
    """Fixed arms as points, random and oracle as markers, each selector sweep as a curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = {
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "legend.frameon": False,
    }
    reference = {p["name"]: p for p in results["reference"]}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(3.25, 2.7), constrained_layout=True)
        seen_methods = set()
        for policy in results["reference"]:
            name = policy["name"]
            if name in POLICY_LABEL:
                continue
            method, _, budget = name.partition(":")
            color = METHOD_COLOR.get(method, INK)
            marker = METHOD_MARKER.get(method, "o")
            label = METHOD_LABEL.get(method, method) if method not in seen_methods else None
            seen_methods.add(method)
            ax.scatter(
                policy["tokens"],
                policy["es"],
                s=14,
                color=color,
                marker=marker,
                label=label,
                zorder=3,
                linewidths=0,
            )
            if budget:
                ax.annotate(
                    budget,
                    (policy["tokens"], policy["es"]),
                    textcoords="offset points",
                    xytext=(3, -7),
                    fontsize=5.5,
                    color=MUTED,
                )
        random_arm, oracle = reference["random_arm"], reference["oracle_choice"]
        ax.scatter(
            random_arm["tokens"],
            random_arm["es"],
            s=18,
            color=MUTED,
            marker="x",
            label="Random arm",
            zorder=3,
            linewidths=0.8,
        )
        ax.scatter(
            oracle["tokens"],
            oracle["es"],
            s=26,
            color=INK,
            marker="*",
            label="Per-example oracle",
            zorder=3,
            linewidths=0,
        )
        ax.axvline(
            results["matched_cost"]["tokens"],
            color=AXIS,
            linewidth=0.6,
            linestyle=(0, (1, 1.5)),
            zorder=1,
        )
        for i, (name, selector) in enumerate(results["selectors"].items()):
            color = SELECTOR_COLORS[i % len(SELECTOR_COLORS)]
            xs = [p["tokens"] for p in selector["curve"]]
            ys = [p["es"] for p in selector["curve"]]
            ax.plot(
                xs, ys, color=color, linewidth=1.0, marker=".", markersize=2.5, label=name, zorder=4
            )
            ax.scatter(xs[0], ys[0], s=16, color=color, marker="o", zorder=5, linewidths=0)
        ax.set_xlabel("Mean context tokens used")
        ax.set_ylabel("Mean ES")
        ax.set_xlim(left=-50)
        ax.legend(loc="best", ncol=1, handlelength=1.2, borderaxespad=0.2)
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def _print_summary(results: dict) -> None:
    print(f"{'policy':<34}{'ES':>8}{'tokens':>10}")
    for policy in results["reference"]:
        print(f"{policy['name']:<34}{policy['es']:>8.2f}{policy['tokens']:>10.0f}")
    for name, selector in results["selectors"].items():
        zero = selector["curve"][0]
        matched = selector["matched_cost"]
        versus = selector["vs_best_fixed"]["lambda_zero"]
        print(
            f"{name + ' (lambda 0)':<34}{zero['es']:>8.2f}{zero['tokens']:>10.0f}"
            f"   matched-cost ES {matched['es']:.2f}"
            f"   vs {results['best_fixed_arm']}: {versus['diff']:+.2f}"
            f" [{versus['ci_low']:+.2f}, {versus['ci_high']:+.2f}]"
        )


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(prog="python -m rac.selector.evaluate", description=__doc__)
    parser.add_argument("root", type=Path, help="outputs directory, e.g. outputs/")
    parser.add_argument("--dataset", type=Path, help="default <root>/selector/dataset.json")
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="*",
        help="selector predictions.jsonl files; default <root>/selector/training*/",
    )
    parser.add_argument("--matched-arm", default=DEFAULT_MATCHED_ARM)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)

    root: Path = args.root
    dataset_path = args.dataset or root / "selector" / "dataset.json"
    dataset = load_dataset(dataset_path)
    prediction_paths = (
        args.predictions
        if args.predictions is not None
        else sorted(root.glob("selector/training*/predictions.jsonl"))
    )
    if prediction_paths:
        selectors = load_predictions(prediction_paths, dataset)
    else:
        selectors = {}
        print("no selector predictions found; reporting the reference policies only")

    results = evaluate(
        dataset,
        selectors,
        lambdas=DEFAULT_LAMBDAS,
        matched_arm=args.matched_arm,
        n_boot=args.n_boot,
    )
    results["sources"] = {
        "dataset": str(dataset_path),
        "predictions": [str(path) for path in prediction_paths],
    }

    written = {}
    results_path = root / "selector" / "evaluation" / "policies.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    written["results"] = results_path
    table_path = root / "report" / "tables" / "selector_policies.tex"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(policy_table_tex(results), encoding="utf-8")
    written["table"] = table_path
    if not args.no_figure:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("matplotlib is not installed (pip install -e '.[report]'); skipping the figure")
        else:
            written["figure"] = pareto_figure(
                results, root / "report" / "figures" / "fig_selector_pareto"
            )

    _print_summary(results)
    for key, value in written.items():
        print(f"{key}: {value if not isinstance(value, list) else ', '.join(map(str, value))}")
    return written


if __name__ == "__main__":
    main()
