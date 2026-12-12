# Dataset statistics (#45)

From the repository root, with the project installed:

```powershell
py -3.11 scripts/dataset_stats.py --manifest configs/dataset_stats.json
```

The default manifest describes the frozen 500-example RepoBench sample and the
2,000-example pool (500 plus the disjoint 1,500). It uses the same pinned dataset
revision and tokenizer family as the 1.3B experiments. Only the tokenizer is
loaded; no model weights, GPU, or generation are needed. The resolved tokenizer
commit is recorded when supplied by Transformers. To freeze it for subsequent
runs, add `"revision": "<that commit>"` inside the manifest's `tokenizer` object.

Outputs, all under `outputs/report/tables/` by default:

- `dataset_stats.tex`: repositories, examples, mean/median candidates, mean
  snippet tokens/lines, mean prefix/target tokens, and percentage by level.
- `context_tokens.tex`: observed mean context tokens per sample/method/budget.
- `dataset_stats.json`: unrounded statistics, definitions, and input paths.

Include the `.tex` files with LaTeX `\input{...}`. They contain tabular environments;
the report supplies captions and any resizing required for the two-column format.

## Inputs and interpretation

All manifest paths and prediction glob patterns resolve relative to the manifest,
not the shell's current directory. Every prediction pattern must match files.
The default prediction patterns expect the completed 1.3B experiment directories;
if those outputs are on a teammate's machine, run there or copy the files locally.
Do not mix different models or dataset revisions in one manifest entry.

Every observed method/budget must include every example in its specified sample.
Missing coverage and conflicting repeated token costs cause an error. Identical
duplicates collapse by example/method/budget so repeated files cannot overweight
tasks. Rows outside the sample are ignored. Different budgets remain separate,
including the no-context baseline. An entirely absent method/budget cannot be
inferred from prediction rows: check the output's listed arms against the runs
you intended to include.

A split may list `exclude_methods` to drop arms that were only run on part of
its sample; their rows are ignored and every other arm is still checked for full
coverage. The default "RepoBench 2000" entry excludes `oracle` and
`oracle_short`, because those gold-only oracles were run on the 500-example
sample only (the extra 1,500 runs include `oracle_long` but not them). Their
500-example costs still appear under "RepoBench 500".

For dataset descriptions without prediction files, copy the manifest and set
each `predictions` list to `[]`. The context-usage table then has no data rows;
this does **not** mean context usage was zero. No measured values are committed.

Token lengths preserve original whitespace and exclude special tokens, using
the project's shared token counter. Prefix means `cropped_code` only; separate
RepoBench imports are excluded. Snippet means weight every candidate occurrence,
including repeats across examples, equally. Empty candidate sets have undefined
snippet means (`null` / `--`), rather than invented zero-length snippets. Line
counts use Python `splitlines()`; empty text has zero lines and a trailing newline
does not create an extra line. Level shares are computed from loaded examples.

## CrossCodeEval

Once #44 supplies the frozen sample and retrieval-augmented local JSONL, add a
manifest entry using the existing loader:

```json
{
  "name": "CrossCodeEval 500",
  "dataset": "crosscodeeval",
  "path": "../data/local/cce_python_retrieval.jsonl",
  "samples": ["../data/samples/cce_500_seed0.json"],
  "predictions": ["../outputs/cce_n*/predictions.jsonl"]
}
```

These are example paths, not files shipped by this change. Use the actual files
from #44 and retain its dataset-source/version record. CrossCodeEval has no
RepoBench length bucket, so its level appears as `unknown`. Baseline-only JSONL
has no retrieved candidates; use the retrieval-augmented export to describe
candidate lengths. Never commit raw benchmark rows or prediction files.

## Tests

```powershell
py -3.11 -m pytest tests/test_dataset_stats.py -q
py -3.11 -m ruff check src/rac/eval/dataset_stats.py scripts/dataset_stats.py tests/test_dataset_stats.py
```

Tests use local synthetic examples and an exact character tokenizer. They verify
hand-calculated means, whitespace and token semantics, sample selection, complete
prediction coverage, duplicate handling, the real CrossCodeEval loader, manifest
paths, and JSON/LaTeX generation without network downloads.
