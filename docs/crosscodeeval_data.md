# CrossCodeEval Python data provenance

The held-out evaluation uses the official CrossCodeEval Python baseline and the
BM25 RG-1 retrieval-augmented records. RG-1 retrieves using the preceding prompt,
without the reference answer. Keep the downloaded rows under `data/raw/`, which
is already ignored by Git; commit this documentation, not the archive or JSONL.

## Source and version

- Project: [CrossCodeEval, NeurIPS 2023](https://crosscodeeval.github.io/).
- Official repository: [amazon-science/cceval](https://github.com/amazon-science/cceval).
- Pinned revision: [`40c68d2b7ca2a8eae95d901ac80e6a540a84a53d`](https://github.com/amazon-science/cceval/tree/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d).
- Commit timestamp: 2025-08-15 21:11:14 UTC. Downloaded: 2026-12-06.
- Archive: [`data/crosscodeeval_data.tar.xz`](https://raw.githubusercontent.com/amazon-science/cceval/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/data/crosscodeeval_data.tar.xz).
- Upstream license: [Apache-2.0](https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/LICENSE);
  retain the upstream [third-party notices](https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/THIRD_PARTY_LICENSES)
  when considering redistribution of repository-derived code.

The commit and SHA-256 digests below identify the exact snapshot; do not substitute
a floating `main` download or describe this as an unverified numbered data release.
Archive members begin with `python/`, without a `crosscodeeval_data/` prefix.

## Local files

Paths are relative to the repository root. Only the two selected JSONL members
were extracted; reference-based retrieval files remain unused inside the archive.

| File | Bytes | Records |
|---|---:|---:|
| `data/raw/crosscodeeval/crosscodeeval_data.tar.xz` | 41,997,264 | Archive |
| `data/raw/crosscodeeval/python/line_completion.jsonl` | 19,731,825 | 2,665 |
| `data/raw/crosscodeeval/python/line_completion_rg1_bm25.jsonl` | 33,830,453 | 2,665 |

SHA-256 digests of the original downloaded/extracted bytes:

```text
d65c0316f63df3434deac3b67ae95478cbe00c706c14ff1a91e1173619962b88  crosscodeeval_data.tar.xz
83bf1c627fa8b91d78425aa679417ed9ec02f9731ec1db54f585c65f61fa509c  python/line_completion.jsonl
2571dab59c6537fe4fbe9f8b70c9cf1f67cc3876fa4a9c01c5e58fa659f90499  python/line_completion_rg1_bm25.jsonl
```

## Retrieval provenance and reference exclusion

The pinned upstream [run script](https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/run.sh)
selects `sparse` / `bm25`, sets `query_type=last_n_lines`, and writes the `rg1`
variant. Its separate `oracle` invocation uses `query_type=groundtruth`.
The pinned [augmentation implementation](https://github.com/amazon-science/cceval/blob/40c68d2b7ca2a8eae95d901ac80e6a540a84a53d/prompt_builder/augment_with_cfc.py)
confirms that the RG-1 query uses only the last ten nonempty prompt lines;
the reference is concatenated only in the separate groundtruth-query branch.

Other relevant RG-1 settings are:

- Ten nonempty lines per chunk, with a ten-line stride.
- At most 1,000 cross-files and 1,000 candidate chunks considered for reranking;
  cross-file distance limit 100.
- At most five returned chunks, using the next chunk after a retrieved match
  where available, otherwise the matched chunk.
- `skip_if_no_cfc=False` in the published generation script.

The JSONL still contains `groundtruth` for scoring. Its presence is expected and
does not mean it was used for RG-1 retrieval. Do not use
`line_completion_oracle_bm25.jsonl` or any other `oracle` retrieval variant.
This provenance is established from the published archive and pinned generation
code; retrieval was not regenerated locally from the authors' raw repositories.

The existing [loader](../src/rac/data/crosscodeeval.py) reads the structured
`crossfile_context.list` chunks rather than the formatted context text. Downstream
`bm25_long` will rerank these supplied chunks; this is selection within an upstream
retrieved pool, not a fresh search over each full repository.

## Acquisition checks

Both JSONL files parse with the existing loader and contain 2,665 distinct task
IDs. Their ID sets match, and prompt, groundtruth, and metadata match exactly when
joined by task ID. Baseline rows have no cross-file candidates. The BM25 RG-1 file
contains 12,923 chunks; every example has at least one chunk, and each chunk has
between one and ten lines. These are acquisition checks, not model results.

Full validation also confirmed that `right_context` matches by task ID, chunk
filenames and text are nonempty strings, scores are finite numbers, and each
example has at most five chunks with distinct loader-generated identifiers.
The loader preserves each prompt, reference, and structured chunk exactly, with
empty separate imports and `gold_snippet_index=-1`. There were no duplicate IDs,
malformed chunks, or paired-field mismatches. A summary with source checksums is
saved locally in ignored `data/raw/crosscodeeval/validation.json`.

The observed chunk lengths mean the existing ten-line `bm25_short` truncation
would not shorten these supplied chunks. The configs therefore use `none` and
`bm25_long`, without an oracle. Downloading these files does not run inference.

## Runner dataset selection

The runner accepts `data.dataset: crosscodeeval` with `data.path` pointing to a
local JSONL file. Use the augmented file for both `none` and `bm25_long`: the
`none` method ignores its retrieved chunks, so both methods share exactly the
same in-file prompts and scoring references. The baseline file remains the
independent pairing check. The reference, `right_context`, and preformatted
retrieval text are not added to prompts.

The following is the data section shared by the two evaluation configs.

```yaml
data:
  dataset: crosscodeeval
  path: data/raw/crosscodeeval/python/line_completion_rg1_bm25.jsonl
  sample: data/samples/cce_500_seed0.json
```

Paths resolve from the working directory; run commands from the repository root.
CrossCodeEval does not require RepoBench's `split` or `revision` fields. Its
version is pinned by the file checksums and upstream revision above. Oracle
methods are rejected before data/model loading because there is no gold snippet.
Unknown dataset names and missing `data.path` are rejected, and missing sample IDs
are reported with the source file before model loading.

Existing RepoBench configs continue to work with
`data.dataset: tianyang/repobench_python_v1.1`, the alias `repobench`, or an omitted
`data.dataset`. They retain their existing `split`, `revision`, and `sample` keys.

## Frozen sample and evaluation configs

The version-controlled [sample ID list](../data/samples/cce_500_seed0.json) contains
500 distinct task IDs sampled without replacement from all 2,665 examples. The
population is sorted lexicographically by task ID before applying
`random.Random(0).sample(pool, 500)`. This makes the draw independent of JSONL row
order. There is no filtering using reference content or model outcomes. All 500
IDs were verified against both source files. Pair predictions by task ID, not by
the position of a row or its position in this list.

The SHA-256 digest of canonical sample JSON (UTF-8 encoded
`json.dumps(ids, separators=(",", ":"))`) is
`32db46b4dec706a707da5742c1cddfe8a984d7022aa8cd8925af1488928ad3d9`.
Canonicalization avoids differences from checkout line endings or indentation.
Do not redraw or overwrite the frozen list when running the experiments.

Both [cce_n512.yaml](../configs/cce_n512.yaml) and
[cce_n4096.yaml](../configs/cce_n4096.yaml) use DeepSeek-Coder-1.3B-Base in 4-bit,
the same augmented source file and frozen sample, methods `none` and `bm25_long`,
and greedy generation with at most 64 new tokens. Each config produces 1,000
predictions, for 2,000 across the two budgets. No context is evaluated at both
budgets so the later analysis can check baseline consistency. These files prepare
the evaluations; adding them does not launch inference.

The following Python snippet reproduces the sample from the pinned source and
refuses to overwrite an existing list. Use the project's Python environment from
the repository root after completing the download below.

```python
import hashlib
import json
import random
from pathlib import Path
from rac.data.crosscodeeval import load_examples

source = Path("data/raw/crosscodeeval/python/line_completion_rg1_bm25.jsonl")
expected = "2571dab59c6537fe4fbe9f8b70c9cf1f67cc3876fa4a9c01c5e58fa659f90499"
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
pool = sorted(example.example_id for example in load_examples(source))
assert len(pool) == len(set(pool)) == 2665
ids = random.Random(0).sample(pool, 500)
destination = Path("data/samples/cce_500_seed0.json")
assert not destination.exists(), "Do not overwrite the frozen sample"
destination.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
```

Regression tests cover the frozen sample, config settings, and both shipped
CrossCodeEval configs using synthetic records and stand-in model/tokenizer calls.
Tests do not require the ignored real dataset or a GPU. The existing runner tests
also cover both dataset routes, invalid dataset names, missing sample IDs, oracle
rejection, and exclusion of reference/right-context text from model prompts.

## Execute and analyze the held-out evaluation

Run from the repository root in the project's GPU-enabled Python environment:

```powershell
python scripts/run_crosscodeeval.py
python scripts/analyze_crosscodeeval.py
```

The execution script runs only the two 1.3B CrossCodeEval configs, sequentially.
A run with `summary.json` is skipped; an interrupted budget restarts from the
beginning of that budget. The script records total GPU usage every ten seconds
with UTC timestamps and run names in `outputs/cce_gpu.jsonl`, console/error logs
in `outputs/cce_n{budget}.log`, and per-run hardware, elapsed time, source/sample
checksums, and peak sampled memory in `outputs/cce_n{budget}_resources.json`.
Total GPU memory includes other applications; it is not isolated process VRAM.

The separate analysis script requires the completed prediction files, copied
configs, summaries, and frozen ID list, but not a GPU or the raw JSONL dataset.
It rejects incorrect model/config settings, duplicate predictions, wrong budgets,
and incomplete ID coverage. Each budget uses its own same-example no-context
baseline, and the two baselines are checked for identical predictions and scores.

Report outputs are under ignored `outputs/report/crosscodeeval/`:

- `results.json`: metrics, baseline consistency, paired tests, and resource metadata.
- `paired_results.csv`: EM, ES, median generation time, mean context tokens, and gains.
- `table_crosscodeeval.tex`: standalone LaTeX results table.
- `findings.md`: results, statistical interpretation, resource measurements, and limitations.

ES intervals use 10,000 example-level paired bootstrap resamples with seed 0 and
pointwise 95% percentile intervals. EM comparisons use exact McNemar tests, with
Holm adjustment across the two budgets. The same sample is reused across budgets;
these are not independent replications. CrossCodeEval results are kept separate
from RepoBench, and the main report source is not changed automatically.

## Reproduce the download

Run the following PowerShell commands from the repository root. They download the
pinned archive and extract only the selected Python records; no raw repositories
or retrieval models are needed.

```powershell
$ErrorActionPreference = 'Stop'
$version = '40c68d2b7ca2a8eae95d901ac80e6a540a84a53d'
$folder = 'data/raw/crosscodeeval'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$url = "https://raw.githubusercontent.com/amazon-science/cceval/$version/data/crosscodeeval_data.tar.xz"
curl.exe --fail --location $url --output "$folder/crosscodeeval_data.tar.xz"
if ($LASTEXITCODE -ne 0) { throw 'Archive download failed' }
$expectedArchive = 'd65c0316f63df3434deac3b67ae95478cbe00c706c14ff1a91e1173619962b88'
$actualArchive = (Get-FileHash "$folder/crosscodeeval_data.tar.xz" -Algorithm SHA256).Hash
if ($actualArchive -ine $expectedArchive) { throw 'Archive checksum mismatch' }
tar.exe -xJf "$folder/crosscodeeval_data.tar.xz" -C $folder `
    python/line_completion.jsonl python/line_completion_rg1_bm25.jsonl
if ($LASTEXITCODE -ne 0) { throw 'Archive extraction failed' }
$expected = @{
    'python/line_completion.jsonl' = '83bf1c627fa8b91d78425aa679417ed9ec02f9731ec1db54f585c65f61fa509c'
    'python/line_completion_rg1_bm25.jsonl' = '2571dab59c6537fe4fbe9f8b70c9cf1f67cc3876fa4a9c01c5e58fa659f90499'
}
foreach ($entry in $expected.GetEnumerator()) {
    $actual = (Get-FileHash (Join-Path $folder $entry.Key) -Algorithm SHA256).Hash
    if ($actual -ine $entry.Value) { throw "Checksum mismatch: $($entry.Key)" }
}
git check-ignore "$folder/python/line_completion.jsonl" `
    "$folder/python/line_completion_rg1_bm25.jsonl"
```

Before committing, inspect `git status --short` and verify that no files under
`data/raw/` are staged. Do not force-add the dataset rows. Local source-verification
copies of the upstream commit metadata and retrieval scripts are also under the
ignored directory; the pinned public links above are the shared provenance.
