"""Synthetic selector dataset and predictions shared by the policy and evaluate tests."""

import json

import numpy as np

ARMS = ["none", "a:256", "a:512", "b:256"]
ES = [
    [50, 60, 70, 60],
    [80, 80, 80, 80],
    [40, 60, 60, 20],
    [30, 30, 90, 10],
    [70, 20, 20, 75],
    [10, 10, 10, 10],
    [55, 65, 60, 50],
    [90, 85, 95, 80],
    [20, 40, 60, 80],
    [60, 60, 50, 70],
]
TOKENS = [
    [0, 200, 400, 150],
    [0, 100, 300, 100],
    [0, 250, 250, 100],
    [0, 100, 500, 50],
    [0, 100, 100, 100],
    [0, 50, 50, 50],
    [0, 256, 512, 200],
    [0, 200, 300, 100],
    [0, 100, 200, 256],
    [0, 150, 350, 250],
]


def make_dataset():
    """Ten examples in five repositories; fold r holds out repository r."""
    rows = []
    for i, (es, tokens) in enumerate(zip(ES, TOKENS, strict=True)):
        rows.append(
            {
                "example_id": f"ex{i}",
                "repo_name": f"repo{i // 2}",
                "es": [float(x) for x in es],
                "context_tokens": list(tokens),
            }
        )
    folds = []
    for r in range(5):
        folds.append(
            {
                "train_ids": [row["example_id"] for row in rows if row["repo_name"] != f"repo{r}"],
                "test_ids": [row["example_id"] for row in rows if row["repo_name"] == f"repo{r}"],
            }
        )
    return {"arms": list(ARMS), "rows": rows, "folds": folds}


def log_softmax(values):
    values = np.asarray(values, dtype=float)
    shifted = values - values.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def make_prediction_rows(dataset, model, policy, seed, scale):
    """A selector whose scores follow the true ES (scaled), with fold-mean train costs."""
    rows = []
    fold_of = {key: f for f, fold in enumerate(dataset["folds"]) for key in fold["test_ids"]}
    tokens = np.asarray([row["context_tokens"] for row in dataset["rows"]], dtype=float)
    for row in dataset["rows"]:
        fold = fold_of[row["example_id"]]
        train = [i for i, r in enumerate(dataset["rows"]) if fold_of[r["example_id"]] != fold]
        scores = log_softmax([[scale * x for x in row["es"]]])[0]
        rows.append(
            {
                "example_id": row["example_id"],
                "fold": fold,
                "model": model,
                "policy": policy,
                "seed": seed,
                "arm_log_scores": scores.tolist(),
                "arm_mean_train_tokens": tokens[train].mean(axis=0).tolist(),
                "chosen_arm": dataset["arms"][int(scores.argmax())],
            }
        )
    return rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def as_arrays(rows):
    """Score and cost matrices in dataset order, as `load_predictions` returns them."""
    rows = sorted(rows, key=lambda r: int(r["example_id"][2:]))
    return {
        "scores": np.asarray([r["arm_log_scores"] for r in rows]),
        "costs": np.asarray([r["arm_mean_train_tokens"] for r in rows]),
    }
