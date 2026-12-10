"""
Policy evaluation: mean ES against mean context tokens, in the same grouped folds.

Every selector is judged here, not by label accuracy. A selector is a
per-arm score vector per example plus a per-arm token cost known before. Its decision is

    chosen arm = argmax_k  score[k] - lambda * cost[k]

Lambda 0 is the plain classifier; sweeping lambda traces a curve of ES against tokens.
The ES and tokens reported for a choice are the ones the arm actually scored and used on
that example in pass 1, so a policy is evaluated at its realized cost. Reference policies
in the same folds: every fixed arm, a uniformly random arm (as its expectation) and the
per-example oracle choice (the ceiling).

Inputs follow the selector dataset of #21 (arms, rows with per-arm es and context_tokens,
repository-grouped folds) and the training output of #41 (predictions.jsonl rows with
model, policy, seed, fold, example_id, arm_log_scores or arm_scores, and
arm_mean_train_tokens).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from rac.eval.stats import paired_bootstrap_es

# 0 plus a geometric grid, seven points per decade from 1e-6 to 1: log-probability scores
# differ by a few nats and predicted-ES scores by tens of points, so the grid runs from
# "tokens are free" to "always no context" for both.
DEFAULT_LAMBDAS: tuple[float, ...] = (0.0, *np.logspace(-6, 0, 43).tolist())
DEFAULT_MATCHED_ARM = "bm25_long:512"


# --- the policy ---------------------------------------------------------------------


def choose(scores: np.ndarray, costs: np.ndarray, lam: float) -> np.ndarray:
    """Arm index per example maximizing score - lam * cost.

    scores is (examples, arms); costs is (arms,) or (examples, arms). Ties go to the
    cheaper arm, then to the lower arm index, so an undecided policy never pays for context.
    """
    scores = np.asarray(scores, dtype=float)
    costs = np.asarray(costs, dtype=float)
    if scores.ndim != 2 or not scores.size:
        raise ValueError("scores must be a nonempty (examples, arms) matrix")
    if costs.ndim == 1:
        costs = np.broadcast_to(costs, scores.shape)
    if costs.shape != scores.shape:
        raise ValueError(f"costs shape {costs.shape} does not match scores {scores.shape}")
    if not np.isfinite(scores).all() or not np.isfinite(costs).all():
        raise ValueError("scores and costs must be finite")
    if lam < 0:
        raise ValueError("lambda must be nonnegative")

    utility = scores - lam * costs
    arm_index = np.broadcast_to(np.arange(scores.shape[1]), scores.shape)
    # lexsort keys: last key is primary. Highest utility, then lowest cost, then lowest index.
    order = np.lexsort((arm_index, costs, -utility), axis=1)
    return order[:, 0]


def _realized(es: np.ndarray, tokens: np.ndarray, chosen: np.ndarray) -> dict:
    rows = np.arange(len(chosen))
    per_es = es[rows, chosen]
    per_tokens = tokens[rows, chosen]
    return {
        "es": float(per_es.mean()),
        "tokens": float(per_tokens.mean()),
        "chosen": chosen,
        "per_example_es": per_es,
        "per_example_tokens": per_tokens,
    }


# --- dataset ------------------------------------------------------------------------


def validate_dataset(
    dataset: dict,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return (arms, example_ids, es, tokens, fold_of_example) from a selector dataset.

    Rows keep their file order. Every example must sit in exactly one test fold.
    """
    arms = list(dataset["arms"])
    rows = dataset["rows"]
    folds = dataset["folds"]
    if not arms or not rows or not folds:
        raise ValueError("dataset needs arms, rows and folds")
    if len(set(arms)) != len(arms):
        raise ValueError("dataset arms must be unique")

    ids = [row["example_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("dataset example IDs must be unique")
    for row in rows:
        if len(row["es"]) != len(arms) or len(row["context_tokens"]) != len(arms):
            raise ValueError(f"{row['example_id']}: expected one es and token count per arm")
    es = np.asarray([row["es"] for row in rows], dtype=float)
    tokens = np.asarray([row["context_tokens"] for row in rows], dtype=float)
    if not np.isfinite(es).all() or np.any(es < 0) or np.any(es > 100):
        raise ValueError("es must be finite and between 0 and 100")
    if not np.isfinite(tokens).all() or np.any(tokens < 0):
        raise ValueError("context_tokens must be finite and nonnegative")

    position = {key: i for i, key in enumerate(ids)}
    fold_of = np.full(len(ids), -1)
    seen: Counter = Counter()
    for fold_index, fold in enumerate(folds):
        if not fold["test_ids"]:
            raise ValueError(f"fold {fold_index} has an empty test set")
        for key in fold["test_ids"]:
            if key not in position:
                raise ValueError(f"fold {fold_index} test ID {key!r} is not in the dataset")
            fold_of[position[key]] = fold_index
            seen[key] += 1
    if set(seen) != set(ids) or any(count != 1 for count in seen.values()):
        raise ValueError("every example must appear in exactly one test fold")
    return arms, ids, es, tokens, fold_of


def load_dataset(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --- reference policies -------------------------------------------------------------


def fixed_arm_policies(arms: list[str], es: np.ndarray, tokens: np.ndarray) -> list[dict]:
    """One policy per arm: always choose it."""
    policies = []
    for k, arm in enumerate(arms):
        chosen = np.full(len(es), k)
        policies.append({"name": arm, **_realized(es, tokens, chosen)})
    return policies


def random_policy(es: np.ndarray, tokens: np.ndarray) -> dict:
    """A uniformly random arm, reported as its exact expectation per example."""
    per_es = es.mean(axis=1)
    per_tokens = tokens.mean(axis=1)
    return {
        "name": "random_arm",
        "es": float(per_es.mean()),
        "tokens": float(per_tokens.mean()),
        "chosen": None,
        "per_example_es": per_es,
        "per_example_tokens": per_tokens,
    }


def oracle_policy(es: np.ndarray, tokens: np.ndarray) -> dict:
    """The best ES per example (ties to the fewest tokens, then the lower index): the ceiling."""
    chosen = choose(es, tokens, 0.0)
    return {"name": "oracle_choice", **_realized(es, tokens, chosen)}


# --- selector sweep -----------------------------------------------------------------


def sweep(
    scores: np.ndarray,
    costs: np.ndarray,
    es: np.ndarray,
    tokens: np.ndarray,
    lambdas,
) -> list[dict]:
    """Realized ES and tokens of choose(scores, costs, lam) for each lambda, ascending."""
    lambdas = [float(x) for x in lambdas]
    if not lambdas or any(x < 0 for x in lambdas) or lambdas != sorted(lambdas):
        raise ValueError("lambdas must be nonnegative and ascending")
    points = []
    for lam in lambdas:
        chosen = choose(scores, costs, lam)
        points.append({"lambda": lam, **_realized(es, tokens, chosen)})
    return points


def es_at_matched_cost(points: list[dict], target_tokens: float) -> dict:
    """ES of a lambda sweep at a token level, by linear interpolation along the curve.

    Interpolating between two adjacent sweep points is the expected outcome of choosing
    between those two policies at random with the matching rate, so the value is one a
    randomized policy attains. Equal-token points keep the higher ES. A target outside the
    curve's token range returns the nearest endpoint with within_curve false.
    """
    if not points:
        raise ValueError("no sweep points")
    best: dict[float, dict] = {}
    for point in points:
        current = best.get(point["tokens"])
        if current is None or point["es"] > current["es"]:
            best[point["tokens"]] = point
    curve = [best[key] for key in sorted(best)]
    target = float(target_tokens)

    if target <= curve[0]["tokens"]:
        edge = curve[0]
        return _matched(edge["es"], target, edge, edge, target == edge["tokens"])
    if target >= curve[-1]["tokens"]:
        edge = curve[-1]
        return _matched(edge["es"], target, edge, edge, target == edge["tokens"])
    low, high = next(
        (low, high)
        for low, high in zip(curve, curve[1:], strict=False)
        if low["tokens"] <= target <= high["tokens"]
    )
    weight = (target - low["tokens"]) / (high["tokens"] - low["tokens"])
    return _matched(low["es"] + weight * (high["es"] - low["es"]), target, low, high, True)


def _matched(value, target, low, high, within):
    # Along a sweep the cheaper point is the larger lambda; min/max keeps the pair ordered
    # when a mean-over-seeds curve is not monotone.
    lambdas = sorted((low["lambda"], high["lambda"]))
    return {
        "es": float(value),
        "tokens": float(target),
        "lambda_low": lambdas[0],
        "lambda_high": lambdas[1],
        "within_curve": bool(within),
    }


# --- selector predictions -----------------------------------------------------------

SCORE_KEYS = ("arm_scores", "arm_log_scores")


def load_predictions(paths: list[str | Path], dataset: dict) -> dict[str, dict[int, dict]]:
    """{selector: {seed: {"scores": (n, arms), "costs": (n, arms)}}} aligned to dataset rows.

    A selector is <model>_<policy>. Each (selector, seed) must score every dataset example
    exactly once, in the fold the dataset assigns it. Costs are the row's
    arm_mean_train_tokens, per example because they come from that example's training fold.
    """
    arms, ids, _, _, fold_of = validate_dataset(dataset)
    position = {key: i for i, key in enumerate(ids)}
    groups: dict[tuple[str, int], dict[str, dict]] = {}
    score_keys: dict[str, str] = {}

    for path in paths:
        path = Path(path)
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    name, seed, score_key = _check_prediction_row(row, arms, position, fold_of)
                    rows = groups.setdefault((name, seed), {})
                    if row["example_id"] in rows:
                        raise ValueError(f"{name} seed {seed} scores {row['example_id']} twice")
                    expected_key = score_keys.setdefault(name, score_key)
                    if score_key != expected_key:
                        raise ValueError(
                            f"{name} mixes score keys {expected_key!r} and {score_key!r}"
                        )
                    rows[row["example_id"]] = row
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc

    selectors: dict[str, dict[int, dict]] = {}
    for (name, seed), rows in sorted(groups.items()):
        missing = [key for key in ids if key not in rows]
        if missing:
            raise ValueError(
                f"{name} seed {seed} is missing {len(missing)} examples, e.g. {missing[:3]}"
            )
        score_key = score_keys[name]
        selectors.setdefault(name, {})[seed] = {
            "scores": np.asarray([rows[key][score_key] for key in ids], dtype=float),
            "costs": np.asarray([rows[key]["arm_mean_train_tokens"] for key in ids], dtype=float),
        }
    return selectors


def _check_prediction_row(row, arms, position, fold_of) -> tuple[str, int, str]:
    """Validate one prediction row; return its selector name, seed and score key."""
    for field in ("model", "policy", "seed", "example_id", "fold"):
        if field not in row:
            raise ValueError(f"a row needs {field!r}")
    name = f"{row['model']}_{row['policy']}"
    if isinstance(row["seed"], bool) or not isinstance(row["seed"], int):
        raise ValueError(f"seed must be an integer, got {row['seed']!r}")
    example_id = row["example_id"]
    if example_id not in position:
        raise ValueError(f"example {example_id!r} is not in the dataset")
    expected_fold = int(fold_of[position[example_id]])
    if int(row["fold"]) != expected_fold:
        raise ValueError(f"{example_id} is in test fold {expected_fold}, not {row['fold']}")
    score_key = next((key for key in SCORE_KEYS if key in row), None)
    if score_key is None:
        raise ValueError(f"a row needs one of {SCORE_KEYS}")
    scores = np.asarray(row[score_key], dtype=float)
    costs = np.asarray(row["arm_mean_train_tokens"], dtype=float)
    if scores.shape != (len(arms),) or costs.shape != (len(arms),):
        raise ValueError(f"expected {len(arms)} scores and costs, one per arm")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("token costs must be finite and nonnegative")
    return name, int(row["seed"]), score_key


# --- the whole evaluation -----------------------------------------------------------


def evaluate(
    dataset: dict,
    selectors: dict[str, dict[int, dict]],
    lambdas=DEFAULT_LAMBDAS,
    matched_arm: str = DEFAULT_MATCHED_ARM,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Reference policies, one lambda curve per selector, matched-cost ES and paired bootstrap.

    Multi-seed selectors (GBT) are evaluated per seed; the reported curve is the mean over
    seeds with the per-seed range, and the paired bootstrap against the best fixed arm uses
    each example's ES averaged over seeds. The best fixed arm is the one with the highest
    mean ES over all examples. The matched cost is the mean tokens of matched_arm.
    """
    arms, ids, es, tokens, fold_of = validate_dataset(dataset)
    if matched_arm not in arms:
        raise ValueError(f"matched arm {matched_arm!r} is not one of the dataset arms")
    lambdas = [float(x) for x in lambdas]
    fold_count = int(fold_of.max()) + 1

    def per_fold(policy):
        return [
            {
                "es": float(policy["per_example_es"][fold_of == f].mean()),
                "tokens": float(policy["per_example_tokens"][fold_of == f].mean()),
                "n": int((fold_of == f).sum()),
            }
            for f in range(fold_count)
        ]

    def summary(policy, **extra):
        out = {"name": policy["name"], "es": policy["es"], "tokens": policy["tokens"]}
        out.update(extra)
        out["per_fold"] = per_fold(policy)
        if policy.get("chosen") is not None:
            out["choice_counts"] = dict(
                Counter(arms[int(k)] for k in policy["chosen"]).most_common()
            )
        return out

    fixed = fixed_arm_policies(arms, es, tokens)
    reference = fixed + [random_policy(es, tokens), oracle_policy(es, tokens)]
    best_fixed = max(fixed, key=lambda p: p["es"])
    matched_tokens = fixed[arms.index(matched_arm)]["tokens"]

    results = {
        "n_examples": len(ids),
        "n_folds": fold_count,
        "arms": arms,
        "lambdas": lambdas,
        "reference": [summary(p) for p in reference],
        "best_fixed_arm": best_fixed["name"],
        "matched_cost": {"arm": matched_arm, "tokens": matched_tokens},
        "selectors": {},
    }

    for name, by_seed in sorted(selectors.items()):
        seeds = sorted(by_seed)
        per_seed = {
            s: sweep(by_seed[s]["scores"], by_seed[s]["costs"], es, tokens, lambdas) for s in seeds
        }
        curve = []
        for i, lam in enumerate(lambdas):
            es_values = [per_seed[s][i]["es"] for s in seeds]
            token_values = [per_seed[s][i]["tokens"] for s in seeds]
            curve.append(
                {
                    "lambda": lam,
                    "es": float(np.mean(es_values)),
                    "tokens": float(np.mean(token_values)),
                    "es_seed_min": float(min(es_values)),
                    "es_seed_max": float(max(es_values)),
                    "tokens_seed_min": float(min(token_values)),
                    "tokens_seed_max": float(max(token_values)),
                }
            )
        matched = es_at_matched_cost(curve, matched_tokens)
        nearest = min(range(len(lambdas)), key=lambda i: abs(curve[i]["tokens"] - matched_tokens))

        def versus_best(i, seeds=seeds, per_seed=per_seed, curve=curve):
            mean_es = np.mean([per_seed[s][i]["per_example_es"] for s in seeds], axis=0)
            diff, low, high = paired_bootstrap_es(
                mean_es.tolist(),
                best_fixed["per_example_es"].tolist(),
                n_boot=n_boot,
                seed=seed,
            )
            return {
                "lambda": lambdas[i],
                "es": curve[i]["es"],
                "tokens": curve[i]["tokens"],
                "diff": diff,
                "ci_low": low,
                "ci_high": high,
            }

        results["selectors"][name] = {
            "seeds": seeds,
            "curve": curve,
            "per_seed": [
                {
                    "seed": s,
                    "curve": [
                        {"lambda": p["lambda"], "es": p["es"], "tokens": p["tokens"]}
                        for p in per_seed[s]
                    ],
                    "lambda_zero": summary({**per_seed[s][0], "name": name}),
                }
                for s in seeds
            ],
            "matched_cost": matched,
            "vs_best_fixed": {
                "lambda_zero": versus_best(0),
                "matched_lambda": versus_best(nearest),
            },
        }
    return results
