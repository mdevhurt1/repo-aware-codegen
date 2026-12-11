"""Policy evaluation: ES against tokens for selectors and the reference policies."""

import numpy as np
import pytest
from selector_synthetic import (
    ARMS,
    ES,
    TOKENS,
    as_arrays,
    log_softmax,
    make_dataset,
    make_prediction_rows,
    write_jsonl,
)

from rac.selector.policy import (
    choose,
    es_at_matched_cost,
    evaluate,
    fixed_arm_policies,
    load_predictions,
    oracle_policy,
    random_policy,
    sweep,
    validate_dataset,
)

# --- choose -------------------------------------------------------------------


def test_lambda_zero_is_argmax_of_scores():
    scores = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2]])
    costs = np.array([0.0, 4000.0, 200.0])
    assert choose(scores, costs, 0.0).tolist() == [1, 0]


def test_large_lambda_chooses_the_cheapest_arm():
    scores = np.array([[-5.0, -0.1, -0.2]])
    costs = np.array([0.0, 4000.0, 200.0])
    assert choose(scores, costs, 10.0).tolist() == [0]


def test_lambda_trades_score_for_tokens():
    scores = np.array([[0.0, 1.0]])
    costs = np.array([0.0, 1000.0])
    assert choose(scores, costs, 0.0005).tolist() == [1]
    assert choose(scores, costs, 0.002).tolist() == [0]


def test_ties_go_to_the_cheaper_arm_then_the_lower_index():
    scores = np.array([[0.5, 0.5, 0.5, 0.5]])
    costs = np.array([300.0, 100.0, 100.0, 200.0])
    assert choose(scores, costs, 0.0).tolist() == [1]


def test_choose_accepts_per_example_costs():
    scores = np.array([[0.0, 0.0], [0.0, 0.0]])
    costs = np.array([[10.0, 5.0], [5.0, 10.0]])
    assert choose(scores, costs, 0.0).tolist() == [1, 0]


def test_choose_rejects_mismatched_shapes_and_negative_lambda():
    scores = np.zeros((2, 3))
    with pytest.raises(ValueError):
        choose(scores, np.zeros(2), 0.0)
    with pytest.raises(ValueError):
        choose(scores, np.zeros((3, 3)), 0.0)
    with pytest.raises(ValueError):
        choose(scores, np.zeros(3), -1.0)


# --- dataset and reference policies -------------------------------------------


def test_validate_dataset_returns_aligned_matrices_and_fold_ids():
    arms, ids, es, tokens, fold_ids = validate_dataset(make_dataset())
    assert arms == ARMS
    assert ids == [f"ex{i}" for i in range(10)]
    assert es.shape == tokens.shape == (10, 4)
    assert es[3, 2] == 90.0 and tokens[3, 2] == 500
    assert fold_ids.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_validate_dataset_rejects_duplicate_ids_and_incomplete_folds():
    duplicate = make_dataset()
    duplicate["rows"][1]["example_id"] = "ex0"
    with pytest.raises(ValueError, match="unique"):
        validate_dataset(duplicate)

    partial = make_dataset()
    partial["folds"][0]["test_ids"] = partial["folds"][0]["test_ids"][:1]
    with pytest.raises(ValueError, match="exactly one"):
        validate_dataset(partial)

    empty = make_dataset()
    empty["folds"].append(
        {"train_ids": [row["example_id"] for row in empty["rows"]], "test_ids": []}
    )
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(empty)

    ragged = make_dataset()
    ragged["rows"][0]["es"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="arm"):
        validate_dataset(ragged)


def test_fixed_arm_policies_report_column_means():
    _, _, es, tokens, _ = validate_dataset(make_dataset())
    policies = fixed_arm_policies(ARMS, es, tokens)
    assert [p["name"] for p in policies] == ARMS
    by_name = {p["name"]: p for p in policies}
    assert by_name["none"]["es"] == pytest.approx(50.5)
    assert by_name["a:512"]["es"] == pytest.approx(59.5)
    assert by_name["a:512"]["tokens"] == pytest.approx(296.2)
    assert by_name["none"]["tokens"] == 0.0
    assert by_name["b:256"]["per_example_es"].tolist() == [row[3] for row in ES]


def test_random_policy_is_the_expectation_over_arms():
    _, _, es, tokens, _ = validate_dataset(make_dataset())
    policy = random_policy(es, tokens)
    assert policy["es"] == pytest.approx(53.625)
    assert policy["tokens"] == pytest.approx(np.mean(TOKENS))
    assert policy["per_example_es"].tolist() == pytest.approx([np.mean(row) for row in ES])


def test_oracle_takes_the_best_es_and_the_cheapest_arm_on_ties():
    _, _, es, tokens, _ = validate_dataset(make_dataset())
    policy = oracle_policy(es, tokens)
    assert policy["es"] == pytest.approx(69.5)
    assert policy["per_example_tokens"].tolist() == [400, 0, 250, 500, 100, 0, 256, 300, 256, 250]
    # ex2 ties a:256 and a:512 at equal cost: the lower index wins.
    assert policy["chosen"].tolist() == [2, 0, 1, 2, 3, 0, 1, 2, 3, 3]


# --- lambda sweep ---------------------------------------------------------------


def test_sweep_at_lambda_zero_matches_the_plain_argmax():
    _, _, es, tokens, _ = validate_dataset(make_dataset())
    scores = log_softmax(np.asarray(ES) / 10.0)
    costs = np.asarray(TOKENS, dtype=float)
    points = sweep(scores, costs, es, tokens, [0.0])
    chosen = scores.argmax(axis=1)
    assert points[0]["lambda"] == 0.0
    assert points[0]["es"] == pytest.approx(es[np.arange(10), chosen].mean())
    assert points[0]["tokens"] == pytest.approx(tokens[np.arange(10), chosen].mean())
    assert points[0]["per_example_es"].tolist() == es[np.arange(10), chosen].tolist()


def test_sweep_tokens_never_increase_with_lambda():
    _, _, es, tokens, _ = validate_dataset(make_dataset())
    rng = np.random.default_rng(0)
    scores = log_softmax(rng.normal(size=(10, 4)))
    costs = np.asarray(TOKENS, dtype=float)
    lambdas = [0.0] + np.logspace(-6, 0, 25).tolist()
    points = sweep(scores, costs, es, tokens, lambdas)
    assert [p["lambda"] for p in points] == lambdas
    spent = [p["tokens"] for p in points]
    assert all(a >= b for a, b in zip(spent, spent[1:], strict=False))
    assert spent[-1] == 0.0


def test_sweep_rejects_unsorted_or_negative_lambdas():
    _, _, es, tokens, _ = validate_dataset(make_dataset())
    scores = np.zeros((10, 4))
    with pytest.raises(ValueError):
        sweep(scores, np.asarray(TOKENS, dtype=float), es, tokens, [0.1, 0.0])
    with pytest.raises(ValueError):
        sweep(scores, np.asarray(TOKENS, dtype=float), es, tokens, [-0.1, 0.0])


# --- matched cost -----------------------------------------------------------------


def _points(pairs):
    return [{"lambda": i, "tokens": t, "es": e} for i, (t, e) in enumerate(pairs)]


def test_matched_cost_interpolates_between_the_bracketing_points():
    points = _points([(1000, 60.0), (400, 58.0), (200, 54.0), (0, 50.0)])
    matched = es_at_matched_cost(points, 300.0)
    assert matched["es"] == pytest.approx(56.0)
    assert matched["tokens"] == 300.0
    assert matched["within_curve"] is True
    assert matched["lambda_low"] == 1 and matched["lambda_high"] == 2


def test_matched_cost_keeps_the_best_es_at_equal_tokens_and_hits_points_exactly():
    points = _points([(400, 58.0), (400, 59.0), (0, 50.0)])
    assert es_at_matched_cost(points, 400.0)["es"] == 59.0


def test_matched_cost_lambda_bounds_are_ordered_even_when_tokens_are_not_monotone():
    points = _points([(1000, 60.0), (400, 56.0), (600, 58.0)])
    matched = es_at_matched_cost(points, 500.0)
    assert matched["es"] == pytest.approx(57.0)
    assert matched["lambda_low"] <= matched["lambda_high"]


def test_matched_cost_outside_the_curve_returns_the_endpoint_and_says_so():
    points = _points([(400, 58.0), (200, 54.0)])
    high = es_at_matched_cost(points, 800.0)
    assert high["es"] == 58.0 and high["within_curve"] is False
    low = es_at_matched_cost(points, 100.0)
    assert low["es"] == 54.0 and low["within_curve"] is False


# --- selector predictions -----------------------------------------------------------


def test_load_predictions_groups_by_selector_and_seed_in_dataset_order(tmp_path):
    dataset = make_dataset()
    rows = make_prediction_rows(dataset, "lr", "arm", 0, 0.1)
    rows += make_prediction_rows(dataset, "gbt", "arm", 0, 0.1)
    rows += make_prediction_rows(dataset, "gbt", "arm", 1, 0.2)
    rows.reverse()  # file order must not matter
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, rows)

    selectors = load_predictions([path], dataset)

    assert set(selectors) == {"lr_arm", "gbt_arm"}
    assert sorted(selectors["gbt_arm"]) == [0, 1]
    seed0 = selectors["gbt_arm"][0]
    assert seed0["scores"].shape == seed0["costs"].shape == (10, 4)
    expected = log_softmax(np.asarray(ES) / 10.0)
    assert seed0["scores"] == pytest.approx(expected)
    assert seed0["costs"][0, 0] == 0.0
    assert selectors["gbt_arm"][1]["scores"] == pytest.approx(log_softmax(np.asarray(ES) / 5.0))


def test_load_predictions_names_the_row_when_an_identity_field_is_missing(tmp_path):
    dataset = make_dataset()
    rows = make_prediction_rows(dataset, "lr", "arm", 0, 0.1)
    del rows[3]["seed"]
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match=r"predictions\.jsonl:4: .*seed"):
        load_predictions([path], dataset)


def test_load_predictions_rejects_mixed_score_keys_within_one_selector(tmp_path):
    dataset = make_dataset()
    rows = make_prediction_rows(dataset, "lr", "arm", 0, 0.1)
    rows[2]["arm_scores"] = rows[2].pop("arm_log_scores")
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="score key"):
        load_predictions([path], dataset)


def test_load_predictions_accepts_arm_scores_as_the_score_key(tmp_path):
    dataset = make_dataset()
    rows = make_prediction_rows(dataset, "mlp", "regression", 0, 1.0)
    for row in rows:
        row["arm_scores"] = row.pop("arm_log_scores")
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, rows)
    selectors = load_predictions([path], dataset)
    assert selectors["mlp_regression"][0]["scores"].shape == (10, 4)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda rows: rows.pop(), "missing"),
        (lambda rows: rows.append(dict(rows[0])), "twice"),
        (lambda rows: rows[0].__setitem__("fold", (rows[0]["fold"] + 1) % 5), "fold"),
        (lambda rows: rows[0].__setitem__("arm_log_scores", [0.0, 0.0]), "arm"),
        (lambda rows: rows[0].__setitem__("arm_mean_train_tokens", [0.0, 1.0, 2.0, -1.0]), "cost"),
        (lambda rows: rows[0].__setitem__("example_id", "stranger"), "not in the dataset"),
    ],
)
def test_load_predictions_rejects_incomplete_or_inconsistent_rows(tmp_path, damage, message):
    dataset = make_dataset()
    rows = make_prediction_rows(dataset, "lr", "arm", 0, 0.1)
    damage(rows)
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match=message):
        load_predictions([path], dataset)


# --- evaluate -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def results():
    dataset = make_dataset()
    selectors = {
        "lr_arm": {0: as_arrays(make_prediction_rows(dataset, "lr", "arm", 0, 0.1))},
        "gbt_arm": {
            seed: as_arrays(make_prediction_rows(dataset, "gbt", "arm", seed, scale))
            for seed, scale in ((0, 0.1), (1, 0.2), (2, 1.0))
        },
    }
    lambdas = [0.0] + np.logspace(-5, -1, 9).tolist()
    return evaluate(dataset, selectors, lambdas=lambdas, matched_arm="a:256", n_boot=200)


def test_evaluate_lists_every_reference_policy_with_es_and_tokens(results):
    names = [p["name"] for p in results["reference"]]
    assert names == ARMS + ["random_arm", "oracle_choice"]
    by_name = {p["name"]: p for p in results["reference"]}
    assert by_name["oracle_choice"]["es"] == pytest.approx(69.5)
    assert by_name["random_arm"]["es"] == pytest.approx(53.625)
    assert all(len(p["per_fold"]) == 5 for p in results["reference"])
    assert by_name["none"]["per_fold"][0] == {"es": 65.0, "tokens": 0.0, "n": 2}
    assert results["best_fixed_arm"] == "a:512"
    assert results["matched_cost"]["arm"] == "a:256"
    assert results["matched_cost"]["tokens"] == pytest.approx(np.mean([row[1] for row in TOKENS]))


def test_evaluate_traces_one_curve_per_selector_averaged_over_seeds(results):
    assert set(results["selectors"]) == {"lr_arm", "gbt_arm"}
    gbt = results["selectors"]["gbt_arm"]
    assert gbt["seeds"] == [0, 1, 2]
    assert len(gbt["curve"]) == 10
    first = gbt["curve"][0]
    assert first["lambda"] == 0.0
    assert set(first) >= {"lambda", "es", "tokens", "es_seed_min", "es_seed_max"}
    assert first["es_seed_min"] <= first["es"] <= first["es_seed_max"]
    # The mean over seeds is the mean of the per-seed curves.
    per_seed = [s["curve"][0]["es"] for s in gbt["per_seed"]]
    assert first["es"] == pytest.approx(np.mean(per_seed))
    assert results["selectors"]["lr_arm"]["curve"][-1]["tokens"] == 0.0


def test_evaluate_reports_matched_cost_and_paired_bootstrap_against_best_fixed(results):
    lr = results["selectors"]["lr_arm"]
    assert "es" in lr["matched_cost"] and "within_curve" in lr["matched_cost"]
    versus = lr["vs_best_fixed"]
    assert set(versus) == {"lambda_zero", "matched_lambda"}
    for point in versus.values():
        assert set(point) >= {"lambda", "es", "tokens", "diff", "ci_low", "ci_high"}
        assert point["ci_low"] <= point["diff"] <= point["ci_high"]
    best = {p["name"]: p for p in results["reference"]}["a:512"]["es"]
    assert versus["lambda_zero"]["diff"] == pytest.approx(lr["curve"][0]["es"] - best)
    assert versus["matched_lambda"]["tokens"] == pytest.approx(
        min(lr["curve"], key=lambda p: abs(p["tokens"] - results["matched_cost"]["tokens"]))[
            "tokens"
        ]
    )


def test_evaluate_without_selectors_still_reports_the_reference_policies():
    results = evaluate(make_dataset(), {}, lambdas=[0.0, 1.0], matched_arm="a:256", n_boot=50)
    assert results["selectors"] == {}
    assert len(results["reference"]) == len(ARMS) + 2


def test_evaluate_rejects_an_unknown_matched_arm():
    with pytest.raises(ValueError, match="matched"):
        evaluate(make_dataset(), {}, lambdas=[0.0], matched_arm="z:1", n_boot=50)
