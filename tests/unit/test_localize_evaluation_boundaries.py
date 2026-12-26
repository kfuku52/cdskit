"""Reject incomplete evaluation populations and preserve score ordering."""

import json

import numpy as np
import pytest

from cdskit.deeploc_benchmark import compute_multilabel_metrics
from cdskit.localize_evaluation import (
    assert_disjoint,
    average_precision,
    cluster_bootstrap,
    grouped_folds,
    paired_cluster_bootstrap,
    probability_metrics,
    stratified_metrics,
)
from cdskit.localize_labels import observed_targets


@pytest.mark.parametrize("dtype", [np.uint8, float])
def test_ap_preserves_perfect_ranking_with_zero(dtype):
    assert average_precision([1, 0], np.array([1, 0], dtype=dtype)) == 1.0


def test_ap_orders_large_integer_scores_without_float_rounding():
    scores = np.array([2**63, 2**63 + 1, 0], dtype=np.uint64)
    assert average_precision([0, 1, 0], scores) == 1.0
    assert average_precision([0, 1, 0], scores.tolist()) == 1.0
    assert average_precision([0, 1, 0], [2**63, 2**63 + 1, -1]) == 1.0
    assert average_precision([0, 1], [2**63 - 1, np.float64(2**63)]) == 1.0


def test_ap_counts_positives_without_float16_saturation_or_overflow():
    target = np.ones(70000, dtype=np.float16)
    with np.errstate(all="raise"):
        assert average_precision(target, target) == 1.0


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int8, np.float16, np.float32])
def test_ap_matches_scalar_precision_at_tied_thresholds(dtype):
    rng = np.random.default_rng(80512)
    for _ in range(12):
        target = rng.integers(2, size=47).astype(dtype)
        scores = rng.integers(5, size=47).astype(dtype)
        pairs = list(zip(target.tolist(), scores.tolist(), strict=True))
        # Each positive contributes the precision at its inclusive threshold.
        precisions = []
        for positive, score in pairs:
            if positive:
                selected = [y for y, s in pairs if s >= score]
                precisions.append(sum(selected) / len(selected))
        expected = sum(precisions) / len(precisions)
        assert average_precision(target, scores) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize(
    "target,scores",
    [
        ([1, 0], [0.9]),
        ([0], [np.nan]),
        ([[1]], [[0.5]]),
    ],
)
def test_ap_rejects_invalid_inputs_even_without_positives(target, scores):
    with pytest.raises(ValueError, match="AP requires"):
        average_precision(target, scores)


@pytest.mark.parametrize(
    "groups",
    [
        ["a", "b"],
        ["a", "b", "c", "d"],
        ["a", "b", None],
        np.array([[0], [1], [np.nan]]),
    ],
)
def test_grouped_folds_rejects_missing_or_extra_groups(groups):
    with pytest.raises(ValueError, match="groups must match"):
        grouped_folds([{}, {}, {}], groups, n_folds=2)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("groups", [["a", "b"], ["a", "b", None]])
def test_bootstrap_cannot_silently_drop_rows(paired, groups):
    target = np.array([[1], [0], [1]])
    prediction = np.array([[1], [0], [0]])
    with pytest.raises(ValueError, match="groups must match"):
        if paired:
            paired_cluster_bootstrap(
                target,
                prediction,
                prediction,
                groups,
                ["x"],
                compute_multilabel_metrics,
            )
        else:
            cluster_bootstrap(
                target, prediction, groups, ["x"], compute_multilabel_metrics
            )


@pytest.mark.parametrize("paired", [False, True])
def test_bootstrap_validates_unsampled_extra_prediction_row(paired):
    target = [[1], [0]]
    prediction = [[1], [0], [1]]
    with pytest.raises(ValueError, match="dimensions"):
        if paired:
            paired_cluster_bootstrap(
                target, target, prediction, [0, 1], ["x"], compute_multilabel_metrics
            )
        else:
            cluster_bootstrap(
                target, prediction, [0, 1], ["x"], compute_multilabel_metrics
            )


@pytest.mark.parametrize("iterations", [0, 1.5])
def test_bootstrap_requires_positive_integer_iterations(iterations):
    with pytest.raises(ValueError, match="positive integer"):
        cluster_bootstrap(
            [[1], [0]],
            [[1], [0]],
            [0, 1],
            ["x"],
            compute_multilabel_metrics,
            iterations=iterations,
        )


@pytest.mark.parametrize("field", ["cluster_id", "accession"])
def test_partition_overlap_detects_zero_identifier(field):
    with pytest.raises(ValueError, match="Partition overlap"):
        assert_disjoint(
            [{"sequence": "MAAAA", field: 0}], [{"sequence": "MCCCC", field: "0"}]
        )


def test_missing_optional_identifiers_do_not_create_false_overlap():
    assert_disjoint(
        [{"sequence": "MAAAA", "cluster_id": None}],
        [{"sequence": "MCCCC", "cluster_id": np.nan}],
    )


def test_partition_checks_clusters_on_one_pass_inputs():
    rows = iter([{"sequence": 0, "cluster_id": 0}])
    with pytest.raises(ValueError, match="Partition overlap"):
        assert_disjoint(rows, [{"sequence": 11, "cluster_id": "0"}])


def test_valid_grouping_and_paired_bootstrap_keep_all_rows():
    groups = [0, 0, 1, 2]
    folds = grouped_folds([{}] * 4, groups, 3)
    assert len(set(folds)) == 3 and folds[0] == folds[1]
    result = paired_cluster_bootstrap(
        [[1], [0], [1], [0]],
        [[1], [0], [1], [0]],
        [[1], [0], [1], [0]],
        groups,
        ["x"],
        compute_multilabel_metrics,
        iterations=12,
    )
    assert result["percentile_95"]["micro_f1"] == [0.0, 0.0]
    assert result["valid_iterations"]["micro_f1"] == 12


def test_ap_finite_extreme_scores_do_not_overflow():
    with np.errstate(over="raise"):
        assert (
            average_precision([1, 0], [np.finfo(float).max, -np.finfo(float).max])
            == 1.0
        )


def test_calibration_keeps_numeric_zero_cluster_together():
    from cdskit.targetp_external_aug import split_external_train_calibration_rows

    rows = [
        {
            "accession": str(i),
            "sequence": "M" + "A" * (i + 1),
            "localization": "SP",
            "cluster_id": group,
        }
        for i, group in enumerate([0, 0, 1, 1, 2, 2, 3, 3])
    ]
    train, validation, _ = split_external_train_calibration_rows(rows, 0.25, 9)
    assert len(train) + len(validation) == 8
    assert {r["cluster_id"] for r in train}.isdisjoint(
        r["cluster_id"] for r in validation
    )


def test_all_unknown_bootstrap_does_not_claim_success():
    result = cluster_bootstrap(
        np.full((2, 1), np.nan),
        [[0], [0]],
        [0, 1],
        ["x"],
        compute_multilabel_metrics,
        iterations=3,
    )
    assert result["status"] == "insufficient_observations"
    assert result["percentile_95"]["macro_f1"] is None


def test_paired_bootstrap_matches_scalar_f1_on_shared_cluster_draws():
    y = [1, 0, 1, np.nan, np.nan]
    a = [1, 1, 0, 1, 1]
    b = [0, 0, 1, 0, 0]
    clusters = [[0, 1], [2], [3, 4]]
    result = paired_cluster_bootstrap(
        *[np.asarray(values)[:, None] for values in (y, a, b)],
        [7, 7, 0, 4, 4],
        ["x"],
        compute_multilabel_metrics,
        iterations=13,
        seed=2,
    )

    def f1(ids, prediction):
        tp = sum(y[i] * prediction[i] for i in ids)
        return 2 * tp / sum(y[i] + prediction[i] for i in ids)

    differences = []
    for draw in np.random.default_rng(2).integers(3, size=(13, 3)):
        ids = [i for group in draw for i in clusters[group] if not np.isnan(y[i])]
        if ids:
            differences.append(f1(ids, b) - f1(ids, a))
    assert len(differences) == 12
    for key in ("macro_f1", "micro_f1"):
        assert result["valid_iterations"][key] == len(differences)
        assert result["percentile_95"][key] == pytest.approx(
            np.quantile(differences, [0.025, 0.975])
        )


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8])
def test_bootstrap_converts_scalar_scores_before_quantiles_and_subtraction(dtype):
    target = np.ones((3, 1), dtype=dtype)

    def metric(y, p, labels):
        return dict.fromkeys(("micro_f1", "macro_f1"), p[0, 0])

    args = dict(
        groups=[0, 1, 2],
        labels=["x"],
        metric_fn=metric,
        iterations=np.int8(5),
        seed=np.uint8(7),
    )
    single = cluster_bootstrap(target, target, **args)
    paired = paired_cluster_bootstrap(target, target, np.zeros_like(target), **args)
    assert single["percentile_95"]["micro_f1"] == [1.0, 1.0]
    assert paired["percentile_95"]["macro_f1"] == [-1.0, -1.0]
    json.dumps([single, paired], allow_nan=False)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("paired", [False, True])
def test_bootstrap_rejects_nonfinite_callback_scores(value, paired):
    target = np.ones((2, 1))

    def metric(y, p, labels):
        return {"micro_f1": 1.0, "macro_f1": value}

    fn = paired_cluster_bootstrap if paired else cluster_bootstrap
    predictions = (target, target) if paired else (target,)
    with pytest.raises(ValueError, match="finite"):
        fn(target, *predictions, [0, 1], ["x"], metric, iterations=2)


def test_probability_metrics_cannot_overwrite_label_results():
    with pytest.raises(ValueError, match="unique"):
        probability_metrics([[1, 0]], [[1, 0]], ["x", "x"])


def test_brier_score_squares_small_errors_in_double_precision():
    p = np.array([[1e-25]], dtype=np.float32)
    with np.errstate(all="raise"):
        result = probability_metrics([[0]], p, ["x"])
    assert result["brier_score"] == float(p[0, 0]) ** 2


@pytest.mark.parametrize(
    "target",
    [
        np.array([[1 + 0j]]),
        np.array([[1 + 2j]]),
        np.array([[1 + 2j]], dtype=object),
        np.array([[np.complex64(1 + 2j)]], dtype=object),
        np.array([[np.array(1 + 1e-80j)]], dtype=object),
        np.array([["1+2j"]]),
        np.array([["1+2j"]], dtype=object),
    ],
)
def test_nonreal_targets_cannot_silently_become_binary(target):
    with pytest.raises(ValueError, match="binary"):
        observed_targets(target)
    with pytest.raises(ValueError, match="binary"):
        probability_metrics(target, [[1]], ["x"])
    with pytest.raises(ValueError, match="binary"):
        cluster_bootstrap(target, [[1]], [0], ["x"], compute_multilabel_metrics)


@pytest.mark.parametrize(
    "target",
    [
        np.array([[1, 2j]]),
        np.array([[1, 2j]]).astype(object),
        np.array([[1, 2j]], dtype=object),
        np.array([["1", "unknown"]]),
        np.array([["1", object()]], dtype=object),
    ],
)
def test_masked_placeholders_are_ignored_before_coercion(target):
    values, mask = observed_targets(target, [[True, False]])
    np.testing.assert_array_equal(values, [[1, 0]])
    np.testing.assert_array_equal(mask, [[True, False]])
    with pytest.raises(ValueError, match="binary"):
        observed_targets(target, [[False, True]])


@pytest.mark.parametrize(
    "target",
    [
        np.array([[1 - 1e-8, 0, np.nan]]),
        np.array([["0.99999999", "0", "nan"]]),
        np.array([[1 - 1e-8, "0", np.nan]], dtype=object),
        [[True, "0", np.nan]],
    ],
)
def test_observed_targets_keep_float32_coercion(target):
    values, mask = observed_targets(target)
    assert values.dtype == np.float32
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(values, [[1, 0, 0]])
    np.testing.assert_array_equal(mask, [[True, True, False]])


@pytest.mark.parametrize("column", range(3))
@pytest.mark.parametrize("size", [0, 2])
def test_strata_require_one_matrix_row_per_record(column, size):
    matrices = [np.ones((1, 1))] * 3
    matrices[column] = np.ones((size, 1))
    with pytest.raises(ValueError, match="dimensions"):
        stratified_metrics(
            [{"sequence": range(1)}], *matrices, ["x"], compute_multilabel_metrics
        )


def test_empty_strata_still_require_a_defined_label():
    empty = np.empty((0, 0))
    with pytest.raises(ValueError, match="At least one target label"):
        stratified_metrics([], empty, empty, empty, [], compute_multilabel_metrics)


@pytest.mark.parametrize("available", [[np.nan], [2], [-1]])
def test_strata_reject_invalid_availability_before_boolean_cast(available):
    x = np.ones((1, 1))
    with pytest.raises(ValueError, match="Score availability"):
        stratified_metrics(
            [{"sequence": range(1)}],
            x,
            x,
            x,
            ["x"],
            compute_multilabel_metrics,
            available,
        )


def test_strata_distinguish_zero_from_missing_and_count_unscored_decisions():
    rows = [
        {"sequence": range(512), "fragment": 0, "organism_group": np.nan},
        {"sequence": range(513), "fragment": None},
    ]
    result = stratified_metrics(
        rows,
        [[1], [1]],
        [[1], [0]],
        [[1], [np.nan]],
        ["x"],
        compute_multilabel_metrics,
        score_available=[1, 0],
    )
    assert result["fragment:0"]["scored_rows"] == 1
    assert result["fragment:unknown"]["brier_score"] is None
    assert result["organism:unknown"]["score_coverage"] == 0.5
    assert result["organism:unknown"]["micro_f1"] == pytest.approx(2 / 3)
    assert result["length:513-1022"]["observed_count"] == 0
