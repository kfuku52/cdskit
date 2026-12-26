"""Partition audits and probability metrics shared by localization experiments."""

import numpy as np

from cdskit.localize_labels import observed_targets
from cdskit.provenance import json_rows_digest


def normalize_partition_id(value):
    """Keep zero-valued identifiers; normalize missing table values to None."""
    if value is None or (
        isinstance(value, (float, np.floating)) and not np.isfinite(value)
    ):
        return None
    key = str(value).strip()
    return None if key.lower() in {"", "none", "nan", "na", "null"} else key


def _group_members(groups, rows):
    if np.ndim(groups) != 1 or len(groups) != rows:
        raise ValueError("Complete groups must match evaluation rows.")
    members: dict[str, list[int]] = {}
    for i, group in enumerate(groups):
        key = normalize_partition_id(group)
        if key is None:
            raise ValueError("Complete groups must match evaluation rows.")
        members.setdefault(key, []).append(i)
    return members


def _evaluation_targets(target):
    # Check before observed_targets converts to float32 and drops imaginary parts.
    if np.iscomplexobj(target):
        raise ValueError("Observed targets must be binary; use NaN for unknown.")
    return observed_targets(target)


def _bootstrap_inputs(target, predictions, groups, labels, iterations):
    if (
        isinstance(iterations, (bool, np.bool_))
        or not isinstance(iterations, (int, np.integer))
        or iterations < 1
    ):
        raise ValueError("Bootstrap iterations must be a positive integer.")
    target = np.asarray(target)
    predictions = [np.asarray(prediction) for prediction in predictions]
    if (
        target.ndim != 2
        or target.shape[1] != len(labels)
        or any(prediction.shape != target.shape for prediction in predictions)
    ):
        raise ValueError(
            "Bootstrap predictions and labels must match target dimensions."
        )
    # Validate the full population before resampling: a bad row might otherwise
    # escape validation when no draw happens to contain it.
    _evaluation_targets(target)
    if any(not np.isin(prediction, [0, 1]).all() for prediction in predictions):
        raise ValueError("Bootstrap predictions must be binary.")
    return target, predictions, _group_members(groups, len(target))


def assert_disjoint(train_rows, test_rows):
    from cdskit.localize_model import to_canonical_aa_sequence

    accessions = set()
    sequences = set()
    clusters = set()
    for row in train_rows:
        accessions.add(normalize_partition_id(row.get("accession")))
        sequences.add(to_canonical_aa_sequence(row["sequence"]))
        clusters.add(normalize_partition_id(row.get("cluster_id")))
    accessions.discard(None)
    clusters.discard(None)
    overlap = [
        row
        for row in test_rows
        if normalize_partition_id(row.get("accession")) in accessions
        or to_canonical_aa_sequence(row["sequence"]) in sequences
        or normalize_partition_id(row.get("cluster_id")) in clusters
    ]
    if overlap:
        raise ValueError(
            "Partition overlap: {} evaluation rows share accession, sequence or cluster with training.".format(
                len(overlap)
            )
        )


def dataset_digest(rows):
    # Retain row order: out-of-fold probabilities are aligned to this exact table.
    return json_rows_digest(
        ({key: row[key] for key in sorted(row)} for row in rows), sort_keys=True
    )


def assert_model_partitions(model, train_rows, validation_rows):
    """Check resumed checkpoint provenance, including the calibration partition."""
    metadata = model.get("metadata", {})
    for prefix, rows in [("training", train_rows), ("validation", validation_rows)]:
        if metadata.get(prefix + "_data_sha256") != dataset_digest(
            rows
        ) or metadata.get("num_" + prefix + "_rows") != len(rows):
            raise ValueError(
                "Checkpoint {} partition differs from the experiment.".format(prefix)
            )
    assert_disjoint(train_rows, validation_rows)


def grouped_folds(rows, groups, n_folds=5, seed=1):
    if (
        isinstance(n_folds, (bool, np.bool_))
        or not isinstance(n_folds, (int, np.integer))
        or n_folds < 2
    ):
        raise ValueError("n_folds must be an integer of at least 2.")
    members = _group_members(groups, len(rows))
    if len(members) < 2:
        raise ValueError("At least two independent groups are required for evaluation.")
    rng = np.random.default_rng(seed)
    keys = sorted(members)
    rng.shuffle(keys)
    keys.sort(key=lambda key: len(members[key]), reverse=True)
    sizes = np.zeros(min(n_folds, len(keys)), dtype=int)
    folds = np.empty(len(rows), dtype=object)
    for group in keys:
        fold = int(sizes.argmin())
        folds[members[group]] = str(fold)
        sizes[fold] += len(members[group])
    return folds


def average_precision(target, scores):
    raw_scores = scores
    target, scores = np.asarray(target), np.asarray(scores)
    if (
        target.ndim != 1
        or target.shape != scores.shape
        or not np.isin(target, [0, 1]).all()
        or scores.dtype.kind not in "biuf"
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "AP requires matching binary targets and finite numeric scores."
        )
    positives = np.count_nonzero(target)
    if not positives:
        return None  # Undefined for a label with no positives; never silently report 0.
    # Mixed integer inputs can promote to float64 and create false ties.
    # Compare the original Python scalars beyond float64's exact integer range.
    if (
        isinstance(raw_scores, (list, tuple))
        and scores.dtype == np.float64
        and np.any(np.abs(scores) >= 2**53)
    ):
        scores = np.array([np.asarray(s).item() for s in raw_scores], dtype=object)
    # Negating unsigned integers wraps at zero; negating booleans fails.
    # Ties are evaluated as a group, so reversing their internal order is safe.
    order = np.argsort(scores, kind="stable")[::-1]
    truth, ordered = target[order], scores[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(ordered) - 1]
    # Accumulate counts as integers even for low-precision floating targets.
    tp = np.cumsum(truth == 1)[ends]
    precision = tp / (ends + 1)
    recall = tp / positives
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def probability_metrics(target, probability, labels):
    target, probability = np.asarray(target), np.asarray(probability)
    if (
        target.shape != probability.shape
        or target.ndim != 2
        or target.shape[1] != len(labels)
    ):
        raise ValueError("Invalid probability metric dimensions.")
    if len(set(labels)) != len(labels):
        raise ValueError("Probability metrics require unique labels.")
    if (
        probability.dtype.kind not in "biuf"
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("Probabilities must be finite values in [0, 1].")
    target, mask = _evaluation_targets(target)
    per_label = {
        name: average_precision(target[mask[:, i], i], probability[mask[:, i], i])
        for i, name in enumerate(labels)
    }
    supported = [value for value in per_label.values() if value is not None]
    return {
        "average_precision_by_label": per_label,
        "reliability_by_label": {
            name: reliability_bins(target[mask[:, i], i], probability[mask[:, i], i])
            for i, name in enumerate(labels)
        },
        "macro_average_precision_observed": float(np.mean(supported))
        if supported
        else None,
        "micro_average_precision": average_precision(target[mask], probability[mask]),
        "observed_count": int(mask.sum()),
        "observed_count_by_label": {
            name: int(mask[:, i].sum()) for i, name in enumerate(labels)
        },
        "unknown_count": int((~mask).sum()),
        "brier_score": float(
            np.mean((target[mask].astype(float) - probability[mask]) ** 2)
        )
        if mask.any()
        else None,
    }


def stratified_metrics(
    rows, target, prediction, probability, labels, metric_fn, score_available=None
):
    target, prediction, probability = map(np.asarray, (target, prediction, probability))
    if len(labels) == 0:
        raise ValueError("At least one target label is required.")
    shape = (len(rows), len(labels))
    if any(matrix.shape != shape for matrix in (target, prediction, probability)):
        raise ValueError("Invalid stratified metric dimensions.")
    available = (
        np.ones(len(rows), dtype=bool)
        if score_available is None
        else np.asarray(score_available)
    )
    if available.shape != (len(rows),) or not np.isin(available, [0, 1]).all():
        raise ValueError("Score availability must match evaluation rows and be binary.")
    available = available.astype(bool, copy=False)
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        organism = normalize_partition_id(row.get("organism_group")) or "unknown"
        length = len(row["sequence"])
        length_bin = (
            "<=512" if length <= 512 else "513-1022" if length <= 1022 else ">1022"
        )
        strata = ["organism:" + organism, "length:" + length_bin]
        strata.extend(
            key + ":" + (normalize_partition_id(row.get(key)) or "unknown")
            for key in ("compartment", "fragment", "isoform")
        )
        for group in strata:
            groups.setdefault(group, []).append(i)
    result = {}
    for name, ids in sorted(groups.items()):
        metrics = metric_fn(target[ids], prediction[ids], labels)
        scored = np.asarray(ids)[available[ids]]
        metrics.update(probability_metrics(target[scored], probability[scored], labels))
        if score_available is not None:
            metrics["scored_rows"] = len(scored)
            metrics["unscored_rows"] = len(ids) - len(scored)
            metrics["score_coverage"] = len(scored) / len(ids)
        result[name] = metrics
    return result


def _f1_from_counts(counts):
    def f1(tp, fp, fn):
        precision = float(tp) / float(tp + fp) if tp + fp else 0.0
        recall = float(tp) / float(tp + fn) if tp + fn else 0.0
        return (
            (2.0 * precision * recall) / (precision + recall)
            if precision + recall
            else 0.0
        )

    supported = [
        f1(int(tp), int(fp), int(fn)) for tp, fp, fn, observed in counts if observed
    ]
    tp, fp, fn, observed = (int(value) for value in counts.sum(axis=0))
    return {
        "macro_f1": float(np.mean(supported)) if supported else None,
        "micro_f1": f1(tp, fp, fn) if observed else None,
    }


def _bootstrap_draws(
    target, predictions, clusters, labels, metric_fn, iterations, seed
):
    # Only the established metric has these sufficient statistics. Arbitrary
    # callbacks retain their original row-level inputs and invocation count.
    from cdskit.deeploc_benchmark import compute_multilabel_metrics

    counts = None
    if (
        metric_fn is compute_multilabel_metrics
        and target.dtype.kind in "biuf"
        and np.isin(target[~np.isnan(target)], [0, 1]).all()
        and len(set(labels)) == len(labels)
    ):
        truth, observed = observed_targets(target)
        cells = np.stack(
            [
                np.stack(
                    [
                        (truth == 1) & (prediction == 1) & observed,
                        (truth == 0) & (prediction == 1) & observed,
                        (truth == 1) & (prediction == 0) & observed,
                        observed,
                    ],
                    axis=-1,
                )
                for prediction in predictions
            ],
            axis=1,
        )
        counts = np.stack([cells[ids].sum(axis=0) for ids in clusters])
    rng = np.random.default_rng(seed)
    for _ in range(iterations):
        draw = rng.integers(len(clusters), size=len(clusters))
        if counts is not None:
            yield [_f1_from_counts(value) for value in counts[draw].sum(axis=0)]
        else:
            ids = np.concatenate([clusters[i] for i in draw])
            yield [
                metric_fn(target[ids], prediction[ids], labels)
                for prediction in predictions
            ]


def _bootstrap_score(value):
    score = float(value)
    if not np.isfinite(score):
        raise ValueError("Bootstrap F1 scores must be finite or None.")
    return score


def cluster_bootstrap(
    target, prediction, groups, labels, metric_fn, iterations=200, seed=1
):
    target, predictions, members = _bootstrap_inputs(
        target, [prediction], groups, labels, iterations
    )
    if len(members) < 2:
        return {"status": "insufficient_clusters"}
    clusters = list(members.values())
    samples: dict[str, list[float]] = {"macro_f1": [], "micro_f1": []}
    for (metrics,) in _bootstrap_draws(
        target, predictions, clusters, labels, metric_fn, iterations, seed
    ):
        for key in samples:
            if metrics[key] is not None:
                samples[key].append(_bootstrap_score(metrics[key]))
    return {
        "status": "ok" if all(samples.values()) else "insufficient_observations",
        "iterations": int(iterations),
        "seed": int(seed) if isinstance(seed, np.integer) else seed,
        "cluster_count": len(clusters),
        "percentile_95": {
            key: np.quantile(values, [0.025, 0.975]).tolist() if values else None
            for key, values in samples.items()
        },
    }


def reliability_bins(target, probability, bins=10):
    """Descriptive calibration bins over observed labels (not proof of calibration)."""
    target, probability = np.asarray(target), np.asarray(probability)
    flat_selection = (
        probability.ndim > 0
        and target.shape == probability.shape
        and target.flags.c_contiguous
        and probability.flags.c_contiguous
    )
    if flat_selection:
        target, probability = target.reshape(-1), probability.reshape(-1)
    index_limit = probability.size // np.dtype(np.intp).itemsize
    result = []
    for i in range(bins):
        selected = (probability >= i / bins) & (
            (probability < (i + 1) / bins) if i + 1 < bins else (probability <= 1)
        )
        count = int(selected.sum())
        if flat_selection and 0 < count <= index_limit:
            # Sparse bins share one index scan across both gathers. Keep the
            # index allocation within the size of the original boolean mask.
            selected = np.flatnonzero(selected)
        result.append(
            {
                "lower": i / bins,
                "upper": (i + 1) / bins,
                "count": count,
                "mean_probability": float(probability[selected].mean())
                if count
                else None,
                "positive_fraction": float(target[selected].mean()) if count else None,
            }
        )
    return result


def paired_cluster_bootstrap(
    target,
    prediction_a,
    prediction_b,
    groups,
    labels,
    metric_fn,
    iterations=1000,
    seed=1,
):
    """Paired B-minus-A intervals; related proteins are resampled together."""
    target, predictions, members = _bootstrap_inputs(
        target, [prediction_a, prediction_b], groups, labels, iterations
    )
    if len(members) < 2:
        return {"status": "insufficient_clusters", "cluster_count": len(members)}
    clusters = list(members.values())
    samples: dict[str, list[float]] = {"macro_f1": [], "micro_f1": []}
    for a, b in _bootstrap_draws(
        target, predictions, clusters, labels, metric_fn, iterations, seed
    ):
        for key in samples:
            if a[key] is not None and b[key] is not None:
                samples[key].append(_bootstrap_score(b[key]) - _bootstrap_score(a[key]))
    return {
        "status": "ok" if all(samples.values()) else "insufficient_observations",
        "direction": "B minus A",
        "cluster_count": len(clusters),
        "iterations": int(iterations),
        "seed": int(seed) if isinstance(seed, np.integer) else seed,
        "valid_iterations": {key: len(value) for key, value in samples.items()},
        "percentile_95": {
            key: np.quantile(value, [0.025, 0.975]).tolist() if value else None
            for key, value in samples.items()
        },
    }
