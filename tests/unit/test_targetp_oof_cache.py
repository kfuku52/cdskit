"""Reject stale or malformed cached predictions before resumed evaluation."""

import numpy as np
import pytest

from cdskit.targetp_blend import (
    _load_oof_fold_npz,
    _load_oof_npz,
    _save_oof_fold_npz,
    _save_oof_npz,
)

_NAMES = ("B", "A")
_MAX_INDEX = np.iinfo(np.int64).max


def _cache_data(fold):
    data = dict(
        prob_matrix=np.array([[0.75, 0.25], [0.0, 0.999999]], dtype=np.float32),
        true_idx=np.array([1, 0], dtype=np.uint8),
        class_names=_NAMES,
        cache_key="expected",
    )
    if fold:
        data.update(
            row_index=np.array([_MAX_INDEX, 4], dtype=np.uint64), fold_label="f"
        )
    return data


def _load(path, fold):
    if fold:
        return _load_oof_fold_npz(path, _NAMES, cache_key="expected")
    return _load_oof_npz(path, cache_key="expected")


@pytest.mark.parametrize("fold", [False, True])
def test_cache_roundtrip_preserves_scores_order_and_format(tmp_path, fold):
    path = tmp_path / "cache.npz"
    data = _cache_data(fold)
    data["class_names"] = np.array(_NAMES, dtype="U8")
    if fold:
        _save_oof_fold_npz(path, **data)
        rows, scores, targets = _load(path, fold)
        assert rows.tolist() == [_MAX_INDEX, 4]
    else:
        _save_oof_npz(path, **data)
        scores, targets, names = _load(path, fold)
        assert names == list(_NAMES)
    np.testing.assert_array_equal(scores, data["prob_matrix"])
    np.testing.assert_array_equal(targets, data["true_idx"])
    with np.load(path, allow_pickle=False) as stored:
        assert set(stored.files) == set(data)
        assert stored["prob_matrix"].dtype == np.float64
        assert stored["true_idx"].dtype == np.int64
        assert stored["class_names"].dtype == data["class_names"].dtype
        assert stored["class_names"].tolist() == list(_NAMES)
        if fold:
            assert stored["row_index"].dtype == np.int64
            assert stored["fold_label"].item() == "f"


@pytest.mark.parametrize("names", [iter(_NAMES), np.array(_NAMES, dtype=object)])
def test_fold_class_names_roundtrip_without_pickle(tmp_path, names):
    path = tmp_path / "cache.npz"
    data = _cache_data(True)
    data["class_names"] = names
    _save_oof_fold_npz(path, **data)
    _load(path, True)


def _check_rejection(path, fold, field, value):
    data = _cache_data(fold)
    save = _save_oof_fold_npz if fold else _save_oof_npz
    match = {
        "row_index": "row indices",
        "true_idx": "target indices",
        "class_names": "class names",
    }.get(field)
    save(path, **data)
    original = path.read_bytes()
    data[field] = value
    with pytest.raises(ValueError, match=match):
        save(path, **data)
    assert path.read_bytes() == original

    # Bypass the writer to exercise the same checks on a corrupt archive.
    np.savez(path, **data)
    with pytest.raises(ValueError, match=match):
        _load(path, fold)


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prob_matrix", [[np.nan, 0], [0, 1]]),
        ("prob_matrix", [[-0.1, 1.1], [0, 1]]),
        ("prob_matrix", np.ones((2, 3)) / 3),
        ("prob_matrix", [[0.1, 0.1], [0, 1]]),
        ("prob_matrix", np.array([[1 + 1j, 0], [0, 1]])),
        ("prob_matrix", np.array([[np.complex64(1 + 1j), 0], [0, 1]], dtype=object)),
        ("true_idx", [0, 0.5]),
        ("true_idx", [0.0, 1.0]),
        ("true_idx", [False, True]),
        ("true_idx", [0, -1]),
        ("true_idx", [0, 2]),
        ("true_idx", np.array([0, _MAX_INDEX + 1], dtype=np.uint64)),
        ("true_idx", [[0, 1]]),
        ("class_names", "BA"),
        ("class_names", [["B"], ["A"]]),
        ("class_names", ["B", "B"]),
    ],
)
def test_invalid_predictions_cannot_replace_or_load_cache(tmp_path, fold, field, value):
    _check_rejection(tmp_path / "cache.npz", fold, field, value)


@pytest.mark.parametrize(
    "rows",
    [
        [4, 4],
        [4, -1],
        [4, 7.5],
        [4],
        [True, False],
        np.array([4, _MAX_INDEX + 1], dtype=np.uint64),
    ],
)
def test_invalid_fold_rows_cannot_replace_or_load_cache(tmp_path, rows):
    _check_rejection(tmp_path / "fold.npz", True, "row_index", rows)


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("key", [None, "other dataset or training settings"])
def test_cache_requires_matching_provenance(tmp_path, fold, key):
    path = tmp_path / "cache.npz"
    data = _cache_data(fold)
    if key is None:
        del data["cache_key"]
    else:
        data["cache_key"] = key
    np.savez(path, **data)
    with pytest.raises(ValueError, match="cache"):
        _load(path, fold)


@pytest.mark.parametrize("names", [["A", "B"], "BA"])
def test_fold_requires_matching_class_order(tmp_path, names):
    path = tmp_path / "fold.npz"
    _save_oof_fold_npz(path, **_cache_data(True))
    with pytest.raises(ValueError, match="Class names"):
        _load_oof_fold_npz(path, names)


def test_legacy_fallback_targets_are_validated(tmp_path):
    path = tmp_path / "cache.npz"
    data = _cache_data(False)
    targets = data.pop("true_idx")
    np.savez(path, **data)
    with pytest.raises(KeyError, match="true_idx"):
        _load_oof_npz(path)
    with pytest.raises(ValueError, match="target indices"):
        _load_oof_npz(path, fallback_true_idx=[0, 0.5])
    _, loaded, _ = _load_oof_npz(path, fallback_true_idx=targets)
    np.testing.assert_array_equal(loaded, targets)
    assert loaded.dtype == targets.dtype
