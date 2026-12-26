import json
from unittest.mock import ANY, Mock

import pytest

from cdskit import localize_bilstm, localize_pickle
from cdskit.localize_model import load_localize_model


MODEL = {
    "model_type": "nearest_centroid_v1",
    "localization_model": {},
    "perox_model": {},
    "feature_names": [],
}


@pytest.fixture
def torch_load(monkeypatch):
    torch = Mock(spec=["load"])
    monkeypatch.setattr(localize_bilstm, "require_torch", lambda: (torch, None))
    return torch.load


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"mock checkpoint")
    return path


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"allow_unsafe": False},
        {"allow_unsafe": "false"},
        {"allow_unsafe": "no"},
        {"allow_unsafe": "0"},
        {"allow_unsafe": "true"},
        {"allow_unsafe": "yes"},
        {"allow_unsafe": 1},
    ],
)
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (TypeError, "cannot perform safe model loading"),
        (RuntimeError, "unsafe pickle deserialization"),
    ],
)
def test_legacy_load_requires_true(
    checkpoint, torch_load, recwarn, options, error, message
):
    torch_load.side_effect = error
    with pytest.raises(ValueError, match=message):
        load_localize_model(checkpoint, **options)
    torch_load.assert_called_once_with(ANY, map_location="cpu", weights_only=True)
    assert not recwarn


@pytest.mark.parametrize("allow_unsafe", ["false", 1, True])
def test_safe_loads_do_not_require_or_use_opt_in(
    tmp_path, checkpoint, torch_load, recwarn, allow_unsafe
):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(MODEL), encoding="utf-8")
    model = load_localize_model(path, allow_unsafe=allow_unsafe)
    assert model["model_type"] == MODEL["model_type"]
    torch_load.assert_not_called()

    torch_load.return_value = {"model": MODEL}
    model = load_localize_model(checkpoint, allow_unsafe=allow_unsafe)
    assert model["model_type"] == MODEL["model_type"]
    torch_load.assert_called_once_with(ANY, map_location="cpu", weights_only=True)
    assert not recwarn


@pytest.mark.parametrize(
    ("error", "legacy_options"),
    [
        (TypeError, {}),
        (RuntimeError, {"weights_only": False, "pickle_module": localize_pickle}),
    ],
)
def test_warns_once_before_legacy_read(checkpoint, torch_load, error, legacy_options):
    attempts = []

    def load(stream, **options):
        attempts.append((len(recorded), stream.read(), options))
        if len(attempts) == 1:
            raise error
        return MODEL

    torch_load.side_effect = load
    with pytest.warns(
        RuntimeWarning,
        match="Loading a trusted legacy model with pickle deserialization enabled",
    ) as recorded:
        model = load_localize_model(checkpoint, allow_unsafe=True)

    assert model["model_type"] == MODEL["model_type"]
    assert len(recorded) == 1
    assert attempts == [
        (0, b"mock checkpoint", {"map_location": "cpu", "weights_only": True}),
        (1, b"mock checkpoint", {"map_location": "cpu", **legacy_options}),
    ]
