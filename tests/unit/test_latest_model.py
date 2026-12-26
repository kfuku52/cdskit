import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Event
from unittest.mock import Mock

import pytest
from filelock import FileLock, Timeout

from cdskit import latest_model

DATA = b"fixture"
FROZEN = {"filename": "model.pt", "sha256": hashlib.sha256(DATA).hexdigest()}
SPEC = dict(FROZEN, url="mock")
INVALID_SPECS = [
    ([], "object"),
    (None, "object"),
    ({"url": "mock", "sha256": SPEC["sha256"]}, "filename"),
    (dict(SPEC, filename="../outside.pt"), "filename"),
    (dict(SPEC, filename="bad\0name"), "filename"),
    ({"filename": "model.pt", "url": "mock"}, "sha256"),
    (dict(SPEC, sha256=None), "sha256"),
    (dict(SPEC, sha256="a" * 63), "sha256"),
    (dict(SPEC, sha256="z" * 64), "sha256"),
]


@pytest.fixture
def resolve(tmp_path):
    def unexpected(*args):
        pytest.fail("unexpected model selection or download")

    return partial(
        latest_model.resolve, tmp_path, selector=unexpected, opener=unexpected
    )


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "latest" / SPEC["filename"]
    path.parent.mkdir()
    path.write_bytes(DATA)
    return path


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        *INVALID_SPECS,
        (b'{"filename":', "JSON"),
        (b"\xff", "utf-8"),
        (b'{"sha256":NaN}', "invalid JSON number"),
        (
            b'{"filename":"other.pt",' + json.dumps(SPEC).encode()[1:],
            "duplicate.*filename",
        ),
    ],
)
def test_invalid_manifest_stays_frozen(resolve, checkpoint, spec, reason):
    manifest = checkpoint.with_name("selection.json")
    body = spec if isinstance(spec, bytes) else json.dumps(spec).encode()
    manifest.write_bytes(body)
    with pytest.raises(ValueError, match=reason) as error:
        resolve()
    assert manifest.name in str(error.value)
    assert manifest.read_bytes() == body
    assert checkpoint.read_bytes() == DATA


def test_dangling_manifest_stays_frozen(resolve, checkpoint):
    manifest = checkpoint.with_name("selection.json")
    target = checkpoint.with_name("missing.json")
    try:
        manifest.symlink_to(target.name)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks unavailable")
    with pytest.raises(FileNotFoundError, match=r"selection\.json"):
        resolve()
    assert manifest.parent / manifest.readlink() == target
    assert not target.exists()
    assert checkpoint.read_bytes() == DATA


def test_legacy_selection_verifies_without_fetching(resolve, checkpoint):
    manifest = checkpoint.with_name("selection.json")
    body = json.dumps(FROZEN)
    manifest.write_text(body, encoding="utf-8")
    assert resolve() == checkpoint
    with pytest.raises(ValueError, match="Frozen"):
        resolve(feature_schema="v1")
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"checksum mismatch.*model\.pt"):
        resolve()
    assert checkpoint.read_bytes() == b"changed"
    checkpoint.unlink()
    with pytest.raises(FileNotFoundError, match=r"model\.pt"):
        resolve()
    assert not checkpoint.exists()
    assert manifest.read_text(encoding="utf-8") == body


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        *INVALID_SPECS,
        (FROZEN, "url"),
        (dict(SPEC, url="  "), "url"),
        (dict(SPEC, url=123), "url"),
        (dict(SPEC, sha256=b"invalid"), "sha256"),
        (dict(SPEC, extra=object()), "JSON"),
        (dict(SPEC, extra={1: "first", "1": "second"}), "duplicate"),
    ],
)
def test_invalid_selector_fails_before_download(resolve, checkpoint, spec, reason):
    with pytest.raises(ValueError, match=reason):
        resolve(selector=lambda: spec)
    assert checkpoint.read_bytes() == DATA
    assert not checkpoint.with_name("selection.json").exists()


def test_selector_validates_the_url_in_the_json_snapshot(resolve):
    class BlankURL(str):
        def strip(self, chars=None):
            return "mock"

    with pytest.raises(ValueError, match="url"):
        resolve(selector=lambda: dict(SPEC, url=BlankURL(" ")))


def test_opener_cannot_change_frozen_selection(resolve):
    spec = dict(SPEC, extra={1: ["original"]})
    expected = dict(SPEC, extra={"1": ["original"]})

    def open_stream(url):
        assert url == SPEC["url"]
        spec["sha256"] = "0" * 64
        spec["extra"][1].append("changed")
        return io.BytesIO(DATA)

    path = resolve(selector=lambda: spec, opener=open_stream)
    assert json.loads(path.with_name("selection.json").read_bytes()) == expected
    assert resolve() == path


def test_concurrent_first_selection(resolve, tmp_path, monkeypatch):
    waiting = Event()

    class ObservedLock(FileLock):
        def acquire(self):
            try:
                return super().acquire(timeout=0)
            except Timeout:
                waiting.set()
                return super().acquire(timeout=5)

    monkeypatch.setattr(latest_model, "FileLock", ObservedLock)

    def select():
        assert waiting.wait(timeout=5)
        return SPEC

    selector = Mock(side_effect=select)
    opener = Mock(return_value=io.BytesIO(DATA))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [
            pool.submit(resolve, selector=selector, opener=opener) for _ in range(2)
        ]
    path = tmp_path / "latest" / SPEC["filename"]
    assert [result.result() for result in results] == [path, path]
    selector.assert_called_once_with()
    opener.assert_called_once_with("mock")
    assert path.read_bytes() == DATA
    assert json.loads(path.with_name("selection.json").read_bytes()) == SPEC


def test_failed_selection_can_be_retried(resolve, checkpoint):
    spec = dict(SPEC, sha256=hashlib.sha256(b"new").hexdigest())
    opener = Mock(side_effect=[io.BytesIO(b"partial"), io.BytesIO(b"new")])
    fetch = partial(resolve, selector=lambda: spec, opener=opener)
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch()
    assert checkpoint.read_bytes() == DATA
    assert not checkpoint.with_name("selection.json").exists()
    assert fetch() == checkpoint
    assert checkpoint.read_bytes() == b"new"
    assert resolve(allow_download=False) == checkpoint
