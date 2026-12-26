import pytest

from cdskit.output_bundle import new_directory


def _directory_symlink(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("Directory symlinks are unavailable")


def test_publish_through_symlink_followed_by_dotdot(tmp_path):
    child = tmp_path / "actual" / "child"
    child.mkdir(parents=True)
    link = tmp_path / "link"
    _directory_symlink(link, child)
    parent = link / ".."
    destination = parent / "out"
    before = set(parent.iterdir())

    with new_directory(destination) as stage:
        assert stage.parent.parent.samefile(parent)
        (stage / "first").write_text("one")
        (stage / "second").write_text("two")
        assert not destination.exists()

    assert set(parent.iterdir()) == before | {destination}
    assert (destination / "first").read_text() == "one"
    assert (destination / "second").read_text() == "two"


def test_relative_publication_survives_chdir(tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    with new_directory("out") as stage:
        monkeypatch.chdir(other)
        (stage / "complete").touch()

    assert (tmp_path / "out" / "complete").is_file()
    assert set(tmp_path.iterdir()) == {other, tmp_path / "out"}
    assert not list(other.iterdir())


def test_failure_cleans_up_after_chdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "new" / "nested"
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        new_directory("new/nested/out") as stage,
    ):
        (stage / "partial").touch()
        monkeypatch.chdir(parent)
        raise RuntimeError("interrupted")

    assert not list(parent.iterdir())


@pytest.mark.parametrize("at_entry", [True, False], ids=["existing", "competitor"])
@pytest.mark.parametrize("kind", ["file", "directory", "dangling"])
def test_reject_occupied_destination(tmp_path, monkeypatch, at_entry, kind):
    parent = tmp_path / "parent"
    parent.mkdir()
    monkeypatch.chdir(parent)
    destination = parent / "out"

    def occupy():
        if kind == "file":
            destination.write_text("keep")
        elif kind == "directory":
            destination.mkdir()
        else:
            _directory_symlink(destination, tmp_path / "missing")

    if at_entry:
        occupy()
    with pytest.raises(ValueError, match="already exists"), new_directory("out"):
        if at_entry:
            pytest.fail("Existing destinations must be rejected before staging")
        monkeypatch.chdir(tmp_path)
        occupy()

    assert list(parent.iterdir()) == [destination]
    if kind == "file":
        assert destination.read_text() == "keep"
    elif kind == "directory":
        assert destination.is_dir()
    else:
        assert destination.is_symlink()


@pytest.mark.parametrize("destination", ["", "-"])
def test_require_directory_path(tmp_path, monkeypatch, destination):
    monkeypatch.chdir(tmp_path)
    with (
        pytest.raises(ValueError, match="path is required"),
        new_directory(destination),
    ):
        pytest.fail("Invalid destinations must be rejected before staging")
    assert not list(tmp_path.iterdir())
