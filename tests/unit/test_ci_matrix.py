import json
import os
import subprocess
from unittest.mock import patch

import pytest

from scripts.ci_matrix import core_matrix, main


@pytest.mark.parametrize("path", ["cdskit/atomicio.py", "setup.py"])
def test_platform_sensitive_changes_keep_all_supported_combinations(path):
    matrix = core_matrix("push", [path])
    assert len(matrix) == 8
    assert {row["os"] for row in matrix} == {
        "ubuntu-latest",
        "macos-latest",
        "windows-latest",
    }
    assert {row["python-version"] for row in matrix} == {
        "3.11",
        "3.12",
        "3.13",
        "3.14",
    }
    assert len(core_matrix("pull_request", [path])) == 4


def test_ml_only_changes_keep_core_boundaries_without_platform_jobs():
    assert core_matrix(
        "push", ["cdskit/targetp_torch.py", "tests/ml/test_targetp_torch.py"]
    ) == [
        {"os": "ubuntu-latest", "python-version": "3.11"},
        {"os": "ubuntu-latest", "python-version": "3.14"},
    ]


def test_scheduled_and_manual_runs_never_lose_platform_coverage():
    for event in ["schedule", "workflow_dispatch"]:
        assert len(core_matrix(event, [])) == 8
    assert len(core_matrix("pull_request", ["uv.lock"])) == 4


def test_localization_io_changes_keep_platform_coverage():
    for path in (
        "cdskit/localize_models.py",
        "cdskit/localize_pipeline.py",
        "cdskit/localize_pipeline_stages.py",
        "cdskit/localize_pickle.py",
        "cdskit/localize_model.py",
        "cdskit/targetp_oof_cache.py",
    ):
        assert len(core_matrix("push", [path])) == 8
        assert len(core_matrix("pull_request", [path])) == 4


@pytest.fixture
def run_matrix(tmp_path, monkeypatch, capsys):
    output = tmp_path / "github_output"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    def run(event, base=None):
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)
        if base is None:
            monkeypatch.delenv("BASE_SHA", raising=False)
        else:
            monkeypatch.setenv("BASE_SHA", base)
        main()
        (line,) = output.read_text(encoding="utf-8").splitlines()
        key, value = line.split("=", 1)
        assert key == "core_matrix"
        matrix = json.loads(value)
        assert json.loads(capsys.readouterr().out) == {
            "matrix": matrix,
            "platform_coverage": any(row["os"] != "ubuntu-latest" for row in matrix),
        }
        return matrix

    return run


@pytest.mark.parametrize(("event", "expected_jobs"), [("push", 8), ("pull_request", 4)])
def test_missing_base_keeps_platform_coverage_without_git(
    run_matrix, event, expected_jobs
):
    with patch("scripts.ci_matrix.subprocess") as git:
        assert len(run_matrix(event)) == expected_jobs
        assert not git.mock_calls


@pytest.mark.parametrize(
    ("changed", "expected_jobs"),
    [
        (b"docs/file with spaces\ncdskit/fake.py\0docs/\xff.md\0", 2),
        (b"tests/ml/odd\tname.py\0tests/ml/\xff.py\0", 2),
        (b"docs/file with spaces.md\0cdskit/\xff\tname.py\0", 8),
        (b"docs/\xff.md\0setup.py\0", 8),
    ],
)
def test_nul_delimited_git_paths(run_matrix, changed, expected_jobs):
    with patch("scripts.ci_matrix.subprocess") as git:
        git.run.return_value.returncode = 0
        git.check_output.return_value = changed
        assert len(run_matrix("push", "a" * 40)) == expected_jobs
        assert "-z" in git.check_output.call_args.args[0]


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("event", "destination"),
    [("push", "docs/example.md"), ("pull_request", "tests/ml/example.py")],
)
def test_rename_out_of_core_keeps_platform_coverage(
    run_matrix, tmp_path, monkeypatch, event, destination
):
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "--quiet", "--template=", "--object-format=sha1")
    source = tmp_path / "cdskit" / "example.py"
    source.parent.mkdir()
    source.write_text("example\n", encoding="utf-8")
    git("add", ".")
    base = git("write-tree")
    target = tmp_path / destination
    target.parent.mkdir(parents=True)
    source.rename(target)
    git("add", "-A")
    # Point HEAD at the second tree without creating commits or needing an identity.
    git("update-ref", "refs/fixtures/moved", git("write-tree"))
    git("symbolic-ref", "HEAD", "refs/fixtures/moved")
    assert git("diff", "--name-only", base, "HEAD") == destination
    assert run_matrix(event, base) == core_matrix(event, ["cdskit/example.py"])
