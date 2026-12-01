from scripts.ci_matrix import core_matrix


def test_platform_sensitive_changes_keep_all_supported_combinations():
    matrix = core_matrix("push", ["cdskit/atomicio.py"])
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
