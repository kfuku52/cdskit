from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock
from urllib.parse import parse_qs, quote, urlsplit

import pytest

from scripts import benchmark_ci


REPO = "owner/project"
BRANCH = "Topic/試験+fix&x=%23"
RUNS = f"repos/{REPO}/actions/workflows/benchmark.yml/runs"
BENCHMARK = [
    sys.executable,
    "-m",
    "cdskit.benchmark_hotpaths",
    "--full",
    "--repeats",
    "5",
]
REPORT = {"benchmarks": {"cpu": {"median_seconds": 1.5}}, "process_peak_rss_bytes": 42}


@pytest.fixture
def commands(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_REF_NAME", BRANCH)
    monkeypatch.setenv("GITHUB_RUN_ID", "999")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    commands = Mock(spec=subprocess)
    monkeypatch.setattr(benchmark_ci, "subprocess", commands)
    return commands


def _ago(days):
    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run(run_id, **fields):
    return {
        "id": run_id,
        "head_branch": BRANCH,
        "status": "completed",
        "conclusion": "success",
        **fields,
    }


def _api(commands, runs, artifacts):
    requests = []

    def check_output(command, *, text):
        assert command[:2] == ["gh", "api"] and text
        url = urlsplit(command[2])
        query = parse_qs(url.query)
        page = int(query.pop("page")[0])
        size = int(query.pop("per_page")[0])
        assert 1 <= size <= 100
        if url.path == RUNS:
            assert query == {"branch": [BRANCH], "status": ["success"]}
            assert f"branch={quote(BRANCH, safe='')}" in url.query
            requests.append(("runs", page))
            key, rows = "workflow_runs", runs
        else:
            run_id = int(url.path.split("/")[-2])
            assert url.path == f"repos/{REPO}/actions/runs/{run_id}/artifacts"
            requests.append((run_id, page))
            key, rows = "artifacts", artifacts[run_id]
        return json.dumps(
            {"total_count": len(rows), key: rows[(page - 1) * size : page * size]}
        )

    commands.check_output.side_effect = check_output
    return requests


def test_newest_retained_baseline_across_run_and_artifact_pages(commands):
    runs = [
        _run(999, updated_at=_ago(0)),
        _run(998, head_branch=BRANCH.lower(), updated_at=_ago(0)),
        _run(997, conclusion="failure", updated_at=_ago(0)),
        _run(996, status="in_progress", updated_at=_ago(0)),
        _run(995, updated_at=_ago(1)),
        *[_run(i, updated_at=_ago(35)) for i in range(194, 99, -1)],
        # This run was created before the retention window but rerun recently.
        _run(42, created_at=_ago(40), updated_at=_ago(2)),
    ]
    artifacts = [
        {"name": "cpu-hotpaths-older", "expired": False, "created_at": _ago(4)},
        *[{"name": "other", "expired": False}] * 99,
        {"name": "cpu-hotpaths-abc", "expired": False, "created_at": _ago(2)},
    ]
    # A later run update does not imply a later artifact upload.
    earlier = {"name": "cpu-hotpaths-old", "expired": False, "created_at": _ago(3)}
    requests = _api(commands, runs, {995: [earlier], 42: artifacts})
    assert benchmark_ci._find_baseline(REPO) == (42, "cpu-hotpaths-abc")
    assert requests == [("runs", 1), ("runs", 2), (995, 1), (42, 1), (42, 2)]


def test_download_after_ten_misses_and_review_summary(commands, capsys):
    runs = [_run(i) for i in range(52, 40, -1)]
    artifacts = {i: [] for i in range(52, 42, -1)}
    artifacts[42] = [{"name": "cpu-hotpaths-abc", "expired": False}]
    requests = _api(commands, runs, artifacts)
    report = {
        **REPORT,
        "comparison": {
            "status": "review",
            "reason": "Inspect results.",
            "workloads": {
                "cpu": {"time_ratio": 1.5, "status": "slowdown"},
                "absent": {"status": "incomparable"},
            },
        },
    }
    Path("summary").write_text("Earlier step\n")

    def run(command, *, check, stdout=None):
        assert check
        if stdout is None:
            assert command[:-1] == [
                "gh",
                "run",
                "download",
                "42",
                "--repo",
                REPO,
                "--name",
                "cpu-hotpaths-abc",
                "--dir",
            ]
            (Path(command[-1]) / "benchmark.json").write_text('{"previous": true}')
        else:
            assert command[:-1] == [*BENCHMARK, "--baseline"]
            assert json.loads(Path(command[-1]).read_text()) == {"previous": True}
            json.dump(report, stdout)

    commands.run.side_effect = run
    benchmark_ci.main()

    assert requests == [("runs", 1)] + [(i, 1) for i in range(52, 41, -1)]
    assert commands.run.call_count == 2
    assert json.loads(Path("benchmark.json").read_text()) == report
    assert (
        "::warning::Benchmark output changed or median runtime increased by more than 30%"
        in capsys.readouterr().out
    )
    summary = Path("summary").read_text(encoding="utf-8")
    assert summary.startswith(
        "Earlier step\nBenchmark comparison: **review**\n\nInspect results."
    )
    assert (
        "| absent | — | — | incomparable |\n| cpu | 1.500000 | 1.50 | slowdown |"
        in summary
    )
    assert "Process peak RSS: 42 bytes." in summary


def test_no_baseline_skips_old_runs_and_ignores_unusable_artifacts(commands, capsys):
    requests = _api(
        commands,
        [
            _run(4, updated_at=_ago(31)),
            _run(3, created_at=_ago(50)),
            _run(2, updated_at=_ago(28)),
            _run(1, created_at=_ago(31), updated_at=_ago(29)),
        ],
        {
            3: [],
            2: [{"name": "cpu-hotpaths-abc", "expired": True}],
            1: [{"name": "other-cpu-hotpaths-abc", "expired": False}],
        },
    )

    def run(command, *, check, stdout):
        assert check and command == BENCHMARK
        json.dump(REPORT, stdout)

    commands.run.side_effect = run
    benchmark_ci.main()

    assert requests == [("runs", 1), (3, 1), (2, 1), (1, 1)]
    assert commands.run.call_count == 1
    assert capsys.readouterr().out == ""
    summary = Path("summary").read_text(encoding="utf-8")
    assert "Benchmark comparison: **no_baseline**" in summary
    assert "| cpu | 1.500000 | — | not compared |" in summary


def test_discovery_is_bounded_even_for_full_pages(commands):
    runs = [_run(i) for i in range(500)]
    expired = [{"name": "cpu-hotpaths-abc", "expired": True}] * 500
    requests = _api(commands, runs, dict.fromkeys(range(500), expired))
    assert benchmark_ci._find_baseline(REPO) is None
    assert len(requests) == 26
    assert max(page for _, page in requests) == 2


@pytest.mark.parametrize("failure", ["runs", "artifacts", "download", "benchmark"])
def test_command_errors_propagate(commands, failure):
    error = subprocess.CalledProcessError(1, failure)
    runs = [] if failure == "benchmark" else [_run(1)]
    commands.check_output.side_effect = [
        error if failure == "runs" else json.dumps({"workflow_runs": runs}),
        error
        if failure == "artifacts"
        else json.dumps(
            {"artifacts": [{"name": "cpu-hotpaths-abc", "expired": False}]}
        ),
    ]
    commands.run.side_effect = error
    with pytest.raises(subprocess.CalledProcessError) as exc:
        benchmark_ci.main()
    assert exc.value is error
    assert commands.run.call_count == int(failure in {"download", "benchmark"})
    assert not Path("summary").exists()


def test_missing_downloaded_report_is_an_error(commands):
    _api(commands, [_run(1)], {1: [{"name": "cpu-hotpaths-abc", "expired": False}]})
    with pytest.raises(RuntimeError, match=r"missing benchmark\.json"):
        benchmark_ci.main()
    assert commands.run.call_count == 1
    assert not Path("benchmark.json").exists()
