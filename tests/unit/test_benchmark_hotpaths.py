import json
import random

import pytest

from cdskit import benchmark_hotpaths
from cdskit.benchmark_hotpaths import measure
from cdskit.benchmarking import compare_reports, output_fingerprint


def _report(seconds=1.0):
    return {
        "schema_version": 2,
        "environment": {},
        "benchmarks": {
            "test": {
                "workload": {"records": 3},
                "median_seconds": seconds,
                "output_sha256": "abc",
            },
        },
    }


def test_hotpath_benchmark_measure_reports_all_samples():
    report = measure(lambda: None, repeats=2)

    assert len(report["samples_seconds"]) == 2
    assert report["minimum_seconds"] >= 0.0
    assert report["median_seconds"] >= report["minimum_seconds"]
    assert report["output_sha256"] == output_fingerprint(None)


def test_benchmark_main_serializes_results(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        benchmark_hotpaths.main(["--repeats", "0"])

    observed = {}

    def fake_run_benchmarks(scale, repeats):
        observed.update(scale=scale, repeats=repeats)
        return {"workload": {"median_seconds": 0.1}}

    monkeypatch.setattr(benchmark_hotpaths, "run_benchmarks", fake_run_benchmarks)

    report = benchmark_hotpaths.main(["--full", "--repeats", "2"])

    assert observed == {"scale": 10, "repeats": 2}
    assert json.loads(capsys.readouterr().out) == report


def test_benchmark_rejects_changing_output_between_repetitions():
    outputs = iter(["warmup", "different"])
    with pytest.raises(ValueError, match="output changed"):
        measure(lambda: next(outputs), 1)


def test_hotpaths_preserve_global_random_state():
    state = random.getstate()
    try:
        benchmark_hotpaths.run_benchmarks(repeats=1)
        assert random.getstate() == state
    finally:
        random.setstate(state)


@pytest.mark.parametrize(
    "seconds,fingerprint,expected",
    [
        (1, "abc", "ok"),
        (1.3, "abc", "ok"),
        (1.5, "abc", "slowdown"),
        (1.0, "def", "changed_output"),
        (1.5, "def", "changed_output"),
    ],
)
def test_comparison_separates_performance_and_output_changes(
    seconds, fingerprint, expected
):
    current = _report(seconds)
    current["benchmarks"]["test"]["output_sha256"] = fingerprint
    comparison = compare_reports(current, _report())
    assert comparison["status"] == ("ok" if expected == "ok" else "review")
    result = comparison["workloads"]["test"]
    assert result["status"] == expected
    if expected == "changed_output":
        assert "time_ratio" not in result
    else:
        assert result["time_ratio"] == seconds


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        {"schema_version": 2, "benchmarks": {}},
        {"schema_version": 2, "environment": {}},
        {**_report(), "environment": []},
        {**_report(), "benchmarks": []},
        {**_report(), "environment": {"python": None}},
    ],
)
def test_invalid_report_structure_is_incomparable(invalid):
    for comparison in (
        compare_reports(_report(), invalid),
        compare_reports(invalid, _report()),
    ):
        assert comparison["status"] == "incomparable"
        assert comparison["workloads"] == {}


@pytest.mark.parametrize("entry", [None, [], "invalid"])
def test_malformed_workload_does_not_hide_valid_comparisons(entry):
    current, previous = _report(), _report()
    current["benchmarks"]["bad"] = previous["benchmarks"]["bad"] = entry
    comparison = compare_reports(current, previous)
    assert comparison["status"] == "incomparable"
    assert comparison["workloads"]["test"]["status"] == "ok"
    assert comparison["workloads"]["bad"]["status"] == "incomparable"


@pytest.mark.parametrize(
    "field,value",
    [
        ("workload", None),
        ("workload", {}),
        ("workload", "invalid"),
        ("output_sha256", "  "),
        ("output_sha256", 123),
    ],
)
def test_matching_invalid_workload_metadata_is_incomparable(field, value):
    current, previous = _report(), _report()
    for report in (current, previous):
        entry = report["benchmarks"]["test"]
        if value is None:
            del entry[field]
        else:
            entry[field] = value
    assert compare_reports(current, previous)["status"] == "incomparable"


@pytest.mark.parametrize(
    "descriptor", [{"records": True}, {"records": 2}, {"other": 1}]
)
def test_different_workloads_are_incomparable(descriptor):
    current, previous = _report(), _report()
    current["benchmarks"]["test"]["workload"] = {"records": 1}
    previous["benchmarks"]["test"]["workload"] = descriptor
    assert compare_reports(current, previous)["status"] == "incomparable"


@pytest.mark.parametrize(
    "current,previous",
    [
        (True, 1),
        (1, True),
        (1, float("nan")),
        (float("inf"), 1),
        pytest.param(1, 10**400, id="oversized-integer"),
        (1e308, 1e-308),
        (1e-308, 1e308),
    ],
)
def test_invalid_times_or_unrepresentable_ratios_are_incomparable(current, previous):
    comparison = compare_reports(_report(current), _report(previous))
    assert comparison["status"] == "incomparable"
    result = comparison["workloads"]["test"]
    assert result["status"] == "incomparable"
    assert "time_ratio" not in result
    json.dumps(comparison, allow_nan=False)


@pytest.mark.parametrize(
    "baseline",
    [
        pytest.param(json.dumps(_report(5e-324)), id="overflow"),
        pytest.param("{", id="truncated"),
        pytest.param("[" * 50_000 + "]" * 50_000, id="too-deep"),
        pytest.param(
            json.dumps(_report()).replace(
                '"environment"', '"environment": null, "environment"'
            ),
            id="duplicate-environment",
        ),
        pytest.param(
            json.dumps(_report()).replace(
                '"median_seconds"', '"median_seconds": 0.1, "median_seconds"'
            ),
            id="duplicate-median",
        ),
        pytest.param(json.dumps({**_report(), "unused": float("nan")}), id="nan"),
    ],
)
def test_benchmark_main_writes_strict_json_for_invalid_baseline(
    baseline, tmp_path, monkeypatch, capsys
):
    path = tmp_path / "baseline.json"
    path.write_text(baseline, encoding="utf-8")
    monkeypatch.setattr(benchmark_hotpaths, "environment_metadata", dict)
    monkeypatch.setattr(
        benchmark_hotpaths, "run_benchmarks", lambda **kwargs: _report()["benchmarks"]
    )

    report = benchmark_hotpaths.main(["--baseline", str(path)])
    captured = capsys.readouterr()
    assert json.loads(captured.out, parse_constant=pytest.fail) == report
    assert report["comparison"]["status"] == "incomparable"
    assert captured.err.startswith("Benchmark comparison: ")
    diagnostic = captured.err.removeprefix("Benchmark comparison: ")
    assert json.loads(diagnostic, parse_constant=pytest.fail) == report["comparison"]


@pytest.mark.parametrize(
    "key,old,new", [("python", "3.12.1", "3.14.1"), ("cpu_count", True, 1)]
)
def test_comparison_does_not_claim_regressions_across_environments(key, old, new):
    previous, current = _report(), _report(2.0)
    previous["environment"][key] = old
    current["environment"][key] = new
    assert compare_reports(current, previous)["status"] == "incomparable"
    assert compare_reports(current, {})["status"] == "incomparable"


def test_comparison_does_not_claim_success_without_comparable_workloads():
    previous = {"schema_version": 2, "environment": {}, "benchmarks": {}}
    current = {
        "schema_version": 2,
        "environment": {},
        "benchmarks": {"new": {"workload": {"records": 3}}},
    }
    comparison = compare_reports(current, previous)
    assert comparison["status"] == "incomparable"
    assert comparison["workloads"]["new"]["status"] == "incomparable"


@pytest.mark.parametrize(
    "problem", ["missing_workload", "new_workload", "missing_hash", "zero_time"]
)
def test_incomplete_comparison_never_reports_overall_success(problem):
    import copy

    result = {"output_sha256": "abc", "workload": {"records": 3}, "median_seconds": 1.0}
    previous = {
        "schema_version": 2,
        "environment": {},
        "benchmarks": {"a": result, "b": result.copy()},
    }
    current = copy.deepcopy(previous)
    if problem == "missing_workload":
        del current["benchmarks"]["b"]
    elif problem == "new_workload":
        del previous["benchmarks"]["b"]
    elif problem == "missing_hash":
        del previous["benchmarks"]["b"]["output_sha256"]
    else:
        previous["benchmarks"]["b"]["median_seconds"] = 0
    comparison = compare_reports(current, previous)
    assert comparison["status"] == "incomparable"
    assert comparison["workloads"]["a"]["status"] == "ok"
    assert comparison["workloads"]["b"]["status"] == "incomparable"
