import json
import math

import pytest

from scripts.check_coverage import MODULE_FLOORS, main, validate_coverage


@pytest.fixture
def report():
    return {
        "files": {
            name: {"summary": {"percent_covered": floor}}
            for name, floor in MODULE_FLOORS.items()
        }
    }


@pytest.mark.parametrize("value", [100, 95.125, "100.0", " 9e1 "])
def test_validate_coverage_accepts_numbers_and_numeric_strings(report, value):
    name = next(iter(MODULE_FLOORS))
    report["files"][name]["summary"]["percent_covered"] = value
    assert validate_coverage(report) == []


@pytest.mark.parametrize("payload", [None, [], {}, {"files": None}, {"files": []}])
def test_validate_coverage_rejects_malformed_reports(payload):
    assert validate_coverage(payload)


@pytest.mark.parametrize(
    ("entry", "field"),
    [
        (None, "entry"),
        ([], "entry"),
        ({}, "summary"),
        ({"summary": []}, "summary"),
        ({"summary": {}}, "percent_covered"),
    ],
)
def test_validate_coverage_rejects_malformed_modules(report, entry, field):
    name = next(iter(MODULE_FLOORS))
    report["files"][name] = entry
    (failure,) = validate_coverage(report)
    assert name in failure and field in failure


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        [],
        {},
        "",
        "bad",
        "nan",
        "inf",
        "-Infinity",
        math.nan,
        math.inf,
        -math.inf,
        -0.1,
        101,
        "100.01",
        10**400,
    ],
)
def test_validate_coverage_rejects_invalid_percentages(report, value):
    name = next(iter(MODULE_FLOORS))
    report["files"][name]["summary"]["percent_covered"] = value
    (failure,) = validate_coverage(report)
    assert name in failure and "percent_covered" in failure


def test_validate_coverage_reports_missing_invalid_and_low_modules(report):
    files = report["files"]
    missing, invalid, zero, low = list(MODULE_FLOORS)[:4]
    del files[missing]
    files[invalid] = None
    floor = MODULE_FLOORS[low]
    just_below = floor - 0.01
    files[low]["summary"]["percent_covered"] = just_below
    files[zero]["summary"]["percent_covered"] = 0

    failures = validate_coverage(report)

    assert len(failures) == 4
    assert any(missing in failure and "missing" in failure for failure in failures)
    assert any(invalid in failure and "invalid" in failure for failure in failures)
    assert f"{low}: {just_below}% is below the {floor:.1f}% floor" in failures
    assert f"{zero}: 0.0% is below the {MODULE_FLOORS[zero]:.1f}% floor" in failures


def test_main_accepts_exact_floors(report, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "coverage.json").write_text(json.dumps(report), encoding="utf-8")

    assert main([]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Critical module coverage floors passed.\n"
    assert captured.err == ""


@pytest.mark.parametrize(
    "field,extra",
    [
        ('"files"', '"files": {}, '),
        ('"percent_covered"', '"percent_covered": 0, '),
        ('"files"', '"unused": NaN, '),
        ('"files"', '"unused": Infinity, '),
        ('"files"', '"unused": -Infinity, '),
    ],
)
def test_main_rejects_ambiguous_json(report, tmp_path, capsys, field, extra):
    path = tmp_path / "report.json"
    contents = json.dumps(report).replace(field, extra + field, 1)
    path.write_text(contents, encoding="utf-8")

    assert main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{path}: invalid JSON:" in captured.err


@pytest.mark.parametrize("value", ["nan", "Infinity", 101])
def test_main_rejects_invalid_percentage(report, tmp_path, capsys, value):
    name = next(iter(MODULE_FLOORS))
    report["files"][name]["summary"]["percent_covered"] = value
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    assert main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert name in captured.err and "percent_covered" in captured.err


@pytest.mark.parametrize("contents", [None, b"{", b"\xff"])
def test_main_reports_missing_or_invalid_json(tmp_path, capsys, contents):
    path = tmp_path / "report.json"
    if contents is not None:
        path.write_bytes(contents)

    assert main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert path.name in captured.err
