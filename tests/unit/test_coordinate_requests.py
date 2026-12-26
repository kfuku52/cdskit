import json
import subprocess
import sys

import pytest

from cdskit import coordinates


MAPPING = dict(operation="mapping", trimmed={}, untrimmed={})
IDENTITY = dict(
    operation="identity", sequences={}, pairs=[], mode="protein", genetic_code=1
)


@pytest.fixture
def files(tmp_path, monkeypatch):
    source, response = tmp_path / "request.json", tmp_path / "response.json"
    monkeypatch.setattr(sys, "argv", ["coordinates", str(source), str(response)])
    return source, response


@pytest.mark.parametrize(
    "data, problem",
    [
        ("{", "line 1"),
        (
            '{"operation":"mapping","operation":"identity"}',
            "duplicate JSON key 'operation'",
        ),
        ('{"sequences":{"a":"M","a":"A"}}', "duplicate JSON key 'a'"),
        ('{"gap":NaN}', "invalid JSON number NaN"),
        (
            '{"operation":"mapping","trimmed":{},"untrimmed":{},"gap":1e999}',
            "gap must be a finite number",
        ),
        ([], "JSON object"),
        ({}, "operation"),
        ({"operation": "unknown"}, "operation"),
        ({"operation": "mapping", "trimmed": {}}, "untrimmed"),
        (dict(MAPPING, trimmed=[]), "trimmed"),
        (dict(MAPPING, untrimmed=None), "untrimmed"),
        (dict(MAPPING, trimmed={"a": {}}), "trimmed['a']"),
        (dict(MAPPING, untrimmed={"unused": [1, []]}), "untrimmed['unused'][1]"),
        (dict(MAPPING, gap=[]), "gap"),
        (dict(MAPPING, ambiguity="typo"), "ambiguity"),
        ({"operation": "identity", "sequences": {}}, "pairs"),
        (dict(IDENTITY, sequences=[]), "sequences"),
        (dict(IDENTITY, sequences={"a": ["M"]}), "sequences['a']"),
        (dict(IDENTITY, pairs={"ab": 1}), "pairs"),
        (dict(IDENTITY, pairs=[["a", "b"], "ab"]), "pairs[1]"),
        (dict(IDENTITY, pairs=[["a"]]), "pairs[0]"),
        (dict(IDENTITY, pairs=[["a", 2]]), "pairs[0]"),
        (dict(IDENTITY, mode=[]), "mode"),
        (dict(IDENTITY, genetic_code=True), "genetic_code"),
        (dict(IDENTITY, mode="cds", genetic_code=999), "genetic_code"),
    ],
)
def test_invalid_request_preserves_response(files, data, problem):
    source, response = files
    source.write_text(
        data if isinstance(data, str) else json.dumps(data), encoding="utf-8"
    )
    response.write_bytes(b"previous")
    with pytest.raises(ValueError) as error:
        coordinates.main()
    assert problem in str(error.value)
    assert response.read_bytes() == b"previous"


@pytest.mark.subprocess
def test_string_pair_diagnostic_without_publishing(tmp_path):
    source, response = tmp_path / "in.json", tmp_path / "out.json"
    data = dict(IDENTITY, sequences={"a": "M", "b": "A"}, pairs=["ab"])
    source.write_text(json.dumps(data), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "cdskit.coordinates", source, response],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "pairs[0]" in result.stderr and "two string IDs" in result.stderr
    assert "Traceback" not in result.stderr
    assert not response.exists()


@pytest.mark.parametrize(
    "data, expected",
    [
        (MAPPING, {}),
        (IDENTITY, []),
        (
            dict(
                MAPPING,
                trimmed={"雪": "AB", "n": [1, 0, None], "missing": "A"},
                untrimmed={"雪": "AB", "n": [2.5, 1, None]},
                gap=0,
            ),
            {
                "雪": {"status": "unique", "mapping": [1]},
                "n": {"status": "unique", "mapping": [2, None, 3]},
                "missing": {"status": "unmatched", "mapping": [None]},
            },
        ),
        (
            dict(
                IDENTITY,
                sequences={"a": "MA", "b": "MC", "x": "--"},
                pairs=[["a", "b"], ["x", "a"], ["a", "missing"]],
            ),
            [0.5, None, None],
        ),
        (
            dict(
                IDENTITY,
                mode="cds",
                genetic_code="2",
                sequences={"a": "TGA", "b": "TGG"},
                pairs=[["a", "b"]],
            ),
            [1.0],
        ),
    ],
)
def test_bom_request(files, data, expected):
    source, response = files
    source.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8-sig")
    coordinates.main()
    assert json.loads(response.read_text(encoding="utf-8")) == expected
