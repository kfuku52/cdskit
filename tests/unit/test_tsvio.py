import csv
import io
from types import MappingProxyType

import pytest

from cdskit.tsvio import (
    TSV_REPORT_SCHEMA_VERSION,
    _open_headered_tsv,
    json_cell,
    read_tsv,
    read_tsv_columns,
    write_sectioned_tsv,
    write_tsv,
)


def test_read_tsv_rejects_non_rectangular_rows(tmp_path):
    path = tmp_path / "broken.tsv"
    path.write_text("accession\tsequence\nA\tMAAA\textra\n", encoding="utf-8")

    with pytest.raises(ValueError, match="row width mismatch"):
        read_tsv(str(path))


def test_read_tsv_preserves_quoted_multiline_values(tmp_path):
    path = tmp_path / "multiline.tsv"
    path.write_bytes(
        b'id\tnote\r\n1\t"one\rtwo\r\nthree\n""four""\tfive"\r\n2\tend\r\n'
    )

    note = 'one\rtwo\r\nthree\n"four"\tfive'
    assert read_tsv(path) == [{"id": "1", "note": note}, {"id": "2", "note": "end"}]
    assert read_tsv_columns(path, ["note"]) == [(note,), ("end",)]


@pytest.mark.parametrize("read", [read_tsv, read_tsv_columns])
@pytest.mark.parametrize("bad_row", [b"2\n", b'"one\ncell"\n'])
def test_width_error_uses_first_physical_line_of_record(tmp_path, read, bad_row):
    path = tmp_path / "broken.tsv"
    prefix = (
        b'id\t"multi\nline"\r\n'  # lines 1-2
        b'1\t"a\rb\r\nc"\r\n'  # lines 3-5
        b"\r\n"  # line 6
    )
    path.write_bytes(prefix + bad_row)

    with pytest.raises(ValueError, match=r"at line 7: expected 2 columns, got 1\."):
        read(path, ["id"])


@pytest.mark.parametrize("read", [read_tsv, read_tsv_columns])
@pytest.mark.parametrize(
    ("prefix", "line"),
    [("", 1), ('"id"\t"multi\r\nline"\r\n1\t"a\rb"\r\n\r\n2\t', 6)],
    ids=["header", "row"],
)
@pytest.mark.parametrize(
    "bad_field",
    [
        '"private\r\nunfinished',
        '"private\rcontinued"x',
        "x" * (csv.field_size_limit() + 1),
    ],
    ids=["unclosed", "after-quote", "oversized"],
)
def test_tsv_parse_error_reports_record_start(tmp_path, read, prefix, line, bad_field):
    path = tmp_path / "broken.tsv"
    path.write_text(prefix + bad_field, encoding="utf-8-sig", newline="")
    field = io.StringIO(bad_field, newline="")
    with pytest.raises(csv.Error) as original:
        next(csv.reader(field, delimiter="\t", strict=True))

    with pytest.raises(csv.Error) as caught:
        read(path, ["id"])

    message = str(original.value)
    assert isinstance(caught.value.__cause__, csv.Error)
    assert str(caught.value.__cause__) == message
    assert str(caught.value) == f"TSV parse error in {path} at line {line}: {message}"


def test_tsv_consumer_csv_error_propagates_unchanged(tmp_path):
    path = tmp_path / "valid.tsv"
    path.write_bytes(b"id\n1\n")
    failure = csv.Error("consumer failed")
    with pytest.raises(csv.Error) as caught, _open_headered_tsv(path, None):
        raise failure
    assert caught.value is failure


def test_tsv_column_projection_preserves_order_and_validates_unused_cells(tmp_path):
    path = tmp_path / "project.tsv"
    path.write_text(
        '\ufeffnote\taccession\tsequence\r\n"extra\tdata"\tα\tMAAA\r\n',
        encoding="utf-8",
        newline="",
    )
    assert read_tsv_columns(path, ("sequence", "accession")) == [("MAAA", "α")]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("β\tMCCC\n")
    with pytest.raises(ValueError, match=r"row width mismatch.*line 3"):
        read_tsv_columns(path, ("sequence", "accession"))


def test_read_tsv_rejects_duplicate_and_missing_columns(tmp_path):
    duplicate = tmp_path / "duplicate.tsv"
    duplicate.write_text("accession\taccession\nA\tB\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate columns"):
        read_tsv(str(duplicate))

    missing = tmp_path / "missing.tsv"
    missing.write_text("accession\nA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sequence"):
        read_tsv(str(missing), required_columns=["accession", "sequence"])


def test_write_tsv_is_utf8_lf_and_rectangular(tmp_path):
    path = tmp_path / "out.tsv"
    write_tsv(
        path=str(path),
        rows=[{"accession": "α", "sequence": "MAAA", "kept": True}],
        fieldnames=["accession", "sequence", "kept"],
    )

    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    with path.open("r", encoding="utf-8", newline="") as handle:
        assert list(csv.reader(handle, delimiter="\t")) == [
            ["accession", "sequence", "kept"],
            ["α", "MAAA", "yes"],
        ]


def test_write_tsv_quotes_bare_carriage_returns_in_headers_and_values(tmp_path):
    path = tmp_path / "cr.tsv"
    fields = ["i\rd", "note"]
    rows = [{"i\rd": "a\rb", "note": "end\r"}, {"i\rd": "\rstart", "note": "\r"}]

    write_tsv(path, iter(rows), fields)

    assert path.read_bytes() == b'"i\rd"\tnote\n"a\rb"\t"end\r"\n"\rstart"\t"\r"\n'
    assert read_tsv(path, return_fieldnames=True) == (rows, fields)
    assert read_tsv_columns(path, ["note", "i\rd"]) == [
        ("end\r", "a\rb"),
        ("\r", "\rstart"),
    ]


def test_write_tsv_matches_dictwriter_bytes_for_all_supported_cells(tmp_path):
    fields = ["text", "float", "boolean", "json", "none", "missing"]
    rows = [
        {
            "text": 'α\t"quoted"\r\nnext',
            "float": 1.2345678901234567,
            "boolean": True,
            "json": {"x": [1, "β"]},
            "none": None,
        },
        MappingProxyType(
            {"text": "", "float": 0.0, "boolean": False, "json": ("a", "b")}
        ),
    ]
    reference = io.StringIO(newline="")
    writer = csv.DictWriter(
        reference, fieldnames=fields, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(
        {key: json_cell(row.get(key, "")) for key in fields} for row in rows
    )
    output = tmp_path / "report.tsv"
    write_tsv(output, iter(rows), fields)
    assert output.read_bytes() == reference.getvalue().encode("utf-8")


def test_write_tsv_rejects_unexpected_columns(tmp_path):
    path = tmp_path / "unexpected.tsv"

    with pytest.raises(ValueError, match=r"data row 1: extra"):
        write_tsv(
            path=str(path),
            rows=[{"accession": "A", "sequence": "MAAA", "extra": "value"}],
            fieldnames=["accession", "sequence"],
        )


def test_write_tsv_rejects_non_mapping_rows(tmp_path):
    path = tmp_path / "not-a-mapping.tsv"

    with pytest.raises(TypeError, match=r"TSV row 1.*list"):
        write_tsv(
            path=str(path),
            rows=[["A", "MAAA"]],
            fieldnames=["accession", "sequence"],
        )


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_write_tsv_preserves_destination_when_rows_fail(tmp_path, existing, error_type):
    path = tmp_path / "report.tsv"
    if existing:
        path.write_bytes(b"original report\n")
    failure = error_type("row generation failed")

    def rows():
        yield {"accession": "A"}
        raise failure

    with pytest.raises(error_type) as exc_info:
        write_tsv(path, rows(), ["accession"])

    assert exc_info.value is failure
    if existing:
        assert path.read_bytes() == b"original report\n"
    else:
        assert not path.exists()
    assert list(tmp_path.iterdir()) == ([path] if existing else [])


@pytest.mark.parametrize("fail", [False, True])
def test_write_tsv_leaves_stdout_open(monkeypatch, fail):
    output = io.StringIO()
    monkeypatch.setattr("sys.stdout", output)
    failure = RuntimeError("row generation failed")

    def rows():
        yield {"accession": "α", "kept": True}
        if fail:
            raise failure

    if fail:
        with pytest.raises(RuntimeError) as exc_info:
            write_tsv("-", rows(), ["accession", "kept"])
        assert exc_info.value is failure
    else:
        write_tsv("-", rows(), ["accession", "kept"])

    assert not output.closed
    assert output.getvalue() == "accession\tkept\nα\tyes\n"


def test_write_sectioned_tsv_adds_schema_version_and_section(tmp_path):
    path = tmp_path / "report.tsv"
    write_sectioned_tsv(
        path=str(path),
        rows=[{"section": "summary", "metric": "num_sequences", "value": 3}],
        fieldnames=["section", "metric", "value"],
    )

    rows, fieldnames = read_tsv(str(path), return_fieldnames=True)
    assert fieldnames == ["schema_version", "section", "metric", "value"]
    assert rows == [
        {
            "schema_version": TSV_REPORT_SCHEMA_VERSION,
            "section": "summary",
            "metric": "num_sequences",
            "value": "3",
        }
    ]


def test_write_sectioned_tsv_rejects_conflicting_schema_version(tmp_path):
    path = tmp_path / "report.tsv"

    with pytest.raises(ValueError, match="Conflicting TSV schema_version"):
        write_sectioned_tsv(
            path=str(path),
            rows=[{"schema_version": "1", "section": "summary"}],
            fieldnames=["schema_version", "section"],
        )


def test_write_sectioned_tsv_requires_nonempty_section(tmp_path):
    path = tmp_path / "report.tsv"

    with pytest.raises(ValueError, match="Missing TSV section"):
        write_sectioned_tsv(
            path=str(path),
            rows=[{"metric": "num_sequences", "value": 3}],
            fieldnames=["metric", "value"],
        )
