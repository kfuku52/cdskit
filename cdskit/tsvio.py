from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, TextIO, TypeAlias

from cdskit.atomicio import atomic_text_writer
from cdskit.sequence_io import open_text

if TYPE_CHECKING:
    from _csv import Reader, Writer


TSV_ENCODING = "utf-8"
TSV_LINE_TERMINATOR = "\n"
TSV_REPORT_SCHEMA_VERSION = "2"
Pathish: TypeAlias = str | os.PathLike[str]
TSVRow: TypeAlias = Mapping[str, Any]
_table_opener = partial(open_text, table=True)


def _column_list(values: Iterable[Any] | None) -> list[str]:
    return [str(value) for value in (values or [])]


def validate_fieldnames(
    fieldnames: Iterable[Any] | None,
    path: Pathish,
    required_columns: Iterable[Any] | None = None,
) -> list[str]:
    fieldnames = _column_list(fieldnames)
    if len(fieldnames) == 0:
        raise ValueError("TSV has no header: {}".format(path))
    empty = [index + 1 for index, name in enumerate(fieldnames) if name.strip() == ""]
    if empty:
        raise ValueError(
            "TSV has empty header name(s) at column(s) {}: {}".format(
                ", ".join(str(value) for value in empty),
                path,
            )
        )
    counts = Counter(fieldnames)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(
            "TSV has duplicate columns in {}: {}".format(path, ", ".join(duplicates))
        )
    required = _column_list(required_columns)
    missing = [name for name in required if name not in counts]
    if missing:
        raise ValueError(
            "Missing required columns in {}: {}".format(path, ", ".join(missing))
        )
    return fieldnames


def _next_record(reader: Reader, path: Pathish, start_line: int) -> list[str] | None:
    try:
        return next(reader, None)
    except csv.Error as e:
        raise csv.Error(f"TSV parse error in {path} at line {start_line}: {e}") from e


def _rectangular_rows(reader: Reader, path: Pathish, width: int) -> Iterator[list[str]]:
    while True:
        # The previous record (including the header) may span physical lines.
        line_number = reader.line_num + 1
        values = _next_record(reader, path, line_number)
        if values is None:
            return
        if not values:
            continue
        if len(values) != width:
            raise ValueError(
                "TSV row width mismatch in {} at line {}: expected {} columns, got {}.".format(
                    path, line_number, width, len(values)
                )
            )
        yield values


def open_table_text(path: Pathish) -> TextIO:
    return _table_opener(path, encoding="utf-8-sig", newline="")


@contextmanager
def open_tsv_reader(path: Pathish) -> Iterator[Reader]:
    """Stream strict TSV records, leaving header and row validation to the caller."""
    with open_table_text(path) as inp:
        yield csv.reader(inp, delimiter="\t", strict=True)


@contextmanager
def _open_headered_tsv(
    path: Pathish, required_columns: Iterable[Any] | None
) -> Iterator[tuple[list[str], Iterator[list[str]]]]:
    with open_tsv_reader(path) as reader:
        fieldnames = _next_record(reader, path, 1)
        if fieldnames is None:
            raise ValueError("TSV is empty: {}".format(path))
        fieldnames = validate_fieldnames(
            fieldnames=fieldnames,
            path=path,
            required_columns=required_columns,
        )
        yield fieldnames, _rectangular_rows(reader, path, len(fieldnames))


def read_tsv(
    path: Pathish,
    required_columns: Iterable[Any] | None = None,
    return_fieldnames: bool = False,
) -> Any:
    """Read a strict, rectangular, headered TSV file.

    UTF-8 BOM is accepted for interoperability. Writers use UTF-8 without a
    BOM and LF line endings, including for gzip files.
    """
    with _open_headered_tsv(path, required_columns) as (fieldnames, values):
        rows = [dict(zip(fieldnames, row, strict=True)) for row in values]
    if return_fieldnames:
        return rows, fieldnames
    return rows


def read_tsv_columns(path: Pathish, columns: Iterable[Any]) -> list[tuple[str, ...]]:
    """Read requested columns in order while validating the whole TSV."""
    selected = _column_list(columns)
    with _open_headered_tsv(path, selected) as (fieldnames, values):
        indices = tuple(fieldnames.index(name) for name in selected)
        return [tuple(row[index] for index in indices) for row in values]


class _LFRecordWriter:
    """Replace only the final CRLF of each complete record from csv.writer."""

    def __init__(self, out: TextIO) -> None:
        self.out = out

    def write(self, record: str) -> int:
        return self.out.write(record.removesuffix("\r\n") + TSV_LINE_TERMINATOR)


def _record_writer(out: TextIO) -> Writer:
    # Some csv versions only quote bare CR when it is in the terminator.
    return csv.writer(_LFRecordWriter(out), delimiter="\t", lineterminator="\r\n")


@contextmanager
def atomic_tsv_writer(path: Pathish) -> Iterator[Writer]:
    """Close the compressed stream before publishing the staged TSV."""
    with atomic_text_writer(
        path, encoding=TSV_ENCODING, newline="", text_opener=_table_opener
    ) as out:
        yield _record_writer(out)


def write_tsv(
    path: Pathish,
    rows: Iterable[TSVRow],
    fieldnames: Iterable[Any],
) -> None:
    fieldnames = validate_fieldnames(
        fieldnames=fieldnames,
        path=path,
        required_columns=None,
    )
    writer_context = (
        nullcontext(_record_writer(sys.stdout))
        if path == "-"
        else atomic_tsv_writer(path)
    )
    with writer_context as writer:
        writer.writerow(fieldnames)
        expected = set(fieldnames)
        for row_number, row in enumerate(rows, start=1):
            if not isinstance(row, Mapping):
                raise TypeError(
                    "TSV row {} for {} should be a mapping, got {}.".format(
                        row_number,
                        path,
                        type(row).__name__,
                    )
                )
            unexpected = sorted(str(name) for name in set(row) - expected)
            if unexpected:
                raise ValueError(
                    "Unexpected TSV columns in {} at data row {}: {}.".format(
                        path,
                        row_number,
                        ", ".join(unexpected),
                    )
                )
            # Mapping and extra-column checks have already run above. Avoid a
            # second mapping allocation and DictWriter's duplicate key checks.
            writer.writerow([json_cell(row.get(name, "")) for name in fieldnames])
        if path == "-":
            sys.stdout.flush()


def write_sectioned_tsv(
    path: Pathish,
    fieldnames: Iterable[Any],
    rows: Iterable[TSVRow],
    schema_version: str = TSV_REPORT_SCHEMA_VERSION,
) -> None:
    """Write a versioned rectangular report with ``section`` on every row."""
    fieldnames = validate_fieldnames(
        fieldnames=fieldnames,
        path=path,
        required_columns=None,
    )
    fieldnames = [
        "schema_version",
        "section",
    ] + [name for name in fieldnames if name not in {"schema_version", "section"}]
    schema_version = str(schema_version)
    if schema_version.strip() == "":
        raise ValueError("TSV schema_version should not be empty: {}".format(path))

    def versioned_rows() -> Iterable[TSVRow]:
        for row_number, row in enumerate(rows, start=1):
            if not isinstance(row, Mapping):
                yield row
                continue
            section = str(row.get("section") or "").strip()
            if section == "":
                raise ValueError(
                    "Missing TSV section in {} at data row {}.".format(
                        path,
                        row_number,
                    )
                )
            declared_version = row.get("schema_version")
            if declared_version not in (None, "", schema_version):
                raise ValueError(
                    "Conflicting TSV schema_version in {} at data row {}: "
                    "expected {}, got {}.".format(
                        path,
                        row_number,
                        schema_version,
                        declared_version,
                    )
                )
            versioned = dict(row)
            versioned["schema_version"] = schema_version
            versioned["section"] = section
            yield versioned

    write_tsv(path=path, rows=versioned_rows(), fieldnames=fieldnames)


def json_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return ""
    return value
