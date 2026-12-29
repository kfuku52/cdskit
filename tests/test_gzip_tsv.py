"""Compressed tables use the same formats and transactions as plain files."""

import bz2
import gzip
import zlib

import pytest

from cdskit.catalog_rescue import read_catalog_hits
from cdskit.cli import main
from cdskit.column_mapping import read_kept_sites
from cdskit.homology import HIT_COLUMNS
from cdskit.homology_split import read_split_targets
from cdskit.label_mapping import read_label_mapping, write_label_mapping
from cdskit.tsvio import read_tsv, read_tsv_columns, write_sectioned_tsv, write_tsv


@pytest.fixture
def hit_table(tmp_path):
    path = tmp_path / "hits.tsv.gz"
    text = "\t".join(HIT_COLUMNS) + "\nshort\tref\t1e-8\t50\t1\t2\t2\t1\t2\t2\n"
    path.write_bytes(gzip.compress(text.encode()))
    return path


@pytest.fixture
def aggregate_inputs(tmp_path, hit_table):
    source = tmp_path / "input.fa.gz"
    source.write_bytes(gzip.compress(b">long\nATGAAACCC\n>short notes\nATGAAA\n"))
    groups = tmp_path / "groups.tsv.gz"
    groups.write_bytes(
        gzip.compress(
            "group_id\ttranscript_id\r\ng\tlong\r\ng\tshort\r\n".encode("utf-8-sig")
        )
    )
    return [
        "aggregate",
        "--seq_file",
        str(source),
        "--group_table",
        str(groups),
        "--hit_table",
        str(hit_table),
        "--selection_report",
        str(tmp_path / "choices.tsv.gz"),
    ]


@pytest.mark.integration
@pytest.mark.parametrize("destination", ["selected.fa.gz", "-"])
def test_aggregate_gzip_tables(tmp_path, aggregate_inputs, destination, capsys):
    output = str(tmp_path / destination) if destination != "-" else "-"
    assert main([*aggregate_inputs, "--out_file", output]) == 0
    stdout = capsys.readouterr().out
    expected = ">short notes\nATGAAA\n"
    if destination == "-":
        assert stdout == expected
    else:
        assert stdout == ""
        with gzip.open(output, "rt", encoding="utf-8") as fasta:
            assert fasta.read() == expected

    report = tmp_path / "choices.tsv.gz"
    assert gzip.decompress(report.read_bytes()).startswith(
        b"group_id\tbaseline_id\tselected_id\t"
    )
    assert read_tsv_columns(
        report,
        ["group_id", "baseline_id", "selected_id", "reason", "selected_target_id"],
    ) == [("g", "long", "short", "supported_alternative", "ref")]


def _with_header_crc(member, *, corrupt=False):
    # gzip.compress emits a fixed ten-byte header with no optional fields.
    header = member[:3] + b"\x02" + member[4:10]
    checksum = (zlib.crc32(header) & 0xFFFF) ^ int(corrupt)
    return header + checksum.to_bytes(2, "little") + member[10:]


def _damage_header(data, damage):
    prefix = b""
    if damage.startswith("second_"):
        header, rows = gzip.decompress(data).split(b"\n", 1)
        prefix = gzip.compress(header + b"\n")
        data = gzip.compress(rows)
    if damage.endswith("reserved_flag"):
        return prefix + data[:3] + b"\x20" + data[4:]
    return prefix + _with_header_crc(data, corrupt=True)


@pytest.mark.integration
@pytest.mark.parametrize("name", ["groups.tsv.gz", "hits.tsv.gz"])
@pytest.mark.parametrize(
    "damage",
    [
        "empty",
        "truncated",
        "bad_crc",
        "unclosed_quote",
        "plain",
        "bzip2",
        "reserved_flag",
        "bad_fhcrc",
        "second_reserved_flag",
        "second_bad_fhcrc",
    ],
)
def test_aggregate_rejects_damaged_tables_before_output(
    tmp_path, aggregate_inputs, name, damage, capsys
):
    table = tmp_path / name
    data = table.read_bytes()
    if damage == "empty":
        table.write_bytes(b"")
    elif damage == "truncated":
        table.write_bytes(data[:-1])
    elif damage == "bad_crc":
        table.write_bytes(data[:-8] + bytes([data[-8] ^ 1]) + data[-7:])
    elif damage in {"plain", "bzip2"}:
        raw = gzip.decompress(data)
        table.write_bytes(raw if damage == "plain" else bz2.compress(raw))
    elif damage == "unclosed_quote":
        # The last field is otherwise valid, even for a numeric hit column.
        prefix, value = gzip.decompress(data).rstrip().rsplit(b"\t", 1)
        table.write_bytes(gzip.compress(prefix + b'\t"' + value))
    else:
        table.write_bytes(_damage_header(data, damage))

    output, report = tmp_path / "selected.fa", tmp_path / "choices.tsv.gz"
    output.write_bytes(b"previous sequence")
    report.write_bytes(b"previous report")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    for destination in (str(output), "-"):
        assert main([*aggregate_inputs, "--out_file", destination]) == 1
        result = capsys.readouterr()
        assert result.out == ""
        assert "Traceback" not in result.err
        if damage == "unclosed_quote":
            assert "unexpected end of data" in result.err
        else:
            assert name in result.err and "gzip" in result.err
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.integration
def test_failed_sequence_write_rolls_back_gzip_report(
    tmp_path, aggregate_inputs, capsys
):
    output = tmp_path / "out.fastq"
    report = tmp_path / "choices.tsv.gz"
    report.write_bytes(gzip.compress(b"previous report\n"))
    args = [*aggregate_inputs, "--out_file", str(output), "--out_seq_format", "fastq"]
    assert main(args) == 1
    assert "quality scores" in capsys.readouterr().err
    assert not output.exists()
    assert gzip.decompress(report.read_bytes()) == b"previous report\n"


@pytest.mark.integration
@pytest.mark.parametrize("suffix", ["", ".gz", ".bz2"])
def test_group_table_with_bzh_header(tmp_path, suffix, capsys):
    path = tmp_path / f"groups.tsv{suffix}"
    fields = ["BZh_count", "transcript_id", "group_id"]
    rows = [
        {"BZh_count": "1", "transcript_id": name, "group_id": "g"}
        for name in ("short", "long")
    ]
    write_tsv(path, rows, fields)
    if suffix != ".gz":
        assert path.read_bytes().startswith(b"BZh_count\t")
    assert read_tsv(path) == rows

    source = tmp_path / "input.fa"
    source.write_bytes(b">short\nATG\n>long\nATGAAA\n")
    args = ["aggregate", "--seq_file", str(source), "--group_table", str(path)]
    assert main(args) == 0
    assert capsys.readouterr().out == ">long\nATGAAA\n"


@pytest.mark.unit
def test_gzip_split_targets(hit_table):
    assert read_split_targets(hit_table, str, {"short"}) == {"short": [{"ref"}]}


@pytest.mark.unit
@pytest.mark.parametrize("suffix", ["", ".gz"])
@pytest.mark.parametrize(
    ("field", "query"), [("BZh123", "BZh123"), ("\ufeffx", "\ufeffx"), ('"a"b', "ab")]
)
def test_catalog_hits_preserve_first_query(tmp_path, suffix, field, query):
    catalog = tmp_path / f"catalog.tsv{suffix}"
    data = f"{field}\tref\t100\t1\t2\t2\t1\t2\t2\t50\t1e-8\n".encode()
    catalog.write_bytes(gzip.compress(data) if suffix else data)
    matches = read_catalog_hits(catalog, {"x": "MN", query: "MK"}, {"ref": "MK"})
    assert set(matches) == {query}
    assert matches[query][0].target == "ref"


@pytest.mark.unit
@pytest.mark.parametrize("suffix", ["", ".gz"])
def test_catalog_hits_report_invalid_record(tmp_path, suffix):
    catalog = tmp_path / f"catalog.tsv{suffix}"
    data = b'"unfinished\tref\t100\t1\t2\t2\t1\t2\t2\t50\t1e-8\n'
    catalog.write_bytes(gzip.compress(data) if suffix else data)
    with pytest.raises(ValueError, match=r":1: invalid catalogue hit"):
        read_catalog_hits(catalog, {"unfinished": "MK"}, {"ref": "MK"})


@pytest.mark.unit
def test_tsv_checks_valid_header_checksums_across_gzip_members(tmp_path):
    path = tmp_path / "table.tsv.gz"
    parts = (b"id\tnote\n1\t", b"ok\n")
    path.write_bytes(b"".join(_with_header_crc(gzip.compress(p)) for p in parts))
    assert read_tsv(path) == [{"id": "1", "note": "ok"}]


@pytest.mark.unit
def test_plain_mapping_paths_with_bzip2_suffix(tmp_path):
    labels = tmp_path / "labels.tsv.bz2"
    mapping = {"long": "short"}
    write_label_mapping(mapping, labels)
    assert labels.read_bytes() == b"old_name\tnew_name\nlong\tshort\n"
    assert read_label_mapping(labels) == mapping

    sites = tmp_path / "sites.bz2"
    sites.write_bytes(b"0\n2\n")
    assert read_kept_sites(str(sites), "indices0", 3) == [0, 2]


@pytest.mark.unit
def test_gzip_tsv_round_trip_and_projection(tmp_path):
    path = tmp_path / "table.tsv.gz"
    fields = ["id", "note"]
    rows = [{"id": "猫", "note": 'a\rb\r\nc\t"d"'}]
    write_tsv(path, rows, fields)
    raw = gzip.decompress(path.read_bytes())
    assert raw == 'id\tnote\n猫\t"a\rb\r\nc\t""d"""\n'.encode()
    assert read_tsv(path, return_fieldnames=True) == (rows, fields)
    assert read_tsv_columns(path, ["note", "id"]) == [(rows[0]["note"], "猫")]

    with pytest.raises(ValueError, match="Unexpected TSV columns"):
        write_tsv(path, [*rows, {"extra": 1}], fields)
    assert gzip.decompress(path.read_bytes()) == raw
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.unit
def test_gzip_sectioned_tsv_matches_stdout(tmp_path, capsys):
    path = tmp_path / "report.tsv.GZ"
    rows = [{"section": "summary", "kept": True}]
    for destination in (path, "-"):
        write_sectioned_tsv(destination, ["kept"], rows)
    stdout = capsys.readouterr().out
    assert stdout == "schema_version\tsection\tkept\n2\tsummary\tyes\n"
    assert gzip.decompress(path.read_bytes()) == stdout.encode()


@pytest.mark.unit
def test_gzip_label_mapping_round_trip(tmp_path):
    path = tmp_path / "names.tsv.gz"
    mapping = {"old": "新", "full header": "new\theader"}
    write_label_mapping(mapping, path)
    text = 'old_name\tnew_name\nold\t新\nfull header\t"new\theader"\n'
    assert gzip.decompress(path.read_bytes()) == text.encode()
    path.write_bytes(gzip.compress(text.replace("\n", "\r\n").encode("utf-8-sig")))
    assert read_label_mapping(path) == mapping


@pytest.mark.unit
def test_gzip_column_mapping_checks_the_whole_stream(tmp_path):
    path = tmp_path / "sites.tsv.gz"
    data = gzip.compress("2\r\n4\r\n".encode("utf-8-sig"))
    path.write_bytes(data)
    assert read_kept_sites(str(path), "indices1", 4) == [1, 3]
    path.write_bytes(data[:-1])
    with pytest.raises(EOFError, match="Truncated gzip"):
        read_kept_sites(str(path), "indices1", 4)
