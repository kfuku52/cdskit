import gzip
import io
from functools import partial

import pytest

from cdskit.coding_gff_stream import CodingGffStream
from cdskit.gff_attributes import parse_gff_attributes


def _row(kind, attributes):
    return f"x\ts\t{kind}\t1\t3\t.\t+\t.\t{attributes}\n"


@pytest.mark.parametrize("suffix", [".gff", ".gff.gz"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_linked_rows_in_pass_order_for_every_read_mode(tmp_path, suffix, newline):
    header = "##gff-version 3\n# café\n\nshort\trow\n"
    gene = _row("gene", "ID=g")
    cds = _row("CDS", "Parent=p%2C1,g;Derives_from=q,missing")
    parent = _row("MATCH_part", "ID=p%2C1;derives_from=root")
    other = _row("protein_match", "ID=q;Parent=root")
    root = _row("match", "ID=root;Parent=q")
    rows = [
        header,
        root,
        parent,
        gene,
        _row("nucleotide_match", "ID=g"),
        _row("translated_nucleotide_match", "ID=unused"),
        other,
        cds,
        "##FASTA\n>x\n",
        _row("match", "ID=missing"),
        cds,
    ]
    path = tmp_path / ("input" + suffix)
    data = "".join(rows).replace("\n", newline).encode()
    path.write_bytes(gzip.compress(data) if suffix.endswith(".gz") else data)
    expected = header + gene + cds + parent + other + root
    with CodingGffStream(path, parse_gff_attributes) as stream:
        assert stream.read() == expected
        stream.seek(0)
        assert list(stream) == expected.splitlines(keepends=True)
        reference = io.StringIO(expected)
        for read, compare in [
            (stream.read, reference.read),
            (stream.readline, reference.readline),
        ]:
            for size in (1, 7, len(header), len(expected) - 1, len(expected) + 1):
                assert stream.seek(0) == reference.seek(0) == 0
                while chunk := compare(size):
                    assert read(size) == chunk
                assert read(size) == stream.read() == ""


def test_unterminated_row_only_needs_a_separator_before_replayed_rows(tmp_path):
    path = tmp_path / "input.gff"
    ancestor = _row("match", "ID=a")
    parent = _row("match_part", "ID=p;Parent=a")
    child = _row("CDS", "Parent=p")
    for source, expected in [
        (child, child.rstrip("\n")),
        (ancestor + parent + child, child + parent + ancestor),
        (ancestor + child + parent, child + parent + ancestor),
    ]:
        path.write_text(source.rstrip("\n"))
        with CodingGffStream(path, parse_gff_attributes) as stream:
            assert stream.read() == expected
            stream.seek(0)
            assert list(stream) == expected.splitlines(keepends=True)


def test_mixed_reads_and_rewind_with_buffered_text(tmp_path):
    path = tmp_path / "input.gff"
    text = "# first\n# second\n# third"
    path.write_text(text)
    with CodingGffStream(path, parse_gff_attributes) as stream:
        assert stream.readable()
        assert stream.read(2) == "# "
        with pytest.raises(io.UnsupportedOperation, match="Rewind"):
            iter(stream)
        with pytest.raises(TypeError):
            stream.read(1.5)
        assert stream.read(0) == stream.readline(0) == ""
        assert stream.readline(2) == "fi"
        assert stream.readline() == "rst\n"
        assert next(stream) == "# second\n"
        assert stream.read(1) == "#"
        assert stream.read(None) == " third"
        assert stream.readline() == ""
        stream.seek(0)
        stream.read(1)
        stream.seek(0)
        assert stream.readlines() == text.splitlines(keepends=True)


def test_rewind_reopens_path_and_close_is_final(tmp_path):
    path = tmp_path / "input.gff"
    path.write_text("# old\n# more\n")
    with CodingGffStream(path, parse_gff_attributes) as stream:
        old = iter(stream)
        assert next(old) == "# old\n"
        for args in [(1,), (0, io.SEEK_CUR)]:
            with pytest.raises(io.UnsupportedOperation):
                stream.seek(*args)
        stream.seek(0)
        assert list(old) == []
        path.write_text("# new\n")
        assert stream.read(3) == "# n"
    stream.close()
    assert stream.closed
    for operation in (
        stream.read,
        stream.readline,
        partial(iter, stream),
        partial(stream.seek, 0),
    ):
        with pytest.raises(ValueError, match="closed"):
            operation()
