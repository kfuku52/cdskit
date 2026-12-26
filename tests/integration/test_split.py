"""Codon-position output and the supported output-prefix precedence rules."""

import gzip
import io
import os
from pathlib import Path

import Bio.SeqIO
import pytest

from cdskit.split import build_split_output_paths, split_main
from cdskit.util import iter_seq_chunks


@pytest.mark.parametrize("prefix_source", ["explicit", "outfile", "infile", "stdin"])
def test_split_outputs_preserve_positions_gaps_and_record_order(
    tmp_path, mock_args, write_fasta, monkeypatch, prefix_source
):
    source = write_fasta(
        tmp_path / "input.fasta",
        [("zebra", "ATG---CCCGGG"), ("apple", "ATGAAACCC---")],
    )
    options = {"seqfile": str(source), "prefix": "INFILE"}
    if prefix_source == "explicit":
        prefix = tmp_path / "explicit"
        options.update(prefix=str(prefix), outfile=str(tmp_path / "ignored"))
    elif prefix_source == "outfile":
        prefix = tmp_path / "fallback"
        options["outfile"] = str(prefix)
    elif prefix_source == "infile":
        prefix = source
    else:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("sys.stdin", io.StringIO(source.read_text()))
        options["seqfile"] = "-"
        prefix = tmp_path / "stdin"

    split_main(mock_args(**options))

    for position, expected in (
        ("1st", [("zebra", "A-CG"), ("apple", "AAC-")]),
        ("2nd", [("zebra", "T-CG"), ("apple", "TAC-")]),
        ("3rd", [("zebra", "G-CG"), ("apple", "GAC-")]),
    ):
        output = prefix.with_name(prefix.name + f"_{position}_codon_positions.fasta")
        assert [
            (r.id, str(r.seq)) for r in Bio.SeqIO.parse(output, "fasta")
        ] == expected


@pytest.fixture
def tiny_batches(monkeypatch):
    def chunks(**kwargs):
        kwargs["max_chunk_records"] = 1
        return iter_seq_chunks(**kwargs)

    monkeypatch.setattr("cdskit.split.iter_seq_chunks", chunks)


@pytest.mark.parametrize("fmt", ["fasta", "fasta-2line"])
def test_split_gzip_batches_preserve_headers_wrapping_and_totals(
    tmp_path, mock_args, tiny_batches, capsys, fmt
):
    source = tmp_path / "input.fa.gz"
    text = ">z café\n" + "AtG" * 61 + "\n>a second\nN-C\n"
    source.write_bytes(gzip.compress(text.encode()))
    prefix = str(tmp_path / "out")
    split_main(mock_args(seqfile=str(source), prefix=prefix, outseqformat=fmt))

    wrap = "\n" if fmt == "fasta" else ""
    for path, base, last in zip(
        build_split_output_paths(prefix, fmt), "AtG", "N-C", strict=True
    ):
        expected = f">z café\n{base * 60}{wrap}{base}\n>a second\n{last}\n"
        assert Path(path).read_bytes() == expected.replace("\n", os.linesep).encode()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Number of input sequences: 2\n" + "".join(
        f"Writing {ordinal} codon positions.\nNumber of output sequences: 2\n"
        for ordinal in ("first", "second", "third")
    )


@pytest.mark.parametrize(
    "tail, limit, error, stderr",
    [
        (
            ">short\nAT\n>first\nAUG\n>last\nZTG\n",
            None,
            "(first,last) [chars: UZ]",
            "Number of input sequences: 5\n",
        ),
        (
            ">short\nAT\n>last\nC\n",
            None,
            "Input sequence length should be multiple of three",
            "Number of input sequences: 4\n"
            "Sequence length is not multiple of three: short\n"
            "Sequence length is not multiple of three: last\n",
        ),
        (">bad\nAUG\nACG\n", None, "Expected FASTA record", ""),
        (">late\nAAA\n", ("RECORDS", "2"), "Input exceeds 2 sequence records", ""),
        (">late\nAAA\n", ("RESIDUES", "8"), "Input exceeds 8 residues", ""),
        (">late\nAAA\n", ("ID_LENGTH", "3"), "identifier exceeds 3 characters", ""),
    ],
    ids=["dna", "length", "malformed", "records", "residues", "identifier"],
)
def test_split_late_stdin_error_preserves_all_outputs(
    tmp_path, mock_args, tiny_batches, monkeypatch, capsys, tail, limit, error, stderr
):
    if limit:
        monkeypatch.setenv("CDSKIT_MAX_SEQUENCE_" + limit[0], limit[1])
    monkeypatch.setattr("sys.stdin", io.StringIO(">one\nATG\n>two\nTGA\n" + tail))
    prefix = str(tmp_path / "out")
    outputs = build_split_output_paths(prefix, "fasta")
    originals = {Path(path): f"original {i}".encode() for i, path in enumerate(outputs)}
    for path, content in originals.items():
        path.write_bytes(content)

    with pytest.raises(ValueError) as exc:
        split_main(mock_args(prefix=prefix, inseqformat="fasta-2line"))

    assert error in str(exc.value)
    assert capsys.readouterr() == ("", stderr)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_split_spilled_length_diagnostics_preserve_order_and_outputs(
    tmp_path, mock_args, tiny_batches, monkeypatch, capsys
):
    ids = [f"short{i}_" + "é" * 1024 for i in range(65)]
    text = ">valid\nATG\n" + "".join(f">{name}\nAC\n" for name in ids)
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    prefix = str(tmp_path / "out")
    outputs = build_split_output_paths(prefix, "fasta-2line")
    originals = {Path(path): f"original {i}".encode() for i, path in enumerate(outputs)}
    for path, content in originals.items():
        path.write_bytes(content)

    with pytest.raises(ValueError) as exc:
        split_main(mock_args(prefix=prefix, outseqformat="fasta-2line"))

    assert str(exc.value) == (
        "Input sequence length should be multiple of three. "
        "Consider applying `cdskit pad` if the input is truncated coding sequences. Exiting.\n"
    )
    diagnostics = "".join(
        f"Sequence length is not multiple of three: {name}\n" for name in ids
    )
    assert len(diagnostics.encode()) > 64 * 1024
    assert capsys.readouterr() == ("", "Number of input sequences: 66\n" + diagnostics)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals
