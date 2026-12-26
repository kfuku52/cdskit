"""Compare against independently generated AMAS output and hand-counted sites."""

import bz2
from collections import Counter
import csv
import gzip
from io import StringIO
from pathlib import Path

import pytest
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from cdskit.stats import stats_main, summarize_alignment
from cdskit.cli import main


FIXTURES = Path(__file__).parents[1] / "fixtures" / "alignment_stats"


@pytest.mark.parametrize(
    "name",
    ["dna_edges", "dna_missing", "dna_rounding", "dna_random", "aa_edges", "aa_random"],
)
def test_matches_amas_reference(name, tmp_path):
    output = tmp_path / "summary.tsv"
    assert (
        main(
            [
                "stats",
                "--mode",
                "alignment",
                "--seq_file",
                str(FIXTURES / f"{name}.fasta"),
                "--seq_type",
                name.split("_")[0],
                "--out_file",
                str(output),
            ]
        )
        == 0
    )
    with (FIXTURES / f"{name}.tsv").open() as handle:
        expected = next(csv.DictReader(handle, delimiter="\t"))
    with output.open() as handle:
        actual = next(csv.DictReader(handle, delimiter="\t"))
    assert {key: actual[key] for key in expected} == expected
    if name.startswith("aa"):
        assert actual["GC_content"] == actual["AT_content"] == "NA"


@pytest.mark.parametrize("repeats", [1, 21846])
def test_hand_counted_sites(repeats):
    records = [
        SeqRecord(Seq(s * repeats), id=str(i))
        for i, s in enumerate(["AAN", "ACN", "GCN", "GCN"])
    ]
    row = summarize_alignment(records, "dna")
    assert row["No_variable_sites"] == 2 * repeats
    assert row["Parsimony_informative_sites"] == repeats
    assert row["Undetermined_characters"] == 4 * repeats
    assert row["Missing_percent"] == 33.333
    assert row["GC_content"] == 0.625


def test_long_protein_alignment_counts_canonical_states_and_ambiguities():
    records = [
        SeqRecord(Seq(s * 80), id=str(i))
        for i, s in enumerate(("AA-X", "AA-B", "CC-Z", "CG-J"))
    ]
    row = summarize_alignment(records, "aa")
    assert row["No_variable_sites"] == 160
    assert row["Parsimony_informative_sites"] == 80
    assert row["Undetermined_characters"] == 400
    assert row["B"] == row["J"] == row["Z"] == 80


def test_short_protein_alignment_counts_sites_across_blocks():
    records = [
        SeqRecord(Seq(s * 60), id=str(i))
        for i, s in enumerate(("aY-X", "aY-B", "CY-Z", "CG-J", *("BX.?",) * 1100))
    ]
    row = summarize_alignment(records, "aa")
    assert row["No_variable_sites"] == 120
    assert row["Parsimony_informative_sites"] == 60
    assert row["A"] == row["C"] == 120
    assert row["Y"] == 180


@pytest.mark.parametrize(
    "seq_type,codec,alphabet,motifs,missing",
    [
        (
            "dna",
            gzip,
            "ACGTKMRYSWBVHDXNO-?",
            ("aAWSn-", "gGWSn-", "aGWSn-", "gGWSn-"),
            8,
        ),
        (
            "aa",
            bz2,
            "ACDEFGHIKLMNPQRSTVWYBJZX.*-?",
            ("yABX*-", "wWJX*-", "yWZX*-", "wWBX*-"),
            12,
        ),
    ],
)
@pytest.mark.parametrize(
    "taxa,repeats", [(1026, 1), (1026, 180), (4, 10924), (18, 10924)]
)
def test_exact_alignment_across_chunks_and_wide_blocks(
    tmp_path,
    mock_args,
    capsys,
    seq_type,
    codec,
    alphabet,
    motifs,
    missing,
    taxa,
    repeats,
):
    # Only the first two sites vary. The first becomes informative when the
    # last two taxa repeat the states from the first two, across missing rows.
    rows = [*motifs[:2], *(["??????"] * (taxa - 4)), *motifs[2:]]
    source = tmp_path / "mixed.fa"
    with codec.open(source, "wt") as handle:
        for i, motif in enumerate(rows):
            handle.write(f">id{taxa - i}\n{motif * repeats}\n")
    stats_main(mock_args(mode="alignment", seqfile=str(source), seq_type=seq_type))
    result = capsys.readouterr()
    assert result.err == f"Number of input sequences: {taxa:,}\n"

    columns = (
        "Alignment_name No_of_taxa Alignment_length Total_matrix_cells "
        "Undetermined_characters Missing_percent No_variable_sites "
        "Proportion_variable_sites Parsimony_informative_sites "
        "Proportion_parsimony_informative AT_content GC_content"
    ).split()
    counts = Counter("".join(motifs).upper())
    counts["?"] = 6 * (taxa - 4)
    unknown = (missing + counts["?"]) * repeats
    cells = 6 * repeats * taxa
    # DNA fractions are 3/4, 1/4, 1/2, 1/4 and zero for missing rows.
    at = round(1.75 / taxa, 3)
    content = (at, round(1 - at, 3)) if seq_type == "dna" else ("NA", "NA")
    expected = [
        source.name,
        taxa,
        6 * repeats,
        cells,
        unknown,
        round(unknown / cells * 100, 3),
        2 * repeats,
        0.333,
        repeats,
        0.167,
        *content,
        *(counts[base] * repeats for base in alphabet),
    ]
    assert (
        result.out
        == "\t".join([*columns, *alphabet])
        + "\n"
        + "\t".join(map(str, expected))
        + "\n"
    )


@pytest.mark.parametrize(
    "invalid,message",
    [
        (">id0\nAC\n", "Duplicate sequence ID: id0"),
        (">late\nC\n", "Alignment sequences must have equal lengths."),
        (">late\nu.\n", "Invalid dna characters in late: ['.', 'U']"),
    ],
)
def test_late_alignment_error_drains_stdin_without_writing(
    tmp_path, mock_args, monkeypatch, capsys, invalid, message
):
    data = "".join(f">id{i}\nAC\n" for i in range(1030))
    stream = StringIO(data + invalid + ">later\nA\n" * 1030)
    monkeypatch.setattr("sys.stdin", stream)
    output = tmp_path / "summary.tsv"
    output.write_text("previous")
    with pytest.raises(ValueError) as error:
        stats_main(mock_args(mode="alignment", outfile=str(output)))
    assert str(error.value) == message
    assert stream.read() == ""
    assert capsys.readouterr() == ("", "Number of input sequences: 2,061\n")
    assert output.read_text() == "previous"


@pytest.mark.parametrize(
    "limit", [True, False], ids=["record-limit", "malformed-fastq"]
)
def test_late_reader_error_precedes_alignment_error(
    monkeypatch, mock_args, capsys, limit
):
    data = "@bad\nUU\n+\n!!\n" + "".join(f"@id{i}\nAC\n+\n!!\n" for i in range(1030))
    if limit:
        monkeypatch.setenv("CDSKIT_MAX_SEQUENCE_RECORDS", "1028")
        expected = "Input exceeds 1028 sequence records"
    else:
        data += "@broken\nAC\n+\n!\n"
        expected = "quality"
    monkeypatch.setattr("sys.stdin", StringIO(data))
    with pytest.raises(ValueError, match=expected):
        stats_main(mock_args(mode="alignment", inseqformat="fastq"))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "sequences,ids,message",
    [
        ([], [], "nonempty"),
        ([""], ["a"], "nonempty"),
        (["AC", "A"], ["a", "b"], "equal lengths"),
        (["AC", "AC"], ["a", "a"], "Duplicate"),
        (["AC"], [""], "IDs must not be empty"),
        (["AC", "A."], ["a", "b"], "Invalid dna"),
    ],
)
def test_invalid_alignment(sequences, ids, message):
    records = [
        SeqRecord(Seq(seq), id=label) for seq, label in zip(sequences, ids, strict=True)
    ]
    with pytest.raises(ValueError, match=message):
        summarize_alignment(records, "dna")


def test_stdin_lowercase_and_nontriplet(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", StringIO(">a\nac\n>b\ngc\n"))
    assert main(["stats", "--mode", "alignment", "--seq_type", "dna"]) == 0
    rows = list(csv.DictReader(StringIO(capsys.readouterr().out), delimiter="\t"))
    assert len(rows) == 1
    assert rows[0]["No_variable_sites"] == "1"
    assert rows[0]["Alignment_length"] == "2"


def test_invalid_input_preserves_output(tmp_path):
    source = tmp_path / "bad.fasta"
    source.write_text(">a\nAC\n>b\nA\n")
    output = tmp_path / "out.tsv"
    output.write_text("keep me")
    assert (
        main(
            [
                "stats",
                "--mode",
                "alignment",
                "--seq_type",
                "dna",
                "--seq_file",
                str(source),
                "--out_file",
                str(output),
            ]
        )
        != 0
    )
    assert output.read_text() == "keep me"


def test_input_output_collision(tmp_path):
    source = tmp_path / "input.fasta"
    content = ">a\nAC\n"
    source.write_text(content)
    assert (
        main(
            [
                "stats",
                "--mode",
                "alignment",
                "--seq_type",
                "dna",
                "--seq_file",
                str(source),
                "--out_file",
                str(source),
            ]
        )
        != 0
    )
    assert source.read_text() == content


def test_default_and_explicit_sequence_mode_match(tmp_path, capsys):
    source = tmp_path / "input.fasta"
    source.write_text(">a\nACgtNN--\n>b\nGC\n")
    assert main(["stats", "--seq_file", str(source)]) == 0
    expected = capsys.readouterr().out
    output = tmp_path / "summary.txt"
    assert (
        main(
            [
                "stats",
                "--mode",
                "sequence",
                "--seq_file",
                str(source),
                "--out_file",
                str(output),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == ""
    assert output.read_text() == expected
    assert "Total length: 10" in expected


def test_sequence_mode_rejects_protein_option(tmp_path):
    source = tmp_path / "input.fasta"
    source.write_text(">a\nAC\n")
    output = tmp_path / "summary.txt"
    output.write_text("existing")
    assert (
        main(
            [
                "stats",
                "--seq_type",
                "aa",
                "--seq_file",
                str(source),
                "--out_file",
                str(output),
            ]
        )
        != 0
    )
    assert output.read_text() == "existing"


@pytest.mark.parametrize("mode", ["sequence", "alignment"])
def test_failed_file_write_preserves_existing_output(mode, tmp_path, monkeypatch):
    from contextlib import contextmanager
    from cdskit.atomicio import atomic_text_writer

    source = tmp_path / "input.fasta"
    source.write_text(">a\nAC\n")
    output = tmp_path / "out.txt"
    output.write_text("original")

    @contextmanager
    def fail_commit(*args, **kwargs):
        with atomic_text_writer(*args, **kwargs) as handle:
            yield handle
            raise OSError("simulated disk failure")

    module = "cdskit.stats" if mode == "sequence" else "cdskit.tsvio"
    monkeypatch.setattr(f"{module}.atomic_text_writer", fail_commit)
    assert (
        main(
            [
                "stats",
                "--mode",
                mode,
                "--seq_file",
                str(source),
                "--out_file",
                str(output),
            ]
        )
        != 0
    )
    assert output.read_text() == "original"


@pytest.mark.parametrize("mode", ["sequence", "alignment"])
def test_rejects_invalid_threads(mode, tmp_path):
    source = tmp_path / "input.fasta"
    source.write_text(">a\nAC\n")
    assert (
        main(["stats", "--mode", mode, "--threads", "-1", "--seq_file", str(source)])
        != 0
    )


@pytest.mark.parametrize("seq_format", ["phylip", "nexus"])
def test_non_fasta_alignment(seq_format, tmp_path):
    from Bio import SeqIO

    source = tmp_path / "input.aln"
    records = [
        SeqRecord(Seq(s), id=str(i), annotations={"molecule_type": "DNA"})
        for i, s in enumerate(["AAN", "ACN", "GCN", "GCN"])
    ]
    SeqIO.write(records, source, seq_format)
    output = tmp_path / "out.tsv"
    assert (
        main(
            [
                "stats",
                "--mode",
                "alignment",
                "--in_seq_format",
                seq_format,
                "--seq_file",
                str(source),
                "--out_file",
                str(output),
            ]
        )
        == 0
    )
    with output.open() as handle:
        row = next(csv.DictReader(handle, delimiter="\t"))
    assert row["No_variable_sites"] == "2"
    assert row["Parsimony_informative_sites"] == "1"
