"""End-to-end FASTA, masking and column-identity contracts for family workflows."""

import gzip
import csv

import pytest
from Bio import SeqIO
from cdskit.cli import main


def fasta(path, content):
    with gzip.open(path, "wt") as handle:
        handle.write(content)


def records(path):
    with gzip.open(path, "rt") as handle:
        return [(r.id, str(r.seq)) for r in SeqIO.parse(handle, "fasta")]


def test_compressed_stages(tmp_path):
    src = tmp_path / "src.fa.gz"
    fasta(src, ">a\nATGxxXTAA\n>b\nATGAAATGA\n")
    for cmd, extra, expected in [
        ("pad", ["--normalize_unknown"], ["ATGNNNTAA", "ATGAAATGA"]),
        ("mask", [], ["ATGNNNNNN", "ATGAAANNN"]),
        ("translate", [], ["MXX", "MKX"]),
    ]:
        out = tmp_path / (cmd + ".fa.gz")
        assert main([cmd, "-s", str(src), "-o", str(out), *extra]) == 0
        assert [v for k, v in records(out)] == expected
        src = out
    tsv = tmp_path / "test.tsv"
    assert (
        main(
            [
                "stats",
                "--mode",
                "alignment",
                "--seq_type",
                "aa",
                "--alignment_name",
                "legacy.fa",
                "-s",
                str(src),
                "-o",
                str(tsv),
            ]
        )
        == 0
    )
    assert tsv.read_text().splitlines()[1].startswith("legacy.fa\t2\t3\t")
    from cdskit.alignment_metrics import alignment_length_stats

    assert alignment_length_stats(src)["num_site"] == 3


def test_masked_alignment_and_terminal_stop(tmp_path):
    src, out = tmp_path / "source.fa.gz", tmp_path / "out.fa.gz"
    fasta(src, ">a\nATGTGA\n")
    for code, seq in [(1, "ATGNNN"), (2, "ATGTGA")]:
        assert (
            main(
                [
                    "align",
                    "--seq_type",
                    "codon",
                    "--mask_codons",
                    "-s",
                    str(src),
                    "-o",
                    str(out),
                    "--codon_table",
                    str(code),
                ]
            )
            == 0
        )
        assert records(out) == [("a", seq)]


@pytest.mark.parametrize("kind", ["aa", "codon"])
def test_trim_final_map_and_audit(tmp_path, kind):
    src, out = tmp_path / "src.fa.gz", tmp_path / "out.fa.gz"
    log, final, audit = (tmp_path / f for f in ("log", "map", "excluded"))
    codon = kind == "codon"
    data = (
        ">A\nATGGGCAAA\n>B\nATG---AAA\n>C\nATG---ACC\n>D\nATG---CTG\n"
        if codon
        else ">A\nAGC\n>B\n-X-\n"
    )
    fasta(src, data)
    args = [
        "trim",
        "--seq_type",
        kind,
        "--drop_empty_rows",
        "--column_map",
        str(final),
        "--log",
        str(log),
        "--excluded_rows",
        str(audit),
        "-s",
        str(src),
        "-o",
        str(out),
    ]
    if codon:
        args += ["--min_codon_count", "4"]
    assert main(args) == 0
    assert log.read_text().count(" keep ") == (9 if codon else 3)
    with final.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [r["final_position"] for r in rows] == (
        ["1", "2", "3", "", "", "", "4", "5", "6"] if codon else ["1", "2", "3"]
    )
    assert records(out) == (
        [("A", "ATGAAA"), ("B", "ATGAAA"), ("C", "ATGACC"), ("D", "ATGCTG")]
        if codon
        else [("A", "AGC")]
    )
    assert ("B\tno_usable_residues_after_trimming" in audit.read_text()) == (not codon)
    previous = [f.read_bytes() for f in (out, log, final, audit)]
    fasta(src, ">a\n---\n")
    assert main(args) != 0
    assert previous == [f.read_bytes() for f in (out, log, final, audit)]


def test_hammer_relaxes_before_empty_row_removal(tmp_path):
    src, out = tmp_path / "src.gz", tmp_path / "out.gz"
    fasta(src, ">a\nATG---\n>b\nATG---\n>c\n---GGA\n>d\nNNN---\n")
    assert (
        main(
            [
                "trim",
                "--seq_type",
                "codon",
                "--drop_empty_rows",
                "--min_codon_count",
                "4",
                "-s",
                str(src),
                "-o",
                str(out),
            ]
        )
        == 0
    )
    assert records(out) == [("a", "ATG---"), ("b", "ATG---"), ("c", "---GGA")]


def test_species_table(tmp_path):
    src, out = tmp_path / "src.gz", tmp_path / "out.gz"
    fasta(src, ">Sp_b_a\nATGTAARAC\n>Sp_b.v1_g\nATGTAAX\n")
    tab = tmp_path / "species.tsv"
    tab.write_text("species\tgenetic_code\nSp_b\t1\nSp_b.v1\t6\n")
    args = [
        "translate",
        "--codon_table_tsv",
        str(tab),
        "--prepare_cds",
        "--ambiguous_aa_as_x",
        "-s",
        str(src),
        "-o",
        str(out),
    ]
    assert main(args) == 0
    assert records(out) == [("Sp_b_a", "M*X"), ("Sp_b.v1_g", "MQX")]
    assert main([*args, "--species", "Sp_b.v1"]) != 0


def test_prepare_localization(tmp_path):
    from cdskit.localize import prepare_localize_records

    src = tmp_path / "src.gz"
    fasta(src, ">a desc\nATG---TGAxxXTAA\n")
    with gzip.open(src, "rt") as handle:
        rs = list(SeqIO.parse(handle, "fasta"))
    prepare_localize_records(rs, "dna", 1)
    # min-stop chooses head padding 1 and tail padding 2 on this input.
    assert str(rs[0].seq) == "NNNGTGNNNNNNNNN"
    assert rs[0].description == "a"


def test_partial_gap_mask_keeps_codon_phase(tmp_path):
    source, out = tmp_path / "in.fa.gz", tmp_path / "out.fa.gz"
    fasta(source, ">g\nATGA-G---GGC\n")
    assert (
        main(
            [
                "align",
                "--seq_type",
                "codon",
                "--mask_codons",
                "-s",
                str(source),
                "-o",
                str(out),
            ]
        )
        == 0
    )
    assert records(out) == [("g", "ATGNNNGGC")]


def test_rejected_empty_rows_do_not_publish(tmp_path):
    source, out = tmp_path / "source.fa.gz", tmp_path / "out.fa.gz"
    fasta(source, ">no_data\nXXX\n")
    out.write_bytes(b"previous")
    assert (
        main(
            [
                "trim",
                "--seq_type",
                "aa",
                "--drop_empty_rows",
                "-s",
                str(source),
                "-o",
                str(out),
            ]
        )
        != 0
    )
    assert out.read_bytes() == b"previous"


def test_codon_ambiguity_does_not_collapse_degenerate_sense_codons(tmp_path):
    source, out = tmp_path / "input.fa.gz", tmp_path / "out.fa.gz"
    fasta(source, ">gene\nRAYSARWTAATHGCN\n")
    assert (
        main(["translate", "--ambiguous_aa_as_x", "-s", str(source), "-o", str(out)])
        == 0
    )
    assert records(out) == [("gene", "XXXIA")]
