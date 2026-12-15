"""Regression cases for the aligned FASTA filter and its retained-site log."""

import gzip

import pytest

from cdskit.cli import main
from cdskit.trim import _smart_threshold


@pytest.mark.parametrize("threads", ["1", "3"])
def test_automated_strict_matches_trimal_151(tmp_path, threads):
    # trimAl -automated1 -colnumbering retains columns 11 through 15 (zero-based).
    rows = [
        "RIMH-PDFEWRMTASQID-GKTWQY",
        "LWMALPDERWQSHSSQITMLY-HQF",
        "RYMF-MT--WGYNGSQ-CMMY-IPC",
        "VTMCQIHSVAYCDASGIIQMNFWHL",
        "MKRFMMDMAYI-PMNT-CFRDEVTS",
    ]
    src, dst = tmp_path / "in.fa", tmp_path / "out.fa"
    src.write_text("".join(f">{i}\n{row}\n" for i, row in enumerate(rows)))
    assert (
        main(
            [
                "trim",
                "-s",
                str(src),
                "-o",
                str(dst),
                "--seq_type",
                "aa",
                "--mode",
                "automated1",
                "--threads",
                threads,
            ]
        )
        == 0
    )
    assert dst.read_text().splitlines()[1::2] == [
        "MTASQ",
        "SHSSQ",
        "YNGSQ",
        "CDASG",
        "-PMNT",
    ]


def test_codon_projection_preserves_synonyms(tmp_path):
    src, dst = tmp_path / "a.fa.gz", tmp_path / "b.fa.gz"
    with gzip.open(src, "wt") as handle:
        handle.write(">a\nATG---TTTAAAGTT\n>b\nATGGGCTTCAAGGTG\n>c\nATG---TTCAAAGTC\n")
    assert (
        main(
            [
                "trim",
                "-s",
                str(src),
                "-o",
                str(dst),
                "--seq_type",
                "codon",
                "--mode",
                "automated1",
            ]
        )
        == 0
    )
    with gzip.open(dst, "rt") as handle:
        assert handle.read().splitlines()[1::2] == [
            "ATGTTTAAAGTT",
            "ATGTTCAAGGTG",
            "ATGTTCAAAGTC",
        ]


def test_gap_log_expands_decisions_across_triplets(tmp_path):
    src, log, dst = tmp_path / "input", tmp_path / "mask", tmp_path / "result"
    src.write_text(">a full header\nATGAAA\n>b\nATGANN\n>c\nGTGAA-\n>d\nGTGAAA\n")
    assert (
        main(
            [
                "trim",
                "-s",
                str(src),
                "-o",
                str(dst),
                "--seq_type",
                "codon",
                "--gaps",
                "0.5",
                "--log",
                str(log),
            ]
        )
        == 0
    )
    assert dst.read_text() == ">a full header\nATG\n>b\nATG\n>c\nGTG\n>d\nGTG\n"
    assert log.read_text().splitlines() == [
        "1 keep parsimony-informative 0.0",
        "2 keep constant 0.0",
        "3 keep constant 0.0",
        "4 trim constant 0.0",
        "5 trim constant 0.25",
        "6 trim constant 0.5",
    ]


def test_smart_gap():
    assert _smart_threshold([0.0, 0.0]) == 1
    assert _smart_threshold([0.0, 0.0, 0.5, 0.9]) == 0.9
    assert _smart_threshold([0, 0.2, 0.3, 0.8, 0.9, 1]) == 1


@pytest.mark.parametrize(
    "content", [">a\nAT\n", ">a\nAAA\n>a\nTTT\n", ">a\nAAA\n>b\nTT\n", ">a\n---\n", ""]
)
def test_invalid_or_empty_trim_keeps_both_outputs(tmp_path, content):
    src, log, dst = tmp_path / "input", tmp_path / "mask", tmp_path / "result"
    src.write_text(content)
    log.write_text("old log")
    dst.write_text("old output")
    assert (
        main(
            [
                "trim",
                "-s",
                str(src),
                "-o",
                str(dst),
                "--seq_type",
                "codon",
                "--log",
                str(log),
            ]
        )
        == 1
    )
    assert log.read_text() == "old log" and dst.read_text() == "old output"
