"""
Tests for cdskit validate command.
"""

import gzip
from io import StringIO
import json
import sys

import Bio.SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from cdskit.tsvio import read_tsv

from cdskit.validate import summarize_records, validate_main


class TestValidateHelpers:
    """Tests for validate helper logic."""

    def test_summarize_records_mixed_issues(self):
        records = [
            SeqRecord(
                Seq("ATGAAATGA"), id="seqA", description=""
            ),  # terminal stop only
            SeqRecord(Seq("ATGTGACCC"), id="seqB", description=""),  # internal stop
            SeqRecord(Seq("ATGAAACCC"), id="seqB", description=""),  # duplicate id
            SeqRecord(Seq("ATGNNNCCC"), id="seqC", description=""),  # ambiguous codon
            SeqRecord(Seq("---------"), id="seqD", description=""),  # gap-only
            SeqRecord(Seq("ATGAA"), id="seqE", description=""),  # non-triplet
        ]
        summary = summarize_records(records=records, codontable=1)

        assert summary["num_sequences"] == 6
        assert summary["aligned"] is False
        assert summary["non_triplet_ids"] == ["seqE"]
        assert summary["duplicate_ids"] == ["seqB"]
        assert summary["gap_only_ids"] == ["seqD"]
        assert summary["internal_stop_ids"] == ["seqB"]
        assert summary["ambiguous_codons"] == 1
        assert summary["evaluable_codons"] > 0
        assert summary["ambiguous_codon_rate"] > 0
        assert summary["num_sequences_with_issues"] >= 4

    def test_summarize_records_detects_internal_stop_with_trailing_missing_codon(self):
        records = [
            SeqRecord(Seq("ATGTAACCCA--"), id="seq1", description=""),
        ]
        summary = summarize_records(records=records, codontable=1)
        assert summary["internal_stop_ids"] == ["seq1"]

    def test_summarize_records_aggregates_ambiguous_counts_for_duplicate_ids(self):
        records = [
            SeqRecord(Seq("ATGRRRCCC"), id="dup", description=""),  # 1 ambiguous codon
            SeqRecord(Seq("ATGAAACCC"), id="dup", description=""),  # 0 ambiguous codons
        ]
        summary = summarize_records(records=records, codontable=1)
        assert summary["ambiguous_codons"] == 1
        assert summary["ambiguous_codons_by_sequence"]["dup"] == 1


class TestValidateMain:
    """Tests for validate_main function."""

    def test_validate_prints_summary(self, temp_dir, mock_args, capsys):
        input_path = temp_dir / "input.fasta"
        records = [
            SeqRecord(Seq("ATGAAATGA"), id="seq1", description=""),
            SeqRecord(Seq("ATGTGACCC"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            codontable=1,
            report="",
        )
        validate_main(args)
        captured = capsys.readouterr()

        assert "Validation summary" in captured.out
        assert "num_sequences\t2" in captured.out
        assert "num_internal_stop_sequences\t1" in captured.out

    def test_validate_writes_json_report(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        report_path = temp_dir / "report.json"
        records = [
            SeqRecord(Seq("ATGAAATGA"), id="seq1", description=""),
            SeqRecord(Seq("ATGNNNCCC"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            codontable=1,
            report=str(report_path),
        )
        validate_main(args)

        report = json.loads(report_path.read_text())
        assert report["num_sequences"] == 2
        assert report["ambiguous_codons"] == 1
        assert "sequence_ids_with_issues" in report

    def test_validate_writes_tsv_report(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        report_path = temp_dir / "report.tsv"
        records = [
            SeqRecord(Seq("ATGAAATGA"), id="seq1", description=""),
            SeqRecord(Seq("ATGAAATGA"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            codontable=1,
            report=str(report_path),
        )
        validate_main(args)

        rows, fieldnames = read_tsv(str(report_path), return_fieldnames=True)
        assert fieldnames == [
            "schema_version",
            "section",
            "metric",
            "value",
            "ids",
        ]
        assert {row["schema_version"] for row in rows} == {"2"}
        assert any(
            row["section"] == "summary"
            and row["metric"] == "num_sequences"
            and row["value"] == "2"
            for row in rows
        )

    def test_validate_empty_input(self, temp_dir, mock_args, capsys):
        input_path = temp_dir / "empty.fasta"
        input_path.write_text("")
        args = mock_args(
            seqfile=str(input_path),
            codontable=1,
            report="",
        )
        validate_main(args)
        captured = capsys.readouterr()
        assert "num_sequences\t0" in captured.out


def test_validate_stdout_report_is_one_table(tmp_path, capsys):
    from cdskit.cli import main

    source = tmp_path / "input.fasta"
    source.write_text(">a description\nATGGCNTAA\n>b\nATG---NNN\n")
    report = tmp_path / "report.tsv"
    command = ["validate", "--seq_file", str(source)]
    assert main([*command, "--report", str(report)]) == 0
    assert capsys.readouterr().out.startswith("Validation summary\n")

    assert main([*command, "--report", "-"]) == 0
    captured = capsys.readouterr()
    assert captured.out == report.read_text()
    assert "Validation summary" not in captured.err
    # Parse the complete stdout, including its header, as a rectangular report.
    stdout_report = tmp_path / "stdout.tsv"
    stdout_report.write_text(captured.out)
    rows, fields = read_tsv(str(stdout_report), return_fieldnames=True)
    assert fields == ["schema_version", "section", "metric", "value", "ids"]
    metrics = {
        row["metric"]: row["value"] for row in rows if row["section"] == "summary"
    }
    assert metrics["num_sequences"] == "2"
    assert metrics["ambiguous_codon_rate"] == "0.4"
    assert metrics["num_sequences_with_issues"] == "2"


def test_strict_validation_rejects_quality_report(tmp_path):
    from cdskit.cli import main

    source, report = tmp_path / "in.fa", tmp_path / "quality.tsv"
    source.write_text(">a\nATG\n")
    report.write_text("previous report\n")
    assert (
        main(
            ["validate", "--profile", "dna", "-s", str(source), "--report", str(report)]
        )
        == 1
    )
    assert report.read_text() == "previous report\n"


def test_strict_compressed_alphabet_error_spans_records(tmp_path, capsys):
    from cdskit.cli import main

    source = tmp_path / "wrapped.fa.gz"
    text = ">ok\nATG\n\n>  遺伝子\tdescription\na t\n\nx ω\n>later\n$Ω\n"
    source.write_bytes(gzip.compress(text.encode()))
    assert main(["validate", "--profile", "codon", "--seq_file", str(source)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (
        f"FASTA contains characters outside the codon alphabet: $XΩ ({source}), "
        "record '遺伝子' at line 7\n"
    ) in captured.err


def test_strict_and_quality_wrapped_stdin(monkeypatch, capsys):
    from cdskit.cli import main

    text = ">ok\nATG\n" + "\n" * 1000 + ">short description\na\nt\n"
    command = ["validate", "--seq_file", "-"]
    stream = StringIO(text)
    monkeypatch.setattr(sys, "stdin", stream)
    assert main([*command, "--profile", "codon"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and not stream.closed
    assert (
        "Codon FASTA is not an alignment: <stream>, "
        "record 'short' at header line 1003 has length 2, expected 3"
    ) in captured.err

    monkeypatch.setattr(sys, "stdin", StringIO(text))
    assert main(command) == 0
    summary = capsys.readouterr().out
    assert "aligned\tFalse\n" in summary
    assert "non_triplet_ids\tshort\n" in summary
