"""
Tests for cdskit label command.
"""

import pytest

import Bio.SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from cdskit.cli import main as cli_main
from cdskit.label import (
    apply_char_replacement,
    clip_label_ids,
    label_main,
    parse_replace_chars,
    uniquify_label_ids,
)


class TestLabelHelpers:
    """Tests for label helper functions."""

    @pytest.mark.parametrize(
        "replace_chars",
        ["abc", "a--b--c", "--_", "abc--", "abc--xy"],
    )
    def test_parse_replace_chars_rejects_invalid_format(self, replace_chars):
        with pytest.raises(ValueError) as exc_info:
            parse_replace_chars(replace_chars)
        assert "--replace_chars" in str(exc_info.value)

    def test_apply_char_replacement_counts_records_once(self):
        records = [
            SeqRecord(Seq("ATG"), id="a:b:c", description=""),
            SeqRecord(Seq("ATG"), id="plain", description=""),
        ]
        replaced = apply_char_replacement(records, [":"], "_")
        assert replaced == 1
        assert records[0].id == "a_b_c"
        assert records[1].id == "plain"

    def test_clip_label_ids_clears_stale_description_on_change(self):
        records = [
            SeqRecord(
                Seq("ATG"), id="long_name_here", description="long_name_here old"
            ),
        ]
        clipped = clip_label_ids(records, 5)
        assert clipped == 1
        assert records[0].id == "long_"
        assert records[0].description == ""

    def test_uniquify_label_ids(self):
        records = [
            SeqRecord(Seq("ATG"), id="dup", description="d1"),
            SeqRecord(Seq("ATG"), id="dup", description="d2"),
            SeqRecord(Seq("ATG"), id="uniq", description="d3"),
        ]
        resolved_count, nonunique_names = uniquify_label_ids(records)
        assert resolved_count == 2
        assert nonunique_names == ["dup"]
        assert [r.id for r in records] == ["dup_1", "dup_2", "uniq"]
        assert records[0].description == ""
        assert records[1].description == ""

    def test_uniquify_avoids_existing_suffix_and_respects_clip_len(self):
        records = [
            SeqRecord(Seq("ATG"), id="long_name", description=""),
            SeqRecord(Seq("ATG"), id="long_name", description=""),
            SeqRecord(Seq("ATG"), id="lon_1", description=""),
        ]
        clip_label_ids(records, clip_len=5)
        uniquify_label_ids(records, clip_len=5)

        ids = [record.id for record in records]
        assert len(ids) == len(set(ids))
        assert all(len(seq_id) <= 5 for seq_id in ids)


class TestLabelMain:
    """Tests for label_main function."""

    def test_label_replace_chars(self, temp_dir, mock_args):
        """Test replacing characters in sequence labels."""
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"

        records = [
            SeqRecord(Seq("ATGAAA"), id="seq:1:name", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars=":--_",  # Replace : with _
            clip_len=0,
            unique=False,
        )

        label_main(args)

        result = list(Bio.SeqIO.parse(str(output_path), "fasta"))
        assert result[0].id == "seq_1_name"

    def test_label_replace_chars_output_header_not_mixed_with_old_id(
        self, temp_dir, mock_args
    ):
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"

        records = [
            SeqRecord(Seq("ATGAAA"), id="seq1", description="seq1 sample"),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars="1--2",
            clip_len=0,
            unique=False,
        )
        label_main(args)

        out_text = output_path.read_text()
        assert out_text.startswith(">seq2\n")

    def test_label_clip_length(self, temp_dir, mock_args):
        """Test clipping sequence labels to max length."""
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"

        records = [
            SeqRecord(Seq("ATGAAA"), id="very_long_sequence_name", description=""),
            SeqRecord(Seq("ATGCCC"), id="short", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars="",
            clip_len=10,
            unique=False,
        )

        label_main(args)

        result = list(Bio.SeqIO.parse(str(output_path), "fasta"))
        assert result[0].id == "very_long_"  # Clipped to 10 chars
        assert result[1].id == "short"  # Unchanged (< 10 chars)

    def test_label_make_unique(self, temp_dir, mock_args):
        """Test making duplicate labels unique."""
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"

        records = [
            SeqRecord(Seq("ATGAAA"), id="duplicate", description=""),
            SeqRecord(Seq("ATGCCC"), id="duplicate", description=""),
            SeqRecord(Seq("ATGGGG"), id="duplicate", description=""),
            SeqRecord(Seq("ATGTTT"), id="unique_one", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars="",
            clip_len=0,
            unique=True,
        )

        label_main(args)

        result = list(Bio.SeqIO.parse(str(output_path), "fasta"))
        ids = [r.id for r in result]
        # All IDs should be unique
        assert len(ids) == len(set(ids))
        # Duplicates should have suffixes
        assert "duplicate_1" in ids
        assert "duplicate_2" in ids
        assert "duplicate_3" in ids

    def test_label_combined_operations(self, temp_dir, mock_args):
        """Test combining clip and unique operations."""
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"

        records = [
            SeqRecord(Seq("ATGAAA"), id="long_sequence_name_here", description=""),
            SeqRecord(
                Seq("ATGCCC"), id="long_sequence_name_here", description=""
            ),  # Duplicate
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars="",
            clip_len=15,
            unique=True,
        )

        label_main(args)

        result = list(Bio.SeqIO.parse(str(output_path), "fasta"))
        ids = [r.id for r in result]
        # After clipping both become "long_sequence_na", then uniqueness adds suffixes
        assert len(ids) == len(set(ids))

    def test_label_no_changes(self, temp_dir, mock_args):
        """Test when no modifications are needed."""
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"

        records = [
            SeqRecord(Seq("ATGAAA"), id="seq1", description=""),
            SeqRecord(Seq("ATGCCC"), id="seq2", description=""),
        ]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars="",
            clip_len=0,
            unique=False,
            seqtype="dna",
        )

        label_main(args)

        result = list(Bio.SeqIO.parse(str(output_path), "fasta"))
        assert result[0].id == "seq1"
        assert result[1].id == "seq2"

    def test_label_rejects_negative_clip_len(self, temp_dir, mock_args):
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"
        records = [SeqRecord(Seq("ATGAAA"), id="seq1", description="")]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars="",
            clip_len=-1,
            unique=False,
        )
        with pytest.raises(ValueError) as exc_info:
            label_main(args)
        assert "--clip_len should be >= 0" in str(exc_info.value)

    def test_label_accepts_protein_input_when_seqtype_protein(
        self, temp_dir, mock_args
    ):
        input_path = temp_dir / "input.fasta"
        output_path = temp_dir / "output.fasta"
        records = [SeqRecord(Seq("MKT"), id="prot.1", description="")]
        Bio.SeqIO.write(records, str(input_path), "fasta")

        args = mock_args(
            seqfile=str(input_path),
            outfile=str(output_path),
            replace_chars=".--_",
            clip_len=0,
            unique=False,
            seqtype="protein",
        )
        label_main(args)

        result = list(Bio.SeqIO.parse(str(output_path), "fasta"))
        assert len(result) == 1
        assert result[0].id == "prot_1"


def _run_label(source, output, *options):
    return cli_main(["label", "-s", str(source), "-o", str(output), *map(str, options)])


def test_mapping_keeps_genbank_description_that_only_starts_with_id(tmp_path):
    source = tmp_path / "in.gb"
    output = tmp_path / "out.fa"
    mapping = tmp_path / "map.tsv"
    record = SeqRecord(
        Seq("ACG"),
        id="cat",
        name="cat",
        description="catalog entry",
        annotations={"molecule_type": "DNA"},
    )
    Bio.SeqIO.write(record, source, "genbank")
    mapping.write_bytes(b"old_name\tnew_name\ncat\tnew\n")
    assert _run_label(source, output, "-if", "genbank", "--mapping-in", mapping) == 0
    assert output.read_text() == ">new catalog entry\nACG\n"


def test_mapping_cli_preserves_descriptions_and_roundtrips_ids(tmp_path):
    source = tmp_path / "in.fa"
    output = tmp_path / "out.fa"
    mapping = tmp_path / "map.tsv"
    source.write_bytes(b">  cat\t cat info\nACG\n>dog|1 other\nT\n")
    mapping.write_bytes('old_name\tnew_name\ncat\t"猫""2"\n'.encode())
    assert _run_label(source, output, "--mapping-in", mapping) == 0
    assert (
        output.read_text(encoding="utf-8")
        == '>  猫"2\t cat info\nACG\n>dog|1 other\nT\n'
    )

    mapping.write_bytes('old_name\tnew_name\n"猫""2"\tcat\n'.encode())
    restored = tmp_path / "restored.fa"
    assert _run_label(output, restored, "--mapping_in", mapping) == 0
    assert restored.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")


def test_mapping_cli_allows_edits_to_resolve_intermediate_ids(tmp_path):
    source = tmp_path / "in.fa"
    output = tmp_path / "out.fa"
    mapping = tmp_path / "map.tsv"
    exported = tmp_path / "export.tsv"
    source.write_bytes(b">a\nACG\n>b\nT\n>b_1 kept\nA\n>x\nG\n")
    mapping.write_bytes(b"old_name\tnew_name\na\tb\nx\tx long\n")
    result = _run_label(
        source,
        output,
        "--mapping_in",
        mapping,
        "--mapping-out",
        exported,
        "--replace_chars",
        " --_",
        "--clip_len",
        "4",
        "--unique",
        "yes",
    )
    assert result == 0
    assert output.read_text() == ">b_2\nACG\n>b_3\nT\n>b_1 kept\nA\n>x_lo\nG\n"
    assert exported.read_bytes() == (
        b"old_name\tnew_name\na\tb_2\nb\tb_3\nb_1\tb_1\nx\tx_lo\n"
    )


def test_malformed_mapping_cli_preserves_both_outputs(tmp_path, capsys):
    source = tmp_path / "in.fa"
    output = tmp_path / "out.fa"
    mapping = tmp_path / "map.tsv"
    exported = tmp_path / "export.tsv"
    source.write_bytes(b">cat details\nACG\n")
    mapping.write_bytes(b'old_name\tnew_name\ncat\t"new"junk\n')
    output.write_bytes(b"old sequences")
    exported.write_bytes(b"old mapping")
    result = _run_label(
        source, output, "--mapping-in", mapping, "--mapping_out", exported
    )
    assert result == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "mapping" in captured.err
    assert output.read_bytes() == b"old sequences"
    assert exported.read_bytes() == b"old mapping"
