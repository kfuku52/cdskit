"""
Tests for cdskit/util.py utility functions.
"""

import bz2
import gzip
import io
import os
import struct
from pathlib import Path

import pytest
import numpy as np

import Bio.SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqFeature import FeatureLocation, SeqFeature

from cdskit import util
from cdskit.sequence_io import open_text


class TestReadSeqs:
    """Tests for read_seqs function."""

    @pytest.fixture
    def tracked_input(self, tmp_path, monkeypatch):
        path = tmp_path / "input"
        opened = []
        real_open = open

        def track_open(file, *args, **kwargs):
            stream = real_open(file, *args, **kwargs)
            if file in (path, str(path), os.fsencode(path)):
                # Keep handles alive so garbage collection cannot hide a leak.
                opened.append(stream)
            return stream

        monkeypatch.setattr("builtins.open", track_open)
        yield path, opened
        for stream in opened:
            stream.close()

    @pytest.mark.parametrize(
        "seqformat", ["tab", "genbank", "phylip", "nexus", "seqxml"]
    )
    def test_named_input_closes_after_read(self, tracked_input, seqformat):
        path, opened = tracked_input
        record = SeqRecord(Seq("ACGT"), id="one", annotations={"molecule_type": "DNA"})
        with path.open("wb" if seqformat == "seqxml" else "w") as stream:
            Bio.SeqIO.write([record], stream, seqformat)

        (result,) = util.read_seqs(path, seqformat)
        assert (result.id, str(result.seq)) == ("one", "ACGT")
        assert opened and all(stream.closed for stream in opened)

    @pytest.mark.parametrize("filename", [str, os.fsencode])
    def test_named_input_closes_early_without_iterator_context(
        self, tracked_input, monkeypatch, filename
    ):
        path, opened = tracked_input
        path.write_text("one\tATG\ntwo\tCCA\n", encoding="ascii")
        parse = Bio.SeqIO.parse

        def plain_iterator(source, seqformat):
            return (record for record in parse(source, seqformat))

        monkeypatch.setattr(Bio.SeqIO, "parse", plain_iterator)
        records = util._seq_iterator(filename(path), "tab")
        assert next(records).id == "one"
        assert not opened[0].closed
        records.close()
        assert opened[0].closed

    @pytest.mark.parametrize("chunked", [False, True])
    def test_reader_closes_iterator_on_limit_or_chunk_close(
        self, tracked_input, monkeypatch, chunked
    ):
        path, opened = tracked_input
        path.write_text("one\tATG\ntwo\tCCA\n", encoding="ascii")
        # Retain the iterator to catch cleanup that depends on finalization.
        records = util._seq_iterator(path, "tab")
        monkeypatch.setattr(util, "_seq_iterator", lambda *_: records)
        if chunked:
            chunks = util.iter_seq_chunks(path, "tab", max_chunk_records=1)
            assert next(chunks)[0].id == "one"
            chunks.close()
        else:
            monkeypatch.setenv("CDSKIT_MAX_SEQUENCE_RECORDS", "1")
            with pytest.raises(ValueError, match="exceeds 1 sequence records"):
                util.read_seqs(path, "tab")
        assert opened[0].closed

    @pytest.mark.parametrize(
        ("seqformat", "data"), [("tab", b"one\tACGT\nbad line\n"), ("twobit", b"")]
    )
    def test_named_input_closes_on_parse_error(self, tracked_input, seqformat, data):
        path, opened = tracked_input
        path.write_bytes(data)
        with path.open("rb" if seqformat == "twobit" else "r") as stream:
            with pytest.raises(ValueError) as expected:
                list(Bio.SeqIO.parse(stream, seqformat))
        with pytest.raises(type(expected.value)) as caught:
            util.read_seqs(path, seqformat)
        assert str(caught.value) == str(expected.value)
        assert opened and all(stream.closed for stream in opened)

    @pytest.mark.parametrize("chunked", [False, True])
    def test_named_twobit_sequence_survives_close(self, tracked_input, chunked):
        path, opened = tracked_input
        # One indexed sequence at byte 24, no N or mask blocks, packed ACGT.
        path.write_bytes(
            struct.pack(
                ">4IB3s5IB", 0x1A412743, 0, 1, 0, 3, b"one", 24, 4, 0, 0, 0, 0x9C
            )
        )
        if chunked:
            ((result,),) = list(util.iter_seq_chunks(path, "twobit"))
        else:
            (result,) = util.read_seqs(path, "twobit")
        assert opened and all(stream.closed for stream in opened)
        assert (result.id, str(result.seq)) == ("one", "ACGT")

    @pytest.mark.parametrize("reader", [util.read_seqs, util.iter_seq_chunks])
    @pytest.mark.parametrize(
        ("id_length", "records", "message"),
        [
            (1, 1, "identifier exceeds 1 characters"),
            (3, 1, "exceeds 1 sequence records"),
            (3, 2, "exceeds 7 residues"),
        ],
    )
    def test_twobit_limits_before_loading_bases(
        self, tracked_input, monkeypatch, reader, id_length, records, message
    ):
        path, opened = tracked_input
        path.touch()
        monkeypatch.setenv("CDSKIT_MAX_SEQUENCE_ID_LENGTH", str(id_length))
        monkeypatch.setenv("CDSKIT_MAX_SEQUENCE_RECORDS", str(records))
        monkeypatch.setenv("CDSKIT_MAX_SEQUENCE_RESIDUES", "7")

        def parse(stream, seqformat):
            if stream.read(0) != b"":
                raise Bio.StreamModeError("Expected binary input")
            # Like lazy TwoBit data, the length is known. Reading the bases fails.
            first = SeqRecord(Seq("ACGT"), id="a")
            second = SeqRecord(Seq(None, length=4), id="two")
            return iter((first, second))

        monkeypatch.setattr(Bio.SeqIO, "parse", parse)
        with pytest.raises(ValueError, match=message):
            list(reader(path, "twobit"))
        assert opened and all(stream.closed for stream in opened)

    def test_tab_stream_and_stdin_stay_open(self, monkeypatch):
        stream = io.StringIO("one\tATG\ntwo\tCCA\n")
        records = util._seq_iterator(stream, "tab")
        assert next(records).id == "one"
        records.close()
        assert not stream.closed

        stream.seek(0)
        monkeypatch.setattr("sys.stdin", stream)
        assert [r.id for r in util.read_seqs("-", "tab")] == ["one", "two"]
        assert not stream.closed

    def test_seqio_errors_are_preserved(self, tmp_path):
        missing = tmp_path / "missing"
        with pytest.raises(ValueError, match="Unknown format"):
            util.read_seqs(missing, "unknown")
        with pytest.raises(FileNotFoundError) as error:
            util.read_seqs(missing, "tab")
        assert error.value.filename == str(missing)

        stream = io.StringIO()
        with pytest.raises(Bio.StreamModeError):
            util.read_seqs(stream, "twobit")
        assert not stream.closed

    @pytest.mark.parametrize("seqformat", ["fasta", "fasta-2line"])
    @pytest.mark.parametrize(
        "compress", [bytes, gzip.compress, bz2.compress], ids=["plain", "gzip", "bzip2"]
    )
    @pytest.mark.parametrize("chunked", [False, True])
    def test_named_fasta_pipe(
        self, tmp_path, monkeypatch, seqformat, compress, chunked
    ):
        # Leave the path absent so a regular-file check would bypass open_text.
        path = tmp_path / "input"
        pipe = io.BytesIO(compress(b">one\nATG\n>two\nCCA\n"))
        pipe.name = str(path)
        monkeypatch.setattr(pipe, "seekable", lambda: False)
        opened = []

        def open_pipe(filename, mode):
            opened.append((filename, mode))
            return pipe

        monkeypatch.setattr(Path, "open", open_pipe)
        if chunked:
            chunks = util.iter_seq_chunks(str(path), seqformat, max_chunk_records=1)
            records = [record for chunk in chunks for record in chunk]
        else:
            records = util.read_seqs(path, seqformat)
        assert [(r.id, str(r.seq)) for r in records] == [("one", "ATG"), ("two", "CCA")]
        assert opened == [(path, "rb")]
        assert pipe.closed

    def test_missing_fasta_path(self, tmp_path):
        path = tmp_path / "missing.fa"
        with pytest.raises(FileNotFoundError) as error:
            util.read_seqs(path, "fasta")
        assert error.value.filename == str(path)

    def test_fasta_text_stream_stays_open(self, monkeypatch):
        stream = io.StringIO(">one\nATG\n")
        assert util.read_seqs(stream, "fasta")[0].id == "one"
        assert not stream.closed

        stream.seek(0)
        monkeypatch.setattr("sys.stdin", stream)
        chunks = list(util.iter_seq_chunks("-", "fasta-2line"))
        assert str(chunks[0][0].seq) == "ATG"
        assert not stream.closed

    @pytest.mark.parametrize("suffix", [".fa", ".fa.gz", ".fa.bz2"])
    def test_valid_empty_sequence_file(self, tmp_path, suffix):
        path = tmp_path / f"empty{suffix}"
        with open_text(path, "wt"):
            pass
        assert util.read_seqs(path, "fasta") == []

    @pytest.mark.parametrize(("suffix", "codec"), [("gz", gzip), ("bz2", bz2)])
    def test_compressed_text_roundtrip(self, tmp_path, suffix, codec):
        path = tmp_path / f"input.fa.{suffix}"
        header = ">café\r\n"
        sequence = "ATG" * 10_000 + "\r\n"
        text = header + sequence
        with open_text(path, "wt", encoding="utf-8-sig", newline="") as stream:
            stream.write(text)
        assert codec.decompress(path.read_bytes()) == text.encode("utf-8-sig")
        with open_text(path, encoding="utf-8-sig", newline="") as stream:
            assert stream.readline() == header
            offset = stream.tell()
            assert stream.read() == sequence
            stream.seek(offset)
            assert stream.read(3) == "ATG"
            stream.seek(0, 2)
            assert stream.read() == ""
            stream.seek(0)
            assert stream.read() == text

    def test_rejects_excessively_long_sequence_identifier(
        self,
        temp_dir,
        monkeypatch,
    ):
        fasta_path = temp_dir / "long-id.fasta"
        fasta_path.write_text(">identifier-too-long\nATG\n", encoding="utf-8")
        monkeypatch.setenv("CDSKIT_MAX_SEQUENCE_ID_LENGTH", "8")

        with pytest.raises(ValueError, match="identifier exceeds 8 characters"):
            util.read_seqs(str(fasta_path), "fasta")


class TestThreadHelpers:
    """Tests for thread-related utility helpers."""

    def test_resolve_threads_default_and_auto(self, monkeypatch):
        assert util.resolve_threads(None) == 1
        monkeypatch.delattr(util.os, "sched_getaffinity", raising=False)
        monkeypatch.delattr(util.os, "process_cpu_count", raising=False)
        monkeypatch.setattr(util.os, "cpu_count", lambda: 7)
        assert util.resolve_threads(0) == 7

    def test_resolve_threads_rejects_negative(self):
        with pytest.raises(ValueError) as exc_info:
            util.resolve_threads(-1)
        assert "--threads should be >= 0" in str(exc_info.value)

    def test_parallel_map_ordered_keeps_input_order(self):
        items = [5, 3, 1, 4, 2]
        result = util.parallel_map_ordered(
            items=items, worker=lambda x: x * 2, threads=3
        )
        assert result == [10, 6, 2, 8, 4]

    def test_process_pool_selection_uses_total_residues_not_record_count(self):
        few_long = [SeqRecord(Seq("A" * 80), id="a"), SeqRecord(Seq("C" * 80), id="b")]
        many_short = [SeqRecord(Seq("ATG"), id=str(i)) for i in range(100)]

        assert util.should_use_process_pool(
            few_long,
            threads=4,
            min_total_residues=100,
        )
        assert not util.should_use_process_pool(
            many_short,
            threads=4,
            min_total_residues=1_000,
        )

    def test_iter_seq_chunks_preserves_order_and_bounds_memory(self, temp_dir):
        fasta_path = temp_dir / "chunked.fasta"
        Bio.SeqIO.write(
            [SeqRecord(Seq("ATG" * 4), id=f"seq{i}", description="") for i in range(5)],
            str(fasta_path),
            "fasta",
        )

        chunks = list(
            util.iter_seq_chunks(
                str(fasta_path),
                "fasta",
                max_chunk_records=2,
                max_chunk_residues=24,
            )
        )

        assert [len(chunk) for chunk in chunks] == [2, 2, 1]
        assert [record.id for chunk in chunks for record in chunk] == [
            "seq0",
            "seq1",
            "seq2",
            "seq3",
            "seq4",
        ]


class TestSafeRegex:
    def test_accepts_common_grouping_and_alternation(self):
        compiled = util.compile_safe_regex(r"^(?:alpha|beta)-\d+$")
        assert compiled.search("alpha-42")

    @pytest.mark.parametrize(
        "pattern",
        [
            r"(a+)+$",
            r"(a|aa)+$",
            r"(a?)*$",
            r"(.*)\1$",
        ],
    )
    def test_rejects_backtracking_prone_patterns(self, pattern):
        with pytest.raises(ValueError, match="potentially unsafe"):
            util.compile_safe_regex(pattern)


class TestReadItemPerLineFile:
    """Tests for read_item_per_line_file function."""

    def test_strips_whitespace_around_each_item(self, temp_dir):
        path = temp_dir / "items_whitespace.txt"
        path.write_text(" alpha \n\tbeta\t\n\n gamma\n")
        assert util.read_item_per_line_file(str(path)) == ["alpha", "beta", "gamma"]


class TestWriteSeqs:
    """Tests for write_seqs function."""

    @pytest.mark.parametrize("seqformat", ["fasta", "fasta-2line"])
    @pytest.mark.parametrize("transformed", [False, True])
    @pytest.mark.parametrize(
        ("suffix", "decompress"),
        [("", bytes), (".gz", gzip.decompress), (".bz2", bz2.decompress)],
        ids=["plain", "gzip", "bzip2"],
    )
    def test_named_fasta_utf8_roundtrip(
        self, tmp_path, monkeypatch, seqformat, transformed, suffix, decompress
    ):
        # Simulate an ASCII locale for text files opened without an encoding.
        real_open = open

        def ascii_open(file, mode="r", *args, **kwargs):
            if mode in ("r", "rt", "w", "wt"):
                kwargs.setdefault("encoding", "ascii")
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", ascii_open)
        path = tmp_path / f"output.fa{suffix}"
        first_line = "ATG" * 20
        records = [
            SeqRecord(Seq(first_line + "cTa"), id="猫", description="猫 café"),
            SeqRecord(Seq("G-T"), id="dog", description=""),
        ]
        if transformed:
            util.write_transformed_seqs(records, SeqRecord.upper, str(path), seqformat)
        else:
            util.write_seqs(records, path, seqformat)

        wrap = "\n" if seqformat == "fasta" else ""
        tail = "CTA" if transformed else "cTa"
        expected = f">猫 café\n{first_line}{wrap}{tail}\n>dog\nG-T\n"
        expected_bytes = expected.replace("\n", os.linesep).encode("utf-8")
        assert decompress(path.read_bytes()) == expected_bytes

        expected_records = [("猫", first_line + tail), ("dog", "G-T")]
        parsed = util.read_seqs(path, seqformat)
        assert [(r.id, str(r.seq)) for r in parsed] == expected_records

        chunks = util.iter_seq_chunks(str(path), seqformat, max_chunk_records=1)
        assert [[(r.id, str(r.seq)) for r in chunk] for chunk in chunks] == [
            [record] for record in expected_records
        ]

    @pytest.mark.parametrize("seqformat", ["fasta", "fasta-2line"])
    def test_failed_write_preserves_existing_output(
        self, temp_dir, monkeypatch, seqformat
    ):
        fasta_path = temp_dir / "output.fasta"
        fasta_path.write_bytes(b"sentinel\r\n")
        records = [SeqRecord(Seq("ATGAAATGA"), id="seq1", description="")]

        def fail_after_partial_write(records, stream, seqformat):
            del records, seqformat
            stream.write(">partial\nATG\n")
            raise RuntimeError("simulated writer failure")

        monkeypatch.setattr(util.Bio.SeqIO, "write", fail_after_partial_write)

        with pytest.raises(RuntimeError, match="simulated writer failure"):
            util.write_seqs(records, str(fasta_path), seqformat)

        assert fasta_path.read_bytes() == b"sentinel\r\n"
        assert list(temp_dir.iterdir()) == [fasta_path]

    @pytest.mark.parametrize("seqformat", ["fasta", "fasta-2line"])
    def test_late_transform_rolls_back(self, tmp_path, seqformat):
        path = tmp_path / "output.fa"
        path.write_bytes(b"original\r\n")
        records = [
            SeqRecord(Seq("ATG"), id="猫", description=""),
            SeqRecord(Seq("TGA"), id="bad", description=""),
        ]

        def transform(record):
            if record.id == "bad":
                raise ValueError("late transform failure")
            return record

        with pytest.raises(ValueError, match="late transform failure"):
            util.write_transformed_seqs(records, transform, str(path), seqformat)

        assert path.read_bytes() == b"original\r\n"
        assert list(tmp_path.iterdir()) == [path]


class TestStopIfNotMultipleOfThree:
    """Tests for stop_if_not_multiple_of_three function."""

    def test_mixed_sequences(self):
        """Test with mix of valid and invalid sequences."""
        records = [
            SeqRecord(Seq("ATGAAA"), id="seq1"),  # 6 nt - valid
            SeqRecord(Seq("ATGAA"), id="seq2"),  # 5 nt - invalid
        ]
        with pytest.raises(ValueError):
            util.stop_if_not_multiple_of_three(records)


class TestStopIfNotAligned:
    """Tests for stop_if_not_aligned function."""

    def test_unaligned_sequences(self):
        """Test with sequences of different lengths."""
        records = [
            SeqRecord(Seq("ATGAAA"), id="seq1"),
            SeqRecord(Seq("ATG"), id="seq2"),
        ]
        with pytest.raises(ValueError) as exc_info:
            util.stop_if_not_aligned(records)
        assert "not identical" in str(exc_info.value)


class TestStopIfNotDna:
    """Tests for stop_if_not_dna function."""

    def test_rejects_rna_sequences(self):
        records = [
            SeqRecord(Seq("AUGAAATGA"), id="seq1"),
            SeqRecord(Seq("ATGaaauaa"), id="seq2"),
        ]
        with pytest.raises(ValueError) as exc_info:
            util.stop_if_not_dna(records, label="--seqfile")
        assert "DNA-only input is required" in str(exc_info.value)
        assert "seq1,seq2" in str(exc_info.value)

    def test_rejects_non_dna_letters(self):
        records = [
            SeqRecord(Seq("ATGPPP"), id="seq_bad"),
            SeqRecord(Seq("ATGAAA"), id="seq_ok"),
        ]
        with pytest.raises(ValueError) as exc_info:
            util.stop_if_not_dna(records, label="--seqfile")
        assert "DNA-only input is required" in str(exc_info.value)
        assert "seq_bad" in str(exc_info.value)
        assert "P" in str(exc_info.value)


class TestStopIfNotProtein:
    """Tests for stop_if_not_protein function."""

    def test_rejects_invalid_protein_letters(self):
        records = [
            SeqRecord(Seq("MK1"), id="bad1"),
            SeqRecord(Seq("QQQ"), id="ok1"),
        ]
        with pytest.raises(ValueError) as exc_info:
            util.stop_if_not_protein(records, label="--seqfile")
        assert "Protein-only input is required" in str(exc_info.value)
        assert "bad1" in str(exc_info.value)
        assert "1" in str(exc_info.value)


class TestStopIfNotSeqtype:
    """Tests for stop_if_not_seqtype function."""

    def test_rejects_unknown_seqtype(self):
        records = [SeqRecord(Seq("ATG"), id="seq1")]
        with pytest.raises(ValueError) as exc_info:
            util.stop_if_not_seqtype(records=records, seqtype="rna", label="--seqfile")
        assert "Invalid --seq_type" in str(exc_info.value)


class TestStopIfInvalidCodontable:
    def test_rejects_invalid_codontable(self):
        with pytest.raises(ValueError) as exc_info:
            util.stop_if_invalid_codontable(999)
        assert "Invalid --codon_table" in str(exc_info.value)


class TestGetSeqname:
    """Tests for get_seqname function."""

    def test_builds_name_from_multiple_annotation_fields(self):
        record = SeqRecord(Seq("ATG"), id="r1")
        record.annotations["organism"] = "Homo sapiens"
        record.annotations["accessions"] = ["ABC123", "DEF456"]
        result = util.get_seqname(record, "organism_accessions")
        assert result == "Homo_sapiens_ABC123"

    def test_raises_for_unknown_annotation_key(self):
        record = SeqRecord(Seq("ATG"), id="r2")
        record.annotations["organism"] = "Homo sapiens"
        with pytest.raises(ValueError) as exc_info:
            util.get_seqname(record, "organism_unknown")
        assert "Invalid --seq_name_format element (unknown)" in str(exc_info.value)

    def test_bracketed_annotation_key_can_contain_underscore(self):
        record = SeqRecord(Seq("ATG"), id="r3")
        record.annotations = {"molecule_type": "DNA", "organism": "Homo sapiens"}
        assert (
            util.get_seqname(record, "[molecule_type]_organism") == "DNA_Homo_sapiens"
        )

    @pytest.mark.parametrize("seqnamefmt", ["[molecule_type_organism", ""])
    def test_rejects_malformed_bracket_syntax(self, seqnamefmt):
        record = SeqRecord(Seq("ATG"), id="r4")
        with pytest.raises(ValueError, match="Invalid --seq_name_format syntax"):
            util.get_seqname(record, seqnamefmt)


class TestReplaceSeq2Cds:
    """Tests for replace_seq2cds function."""

    def test_replaces_sequence_with_cds_feature(self):
        record = SeqRecord(Seq("AAATGCCCCTTT"), id="cds_record")
        record.features = [
            SeqFeature(FeatureLocation(3, 9), type="CDS"),
        ]
        result = util.replace_seq2cds(record)
        assert result is not None
        assert str(result.seq) == "TGCCCC"

    def test_returns_none_when_no_cds_feature(self):
        record = SeqRecord(Seq("AAATGCCCCTTT"), id="no_cds_record")
        record.features = []
        result = util.replace_seq2cds(record)
        assert result is None

    @pytest.mark.parametrize(
        "strand,exception,expected",
        [
            (1, "(pos:7..9,aa:Sec)", "(pos:4..6,aa:Sec)"),
            (-1, "(pos:complement(7..9),aa:Sec)", "(pos:1..3,aa:Sec)"),
        ],
    )
    def test_cds_coordinate_qualifiers_and_references_are_not_left_on_genome(
        self, strand, exception, expected
    ):
        from Bio.SeqFeature import Reference

        record = SeqRecord(Seq("AAATGCCCCTTT"), id="cds_record")
        reference = Reference()
        reference.title = "Original reference"
        reference.location = [FeatureLocation(0, 12)]
        record.annotations = {
            "molecule_type": "DNA",
            "references": [reference],
            "contig": "join(old:1..12)",
        }
        record.features = [
            SeqFeature(
                FeatureLocation(3, 9, strand=strand),
                type="CDS",
                qualifiers={"transl_except": [exception]},
            )
        ]
        extracted = util.replace_seq2cds(record)
        assert extracted.features[0].qualifiers["transl_except"] == [expected]
        assert "contig" not in extracted.annotations
        assert extracted.annotations["references"][0].title == "Original reference"
        assert extracted.annotations["references"][0].location == []
        assert reference.location == [FeatureLocation(0, 12)]

    @pytest.mark.parametrize("strand", [1, -1])
    @pytest.mark.parametrize("joined", [False, True])
    def test_extraction_rebases_features_and_letter_annotations(self, strand, joined):
        from Bio.SeqFeature import CompoundLocation

        record = SeqRecord(Seq("AAATGCCCCTTT"), id="cds_record")
        record.annotations = {"molecule_type": "DNA", "topology": "circular"}
        record.letter_annotations["phred_quality"] = list(range(len(record)))
        location = FeatureLocation(3, 9, strand=strand)
        if joined:
            parts = [
                FeatureLocation(0, 3, strand=strand),
                FeatureLocation(6, 9, strand=strand),
            ]
            location = CompoundLocation(parts if strand == 1 else parts[::-1])
        cds = SeqFeature(location, type="CDS", qualifiers={"gene": ["example"]})
        record.features = [SeqFeature(FeatureLocation(0, 12), type="source"), cds]
        expected = cds.extract(record)
        extracted = util.replace_seq2cds(record)
        assert extracted.seq == expected.seq
        assert extracted.letter_annotations == expected.letter_annotations
        assert len(extracted.features) == 1
        assert extracted.features[0].location == FeatureLocation(
            0, len(expected), strand=1
        )
        assert extracted.features[0].extract(extracted).seq == expected.seq
        assert extracted.features[0].qualifiers == cds.qualifiers
        assert extracted.annotations["topology"] == "linear"
        assert str(record.seq) == "AAATGCCCCTTT"
        assert record.features[1].location == location


class TestReadGff:
    """Tests for read_gff function."""

    def test_single_record_gff_is_returned_as_1d_array(self, temp_dir):
        """Single non-header line should still produce length-1 structured array."""
        path = temp_dir / "single.gff"
        path.write_text("##gff-version 3\nseq1\tsource\tgene\t1\t10\t.\t+\t.\tID=g1\n")
        result = util.read_gff(str(path))
        assert len(result["data"]) == 1
        assert result["data"][0]["seqid"] == "seq1"

    def test_read_gff_preserves_long_attributes(self, temp_dir):
        path = temp_dir / "long_attr.gff"
        long_attr = "ID=" + ("A" * 700)
        path.write_text(
            f"##gff-version 3\nseq1\tsource\tgene\t1\t10\t.\t+\t.\t{long_attr}\n"
        )
        result = util.read_gff(str(path))
        assert len(result["data"]) == 1
        assert result["data"][0]["attributes"] == long_attr

    def test_read_gff_counts_unique_decoded_sequence_ids(self, tmp_path, capsys):
        path = tmp_path / "ids.gff"
        path.write_text(
            "chr雪\tsrc\tgene\t1\t3\t.\t+\t.\tID=g1\n"
            "chr雪\0\tsrc\tgene\t4\t6\t.\t+\t.\tID=g2\n",
            encoding="utf-8",
        )
        data = util.read_gff(path)["data"]
        assert data["seqid"].tolist() == ["chr雪", "chr雪"]
        assert data.dtype["seqid"].itemsize == 20
        assert capsys.readouterr().err.splitlines()[-1] == (
            "Number of input GFF unique seqids: 1"
        )

    def test_strips_fields_before_sizing_and_keeps_escapes(self, tmp_path, capsys):
        path = tmp_path / "fields.gff"
        path.write_text(
            "  ##gff-version 3  \n"
            " chr%20雪 \t src \t gene \t +01 \t 7 \t 2.5 \t - \t 0 \t ID=a%3Bb \n"
            " ### \n"
            "chr 雪\t\tCDS\t2\t7\t.\t+\t.\tID=c\n"
            "  ##FASTA\n>chr\n",
            encoding="utf-8",
        )
        result = util.read_gff(path)
        assert result["header"] == ["##gff-version 3", "###"]
        assert result["group_boundaries"] == [1]
        data = result["data"]
        assert data.tolist() == [
            ("chr%20雪", "src", "gene", 1, 7, "2.5", "-", "0", "ID=a%3Bb"),
            ("chr 雪", "", "CDS", 2, 7, ".", "+", ".", "ID=c"),
        ]
        widths = ("U7", "U3", "U4", "i8", "i8", "U3", "U1", "U1", "U8")
        assert data.dtype == np.dtype(list(zip(util.GFF_COLUMNS, widths, strict=True)))
        assert capsys.readouterr().err == (
            "Number of input GFF header lines: 2\n"
            "Number of input GFF records: 2\n"
            "Number of input GFF unique seqids: 2\n"
        )

    @pytest.mark.parametrize(
        ("row", "problem"),
        [
            (
                "s\tsrc\tgene\t1\t9\t.\t+\t.\t",
                "should contain exactly 9 tab-separated fields",
            ),
            (
                "s\tsrc\tgene\tx\t9\t.\t+\t.\tID=g\textra",
                "should contain exactly 9 tab-separated fields",
            ),
            (
                "s\tsrc\tgene\tbad\t9\t.\t+\t.\tID=g",
                "has a non-integer start or end coordinate",
            ),
            (
                "s\tsrc\tgene\t1\tbad\t.\t+\t.\tID=g",
                "has a non-integer start or end coordinate",
            ),
        ],
    )
    def test_malformed_row_reports_physical_line(self, tmp_path, capsys, row, problem):
        path = tmp_path / "bad.gff"
        path.write_text("##gff-version 3\n\ns\tsrc\tgene\t1\t2\t.\t+\t.\tID=a\n" + row)
        with pytest.raises(ValueError) as error:
            util.read_gff(path)
        assert str(error.value) == f"GFF line 4 {problem}."
        assert capsys.readouterr().err == ""

    def test_group_delimiter_roundtrip_preserves_feature_boundary(self, tmp_path):
        source = tmp_path / "grouped.gff"
        output = tmp_path / "roundtrip.gff"
        content = (
            "##gff-version 3\n"
            "seq1\tsrc\tgene\t1\t3\t.\t+\t.\tID=g1\n"
            "###\n"
            "seq1\tsrc\tgene\t4\t6\t.\t+\t.\tID=g2\n"
        )
        source.write_text(content, encoding="utf-8")
        util.write_gff(util.read_gff(source), output)
        assert output.read_text(encoding="utf-8") == content


class TestWriteGff:
    """Tests for write_gff function."""

    def test_write_preserves_nonstandard_numpy_scalar_formatting(self, tmp_path):
        dtype = [
            (name, "f4" if name == "score" else kind) for name, kind in util.GFF_DTYPE
        ]
        data = np.array(
            [("s", "src", "gene", 1, 9, 0.1, "+", ".", "ID=a")], dtype=dtype
        )
        output = tmp_path / "float32.gff"
        util.write_gff({"header": [], "data": data}, output)
        assert output.read_text() == "s\tsrc\tgene\t1\t9\t0.1\t+\t.\tID=a\n"

    def test_write_and_read_roundtrip(self, temp_dir):
        out_path = temp_dir / "roundtrip.gff"
        dtype = [
            ("seqid", "U100"),
            ("source", "U100"),
            ("type", "U100"),
            ("start", "i4"),
            ("end", "i4"),
            ("score", "U100"),
            ("strand", "U10"),
            ("phase", "U10"),
            ("attributes", "U500"),
        ]
        data = np.array(
            [
                ("seq1", "src", "gene", 1, 100, ".", "+", ".", "ID=g1"),
                ("seq1", "src", "CDS", 10, 90, ".", "+", "0", "ID=c1"),
            ],
            dtype=dtype,
        )
        gff = {"header": ["##gff-version 3"], "data": data}

        util.write_gff(gff, str(out_path))
        reread = util.read_gff(str(out_path))
        assert reread["header"] == ["##gff-version 3"]
        assert len(reread["data"]) == 2
        assert reread["data"].tolist() == data.tolist()


class TestCoordinates2Ranges:
    """Tests for coordinates2ranges function."""

    def test_empty_coordinates(self):
        """Test with empty list."""
        coords = []
        result = util.coordinates2ranges(coords)
        assert result == []

    def test_multiple_ranges(self):
        """Test with multiple separate ranges."""
        coords = [1, 5, 6, 7, 20]
        result = util.coordinates2ranges(coords)
        assert result == [(1, 1), (5, 7), (20, 20)]
