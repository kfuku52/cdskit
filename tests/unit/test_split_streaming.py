"""Bounded codon-position copies and multi-output compatibility."""

import sys
import weakref

import Bio.SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import SeqFeature, SimpleLocation
from Bio.SeqRecord import SeqRecord
import pytest

from cdskit import split


def annotated_record(sequence="ATGAAACCC", seq_id="record"):
    return SeqRecord(
        Seq(sequence),
        id=seq_id,
        name=seq_id,
        description="annotated DNA",
        dbxrefs=["example:record"],
        features=[SeqFeature(SimpleLocation(0, len(sequence)), type="CDS")],
        annotations={"molecule_type": "DNA", "date": "01-JAN-2000"},
        letter_annotations={"phred_quality": [30] * len(sequence)},
    )


@pytest.mark.parametrize("sequence", ["ATGAAACCC", ""])
def test_public_split_preserves_metadata_and_source_sequence(sequence):
    original = annotated_record(sequence)

    result = split.split_record_by_codon_position(original)

    assert isinstance(result, tuple)
    assert len(result) == 3
    assert len({id(record) for record in result}) == 3
    for position, record in enumerate(result):
        assert str(record.seq) == sequence[position::3]
        assert record.id == original.id
        assert record.name == original.name
        assert record.description == original.description
        assert record.dbxrefs == original.dbxrefs
        assert record.annotations == original.annotations
        if sequence:
            assert record.features == []
            assert record.letter_annotations == {}
        else:
            assert record.features == original.features
            assert record.letter_annotations == original.letter_annotations
    assert str(original.seq) == sequence
    assert len(original.features) == 1


def test_main_releases_fasta_records_during_write(tmp_path, mock_args, monkeypatch):
    originals = [annotated_record(seq_id=f"record{i}") for i in range(5)]
    monkeypatch.setattr(split, "iter_seq_chunks", lambda **kwargs: iter([originals]))
    previous_refs = []
    calls = []
    write_seqs = Bio.SeqIO.write

    def inspect_write(records, outfile, outseqformat):
        assert all(reference() is None for reference in previous_refs)
        position = len(calls)
        calls.append(position)

        def inspect_records():
            for original, projected in zip(originals, records, strict=True):
                assert all(reference() is None for reference in previous_refs[:-1])
                assert str(projected.seq) == str(original.seq)[position::3]
                assert projected.annotations == original.annotations
                assert projected.description == original.description
                assert projected.features == []
                assert projected.letter_annotations == {}
                previous_refs.append(weakref.ref(projected))
                yield projected

        return write_seqs(inspect_records(), outfile, outseqformat)

    monkeypatch.setattr(Bio.SeqIO, "write", inspect_write)
    split.split_main(
        mock_args(seqfile=str(tmp_path / "input.fa"), prefix=str(tmp_path / "out"))
    )

    assert calls == [0, 1, 2]
    assert all(reference() is None for reference in previous_refs)
    assert all(len(record.features) == 1 for record in originals)
    assert all(record.annotations["molecule_type"] == "DNA" for record in originals)


@pytest.mark.parametrize("outseqformat", ["fasta", "fasta-2line"])
def test_main_releases_input_batches_before_eof(
    tmp_path, mock_args, monkeypatch, outseqformat
):
    refs = []

    def chunks(**kwargs):
        for i in range(5):
            assert all(ref() is None for ref in refs[:-1])
            record = annotated_record(seq_id=f"record{i}")
            refs.append(weakref.ref(record))
            yield [record]

    monkeypatch.setattr(split, "iter_seq_chunks", chunks)
    split.split_main(mock_args(prefix=str(tmp_path / "out"), outseqformat=outseqformat))

    assert len(refs) == 5
    assert all(ref() is None for ref in refs)


def test_length_validation_leaves_unrelated_stderr_visible(
    tmp_path, mock_args, write_fasta, monkeypatch, capsys
):
    source = write_fasta(tmp_path / "input.fa", [("valid", "ATG")])
    validate = split.stop_if_not_multiple_of_three

    def validate_with_message(*args, **kwargs):
        sys.stderr.write("unrelated diagnostic\n")
        validate(*args, **kwargs)

    monkeypatch.setattr(split, "stop_if_not_multiple_of_three", validate_with_message)
    split.split_main(mock_args(seqfile=str(source), prefix=str(tmp_path / "out")))

    assert capsys.readouterr().err.startswith("unrelated diagnostic\n")


@pytest.mark.parametrize(
    "outseqformat", ["fasta", "fasta-2line", "tab", "phylip", "clustal", "genbank"]
)
def test_main_output_bytes_match_public_split_for_sequence_and_alignment_formats(
    tmp_path, mock_args, capsys, outseqformat
):
    source = tmp_path / "input.gb"
    originals = [annotated_record(), annotated_record("CCC---ATG", "second")]
    Bio.SeqIO.write(originals, source, "genbank")
    prefix = str(tmp_path / "result")

    split.split_main(
        mock_args(
            seqfile=str(source),
            inseqformat="genbank",
            outseqformat=outseqformat,
            prefix=prefix,
        )
    )

    loaded = list(Bio.SeqIO.parse(source, "genbank"))
    public_results = [split.split_record_by_codon_position(record) for record in loaded]
    for position, path in enumerate(
        split.build_split_output_paths(prefix, outseqformat)
    ):
        expected = tmp_path / f"expected_{position}.{outseqformat}"
        Bio.SeqIO.write(
            [result[position] for result in public_results], expected, outseqformat
        )
        with open(path, "rb") as actual:
            assert actual.read() == expected.read_bytes()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "Number of input sequences: 2\n"
        "Writing first codon positions.\nNumber of output sequences: 2\n"
        "Writing second codon positions.\nNumber of output sequences: 2\n"
        "Writing third codon positions.\nNumber of output sequences: 2\n"
    )


@pytest.mark.parametrize("existing", [False, True])
def test_later_write_failure_rolls_back_all_positions(
    tmp_path, mock_args, write_fasta, monkeypatch, existing
):
    source = write_fasta(tmp_path / "input.fa", [("record", "ATGAAACCC")])
    prefix = str(tmp_path / "out")
    outputs = split.build_split_output_paths(prefix, "fasta")
    if existing:
        for output in outputs:
            with open(output, "w") as handle:
                handle.write("original " + output)
    write_seqs = Bio.SeqIO.write
    calls = 0

    def fail_second_write(*args, **kwargs):
        nonlocal calls
        calls += 1
        count = write_seqs(*args, **kwargs)
        if calls == 2:
            raise OSError("second output failed")
        return count

    monkeypatch.setattr(Bio.SeqIO, "write", fail_second_write)
    with pytest.raises(OSError, match="second output failed"):
        split.split_main(mock_args(seqfile=str(source), prefix=prefix))

    for output in outputs:
        path = tmp_path / output
        if existing:
            assert path.read_text() == "original " + output
        else:
            assert not path.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [source.name]
        + ([tmp_path.joinpath(path).name for path in outputs] if existing else [])
    )


def test_fastq_missing_transformed_qualities_preserves_all_outputs(tmp_path, mock_args):
    source = tmp_path / "input.fastq"
    Bio.SeqIO.write([annotated_record()], source, "fastq")
    prefix = str(tmp_path / "out")
    outputs = split.build_split_output_paths(prefix, "fastq")
    for output in outputs:
        with open(output, "w") as handle:
            handle.write("original")

    with pytest.raises(ValueError, match="requires per-base quality scores"):
        split.split_main(
            mock_args(
                seqfile=str(source),
                inseqformat="fastq",
                outseqformat="fastq",
                prefix=prefix,
            )
        )

    for output in outputs:
        with open(output) as handle:
            assert handle.read() == "original"


@pytest.mark.parametrize("position", [0, 1, 2])
def test_each_output_path_is_checked_against_input(
    tmp_path, mock_args, write_fasta, position
):
    prefix = str(tmp_path / "out")
    source = split.build_split_output_paths(prefix, "fasta")[position]
    write_fasta(source, [("record", "ATGAAACCC")])
    with open(source, "rb") as handle:
        original = handle.read()

    with pytest.raises(ValueError, match="Input and output paths"):
        split.split_main(mock_args(seqfile=source, prefix=prefix))

    with open(source, "rb") as handle:
        assert handle.read() == original
    assert len(list(tmp_path.iterdir())) == 1
