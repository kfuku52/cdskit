from contextlib import ExitStack
import copy
from functools import partial
from shutil import copyfileobj
import sys
from tempfile import SpooledTemporaryFile

import Bio.SeqIO

from cdskit.atomicio import atomic_output_paths, validate_distinct_paths
from cdskit.sequence_io import open_text
from cdskit.util import (
    DnaValidation,
    iter_seq_chunks,
    read_seqs,
    replace_record_sequence,
    stop_if_not_dna,
    stop_if_not_multiple_of_three,
    write_transformed_seqs,
)

_ORDINALS = ("first", "second", "third")


def resolve_output_prefix(args):
    if args.prefix != "INFILE":
        return args.prefix

    outfile_prefix = getattr(args, "outfile", "-")
    if outfile_prefix not in ("-", "", None):
        return outfile_prefix

    if args.seqfile == "-":
        return "stdin"
    return args.seqfile


def _codon_position_record(record, position):
    position_record = copy.copy(record)
    return replace_record_sequence(position_record, record.seq[position::3])


def split_record_by_codon_position(record):
    return tuple(_codon_position_record(record, position) for position in range(3))


def build_split_output_paths(prefix, outseqformat):
    return (
        f"{prefix}_1st_codon_positions.{outseqformat}",
        f"{prefix}_2nd_codon_positions.{outseqformat}",
        f"{prefix}_3rd_codon_positions.{outseqformat}",
    )


def _write_fasta_batches(args, staged):
    validation = DnaValidation()
    length_error = None
    count = 0
    with ExitStack() as stack:
        handles = [stack.enter_context(open_text(path, "wt")) for path in staged]
        # Parsing and DNA errors take precedence over all length diagnostics.
        diagnostics = stack.enter_context(
            SpooledTemporaryFile(max_size=64 * 1024, mode="w+t", encoding="utf-8")
        )
        for records in iter_seq_chunks(
            seqfile=args.seqfile,
            seqformat=args.inseqformat,
            max_chunk_records=1_000,
            max_chunk_residues=1_000_000,
        ):
            validation.inspect(records)
            if validation.invalid:
                continue
            try:
                stop_if_not_multiple_of_three(records, diagnostics=diagnostics)
            except ValueError as exc:
                length_error = str(exc)
            if length_error is not None:
                continue
            for position, handle in enumerate(handles):
                project = partial(_codon_position_record, position=position)
                Bio.SeqIO.write(map(project, records), handle, args.outseqformat)
            count += len(records)
            del records  # Release this batch before the reader builds the next.
        validation.raise_if_invalid()
        if length_error is not None:
            diagnostics.seek(0)
            copyfileobj(diagnostics, sys.stderr)
            raise ValueError(length_error)

    for ordinal in _ORDINALS:
        sys.stderr.write(f"Writing {ordinal} codon positions.\n")
        sys.stderr.write(f"Number of output sequences: {count:,}\n")


def split_main(args):
    records = None
    if args.outseqformat not in ("fasta", "fasta-2line"):
        records = read_seqs(seqfile=args.seqfile, seqformat=args.inseqformat)
        stop_if_not_dna(records=records, label="--seq_file")
        stop_if_not_multiple_of_three(records)

    outputs = build_split_output_paths(resolve_output_prefix(args), args.outseqformat)
    validate_distinct_paths(inputs=[args.seqfile], outputs=outputs)
    with atomic_output_paths(outputs) as staged:
        if records is None:
            _write_fasta_batches(args, staged)
            return
        for position, ordinal in enumerate(_ORDINALS):
            sys.stderr.write(f"Writing {ordinal} codon positions.\n")
            write_transformed_seqs(
                records,
                partial(_codon_position_record, position=position),
                staged[position],
                args.outseqformat,
            )
