#!/usr/bin/env python

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import Bio.Data.CodonTable
import Bio.Seq
import Bio.SeqIO
import sys

from cdskit.sequence_io import open_text
from cdskit.atomicio import atomic_output_path
from cdskit.cliutil import parse_bool
import numpy as np

from cdskit.translate import translate_sequence_codes

from cdskit.util import (
    iter_seq_chunks,
    parallel_map_ordered,
    read_seqs,
    resolve_threads,
    should_use_process_pool,
    stop_if_invalid_codontable,
    stop_if_not_dna,
    stop_if_not_multiple_of_three,
    write_seqs,
)

_CODON_CLASS_CACHE: dict = {}
_MASK_DECISION_CACHE: dict = {}


def codon_chunks(nucseq):
    return [nucseq[i : i + 3] for i in range(0, len(nucseq), 3)]


def mask_partial_gap_codons(codons, mask_triplet):
    changed = False
    for i, codon in enumerate(codons):
        gaps = [ch in "-." for ch in codon]
        if any(gaps) and not all(gaps):
            codons[i] = mask_triplet
            changed = True
    return changed


def should_mask_amino_acid(aa, mask_ambiguous, mask_stop):
    if mask_ambiguous and mask_stop:
        return aa in ["X", "*"]
    if mask_ambiguous:
        return aa == "X"
    if mask_stop:
        return aa == "*"
    return False


def mask_translated_codons(codons, aaseq, mask_triplet, mask_ambiguous, mask_stop):
    changed = False
    for i, aa in enumerate(aaseq):
        if should_mask_amino_acid(aa, mask_ambiguous, mask_stop):
            codons[i] = mask_triplet
            changed = True
    return changed


def get_codon_class_sets(codontable):
    cached = _CODON_CLASS_CACHE.get(codontable)
    if cached is not None:
        return cached

    if isinstance(codontable, int):
        table = Bio.Data.CodonTable.unambiguous_dna_by_id[codontable]
    else:
        table = Bio.Data.CodonTable.unambiguous_dna_by_name[str(codontable)]
    stop_codons = frozenset([codon.upper() for codon in table.stop_codons])
    forward_codons = frozenset([codon.upper() for codon in table.forward_table.keys()])
    _CODON_CLASS_CACHE[codontable] = (stop_codons, forward_codons)
    return _CODON_CLASS_CACHE[codontable]


def get_mask_decision_cache(codontable, mask_ambiguous, mask_stop):
    key = (codontable, bool(mask_ambiguous), bool(mask_stop))
    cache = _MASK_DECISION_CACHE.get(key)
    if cache is None:
        cache = dict()
        _MASK_DECISION_CACHE[key] = cache
    return cache


def mask_sequence_string(
    nucseq,
    codontable,
    mask_triplet,
    mask_ambiguous,
    mask_stop,
    *,
    preserve_terminal_stop=False,
):
    if len(nucseq) == 0:
        return nucseq
    encoded = nucseq.encode("ascii")
    sequence = np.frombuffer(encoded, dtype=np.uint8).reshape(-1, 3)
    if b"-" in encoded or b"." in encoded:
        gap_positions = (sequence == ord("-")) | (sequence == ord("."))
        # A triplet has a partial gap exactly when adjacent gap flags differ.
        should_mask = (gap_positions[:, 0] != gap_positions[:, 1]) | (
            gap_positions[:, 1] != gap_positions[:, 2]
        )
        del gap_positions
    else:
        if not (mask_ambiguous or mask_stop):
            return nucseq
        should_mask = np.zeros(sequence.shape[0], dtype=bool)
    if mask_ambiguous or mask_stop:
        amino_acids = translate_sequence_codes(
            seq_str=nucseq,
            codontable=codontable,
        )
        if mask_ambiguous:
            should_mask |= amino_acids == ord("X")
        if mask_stop:
            stop_positions = amino_acids == ord("*")
            if preserve_terminal_stop:
                last_non_gap = len(nucseq.rstrip("-.")) - 1
                if last_non_gap >= 0:
                    stop_positions[last_non_gap // 3] = False
            should_mask |= stop_positions
    if not np.any(should_mask):
        return nucseq
    # Direct str subclasses retain their second encode call when output changes.
    output_bytes = encoded if type(nucseq) is str else nucseq.encode("ascii")
    output = np.frombuffer(bytearray(output_bytes), dtype="S1").reshape(-1, 3)
    output[should_mask, :] = np.frombuffer(mask_triplet.encode("ascii"), dtype="S1")
    return output.tobytes().decode("ascii")


def mask_record(
    record,
    codontable,
    mask_triplet,
    mask_ambiguous,
    mask_stop,
    *,
    preserve_terminal_stop=False,
):
    nucseq = str(record.seq)
    return mask_sequence_string(
        nucseq=nucseq,
        codontable=codontable,
        mask_triplet=mask_triplet,
        mask_ambiguous=mask_ambiguous,
        mask_stop=mask_stop,
        preserve_terminal_stop=preserve_terminal_stop,
    )


def mask_payload(
    payload,
    codontable,
    mask_triplet,
    mask_ambiguous,
    mask_stop,
    *,
    preserve_terminal_stop=False,
):
    seq_id, nucseq = payload
    masked = mask_sequence_string(
        nucseq=nucseq,
        codontable=codontable,
        mask_triplet=mask_triplet,
        mask_ambiguous=mask_ambiguous,
        mask_stop=mask_stop,
        preserve_terminal_stop=preserve_terminal_stop,
    )
    return seq_id, masked


def mask_payloads_process_parallel(
    payloads,
    codontable,
    mask_triplet,
    mask_ambiguous,
    mask_stop,
    threads,
    *,
    preserve_terminal_stop=False,
):
    worker = partial(
        mask_payload,
        codontable=codontable,
        mask_triplet=mask_triplet,
        mask_ambiguous=mask_ambiguous,
        mask_stop=mask_stop,
        preserve_terminal_stop=preserve_terminal_stop,
    )
    max_workers = min(threads, len(payloads))
    chunk_size = max(1, len(payloads) // (max_workers * 16))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(worker, payloads, chunksize=chunk_size))


def _mask_records(records, args, threads):
    mask_triplet = args.maskchar * 3
    mask_ambiguous = (
        args.ambiguouscodon
        if isinstance(args.ambiguouscodon, bool)
        else str(args.ambiguouscodon).strip().lower() in ["yes", "true", "1"]
    )
    mask_stop = (
        args.stopcodon
        if isinstance(args.stopcodon, bool)
        else str(args.stopcodon).strip().lower() in ["yes", "true", "1"]
    )
    preserve_terminal_stop = parse_bool(getattr(args, "preserve_terminal_stop", False))
    masked_seqs = None
    if should_use_process_pool(records=records, threads=threads):
        try:
            payloads = [(record.id, str(record.seq)) for record in records]
            masked_payloads = mask_payloads_process_parallel(
                payloads=payloads,
                codontable=args.codontable,
                mask_triplet=mask_triplet,
                mask_ambiguous=mask_ambiguous,
                mask_stop=mask_stop,
                threads=threads,
                preserve_terminal_stop=preserve_terminal_stop,
            )
            masked_seqs = [masked_seq for _, masked_seq in masked_payloads]
        except (OSError, PermissionError):
            pass
    if masked_seqs is None:
        worker = partial(
            mask_record,
            codontable=args.codontable,
            mask_triplet=mask_triplet,
            mask_ambiguous=mask_ambiguous,
            mask_stop=mask_stop,
            preserve_terminal_stop=preserve_terminal_stop,
        )
        masked_seqs = parallel_map_ordered(
            items=records, worker=worker, threads=threads
        )
    for record, masked_seq in zip(records, masked_seqs, strict=False):
        if str(record.seq) != masked_seq:
            record.seq = Bio.Seq.Seq(masked_seq)
    return records


def mask_main(args):
    stop_if_invalid_codontable(args.codontable)
    threads = resolve_threads(getattr(args, "threads", 1))
    if args.outfile != "-" and str(args.outseqformat).lower() in {
        "fasta",
        "fasta-2line",
        "tab",
    }:
        count = 0
        with atomic_output_path(args.outfile) as temporary:
            with open_text(temporary, "wt") as handle:
                for records in iter_seq_chunks(
                    args.seqfile, args.inseqformat, max_chunk_residues=8_000_000
                ):
                    stop_if_not_dna(records=records, label="--seq_file")
                    stop_if_not_multiple_of_three(records)
                    count += Bio.SeqIO.write(
                        _mask_records(records, args, threads), handle, args.outseqformat
                    )
        sys.stderr.write("Number of output sequences: {:,}\n".format(count))
        return
    records = read_seqs(seqfile=args.seqfile, seqformat=args.inseqformat)
    stop_if_not_dna(records=records, label="--seq_file")
    stop_if_not_multiple_of_three(records)
    write_seqs(
        records=_mask_records(records, args, threads),
        outfile=args.outfile,
        outseqformat=args.outseqformat,
    )
