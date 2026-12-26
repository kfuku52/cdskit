from contextlib import redirect_stdout
from itertools import chain, islice
from pathlib import Path
import re

import numpy as np

from cdskit.atomicio import atomic_text_writer
from cdskit.tsvio import write_tsv

from cdskit.util import (
    DnaValidation,
    iter_seq_chunks,
    parallel_map_ordered,
    resolve_threads,
)

LOWERCASE_DELETE_TABLE = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz")
_LOWERCASE_DELETE_BYTES = b"abcdefghijklmnopqrstuvwxyz"


def _long_ascii_record_stats(sequence):
    # Keep temporary comparisons bounded for chromosome-sized records.
    array = np.frombuffer(sequence, dtype=np.uint8)
    masked = guanine = cytosine = unknown = gap = 0
    for start in range(0, len(array), 65536):
        block = array[start : start + 65536]
        upper = block & 223
        masked += int(np.count_nonzero((block >= 97) & (block <= 122)))
        guanine += int(np.count_nonzero(upper == 71))
        cytosine += int(np.count_nonzero(upper == 67))
        unknown += int(np.count_nonzero(upper == 78))
        gap += int(np.count_nonzero(block == 45))
    return {
        "bp_masked": masked,
        "bp_all": len(sequence),
        "bp_G": guanine,
        "bp_C": cytosine,
        "bp_N": unknown,
        "bp_gap": gap,
    }


def num_masked_bp(seq):
    seq_str = str(seq)
    return len(seq_str) - len(seq_str.translate(LOWERCASE_DELETE_TABLE))


def record_stats(record):
    seq_str = str(record.seq)
    if type(seq_str) is str and seq_str.isascii():
        sequence = seq_str.encode("ascii")
        # Below this size, byte-string methods avoid NumPy's fixed overhead.
        if len(sequence) >= 8192:
            return _long_ascii_record_stats(sequence)
        upper = sequence.upper()
        return {
            "bp_masked": len(sequence)
            - len(sequence.translate(None, _LOWERCASE_DELETE_BYTES)),
            "bp_all": len(sequence),
            "bp_G": upper.count(b"G"),
            "bp_C": upper.count(b"C"),
            "bp_N": upper.count(b"N"),
            "bp_gap": sequence.count(b"-"),
        }
    seq_upper = seq_str.upper()
    return {
        "bp_masked": num_masked_bp(seq_str),
        "bp_all": len(seq_str),
        "bp_G": seq_upper.count("G"),
        "bp_C": seq_upper.count("C"),
        "bp_N": seq_upper.count("N"),
        "bp_gap": seq_str.count("-"),
    }


def sequence_stats_main(args):
    validation = DnaValidation()
    thread_error = None
    try:
        threads = resolve_threads(getattr(args, "threads", 1))
    except (ValueError, TypeError) as exc:
        # Keep input errors ahead of thread errors, including for direct callers.
        thread_error = exc
        threads = 1
    num_seq = bp_masked = bp_all = bp_G = bp_C = bp_N = bp_gap = 0
    for records in iter_seq_chunks(
        seqfile=args.seqfile, seqformat=args.inseqformat, max_chunk_residues=8_000_000
    ):
        validation.inspect(records)
        if validation.invalid or thread_error is not None:
            continue
        num_seq += len(records)
        for row in parallel_map_ordered(records, record_stats, threads):
            bp_masked += row["bp_masked"]
            bp_all += row["bp_all"]
            bp_G += row["bp_G"]
            bp_C += row["bp_C"]
            bp_N += row["bp_N"]
            bp_gap += row["bp_gap"]
    validation.raise_if_invalid()
    if thread_error is not None:
        raise thread_error
    print("Number of sequences: {:,}".format(num_seq))
    print("Total length: {:,}".format(bp_all))
    print("Total softmasked length: {:,}".format(bp_masked))
    print("Total N length: {:,}".format(bp_N))
    print("Total gap (-) length: {:,}".format(bp_gap))
    gc_content = 0.0
    if bp_all > 0:
        gc_content = ((bp_G + bp_C) / bp_all) * 100
    print("GC content: {:,.1f}%".format(gc_content))


ALPHABETS = {
    "dna": "ACGTKMRYSWBVHDXNO-?",
    "aa": "ACDEFGHIKLMNPQRSTVWYBJZX.*-?",
}
MISSING = {"dna": frozenset("XNO-?"), "aa": frozenset("X.*-?")}
STATES = {"dna": frozenset("ACGT"), "aa": frozenset("ACDEFGHIKLMNPQRSTVWY")}
_ALIGNMENT_ALPHABET_PATTERNS = {
    kind: re.compile(f"[{re.escape(alphabet)}]*")
    for kind, alphabet in ALPHABETS.items()
}
_PROTEIN_STATE_BITS = np.zeros(256, dtype=np.uint32)
for _index, _residue in enumerate(sorted(STATES["aa"])):
    _PROTEIN_STATE_BITS[ord(_residue)] = 1 << _index
_PROTEIN_STATE_BITS.flags.writeable = False
_DNA_STATE_BITS = np.zeros(256, dtype=np.uint8)
_DNA_STATE_BITS[list(b"ACGT")] = (1, 2, 4, 8)
_DNA_STATE_BITS.flags.writeable = False
_ALIGNMENT_STATS_BLOCK = 65_536
_ALIGNMENT_BATCH_SIZE = 512
SUMMARY_COLUMNS = (
    "Alignment_name",
    "No_of_taxa",
    "Alignment_length",
    "Total_matrix_cells",
    "Undetermined_characters",
    "Missing_percent",
    "No_variable_sites",
    "Proportion_variable_sites",
    "Parsimony_informative_sites",
    "Proportion_parsimony_informative",
    "AT_content",
    "GC_content",
)


def _alignment_sequence(record, length, seq_type, identifiers):
    if not record.id or not record.id.strip():
        raise ValueError("Alignment sequence IDs must not be empty.")
    if record.id in identifiers:
        raise ValueError(f"Duplicate sequence ID: {record.id}")
    if len(record) != length:
        raise ValueError("Alignment sequences must have equal lengths.")
    sequence = str(record.seq).upper()
    if _ALIGNMENT_ALPHABET_PATTERNS[seq_type].fullmatch(sequence) is None:
        invalid = set(sequence) - set(ALPHABETS[seq_type])
        raise ValueError(
            f"Invalid {seq_type} characters in {record.id}: {sorted(invalid)}"
        )
    return sequence.encode("ascii")


def _at_fraction(count):
    # Both bytes.count and the histogram's item method take ASCII codes.
    at = sum(count(base) for base in b"ATW")
    gc = sum(count(base) for base in b"GCS")
    return round(at / (at + gc), 3) if at + gc else 0


def _short_alignment_counts(records, length, seq_type):
    # Batch short rows to amortize NumPy overhead. Offset each column's
    # ASCII values into separate bins, then add the bins across batches.
    at_fractions: dict[str, float] = {}
    by_site = np.zeros((length, 128), dtype=np.int64)
    offsets = np.arange(length) * 128
    while batch := list(islice(records, _ALIGNMENT_BATCH_SIZE)):
        sequences = []
        for record in batch:
            sequence = _alignment_sequence(record, length, seq_type, at_fractions)
            sequences.append(sequence)
            at_fractions[record.id] = (
                _at_fraction(sequence.count) if seq_type == "dna" else 0
            )
        codes = np.frombuffer(b"".join(sequences), dtype=np.uint8)
        keys = codes.reshape(-1, length) + offsets
        by_site += np.bincount(keys.ravel(), minlength=by_site.size).reshape(
            by_site.shape
        )
    canonical = by_site[:, [ord(base) for base in STATES[seq_type]]]
    variable = np.count_nonzero(np.count_nonzero(canonical, axis=1) >= 2)
    informative = np.count_nonzero(np.count_nonzero(canonical >= 2, axis=1) >= 2)
    return by_site.sum(axis=0), at_fractions, int(variable), int(informative)


def _alignment_character_counts(codes):
    if len(codes) <= _ALIGNMENT_STATS_BLOCK:
        return np.bincount(codes, minlength=128)
    counts = np.zeros(128, dtype=np.int64)
    for start in range(0, len(codes), _ALIGNMENT_STATS_BLOCK):
        counts += np.bincount(
            codes[start : start + _ALIGNMENT_STATS_BLOCK], minlength=128
        )
    return counts


def _add_site_bits(codes, state_bits, seen, repeated):
    for start in range(0, len(codes), _ALIGNMENT_STATS_BLOCK):
        block = slice(start, start + _ALIGNMENT_STATS_BLOCK)
        residues = state_bits[codes[block]]
        repeated[block] |= seen[block] & residues
        seen[block] |= residues


def _multiple_states(mask):
    # Clearing the lowest set bit leaves a nonzero value if at least two
    # different canonical states are present.
    total = 0
    for start in range(0, len(mask), _ALIGNMENT_STATS_BLOCK):
        block = mask[start : start + _ALIGNMENT_STATS_BLOCK]
        total += int(np.count_nonzero(block & (block - 1)))
    return total


def _wide_site_counts(sequences, length, state_bits):
    variable = informative = 0
    for start in range(0, length, _ALIGNMENT_STATS_BLOCK):
        end = min(start + _ALIGNMENT_STATS_BLOCK, length)
        seen = np.zeros(end - start, dtype=state_bits.dtype)
        repeated = np.zeros_like(seen)
        for codes in sequences:
            _add_site_bits(codes[start:end], state_bits, seen, repeated)
        variable += _multiple_states(seen)
        informative += _multiple_states(repeated)
    return variable, informative


def _long_alignment_counts(records, length, seq_type):
    state_bits = _PROTEIN_STATE_BITS if seq_type == "aa" else _DNA_STATE_BITS
    # For wide, shallow inputs, buffer a few byte rows and count by column
    # block. Switch to full masks once they cost at most half the row storage.
    buffer_limit = 4 * state_bits.itemsize if length > _ALIGNMENT_STATS_BLOCK else 0
    pending: list[np.ndarray] = []
    seen = repeated = None
    counts = np.zeros(128, dtype=np.int64)
    # Also tracks IDs for duplicate detection, including for protein alignments.
    at_fractions: dict[str, float] = {}
    for record in records:
        codes = np.frombuffer(
            _alignment_sequence(record, length, seq_type, at_fractions),
            dtype=np.uint8,
        )
        local_counts = _alignment_character_counts(codes)
        counts += local_counts
        at_fractions[record.id] = (
            _at_fraction(local_counts.item) if seq_type == "dna" else 0
        )

        if seen is None:
            if len(pending) < buffer_limit:
                pending.append(codes)
                continue
            seen = np.zeros(length, dtype=state_bits.dtype)
            repeated = np.zeros_like(seen)
            while pending:
                _add_site_bits(pending.pop(), state_bits, seen, repeated)
        _add_site_bits(codes, state_bits, seen, repeated)
    if pending:
        variable, informative = _wide_site_counts(pending, length, state_bits)
    else:
        variable = _multiple_states(seen)
        informative = _multiple_states(repeated)
    return counts, at_fractions, variable, informative


def summarize_alignment(records, seq_type, name="-"):
    """Return one summary row; reject malformed input instead of dropping taxa."""
    if seq_type not in ALPHABETS:
        raise ValueError("Alignment sequence type must be dna or aa.")
    records = iter(records or ())
    first = next(records, None)
    if first is None or not len(first):
        raise ValueError("Alignment must contain nonempty sequences.")
    length = len(first)
    aggregate = _short_alignment_counts if length < 256 else _long_alignment_counts
    counts, at_fractions, variable, informative = aggregate(
        chain((first,), records), length, seq_type
    )
    num_seq = len(at_fractions)
    cells = num_seq * length
    missing = sum(int(counts[ord(base)]) for base in MISSING[seq_type])
    row = dict(
        zip(
            SUMMARY_COLUMNS,
            (
                name,
                num_seq,
                length,
                cells,
                missing,
                round(missing / cells * 100, 3),
                variable,
                round(variable / length, 3),
                informative,
                round(informative / length, 3),
                "NA",
                "NA",
            ),
            strict=True,
        )
    )
    if seq_type == "dna":
        # AMAS averages already-rounded per-taxon AT fractions, then derives GC.
        # Even a taxon without ATW/GCS contributes zero AT (documented legacy rule).
        at_content = round(
            sum(at_fractions[label] for label in sorted(at_fractions)) / num_seq, 3
        )
        row["AT_content"] = at_content
        row["GC_content"] = round(1 - at_content, 3)
    row.update({base: int(counts[ord(base)]) for base in ALPHABETS[seq_type]})
    return row


def stats_main(args):
    mode = getattr(args, "mode", "sequence")
    seq_type = getattr(args, "seq_type", "dna")
    outfile = getattr(args, "outfile", "-")
    if mode == "alignment":
        resolve_threads(getattr(args, "threads", 1))
        chunks = iter_seq_chunks(
            seqfile=args.seqfile,
            seqformat=args.inseqformat,
            max_chunk_records=_ALIGNMENT_BATCH_SIZE,
            max_chunk_residues=1_000_000,
        )
        try:
            row = summarize_alignment(
                chain.from_iterable(chunks),
                seq_type,
                getattr(args, "alignment_name", None) or Path(args.seqfile).name,
            )
        except ValueError:
            # Finish parsing for input limits, parser errors and the record count.
            for _ in chunks:
                pass
            raise
        write_tsv(outfile, [row], [*SUMMARY_COLUMNS, *ALPHABETS[seq_type]])
    elif mode == "sequence":
        if seq_type != "dna":
            raise ValueError("Protein statistics require --mode alignment.")
        if outfile == "-":
            sequence_stats_main(args)
        else:
            with atomic_text_writer(outfile) as handle, redirect_stdout(handle):
                sequence_stats_main(args)
    else:
        raise ValueError("Statistics mode must be sequence or alignment.")
