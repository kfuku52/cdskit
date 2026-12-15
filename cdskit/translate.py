import Bio.Data.CodonTable
import Bio.SeqIO
import numpy as np
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from cdskit.sequence_io import open_text
from cdskit.atomicio import atomic_output_path
from cdskit.codonarray import codon_states
from cdskit.codonutil import (
    CODON_MISSING,
    CODON_STOP,
    analyze_codon,
    get_codon_table_components,
    get_codon_translator as get_scalar_translator,
    translate_single_codon,
)
from cdskit.util import (
    iter_seq_chunks,
    read_seqs,
    resolve_threads,
    stop_if_invalid_codontable,
    stop_if_not_dna,
    stop_if_not_multiple_of_three,
    write_seqs,
)

_CODON_TRANSLATOR_CACHE: dict = {}
_TRANSLATION_KERNEL_CACHE: dict = {}
_TRANSLATION_ALPHABET = "ACGTRYSWKMBDHVNX-?."
_COMPLETE_CDS_BLOCK_NT = 3 * 65_536
_COMPLETE_CDS_BULK_MIN_NT = 3 * 96


def _fill_translation_entries(translator, scalar_translator, indices):
    size = translator["alphabet_size"]
    for index in indices:
        index = int(index)
        first, rest = divmod(index, size * size)
        second, third = divmod(rest, size)
        codon = (
            _TRANSLATION_ALPHABET[first]
            + _TRANSLATION_ALPHABET[second]
            + _TRANSLATION_ALPHABET[third]
        )
        if all(ch in "-." for ch in codon):
            aa = "-"
        elif any(ch in "-?." for ch in codon):
            aa = "X"
        else:
            try:
                aa = translate_single_codon(codon, scalar_translator)
            except Exception as exc:
                translator["errors_by_index"][index] = str(exc)
                translator["error_lut"][index] = True
                aa = "X"
        # Publish the initialized entry after its error metadata is complete.
        translator["aa_lut"][index] = ord(aa)


def _get_translation_kernel(codontable):
    cached = _TRANSLATION_KERNEL_CACHE.get(codontable)
    if cached is not None:
        return cached
    alphabet_size = len(_TRANSLATION_ALPHABET)
    encode_table = bytearray([255] * 256)
    for code, character in enumerate(_TRANSLATION_ALPHABET):
        encode_table[ord(character)] = code
        encode_table[ord(character.lower())] = code
    scalar_translator = get_scalar_translator(codontable)
    translator: dict = {
        "alphabet_size": alphabet_size,
        "encode_table": bytes(encode_table),
        # Zero cannot be a translated amino acid: it marks an unseen triplet.
        "aa_lut": np.zeros(alphabet_size**3, dtype=np.uint8),
        "error_lut": np.zeros(alphabet_size**3, dtype=bool),
        "errors_by_index": {},
        "scalar_translator": scalar_translator,
    }
    concrete_indices = [
        first * alphabet_size**2 + second * alphabet_size + third
        for first in range(4)
        for second in range(4)
        for third in range(4)
    ]
    _fill_translation_entries(translator, scalar_translator, concrete_indices)
    translator["concrete_lut"] = translator["aa_lut"][concrete_indices]
    _TRANSLATION_KERNEL_CACHE[codontable] = translator
    return translator


def get_codon_translator(codontable):
    """Keep the public, fully populated lookup dictionary for direct callers."""
    cached = _CODON_TRANSLATOR_CACHE.get(codontable)
    if cached is not None:
        return cached
    kernel = _get_translation_kernel(codontable)
    _fill_translation_entries(
        kernel, kernel["scalar_translator"], np.flatnonzero(kernel["aa_lut"] == 0)
    )
    translator = {
        key: kernel[key]
        for key in (
            "alphabet_size",
            "encode_table",
            "aa_lut",
            "error_lut",
            "errors_by_index",
        )
    }
    _CODON_TRANSLATOR_CACHE[codontable] = translator
    return translator


def _concrete_amino_codes(codons, lookup):
    indices = codons[:, 0] * 16 + codons[:, 1] * 4 + codons[:, 2]
    return lookup[indices]


def _translate_concrete_sequence_codes(sequence, codontable):
    """Translate an already validated, uppercase, concrete CDS."""
    kernel = _get_translation_kernel(codontable)
    encoded = sequence.encode("ascii").translate(kernel["encode_table"])
    codons = np.frombuffer(encoded, dtype=np.uint8).reshape(-1, 3)
    return _concrete_amino_codes(codons, kernel["concrete_lut"])


def translate_sequence_codes(seq_str, codontable, to_stop=False):
    """Translate complete codons to an ASCII uint8 array without string assembly."""
    # Explicit public lookup callers retain their eager table and mutations.
    translator = _CODON_TRANSLATOR_CACHE.get(codontable)
    if translator is None:
        translator = _get_translation_kernel(codontable)
    if len(seq_str) == 0:
        return np.empty(0, dtype=np.uint8)
    if len(seq_str) % 3 != 0:
        raise Bio.Data.CodonTable.TranslationError(
            "Sequence length should be a multiple of three."
        )
    try:
        encoded = seq_str.encode("ascii").translate(translator["encode_table"])
    except UnicodeEncodeError:
        encoded = b"\xff"
    codes = np.frombuffer(encoded, dtype=np.uint8)
    maximum = int(codes.max())
    if maximum == 255:
        translated = translate_sequence_scalar(seq_str, codontable, to_stop)
        return np.frombuffer(translated.encode("ascii"), dtype=np.uint8)
    codons = codes.reshape(-1, 3)
    if maximum < 4 and "concrete_lut" in translator:
        # Four-base indices fit in uint8; no ambiguity/error scan is needed.
        amino_acids = _concrete_amino_codes(codons, translator["concrete_lut"])
        if to_stop:
            stop_indices = np.flatnonzero(amino_acids == ord("*"))
            if len(stop_indices):
                return amino_acids[: int(stop_indices[0])]
        return amino_acids
    # Public callers can customize the lookup metadata; keep their historical
    # index arithmetic. The private fixed 19-letter alphabet fits in uint16.
    index_dtype = np.uint16 if "scalar_translator" in translator else np.int32
    codons = codons.astype(index_dtype, copy=False)
    alphabet_size = translator["alphabet_size"]
    indices = (
        codons[:, 0] * alphabet_size * alphabet_size
        + codons[:, 1] * alphabet_size
        + codons[:, 2]
    )
    amino_acids = translator["aa_lut"][indices]
    if "scalar_translator" in translator and not amino_acids.all():
        unknown = indices[amino_acids == 0]
        _fill_translation_entries(
            translator, translator["scalar_translator"], np.unique(unknown)
        )
        amino_acids = translator["aa_lut"][indices]
    limit = len(indices)
    if to_stop:
        stop_indices = np.flatnonzero(amino_acids == ord("*"))
        if len(stop_indices) > 0:
            limit = int(stop_indices[0])
    error_positions = np.flatnonzero(translator["error_lut"][indices[:limit]])
    if len(error_positions) > 0:
        error_index = int(indices[int(error_positions[0])])
        raise Bio.Data.CodonTable.TranslationError(
            translator["errors_by_index"][error_index]
        )
    return amino_acids[:limit]


def translate_sequence_scalar(seq_str, codontable, to_stop):
    """Fallback/partial-tail translation with the same definite-stop policy."""
    amino_acids = []
    translator = get_scalar_translator(codontable)
    for start in range(0, len(seq_str), 3):
        codon = seq_str[start : start + 3].upper()
        if any(ch not in _TRANSLATION_ALPHABET and ch != "U" for ch in codon):
            raise Bio.Data.CodonTable.TranslationError(f"Invalid codon: {codon!r}")
        if all(ch in "-." for ch in codon):
            amino_acid = "-"
        elif any(ch in "-?." for ch in codon):
            amino_acid = "X"
        elif len(codon) == 3:
            amino_acid = translate_single_codon(codon.replace("U", "T"), translator)
        else:
            try:
                amino_acid = str(
                    Seq(codon).translate(table=codontable, to_stop=False, gap="-")
                )
            except Exception as exc:
                raise Bio.Data.CodonTable.TranslationError(str(exc)) from exc
        if to_stop and amino_acid == "*":
            break
        amino_acids.append(amino_acid)
    return "".join(amino_acids)


def translate_sequence_string(seq_str, codontable, to_stop, complete_cds=False):
    if complete_cds:
        return translate_complete_cds(seq_str, codontable)
    if len(seq_str) % 3 != 0:
        # Preserve direct callers' historical missing/partial tail behavior.
        return translate_sequence_scalar(seq_str, codontable, to_stop)
    amino_acids = translate_sequence_codes(seq_str, codontable, to_stop)
    return amino_acids.tobytes().decode("ascii")


def _valid_complete_cds_body(sequence, codontable):
    if type(sequence) is str and len(sequence) >= _COMPLETE_CDS_BULK_MIN_NT:
        for start in range(0, len(sequence), _COMPLETE_CDS_BLOCK_NT):
            states = codon_states(
                sequence[start : start + _COMPLETE_CDS_BLOCK_NT], codontable
            )
            # A complete ASCII triplet from the encoding alphabet cannot be
            # invalid. A None result means at least one unsupported character.
            if (
                states is None
                or ((states == CODON_MISSING) | (states == CODON_STOP)).any()
            ):
                return False
        return True
    for start in range(0, len(sequence), 3):
        meaning = analyze_codon(sequence[start : start + 3], codontable, "ordinary")
        if meaning.missing or meaning.invalid or meaning.definite_stop:
            return False
    return True


def translate_complete_cds(seq_str, codontable):
    """Validate an explicitly supplied complete CDS, then omit its terminator."""
    sequence = seq_str.upper()
    table = get_codon_table_components(codontable)
    if len(sequence) < 6 or len(sequence) % 3:
        raise Bio.Data.CodonTable.TranslationError(
            "A complete CDS needs a start and terminal codon and a length divisible by three."
        )
    if sequence[:3] not in table["start_codons"]:
        raise Bio.Data.CodonTable.TranslationError(
            "A complete CDS needs a valid start codon."
        )
    if not analyze_codon(sequence[-3:], codontable, "complete_terminal").definite_stop:
        raise Bio.Data.CodonTable.TranslationError(
            "A complete CDS needs a compatible terminal stop codon."
        )
    body = sequence[:-3]
    if not _valid_complete_cds_body(body, codontable):
        raise Bio.Data.CodonTable.TranslationError(
            "Invalid or missing codon, or definite internal stop in complete CDS."
        )
    protein = translate_sequence_string(body, codontable, False)
    return "M" + protein[1:]


def translate_record(record, codontable, to_stop, complete_cds=False):
    translated = translate_sequence_string(
        seq_str=str(record.seq),
        codontable=codontable,
        to_stop=to_stop,
        complete_cds=complete_cds,
    )
    return SeqRecord(
        seq=Seq(translated),
        id=record.id,
        name=record.name,
        description=record.description,
    )


def translate_records(records, codontable, to_stop, threads, complete_cds=False):
    del threads
    return [
        translate_record(
            record, codontable=codontable, to_stop=to_stop, complete_cds=complete_cds
        )
        for record in records
    ]


_EXTENDED_AA = str.maketrans("BZJ", "XXX")


def collapse_ambiguous_aa(sequence: str) -> str:
    return sequence.translate(_EXTENDED_AA)


def _species_tables(path):
    import csv

    tables = {}
    with open_text(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"species", "genetic_code"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected species and genetic_code in --codon_table_tsv.")
        for row in reader:
            prefix = (row["species"] or "").strip()
            if not prefix or prefix in tables:
                raise ValueError(
                    f"Empty or duplicate species in --codon_table_tsv: {prefix!r}"
                )
            code = int(row["genetic_code"] or "")
            stop_if_invalid_codontable(code)
            tables[prefix] = code
    return tables


def _species_group(identifier, tables):
    # Match the longest literal prefix at a delimiter, including versioned names.
    for end in range(len(identifier) - 1, 0, -1):
        if identifier[end] in "_.-" and identifier[:end] in tables:
            return identifier[:end]
    raise ValueError(f"No matching species prefix for {identifier}.")


def _prepared_translation(args):
    from cdskit.alignment_io import read_fasta, validate_alphabet
    from contextlib import nullcontext
    import sys

    if args.inseqformat != "fasta" or args.outseqformat != "fasta":
        raise ValueError("Prepared translation requires FASTA input and output.")
    raw = read_fasta(args.seqfile, aligned=not args.prepare_cds)
    grouped: dict[str, list[tuple[str, str]]] = {}
    tables = _species_tables(args.codon_table_tsv) if args.codon_table_tsv else {}
    if args.species:
        if args.species not in tables:
            raise ValueError("Expected a declared --species in --codon_table_tsv.")
        tables = {args.species: tables[args.species]}
    for gene, seq in raw.items():
        key = _species_group(gene, tables) if args.codon_table_tsv else ""
        if args.prepare_cds:
            seq = seq.replace("X", "N")
            seq += "N" * (-len(seq) % 3)
            validate_alphabet({gene: seq}, "codon")
        grouped.setdefault(key, []).append((gene, seq))
    with (
        atomic_output_path(args.outfile) if args.outfile != "-" else nullcontext("-")
    ) as path:
        with open_text(path, "wt") if path != "-" else nullcontext(sys.stdout) as out:
            for species in sorted(grouped):
                code = tables.get(species, args.codontable)
                for gene, seq in grouped[species]:
                    aa = translate_sequence_string(
                        seq, code, args.to_stop, args.complete_cds
                    )
                    if args.ambiguous_aa_as_x:
                        aa = collapse_ambiguous_aa(aa)
                    out.write(f">{gene}\n{aa}\n")


def translate_main(args):
    stop_if_invalid_codontable(args.codontable)
    if any(
        getattr(args, key, None)
        for key in ("species", "codon_table_tsv", "prepare_cds", "ambiguous_aa_as_x")
    ):
        return _prepared_translation(args)
    threads = resolve_threads(getattr(args, "threads", 1))
    if args.outfile != "-" and str(args.outseqformat).lower() in {
        "fasta",
        "fasta-2line",
        "tab",
    }:
        output_count = 0
        with atomic_output_path(args.outfile) as temporary:
            with open_text(temporary, "wt") as output_handle:
                for records in iter_seq_chunks(
                    seqfile=args.seqfile,
                    seqformat=args.inseqformat,
                    max_chunk_residues=8_000_000,
                ):
                    stop_if_not_dna(records=records, label="--seq_file")
                    stop_if_not_multiple_of_three(records=records)
                    translated_records = translate_records(
                        records=records,
                        codontable=args.codontable,
                        to_stop=args.to_stop,
                        threads=threads,
                        complete_cds=getattr(args, "complete_cds", False),
                    )
                    output_count += Bio.SeqIO.write(
                        translated_records,
                        output_handle,
                        args.outseqformat,
                    )
        import sys

        sys.stderr.write("Number of output sequences: {:,}\n".format(output_count))
        return
    records = read_seqs(seqfile=args.seqfile, seqformat=args.inseqformat)
    stop_if_not_dna(records=records, label="--seq_file")
    if len(records) == 0:
        write_seqs(
            records=records, outfile=args.outfile, outseqformat=args.outseqformat
        )
        return
    stop_if_not_multiple_of_three(records=records)
    translated_records = translate_records(
        records=records,
        codontable=args.codontable,
        to_stop=args.to_stop,
        threads=threads,
        complete_cds=getattr(args, "complete_cds", False),
    )
    write_seqs(
        records=translated_records, outfile=args.outfile, outseqformat=args.outseqformat
    )


def coding_protein(sequence, codontable=1, *, partial=False):
    """Ordinary translation, removing only a definite terminal '*'.

    This does not infer complete-CDS initiation or contextual termination.
    """
    if partial:
        sequence = sequence[: len(sequence) // 3 * 3]
    if not sequence or len(sequence) % 3:
        return None
    translated = translate_sequence_string(
        str(sequence), codontable, False
    ).removesuffix("*")
    return translated if translated and "*" not in translated else None
