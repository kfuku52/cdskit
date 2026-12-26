"""Strict, streaming FASTA artifact profiles, independent of quality reporting."""

from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from cdskit.sequence_io import open_text

DNA_ALPHABET = frozenset("ACGTURYSWKMBDHVN-?.")
PROTEIN_ALPHABET = frozenset("ABCDEFGHIKLMNPQRSTVWXYZJUO*-?.")
_DNA_INVALID = re.compile("[^" + re.escape("".join(sorted(DNA_ALPHABET))) + "]")
_PROTEIN_INVALID = re.compile("[^" + re.escape("".join(sorted(PROTEIN_ALPHABET))) + "]")
_ID_TOKEN = re.compile(r"\S+")
_ID_LIMIT = 80


class SequenceContractError(RuntimeError):
    """Raised when a FASTA artifact violates its declared sequence type."""


@dataclass(frozen=True)
class FastaSummary:
    records: int
    residues: int
    aligned_length: int


def _record_id(header: str) -> str:
    """Keep only a bounded slice of the first token after '>'."""
    token = _ID_TOKEN.search(header, 1)
    assert token is not None  # The stripped header is nonempty after '>'.
    start, end = token.span()
    if end - start > _ID_LIMIT:
        return header[start : start + _ID_LIMIT] + "..."
    return header[start:end]


def validate_fasta(path: Path, expected: str) -> FastaSummary:
    """Validate one plain, gzip-compressed or bzip2-compressed FASTA file.

    ``codon`` requires an aligned IUPAC nucleotide FASTA whose aligned and
    ungapped sequence lengths are multiples of three. ``dna`` validates only
    the alphabet, while ``protein`` accepts the IUPAC amino-acid alphabet.
    """

    if expected not in {"dna", "codon", "protein"}:
        raise SequenceContractError(f"Unsupported FASTA sequence type: {expected}")
    if not path.is_file():
        raise FileNotFoundError(path)

    with open_text(path) as handle:
        return validate_fasta_stream(handle, expected, path=path)


def validate_fasta_stream(
    handle: TextIO, expected: str, *, path: Path = Path("<stream>")
) -> FastaSummary:
    """Apply the same sequence checks to raw or archive-backed text streams."""
    if expected not in {"dna", "codon", "protein"}:
        raise SequenceContractError(f"Unsupported FASTA sequence type: {expected}")
    allowed = PROTEIN_ALPHABET if expected == "protein" else DNA_ALPHABET
    invalid_character = _PROTEIN_INVALID if expected == "protein" else _DNA_INVALID
    codon_profile = expected == "codon"
    record_count = 0
    current_id = ""
    header_line = 0
    current_length = current_ungapped = 0
    first_length = 0
    first_header = ""
    empty_at = ""
    unequal_at = ""
    ungapped_at = ""
    invalid: set[str] = set()
    invalid_at = ""
    residues = 0

    def header_location() -> str:
        return f"record {current_id!r} at header line {header_line}"

    def finish_record() -> None:
        # Keep only the first example of each error until priority is known at EOF.
        nonlocal first_length, first_header, empty_at, unequal_at, ungapped_at
        if record_count == 1:
            first_length = current_length
            first_header = header_location()
        if current_length == 0 and not empty_at:
            empty_at = header_location()
        if codon_profile:
            if current_length != first_length and not unequal_at:
                unequal_at = (
                    f"{header_location()} has length {current_length}, "
                    f"expected {first_length}"
                )
            if current_ungapped % 3 and not ungapped_at:
                ungapped_at = (
                    f"{header_location()} has ungapped length {current_ungapped}"
                )

    for line_number, raw_line in enumerate(handle, start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if len(line) == 1:
                raise SequenceContractError(
                    f"Empty FASTA header at line {line_number}: {path}"
                )
            if record_count:
                finish_record()
            record_count += 1
            current_id = _record_id(line)
            header_line = line_number
            current_length = current_ungapped = 0
            continue
        if not record_count:
            raise SequenceContractError(
                f"FASTA sequence data appears before the first header at line {line_number}: {path}"
            )
        sequence = "".join(line.split()).upper()
        if invalid_character.search(sequence):
            if not invalid:
                invalid_at = f"record {current_id!r} at line {line_number}"
            invalid.update(set(sequence) - allowed)
        current_length += len(sequence)
        if codon_profile:
            current_ungapped += (
                len(sequence)
                - sequence.count("-")
                - sequence.count("?")
                - sequence.count(".")
            )
        residues += len(sequence)

    if not record_count:
        raise SequenceContractError(f"FASTA contains no records: {path}")
    finish_record()
    if empty_at:
        raise SequenceContractError(
            f"FASTA contains an empty sequence: {path}, {empty_at}"
        )
    if invalid:
        rendered = "".join(sorted(invalid))
        raise SequenceContractError(
            f"FASTA contains characters outside the {expected} alphabet: "
            f"{rendered} ({path}), {invalid_at}"
        )

    if codon_profile:
        if unequal_at:
            raise SequenceContractError(
                f"Codon FASTA is not an alignment: {path}, {unequal_at}"
            )
        if first_length % 3:
            raise SequenceContractError(
                f"Codon FASTA aligned length is not a multiple of three: "
                f"{first_length} ({path}), {first_header}"
            )
        if ungapped_at:
            raise SequenceContractError(
                f"Codon FASTA has ungapped sequence lengths that are not multiples of three: "
                f"{path}, {ungapped_at}"
            )

    return FastaSummary(
        records=record_count,
        residues=residues,
        aligned_length=first_length,
    )
