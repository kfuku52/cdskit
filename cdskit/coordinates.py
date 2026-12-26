"""Bulk alignment coordinates and pairwise amino-acid identity."""

import argparse
from functools import lru_cache
from itertools import product
import json
from math import isfinite
from pathlib import Path

from cdskit import _strict_json
from cdskit.atomicio import atomic_output_path, validate_distinct_paths
from cdskit.column_mapping import analyze_mapping
from cdskit.translate import translate_sequence_string
from cdskit.util import stop_if_invalid_codontable

_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_OBSERVED_AA = frozenset(_AMINO_ACIDS)
_AA_BYTES = bytes(_AMINO_ACIDS.find(chr(code)) + 1 for code in range(256))
_CONCRETE_BASES = frozenset("ACGT")
_CONCRETE_CODONS = frozenset("".join(codon) for codon in product("ACGT", repeat=3))
_NONCONCRETE_BYTES = bytes(int(chr(code) not in _CONCRETE_BASES) for code in range(256))


def r_functions_path():
    return Path(__file__).with_name("data_r") / "coordinates.R"


def trimmed_mapping(trimmed, untrimmed, gap="04", *, ambiguity="leftmost"):
    if ambiguity not in {"leftmost", "unresolved", "error"}:
        raise ValueError("Unknown ambiguity policy")
    trimmed = [trimmed] if isinstance(trimmed, str) else trimmed
    untrimmed = [untrimmed] if isinstance(untrimmed, str) else untrimmed
    positions = [i for i, token in enumerate(trimmed) if token != gap]
    source = [token for token in untrimmed if token != gap]
    target = [trimmed[i] for i in positions]
    analysis = analyze_mapping(source, target)
    result: list[int | None] = [None] * len(trimmed)
    if analysis.status == "ambiguous" and ambiguity == "error":
        raise ValueError("Ambiguous trimmed-to-untrimmed correspondence")
    if analysis.status != "unmatched" and not (
        analysis.status == "ambiguous" and ambiguity == "unresolved"
    ):
        for index, site in zip(positions, analysis.leftmost, strict=True):
            result[index] = site + 1
    return dict(status=analysis.status, mapping=result)


def _mask_identity_codons(sequence):
    if (
        type(sequence) is str
        and len(sequence) >= 384
        and len(sequence) % 3 == 0
        and sequence.isascii()
    ):
        import numpy as np

        masked = bytearray(sequence, "ascii")
        flags = np.frombuffer(masked.translate(_NONCONCRETE_BYTES), dtype=np.bool_)
        unusable = flags[::3] | flags[1::3] | flags[2::3]
        if not unusable.any():
            return sequence
        np.frombuffer(masked, dtype=np.uint8).reshape(-1, 3)[unusable] = ord("N")
        return masked.decode("ascii")
    triplets = (sequence[i : i + 3] for i in range(0, len(sequence), 3))
    if type(sequence) is str:
        return "".join(
            codon if codon in _CONCRETE_CODONS else "NNN" for codon in triplets
        )
    return "".join(
        codon if set(codon) <= _CONCRETE_BASES else "NNN" for codon in triplets
    )


def _scalar_identity(first, second):
    observed = identical = 0
    for a, b in zip(first, second, strict=True):
        if a in _OBSERVED_AA and b in _OBSERVED_AA:
            observed += 1
            identical += a == b
    return identical / observed if observed else None


def _pack_residues(sequence):
    if type(sequence) is not str or not sequence.isascii():
        return None
    import numpy as np

    codes = np.frombuffer(sequence.encode("ascii").translate(_AA_BYTES), dtype=np.uint8)

    def pack(values):
        return int.from_bytes(
            np.packbits(values, bitorder="little").tobytes(), "little"
        )

    # Five bits identify each canonical residue. One bitset tracks which
    # positions participate in a comparison at all.
    return pack(codes > 0), tuple(pack(codes & (1 << bit)) for bit in range(5))


def _packed_identity(first, second):
    common = first[0] & second[0]
    if not common:
        return None
    different = 0
    for a, b in zip(first[1], second[1], strict=True):
        different |= a ^ b
    return (common & ~different).bit_count() / common.bit_count()


def pairwise_identity(sequences, pairs, *, mode="protein", genetic_code=1):
    if mode not in {"cds", "protein"}:
        raise ValueError("Expected cds or protein")
    lengths = {len(s) for s in sequences.values()}
    if len(lengths) > 1:
        raise ValueError("Sequence identity requires an alignment")
    length = next(iter(lengths), 0)
    proteins = dict(sequences)
    if mode == "cds":
        for name, sequence in proteins.items():
            if len(sequence) % 3:
                raise ValueError("CDS alignment length is not divisible by three")
            masked = _mask_identity_codons(sequence)
            proteins[name] = translate_sequence_string(masked, genetic_code, False)
        length //= 3
    use_packed = type(pairs) in (list, tuple) and len(pairs) >= 32 and length >= 256
    cache_size = max(2, min(512, (8 * 1024 * 1024) // (length + 256)))

    @lru_cache(maxsize=cache_size)
    def packed(name):
        return _pack_residues(proteins[name])

    values: list[float | None] = []
    for left, right in pairs:
        if left not in proteins or right not in proteins:
            values.append(None)
            continue
        if use_packed:
            first, second = packed(left), packed(right)
            if first is not None and second is not None:
                values.append(_packed_identity(first, second))
                continue
        values.append(_scalar_identity(proteins[left], proteins[right]))
    return values


def _required(request, field):
    if field not in request:
        raise ValueError(f"Missing required field {field!r}")
    return request[field]


def _id_map(request, field):
    values = _required(request, field)
    if not isinstance(values, dict):
        raise ValueError(f"{field} must be a JSON object keyed by ID")
    return values


def _token_error(value):
    if isinstance(value, (dict, list)):
        return "must be a scalar token"
    if isinstance(value, float) and not isfinite(value):
        return "must be a finite number"
    return None


def _token_map(request, field):
    values = _id_map(request, field)
    for key, tokens in values.items():
        if isinstance(tokens, str):
            continue  # R can serialize a one-element vector as a single string.
        if not isinstance(tokens, list):
            raise ValueError(f"{field}[{key!r}] must be a string or an array of tokens")
        for index, token in enumerate(tokens):
            if problem := _token_error(token):
                raise ValueError(f"{field}[{key!r}][{index}] {problem}")
    return values


def _mapping_request(request):
    trimmed = _token_map(request, "trimmed")
    untrimmed = _token_map(request, "untrimmed")
    gap = request.get("gap", "04")
    if problem := _token_error(gap):
        raise ValueError(f"gap {problem}")
    ambiguity = request.get("ambiguity", "leftmost")
    if ambiguity not in ("leftmost", "unresolved", "error"):
        raise ValueError("ambiguity must be 'leftmost', 'unresolved' or 'error'")
    result = {}
    for key, tokens in trimmed.items():
        try:
            result[key] = trimmed_mapping(
                tokens, untrimmed.get(key, []), gap, ambiguity=ambiguity
            )
        except ValueError as exc:
            raise ValueError(f"trimmed[{key!r}]: {exc}") from exc
    return result


def _identity_request(request):
    sequences = _id_map(request, "sequences")
    for key, sequence in sequences.items():
        if not isinstance(sequence, str):
            raise ValueError(f"sequences[{key!r}] must be a string")
    pairs = _required(request, "pairs")
    if not isinstance(pairs, list):
        raise ValueError("pairs must be an array")
    for index, pair in enumerate(pairs):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(name, str) for name in pair)
        ):
            raise ValueError(f"pairs[{index}] must be an array of two string IDs")
    mode = _required(request, "mode")
    if mode not in ("protein", "cds"):
        raise ValueError("mode must be 'protein' or 'cds'")
    code = _required(request, "genetic_code")
    if type(code) not in (int, str):
        raise ValueError("genetic_code must be an integer ID or a table name")
    stop_if_invalid_codontable(code, label="genetic_code")
    return pairwise_identity(sequences, pairs, mode=mode, genetic_code=code)


def _run_request(request):
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object")
    operation = _required(request, "operation")
    if operation == "mapping":
        return _mapping_request(request)
    if operation == "identity":
        return _identity_request(request)
    raise ValueError("Unknown coordinate operation, expected 'mapping' or 'identity'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="Input JSON coordinate request")
    parser.add_argument("response", help="Output JSON response")
    args = parser.parse_args()
    validate_distinct_paths([args.request], [args.response])
    try:
        request = _strict_json.loads(Path(args.request).read_text(encoding="utf-8-sig"))
        result = _run_request(request)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid coordinate request {args.request}: {exc}") from exc
    with atomic_output_path(args.response) as output:
        Path(output).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"cdskit.coordinates: {exc}".rstrip()) from None
