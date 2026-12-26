"""Aligned FASTA filtering. Positions in the optional mask refer to input sites."""

import math
import sys
from array import array
from collections import Counter
from contextlib import nullcontext
from functools import lru_cache
from itertools import accumulate, pairwise
from struct import Struct

from cdskit import _trim
from cdskit.atomicio import atomic_output_paths
from cdskit.cliutil import resolve_threads
from cdskit.sequence_io import open_text


def _read(path):
    headers: list[str] = []
    rows = []
    ids = set()
    parts: list[str] = []
    with nullcontext(sys.stdin) if path == "-" else open_text(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if headers:
                    rows.append("".join(parts).encode("ascii"))
                    parts.clear()
                title = line[1:].strip()
                name = title.split(None, 1)[0] if title else ""
                if not name or name in ids:
                    raise ValueError(f"Expected unique, nonempty FASTA IDs: {name!r}")
                ids.add(name)
                headers.append(title)
            elif line.strip():
                if not headers:
                    raise ValueError("Expected a FASTA header")
                parts.append("".join(line.split()))
    rows.append("".join(parts).encode("ascii"))
    if not headers or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Expected nonempty aligned FASTA rows of equal length")
    return headers, rows


def _smart_threshold(fractions):
    """Largest change of cumulative slopes in the gappiest half of the spectrum."""
    counts = Counter(fractions)
    x = sorted(counts, reverse=True)
    y = list(accumulate(counts[k] / len(fractions) for k in x))
    slope = [(y[i + 1] - y[i]) / (x[i] - x[i + 1]) for i in range((len(x) - 1) // 2)]
    if not slope:
        return 1.0
    changes = [abs(b - a) for a, b in pairwise(slope)]
    return x[changes.index(max(changes)) if changes else 0]


def _classification(states, repeated):
    if repeated > 1:
        return "parsimony-informative"
    if repeated:
        return "constant" if states == 1 else "singleton"
    return "other"


def _gap_mask(data, width, n, args, threads):
    codon = args.seq_type == "codon"
    profile = _trim.profile(
        data.upper(), width, "-?*XNRYSWKMBDHV" if codon else "-?*XBZJ", threads
    )
    # Match four-decimal nearest-even rounding before comparing with the cutoff.
    fractions = [round(g / n * 10000) / 10000 for g, _, _ in profile]
    limit = _smart_threshold(fractions) if args.mode == "smart-gap" else args.gaps
    keep = bytes(f < limit for f in fractions)
    if codon:
        keep = b"".join(
            b"\1" * 3 if all(keep[i : i + 3]) else b"\0" * 3 for i in range(0, width, 3)
        )
    log = ""
    if args.log:
        log = "".join(
            f"{i + 1} {'keep' if keep[i] else 'trim'} {_classification(a, b)} {fractions[i]}\n"
            for i, (_, a, b) in enumerate(profile)
        )
    return keep, log


_FLOAT = Struct("f")


def _single(x):
    return _FLOAT.unpack(_FLOAT.pack(x))[0]


def _gap_cutoff(gaps, n):
    """Second-slope gap rule using the occupied bins of the gap histogram."""
    counts = Counter(gaps)
    x = sorted(counts)
    slope = []
    for a, b, c in zip(x, x[1:], x[2:], strict=False):
        rise = _single((c - a) / n)
        mass = _single((counts[c] + counts[b]) / len(gaps))
        slope.append(_single(rise / mass))
    ratios = [_single(slope[i] / slope[max(0, i - 2)]) for i in range(1, len(slope))]
    return x[1 + ratios.index(max(ratios))] if ratios else x[0]


@lru_cache(maxsize=1)
def _distances():
    from Bio.Align import substitution_matrices

    matrix = substitution_matrices.load("BLOSUM62")
    states = "ARNDCQEGHILKMFPSTWYV"
    vectors = [[matrix[a, b] for b in states] for a in states]
    table = array("f", [0]) * 65536
    for a, u in zip(states, vectors, strict=True):
        for b, v in zip(states, vectors, strict=True):
            table[ord(a) * 256 + ord(b)] = math.dist(u, v)
    return table.tobytes()


def _strict_blocks(pass_sites):
    """Rescue isolated failures, then require contiguous runs of at least five."""
    n = len(pass_sites)
    keep = bytearray(n)
    start = 0
    for i in range(n + 1):
        if i < n:
            left = pass_sites[max(0, i - 2) : i]
            right = pass_sites[i + 1 : i + 3]
            if i == 1:
                right = right[:1]
            required = 2 if i in (0, 1, n - 1) else 3
            if pass_sites[i] or sum(left) + sum(right) >= required:
                continue
        if i - start >= 5:
            keep[start:i] = b"\1" * (i - start)
        start = i + 1
    return bytes(keep)


def _automated(rows, threads):
    width = len(rows[0])
    n = len(rows)
    data = b"".join(rows).upper()
    gaps = [g for g, _, _ in _trim.profile(data, width, "-", threads)]
    cutoff = _gap_cutoff(gaps, n)
    keep = bytes(g <= cutoff and g < n for g in gaps)
    encoded = data.translate(bytes.maketrans(b"-X", b"\0\0"))
    if _trim.gap_rule(encoded, width, threads):
        return keep
    scores = array("f", _trim.conservation(encoded, width, threads, _distances()))
    scores_by_site = [
        s if g / n < 0.8 else 0.0 for s, g in zip(scores, gaps, strict=True)
    ]
    good = sorted(
        (s for k, s in zip(keep, scores_by_site, strict=True) if k), reverse=True
    )
    threshold = 0.0
    # The cumulative fraction is single precision before comparison with
    # 20% and 80%. Exactly one or four fifths rounds just above the boundary.
    if len(good) > 5:
        top, low = good[(len(good) - 1) // 5 - 1], good[(4 * len(good) - 1) // 5 - 1]
        if low:
            threshold = _single(low * (top / low) ** 0.1)
    blocks = _strict_blocks(
        [bool(k and s >= threshold) for k, s in zip(keep, scores_by_site, strict=True)]
    )
    return bytes(k and g < n for k, g in zip(blocks, gaps, strict=True))


def _auto_mask(rows, args, threads):
    if args.seq_type == "aa":
        return _automated(rows, threads)
    from cdskit.translate import translate_sequence_string

    amino = [
        translate_sequence_string(
            r.decode("ascii").upper(), args.codontable, False
        ).encode("ascii")
        for r in rows
    ]
    return b"".join(bytes([k]) * 3 for k in _automated(amino, threads))


def _write_alignment(handle, headers, result, width, args, audit):
    import re

    usable = re.compile(b"[ACDEFGHIKLMNPQRSTVWYBZJ]", re.IGNORECASE)
    written = 0
    if audit:
        audit.write("gene_id\treason\n")
    for i, header in enumerate(headers):
        seq = result[i * width : (i + 1) * width]
        if args.mode == "automated1" and not seq.strip(b"-"):
            continue
        if args.drop_empty_rows:
            empty = (
                not seq.strip(b"NX-?nx")
                if args.seq_type == "codon"
                else not usable.search(seq)
            )
            if empty:
                if audit:
                    audit.write(
                        header.split()[0] + "\tno_usable_residues_after_trimming\n"
                    )
                continue
        handle.write(f">{header}\n{seq.decode('ascii')}\n")
        written += 1
    if args.drop_empty_rows and not written:
        raise ValueError("Trimming removed every sequence")


def _write_map(path, mask):
    with open_text(path, "wt") as out:
        out.write("original_position\tfinal_position\n")
        final = 0
        for i, keep in enumerate(mask, 1):
            final += keep
            out.write(f"{i}\t{final if keep else ''}\n")


def _trim_file(args, source, destination, outputs, threads):
    headers, rows = _read(source)
    width = len(rows[0])
    if args.seq_type == "codon" and width % 3:
        raise ValueError("Codon alignment width must be divisible by three")
    if args.mode == "automated1":
        mask, log = _auto_mask(rows, args, threads), ""
        data = b"".join(rows)
    else:
        data = b"".join(rows)
        del rows
        mask, log = _gap_mask(data, width, len(headers), args, threads)
    if not any(mask):
        raise ValueError("Trimming removed every column")
    projected = _trim.project(data, mask)
    del data
    if args.min_codon_count is not None:
        from cdskit.hammer import select_trimmed_codons

        selected = select_trimmed_codons(
            projected, sum(mask), len(headers), args.codontable, args.min_codon_count
        )
        if not any(selected):
            raise ValueError("Trimming removed every column")
        if not all(selected):
            projected = _trim.project(projected, selected)
            it = iter(selected)
            mask = bytes(next(it) if k else 0 for k in mask)
    if args.log:
        with open_text(outputs[args.log], "wt") as handle:
            handle.write(log)
    if args.column_map:
        _write_map(outputs[args.column_map], mask)
    with (
        (
            open_text(outputs[args.excluded_rows], "wt")
            if args.excluded_rows
            else nullcontext(None)
        ) as audit,
        (
            nullcontext(sys.stdout)
            if destination == "-"
            else open_text(destination, "wt")
        ) as output,
    ):
        _write_alignment(output, headers, projected, sum(mask), args, audit)
        if destination == "-":
            output.flush()


def _validate_trim_options(args):
    if args.inseqformat != "fasta" or args.outseqformat != "fasta":
        raise ValueError("trim requires FASTA input and output")
    if not 0 <= args.gaps <= 1:
        raise ValueError("--gaps must be in [0, 1]")
    if args.log and (args.mode == "automated1" or args.log == "-"):
        raise ValueError("--log needs a file and gappy or smart-gap mode")
    if args.excluded_rows and not args.drop_empty_rows:
        raise ValueError("--excluded_rows requires --drop_empty_rows.")
    if "-" in (args.column_map, args.excluded_rows):
        raise ValueError("Trim reports require named files.")
    if args.min_codon_count is not None:
        if (
            args.seq_type != "codon"
            or args.min_codon_count < 1
            or args.mode == "automated1"
        ):
            raise ValueError(
                "--min_codon_count requires a positive count and codon gap trimming."
            )


def trim_main(args):
    _validate_trim_options(args)
    threads = resolve_threads(args.threads)
    if args.pair:
        with atomic_output_paths(dst for _, dst in args.pair) as staged:
            for (src, _), dst in zip(args.pair, staged, strict=True):
                _trim_file(args, src, dst, {}, threads)
        return
    paths = [
        p
        for p in (args.outfile, args.log, args.column_map, args.excluded_rows)
        if p and p != "-"
    ]
    with atomic_output_paths(paths) as staged:
        outputs = dict(zip(paths, staged, strict=True))
        _trim_file(args, args.seqfile, outputs.get(args.outfile, "-"), outputs, threads)
