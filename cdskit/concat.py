"""Assemble an ordered codon supermatrix through a disk-backed transpose."""

import csv
import json
import re
from itertools import chain, pairwise
from pathlib import Path
from tempfile import TemporaryFile

from Bio.SeqIO.FastaIO import SimpleFastaParser

from cdskit.output_bundle import new_directory
from cdskit.sequence_io import open_text
from cdskit.tsvio import read_tsv

_BAD_DNA = re.compile(rb"[^ACGTRYSWKMBDHVN?-]")
_GAP = re.compile(rb"-+")
_FILL_GAPS = bytes.maketrans(b"\0", b"-")


def _identifiers(rows, key, pattern, path):
    names = [row[key] for row in rows]
    if not names:
        raise ValueError(f"{path}: no {key} entries in manifest")
    seen = set()
    for name in names:
        if not re.fullmatch(pattern, name):
            raise ValueError(f"{path}: missing or invalid {key} {name!r}")
        if name in seen:
            raise ValueError(f"{path}: duplicate {key} {name!r}")
        seen.add(name)
    return names


def _unique_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON key {key!r}")
        data[key] = value
    return data


def _invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def _backtrim_sites(data, length):
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    if data.get("status") != "success":
        raise ValueError('status must be "success"')
    if data.get("output_complete") is not True:
        raise ValueError("output_complete must be true")
    index_base = data.get("index_base")
    if type(index_base) is not int or index_base != 0:
        raise ValueError("index_base must be the integer 0")
    target_length = data.get("target_column_count")
    if type(target_length) is not int or target_length != length:
        raise ValueError(
            f"target_column_count must be the integer {length} for this alignment"
        )
    source_length = data.get("source_column_count")
    if type(source_length) is not int or source_length < length:
        raise ValueError(f"source_column_count must be an integer of at least {length}")
    sites = data.get("selected_sites")
    if not isinstance(sites, list) or len(sites) != length:
        raise ValueError(
            f"expected one selected_sites entry per alignment codon ({length} total)"
        )
    if any(type(site) is not int or not 0 <= site < source_length for site in sites):
        raise ValueError(
            f"selected_sites must contain integers from 0 to {source_length - 1}"
        )
    if any(a >= b for a, b in pairwise(sites)):
        raise ValueError("selected_sites must be strictly increasing")
    return [site + 1 for site in sites]


def _source_sites(row, parent, length):
    if not row.get("backtrim_json"):
        return range(1, length + 1)
    path = parent / row["backtrim_json"]
    context = f"backtrim JSON mapping for gene {row['gene']} ({path})"
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
        return _backtrim_sites(data, length)
    except OSError as exc:
        raise ValueError(f"Cannot read {context}: {exc.strerror}") from exc
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid {context}: {exc}") from exc


def _store_gene(path, labels, spool, base, coverage, gene):
    width = 0
    present: dict[str, int] = {}
    cursor = spool.tell()
    context = f"gene {gene} ({path})"
    with open_text(path) as handle:
        # Reject preambles, then replay the header even on nonseekable inputs.
        first = next(handle, "")
        if not first.startswith(">"):
            raise ValueError(f"{context}: expected FASTA header at start of file")
        for header, sequence in SimpleFastaParser(chain((first,), handle)):
            label = header.split(maxsplit=1)[0] if header.strip() else ""
            if label not in labels:
                raise ValueError(f"{context}: unknown taxon {label!r}")
            if label in present:
                raise ValueError(f"{context}: duplicate taxon {label!r}")
            seq = sequence.upper().encode("ascii")
            if not seq or len(seq) % 3 or _BAD_DNA.search(seq):
                raise ValueError(f"{context}: invalid codon alignment for {label}")
            if width and len(seq) != width:
                raise ValueError(f"{context}: unequal aligned lengths")
            if any(m.start() % 3 or m.end() % 3 for m in _GAP.finditer(seq)):
                raise ValueError(f"{context}: partial codon gap for {label}")
            width = len(seq)
            target = base + labels[label] * width
            if target != cursor:
                spool.seek(target)
            spool.write(seq)
            cursor = target + width
            present[label] = width - seq.count(b"-") - seq.count(b"?") - seq.count(b"N")
    if not present:
        raise ValueError(f"{context}: empty alignment")
    for label in labels:
        coverage.writerow(
            (gene, label, int(label in present), width // 3, present.get(label, 0))
        )
    spool.truncate(base + len(labels) * width)
    return width


def _transpose(spool, blocks, labels, handle):
    # Read a batch of taxa contiguously from each gene. Bound scratch by row width.
    step = max(1, (4 << 20) // sum(width for _, width in blocks))
    for first in range(0, len(labels), step):
        size = min(step, len(labels) - first)
        parts = []
        for base, width in blocks:
            spool.seek(base + first * width)
            parts.append(memoryview(spool.read(size * width).translate(_FILL_GAPS)))
        for i in range(size):
            handle.write(b">" + labels[first + i].encode("utf-8") + b"\n")
            handle.write(
                b"".join(
                    p[i * w : (i + 1) * w]
                    for p, (_, w) in zip(parts, blocks, strict=True)
                )
            )
            handle.write(b"\n")


def concat_main(args):
    labels = _identifiers(
        read_tsv(args.taxa_tsv, ["taxon"]),
        "taxon",
        r"[^\s>\x00-\x1f\x7f]+",
        args.taxa_tsv,
    )
    by_label = {label: i for i, label in enumerate(labels)}
    rows = read_tsv(args.genes_tsv, ["gene", "alignment"])
    _identifiers(rows, "gene", r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.genes_tsv)
    parent = Path(args.genes_tsv).parent
    blocks = []
    base = end = 0
    with (
        new_directory(args.out_dir) as out,
        TemporaryFile(dir=out) as spool,
        (out / "coverage.tsv").open("w", encoding="utf-8", newline="") as cov,
        (out / "sites.tsv").open("w", encoding="utf-8") as sites,
        (out / "partitions.txt").open("w", encoding="utf-8") as partitions,
        (out / "partitions.tsv").open("w", encoding="utf-8") as ranges,
    ):
        coverage = csv.writer(cov, delimiter="\t", lineterminator="\n")
        coverage.writerow(
            ("gene", "taxon", "present", "aligned_codons", "nonmissing_nt")
        )
        ranges.write("gene\tnt_start\tnt_end\tcodon_start\tcodon_end\n")
        sites.write("matrix_codon\tgene\talignment_codon\tsource_codon\n")
        for row in rows:
            gene = row["gene"]
            if not row["alignment"]:
                raise ValueError(
                    f"{args.genes_tsv}: missing alignment path for gene {gene}"
                )
            width = _store_gene(
                parent / row["alignment"], by_label, spool, base, coverage, gene
            )
            blocks.append((base, width))
            codon = end // 3
            for i, source in enumerate(_source_sites(row, parent, width // 3), 1):
                sites.write(f"{codon + i}\t{gene}\t{i}\t{source}\n")
            partitions.write(f"DNA, {gene} = {end + 1}-{end + width}\n")
            ranges.write(
                f"{gene}\t{end + 1}\t{end + width}\t{codon + 1}\t{(end + width) // 3}\n"
            )
            base += len(labels) * width
            end += width
        with (out / "alignment.fa").open("wb") as handle:
            _transpose(spool, blocks, labels, handle)
