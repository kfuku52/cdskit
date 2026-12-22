"""Export IQ-TREE marginal amino-acid posteriors, keeping masks separate."""

from __future__ import annotations

import csv
from contextlib import nullcontext
from functools import lru_cache
import sys

import numpy as np

from cdskit.alignment_io import (
    GAPS,
    read_fasta,
    validate_alphabet,
    write_fasta,
    write_table,
)
from cdskit.asr_tree import matched_nodes, site_support
from cdskit.codonutil import analyze_codon, get_forward_table
from cdskit.output_bundle import new_directory
from cdskit.sequence_io import open_text
from cdskit.tsvio import validate_fieldnames

AA = "ACDEFGHIKLMNPQRSTVWY"
PP = tuple(f"p_{a}" for a in AA)
FIELDS = (
    "sequence",
    "node",
    "site",
    "position",
    "residue",
    "iqtree_state",
    "mask_reason",
    "occupancy",
    "groups",
    "indel_margin",
    "best",
    "p_best",
    "second",
    "p_second",
    *PP,
)


def _ids(value, allowed):
    if value is None:
        return list(allowed)
    keys = [item.strip() for item in value.split(",")]
    if not all(keys) or len(keys) != len(set(keys)):
        raise ValueError("Expected distinct nonempty IDs.")
    unknown = set(keys).difference(allowed)
    if unknown:
        raise ValueError(f"Unknown IDs: {', '.join(sorted(unknown))}")
    return keys


def _selection(args, named, labels):
    if args.branches is not None:
        by_label = {str(labels[node]): name for name, node in named.items()}
        return {f"nl{key}": by_label[key] for key in _ids(args.branches, by_label)}
    return {name: name for name in _ids(args.nodes, named)}


@lru_cache(maxsize=8192)
def _codon_aa(codon, table):
    if all(base in "-." for base in codon):
        return "-", False
    meaning = analyze_codon(codon, table, context="ordinary")
    if meaning.invalid:
        raise ValueError(f"Invalid codon in tip alignment: {codon}")
    if meaning.missing or meaning.definite_stop or codon.replace("X", "N") == "NNN":
        return "X", False
    return (meaning.amino_acids[0] if len(meaning.amino_acids) == 1 else "X"), bool(
        meaning.amino_acids
    )


def _prepare_tips(raw, columns, table):
    if len({len(seq) for seq in raw.values()}) != 1:
        raise ValueError("Expected aligned, equal-length tip sequences.")
    if set(columns) == set(PP):
        validate_alphabet({k: v.translate(GAPS) for k, v in raw.items()}, "aa")
        return raw, [AA.index(col[2:]) for col in columns], None
    code = get_forward_table(table)
    if set(columns) != {f"p_{c}" for c in code}:
        raise ValueError(
            "Expected 20 amino acid probabilities or all sense codons for the chosen code."
        )
    if len(next(iter(raw.values()))) % 3:
        raise ValueError("Codon alignment length must be divisible by three.")
    tips = {}
    presence = {}
    for key, seq in raw.items():
        calls = [_codon_aa(seq[i : i + 3], table) for i in range(0, len(seq), 3)]
        tips[key] = "".join(residue for residue, _ in calls)
        presence[key] = np.array([known for _, known in calls])
    return tips, [AA.index(code[col[2:]]) for col in columns], presence


def _selected_rows(stream, known, selected):
    # IQ-TREE usually groups rows by node. Once a name is verified, its
    # following unrequested rows need only a prefix check, including the tab.
    skip = None
    for line in stream:
        if skip and line.startswith(skip):
            continue
        if line.startswith("#") or line.isspace():
            continue
        node, sep, rest = line.partition("\t")
        if not sep or node not in known:
            raise ValueError(f"Unexpected IQ-TREE node: {node}")
        if node not in selected:
            skip = node + "\t"
            continue
        yield node, rest


def _read_states(args, raw, names, known):
    source = nullcontext(sys.stdin) if args.state == "-" else open_text(args.state)
    with source as stream:
        first = next((s for s in stream if not s.startswith("#") and s.strip()), "")
        header = first.rstrip("\r\n").split("\t")
        validate_fieldnames(header, args.state)
        if header[:3] != ["Node", "Site", "State"]:
            raise ValueError("Expected IQ-TREE Node, Site and State columns.")
        tips, indices, presence = _prepare_tips(raw, header[3:], args.codontable)
        width = len(next(iter(tips.values())))
        matrices = {name: np.zeros((width, 20)) for name in names}
        calls = {name: np.full(width, "", dtype="U3") for name in names}
        states = {col[2:] for col in header[3:]}
        unknown = {"?", "???", "-", "---"}
        for node, rest in _selected_rows(stream, known, matrices):
            site_text, state, values = rest.split("\t", 2)
            site = int(site_text)
            if not 1 <= site <= width or calls[node][site - 1]:
                raise ValueError(f"Duplicate or out-of-range site: {node} {site}")
            calls[node][site - 1] = state
            pp = [float(v) for v in values.split("\t")]
            if len(pp) != len(indices) or not all(0 <= p <= 1 for p in pp):
                raise ValueError(f"Invalid probabilities: {node} {site}")
            if state not in unknown and state not in states:
                raise ValueError(f"Invalid state: {node} {site} {state}")
            if abs(sum(pp) - 1) > 0.001:
                if state in unknown and not any(pp):
                    continue
                raise ValueError(f"Probabilities do not sum to one: {node} {site}")
            marginal = np.bincount(indices, weights=pp, minlength=20)
            if presence is not None:
                # Rounded synonymous probabilities can sum to more than one.
                marginal /= marginal.sum()
            matrices[node][site - 1] = marginal
        for node, coverage in calls.items():
            if "" in coverage:
                raise ValueError(
                    f"Missing site(s) for {node}, expected sites 1..{width}."
                )
    return tips, matrices, calls, presence


def _mask_reasons(args, info, root):
    reasons = np.full(len(info.occupancy), "", dtype="U24")
    if args.mask == "csubst" and not root:
        reasons[info.groups < 2] = "insufficient_groups"
    elif args.mask == "occupancy":
        reasons[info.occupancy < args.min_occupancy] = "low_occupancy"
    elif args.mask == "indel":
        reasons[info.indel_margin < 0] = "inferred_gap"
        reasons[info.indel_margin == 0] = "indel_tie"
        reasons[info.occupancy == 0] = "no_descendant_data"
    return reasons


def _export_node(writer, seq_id, name, matrix, calls, reasons, info):
    ranks = np.argsort(-matrix, axis=1, kind="stable")
    rows = np.arange(len(matrix))
    best = matrix[rows, ranks[:, 0]]
    second = matrix[rows, ranks[:, 1]]
    reasons[best == 0] = "no_posterior"
    reasons[(reasons == "") & np.isin(calls, ["?", "???", "-", "---"])] = (
        "unknown_state"
    )
    keep = reasons == ""
    sequence = []
    position = 0
    for i, pp in enumerate(matrix):
        top, alt = ranks[i, :2]
        residue = AA[top] if keep[i] else "-"
        sequence.append(residue)
        position += int(keep[i])
        writer.writerow(
            (
                seq_id,
                name,
                i + 1,
                position if keep[i] else "NA",
                residue,
                calls[i],
                reasons[i],
                format(info.occupancy[i], ".8g"),
                info.groups[i],
                "NA" if info.indel_margin is None else info.indel_margin[i],
                AA[top] if best[i] else "NA",
                best[i],
                AA[alt] if second[i] else "NA",
                second[i],
                *pp.tolist(),
            )
        )
    retained = best[keep]
    stats = (
        seq_id,
        name,
        position,
        len(matrix) - position,
        float(retained.mean()) if position else "NA",
        int(np.sum(retained < 0.8)),
        int(np.sum(second[keep] > 0.2)),
        float((1 - retained).sum()),
    )
    return "".join(sequence), stats


def asr_main(args):
    if (args.branches is not None or args.mask != "none") and not args.rooted_tree:
        raise ValueError("Provide --rooted_tree for branch labels and site masking.")
    if args.min_occupancy is not None and (
        args.mask != "occupancy" or not 0 <= args.min_occupancy <= 1
    ):
        raise ValueError(
            "--min_occupancy requires --mask occupancy and a fraction in [0, 1]."
        )
    if args.terminal_gaps and args.mask != "indel":
        raise ValueError("--terminal_gaps requires --mask indel.")
    if args.mask == "occupancy" and args.min_occupancy is None:
        args.min_occupancy = 0.5
    if args.mask == "indel" and not args.terminal_gaps:
        args.terminal_gaps = "missing"
    raw = read_fasta(args.seqfile, aligned=True)
    nodes, named, labels = matched_nodes(args.treefile, args.rooted_tree, raw)
    if (args.mask != "none" or args.branches is not None) and len(nodes[0].clades) != 2:
        raise ValueError("Use a bifurcating root for branch IDs and clade masks.")
    selected = _selection(args, named, labels)
    if set(selected).intersection(raw):
        raise ValueError("Output ancestor IDs conflict with tip IDs.")
    included = _ids(args.include_tips, raw) if args.include_tips is not None else []
    with new_directory(args.out_dir) as dest:
        tips, matrices, calls, presence = _read_states(
            args, raw, selected.values(), named
        )
        support = site_support(
            nodes,
            [named[n] for n in selected.values()],
            tips,
            args.terminal_gaps,
            presence,
        )
        aligned = {key: tips[key] for key in included}
        summary = []
        with open_text(dest / "posterior.tsv.gz", "wt", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(FIELDS)
            for seq_id, name in selected.items():
                info = support[named[name]]
                reasons = _mask_reasons(args, info, named[name] is nodes[0])
                aligned[seq_id], stats = _export_node(
                    writer, seq_id, name, matrices[name], calls[name], reasons, info
                )
                minimum = args.min_occupancy if args.mask == "occupancy" else "NA"
                summary.append((*stats, args.mask, minimum, args.terminal_gaps or "NA"))
        write_fasta(dest / "alignment.fa", aligned, aligned)
        ungapped = {key: aligned[key].translate(GAPS) for key in selected}
        write_fasta(
            dest / "ancestors.fa",
            ungapped,
            (key for key, seq in ungapped.items() if seq),
        )
        write_table(
            dest / "summary.tsv",
            (
                "sequence",
                "node",
                "length",
                "masked",
                "mean_max_pp",
                "max_pp_below_0.8",
                "second_pp_above_0.2",
                "expected_aa_errors",
                "mask",
                "min_occupancy",
                "terminal_gaps",
            ),
            summary,
        )
        write_table(
            dest / "node_map.tsv",
            ("node", "branch_id", "selected"),
            (
                (
                    name,
                    labels[node] if args.rooted_tree else "NA",
                    int(name in matrices),
                )
                for name, node in named.items()
            ),
        )
