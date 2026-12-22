"""Match IQ-TREE vertices and assess site presence on the requested rooting."""

from dataclasses import dataclass

import numpy as np
from Bio import Phylo

from cdskit.sequence_io import open_text


def _read_tree(path, tips):
    # Keep numeric internal names as identifiers, including leading zeroes.
    with open_text(path) as handle:
        root = Phylo.read(handle, "newick", comments_are_confidence=True).root
    nodes = [root]
    for node in nodes:
        if len(node.clades) == 1:
            raise ValueError(f"Unary node in {path}.")
        nodes.extend(node.clades)
    leaves = [node.name for node in nodes if not node.clades]
    if len(leaves) != len(tips) or set(leaves) != set(tips):
        raise ValueError(f"Tree tips must match the FASTA IDs exactly once: {path}.")
    return nodes


def _partitions(nodes, ranks):
    """The unordered incident tip sets identify a vertex independently of rooting."""
    all_bits = (1 << len(ranks)) - 1
    bits = {}
    vertices = {}
    for node in reversed(nodes):
        if not node.clades:
            bits[node] = 1 << ranks[node.name]
            continue
        parts = [bits[child] for child in node.clades]
        bits[node] = sum(parts)
        if node is not nodes[0]:
            parts.append(all_bits ^ bits[node])
        if len(parts) > 2:  # A degree-two drawing root subdivides an edge.
            vertices[tuple(sorted(parts))] = node
    return bits, vertices


def matched_nodes(treefile, rooted_tree, tips):
    ranks = {name: rank for rank, name in enumerate(sorted(tips))}
    fitted = _read_tree(treefile, tips)
    fitted_bits, source = _partitions(fitted, ranks)
    nodes = _read_tree(rooted_tree, tips) if rooted_tree else fitted
    bits, target = _partitions(nodes, ranks)
    if target.keys() != source.keys():
        raise ValueError("Rooted tree and IQ-TREE tree have different topologies.")
    labels = {node: i for i, node in enumerate(sorted(nodes, key=bits.__getitem__))}
    named = {source[key].name: node for key, node in target.items()}
    if len(named) != len(source):
        raise ValueError("Duplicate internal node name in IQ-TREE tree.")
    # A degree-two root is exportable only when it is a fitted, named vertex.
    if len(fitted[0].clades) == 2 and fitted[0].name:
        if len(nodes[0].clades) != 2 or {bits[c] for c in nodes[0].clades} != {
            fitted_bits[child] for child in fitted[0].clades
        }:
            raise ValueError("A fitted binary root cannot be moved to another edge.")
        if fitted[0].name in named:
            raise ValueError("Duplicate IQ-TREE root name.")
        named[fitted[0].name] = nodes[0]
    if not named or any(
        not name or name in tips or len(name.split()) != 1 for name in named
    ):
        raise ValueError(
            "Expected unique named IQ-TREE internal nodes distinct from tips."
        )
    return nodes, named, labels


@dataclass
class Support:
    occupancy: np.ndarray
    groups: np.ndarray
    # Positive when presence costs fewer changes, zero for a parsimony tie.
    indel_margin: np.ndarray | None = None


def _tip_margin(sequence, observed, terminal_gaps):
    gaps = np.frombuffer(sequence.encode("ascii"), dtype="S1")
    absent = (gaps == b"-") | (gaps == b".")
    if terminal_gaps == "missing":
        indices = np.flatnonzero(observed)
        if not len(indices):
            return np.zeros(len(sequence), dtype=np.int32)
        absent[: indices[0]] = False
        absent[indices[-1] + 1 :] = False
    return observed.astype(np.int32) - absent


def _parsimony(nodes, sequences, observed, terminal_gaps, support):
    # Sankoff cost(absent) - cost(present). Across one unit-cost edge
    # the possible cost advantage is bounded by one in either direction.
    down: dict[object, np.ndarray] = {}
    needed = set(support)
    for node in reversed(nodes):
        if node.clades:
            down[node] = np.add.reduce(
                [np.sign(down[child]) for child in node.clades], dtype=np.int32
            )
            # Only paths to requested ancestors need the second pass.
            for child in node.clades:
                if child in needed:
                    needed.add(node)
                else:
                    del down[child]
        else:
            down[node] = _tip_margin(
                sequences[node.name], observed[node.name], terminal_gaps
            )
    for node in nodes:
        if node not in needed:
            continue
        margin = down.pop(node)
        if node in support:
            support[node].indel_margin = margin
        for child in node.clades:
            if child in needed:
                outside = margin - np.sign(down[child])
                down[child] += np.sign(outside)


def site_support(nodes, selected, sequences, terminal_gaps=None, codon_presence=None):
    """Count observed tips in each subtree and independent child/sister groups."""
    observed = codon_presence
    if observed is None:
        present = np.ones(256, dtype=bool)
        present[list(b"-.X?*")] = False
        observed = {
            name: present[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
            for name, seq in sequences.items()
        }
    counts: dict[object, np.ndarray] = {}
    sizes: dict[object, int] = {}
    parents = {child: node for node in nodes for child in node.clades}
    groups = {}
    keep = set(selected)
    for node in selected:
        members = list(node.clades)
        if node in parents:
            members.extend(c for c in parents[node].clades if c is not node)
        groups[node] = members
        keep.update(members)
    for node in reversed(nodes):
        if node.clades:
            counts[node] = np.add.reduce(
                [counts[c] for c in node.clades], dtype=np.int32
            )
            sizes[node] = sum(sizes[c] for c in node.clades)
            for child in node.clades:
                if child not in keep:
                    del counts[child]
        else:
            counts[node] = observed[node.name].astype(np.int32)
            sizes[node] = 1
    support = {}
    for node in selected:
        support[node] = Support(
            counts[node] / sizes[node],
            np.count_nonzero([counts[c] for c in groups[node]], axis=0),
        )
    del counts
    if terminal_gaps:
        _parsimony(nodes, sequences, observed, terminal_gaps, support)
    return support
