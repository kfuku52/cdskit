import pytest

from cdskit.gff_feature_structure import (
    has_source_overlap_marker,
    has_trans_splicing_exception,
    ordered_annotated_blocks,
    ordered_feature_blocks,
)

LEFT = ("x", "+", 1, 3)
RIGHT = ("x", "+", 4, 6)
OVERLAP = ("x", "+", 3, 5)
OTHER = ("y", "-", 1, 3)
TRANS = "exception=other,trans%2Dsplicing"
CONFIRMED = "gg_source_overlap=confirmed"
SLIPPAGE = "exception=ribosomal%20slippage"


def test_cis_order_is_strand_aware_and_collapses_duplicate_coordinates():
    rows = [(*RIGHT, "AltName=a;AltName=b"), (*LEFT, "ID=c;ID=c"), (*LEFT, ".")]
    assert ordered_annotated_blocks(iter(rows), "g") == ([LEFT, RIGHT], "cis")
    minus = [("x", "-", "1", "3"), ("x", "-", 4, 6), ("x", "-", 1, 3)]
    assert ordered_feature_blocks(minus, "g") == [("x", "-", 4, 6), ("x", "-", 1, 3)]


@pytest.mark.parametrize(
    "block",
    [
        OTHER,
        ("x", "-", 4, 6),
        ("x", "+", 0, 1),
        ("x", "+", 5, 4),
    ],
)
def test_overlap_permission_does_not_bypass_geometry(block):
    with pytest.raises(ValueError, match=r"GFF coordinate.* for gene"):
        ordered_feature_blocks([LEFT, block], "gene", allow_overlap=True)


@pytest.mark.parametrize(
    ("marker", "mode"),
    [
        ("pseudo=true", "pseudogene"),
        (SLIPPAGE, "ribosomal-slippage"),
        (CONFIRMED, "source-overlap"),
    ],
)
def test_overlap_requires_consistent_evidence_and_identity(marker, mode):
    attrs = f"ID=c;Parent=t;{marker}"
    first = (*LEFT, attrs)
    assert ordered_annotated_blocks([(*OVERLAP, attrs), first], "g") == (
        [LEFT, OVERLAP],
        mode,
    )
    with pytest.raises(ValueError, match="Incomplete or mixed"):
        ordered_annotated_blocks([first, (*OVERLAP, "ID=c;Parent=t")], "g")
    for other in (f"ID=d;Parent=t;{marker}", f"ID=c;Parent=u;{marker}"):
        with pytest.raises(ValueError, match="one explicit CDS ID"):
            ordered_annotated_blocks([first, (*OVERLAP, other)], "g")
    with pytest.raises(ValueError, match="one explicit CDS ID"):
        ordered_annotated_blocks([(*block, marker) for block in (LEFT, OVERLAP)], "g")


def test_free_text_and_unconfirmed_markers_cannot_exempt_shared_endpoints():
    attrs = "Note=trans-splicing,ribosomal slippage;gg_source_overlap=pending"
    assert not has_trans_splicing_exception(attrs)
    assert not has_source_overlap_marker(attrs)
    with pytest.raises(ValueError, match="Overlapping GFF feature blocks for g"):
        ordered_annotated_blocks([(*block, attrs) for block in (LEFT, OVERLAP)], "g")
    with pytest.raises(ValueError, match="requires overlapping blocks"):
        ordered_annotated_blocks(
            [(*block, f"ID=c;{CONFIRMED}") for block in (LEFT, RIGHT)], "g"
        )


@pytest.mark.parametrize("extra", ["pseudo=true", SLIPPAGE, TRANS])
def test_source_overlap_cannot_be_mixed_with_another_exemption(extra):
    attrs = f"ID=c;{CONFIRMED};{extra}"
    with pytest.raises(ValueError, match="mixed source-overlap"):
        ordered_annotated_blocks([(*block, attrs) for block in (LEFT, OVERLAP)], "g")


@pytest.mark.parametrize("conflict", [" ID=d", " gg_source_overlap=pending"])
def test_spacing_cannot_hide_a_conflicting_structural_field(conflict):
    attrs = f"ID=c;{CONFIRMED};{conflict}"
    with pytest.raises(ValueError, match="Conflicting GFF attribute"):
        ordered_annotated_blocks([(*block, attrs) for block in (LEFT, OVERLAP)], "g")


def test_trans_splicing_preserves_part_order_across_coordinate_systems():
    assert has_trans_splicing_exception(TRANS)
    rows = [
        (*block, f"{TRANS};part={part}")
        for block, part in [(LEFT, "3/3"), (RIGHT, "1/3"), (OTHER, "2"), (RIGHT, "1/3")]
    ]
    assert ordered_annotated_blocks(rows, "g") == (
        [RIGHT, OTHER, LEFT],
        "trans-splicing",
    )


@pytest.mark.parametrize(
    ("block", "attrs", "error"),
    [
        (OTHER, "part=2", "Incomplete trans-splicing annotation"),
        (OTHER, TRANS, "requires explicit part order"),
        (OTHER, TRANS + ";part=1", "Conflicting trans-splicing part"),
        (LEFT, TRANS + ";part=2", "Repeated trans-splicing coordinate"),
        (OTHER, TRANS + ";part=2/3", "Incomplete trans-splicing part order"),
        (OVERLAP, TRANS + ";part=2", "Overlapping GFF feature blocks"),
        (OTHER, TRANS + ";part=2;part=1", "Conflicting GFF attribute part"),
    ],
)
def test_trans_splicing_validates_each_distinct_block(block, attrs, error):
    with pytest.raises(ValueError, match=error + " for g"):
        ordered_annotated_blocks([(*LEFT, TRANS + ";part=1/2"), (*block, attrs)], "g")


def test_numbered_fragments_require_one_parent_and_local_strand_order():
    def fragment(block, number):
        return (*block, f"Parent=t%2C1;number={number}")

    rows = [fragment(LEFT, 1), fragment(OTHER, 2), fragment(RIGHT, 3)]
    assert ordered_annotated_blocks(reversed(rows), "g") == (
        [LEFT, OTHER, RIGHT],
        "ordered-fragments",
    )
    for bad, error in [
        ((*OTHER, "Parent=t%2C1"), "requires explicit number"),
        ((*OTHER, "Parent=t,u;number=2"), "Conflicting GFF coordinate systems"),
        (fragment(OTHER, 1), "Conflicting cross-contig CDS number"),
        (fragment(OTHER, 3), "Incomplete cross-contig CDS number"),
    ]:
        with pytest.raises(ValueError, match=error):
            ordered_annotated_blocks([rows[0], bad], "g")
    with pytest.raises(
        ValueError, match="Conflicting cross-contig CDS coordinate order"
    ):
        ordered_annotated_blocks([fragment(RIGHT, 1), rows[1], fragment(LEFT, 3)], "g")
