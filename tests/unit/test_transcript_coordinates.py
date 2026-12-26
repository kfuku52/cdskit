import bz2
import gzip
from types import SimpleNamespace

import pytest

from cdskit.transcript_coordinates import (
    TranscriptGroups,
    coding_boundary,
    exons_within_reference,
    load_models,
    merge_blocks,
    project,
    read_model_rows,
    read_models,
    terminal_utr_blocks,
)


@pytest.mark.parametrize(
    "suffix, compress", [("", bytes), (".gz", gzip.compress), (".bz2", bz2.compress)]
)
def test_shared_children_in_files_and_iterators(tmp_path, suffix, compress):
    text = (
        "##gff-version 3\r\n"
        "x\ts\tgene\t1\t16\t.\t-\t.\tID=g\r\n"
        "x\ts\texon\t11\t16\t.\t-\t.\tParent=a,b\r\n"
        "x\ts\tCDS\t11\t14\t.\t-\t0\tParent=a,b\r\n"
        "x\ts\texon\t1\t5\t.\t-\t.\tParent=a\r\n"
        "x\ts\tCDS\t4\t5\t.\t-\t2\tParent=a\r\n"
        "x\ts\tmRNA\t1\t16\t.\t-\t.\tID=a;Parent=g\r\n"
        "x\ts\tmRNA\t11\t16\t.\t-\t.\tID=b;Parent=g\r\n"
        "##FASTA\r\n>x\r\nAAAAAAAAAAAAAAAA\r\n"
    )
    path = tmp_path / ("input.gff3" + suffix)
    path.write_bytes(compress(text.encode()))
    models = read_model_rows(iter(text.splitlines(keepends=True)))
    assert load_models(path) == read_models(text) == models
    assert set(models) == {"a", "b"}
    a, b = models["a"], models["b"]
    assert a["exons"] == [[0, 5], [10, 16]]
    assert a["cds"] == [(3, 5, 2), (10, 14, 0)]
    assert b["exons"] == [[10, 16]]
    assert b["cds"] == [(10, 14, 0)]
    assert (coding_boundary(a, "5"), coding_boundary(a, "3")) == (14, 3)


@pytest.mark.parametrize(
    "owners, problem",
    [
        (["g,h"], "unresolved_or_ambiguous_gene_owner"),
        (["g", "h"], "duplicate_transcript_identity"),
    ],
)
def test_ambiguous_coding_transcripts_raise_or_report_the_problem(owners, problem):
    rows = [f"x\ts\tmRNA\t1\t6\t.\t+\t.\tID=t;Parent={owner}" for owner in owners]
    rows.append("x\ts\tCDS\t1\t6\t.\t+\t0\tParent=t")
    with pytest.raises(ValueError, match="unique identity"):
        read_model_rows(iter(rows))
    assert read_model_rows(iter(rows), strict=False)["t"]["problem"] == problem


def test_group_placements_use_transcript_ids_and_shared_parents():
    groups = TranscriptGroups({"a", "b", "c", "d"})
    groups.add({"ID": ("a",), "Parent": ("gene",)})
    groups.add({"Parent": ("b", "c", "other")})
    groups.close(7)
    groups.add({"ID": ("d",)})
    groups.close(None)
    assert groups.placements == {"a": 7, "b": 7, "c": 7}


def test_child_cannot_reopen_a_closed_transcript_group():
    groups = TranscriptGroups({"a", "b"})
    groups.add({"ID": ("a",)})
    groups.close(3)
    groups.add({"Parent": ("a", "b")})
    with pytest.raises(ValueError, match="closed GFF groups"):
        groups.close(8)


def test_merge_joins_touching_intervals_but_preserves_single_base_gaps():
    blocks = [(8, 9), (3, 7), (1, 3), (0, 2), (0, 2)]
    assert merge_blocks(iter(blocks)) == [[0, 7], [8, 9]]


@pytest.mark.parametrize("block", [(-1, 2), (3, 3), (4, 2)])
def test_invalid_exons_fail_bounds_and_merge_checks(block):
    assert not exons_within_reference({"exons": [block]}, 5)
    with pytest.raises(ValueError, match="interval"):
        merge_blocks([block])


# The gaps from the outer exons to a selected CDS at [10, 22) are
# [4, 10) = gtccag and [22, 28) = ctttgc in genomic order.
_REFERENCE = "aaaa" + "gtccag" + "c" * 12 + "ctttgc" + "ttttt"


def _model(start, end, strand="+", *, exons=None):
    return dict(
        seqid="x",
        strand=strand,
        cds=[(start, end, 0)],
        exons=[[start, end]] if exons is None else exons,
    )


@pytest.fixture
def donor():
    return _model(13, 19, exons=[[0, 4], [12, 20], [28, 33]])


def _project_both(donor, selected, side, reference=_REFERENCE, *, allow_fetch=True):
    """Compare reference lookup with a fetch-only protocol and supplied lengths."""
    lengths = {} if reference is None else {"x": len(reference)}

    def fetch(seqid, start, end):
        assert allow_fetch, "An existing donor junction needs no sequence audit"
        assert seqid == "x"
        return reference[start:end]

    genome = SimpleNamespace(
        references=tuple(lengths), get_reference_length=lengths.__getitem__, fetch=fetch
    )
    result = project(donor, selected, side, genome)
    cached = project(
        donor, selected, side, SimpleNamespace(fetch=fetch), reference_lengths=lengths
    )
    assert cached == result
    return result


@pytest.mark.parametrize(
    "strand, side, cds, block, shift, motif, canonical",
    [
        ("+", "5", (10, 22), [0, 4], -3, "GT-AG", True),
        ("-", "3", (10, 22), [0, 4], -3, "CT-AC", False),
        ("+", "3", (10, 22), [28, 33], 3, "CT-GC", False),
        ("-", "5", (10, 22), [28, 33], 3, "GC-AG", True),
        # One base short of the donor gaps [4, 12) and [20, 28).
        ("+", "5", (11, 20), [0, 4], -2, "GT-GC", False),
        ("-", "5", (12, 21), [28, 33], 2, "GC-GG", False),
        # Short gaps still receive a motif audit.
        ("+", "5", (5, 20), [0, 4], -8, "G-G", False),
        ("-", "5", (10, 25), [28, 33], 6, "GC-CA", False),
    ],
)
def test_projection_audits_junction_in_transcript_orientation(
    donor, strand, side, cds, block, shift, motif, canonical
):
    donor["strand"] = strand
    result = _project_both(donor, _model(*cds, strand), side)
    assert result == dict(
        blocks=[block],
        length=block[1] - block[0],
        reason="projected",
        boundary_shift=shift,
        new_junction=True,
        junction_motif=motif,
        junction_canonical=canonical,
    )


def test_projection_clips_at_selected_stop_and_keeps_the_outer_exon(donor):
    attrs = 'gene_id "g"; transcript_id "t";'
    selected = read_models(
        f"x\ts\texon\t10\t20\t.\t+\t.\t{attrs}\n"
        f"x\ts\tCDS\t10\t15\t.\t+\t0\t{attrs}\n"
        f"x\ts\tstop_codon\t16\t18\t.\t+\t0\t{attrs}\n"
    )["t"]
    assert _project_both(donor, selected, "3") == dict(
        blocks=[[18, 20], [28, 33]],
        length=7,
        reason="projected",
        boundary_shift=-1,
        new_junction=False,
        junction_motif=None,
        junction_canonical=None,
    )


def test_self_projection_preserves_the_native_exon_path():
    model = _model(10, 16, exons=[[0, 4], [10, 20]])
    result = _project_both(model, model, "5", allow_fetch=False)
    assert result["blocks"] == terminal_utr_blocks(model, "5") == [[0, 4]]
    assert result["length"] == 4
    assert result["boundary_shift"] == 0
    assert result["new_junction"] is False
    assert result["junction_motif"] is None
    assert result["junction_canonical"] is None


@pytest.mark.parametrize(
    "strand, side, block, shift",
    [
        ("+", "5", [0, 4], -1),
        ("-", "3", [0, 4], -1),
        ("+", "3", [28, 33], 1),
        ("-", "5", [28, 33], 1),
    ],
)
def test_shifted_cds_reuses_donor_junction(donor, strand, side, block, shift):
    donor["strand"] = strand
    selected = _model(12, 20, strand)
    result = _project_both(donor, selected, side, allow_fetch=False)
    assert result == dict(
        blocks=[block],
        length=block[1] - block[0],
        reason="projected",
        boundary_shift=shift,
        new_junction=False,
        junction_motif=None,
        junction_canonical=None,
    )


@pytest.mark.parametrize("change", [{"seqid": "y"}, {"strand": "-"}])
def test_projection_requires_a_shared_coordinate_system(donor, change):
    with pytest.raises(ValueError, match="same contig and strand"):
        project(
            donor, donor | change, "5", SimpleNamespace(), reference_lengths={"x": 33}
        )


@pytest.mark.parametrize("reference", [None, _REFERENCE[:-1]])
def test_projection_requires_all_donor_exons_within_the_reference(donor, reference):
    result = _project_both(donor, donor, "5", reference)
    assert result["reason"] == "source_outside_genome"
    assert result["blocks"] == [] and result["length"] == 0


@pytest.mark.parametrize(
    "old, new, reason, shift",
    [(0, 2, "no_source_utr", 0), (2, 0, "cds_reaches_transcript_end", -2)],
)
def test_projection_distinguishes_absent_and_consumed_utrs(old, new, reason, shift):
    donor = _model(old, old + 6, exons=[[0, 8]])
    result = _project_both(donor, _model(new, new + 6), "5")
    assert result["reason"] == reason
    assert result["blocks"] == [] and result["length"] == 0
    assert result["boundary_shift"] == shift
    assert result["new_junction"] is False
