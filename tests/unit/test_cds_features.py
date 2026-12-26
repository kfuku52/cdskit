import sys
from types import SimpleNamespace

import pytest

from cdskit.cds_features import phase_conventions, reconstruct_sequence


@pytest.mark.parametrize(
    "phases, expected",
    [
        ("120", {"gff3"}),
        ("102", {"complementary"}),
        ("122", set()),
        ("12.", set()),
    ],
)
def test_phase_carry_in_transcription_order(phases, expected):
    # After skipping one base, 4 then 6 bases have accumulated. The next
    # codon starts at offsets 2 and 0 in the second and third blocks.
    intervals = [(12, 17), (7, 9), (0, 3)]
    blocks = [
        {"start": start, "end": end, "phase": phase}
        for (start, end), phase in zip(intervals, phases, strict=True)
    ]
    assert phase_conventions(blocks) == expected


def test_whole_codons_do_not_distinguish_phase_conventions():
    blocks = [
        {"start": 0, "end": 3, "phase": "0"},
        {"start": 5, "end": 11, "phase": "0"},
    ]
    assert phase_conventions(blocks) == {"gff3", "complementary"}
    assert phase_conventions([]) == set()


_SEQUENCES = {"chr": "aagNNNctca"}


class _Genome:
    def get_reference_length(self, seqid):
        return len(_SEQUENCES[seqid])

    def fetch(self, seqid, start, end):
        return _SEQUENCES[seqid][start:end]


class _NamedReferences(_Genome):
    references = tuple(_SEQUENCES)


class _IndexedFasta(_Genome):
    def __contains__(self, seqid):
        return seqid in _SEQUENCES


@pytest.fixture(params=[_NamedReferences, _IndexedFasta])
def genome(request, monkeypatch):
    monkeypatch.setitem(sys.modules, "pysam", SimpleNamespace(FastaFile=_IndexedFasta))
    return request.param()


def test_reconstruction_keeps_whole_blocks_in_biological_order(genome):
    plus = [(0, 3, 1), (6, 10, 1)]
    minus = [(6, 10, 1), (0, 3, 0)]
    assert reconstruct_sequence(iter(plus), "chr", "+", genome) == "AAGCTCA"
    assert reconstruct_sequence(iter(minus), "chr", "-", genome) == "TGAGCTT"


@pytest.mark.parametrize("start, end", [(-1, 2), (2, 2), (4, 3), (8, 11)])
def test_reconstruction_rejects_invalid_half_open_blocks(genome, start, end):
    with pytest.raises(ValueError, match="bounds"):
        reconstruct_sequence([(start, end, 0)], "chr", "+", genome)


@pytest.mark.parametrize("seqid, strand", [("missing", "+"), ("chr", ".")])
def test_reconstruction_requires_known_reference_and_strand(genome, seqid, strand):
    with pytest.raises(ValueError, match="contig or strand"):
        reconstruct_sequence([(0, 3, 0)], seqid, strand, genome)
