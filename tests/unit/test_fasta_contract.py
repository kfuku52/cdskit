from io import StringIO

import pytest

from cdskit.fasta_contract import (
    FastaSummary,
    SequenceContractError,
    validate_fasta_stream,
)


@pytest.mark.parametrize(
    ("profile", "text", "summary"),
    [
        ("dna", ">a\nacgturyswkmbdhvn-?.\n>b\nß\n", FastaSummary(2, 21, 19)),
        ("protein", ">p\nabcdefghijklmnopqrstuvwxyz*-?.\n", FastaSummary(1, 30, 30)),
        ("codon", ">a\na t\ng-?.\n>b\n------\n", FastaSummary(2, 12, 6)),
    ],
)
def test_strict_normalization_and_lengths(profile, text, summary):
    assert validate_fasta_stream(StringIO(text), profile) == summary


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (">empty\n>bad\n!\n>  \n", "Empty FASTA header at line 4: <stream>"),
        (
            ">bad\n!\n\n>  空\u3000description\n \t\n>also-empty\n",
            "FASTA contains an empty sequence: <stream>, record '空' at header line 4",
        ),
        (
            ">ref\nATGC\n\n>short description\na\n t g\n>later\nAA\n",
            "Codon FASTA is not an alignment: <stream>, "
            "record 'short' at header line 4 has length 3, expected 4",
        ),
        (
            "\n>first\nA-\nTC\n>second\nTTTT\n",
            "Codon FASTA aligned length is not a multiple of three: 4 (<stream>), "
            "record 'first' at header line 2",
        ),
        (
            ">ref\nATG---\n>gapped\na?\n\nc.--\n>later\nA-----",
            "Codon FASTA has ungapped sequence lengths that are not multiples of three: "
            "<stream>, record 'gapped' at header line 3 has ungapped length 2",
        ),
    ],
    ids=["malformed-header", "empty", "unequal", "aligned", "ungapped"],
)
def test_first_record_for_highest_priority_error(text, message):
    with pytest.raises(SequenceContractError) as error:
        validate_fasta_stream(StringIO(text), "codon")
    assert str(error.value) == message


def test_long_id_at_eof_has_bounded_context():
    text = ">id" + "長" * 10_000 + " description\n\n"
    with pytest.raises(SequenceContractError) as error:
        validate_fasta_stream(StringIO(text), "protein")
    shortened = "id" + "長" * 78 + "..."
    assert str(error.value) == (
        f"FASTA contains an empty sequence: <stream>, record '{shortened}' at header line 1"
    )
