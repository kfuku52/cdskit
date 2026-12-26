import gzip
import hashlib

import pytest

from cdskit.gff_attribute_syntax import (
    normalise_attributes,
    normalise_line,
    syntax_audit,
    validate_attributes,
    validate_gff,
    validated_lines,
)


def _row(attrs, source="s", feature="gene"):
    return f"x\t{source}\t{feature}\t1\t3\t.\t+\t.\t{attrs}\r\n"


@pytest.mark.parametrize(
    "attrs",
    [
        "",
        ".",
        "ID=a%3Bb;Parent=p%2C1,q;Name=n%3D1;gene_id=g;transcript_id=t;",
        'gene_id "a;b,c"; transcript_id "t%3B1"; level 2;',
        "ID=a;Note=already%3Bescaped%2Ctext;Parent=x%253B",
    ],
)
def test_valid_attributes_round_trip_verbatim(attrs):
    validate_attributes(attrs)
    assert normalise_attributes(attrs, "maker", "mRNA") == attrs


@pytest.mark.parametrize(
    ("source", "feature", "before", "after", "reason"),
    [
        (
            "funannotate",
            "gene",
            "Name=x;2_3",
            "Name=x%3B2_3",
            "escaped_funannotate_metadata_semicolon",
        ),
        (
            "funannotate",
            "mRNA",
            "product=x;2, variant 3",
            "product=x%3B2%2C variant 3",
            "escaped_funannotate_metadata_semicolon",
        ),
        (
            "MAKER",
            "mRNA",
            "Note=a (b;[c,d;e])",
            "Note=a (b%3B[c%2Cd%3Be])",
            "escaped_maker_note_balanced_semicolon",
        ),
        (
            "AUGUSTUS",
            "gene",
            "Name:x,y=z",
            "Name=x%2Cy%3Dz",
            "canonicalised_augustus_metadata_separator",
        ),
        (
            "AUGUSTUS",
            "gene",
            "description=RecName: Full=x%3B Short%3Dy;description=RecName: Full=x; Short=y",
            "description=RecName: Full=x%3B Short%3Dy;description=RecName: Full=x%3B Short%3Dy",
            "escaped_description_metadata_semicolon",
        ),
        (
            "evm",
            "gene",
            "Accession=GWHGABCD1.2;HC",
            "Accession=GWHGABCD1.2;gwh_gene_confidence=HC",
            "canonicalised_gwh_confidence_flag",
        ),
        (
            ".",
            "misc_feature",
            "note=Geneious type: Repeat Region; IRa",
            "note=Geneious type: Repeat Region%3B IRa",
            "escaped_geneious_repeat_note_semicolon",
        ),
        (
            "s",
            "gene",
            "description=a-1,3;1,4-beta",
            "description=a-1%2C3%3B1%2C4-beta",
            "escaped_description_linkage_semicolon",
        ),
        (
            "s",
            "gene",
            "Note=RecName: Full=x; Short=a,b",
            "Note=RecName: Full=x%3B Short%3Da%2Cb",
            "escaped_uniprot_Note_semicolon",
        ),
        (
            "s",
            "gene",
            "Note=nucleosome assembly protein 1;2 [X y]",
            "Note=nucleosome assembly protein 1%3B2 [X y]",
            "escaped_NAP_metadata_semicolon",
        ),
    ],
)
def test_repairs_are_local_idempotent_and_audited(
    source, feature, before, after, reason
):
    template = "ID=a%3Bb;{};Parent=p%2C1,q;Derives_from=d%3D1"
    before, after = template.format(before), template.format(after)
    changes = []
    result = normalise_line(_row(before, source, feature), "in.gff", 7, changes)
    assert result == _row(after, source, feature)
    assert normalise_line(result, "in.gff", 7, changes) == result
    assert changes == [
        {"source_line": 7, "before": before, "after": after, "reason": reason}
    ]


@pytest.mark.parametrize(
    "metadata",
    [
        "description=unchanged",
        "Note=RecName: Full=x",
        "Note=nucleosome%3B1",
    ],
)
def test_unchanged_metadata_does_not_determine_repair_reason(metadata):
    changes = []
    normalise_line(_row(f"ID=c;{metadata};Name=x;2", "funannotate"), "in", 1, changes)
    assert changes[0]["reason"] == "escaped_funannotate_metadata_semicolon"


@pytest.mark.parametrize(
    ("source", "feature", "attrs"),
    [
        ("funannotate", "gene", "ID=c;2"),
        ("funannotate", "gene", "Name=x;1;2"),
        ("funannotate", "mRNA", "Name=x;2"),
        ("maker", "mRNA", "Note=(a;b;Parent=t"),
        ("maker", "mRNA", "Note=(a;key: b)"),
        ("maker", "mRNA", "Note=(a;b]"),
        ("maker", "gene", "Note=(a;b)"),
        ("augustus", "mRNA", "ID=c;Name:x"),
        ("evm", "gene", "Accession=other;HC"),
        ("s", "gene", "description=x;orphan"),
    ],
)
def test_ambiguous_fragments_fail_without_recording_changes(source, feature, attrs):
    changes = []
    with pytest.raises(
        ValueError, match=r"^in\.gff:4: Unrecoverable GFF attribute fragment"
    ):
        normalise_line(_row(attrs, source, feature), "in.gff", 4, changes)
    assert not changes


def test_bare_adapter_and_trailing_column_audit(tmp_path):
    source, output = tmp_path / "in", tmp_path / "out"
    line = _row("bare")
    with pytest.raises(ValueError, match="Missing GTF attribute value"):
        validate_attributes("bare")
    with pytest.raises(ValueError, match="Expected nine GFF columns"):
        normalise_line(line.rstrip() + "\textra\n", source, 1, [])
    original = line.rstrip() + "\t\t\r\n"
    changes = []
    source.write_bytes(original.encode())
    repaired = normalise_line(original, source, 1, changes)
    assert repaired == line
    output.write_bytes(repaired.encode())
    assert syntax_audit(source, output, changes) == {
        "version": 8,
        "source_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "output_sha256": hashlib.sha256(line.encode()).hexdigest(),
        "changed_rows": 1,
        "changes": [
            {
                "source_line": 1,
                "before": original.rstrip("\r\n"),
                "after": line.rstrip("\r\n"),
                "reason": "removed_empty_trailing_columns",
            }
        ],
    }


@pytest.mark.parametrize("compressed", [False, True])
def test_validation_stops_at_fasta_and_reports_original_location(tmp_path, compressed):
    path = tmp_path / ("in.gff.gz" if compressed else "in.gff")

    def write(lines):
        data = "".join(lines).encode()
        path.write_bytes(gzip.compress(data) if compressed else data)

    rows = ["# header\n", "\n", _row('gene_id "x;y";')]
    bad = _row("ID=c;orphan")
    with_tail = [*rows, "##FASTA\n", ">x\n", bad]
    assert list(validated_lines(with_tail, path)) == rows
    write(with_tail)
    validate_gff(path)
    write([*rows, bad])
    with pytest.raises(ValueError) as exc:
        validate_gff(path)
    assert str(exc.value) == (
        f"{path}:4: Expected a GFF key=value attribute: 'orphan'; "
        "regenerate with gg_input_generation"
    )
