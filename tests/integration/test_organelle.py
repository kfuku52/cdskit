import bz2
import csv
import gzip
import json
from pathlib import Path

import pytest
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation, SimpleLocation, SeqFeature
from Bio.SeqRecord import SeqRecord

from cdskit.cli import main


def test_genbank_copies_and_translation(tmp_path):
    r = SeqRecord(Seq("ATGAAATAAGTGGAATAA"), id="REC.1", name="REC", description="")
    r.annotations["molecule_type"] = "DNA"

    def add(gene, location, **extra):
        q = dict(gene=[gene], transl_table=["11"], **extra)
        r.features.append(SeqFeature(location, type="CDS", qualifiers=q))

    a, b = SimpleLocation(0, 9, 1), SimpleLocation(9, 18, 1)
    r.features.append(
        SeqFeature(
            SimpleLocation(0, 18),
            type="source",
            qualifiers={"db_xref": ["taxon:42"], "isolate": ["I1"]},
        )
    )
    add("x", a, translation=["MK"])
    add("x", a)
    add("y", b, translation=["ME"])
    add("y", a)
    add("z", a, pseudo=[""])
    add("bad", a, translation=["MA"])
    add(
        "minus",
        CompoundLocation([SimpleLocation(12, 15, -1), SimpleLocation(0, 3, -1)]),
    )
    gb = tmp_path / "r.gb.gz"
    with gzip.open(gb, "wt") as handle:
        SeqIO.write([r], handle, "genbank")
    out = tmp_path / "bundle"
    assert main(["parsegb", "-s", str(gb), "--all_cds_dir", str(out)]) == 0
    with (out / "features.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [(d["gene"], d["reason"]) for d in rows] == [
        ("x", ""),
        ("x", "identical_duplicate"),
        ("y", "discordant_copies"),
        ("y", "discordant_copies"),
        ("z", "pseudogene"),
        ("bad", "translation_mismatch"),
        ("minus", ""),
    ]
    assert {d["taxid"] for d in rows} == {"42"}
    assert rows[2]["translation_check"] == "match"
    assert "join" in rows[-1]["location"] and rows[-1]["strand"] == "-1"
    assert [
        str(f.seq) for f in SeqIO.parse(out / "genes" / rows[-1]["gene_file"], "fasta")
    ] == ["TTCCAT"]
    assert len(list((out / "genes").iterdir())) == 2
    assert len(list(SeqIO.parse(out / "copies" / rows[0]["gene_file"], "fasta"))) == 2


def backtrim_mapping(*sites):
    return dict(
        index_base=0,
        status="success",
        output_complete=True,
        target_column_count=len(sites),
        source_column_count=5,
        selected_sites=list(sites),
    )


def concat_args(tmp_path):
    (tmp_path / "taxa").write_text("taxon\nB\nA\nC\n")
    (tmp_path / "genes").write_text(
        "gene\talignment\tbacktrim_json\ny\ty.fa\tmap\nx\tx.fa\t\n"
    )
    (tmp_path / "map").write_text(json.dumps(backtrim_mapping(1, 4)))
    (tmp_path / "y.fa").write_text(">C\nGGGCCC\n>A\nATG---\n")
    (tmp_path / "x.fa").write_text(">B\nNNN\n>A\nAAA\n")
    return [
        "concat",
        "--genes_tsv",
        str(tmp_path / "genes"),
        "--taxa_tsv",
        str(tmp_path / "taxa"),
        "--out_dir",
        str(tmp_path / "out"),
    ]


def test_concat_manifest_and_roundtrip(tmp_path):
    args = concat_args(tmp_path)
    assert main(args) == 0
    out = tmp_path / "out"
    assert (
        out / "alignment.fa"
    ).read_text() == ">B\n------NNN\n>A\nATG---AAA\n>C\nGGGCCC---\n"
    assert (out / "partitions.txt").read_text() == "DNA, y = 1-6\nDNA, x = 7-9\n"
    assert (out / "sites.tsv").read_text().splitlines()[1:] == [
        "1\ty\t1\t2",
        "2\ty\t2\t5",
        "3\tx\t1\t1",
    ]
    assert "x\tB\t1\t1\t0" in (out / "coverage.tsv").read_text()
    assert main(args) != 0 and (out / "sites.tsv").exists()


def test_concat_uses_explicit_sites_from_backtrim(tmp_path):
    args = concat_args(tmp_path)
    cds, aa, kept = tmp_path / "cds.fa", tmp_path / "aa.fa", tmp_path / "kept"
    cds.write_text(">A\nGCTGCC\n>B\nGCTGCT\n")
    aa.write_text(">B\nA\n>A\nA\n")
    kept.write_text("1\n")
    trimmed, report = tmp_path / "trimmed.fa", tmp_path / "positions.json"
    command = [
        "backtrim",
        "--seq_file",
        str(cds),
        "--trimmed_aa_aln",
        str(aa),
        "--kept_sites",
        str(kept),
        "--kept_sites_format",
        "indices0",
        "--out_file",
        str(trimmed),
        "--mapping_report",
        str(report),
    ]
    assert main(command) == 0
    assert json.loads(report.read_text())["inference_status"] == "ambiguous"
    (tmp_path / "genes").write_text(
        f"gene\talignment\tbacktrim_json\nalpha\t{trimmed}\t{report}\n"
    )
    assert main(args) == 0
    out = tmp_path / "out"
    assert (out / "alignment.fa").read_text() == ">B\nGCT\n>A\nGCC\n>C\n---\n"
    assert (out / "sites.tsv").read_text() == (
        "matrix_codon\tgene\talignment_codon\tsource_codon\n1\talpha\t1\t2\n"
    )


@pytest.mark.parametrize("compress", [bytes, gzip.compress, bz2.compress])
def test_concat_nonseekable_alignment(tmp_path, monkeypatch, compress):
    args = concat_args(tmp_path)
    alignment = tmp_path / "y.fa"
    alignment.write_bytes(compress(b">C first\nGGGCCC\n>A\nATG---\n"))
    original = Path.open

    def open_file(path, *args, **kwargs):
        handle = original(path, *args, **kwargs)
        if path == alignment:
            monkeypatch.setattr(handle, "seekable", lambda: False)
        return handle

    monkeypatch.setattr(Path, "open", open_file)
    assert main(args) == 0
    assert (tmp_path / "out" / "alignment.fa").read_text() == (
        ">B\n------NNN\n>A\nATG---AAA\n>C\nGGGCCC---\n"
    )


def assert_bad_mapping(tmp_path, capsys, payload, reason):
    args = concat_args(tmp_path)
    (tmp_path / "genes").write_text(
        "gene\talignment\tbacktrim_json\ny\ty.fa\tmap\nbroken\tx.fa\tpositions.json\n"
    )
    report = tmp_path / "positions.json"
    if payload is not None:
        report.write_bytes(payload)
    assert main(args) == 1
    captured = capsys.readouterr()
    assert not captured.out and "Traceback" not in captured.err
    assert "broken" in captured.err and str(report) in captured.err
    assert reason in captured.err
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError) as exc:
        main([*args, "--debug"])
    assert str(exc.value) in captured.err


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selected_sites", None),
        ("source_column_count", None),
        ("index_base", False),
        ("index_base", 0.0),
        ("target_column_count", True),
        ("target_column_count", 1.0),
        ("target_column_count", 2),
        ("source_column_count", 5.0),
        ("selected_sites", [True]),
        ("selected_sites", [5]),
        ("selected_sites", []),
        ("output_complete", 1),
        ("status", "failed"),
    ],
)
def test_concat_invalid_mapping_field(tmp_path, capsys, field, value):
    data = backtrim_mapping(1)
    if value is None:
        del data[field]
    else:
        data[field] = value
    assert_bad_mapping(tmp_path, capsys, json.dumps(data).encode(), field)


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (b"[]", "object"),
        (b"null", "object"),
        (b'"text"', "object"),
        (b"1", "object"),
        (b"{", "line 1"),
        (b"\xff", "utf-8"),
        (None, "Cannot read"),
        (
            b'{"status":"failed",' + json.dumps(backtrim_mapping(1)).encode()[1:],
            "duplicate",
        ),
        (b'{"extra":NaN,' + json.dumps(backtrim_mapping(1)).encode()[1:], "NaN"),
    ],
)
def test_concat_invalid_mapping_file(tmp_path, capsys, payload, reason):
    assert_bad_mapping(tmp_path, capsys, payload, reason)


@pytest.mark.parametrize(
    ("file", "content", "reason"),
    [
        ("taxa", "taxon\nB\nB\n", "duplicate taxon 'B'"),
        ("genes", "gene\talignment\nx\tx.fa\nx\ty.fa\n", "duplicate gene 'x'"),
        ("genes", "gene\talignment\nx\t\n", "missing alignment path for gene x"),
        ("x.fa", "", "FASTA header"),
        ("x.fa", "preamble\n>A\nAAA\n", "FASTA header"),
        ("x.fa", ">C\nATA\n>D\nATA\n", "unknown taxon 'D'"),
        ("x.fa", ">A\nAAA\n>A\nGGG\n", "duplicate taxon 'A'"),
        ("x.fa", ">A\nA--\n", "partial codon gap"),
        ("x.fa", ">C\nAA\n", "invalid codon alignment"),
        ("x.fa", ">C\nAAA\n>A\nAAAAAA\n", "unequal aligned lengths"),
    ],
)
def test_concat_invalid_is_atomic(tmp_path, capsys, file, content, reason):
    args = concat_args(tmp_path)
    path = tmp_path / file
    path.write_text(content)
    assert main(args) != 0
    error = capsys.readouterr().err
    assert str(path) in error and reason in error
    assert not (tmp_path / "out").exists()


def test_parsegb_does_not_assign_the_first_sources_taxid(tmp_path):
    r = SeqRecord(Seq("ATG" * 6), id="R.2", name="R", description="")
    r.annotations["molecule_type"] = "DNA"
    for lo, hi, tid in [(0, 12, 1), (6, 18, 2)]:
        r.features.append(
            SeqFeature(
                SimpleLocation(lo, hi),
                type="source",
                qualifiers={"db_xref": [f"taxon:{tid}"]},
            )
        )
    for i in (0, 6, 12):
        r.features.append(
            SeqFeature(
                SimpleLocation(i, i + 6), type="CDS", qualifiers={"gene": [f"g{i}"]}
            )
        )
    gb = tmp_path / "r.gb"
    SeqIO.write(r, gb, "genbank")
    out = tmp_path / "new"
    args = ["parsegb", "-s", str(gb), "--all_cds_dir", str(out)]
    assert main(args) == 0
    with (out / "features.tsv").open() as stream:
        assert [
            (r["source_status"], r["taxid"])
            for r in csv.DictReader(stream, delimiter="\t")
        ] == [("matched", "1"), ("ambiguous", ""), ("matched", "2")]
    SeqIO.write([r, r], gb, "genbank")
    assert main([*args[:-1], str(tmp_path / "duplicate")]) != 0
    assert not (tmp_path / "duplicate").exists()


@pytest.mark.parametrize("sites", [[4, 1], [1, 1]])
def test_concat_rejects_nonmonotone_backtrim_map(tmp_path, capsys, sites):
    args = concat_args(tmp_path)
    path = tmp_path / "map"
    path.write_text(json.dumps(backtrim_mapping(*sites)))
    assert main(args) != 0
    error = capsys.readouterr().err
    assert str(path) in error and "strictly increasing" in error
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("code", "codon", "aa"), [(27, "TGA", "W"), (28, "TAA", "Q"), (31, "TAG", "E")]
)
@pytest.mark.parametrize("strand", [1, -1])
def test_dual_coding_genbank_termination_depends_on_three_prime_end(
    code, codon, aa, strand
):
    from Bio.SeqFeature import AfterPosition, BeforePosition
    from cdskit.genbank_cds import inspect_feature

    sequence = Seq("ATG" + codon * 2)
    record = SeqRecord(
        sequence if strand == 1 else sequence.reverse_complement(), id="record"
    )
    for complete in (True, False):
        start = BeforePosition(0) if strand == -1 and not complete else 0
        end = AfterPosition(9) if strand == 1 and not complete else 9
        feature = SeqFeature(
            SimpleLocation(start, end, strand),
            type="CDS",
            qualifiers={
                "gene": ["copy"],
                "transl_table": [str(code)],
                "translation": ["M" + aa * (1 if complete else 2)],
            },
        )
        row, _, _, coding, reasons = inspect_feature(record, feature, 1, [])
        assert (row["translation_check"], coding, reasons) == (
            "match",
            str(sequence),
            [],
        )
