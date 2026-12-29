import bz2
import csv
import gzip
import io
import json
import os
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from cdskit import align, domain_database, domain_search
from cdskit.alignment_io import copy_to_stdout
from cdskit.cli import main


def put(path, text):
    path.write_text(text)
    return path


def test_streamed_domain_table_preserves_manifest_bytes(tmp_path, monkeypatch):
    table = tmp_path / "domains.tsv"
    data = "qacc\tsacc\nséquence\t\n".encode()
    table.write_bytes(data)
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="ascii", newline="\r\n")
    monkeypatch.setattr("sys.stdout", stream)
    copy_to_stdout(table)
    assert buffer.getvalue() == data


def test_align_fasta_output_formats(tmp_path):
    fasta = ">séquence\nACGT\n".encode()
    source = tmp_path / "input.fa"
    source.write_bytes(fasta)

    def run(name):
        output = tmp_path / name
        args = ["align", "--seq_type", "dna", "-s", str(source), "-o", str(output)]
        assert main(args) == 0
        assert align.read_fasta(output, aligned=True) == {"séquence": "ACGT"}
        return output.read_bytes()

    assert run("plain.fa") == fasta
    compressed = run("first.fa.gz")
    assert compressed == run("second.fa.GZ")
    assert compressed[3:8] == bytes(5)  # No filename or timestamp.
    assert gzip.decompress(compressed) == fasta
    assert bz2.decompress(run("result.fa.bz2")) == fasta
    assert bz2.decompress(run("result.fa.BZ2")) == fasta


def failing_stdout(monkeypatch, binary, failure="flush"):
    stream = io.BytesIO() if binary else io.StringIO()
    write = stream.write

    def fail_write(data):
        write(data)
        raise OSError("stdout write failed")

    def flush():
        if stream.tell():
            raise OSError("stdout flush failed")

    if failure == "write":
        monkeypatch.setattr(stream, "write", fail_write)
    monkeypatch.setattr(stream, "flush", flush)
    stdout = SimpleNamespace(buffer=stream, flush=flush) if binary else stream
    monkeypatch.setattr("sys.stdout", stdout)


@pytest.mark.parametrize("binary", [True, False], ids=["binary", "text"])
@pytest.mark.parametrize("failure", ["write", "flush"])
def test_align_stdout_failure_preserves_outputs(
    tmp_path, monkeypatch, capsys, binary, failure
):
    source = put(tmp_path / "input.fa", ">a\nACGT\n")
    report = put(tmp_path / "report.tsv", "original")
    columns = tmp_path / "columns.tsv"
    failing_stdout(monkeypatch, binary, failure)
    args = [
        "align",
        "--seq_type",
        "dna",
        "-s",
        str(source),
        "--strategy",
        "query_backbone",
        "--backbone_file",
        str(source),
        "--backbone_report",
        str(report),
        "--column_map",
        str(columns),
        "-o",
        "-",
    ]
    assert main(args) == 1
    assert f"stdout {failure} failed" in capsys.readouterr().err
    assert report.read_text() == "original"
    assert set(tmp_path.iterdir()) == {source, report}


@pytest.mark.parametrize("binary", [True, False], ids=["binary", "text"])
def test_rpsblast_stdout_flush_failure_preserves_manifest(
    tmp_path, monkeypatch, capsys, binary
):
    source = put(tmp_path / "input.fa", ">a\nMKT\n")
    manifest = put(tmp_path / "manifest.json", "original")
    database = SimpleNamespace(content_identity=dict)
    monkeypatch.setattr(domain_search, "run_search", lambda *args: ([], database))
    failing_stdout(monkeypatch, binary)
    args = [
        "rpsblast",
        "--seq_type",
        "aa",
        "-s",
        str(source),
        "--manifest",
        str(manifest),
    ]
    assert main(args) == 1
    assert "stdout flush failed" in capsys.readouterr().err
    assert manifest.read_text() == "original"
    assert set(tmp_path.iterdir()) == {source, manifest}


def fasta_stub(binary, source, output, seq_type, threads, options):
    rows = align.read_fasta(source, aligned=True)
    if "--addfragments" in options:
        rows.update(align.read_fasta(options[-1]))
    width = max(map(len, rows.values()))
    align.write_fasta(
        output, {key: row.ljust(width, "-") for key, row in rows.items()}, rows
    )


@pytest.mark.parametrize(
    ("seqtype", "rows", "expected"),
    [
        ("aa", "MTR\n>b\nMS", ">a\nMTR\n>b\nMS-\n"),
        ("dna", "ACTCA\n>b\nACN", ">a\nACTCA\n>b\nACN--\n"),
        ("codon", "ATGGCCTAA\n>b\nATGANN", ">a\nATGGCCTAA\n>b\nATGANN---\n"),
    ],
)
def test_align_types_and_gzip(tmp_path, monkeypatch, seqtype, rows, expected):
    monkeypatch.setattr(align, "tool_path", str)
    monkeypatch.setattr(align, "_run_mafft", fasta_stub)
    source = put(tmp_path / "in.fa", ">a\n" + rows + "\n")
    output = tmp_path / "out.fa.gz"
    assert (
        main(["align", "--seq_type", seqtype, "-s", str(source), "-o", str(output)])
        == 0
    )
    assert gzip.decompress(output.read_bytes()).decode() == expected


def test_precomputed_domains_are_reused_including_no_hits(tmp_path, monkeypatch):
    monkeypatch.setattr(align, "_run_mafft", fasta_stub)
    monkeypatch.setattr(align, "tool_path", str)

    def fail(*args):
        raise AssertionError("Complete precomputed domains called the search runtime")

    monkeypatch.setattr(domain_search, "run_search", fail)
    fasta = put(
        tmp_path / "family.fa", ">human\nMDDD\n>mouse\nMDDD\n>fish\nMDDD\n>fly\nMDD\n"
    )
    query = put(tmp_path / "query.fa", ">human\nMDDD\n")
    domains = put(
        tmp_path / "hits.tsv",
        "qacc\tsacc\tqstart\tqend\tsstart\tsend\tbitscore\tqlen\n"
        "human\tpfam\t1\t4\t1\t4\t9\t4\nmouse\tpfam\t1\t2\t1\t2\t5\t4\n"
        "fish\tpfam\t1\t4\t1\t4\t8\t4\nfly\t\t\t\t\t\t\t3\n",
    )
    report, columns, output = (
        tmp_path / name for name in ("report.tsv", "columns.tsv", "out.fa")
    )
    argv = [
        "align",
        "--seq_type",
        "aa",
        "--strategy",
        "query_backbone",
        "-s",
        str(fasta),
        "-o",
        str(output),
        "--query_file",
        str(query),
        "--rpsblast_tsv",
        str(domains),
        "--backbone_size",
        "2",
        "--backbone_report",
        str(report),
        "--column_map",
        str(columns),
        "--no_download",
    ]
    assert main(argv) == 0
    with report.open() as handle:
        selected = {
            r["gene_id"]
            for r in csv.DictReader(handle, delimiter="\t")
            if r["backbone_rank"]
        }
    assert selected == {"human", "fish"}
    assert list(align.read_fasta(output)) == ["human", "mouse", "fish", "fly"]
    previous = output.read_bytes()
    domains.write_text(domains.read_text().replace("fly\t\t\t\t\t\t\t3\n", ""))
    assert main(argv) == 1
    assert output.read_bytes() == previous

    searches = []

    def search(sequences, args, seq_type, directory, expected_database=None):
        searches.append(sequences)
        fields = domain_search.RPS_FIELDS
        no_hit = [dict(qacc=gene, qlen=len(seq)) for gene, seq in sequences.items()]
        return ([row.get(field, "") for field in fields] for row in no_hit), None

    monkeypatch.setattr(domain_search, "run_search", search)
    assert main([*argv, "--search_missing_domains"]) == 0
    assert searches == [{"fly": "MDD"}]


def test_chunked_fasta_index_and_backbone_mapping(tmp_path):
    first = b">a\n" + b"A" * (4 * 1024 * 1024 - 4) + b"\n"
    second = b">b desc\r\nGT\r\n"
    handle = io.BytesIO(first + second)
    assert align.fasta_offsets(handle) == {
        "a": (0, len(first)),
        "b": (len(first), len(second)),
    }
    with pytest.raises(ValueError, match="unique"):
        align.fasta_offsets(io.BytesIO(first + b">a\nGT\n"))
    table = tmp_path / "map.tsv"
    source = {"a": "G-A", "b": "-CA"}
    align.write_column_map(source, {"b": "--CA", "a": "G--A"}, table)
    assert (
        table.read_text()
        == "alignment_column\tbackbone_column\n1\t1\n2\t\n3\t2\n4\t3\n"
    )
    with pytest.raises(ValueError, match="changed the backbone alignment"):
        align.write_column_map(source, {"a": "--GA", "b": "C--A"}, table)


def test_provided_backbone_and_genetic_code(tmp_path, monkeypatch):
    monkeypatch.setattr(align, "_run_mafft", fasta_stub)
    monkeypatch.setattr(align, "tool_path", str)
    source = put(tmp_path / "cds.fa", ">a\nATGTGA\n>b\nATG\n")
    core = put(tmp_path / "core.fa", ">a\nMW\n")
    output = tmp_path / "result.fa"
    assert (
        main(
            [
                "align",
                "--strategy",
                "query_backbone",
                "--seq_type",
                "codon",
                "--codon_table",
                "2",
                "--backbone_file",
                str(core),
                "-s",
                str(source),
                "-o",
                str(output),
            ]
        )
        == 0
    )
    assert output.read_text() == ">a\nATGTGA\n>b\nATG---\n"


@pytest.mark.parametrize("manifest_name", ["search.json", "search.json.gz"])
def test_search_preserves_ids_and_records_no_hits(tmp_path, monkeypatch, manifest_name):
    def fake(command, **kwargs):
        path = Path(command[command.index("-out") + 1])
        assert command[command.index("-num_threads") + 1] == "2"
        assert command[command.index("-mt_mode") + 1] == "1"
        path.write_text(
            'cdskit1\tCDD:0001\t100\t4\t0\t0\t1\t4\t3\t6\t1e-4\t40\t4\t8\t"Domain name"\n'
        )

    monkeypatch.setattr(domain_search.subprocess, "run", fake)
    monkeypatch.setattr(domain_search, "tool_path", str)
    prefix = tmp_path / "Pfam"
    put(tmp_path / "Pfam.rps", "profile")
    put(tmp_path / "Pfam.loo", "lookup")
    source = put(tmp_path / "family.fa", ">sp|a\nMFVD\n>sp|ab\nMS\n")
    table = tmp_path / "domains.tsv"
    manifest = tmp_path / manifest_name
    assert (
        main(
            [
                "rpsblast",
                "--seq_type",
                "aa",
                "-s",
                str(source),
                "-o",
                str(table),
                "--manifest",
                str(manifest),
                "--db_prefix",
                str(prefix),
                "--threads",
                "2",
                "--rps_mt_mode",
                "queries",
            ]
        )
        == 0
    )
    domains = domain_search.read_domains(table, "aa", {"sp|a": "MFVD", "sp|ab": "MS"})
    assert domains["sp|a"][0].model == "CDD:0001"
    assert domains["sp|ab"] == []
    with domain_search.open_text(manifest) as handle:
        receipt = json.load(handle)
    assert receipt["coordinate_unit"] == "aa"
    assert receipt["schema_version"] == 2
    assert receipt["database"]["file_sha256"] == {
        name: domain_search.file_digest(tmp_path / name)
        for name in ("Pfam.rps", "Pfam.loo")
    }
    assert '\t"Domain name"\n' in table.read_text()
    options = SimpleNamespace(evalue=0.01, codontable=1)
    sequences = {"sp|a": "MFVD", "sp|ab": "MS"}
    domain_search.validate_domain_manifest(manifest, table, "aa", sequences, options)
    table.write_text(table.read_text().replace("40\t", "30\t"))
    with pytest.raises(ValueError, match="does not match"):
        domain_search.validate_domain_manifest(
            manifest, table, "aa", sequences, options
        )


@pytest.mark.parametrize("reference", [{"new": "AA"}, {"a": "AA"}])
def test_v1_manifest_reuse_and_full_refresh(tmp_path, monkeypatch, reference):
    candidates = {"a": "GG", "b": "VV"}
    table = put(
        tmp_path / "hits.tsv",
        "qacc\tsacc\tqstart\tqend\tsstart\tsend\tbitscore\n"
        "a\told\t1\t2\t1\t2\t10\nb\t\t\t\t\t\t\n",
    )
    manifest = put(
        tmp_path / "manifest.json",
        json.dumps(
            dict(
                schema_version=1,
                coordinate_unit="aa",
                sequence_sha256=domain_search.sequence_digest(candidates),
                table_sha256=domain_search.file_digest(table),
                evalue=0.01,
                database={"files": {"Pfam.rps": {"bytes": 8, "mtime_ns": 0}}},
            )
        ),
    )
    args = SimpleNamespace(
        rpsblast_tsv=table,
        domain_manifest=manifest,
        evalue=0.01,
        search_missing_domains=False,
    )
    searches = []

    def search(sequences, args, seq_type, directory, expected_database=None):
        assert expected_database is None
        searches.append(sequences)
        return [
            [gene if field == "qacc" else "" for field in domain_search.RPS_FIELDS]
            for gene in sequences
        ], None

    monkeypatch.setattr(domain_search, "run_search", search)
    domains, _ = align._query_domains(
        args, candidates, {"a": "GG"}, "aa", tmp_path, {"a"}
    )
    assert domains["a"][0].model == "old"
    with pytest.raises(ValueError, match="search_missing_domains"):
        align._query_domains(args, candidates, reference, "aa", tmp_path, set())
    assert searches == []
    args.search_missing_domains = True
    domains, alternate = align._query_domains(
        args, candidates, reference, "aa", tmp_path, set()
    )
    assert domains["a"] == [] and all(hits == [] for hits in alternate.values())
    assert searches == (
        [candidates, reference] if "a" in reference else [candidates | reference]
    )
    assert "old" in table.read_text()


def test_v2_compares_db_contents_before_extending(tmp_path, monkeypatch):
    prefix = tmp_path / "Pfam"
    put(tmp_path / "Pfam.pal", "DBLIST Pfam.00\nOIDLIST include.pms\n")
    names = ["include.pms", "Pfam.00.loo", "Pfam.00.rps", "Pfam.00.psq", "Pfam.pdb"]
    for name in names:
        put(tmp_path / name, "index")
    opts = SimpleNamespace(db_prefix=prefix, evalue=0.01, threads=1, rps_mt_mode="auto")
    expected = domain_database.resolve_database(opts).content_identity()
    assert set(expected["file_sha256"]) == {"Pfam.pal", *names}
    copy = tmp_path / "restored"
    copy.mkdir()
    for name in expected["file_sha256"]:
        p = copy / name
        p.write_bytes((tmp_path / name).read_bytes())
        os.utime(p, ns=(10**18, 10**18))
    for name in ("Pfam.notes.txt", "Pfam.00.notes.txt", "Pfam.01.rps", "Pfam.pdb-lock"):
        put(copy / name, "unrelated")
    opts.db_prefix = copy / "Pfam"
    monkeypatch.setattr(domain_search, "tool_path", str)

    def search(command, check):
        Path(command[command.index("-out") + 1]).touch()

    monkeypatch.setattr(domain_search.subprocess, "run", search)
    rows, _ = domain_search.run_search({"a": "AA"}, opts, "aa", tmp_path, expected)
    assert [row[0] for row in rows] == ["a"]
    index = copy / "Pfam.pdb"
    stamp = index.stat().st_mtime_ns
    index.write_text("INDEX")
    os.utime(index, ns=(stamp, stamp))
    with pytest.raises(ValueError, match="differs"):
        domain_search.run_search({"a": "AA"}, opts, "aa", tmp_path, expected)


def test_existing_split_cache_receipt_keeps_working(tmp_path):
    put(tmp_path / "Pfam.pal", "DBLIST Pfam.00\n")
    volume = ["Pfam.pal", "Pfam.00.loo", "Pfam.00.rps", "Pfam.00.notes"]
    for name in [*volume[1:], "Pfam.pdb"]:
        put(tmp_path / name, name)
    url = "https://example.invalid/Pfam"
    receipt = dict(
        source_url=url,
        archive_sha256="legacy",
        files={
            name: dict(
                bytes=(st := (tmp_path / name).stat()).st_size, mtime_ns=st.st_mtime_ns
            )
            for name in volume
        },
    )
    raw = json.dumps(receipt)
    put(tmp_path / "database.json", raw)
    identity = domain_database._cached_database(tmp_path, url).content_identity()
    assert identity["archive_sha256"] == "legacy"
    assert set(identity["file_sha256"]) == {*volume[:-1], "Pfam.pdb"}
    assert (tmp_path / "database.json").read_text() == raw


def test_dna_frames_are_scored_in_translation_order(tmp_path):
    table = put(
        tmp_path / "dna.tsv",
        "qacc\tsacc\tqstart\tqend\tsstart\tsend\tbitscore\tqframe\n"
        "ref\tA\t45\t30\t1\t5\t30\t-1\nref\tB\t29\t15\t1\t5\t20\t-1\n"
        "ref\tA\t1\t12\t1\t4\t15\t1\n",
    )
    result = domain_search.read_domains(table, "dna", {"ref": "C" * 50})
    assert [hit.model for hit in align.architecture(result["ref"])] == ["A", "B"]


def test_download_is_published_once_and_retried_after_failure(tmp_path, monkeypatch):
    attempts = []

    def fake(url, staging):
        attempts.append(url)
        if len(attempts) == 1:
            raise OSError("incomplete archive")
        put(staging / "Pfam.loo", "reference index")
        put(staging / "Pfam.rps", "reference profiles")
        return {
            "source_url": url,
            "archive_sha256": "test",
            "files": domain_database._describe_database(staging / "Pfam"),
        }

    monkeypatch.setattr(domain_database, "_download", fake)
    monkeypatch.setattr(domain_database, "PFAM_URL", "https://example.invalid/data")
    options = SimpleNamespace(
        db_prefix=None,
        db_preferred=[],
        db_url=None,
        db_cache=tmp_path,
        no_download=False,
    )
    with pytest.raises(OSError, match="incomplete archive"):
        domain_database.resolve_database(options)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: domain_database.resolve_database(options), range(4))
        )
    assert len(attempts) == 2
    assert len({db.prefix for db in results}) == 1
    options.no_download = True
    assert domain_database.resolve_database(options).prefix == results[0].prefix


def test_pfam_database_validates_split_volumes_and_archive_paths(tmp_path):
    put(tmp_path / "Pfam.pal", "DBLIST Pfam.00 Pfam.01\n")
    for name in ("Pfam.00.loo", "Pfam.00.rps", "Pfam.01.loo"):
        put(tmp_path / name, "partial")
    with pytest.raises(FileNotFoundError, match=re.escape("Pfam.01.rps")):
        domain_database.database_files(tmp_path / "Pfam")
    archive = tmp_path / "malformed.tgz"
    with tarfile.open(archive, "w:gz") as writer:
        writer.add(tmp_path / "Pfam.00.loo", arcname="../Pfam.loo")
    with pytest.raises(ValueError, match="Unsafe archive path"):
        domain_database._extract_pfam(archive, tmp_path)


@pytest.mark.parametrize(
    ("output_option", "name"), [("-o", "Pfam.00.rps"), ("--manifest", "Pfam.pdb")]
)
def test_domain_search_protects_split_database_files(
    tmp_path, monkeypatch, capsys, output_option, name
):
    prefix = tmp_path / "Pfam"
    put(tmp_path / "Pfam.pal", "DBLIST Pfam.00\n")
    put(tmp_path / "Pfam.00.loo", "lookup")
    put(tmp_path / "Pfam.00.rps", "profiles")
    volume = put(tmp_path / name, "protected DB component")
    source = put(tmp_path / "protein.fa", ">a\nMDEF\n")
    monkeypatch.setattr(domain_search, "tool_path", str)
    assert (
        main(
            [
                "rpsblast",
                "--seq_type",
                "aa",
                "-s",
                str(source),
                "--db_prefix",
                str(prefix),
                output_option,
                str(volume),
            ]
        )
        == 1
    )
    assert "Input and output paths" in capsys.readouterr().err
    assert volume.read_text() == "protected DB component"


@pytest.mark.parametrize("row", ["seq", "seq\tplant\textra"])
def test_annotations_require_rectangular_rows(tmp_path, row):
    src = put(tmp_path / "species.tsv", "gene_id\tspecies\n" + row + "\n")
    with pytest.raises(ValueError, match="width"):
        align._annotations(src, "species", str)


def test_complete_backbone_needs_no_mafft_and_can_write_gzip_map(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("No external alignment is needed for a complete backbone")

    monkeypatch.setattr(align, "tool_path", unexpected)
    src = put(tmp_path / "in.fa", ">a\nACG\n>b\nAC\n")
    backbone = put(tmp_path / "aligned.fa", ">a\nACG\n>b\nAC-\n")
    table = tmp_path / "map.tsv.gz"
    assert (
        main(
            [
                "align",
                "--seq_type",
                "dna",
                "--strategy",
                "query_backbone",
                "-s",
                str(src),
                "--backbone_file",
                str(backbone),
                "--column_map",
                str(table),
            ]
        )
        == 0
    )
    assert gzip.decompress(table.read_bytes()).decode().splitlines() == [
        "alignment_column\tbackbone_column",
        "1\t1",
        "2\t2",
        "3\t3",
    ]
    with pytest.raises(ValueError, match="changed the backbone"):
        align.write_column_map({"a": "A-", "b": "-B"}, {"a": "-A", "b": "B-"}, None)


@pytest.mark.parametrize("kind", ["aa", "codon"])
def test_align_batch_skips_small_families_and_matches_independent_jobs(
    tmp_path, monkeypatch, kind
):
    monkeypatch.setattr(align, "tool_path", str)
    monkeypatch.setattr(align, "_run_mafft", fasta_stub)
    options = ["align", "--seq_type", kind, "--codon_table", "2", "--threads", "1"]
    if kind == "codon":
        options.append("--mask_codons")
    batch = [*options, "--skip-singletons"]
    expected = {}
    records = ["ATGTGATAG", "ATGCCC"] if kind == "codon" else ["MTY", "MR"]
    for i, size in enumerate((2, 0, 1, 2)):
        src, dst = tmp_path / f"{i}.fa.gz", tmp_path / f"{i}.out.fa.gz"
        src.write_bytes(
            b"".join(
                gzip.compress(f">g{i}_{j}\n{seq}\n".encode())
                for j, seq in enumerate(records[:size])
            )
            or gzip.compress(b"")
        )
        dst.write_bytes(b"original")
        batch.extend(["--pair", str(src), str(dst)])
        if size == 2:
            single = tmp_path / f"{i}.single.fa.gz"
            assert main([*options, "-s", str(src), "-o", str(single)]) == 0
            expected[dst] = single.read_bytes()
        else:
            expected[dst] = b"original"
    assert main(batch) == 0
    assert all(dst.read_bytes() == data for dst, data in expected.items())


def test_batch_alignment_fails_without_partial_publication(tmp_path):
    a = put(tmp_path / "a.fa", ">a\nATG\n")
    b = tmp_path / "b.fa.gz"
    b.write_bytes(gzip.compress(b">b\nGCA\n")[:-4])
    x, y = (put(tmp_path / name, "old") for name in ("x.fa", "y.fa"))
    args = ["align", "--seq_type", "dna", "--pair", str(a), str(x)]
    assert main([*args, "--pair", str(b), str(y)]) == 1
    assert main([*args, "--pair", str(a), str(a)]) == 1
    assert main([*args, "--pair", str(b), str(x)]) == 1
    assert main([*args, "-o", str(y)]) == 1
    assert main([*args, "--pair", "-", str(y)]) == 1
    assert main(["align", "--seq_type", "dna", "--skip-singletons"]) == 1
    assert x.read_text() == y.read_text() == "old"
    assert a.read_text() == ">a\nATG\n"
    assert set(tmp_path.iterdir()) == {a, b, x, y}
