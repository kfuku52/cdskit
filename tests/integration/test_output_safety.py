import bz2
import csv
import gzip
import io
import json
import os
import sys
from unittest.mock import patch

import pytest

from cdskit.cli import main, subparsers
from cdskit.command_paths import COMMAND_PATHS


def test_all_public_commands_declare_their_file_roles():
    assert set(COMMAND_PATHS) == set(subparsers.choices)


@pytest.mark.parametrize(
    ("suffix", "data"),
    [
        pytest.param("gz", b"", id="missing-gzip-stream"),
        pytest.param("gz", b"invalid", id="gzip-header"),
        pytest.param("gz", gzip.compress(b">a\nATG\n")[:-1], id="gzip-trailer"),
        # A reserved DEFLATE block type raises zlib.error, not BadGzipFile.
        pytest.param("gz", gzip.compress(b"")[:10] + b"\x07", id="deflate"),
        pytest.param("bz2", b"BZh9invalid", id="bzip2-header"),
        pytest.param("bz2", bz2.compress(b">a\nATG\n")[:-1], id="bzip2-trailer"),
        pytest.param(
            "bz2",
            bz2.compress(b">a\nATG\n") + b"BZh9invalid",
            id="bzip2-damaged-second-member",
        ),
    ],
)
def test_broken_compressed_input_preserves_output(tmp_path, capsys, suffix, data):
    source = tmp_path / f"reads.fa.{suffix}"
    source.write_bytes(data)
    output = tmp_path / "proteins.fa.gz"
    output.write_bytes(b"original")
    assert main(["translate", "-s", str(source), "-o", str(output)]) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert str(source) in result.err
    assert "Traceback" not in result.err
    assert source.read_bytes() == data
    assert output.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == {source, output}


@pytest.mark.parametrize("alias_is_input", [False, True])
@pytest.mark.parametrize("alias_kind", ["literal_tilde", "symlink_parent"])
def test_input_alias_cannot_bypass_collision_check(
    tmp_path, monkeypatch, capsys, alias_is_input, alias_kind
):
    monkeypatch.chdir(tmp_path)
    if alias_kind == "literal_tilde":
        directory = tmp_path / "~"
        directory.mkdir()
        alias = "~/input.fa"
    else:
        if os.name == "nt":
            pytest.skip("Windows resolves parent components before directory symlinks")
        directory = tmp_path / "actual"
        child = directory / "child"
        child.mkdir(parents=True)
        try:
            (tmp_path / "link").symlink_to(child, target_is_directory=True)
        except OSError:
            pytest.skip("Directory symlinks are unavailable")
        alias = "link/../input.fa"
    source = directory / "input.fa"
    contents = ">sequence\nATGAAA\n"
    source.write_text(contents)
    input_path, output_path = (alias, str(source))
    if not alias_is_input:
        input_path, output_path = output_path, input_path
    assert main(["translate", "--seq_file", input_path, "--out_file", output_path]) == 1
    assert "Input and output paths" in capsys.readouterr().err
    assert source.read_text() == contents


@pytest.mark.parametrize("command", ["gapjust", "intersection"])
def test_gff_stdout_does_not_overwrite_literal_dash(
    tmp_path, monkeypatch, capsys, command
):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.fa"
    source.write_text(">seq1\nATGAAA\n")
    gff = tmp_path / "input.gff"
    contents = "##gff-version 3\nseq1\ttest\tgene\t1\t6\t.\t+\t.\tID=gene1\n"
    gff.write_text(contents)
    dash = tmp_path / "-"
    dash.write_text("keep this file")
    assert (
        main(
            [
                command,
                "--seq_file",
                str(source),
                "--in_gff",
                str(gff),
                "--out_file",
                str(tmp_path / "output.fa"),
                "--out_gff",
                "-",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == contents
    assert dash.read_text() == "keep this file"


@pytest.mark.parametrize("command", ["degeneracy", "localize-learn"])
def test_report_stdout_does_not_overwrite_literal_dash(
    tmp_path, monkeypatch, capsys, command
):
    monkeypatch.chdir(tmp_path)
    dash = tmp_path / "-"
    dash.write_text("keep this file")
    if command == "degeneracy":
        source = tmp_path / "input.fa"
        source.write_text(">a\nATGGCT\n>b\nATGGCC\n")
        arguments = ["--seq_file", str(source), "--prefix", "sites"]
        metric, value = "num_sequences", "2"
    else:
        source = tmp_path / "train.tsv"
        source.write_text(
            "sequence\tlocalization\tperoxisome\n"
            "MKKLAAA\tnoTP\tno\nMSSSSS\tSP\tno\nMLLLLL\tmTP\tno\n"
            "MRRRRR\tcTP\tno\nMTTTTT\tlTP\tno\n"
        )
        arguments = [
            "--training_tsv",
            str(source),
            "--seq_type",
            "protein",
            "--model_out",
            "model.json",
        ]
        metric, value = "num_used_rows", "5"
    assert main([command, *arguments, "--report", "-"]) == 0
    output = capsys.readouterr().out
    rows = list(csv.DictReader(io.StringIO(output), delimiter="\t"))
    assert {row["metric"]: row["value"] for row in rows}[metric] == value
    assert output.startswith("metric\tvalue\n")
    assert dash.read_text() == "keep this file"
    if command == "degeneracy":
        assert (
            tmp_path / "sites_4fold_positions.fasta"
        ).read_text() == ">a\nT\n>b\nC\n"
    else:
        assert (
            json.loads((tmp_path / "model.json").read_text())["model_type"]
            == "nearest_centroid_v1"
        )


@pytest.mark.parametrize(
    "command,input_option,contents",
    [
        ("backalign", "--aa_aln", ">seq1\nMK\n"),
        ("backtrim", "--trimmed_aa_aln", ">seq1\nMK\n"),
        ("accession2fasta", "--accession_file", "TEST0001\n"),
    ],
)
def test_auxiliary_input_cannot_be_overwritten(
    tmp_path, capsys, command, input_option, contents
):
    source = tmp_path / "input.txt"
    source.write_text(contents)
    assert main([command, input_option, str(source), "--out_file", str(source)]) == 1
    assert "Input and output paths should be different" in capsys.readouterr().err
    assert source.read_text() == contents


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize("error", [OSError, BrokenPipeError, ValueError])
@pytest.mark.parametrize("failure", ["write", "flush"])
@pytest.mark.parametrize(
    "args,output_name",
    [
        (["filter", "--report", "result.json"], "result.json"),
        (["pad", "-o", "result.fa", "--report", "-"], "result.fa"),
        (
            ["intersection", "-o", "result.fa", "--in_gff", "in.gff", "--out_gff", "-"],
            "result.fa",
        ),
        (["validate", "--profile", "quality", "--report", "qc.tsv"], "qc.tsv"),
        (["validate", "--profile", "quality", "--report", "qc.json"], "qc.json"),
        (
            ["backtrim", "-a", "aa.fa", "-o", "-", "--mapping_report", "map.json"],
            "map.json",
        ),
    ],
    ids=["fasta", "tsv", "gff", "validate-tsv", "validate-json", "backtrim"],
)
def test_stdout_failure_preserves_named_output(
    tmp_path, monkeypatch, capsys, args, output_name, failure, error, existing
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "in.fa").write_text(">seq1\nATGAAA\n")
    if args[0] == "intersection":
        (tmp_path / "in.gff").write_text("seq1\t.\tgene\t1\t6\t.\t+\t.\tID=g\n")
    elif args[0] == "backtrim":
        (tmp_path / "aa.fa").write_text(">seq1\nMK\n")
    output = tmp_path / output_name
    if existing:
        output.write_bytes(b"original")
    files = set(tmp_path.iterdir())

    with (
        patch("sys.stdout.flush", side_effect=error("stdout flush failed")) as flush,
        patch("sys.stdout.write", wraps=sys.stdout.write) as write,
    ):
        if failure == "write":
            write.side_effect = error("stdout write failed")
        status = main([*args, "-s", "in.fa"])

    captured = capsys.readouterr()
    assert status == 1
    assert f"stdout {failure} failed" in captured.err
    if failure == "write":
        flush.assert_not_called()
    else:
        assert captured.out
    if existing:
        assert output.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == files


@pytest.mark.parametrize("command", ["filter", "trimcodon"])
@pytest.mark.parametrize("report_suffix", ["json", "tsv"])
def test_failed_sequence_output_does_not_replace_report(
    tmp_path, command, report_suffix
):
    source = tmp_path / "in.fa"
    source.write_text(">seq1\nATGAAA\n")
    output = tmp_path / "out.fastq"
    output.write_text("original sequence output")
    report = tmp_path / f"report.{report_suffix}"
    report.write_text("original report")
    assert (
        main(
            [
                command,
                "--seq_file",
                str(source),
                "--out_file",
                str(output),
                "--out_seq_format",
                "fastq",
                "--report",
                str(report),
            ]
        )
        == 1
    )
    assert output.read_text() == "original sequence output"
    assert report.read_text() == "original report"


def test_filter_new_sequence_and_report_case_variants(tmp_path, capsys):
    source = tmp_path / "input.fa"
    source.write_text(">seq1\nATGAAA\n")
    output = tmp_path / "report.tsv"
    report = tmp_path / "REPORT.tsv"
    output.touch()
    aliases = report.exists()
    output.unlink()

    status = main(
        [
            "filter",
            "--seq_file",
            str(source),
            "--out_file",
            str(output),
            "--report",
            str(report),
        ]
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert source.read_text() == ">seq1\nATGAAA\n"
    if aliases:
        assert status == 1
        assert "Output paths should be different" in captured.err
        assert set(tmp_path.iterdir()) == {source}
    else:
        assert status == 0
        assert output.read_text() == source.read_text()
        assert report.read_text().startswith("schema_version\t")


@pytest.mark.parametrize("command", ["filter", "trimcodon"])
def test_sequence_and_json_report_commit_together(tmp_path, command):
    source = tmp_path / "in.fa"
    source.write_text(">seq1\nATGAAA\n")
    output = tmp_path / "out.fa"
    report = tmp_path / "report.json"
    assert (
        main(
            [
                command,
                "--seq_file",
                str(source),
                "--out_file",
                str(output),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    assert "ATGAAA" in output.read_text()
    assert isinstance(json.loads(report.read_text()), dict)


@pytest.mark.parametrize(
    "command,suffix",
    [("split", "1st_codon_positions"), ("degeneracy", "0fold_positions")],
)
def test_generated_output_filenames_cannot_replace_input(
    tmp_path, capsys, command, suffix
):
    prefix = tmp_path / "sequences"
    source = tmp_path / f"sequences_{suffix}.fasta"
    source.write_text(">sequence\nATGAAA\n")
    assert main([command, "--seq_file", str(source), "--prefix", str(prefix)]) == 1
    assert "Input and output paths" in capsys.readouterr().err
    assert source.read_text() == ">sequence\nATGAAA\n"


def test_resolved_model_alias_is_protected_before_loading(
    tmp_path, monkeypatch, capsys
):
    from cdskit import localize

    source = tmp_path / "sequences.fa"
    source.write_text(">sequence\nATGAAA\n")
    model = tmp_path / "cached-model.pt"
    model.write_bytes(b"existing model")
    monkeypatch.setattr(
        localize, "resolve_localize_model_path", lambda **kwargs: str(model)
    )
    monkeypatch.setattr(
        localize,
        "load_localize_model",
        lambda **kwargs: pytest.fail("Must reject before loading"),
    )
    assert (
        main(
            [
                "localize",
                "--seq_file",
                str(source),
                "--model",
                "plant",
                "--report",
                str(model),
            ]
        )
        == 1
    )
    assert "Input and output paths" in capsys.readouterr().err
    assert model.read_bytes() == b"existing model"


def test_expanded_model_path_is_protected(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    model = tmp_path / "model.json"
    model.write_text("existing model")
    assert main(["localize", "--model", "~/model.json", "--report", str(model)]) == 1
    assert "Input and output paths" in capsys.readouterr().err
    assert model.read_text() == "existing model"


@pytest.mark.parametrize(
    "command", ["filter", "trimcodon", "maxalign", "pad", "longestorf"]
)
def test_sequence_and_report_cannot_share_stdout(tmp_path, capsys, command):
    source = tmp_path / "input.fa"
    source.write_text(">s\nATGAAA\n")
    assert (
        main([command, "--seq_file", str(source), "--out_file", "-", "--report", "-"])
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "standard output" in captured.err


@pytest.mark.parametrize("command", ["intersection", "gapjust"])
def test_sequence_and_gff_cannot_share_stdout(tmp_path, capsys, command):
    source = tmp_path / "input.fa"
    source.write_text(">s\nATGAAA\n")
    gff = tmp_path / "input.gff"
    gff.write_text("s\t.\tgene\t1\t6\t.\t+\t.\tID=g\n")
    assert (
        main(
            [command, "--seq_file", str(source), "--in_gff", str(gff), "--out_gff", "-"]
        )
        == 1
    )
    assert capsys.readouterr().out == ""


def test_intersection_rejects_consuming_stdin_twice(tmp_path, capsys):
    assert (
        main(
            [
                "intersection",
                "--seq_file",
                "-",
                "--seq_file_2",
                "-",
                "--out_file_2",
                str(tmp_path / "other.fa"),
            ]
        )
        == 1
    )
    assert "standard input" in capsys.readouterr().err
    assert not (tmp_path / "other.fa").exists()
