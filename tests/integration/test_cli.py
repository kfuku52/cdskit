"""
Tests for cdskit CLI (command line interface).

These tests verify that argparse help strings are properly formatted
and don't cause errors (e.g., Issue #10 with % characters).
"""

import bz2
import gzip
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cdskit.cli import main as cli_main
from cdskit.cliutil import CdskitArgumentParser, parse_bool, resolve_threads


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        pytest.param(
            ["stats"], "Number of sequences: 2\nTotal length: 6\n", id="chunks"
        ),
        pytest.param(["translate"], ">a\nM\n>b\nK\n", id="records"),
        pytest.param(["translate", "--prepare_cds"], ">a\nM\n>b\nK\n", id="prepared"),
        pytest.param(["validate", "--profile", "dna"], "", id="strict"),
    ],
)
@pytest.mark.parametrize(("codec", "suffix"), [(gzip, ".gz"), (bz2, ".bz2")])
@pytest.mark.parametrize("use_suffix", [True, False], ids=["suffix", "magic"])
def test_compressed_fasta_dispatch(
    tmp_path, capsys, command, expected, codec, suffix, use_suffix
):
    source = tmp_path / ("reads.fa" + (suffix if use_suffix else ""))
    data = codec.compress(b">a\nATG\n") + codec.compress(b">b\nAAA\n")
    source.write_bytes(data)
    argv = [*command, "--seq_file", str(source)]
    assert cli_main(argv) == 0
    result = capsys.readouterr()
    if command[0] == "stats":
        assert result.out.startswith(expected)
    else:
        assert result.out == expected
    assert "cdskit " not in result.out

    source.write_bytes(data[:-1])
    assert cli_main(argv) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert str(source) in result.err
    assert "truncated" in result.err.lower()
    assert "Traceback" not in result.err


@pytest.mark.parametrize("command", [["translate"], ["validate", "--profile", "dna"]])
def test_fasta_stdin_remains_open(monkeypatch, capsys, command):
    stream = io.StringIO(">a\nATG\n")
    monkeypatch.setattr(sys, "stdin", stream)
    assert cli_main([*command, "--seq_file", "-"]) == 0
    assert capsys.readouterr().out == (">a\nM\n" if command[0] == "translate" else "")
    assert not stream.closed


@pytest.mark.parametrize(
    ("command", "alias", "canonical", "value"),
    [
        (["printseq"], "--seqname", "--seq_name_regex", "id=1"),
        (["printseq"], "--seq_name", "--seq_name_regex", "id=1"),
        (["rmseq"], "--seqname", "--seq_name_regex", "id=1"),
        (["rmseq"], "--seq_name", "--seq_name_regex", "id=1"),
        (
            ["accession2fasta", "--accession_file", "ids.txt"],
            "--seqnamefmt",
            "--seq_name_format",
            "accessions",
        ),
        (["parsegb"], "--seqnamefmt", "--seq_name_format", "accessions"),
        (["mask"], "--stopcodon", "--stop_codon", "no"),
        (["mask"], "--ambiguouscodon", "--ambiguous_codon", "no"),
        (["gapjust"], "--ingff", "--in_gff", "input.gff"),
        (["gapjust"], "--outgff", "--out_gff", "output.gff"),
        (["intersection"], "--ingff", "--in_gff", "input.gff"),
        (
            ["intersection", "--in_gff", "input.gff"],
            "--outgff",
            "--out_gff",
            "output.gff",
        ),
        (
            ["intersection", "--in_gff", "input.gff"],
            "--fix_outrange_gff_records",
            "--fix_out_of_range_gff_records",
            "no",
        ),
    ],
)
def test_deprecated_command_aliases(command, alias, canonical, value, capsys):
    from cdskit.cli import psr

    expected = psr.parse_args([*command, canonical, value])
    assert capsys.readouterr().err == ""

    assert psr.parse_args([*command, f"{alias}={value}"]) == expected
    assert (
        capsys.readouterr().err
        == f"Warning: {alias} is deprecated; use {canonical} instead.\n"
    )


@pytest.mark.parametrize("model", [None, "targeting5", "custom.pt"])
def test_localize_model_default_and_override(model):
    from cdskit.cli import psr

    argv = ["localize", "--seq_file", "proteins.faa"]
    if model is not None:
        argv.extend(["--model", model])
    assert psr.parse_args(argv).model == (model or "esm2-localization-v1")


def test_localize_default_offline_reports_actionable_error(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("CDSKIT_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("CDSKIT_OFFLINE", "1")
    seq_file = tmp_path / "protein.faa"
    seq_file.write_text(">protein\nMAAAA\n")
    assert (
        cli_main(["localize", "--seq_file", str(seq_file), "--seq_type", "protein"])
        == 1
    )
    error = capsys.readouterr().err
    assert "esm2-localization-v1" in error
    assert "model download is disabled" in error


class TestCLIHelpStrings:
    """Tests for CLI help string formatting.

    Issue #10: ValueError: badly formed help string
    This occurred in Python 3.14 because of unescaped % in help text.
    The help string for --replace_chars contained special characters including %
    which was interpreted as a format specifier.
    """

    def test_label_replace_chars_help_format(self, capsys):
        """Test the specific help string format from Issue #10.

        The --replace_chars argument has a help string containing special characters
        including %. This must be properly escaped or it causes errors in Python 3.14+.
        """
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["label", "--help"])
        captured = capsys.readouterr()

        assert exc_info.value.code == 0
        assert "--replace_chars" in captured.out
        assert "!@#$%^&*+=/?<>|--_" in captured.out
        assert captured.err == ""


class TestCLIVersion:
    """The executable reports the installed package version."""

    @pytest.mark.subprocess
    def test_root_version_option(self):
        """Test that cdskit --version works without a subcommand."""
        from cdskit import __version__

        cli_path = Path(__file__).resolve().parents[2] / "cdskit" / "cdskit"
        result = subprocess.run(
            [sys.executable, str(cli_path), "--version"],
            check=True,
            capture_output=True,
            text=True,
        )

        assert result.stdout.strip() == f"cdskit version {__version__}"
        assert result.stderr == ""


class TestCLIConsistency:
    def test_automatic_help_describes_representative_argument_roles(self):
        parser = CdskitArgumentParser()
        parser.add_argument("--training_tsv")
        parser.add_argument("--verbose", action="store_true")

        help_text = parser.format_help()

        assert "Path to the training TSV file." in help_text
        assert "Enable detailed progress output." in help_text
        assert "Set training tsv." not in help_text

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("yes", True),
            ("true", True),
            ("1", True),
            ("no", False),
            ("off", False),
            ("0", False),
        ],
    )
    def test_boolean_spellings_are_shared(self, text, expected):
        assert parse_bool(text) is expected

    def test_threads_zero_respects_allocation_and_safety_limit(self, monkeypatch):
        monkeypatch.setattr("cdskit.cliutil.os.cpu_count", lambda: 128)
        monkeypatch.setattr(
            "cdskit.cliutil.os.sched_getaffinity",
            lambda pid: {16, 17, 18, 19},
            raising=False,
        )
        monkeypatch.setenv("CDSKIT_MAX_THREADS", "64")
        assert resolve_threads(0) == 4
        assert resolve_threads(8) == 8  # Explicit requests keep their meaning.
        monkeypatch.setenv("CDSKIT_MAX_THREADS", "2")
        assert resolve_threads(0) == 2

    def test_threads_zero_uses_process_count_without_affinity_api(self, monkeypatch):
        monkeypatch.delattr("cdskit.cliutil.os.sched_getaffinity", raising=False)
        monkeypatch.setattr("cdskit.cliutil.os.cpu_count", lambda: 128)
        monkeypatch.setattr(
            "cdskit.cliutil.os.process_cpu_count", lambda: 3, raising=False
        )
        assert resolve_threads(0) == 3

    def test_threads_above_safety_limit_are_rejected(self):
        with pytest.raises(ValueError, match="--threads should be <= 64"):
            resolve_threads(65)

    def test_public_cli_legacy_option_warns_and_still_runs(self, tmp_path, capsys):
        fasta = tmp_path / "input.fasta"
        fasta.write_text(">seq1\nATGAAA\n", encoding="utf-8")

        return_code = cli_main(["stats", "--seqfile", str(fasta)])
        captured = capsys.readouterr()

        assert return_code == 0
        assert "--seqfile is deprecated; use --seq_file" in captured.err
        assert "Number of sequences: 1" in captured.out

    def test_cli_rejects_input_output_collision_without_modifying_input(
        self, tmp_path, capsys
    ):
        fasta = tmp_path / "input.fasta"
        original = ">seq1\nATGAAA\n"
        fasta.write_text(original, encoding="utf-8")

        return_code = cli_main(
            [
                "translate",
                "--seq_file",
                str(fasta),
                "--out_file",
                str(fasta),
            ]
        )
        captured = capsys.readouterr()

        assert return_code == 1
        assert "Input and output paths should be different" in captured.err
        assert fasta.read_text(encoding="utf-8") == original

    def test_threaded_checkout_cli_runs_command_once(self, tmp_path, capsys):
        fasta = tmp_path / "input.fasta"
        output = tmp_path / "output.fasta"
        fasta.write_text(
            "".join(f">seq{i}\nATGAAA\n" for i in range(2_000)),
            encoding="utf-8",
        )

        return_code = cli_main(
            [
                "translate",
                "--seq_file",
                str(fasta),
                "--out_file",
                str(output),
                "--threads",
                "2",
            ]
        )
        captured = capsys.readouterr()

        assert return_code == 0
        assert captured.err.count("cdskit translate: started") == 1
        assert (
            sum(line.startswith(">") for line in output.read_text().splitlines())
            == 2_000
        )

    @pytest.mark.subprocess
    def test_checkout_script_wrapper_runs_directly(self):
        script_path = (
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "split_eukaryota_presets.py"
        )
        command = [str(script_path), "--help"]
        if os.name == "nt":
            command.insert(0, sys.executable)

        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )

        assert "--eukaryota_tsv" in result.stdout
        assert result.stderr == ""
