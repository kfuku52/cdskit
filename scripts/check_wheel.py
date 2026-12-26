#!/usr/bin/env python3
"""Test an actual built wheel from outside the source tree in a fresh environment."""

from __future__ import annotations

import os
import csv
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


_CHECK_INSTALL = """
from importlib.machinery import ExtensionFileLoader
from importlib.metadata import version
from pathlib import Path
import sys

import cdskit
from cdskit import _trim, coordinates

package = Path(cdskit.__file__).resolve().parent
if not package.is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError(f"Imported cdskit outside the fresh environment: {package}")

installed = version("cdskit")
if installed != cdskit.__version__:
    raise RuntimeError(
        f"Wheel metadata {installed!r} differs from cdskit {cdskit.__version__!r}"
    )

native = Path(_trim.__file__).resolve()
if not native.is_relative_to(package) or not isinstance(
    _trim.__spec__.loader, ExtensionFileLoader
):
    raise RuntimeError(f"Expected the native cdskit._trim extension, found {native}")
# Rows A-C and ATG. Each column reports gaps, distinct states and repeated states.
if _trim.profile(b"A-CATG", 3, "-", 1) != [(0, 1, 1), (1, 1, 0), (0, 2, 0)]:
    raise RuntimeError("Installed cdskit._trim returned an unexpected column profile.")

helper = coordinates.r_functions_path().resolve()
if (
    not helper.is_relative_to(package)
    or helper.name != "coordinates.R"
    or not helper.is_file()
    or not helper.read_text(encoding="utf-8").strip()
):
    raise RuntimeError(f"Expected a nonempty packaged coordinates.R, found {helper}")

print(installed)
"""


def main() -> None:
    wheels = list(Path(sys.argv[1]).resolve().glob("cdskit-*.whl"))
    if len(wheels) != 1:
        raise ValueError(
            f"Expected exactly one fresh cdskit wheel, found {len(wheels)}."
        )
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required for the clean wheel smoke check.")
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/example_plot.fasta"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "PYTHONHOME"}
    }
    with tempfile.TemporaryDirectory(prefix="cdskit-wheel-") as temporary:
        root = Path(temporary)
        environment = root / "venv"
        bindir = environment / ("Scripts" if os.name == "nt" else "bin")
        python = str(bindir / ("python.exe" if os.name == "nt" else "python"))
        cli = str(bindir / ("cdskit.exe" if os.name == "nt" else "cdskit"))

        def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            return subprocess.run(
                command, cwd=root, env=env, check=True, text=True, **kwargs
            )

        run([uv, "venv", str(environment), "--python", sys.executable])
        run([uv, "pip", "install", "--python", python, str(wheels[0])])
        installed = run(
            [python, "-I", "-c", _CHECK_INSTALL], stdout=subprocess.PIPE
        ).stdout.strip()
        reported = run([cli, "--version"], stdout=subprocess.PIPE).stdout
        if reported.splitlines() != [f"cdskit version {installed}"]:
            raise RuntimeError(
                f"Installed CLI reported {reported!r} for wheel version {installed!r}."
            )
        print(reported, end="")
        trimmed = run(
            [cli, "trim", "--seq_type", "aa", "--mode", "gappy", "--gaps", "0.5"],
            input=">a\nA-C\n>b\nATG\n",
            stdout=subprocess.PIPE,
        )
        if trimmed.stdout.splitlines() != [">a", "AC", ">b", "AG"]:
            raise RuntimeError(f"Unexpected installed trim output: {trimmed.stdout!r}")
        padded = run([cli, "pad"], input=">wheel-smoke\nATGA\n", capture_output=True)
        if padded.stdout.splitlines() != [">wheel-smoke", "ATGANN"]:
            raise RuntimeError("Installed CLI returned unexpected padding output.")
        stats = run(
            [cli, "stats", "--mode", "alignment", "--seq_type", "dna"],
            input=">a\nAAN\n>b\nACN\n>c\nGCN\n>d\nGCN\n",
            capture_output=True,
        )
        summary = list(csv.DictReader(StringIO(stats.stdout), delimiter="\t"))
        if len(summary) != 1 or any(
            summary[0].get(key) != value
            for key, value in {
                "No_of_taxa": "4",
                "Alignment_length": "3",
                "Missing_percent": "33.333",
                "No_variable_sites": "2",
                "Parsimony_informative_sites": "1",
                "GC_content": "0.625",
            }.items()
        ):
            raise RuntimeError(
                "Installed CLI returned unexpected alignment statistics."
            )
        pairs = root / "pairs.tsv"
        sequence = "GCTGCCGGTTTTATGACG" * 20
        pairs.write_text(
            "pair_id\tsequence_1\tsequence_2\n"
            f"same\t{sequence}\t{sequence}\n"
            f"internal\t{sequence}TARGCT\t{sequence}AAAGCT\n"
            "missing\tNNN\tNNN\n",
            encoding="utf-8",
        )
        dnds = run([cli, "dnds", "--pairs_file", str(pairs)], capture_output=True)
        distances = list(csv.DictReader(StringIO(dnds.stdout), delimiter="\t"))
        if (
            len(distances) != 3
            or distances[0]["pair_id"] != "same"
            or distances[0]["dS"] != "0.0"
            or distances[0]["dN"] != "0.0"
            or distances[0]["method"] != "YN00_weighting0_F3x4"
            or distances[0]["schema_version"] != "2"
            or distances[1]["status"] != "internal_stop"
            or distances[1]["dS"] != ""
            or distances[2]["status"] != "no_aligned_sense_codons"
            or distances[2]["dS"] != ""
        ):
            raise RuntimeError("Installed CLI returned unexpected dN/dS output.")
        plot = root / "smoke.svg"
        run(
            [
                cli,
                "plot",
                "--seq_file",
                str(fixture),
                "--out_file",
                str(plot),
                "--format",
                "svg",
            ]
        )
        if "<svg" not in plot.read_text(encoding="utf-8"):
            raise RuntimeError("Installed CLI did not create an SVG plot.")
        run([uv, "pip", "check", "--python", python])
    print(
        "Fresh installed-wheel import, version, native trimming, R helper, CLI, "
        "padding, alignment statistics, dN/dS and SVG checks passed."
    )


if __name__ == "__main__":
    main()
