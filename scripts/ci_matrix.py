#!/usr/bin/env python3
"""Choose platform coverage from changed paths; scheduled/manual runs cover all."""

from __future__ import annotations

import json
import os
import re
import subprocess


def platform_coverage_required(paths: list[str]) -> bool:
    platform_io = {
        "cdskit/localize_models.py",
        "cdskit/localize_runtime.py",
        "cdskit/localize_pipeline.py",
        "cdskit/localize_pipeline_stages.py",
        "cdskit/localize_pipeline_config.py",
        "cdskit/localize_frozen_evaluation.py",
        "cdskit/localize_model.py",
        "cdskit/localize_pickle.py",
        "cdskit/localize.py",
        "cdskit/localize_learn.py",
        "cdskit/targetp_oof_cache.py",
    }
    for path in paths:
        if path in platform_io:
            return True
        if path.startswith("tests/ml/"):
            continue
        if path in {
            "pyproject.toml",
            "setup.py",
            "uv.lock",
            "MANIFEST.in",
        } or path.startswith((".github/", "scripts/", "tests/")):
            return True
        if path.startswith("cdskit/") and not path.startswith(
            (
                "cdskit/localize",
                "cdskit/targetp_",
                "cdskit/perox_",
                "cdskit/deeploc_",
                "cdskit/esm_embeddings",
            )
        ):
            return True
    return False


def core_matrix(event: str, paths: list[str]) -> list[dict[str, str]]:
    exhaustive = event in {"schedule", "workflow_dispatch"}
    platforms = exhaustive or platform_coverage_required(paths)
    versions = ["3.11", "3.14"]
    if exhaustive or (platforms and event == "push"):
        versions = ["3.11", "3.12", "3.13", "3.14"]
    matrix = [
        {"os": "ubuntu-latest", "python-version": version} for version in versions
    ]
    if platforms:
        matrix.extend(
            {"os": runner, "python-version": version}
            for runner in ("macos-latest", "windows-latest")
            for version in (["3.14"] if event == "pull_request" else ["3.12", "3.14"])
        )
    return matrix


def main() -> None:
    event = os.environ["GITHUB_EVENT_NAME"]
    paths: list[str] = []
    if event not in {"schedule", "workflow_dispatch"}:
        base = os.environ.get("BASE_SHA", "")
        if not re.fullmatch(r"[0-9a-fA-F]{40}", base) or base == "0" * 40:
            paths = ["pyproject.toml"]
        else:
            available = subprocess.run(
                ["git", "cat-file", "-e", base], capture_output=True
            )
            if available.returncode:
                subprocess.run(
                    ["git", "fetch", "--no-tags", "--depth=1", "origin", base],
                    check=True,
                )
            # Treat moves as deletion plus addition so both paths select coverage.
            changed = subprocess.check_output(
                ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD"]
            )
            paths = [
                path.decode(errors="surrogateescape")
                for path in changed.split(b"\0")
                if path
            ]
    matrix = core_matrix(event, paths)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write("core_matrix=" + json.dumps(matrix) + "\n")
    print(
        json.dumps(
            {
                "platform_coverage": any(
                    row["os"] != "ubuntu-latest" for row in matrix
                ),
                "matrix": matrix,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
