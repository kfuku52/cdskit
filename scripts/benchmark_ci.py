#!/usr/bin/env python3
"""Compare with the last retained successful benchmark and write a CI summary."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlencode


# The weekly job has ten minutes including setup and benchmarking. Bound even
# manual-run bursts to two run pages and at most twelve two-page artifact lists.
_PAGE_SIZE = 100
_MAX_CANDIDATES = 12


def _items(endpoint: str, key: str, **filters: str):
    for page in (1, 2):
        query = urlencode({**filters, "per_page": _PAGE_SIZE, "page": page})
        data = json.loads(
            subprocess.check_output(["gh", "api", f"{endpoint}?{query}"], text=True)
        )
        items = data[key]
        yield from items
        if len(items) < _PAGE_SIZE or data.get("total_count") == page * _PAGE_SIZE:
            break


def _find_baseline(repository: str) -> tuple[int, str] | None:
    branch = os.environ["GITHUB_REF_NAME"]
    current = os.environ.get("GITHUB_RUN_ID")
    actions = f"repos/{repository}/actions"
    runs = _items(
        f"{actions}/workflows/benchmark.yml/runs",
        "workflow_runs",
        branch=branch,
        status="success",
    )
    # A run can finish or be rerun long after creation. Its last update is
    # an upper bound on the upload time for benchmark.yml's 30-day retention.
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=30)
    candidates = []
    for run in runs:
        if (
            run["head_branch"] != branch
            or str(run["id"]) == current
            or run.get("status", "completed") != "completed"
            or run.get("conclusion", "success") != "success"
        ):
            continue
        stamp = run.get("updated_at")
        updated = datetime.fromisoformat(stamp) if stamp else now
        if updated >= cutoff:
            candidates.append((updated, run["id"]))

    candidates.sort(key=lambda item: item[0], reverse=True)
    newest = None
    match = None
    for updated, run_id in candidates[:_MAX_CANDIDATES]:
        # Stop once no remaining run can have a newer artifact.
        if newest is not None and updated <= newest:
            break
        for artifact in _items(f"{actions}/runs/{run_id}/artifacts", "artifacts"):
            if artifact["expired"] or not artifact["name"].startswith("cpu-hotpaths-"):
                continue
            stamp = artifact.get("created_at")
            uploaded = datetime.fromisoformat(stamp) if stamp else updated
            if newest is None or uploaded > newest:
                newest = uploaded
                match = run_id, artifact["name"]
    return match


def main() -> None:
    repository = os.environ["GITHUB_REPOSITORY"]
    match = _find_baseline(repository)
    with tempfile.TemporaryDirectory(prefix="cdskit-baseline-") as temporary:
        baseline = None
        if match is not None:
            run_id, name = match
            subprocess.run(
                [
                    "gh",
                    "run",
                    "download",
                    str(run_id),
                    "--repo",
                    repository,
                    "--name",
                    name,
                    "--dir",
                    temporary,
                ],
                check=True,
            )
            baseline = Path(temporary) / "benchmark.json"
            if not baseline.is_file():
                raise RuntimeError("Benchmark artifact is missing benchmark.json.")
        command = [
            sys.executable,
            "-m",
            "cdskit.benchmark_hotpaths",
            "--full",
            "--repeats",
            "5",
        ]
        if baseline is not None:
            command.extend(["--baseline", str(baseline)])
        with open("benchmark.json", "w", encoding="utf-8") as output:
            subprocess.run(command, stdout=output, check=True)
    report = json.loads(Path("benchmark.json").read_text())
    comparison = report.get("comparison", {"status": "no_baseline", "workloads": {}})
    if comparison["status"] == "review":
        print(
            "::warning::Benchmark output changed or median runtime increased by more than 30%; inspect the benchmark summary."
        )
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write("Benchmark comparison: **" + comparison["status"] + "**\n\n")
        if comparison.get("reason"):
            summary.write(comparison["reason"] + "\n\n")
        summary.write(
            "| Workload | Median seconds | Current / previous | Status |\n|---|---:|---:|---|\n"
        )
        for name in sorted(
            report["benchmarks"].keys() | comparison["workloads"].keys()
        ):
            result = report["benchmarks"].get(name)
            delta = comparison["workloads"].get(name, {})
            ratio = delta.get("time_ratio")
            ratio_text = "—" if ratio is None else f"{ratio:.2f}"
            median_text = (
                f"{result['median_seconds']:.6f}" if result is not None else "—"
            )
            summary.write(
                f"| {name} | {median_text} | {ratio_text} | {delta.get('status', 'not compared')} |\n"
            )
        summary.write(
            f"\nProcess peak RSS: {report['process_peak_rss_bytes']} bytes. Full environment and output fingerprints are in the artifact.\n"
        )


if __name__ == "__main__":
    main()
