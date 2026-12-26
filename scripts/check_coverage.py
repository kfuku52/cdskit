#!/usr/bin/env python3
"""Enforce combined branch/statement coverage floors for critical modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import NoReturn


MODULE_FLOORS = {
    "cdskit/atomicio.py": 90.0,
    "cdskit/command_runtime.py": 85.0,
    "cdskit/localize_models.py": 85.0,
    "cdskit/targetp_training.py": 90.0,
}


# Keep this gate runnable with just the standard library.
def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON key {key!r}")
        data[key] = value
    return data


def _invalid_constant(value: str) -> NoReturn:
    raise ValueError(f"invalid JSON number {value}")


def _parse_percent(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        percent = float(value)
    except (ValueError, OverflowError):
        return None
    return percent if 0 <= percent <= 100 else None


def validate_coverage(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return ["coverage report must be a JSON object"]
    files = payload.get("files")
    if not isinstance(files, dict):
        return ["coverage report must contain a 'files' object"]

    failures: list[str] = []
    for filename, floor in MODULE_FLOORS.items():
        module = files.get(filename)
        if not isinstance(module, dict):
            failures.append(f"{filename}: missing or invalid coverage entry")
            continue
        summary = module.get("summary")
        if not isinstance(summary, dict):
            failures.append(f"{filename}: missing or invalid summary")
            continue
        observed = _parse_percent(summary.get("percent_covered"))
        if observed is None:
            failures.append(
                f"{filename}: missing or invalid percent_covered (expected 0 to 100)"
            )
        elif observed < floor:
            measured = f"{observed:.1f}"
            threshold = f"{floor:.1f}"
            if measured == threshold:
                measured = str(observed)
            failures.append(f"{filename}: {measured}% is below the {threshold}% floor")
    return failures


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    report_path = Path(args[0] if args else "coverage.json")
    try:
        with report_path.open(encoding="utf-8") as handle:
            payload = json.load(
                handle,
                object_pairs_hook=_unique_object,
                parse_constant=_invalid_constant,
            )
    except OSError as exc:
        failures = [str(exc)]
    except (ValueError, RecursionError) as exc:
        failures = [f"{report_path}: invalid JSON: {exc}"]
    else:
        failures = validate_coverage(payload)
    if failures:
        print("Critical coverage checks failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    print("Critical module coverage floors passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
