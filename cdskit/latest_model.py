#!/usr/bin/env python3
"""Select the newest published CDSKIT localization checkpoint once per cache."""

import argparse
from collections.abc import Mapping
from filelock import FileLock
import json
import re
import urllib.request
from pathlib import Path, PureWindowsPath

from cdskit import _strict_json
from cdskit.atomicio import (
    atomic_output_paths,
    atomic_write_json,
    validate_distinct_paths,
)
from cdskit.localize_runtime import offline_requested
from cdskit.provenance import file_digest

RELEASES_URL = "https://api.github.com/repos/kfuku52/cdskit/releases"
DOWNLOAD_PREFIX = "https://github.com/kfuku52/cdskit/releases/download/"


def open_url(url):
    return urllib.request.urlopen(
        urllib.request.Request(
            url,
            headers={"User-Agent": "cdskit", "Accept": "application/vnd.github+json"},
        ),
        timeout=120,
    )


def _asset_metadata(asset):
    """Optional explicit selector evidence stored in the GitHub asset label."""
    try:
        value = json.loads(asset.get("label") or "{}")
    except (ValueError, TypeError):
        return {}
    if not isinstance(value, dict):
        return {}
    return {
        key: value[key]
        for key in ("model_family", "feature_schema")
        if isinstance(value.get(key), str) and value[key]
    }


def _matches_selection(spec, model_family, feature_schema):
    return all(
        expected is None or spec.get(key) == expected
        for key, expected in (
            ("model_family", model_family),
            ("feature_schema", feature_schema),
        )
    )


def latest_model(
    *,
    family="localize",
    schema=None,
    model_family=None,
    feature_schema=None,
    opener=None,
):
    if family != "localize" or schema not in {None, "checkpoint"}:
        raise ValueError("Unsupported latest model family/schema")
    releases = []
    page = 1
    while True:
        with (opener or open_url)(
            f"{RELEASES_URL}?per_page=100&page={page}"
        ) as response:
            batch = json.load(response)
        releases.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    candidates = []
    for release in releases:
        if (
            release["draft"]
            or release["prerelease"]
            or not release["tag_name"].startswith("localize-")
        ):
            continue
        assets = [
            a
            for a in release["assets"]
            if re.fullmatch(r"cdskit-localize-[\w.-]+\.pt", a["name"])
            and _matches_selection(_asset_metadata(a), model_family, feature_schema)
        ]
        if len(assets) != 1:
            continue
        candidates.append((release["published_at"], release, assets[0]))
    if not candidates:
        raise ValueError("No published CDSKIT localization checkpoint found")
    _, release, asset = max(candidates, key=lambda item: item[0])
    digest = asset.get("digest") or ""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Latest CDSKIT model has no SHA-256 release digest")
    if not asset["browser_download_url"].startswith(DOWNLOAD_PREFIX):
        raise ValueError("Unexpected CDSKIT model download URL")
    return {
        "release": release["tag_name"],
        "published_at": release["published_at"],
        "filename": asset["name"],
        "url": asset["browser_download_url"],
        "sha256": digest[7:],
        **_asset_metadata(asset),
    }


def verify(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"CDSKIT model checksum mismatch: {path}")


def _cache_component(name):
    return (
        isinstance(name, str)
        and bool(name)
        and name not in {".", ".."}
        and PureWindowsPath(name).name == name
        and Path(name).name == name
    )


def _read_selection(manifest):
    try:
        return _strict_json.loads(manifest.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {manifest}: {exc}") from exc


def _validate_fields(spec, source, *, require_url):
    name = spec.get("filename")
    if not _cache_component(name) or not name.strip() or "\0" in name:
        raise ValueError(f"Invalid CDSKIT model filename in {source}")
    digest = spec.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{source}: sha256 must be 64 lowercase hexadecimal digits")
    if require_url:
        url = spec.get("url")
        if not isinstance(url, str) or not url.strip() or "\0" in url:
            raise ValueError(f"{source}: url must be a nonempty string")


def _selection_spec(spec, *, manifest=None):
    source = manifest if manifest is not None else "CDSKIT model selector result"
    if not isinstance(spec, Mapping):
        raise ValueError(f"{source}: expected a JSON object")
    if manifest is None:
        # Validate and publish the same detached JSON snapshot.
        spec = dict(spec)
        try:
            spec = _strict_json.loads(json.dumps(spec, allow_nan=False))
        except (TypeError, ValueError, RecursionError) as exc:
            # Prefer a field-specific error for e.g. a bytes digest.
            _validate_fields(spec, source, require_url=True)
            raise ValueError(f"Invalid JSON in {source}: {exc}") from exc
    _validate_fields(spec, source, require_url=manifest is None)
    return spec


def resolve(
    cache_dir,
    allow_download=True,
    *,
    namespace="latest",
    selector=None,
    opener=None,
    model_family=None,
    feature_schema=None,
):
    if not _cache_component(namespace):
        raise ValueError("Model selection namespace must be one directory name")
    cache = Path(cache_dir).resolve() / namespace
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "selection.json"
    lock = cache / "selection.lock"
    with FileLock(str(lock)):
        # A dangling selection link must also block reselection.
        cached = manifest.exists() or manifest.is_symlink()
        if cached:
            spec = _read_selection(manifest)
        else:
            if not allow_download or offline_requested():
                raise FileNotFoundError(
                    "No selected CDSKIT model in cache and model download is disabled"
                )
            spec = (
                selector()
                if selector is not None
                else latest_model(
                    model_family=model_family,
                    feature_schema=feature_schema,
                    opener=opener,
                )
            )
        spec = _selection_spec(spec, manifest=manifest if cached else None)
        if not _matches_selection(spec, model_family, feature_schema):
            if cached:
                raise ValueError(
                    "Frozen model selection does not match the requested family/schema; use a separate namespace"
                )
            raise ValueError(
                "Selected checkpoint lacks the requested family/schema evidence"
            )
        path = cache / spec["filename"]
        validate_distinct_paths(inputs=[manifest, lock], outputs=[path])
        if cached:
            verify(path, spec["sha256"])
            return path
        with atomic_output_paths([path, manifest]) as (checkpoint, selection):
            with (
                (opener or open_url)(spec["url"]) as response,
                open(checkpoint, "wb") as stream,
            ):
                total = 0
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    total += len(chunk)
                    if total > 2 * 1024**3:
                        raise ValueError("CDSKIT checkpoint exceeds 2 GiB")
                    stream.write(chunk)
            verify(Path(checkpoint), spec["sha256"])
            atomic_write_json(selection, spec, indent=2, ensure_ascii=True)
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--model-download", choices=("yes", "no"), default="yes")
    args = parser.parse_args()
    print(resolve(args.cache_dir, args.model_download == "yes"))


if __name__ == "__main__":
    main()
