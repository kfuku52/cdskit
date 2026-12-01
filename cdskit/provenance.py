"""Incremental hashes of the established JSON row-list representation."""

import hashlib
import json
from os import PathLike


def json_rows_digest(rows, *, sort_keys=False):
    digest = hashlib.sha256()
    digest.update(b"[")
    separator = b""
    for row in rows:
        digest.update(separator)
        digest.update(json.dumps(row, ensure_ascii=True, sort_keys=sort_keys).encode())
        separator = b", "
    digest.update(b"]")
    return digest.hexdigest()


def file_digest(path: str | PathLike[str]) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
