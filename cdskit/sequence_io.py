"""Open plain or compressed annotation text."""

import bz2
import gzip
from pathlib import Path


def open_text(path, mode="rt", errors="strict", *, newline=None, encoding="utf-8"):
    path = Path(path)
    suffix = path.suffix.lower()
    if mode.startswith("r"):
        with path.open("rb") as probe:
            magic = probe.read(3)
        if magic.startswith(b"\x1f\x8b"):
            suffix = ".gz"
        elif magic == b"BZh":
            suffix = ".bz2"
    opener = gzip.open if suffix == ".gz" else bz2.open if suffix == ".bz2" else open
    if opener is gzip.open and mode.startswith("w"):
        return gzip.open(
            path,
            mode,
            compresslevel=1,
            encoding=encoding,
            errors=errors,
            newline=newline,
        )
    return opener(path, mode, encoding=encoding, errors=errors, newline=newline)
