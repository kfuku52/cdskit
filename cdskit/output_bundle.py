"""Publish a multi-file dataset only after all of its files are complete."""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def new_directory(destination):
    if not destination or str(destination) == "-":
        raise ValueError("A new output directory path is required.")
    destination = Path(destination)
    if os.path.lexists(destination):
        raise ValueError(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Anchor both paths before yielding. tempfile can collapse '..' before
    # following symlinks, so resolve the parent but leave the leaf for lexists.
    parent = destination.parent.resolve(strict=True)
    target = parent / destination.name
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        yield stage
        if os.path.lexists(target):
            raise ValueError(f"Output directory already exists: {destination}")
        stage.rename(target)
