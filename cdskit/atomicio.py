"""Typed, transactional output helpers shared by cdskit commands."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from itertools import combinations, islice
from pathlib import Path
from typing import Any, TextIO, TypeAlias


Pathish: TypeAlias = str | os.PathLike[str]
_ACTIVE_STAGED_PATHS: set[str] = set()


def normalized_path(path: Pathish) -> str:
    """Return a normalized absolute path suitable for collision checks."""

    # Match open()/Path exactly: a quoted '~' is a literal directory, and '..'
    # must be resolved after preceding symlinks, not collapsed by abspath first.
    return os.path.normcase(os.path.realpath(os.fspath(path)))


def _same_path(first: str, second: str) -> bool:
    if first == second:
        return True
    try:
        # Also catches hard links and case aliases on case-insensitive volumes.
        return os.path.samefile(first, second)
    except OSError:
        return False


def _contains_path(parent: str, child: str) -> bool:
    return any(_same_path(parent, str(ancestor)) for ancestor in Path(child).parents)


def validate_distinct_paths(
    inputs: Iterable[Pathish | None] = (),
    outputs: Iterable[Pathish | None] = (),
) -> None:
    """Reject input/output and output/output path collisions before writing."""

    input_paths = [
        path for path in inputs if path is not None and str(path) not in ("", "-")
    ]
    output_paths = [
        path for path in outputs if path is not None and str(path) not in ("", "-")
    ]
    normalized_inputs = {normalized_path(path): str(path) for path in input_paths}
    seen_outputs: dict[str, str] = {}
    for path in output_paths:
        normalized = normalized_path(path)
        if any(
            _same_path(normalized, source)
            or _contains_path(normalized, source)
            or (Path(source).is_dir() and _contains_path(source, normalized))
            for source in normalized_inputs
        ):
            raise ValueError(f"Input and output paths should be different: {path}.")
        for previous, previous_path in seen_outputs.items():
            if (
                _same_path(normalized, previous)
                or _contains_path(normalized, previous)
                or _contains_path(previous, normalized)
            ):
                raise ValueError(
                    "Output paths should be different and must not contain one "
                    f"another: {previous_path} and {path}."
                )
        seen_outputs[normalized] = str(path)


def validate_output_paths(paths: Iterable[Pathish]) -> None:
    """Reject directories and special files before creating any output."""

    for path in paths:
        destination = Path(path)
        if destination.exists():
            if not stat.S_ISREG(destination.stat().st_mode):
                raise ValueError(f"Output path must be a regular file: {path}.")
        elif not destination.is_symlink():
            # A dangling symlink may be replaced, but other non-regular entries
            # and invalid parent components must never be moved to a backup.
            try:
                mode = destination.lstat().st_mode
            except FileNotFoundError:
                mode = None
            if mode is not None and not stat.S_ISREG(mode):
                raise ValueError(f"Output path must be a regular file: {path}.")
        for parent in destination.parents:
            if parent.exists():
                if not parent.is_dir():
                    raise ValueError(f"Output parent must be a directory: {parent}.")
                break


def _preserve_output_mode(temporary: Path, destination: Path) -> None:
    """Keep existing POSIX permissions; new outputs retain private mkstemp mode.

    Ownership and ACLs are not copied. A replaced symlink uses its target's mode,
    without changing the target. Dangling symlinks are treated as new outputs.
    """
    if os.name != "nt" and destination.exists():
        temporary.chmod(stat.S_IMODE(destination.stat().st_mode))


def _discard_temporary(path: Path, error: BaseException) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        error.add_note(f"Could not remove temporary file {path}: {exc}")


def _temporary_prefix(destination: Path) -> str:
    return f".{destination.name}."


def _prepare_destination(destination: Path) -> Path:
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    # Bind staging, publication and rollback to the same directory before yielding.
    # Resolve symlinks before '..', but replace a final symlink itself.
    return parent.resolve(strict=True) / destination.name


def _temporary_path(destination: Path, suffix: str) -> Path:
    fd, name = tempfile.mkstemp(
        prefix=_temporary_prefix(destination),
        suffix=suffix,
        dir=str(destination.parent),
    )
    temporary = Path(name)
    try:
        os.close(fd)
    except BaseException as error:
        _discard_temporary(temporary, error)
        raise
    return temporary


def _validate_staged_names(
    destinations: list[Path], temporary_paths: list[Path]
) -> None:
    # Missing destinations cannot be compared with samefile. Keep the random
    # tail of a staged file and look it up under the other name and parent so
    # the filesystem decides which spellings are equivalent.
    staged = zip(destinations, temporary_paths, strict=True)
    for (first, temporary), (second, _) in combinations(staged, 2):
        tail = temporary.name.removeprefix(_temporary_prefix(first))
        alternate = second.with_name(_temporary_prefix(second) + tail)
        if _same_path(str(alternate), str(temporary)):
            raise ValueError(f"Output paths should be different: {first} and {second}.")


@contextmanager
def atomic_output_path(path: Pathish) -> Iterator[str]:
    """Yield a same-directory temporary path and atomically replace *path*."""

    destination = Path(path)
    validate_output_paths([destination])
    destination = _prepare_destination(destination)
    if os.path.normcase(destination) in _ACTIVE_STAGED_PATHS:
        yield str(destination)
        return
    suffix = destination.suffix if destination.suffix.lower() in (".gz", ".bz2") else ""
    temporary = _temporary_path(destination, f".tmp{suffix}")
    try:
        yield str(temporary)
        # Windows rejects fsync on a read-only descriptor, so reopen read/write.
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        validate_output_paths([destination])
        _preserve_output_mode(temporary, destination)
        os.replace(temporary, destination)
    except BaseException as error:
        _discard_temporary(temporary, error)
        raise


@contextmanager
def atomic_output_paths(
    paths: Iterable[Pathish], *, skip_indices: set[int] | None = None
) -> Iterator[list[str]]:
    """Commit outputs together, excluding indices marked while staging."""

    destinations = [Path(path) for path in paths]
    validate_distinct_paths(outputs=destinations)
    validate_output_paths(destinations)
    temporary_paths: list[Path] = []
    backup_paths: list[Path | None] = []
    try:
        for index, path in enumerate(destinations):
            destination = _prepare_destination(path)
            destinations[index] = destination
            temporary_paths.append(
                _temporary_path(destination, f".tmp{destination.suffix}")
            )
        _validate_staged_names(destinations, temporary_paths)
        normalized_temporary_paths = {
            os.path.normcase(path) for path in temporary_paths
        }
        _ACTIVE_STAGED_PATHS.update(normalized_temporary_paths)
        try:
            yield [str(path) for path in temporary_paths]
        finally:
            _ACTIVE_STAGED_PATHS.difference_update(normalized_temporary_paths)
        # Writers can discover a skipped item only after reading its input.
        # Remove it before any backup or publication, keeping rollback aligned.
        if skip_indices:
            for index in sorted(skip_indices, reverse=True):
                if not 0 <= index < len(temporary_paths):
                    raise ValueError(f"Invalid skipped output index: {index}")
                temporary_paths[index].unlink()
                del temporary_paths[index], destinations[index]
        for temporary_path in temporary_paths:
            with temporary_path.open("rb+") as handle:
                os.fsync(handle.fileno())

        new_outputs: dict[Path, os.stat_result] = {}
        try:
            validate_output_paths(destinations)
            for temporary_path, destination in zip(
                temporary_paths, destinations, strict=True
            ):
                _preserve_output_mode(temporary_path, destination)
            for destination in destinations:
                if destination.exists() or destination.is_symlink():
                    new_backup = _temporary_path(destination, ".bak")
                    new_backup.unlink()
                    # Record recovery state before a rename: interruption may
                    # arrive after the OS moved the file but before returning.
                    backup_paths.append(new_backup)
                    os.replace(destination, new_backup)
                else:
                    backup_paths.append(None)

            for temporary_path, destination, backup_path in zip(
                temporary_paths,
                destinations,
                backup_paths,
                strict=True,
            ):
                if backup_path is None:
                    # A failed or interrupted replace may leave another writer's
                    # file at the destination. Only undo our own installation.
                    new_outputs[destination] = temporary_path.lstat()
                os.replace(temporary_path, destination)
        except BaseException as commit_error:
            # KeyboardInterrupt/SystemExit must roll back just like I/O errors.
            rollback_errors: list[str] = []
            for index, destination in enumerate(destinations):
                backup_path = backup_paths[index] if index < len(backup_paths) else None
                try:
                    if backup_path is not None and (
                        backup_path.exists() or backup_path.is_symlink()
                    ):
                        os.replace(backup_path, destination)
                    elif destination in new_outputs:
                        with suppress(FileNotFoundError):
                            if os.path.samestat(
                                destination.lstat(), new_outputs[destination]
                            ):
                                destination.unlink()
                except OSError as rollback_error:
                    rollback_errors.append(str(rollback_error))
            if rollback_errors:
                retained = [
                    str(backup_path)
                    for backup_path in backup_paths
                    if backup_path is not None
                    and (backup_path.exists() or backup_path.is_symlink())
                ]
                raise RuntimeError(
                    "Failed to roll back an atomic multi-output update. "
                    "Recovery backups were retained at {}. Errors: {}".format(
                        retained,
                        rollback_errors,
                    )
                ) from commit_error
            raise
    except BaseException as error:
        for temporary_path in temporary_paths:
            _discard_temporary(temporary_path, error)
        raise
    for backup_path in backup_paths:
        if backup_path is not None:
            try:
                backup_path.unlink(missing_ok=True)
            except OSError as exc:
                warnings.warn(
                    "Committed outputs, but could not remove recovery "
                    f"backup {backup_path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )


@contextmanager
def atomic_text_writer(
    path: Pathish,
    encoding: str = "utf-8",
    newline: str | None = None,
    *,
    text_opener: Callable[..., TextIO] = open,
) -> Iterator[Any]:
    """Open a text destination transactionally, retaining compression suffixes."""

    with atomic_output_path(path) as temporary:
        with text_opener(temporary, "wt", encoding=encoding, newline=newline) as handle:
            yield handle


def atomic_write_json(
    path: Pathish,
    payload: Mapping[str, Any] | list[Any],
    **kwargs: Any,
) -> None:
    """Write standards-compliant JSON transactionally."""

    kwargs.setdefault("ensure_ascii", False)
    kwargs.setdefault("allow_nan", False)
    with atomic_text_writer(path, encoding="utf-8") as handle:
        json.dump(payload, handle, **kwargs)
        handle.write("\n")


def atomic_write_json_array(
    path: Pathish,
    metadata: Mapping[str, Any],
    key: str,
    rows: Iterable[Any],
    *,
    batch_size: int = 1,
) -> None:
    """Append a streamed array to a JSON object with two-space indentation."""
    if batch_size < 1:
        raise ValueError("JSON array batch size must be positive.")
    if key in metadata:
        raise ValueError("Streamed JSON array key must be separate from metadata.")
    encoder = json.JSONEncoder(indent=2, ensure_ascii=False, allow_nan=False)
    header, tail = encoder.encode({**metadata, key: []}).rsplit("[]", 1)
    with atomic_text_writer(path) as handle:
        handle.write(header + "[")
        separator = "\n    "
        has_rows = False
        iterator = iter(rows)
        while batch := list(islice(iterator, batch_size)):
            handle.write(separator)
            if batch_size == 1:
                parts = encoder.iterencode(batch[0])
                while tokens := list(islice(parts, 2048)):
                    # Newlines inside JSON strings have already been escaped.
                    handle.write("".join(tokens).replace("\n", "\n    "))
            else:
                # The encoder wraps the group in brackets and indents its
                # rows by two spaces. Remove the wrapper and nest the rows.
                encoded = encoder.encode(batch)
                handle.write(encoded[4:-2].replace("\n", "\n  "))
            separator = ",\n    "
            has_rows = True
        if has_rows:
            handle.write("\n  ")
        handle.write("]" + tail + "\n")
