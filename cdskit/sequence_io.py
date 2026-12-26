"""Open plain or compressed sequence and annotation text."""

import bz2
import gzip
import io
import zlib
from pathlib import Path


class _CompressedReader(io.RawIOBase):
    """Report decompression errors at the input boundary, before parsing."""

    def __init__(self, path, suffix):
        self.name = str(path)
        self._file = gzip.GzipFile(path, "rb") if suffix == ".gz" else path.open("rb")
        self._decoder = bz2.BZ2Decompressor() if suffix == ".bz2" else None
        self._position = 0

    def close(self):
        self._file.close()
        super().close()

    def readable(self):
        return True

    def fileno(self):
        return self._file.fileno()

    def seekable(self):
        return self._file.seekable()

    def seek(self, offset, whence=io.SEEK_SET):
        if self._decoder is None:
            return self._file.seek(offset, whence)
        # As with BZ2File, seek by replaying the stream from a known position.
        if whence == io.SEEK_END:
            while self.read(io.DEFAULT_BUFFER_SIZE):
                pass
        if whence in (io.SEEK_CUR, io.SEEK_END):
            offset += self._position
        elif whence != io.SEEK_SET:
            raise ValueError("Invalid seek origin")
        if offset < self._position:
            self._file.seek(0)
            self._decoder = bz2.BZ2Decompressor()
            self._position = 0
        while self._position < offset:
            if not self.read(min(io.DEFAULT_BUFFER_SIZE, offset - self._position)):
                break
        return self._position

    def readinto(self, buffer):
        if self._decoder is None:
            try:
                return self._file.readinto(buffer)
            except EOFError as exc:
                raise EOFError(f"Truncated gzip input {self.name}: {exc}") from exc
            except (gzip.BadGzipFile, zlib.error) as exc:
                raise type(exc)(f"Invalid gzip input {self.name}: {exc}") from exc

        # BZ2File silently discards a corrupt member after a valid one as
        # trailing junk. Require each member to finish before reporting EOF.
        while buffer:
            data = b""
            if self._decoder.eof:
                data = self._decoder.unused_data or self._file.read(
                    io.DEFAULT_BUFFER_SIZE
                )
                if not data:
                    return 0
                self._decoder = bz2.BZ2Decompressor()
            elif self._decoder.needs_input:
                data = self._file.read(io.DEFAULT_BUFFER_SIZE)
                if not data:
                    raise EOFError(f"Truncated bzip2 input {self.name}")
            try:
                chunk = self._decoder.decompress(data, max_length=len(buffer))
            except OSError as exc:
                raise OSError(f"Invalid bzip2 input {self.name}: {exc}") from exc
            if chunk:
                buffer[: len(chunk)] = chunk
                self._position += len(chunk)
                return len(chunk)
        return 0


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
        if suffix == ".gz" and not magic:
            # gzip accepts zero bytes as EOF, even though there is no member.
            raise gzip.BadGzipFile(f"Empty gzip input {path}")
        if mode == "rt" and suffix in (".gz", ".bz2"):
            return io.TextIOWrapper(
                io.BufferedReader(_CompressedReader(path, suffix)),
                encoding=encoding,
                errors=errors,
                newline=newline,
            )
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
