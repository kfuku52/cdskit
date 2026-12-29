"""Open plain or compressed sequence and annotation text."""

import bz2
import gzip
import io
import zlib
from pathlib import Path


class _Reader(io.RawIOBase):
    """Own the input file, including when gzip does not close its fileobj."""

    def __init__(self, source):
        self._file = source
        self.name = source.name

    def close(self):
        self._file.close()
        super().close()

    def readable(self):
        return True

    def fileno(self):
        return self._file.fileno()

    def seekable(self):
        return self._file.seekable()

    def readinto(self, buffer):
        if not buffer:
            return 0
        chunk = self.read1(len(buffer))
        buffer[: len(chunk)] = chunk
        return len(chunk)

    def read1(self, size):
        return self._file.read1(size)


class _PipeReader(_Reader):
    """Complete a split signature if needed, then replay the probe once."""

    def __init__(self, source, magic):
        super().__init__(source)
        self._eof = not magic
        self.prefix = b""
        while not self._eof and magic in (b"\x1f", b"B", b"BZ"):
            magic += self.read1(3 - len(magic))
        self.prefix = magic

    def read1(self, size):
        if self.prefix:
            chunk, self.prefix = self.prefix[:size], self.prefix[size:]
            return chunk
        if self._eof:
            return b""
        data = super().read1(size)
        self._eof = not data
        return data


class _GzipReader(_Reader):
    """Include the input path in gzip read and seek failures."""

    def __init__(self, source):
        super().__init__(source)
        self._gzip = gzip.GzipFile(fileobj=source, mode="rb")

    def close(self):
        try:
            if hasattr(self, "_gzip"):
                self._gzip.close()
        finally:
            super().close()

    def _gzip_call(self, method, *args):
        try:
            return method(*args)
        except EOFError as exc:
            raise EOFError(f"Truncated gzip input {self.name}: {exc}") from exc
        except (gzip.BadGzipFile, zlib.error) as exc:
            raise type(exc)(f"Invalid gzip input {self.name}: {exc}") from exc

    def seek(self, offset, whence=io.SEEK_SET):
        return self._gzip_call(self._gzip.seek, offset, whence)

    def read1(self, size):
        # readinto1() can buffer more than read1() on Python 3.14.
        return self._gzip_call(self._gzip.read1, size)


class _MemberReader(_Reader):
    """Decode bzip2 streams, gzip pipes and gzip tables one member at a time."""

    def __init__(self, source, suffix):
        super().__init__(source)
        self._gzip = suffix == ".gz"
        self._codec = "gzip" if self._gzip else "bzip2"
        self._decoder = self._new_decoder()
        self._pending = None
        self._position = 0

    def _new_decoder(self):
        if self._gzip:
            # zlib checks reserved flags and FHCRC on every member. GzipFile
            # can skip these checks and block on a pipe with a buffered member.
            return zlib.decompressobj(16 + zlib.MAX_WBITS)
        # BZ2File silently ignores a corrupt member after a valid one.
        return bz2.BZ2Decompressor()

    def seek(self, offset, whence=io.SEEK_SET):
        if not self.seekable():
            raise io.UnsupportedOperation("not seekable")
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
            self._decoder = self._new_decoder()
            self._pending = None
            self._position = 0
        while self._position < offset:
            if not self.read(min(io.DEFAULT_BUFFER_SIZE, offset - self._position)):
                break
        return self._position

    def _next_input(self, full):
        # None requests more bytes. b"" drains output still held by the decoder.
        if self._decoder.eof:
            return self._decoder.unused_data or None
        if self._gzip:
            return self._decoder.unconsumed_tail or (b"" if full else None)
        return None if self._decoder.needs_input else b""

    def read1(self, size):
        while True:
            data = self._pending
            if data is None:
                data = self._file.read1(io.DEFAULT_BUFFER_SIZE)
                if not data:
                    if self._decoder.eof:
                        return b""
                    raise EOFError(f"Truncated {self._codec} input {self.name}")
            if self._decoder.eof:
                if self._gzip:
                    # gzip permits zero padding between members and at EOF.
                    data = data.lstrip(b"\0")
                    if not data:
                        self._pending = None
                        continue
                self._decoder = self._new_decoder()
            try:
                chunk = self._decoder.decompress(data, size)
            except zlib.error as exc:
                raise gzip.BadGzipFile(
                    f"Invalid gzip input {self.name}: {exc}"
                ) from exc
            except OSError as exc:
                raise OSError(f"Invalid bzip2 input {self.name}: {exc}") from exc
            self._pending = self._next_input(len(chunk) == size)
            if chunk:
                self._position += len(chunk)
                return chunk


class _TextReader(io.TextIOWrapper):
    """Expose the requested mode just as open() does for plain text."""

    def __init__(self, source, mode, **options):
        super().__init__(source, **options)
        self.mode: str = mode


class _GzipSink:
    """Let gzip drain its buffers on close without retrying failed output."""

    def __init__(self, output):
        self.raw = output
        self.closing = False
        self.error: BaseException | None = None

    def fileno(self):
        return self.raw.fileno()

    def _call(self, method, *args):
        if self.error is None:
            try:
                return method(*args)
            except BaseException as exc:
                self.error = exc
        if not self.closing:
            raise self.error

    def write(self, data):
        written = self._call(self.raw.write, data)
        # Only discard bytes during cleanup. close() raises the first error.
        return written if self.error is None else len(data)

    def flush(self):
        self._call(self.raw.flush)

    def close(self):
        try:
            self.raw.close()
        finally:
            if self.error is not None:
                error, self.error = self.error, None
                raise error


class _GzipWriter(gzip.GzipFile):
    """Write a reproducible header and own the file supplied to GzipFile."""

    _sink: _GzipSink | None = None

    def __init__(self, sink):
        super().__init__(filename="", mode="wb", fileobj=sink, compresslevel=1, mtime=0)
        # Take ownership only after the anonymous header was written.
        self.name = sink.raw.name
        self._sink = sink

    def close(self):
        sink, self._sink = self._sink, None
        if sink is None:
            return
        # A write error escaping GzipFile.close() can leave buffered data to be
        # flushed after the GzipFile itself has already been finalized.
        sink.closing = True
        try:
            super().close()
        finally:
            sink.close()


def _compression_suffix(path, table, magic=None):
    if magic and magic.startswith(b"\x1f\x8b"):
        return ".gz"
    if not table and magic == b"BZh":
        return ".bz2"
    suffix = path.suffix.lower()
    if suffix == ".gz" and magic == b"":
        # gzip accepts zero bytes as EOF, even though there is no member.
        raise gzip.BadGzipFile(f"Empty gzip input {path}")
    return "" if table and suffix == ".bz2" else suffix


def _input_buffer(path, source, table):
    # read1() won't wait for three bytes on a pipe or prefetch plain text
    # beyond the probe, which would change UTF-8 error positions after seek.
    magic = source.read1(3)
    seekable = source.seekable()
    if seekable:
        source.seek(0)
    else:
        source = _PipeReader(source, magic)
        magic = source.prefix

    suffix = _compression_suffix(path, table, magic)
    if suffix == ".gz" and seekable and not table:
        source = _GzipReader(source)
    elif suffix in (".gz", ".bz2"):
        source = _MemberReader(source, suffix)
    elif seekable:
        return source
    return io.BufferedReader(source)


def open_text(
    path,
    mode="rt",
    errors="strict",
    *,
    newline=None,
    encoding="utf-8",
    table=False,
):
    """Open plain or compressed text, detecting compression on input.

    Tables support only plain text and gzip, with strict gzip member checks.
    A leading BZh or a .bz2 suffix has no special meaning for tables.
    """
    path = Path(path)
    options = dict(encoding=encoding, errors=errors, newline=newline)
    if mode in ("r", "rt"):
        source = path.open("rb")
        try:
            source = _input_buffer(path, source, table)
            return _TextReader(source, mode, **options)
        except BaseException:
            source.close()
            raise

    suffix = _compression_suffix(path, table)
    if suffix == ".gz" and mode == "wt":
        output: _GzipSink | _GzipWriter = _GzipSink(path.open("wb"))
        try:
            output = _GzipWriter(output)
            return io.TextIOWrapper(output, **options)
        except BaseException:
            output.close()
            raise

    if mode.startswith("r"):
        with path.open("rb") as probe:
            suffix = _compression_suffix(path, table, probe.read(3))
    opener = gzip.open if suffix == ".gz" else bz2.open if suffix == ".bz2" else open
    if opener is gzip.open and mode.startswith("w"):
        return gzip.open(path, mode, compresslevel=1, **options)
    return opener(path, mode, **options)
