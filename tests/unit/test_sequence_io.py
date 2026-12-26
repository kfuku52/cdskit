"""Streaming, compression and error handling for sequence text."""

import bz2
import gzip
import io
import zlib
from pathlib import Path

import pytest

from cdskit.atomicio import atomic_output_path
from cdskit.sequence_io import open_text


def test_gzip_text_matches_align_bytes_across_named_and_staged_paths(tmp_path):
    text = ">séquence\nACGT\n"
    # Reference the original align writer, including its text flush on close.
    expected = io.BytesIO()
    with (
        gzip.GzipFile(
            filename="", mode="wb", fileobj=expected, compresslevel=1, mtime=0
        ) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="\n") as stream,
    ):
        stream.write(text)

    named = tmp_path / "first.fa.gz"
    with open_text(named, "wt", newline="\n") as stream:
        stream.write(text)
    data = named.read_bytes()
    assert data[3:8] == bytes(5)  # No filename flag or timestamp.
    assert data == expected.getvalue()
    assert gzip.decompress(data) == text.encode()

    staged = tmp_path / "second.fa.GZ"
    for _ in range(2):
        with atomic_output_path(staged) as temporary:
            with open_text(temporary, "wt", newline="\n") as stream:
                stream.write(text)
        assert staged.read_bytes() == data
    with open_text(staged, newline="") as stream:
        assert stream.read() == text


@pytest.fixture
def raw_output(tmp_path, monkeypatch):
    # Keep a reference so garbage collection cannot hide a missing close.
    with (tmp_path / "output.gz").open("wb") as raw:
        monkeypatch.setattr(Path, "open", lambda path, mode: raw)
        yield raw


def test_gzip_text_stream_and_explicit_close(raw_output):
    path = raw_output.name
    stream = open_text(path, "wt", encoding="ascii", errors="replace", newline="\r\n")
    try:
        assert isinstance(stream, io.TextIOWrapper)
        assert stream.name == path
        assert stream.fileno() == raw_output.fileno()
        assert stream.writable() and not stream.readable()
        assert stream.write("café\n") == 5
        stream.flush()
        assert stream.tell() == 6
        with open(path, "rb") as partial:
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            assert decoder.decompress(partial.read()) == b"caf?\r\n"
        stream.writelines(["next\n", "last"])
    finally:
        stream.close()
    stream.close()
    assert stream.closed and stream.buffer.closed and raw_output.closed
    with gzip.open(path, "rb") as source:
        assert source.read() == b"caf?\r\nnext\r\nlast"


def test_gzip_text_setup_error_closes_output(raw_output):
    with pytest.raises(LookupError):
        open_text(raw_output.name, "wt", encoding="unknown-encoding")
    assert raw_output.closed


@pytest.mark.parametrize("failure", ["header", "close", "trailer"])
def test_gzip_write_error_closes_output(raw_output, monkeypatch, failure):
    errors = []

    def fail_write(data):
        errors.append(OSError("write failed"))
        raise errors[-1]

    if failure == "header":
        monkeypatch.setattr(raw_output, "write", fail_write)
        with pytest.raises(OSError, match="write failed") as exc:
            open_text(raw_output.name, "wt")
    else:
        stream = open_text(raw_output.name, "wt")
        stream.write("text")
        if failure == "trailer":
            # Flush the text first so the error occurs inside GzipFile.close().
            stream = stream.detach()
        monkeypatch.setattr(raw_output, "write", fail_write)
        with pytest.raises(OSError, match="write failed") as exc:
            stream.close()
        assert stream.closed and raw_output.closed
        stream.close()
    assert exc.value is errors[0]
    assert raw_output.closed


def test_gzip_exclusive_and_append_modes(tmp_path):
    path = tmp_path / "output.gz"
    with open_text(path, "xt") as stream:
        stream.write("first")
    with pytest.raises(FileExistsError):
        open_text(path, "xt")
    with open_text(path, "at") as stream:
        stream.write("second")
    with open_text(path) as stream:
        assert stream.read() == "firstsecond"


@pytest.mark.parametrize("codec", [gzip, bz2])
def test_partial_reads_across_members(tmp_path, codec):
    path = tmp_path / "input"
    parts = [b"", b"caf\xc3", b"\xa9\r", b"", b"\nnext\r", b"\n", b""]
    path.write_bytes(b"".join(map(codec.compress, parts)))
    with open_text(path) as stream:
        assert stream.read(4) == "café"
        position = stream.tell()
        assert list(stream) == ["\n", "next\n"]
        stream.seek(position)
        assert stream.read() == "\nnext\n"
        stream.seek(0)
        assert stream.readline() == "café\n"


@pytest.mark.parametrize("mode", ["r", "rt"])
@pytest.mark.parametrize("seekable", [True, False])
@pytest.mark.parametrize("compress", [bytes, gzip.compress, bz2.compress])
def test_input_owns_one_source(tmp_path, monkeypatch, compress, seekable, mode):
    path = tmp_path / "input"
    path.write_bytes(compress("BZ!\r\ncafé".encode()))
    opened = []
    original = Path.open

    def track_open(path, mode, **options):
        source = original(path, mode, buffering=2, **options)
        if not seekable:
            monkeypatch.setattr(source, "seekable", lambda: False)
            # A pipe may deliver either signature one byte at a time.
            read1 = source.read1
            monkeypatch.setattr(source, "read1", lambda size: read1(min(size, 1)))
        opened.append(source)
        return source

    monkeypatch.setattr(Path, "open", track_open)
    with open_text(path, mode, newline="") as stream:
        assert len(opened) == 1 and not opened[0].closed
        assert stream.name == str(path)
        assert stream.mode == mode
        assert stream.seekable() is seekable
        assert stream.read(1) == "B"
        assert stream.read() == "Z!\r\ncafé"
    assert opened[0].closed


@pytest.mark.parametrize("codec", [gzip, bz2])
def test_pipe_returns_buffered_member_before_writer_closes(monkeypatch, codec):
    class Pipe(io.BytesIO):
        name = "pipe"

        def seekable(self):
            return False

        def read1(self, size):
            chunk = super().read1(size)
            assert chunk, "waiting for the writer despite a complete member"
            return chunk

    pipe = Pipe(codec.compress(b"") + codec.compress(b"ready\n"))
    monkeypatch.setattr(Path, "open", lambda path, mode: pipe)
    with open_text("pipe", "r") as stream:
        assert stream.readline() == "ready\n"
    assert pipe.closed


@pytest.mark.parametrize("compress", [bytes, gzip.compress, bz2.compress])
def test_text_setup_error_closes_source(tmp_path, monkeypatch, compress):
    path = tmp_path / "input"
    path.write_bytes(compress(b"text"))
    source = path.open("rb")
    monkeypatch.setattr(Path, "open", lambda path, mode: source)
    with pytest.raises(LookupError):
        open_text(path, encoding="unknown-encoding")
    assert source.closed


@pytest.mark.parametrize(
    ("codec", "tail", "error", "message"),
    [
        (gzip, gzip.compress(b"next", mtime=0)[:-1], EOFError, "Truncated gzip"),
        (gzip, b"junk", gzip.BadGzipFile, "Invalid gzip"),
        (bz2, bz2.compress(b"next")[:-1], EOFError, "Truncated bzip2"),
        (bz2, b"junk", OSError, "Invalid bzip2"),
    ],
    ids=["gzip-truncated", "gzip-invalid", "bzip2-truncated", "bzip2-invalid"],
)
def test_seek_reports_bad_member(tmp_path, codec, tail, error, message):
    path = tmp_path / "broken"
    path.write_bytes(codec.compress(b"first") + tail)
    with open_text(path) as stream, pytest.raises(error, match=message) as exc:
        stream.seek(0, io.SEEK_END)
    assert str(path) in str(exc.value)


@pytest.mark.parametrize("codec", [gzip, bz2])
def test_partial_read_before_invalid_utf8_member(tmp_path, codec):
    path = tmp_path / "input"
    path.write_bytes(codec.compress(b"first") + codec.compress(b"\xff"))
    with open_text(path) as stream:
        assert stream.read(1) == "f"
        with pytest.raises(UnicodeDecodeError):
            stream.read()


def test_plain_utf8_error_keeps_original_position(tmp_path, monkeypatch):
    path = tmp_path / "input"
    path.write_bytes(b"abcde\xff")
    original = Path.open
    monkeypatch.setattr(
        Path, "open", lambda path, mode: original(path, mode, buffering=4)
    )
    with open_text(path) as stream, pytest.raises(UnicodeDecodeError) as exc:
        stream.read(1)
    assert exc.value.start == 5


def test_empty_gzip_requires_a_member(tmp_path):
    path = tmp_path / "empty.gz"
    path.touch()
    with pytest.raises(gzip.BadGzipFile, match="Empty gzip"):
        open_text(path)
    path.write_bytes(gzip.compress(b""))
    with open_text(path) as stream:
        assert stream.read() == ""
