"""Streaming and input errors shared by sequence readers."""

import bz2
import gzip
import io
from pathlib import Path

import pytest

from cdskit.sequence_io import open_text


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
