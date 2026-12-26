"""Round trips through the public sequence-ID and literal-header APIs."""

from types import SimpleNamespace

import pytest
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from cdskit.label_mapping import (
    apply_label_mapping,
    iter_fasta_headers,
    map_fasta_headers,
    read_label_mapping,
    write_label_mapping,
)


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("cat", "猫"),
        ("cat\t  cat  ", "猫\t  cat  "),
        ("  cat\u2003notes", "  猫\u2003notes"),
        ("catalog entry", "catalog entry"),
        ("cat|other cat", "cat|other cat"),
        ("about cat", "about cat"),
        ("", ""),
    ],
)
def test_rename_changes_only_an_exact_first_word(description, expected):
    record = SeqRecord(Seq("ACG"), id="cat", name="cat", description=description)
    for old, new, text in [("cat", "猫", expected), ("猫", "cat", description)]:
        assert next(apply_label_mapping([record], {old: new})) is record
        assert (record.id, record.name, record.description) == (new, new, text)
        assert str(record.seq) == "ACG"


@pytest.mark.parametrize("invalid", ["", "two words", "a\tb", "a\u00a0b", None, 42])
@pytest.mark.parametrize("mapped", [True, False])
def test_partial_mapping_validates_changed_and_untouched_ids(invalid, mapped):
    old = "cat" if mapped else invalid
    record = SimpleNamespace(id=old, name="before", description="cat info")
    with pytest.raises(ValueError, match="sequence labels"):
        next(apply_label_mapping([record], {"cat": invalid if mapped else "new"}))
    assert (record.id, record.name, record.description) == (old, "before", "cat info")


@pytest.mark.parametrize("ids", [("cat", "dog"), ("dog", "cat"), ("dog", "dog")])
def test_partial_mapping_checks_collisions_as_records_arrive(ids):
    first, second = [SeqRecord(Seq("ACG"), id=name) for name in ids]

    def records():
        yield first
        assert first.id == "dog"
        yield second

    renamed = apply_label_mapping(records(), {"cat": "dog"})
    assert next(renamed) is first
    with pytest.raises(ValueError, match="unique"):
        next(renamed)
    assert second.id == ids[1]


def test_mapping_bytes_and_literal_headers_remain_distinct_from_ids(tmp_path):
    path = tmp_path / "map.tsv"
    mapping = {'a"b': '"新', "full header": "new\theader"}
    write_label_mapping(mapping, path)
    expected = 'old_name\tnew_name\n"a""b"\t"""新"\nfull header\t"new\theader"\n'
    assert path.read_bytes() == expected.encode()
    path.write_bytes(expected.replace("\n", "\r\n").encode("utf-8-sig"))
    restored = read_label_mapping(path)
    assert restored == mapping
    lines = ['>a"b info\r\n', "ACG\r\n", ">full header\n", "T"]
    assert list(iter_fasta_headers(lines)) == ['a"b info', "full header"]
    assert list(map_fasta_headers(lines, restored)) == [
        *lines[:2],
        ">new\theader\n",
        "T",
    ]


@pytest.mark.parametrize("row", ['a\t"broken', 'a\t"id"junk\n', '"a"junk\tb\n'])
def test_mapping_reader_rejects_bad_quoting(tmp_path, row):
    path = tmp_path / "map.tsv"
    path.write_text("old_name\tnew_name\nx\ty\n" + row, encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        read_label_mapping(path)


@pytest.mark.parametrize("existing", [True, False])
def test_late_mapping_write_failure_leaves_destination_intact(tmp_path, existing):
    class FailingMapping:
        def items(self):
            yield "old", "new"
            raise OSError("late failure")

    path = tmp_path / "map.tsv"
    if existing:
        path.write_bytes(b"previous mapping\n")
    with pytest.raises(OSError, match="late failure"):
        write_label_mapping(FailingMapping(), path)
    assert list(tmp_path.iterdir()) == ([path] if existing else [])
    if existing:
        assert path.read_bytes() == b"previous mapping\n"
