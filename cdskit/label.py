import sys
from collections import Counter

from cdskit.util import read_seqs, stop_if_not_seqtype, write_seqs


def parse_replace_chars(replace_chars):
    parts = replace_chars.split("--")
    if len(parts) != 2:
        txt = '--replace_chars must include exactly one "--": FROM1FROM2...--TO. Exiting.\n'
        raise ValueError(txt)
    from_part, to_part = parts
    if from_part == "":
        txt = "--replace_chars FROM part should not be empty. Exiting.\n"
        raise ValueError(txt)
    if to_part == "":
        txt = "--replace_chars TO part should not be empty. Exiting.\n"
        raise ValueError(txt)
    if len(to_part) != 1:
        txt = '--replace_chars TO part should be exactly one character, but got "{}". Exiting.\n'
        raise ValueError(txt.format(to_part))
    from_chars = list(from_part)
    to_char = to_part
    return from_chars, to_char


def apply_char_replacement(records, from_chars, to_char):
    replace_count = 0
    translation_table = str.maketrans("".join(from_chars), to_char * len(from_chars))
    for record in records:
        replaced_id = record.id.translate(translation_table)
        if replaced_id != record.id:
            replace_count += 1
            record.id = replaced_id
            record.description = ""
    return replace_count


def clip_label_ids(records, clip_len):
    clip_count = 0
    for record in records:
        if len(record.id) > clip_len:
            clip_count += 1
            record.id = record.id[:clip_len]
            record.description = ""
    return clip_count


def uniquify_label_ids(records, clip_len=0):
    nonunique_count = 0
    name_counts = Counter([record.id for record in records])
    reserved = {record.id for record in records if name_counts[record.id] == 1}
    suffix_counts: dict[str, int] = {}
    collision_suffix_counts: dict[tuple[str, int], int] = {}
    share_collisions = (
        type(clip_len) is int
        and bool(clip_len)
        and len(name_counts) - len(reserved) > 1
        and all(type(record.id) is str for record in records)
    )
    for record in records:
        if name_counts[record.id] > 1:
            nonunique_count += 1
            original = record.id
            suffix_counts.setdefault(original, 0)
            while True:
                suffix_counts[original] += 1
                suffix = "_{}".format(suffix_counts[original])
                if clip_len:
                    if len(suffix) > clip_len:
                        raise ValueError(
                            "--clip_len={} is too small to create unique labels.".format(
                                clip_len
                            )
                        )
                    base = original[: clip_len - len(suffix)]
                else:
                    base = original
                candidate = base + suffix
                if candidate not in reserved:
                    break
                if share_collisions:
                    # Originals can share a clipped prefix. Every suffix up to
                    # this point in the same width was already reserved.
                    namespace = (base, len(suffix))
                    suffix_counts[original] = max(
                        suffix_counts[original],
                        collision_suffix_counts.get(namespace, 0),
                    )
                    collision_suffix_counts[namespace] = suffix_counts[original]
            record.id = candidate
            record.description = ""
            reserved.add(candidate)
    nonunique_names = [name for name in name_counts if name_counts[name] > 1]
    return nonunique_count, nonunique_names


def replace_record_id(record_id, from_chars, to_char):
    translation_table = str.maketrans("".join(from_chars), to_char * len(from_chars))
    replaced_id = record_id.translate(translation_table)
    return replaced_id, (replaced_id != record_id)


def clip_record_id(record_id, clip_len):
    if len(record_id) > clip_len:
        return record_id[:clip_len], True
    return record_id, False


def validate_clip_len(clip_len):
    if clip_len < 0:
        txt = "--clip_len should be >= 0, but got {}. Exiting.\n"
        raise ValueError(txt.format(clip_len))


def _apply_input_mapping(records, path):
    from cdskit.label_mapping import _rename_record, read_label_mapping

    # Replacement, clipping and --unique can still repair intermediate IDs.
    mapping = read_label_mapping(path)
    for record in records:
        if record.id in mapping:
            _rename_record(record, mapping[record.id])


def _validate_output_ids(records):
    from cdskit.label_mapping import _add_unique_id, _check_id_whitespace

    seen: set[str] = set()
    for record in records:
        _add_unique_id(record.id, seen)
    for label in seen:
        _check_id_whitespace(label)


def label_main(args):
    from cdskit.atomicio import validate_distinct_paths

    mapping_in = getattr(args, "mapping_in", "")
    mapping_out = getattr(args, "mapping_out", "")
    if mapping_out and (args.outfile == "-" or mapping_out == "-"):
        raise ValueError("--mapping_out requires named sequence and mapping outputs")
    if mapping_in == "-":
        raise ValueError("--mapping_in requires a named mapping file")
    validate_distinct_paths(
        [args.seqfile, mapping_in],
        [args.outfile, mapping_out],
    )
    records = read_seqs(seqfile=args.seqfile, seqformat=args.inseqformat)
    stop_if_not_seqtype(
        records=records,
        seqtype=getattr(args, "seqtype", "auto"),
        label="--seq_file",
    )
    original_ids = [record.id for record in records] if mapping_out else []
    if mapping_in:
        _apply_input_mapping(records, mapping_in)
    validate_clip_len(args.clip_len)
    if args.replace_chars != "":
        from_chars, to_char = parse_replace_chars(args.replace_chars)
        replace_count = apply_char_replacement(
            records=records, from_chars=from_chars, to_char=to_char
        )
        sys.stderr.write(
            "Number of character-replaced sequence labels: {:,}\n".format(replace_count)
        )
    if args.clip_len != 0:
        clip_count = clip_label_ids(records=records, clip_len=args.clip_len)
        sys.stderr.write("Number of clipped sequence labels: {:,}\n".format(clip_count))
    if args.unique:
        nonunique_count, nonunique_names = uniquify_label_ids(
            records,
            clip_len=args.clip_len,
        )
        sys.stderr.write(
            "Number of resolved non-unique sequence labels: {:,}\n".format(
                nonunique_count
            )
        )
        sys.stderr.write(
            "Non-unique sequence labels:\n{}\n".format("\n".join(nonunique_names))
        )
    if mapping_in or mapping_out:
        _validate_output_ids(records)
    if mapping_out:
        from cdskit.atomicio import atomic_output_paths
        from cdskit.label_mapping import write_label_mapping

        mapping = dict(zip(original_ids, (r.id for r in records), strict=True))
        if len(mapping) != len(original_ids):
            raise ValueError("Mapping export requires unique original IDs")
        with atomic_output_paths([args.outfile, mapping_out]) as paths:
            write_seqs(
                records=records, outfile=paths[0], outseqformat=args.outseqformat
            )
            write_label_mapping(mapping, paths[1])
    else:
        write_seqs(
            records=records, outfile=args.outfile, outseqformat=args.outseqformat
        )
