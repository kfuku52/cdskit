"""Explicit file roles for public commands, independent of their implementations."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

from cdskit.atomicio import validate_distinct_paths, validate_output_paths


@dataclass(frozen=True)
class CommandPaths:
    inputs: tuple[str, ...] = ("seqfile",)
    outputs: tuple[str, ...] = ("outfile",)


COMMAND_PATHS = {
    name: CommandPaths()
    for name in (
        "hammer",
        "mask",
        "parsegb",
        "rmseq",
    )
}
COMMAND_PATHS.update(
    {
        "plot": CommandPaths(inputs=("seqfile", "posterior_file")),
        "asr": CommandPaths(
            inputs=("seqfile", "state", "treefile", "rooted_tree"), outputs=("out_dir",)
        ),
        "label": CommandPaths(
            inputs=("seqfile", "mapping_in"), outputs=("outfile", "mapping_out")
        ),
        "concat": CommandPaths(inputs=("genes_tsv", "taxa_tsv"), outputs=()),
        "accession2fasta": CommandPaths(inputs=("accession_file",)),
        "aggregate": CommandPaths(
            inputs=("seqfile", "group_table", "hit_table", "orf_transcripts"),
            outputs=("outfile", "selection_report"),
        ),
        "regroup": CommandPaths(
            inputs=("seqfile", "paths", "fastg", "locus_table", "junction_table"),
            outputs=("outfile", "report"),
        ),
        "align": CommandPaths(
            inputs=(
                "seqfile",
                "aa_file",
                "query_file",
                "query_aa_file",
                "rpsblast_tsv",
                "domain_manifest",
                "backbone_file",
                "species_tsv",
                "priority_tsv",
                "db_prefix",
            ),
            outputs=("outfile", "backbone_report", "column_map"),
        ),
        "rpsblast": CommandPaths(
            inputs=("seqfile", "aa_file", "db_prefix"),
            outputs=("outfile", "manifest"),
        ),
        "backalign": CommandPaths(inputs=("seqfile", "aa_aln")),
        "backtrim": CommandPaths(
            inputs=("seqfile", "trimmed_aa_aln", "kept_sites"),
            outputs=("outfile", "mapping_report"),
        ),
        "gapjust": CommandPaths(
            inputs=("seqfile", "ingff"), outputs=("outfile", "edit_report")
        ),
        "intersection": CommandPaths(inputs=("seqfile", "seqfile2", "ingff")),
        "filter": CommandPaths(outputs=("outfile", "report")),
        "pad": CommandPaths(outputs=("outfile", "report")),
        "longestorf": CommandPaths(outputs=("outfile", "report")),
        "longestcds": CommandPaths(outputs=("outfile", "report")),
        "trim": CommandPaths(outputs=("outfile", "log", "column_map", "excluded_rows")),
        "translate": CommandPaths(inputs=("seqfile", "codon_table_tsv")),
        "trimcodon": CommandPaths(outputs=("outfile", "report")),
        "maxalign": CommandPaths(outputs=("outfile", "report")),
        "localize": CommandPaths(inputs=("seqfile", "model"), outputs=("report",)),
        "localize-learn": CommandPaths(
            inputs=("training_tsv", "esm_model_local_dir"),
            outputs=("model_out", "report", "uniprot_out_tsv"),
        ),
        "validate": CommandPaths(outputs=("report",)),
        "printseq": CommandPaths(outputs=()),
        "stats": CommandPaths(),
        "codonstats": CommandPaths(outputs=()),
        "dnds": CommandPaths(inputs=("pairs_file",)),
        # These commands generate filenames from a prefix, not --out_file itself.
        "split": CommandPaths(outputs=()),
        "degeneracy": CommandPaths(outputs=("report",)),
    }
)


def command_paths(args: Namespace) -> tuple[list[str], list[str]]:
    """Resolve only the paths a command actually reads or writes."""

    if args.command == "localize-learn" and getattr(args, "stage", "train") != "train":
        return ([args.config] if args.config else []), []
    if args.command == "align" and getattr(args, "pair", None):
        if (
            args.strategy != "standard"
            or args.seqfile != "-"
            or args.outfile != "-"
            or args.aa_file
        ):
            raise ValueError(
                "--pair requires standard alignment without -s, -o or --aa_file."
            )
        sources, destinations = zip(*args.pair, strict=True)
        if any(path in ("", "-") for path in (*sources, *destinations)):
            raise ValueError("--pair needs named input and output files.")
        return list(sources), list(destinations)
    if args.command == "trim" and getattr(args, "pair", None):
        if (
            args.seqfile != "-"
            or args.outfile != "-"
            or args.log
            or args.excluded_rows
            or args.column_map
        ):
            raise ValueError(
                "--pair cannot be combined with -s, -o or --log, --column_map or --excluded_rows."
            )
        sources, destinations = zip(*args.pair, strict=True)
        if any(path in ("", "-") for path in (*sources, *destinations)):
            raise ValueError("--pair needs named input and output files.")
        return list(sources), list(destinations)
    spec = COMMAND_PATHS[args.command]
    inputs = [getattr(args, name, None) for name in spec.inputs]
    if args.command == "localize" and args.model:
        from cdskit.localize_models import is_pretrained_localize_model_alias

        if is_pretrained_localize_model_alias(args.model):
            inputs = [args.seqfile]
        else:
            inputs = [args.seqfile, str(Path(str(args.model).strip()).expanduser())]
    outputs = [getattr(args, name, None) for name in spec.outputs]
    if args.command in ("gapjust", "intersection") and args.ingff is not None:
        outputs.append(args.outgff)
    elif args.command == "intersection" and args.seqfile2 is not None:
        outputs.append(args.outfile2)
    if args.command in ("split", "degeneracy"):
        from cdskit.split import build_split_output_paths, resolve_output_prefix

        prefix = resolve_output_prefix(args)
        if args.command == "split":
            outputs.extend(build_split_output_paths(prefix, args.outseqformat))
        else:
            from cdskit.degeneracy import build_degeneracy_output_path

            outputs.extend(
                build_degeneracy_output_path(prefix, fold, args.outseqformat)
                for fold in sorted(set(args.fold))
            )
    if sum(path == "-" for path in outputs) > 1:
        raise ValueError("Only one output may use standard output.")
    if sum(path == "-" for path in inputs) > 1:
        raise ValueError("Only one input may use standard input.")
    return (
        [str(path) for path in inputs if path not in (None, "", "-")],
        [str(path) for path in outputs if path not in (None, "", "-")],
    )


def validate_command_paths(args: Namespace) -> None:
    inputs, outputs = command_paths(args)
    validate_distinct_paths(inputs=inputs, outputs=outputs)
    validate_output_paths(outputs)
