"""Command-line interface for cdskit."""

import argparse
import sys

from cdskit import __version__
from cdskit.aa_colors import DEFAULT_PALETTE, PALETTES
from cdskit.cliutil import (
    CdskitArgumentParser,
    DeprecatedNegatedBooleanAction,
    DeprecatedStoreTrueAction,
    add_deprecated_aliases,
    finite_float,
    parse_bool,
)
from cdskit.command_runtime import lazy_command
from cdskit.localize_runtime import DEFAULT_LOCALIZE_MODEL

# Main parser
psr = CdskitArgumentParser(
    description="A toolkit to handle protein-coding DNA sequences in frame"
)
psr.add_argument("--version", action="version", version="cdskit version " + __version__)
psr.add_argument(
    "--debug", action="store_true", help="Show a full traceback when a command fails."
)
subparsers = psr.add_subparsers(dest="command")

add_deprecated_aliases(
    psr,
    {
        "--seqfile": "--seq_file",
        "--inseqformat": "--in_seq_format",
        "--outfile": "--out_file",
        "--outseqformat": "--out_seq_format",
        "--codontable": "--codon_table",
        "--ingff": "--in_gff",
        "--outgff": "--out_gff",
        "--seqfile2": "--seq_file_2",
        "--inseqformat2": "--in_seq_format_2",
        "--outfile2": "--out_file_2",
        "--outseqformat2": "--out_seq_format_2",
        "--seqnamefmt": "--seq_name_format",
        "--list_seqname_keys": "--list_seq_name_keys",
        "--annotate_seqname": "--annotate_seq_name",
        "--show_seqname": "--show_seq_name",
        "--seqname": "--seq_name_regex",
        "--seq_name": "--seq_name_regex",
        "--maskchar": "--mask_char",
        "--ambiguouscodon": "--ambiguous_codon",
        "--stopcodon": "--stop_codon",
        "--padchar": "--pad_char",
        "--missing_char": "--missing_chars",
        "--problematic_char": "--problematic_chars",
        "--fix_outrange_gff_records": "--fix_out_of_range_gff_records",
        "--keep": "--keep_seq_name_regex",
        "--seqtype": "--seq_type",
        "--plotformat": "--format",
    },
)

# Parent parser for shared options

p_version = CdskitArgumentParser(add_help=False)
p_version.add_argument(
    "--version", action="version", version="cdskit version " + __version__
)
p_version.add_argument(
    "--debug", action="store_true", help="Show a full traceback when a command fails."
)

p_infile = CdskitArgumentParser(add_help=False)
p_infile.add_argument(
    "-s",
    "--seq_file",
    dest="seqfile",
    metavar="PATH",
    default="-",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Input sequence file. Use "-" for STDIN.',
)
p_infile.add_argument(
    "-if",
    "--in_seq_format",
    dest="inseqformat",
    metavar="STR",
    default="fasta",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Input sequence format. See Biopython documentation for available options. https://biopython.org/wiki/SeqIO",
)

p_outfile = CdskitArgumentParser(add_help=False)
p_outfile.add_argument(
    "-o",
    "--out_file",
    dest="outfile",
    metavar="PATH",
    default="-",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Output sequence file. Use "-" for STDOUT.',
)
p_outfile.add_argument(
    "-of",
    "--out_seq_format",
    dest="outseqformat",
    metavar="STR",
    default="fasta",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Output sequence format. See Biopython documentation for available options. https://biopython.org/wiki/SeqIO",
)

p_viz_outfile = CdskitArgumentParser(add_help=False)
p_viz_outfile.add_argument(
    "-o",
    "--out_file",
    dest="outfile",
    metavar="PATH",
    default="-",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Output plot file. Use "-" for STDOUT.',
)

p_codon = CdskitArgumentParser(add_help=False)
p_codon.add_argument(
    "-d",
    "--codon_table",
    dest="codontable",
    metavar="INT",
    default=1,
    type=int,
    required=False,
    action="store",
    help='default=%(default)s: Codon table ID. The standard code is "1". '
    "See here for details: https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi",
)

p_gffio = CdskitArgumentParser(add_help=False)
p_gffio.add_argument(
    "--in_gff",
    dest="ingff",
    metavar="PATH",
    default=None,
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Input gff file.",
)
p_gffio.add_argument(
    "--out_gff",
    dest="outgff",
    metavar="PATH",
    default="out.gff",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Output GFF file. Use "-" for standard output.',
)

p_threads = CdskitArgumentParser(add_help=False)
p_threads.add_argument(
    "--threads",
    metavar="INT",
    default=1,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Number of worker threads for supported commands. 0 auto-detects CPUs available to this process up to the safety limit.",
)

p_seqtype = CdskitArgumentParser(add_help=False)
p_seqtype.add_argument(
    "--seq_type",
    dest="seqtype",
    metavar="dna|protein|auto",
    default="auto",
    type=str,
    required=False,
    action="store",
    choices=["dna", "protein", "auto"],
    help="default=%(default)s: Expected sequence type for input validation.",
)


p_domain_input = CdskitArgumentParser(add_help=False)
p_domain_input.add_argument("--seq_type", choices=("dna", "codon", "aa"), required=True)
p_domain_input.add_argument(
    "--aa_file", help="Precomputed translation of the input CDS."
)
p_domain_input.add_argument("--db_prefix", help="Existing RPS-BLAST database prefix.")
p_domain_input.add_argument(
    "--db_preferred", action="append", help="Lookup prefix before downloading."
)
p_domain_input.add_argument(
    "--db_cache", help="Shared directory for the locked Pfam cache."
)
p_domain_input.add_argument("--db_url", help="Override the Pfam_LE archive URL.")
p_domain_input.add_argument(
    "--no_download", action="store_true", help="Use local evidence only."
)
p_domain_input.add_argument("--evalue", type=finite_float, default=0.01)
p_domain_input.add_argument(
    "--rps_mt_mode", choices=("auto", "queries"), default="auto"
)

p_align = subparsers.add_parser(
    "align",
    help="Align DNA, codons, or proteins with MAFFT",
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads, p_domain_input],
)
p_align.add_argument(
    "--pair",
    nargs=2,
    action="append",
    metavar=("INPUT", "OUTPUT"),
    help="Repeat for independent standard alignments in one process. Use named files instead of -s and -o.",
)
p_align.add_argument(
    "--skip-singletons",
    action="store_true",
    help="With --pair, skip inputs with fewer than two FASTA records and leave their outputs untouched.",
)
p_align.add_argument(
    "--mask_codons",
    action="store_true",
    help="With --seq_type codon, replace partial gaps and codons translating to X or * "
    "with NNN before removing whole gap triplets.",
)
p_align.add_argument(
    "--strategy",
    choices=("standard", "query_backbone"),
    default="standard",
    help="standard aligns all sequences with MAFFT --auto. query_backbone requires "
    "either --query_file or --backbone_file and adds remaining sequences as fragments. "
    "Both require FASTA and align codons as proteins.",
)
p_align.add_argument(
    "--query_file",
    help="Reference FASTA for domain-guided backbone selection. References matching "
    "input IDs and residues enter the backbone first.",
)
p_align.add_argument(
    "--query_type",
    choices=("dna", "codon", "aa"),
    help="Sequence type of --query_file. Omit to use --seq_type. The only override "
    "is aa for codon input.",
)
p_align.add_argument(
    "--query_aa_file",
    help="Translation FASTA for a codon --query_file. IDs and translations must "
    "match the references, allowing X at masked sites.",
)
p_align.add_argument(
    "--backbone_file",
    help="Reuse an aligned FASTA matching input IDs and residues (proteins for codon "
    "input). Omit --query_file, --rpsblast_tsv, --species_tsv and --priority_tsv.",
)
p_align.add_argument(
    "--backbone_size",
    type=int,
    default=100,
    help="Maximum representatives selected with --query_file. Must be at least 2 "
    "and large enough for all matching references.",
)
p_align.add_argument(
    "--rpsblast_tsv",
    help="Reuse cdskit rpsblast hits and explicit no-hit rows. Without a table, "
    "selection with --query_file searches all input and reference sequences.",
)
p_align.add_argument(
    "--domain_manifest",
    help="Verify the input sequences, domain table and search settings against "
    "the cdskit rpsblast JSON manifest. Requires --rpsblast_tsv.",
)
p_align.add_argument(
    "--search_missing_domains",
    action="store_true",
    help="Search for sequences missing from --rpsblast_tsv. With a version 1 "
    "manifest, an incomplete table triggers a full search.",
)
p_align.add_argument(
    "--search_translated",
    action="store_true",
    help="Use rpstblastn for DNA domain searches. DNA input with --query_file "
    "requires this flag or --rpsblast_tsv.",
)
p_align.add_argument(
    "--species_tsv",
    help="Use gene_id and species columns to select representatives of distinct "
    "species first.",
)
p_align.add_argument(
    "--priority_tsv",
    help="TSV with gene_id and integer priority columns. Rank by priority (lower "
    "first), then domain coverage. Unlisted IDs have priority 1.",
)
p_align.add_argument(
    "--backbone_report",
    help="With query_backbone, write a TSV of selection ranks, reasons and domain "
    "coverage for each input ID.",
)
p_align.add_argument(
    "--column_map",
    help="With query_backbone, map one-based final columns to backbone columns in "
    "a TSV. Insertions have a blank backbone field. Codon alignments use protein positions.",
)
p_align.set_defaults(
    handler=lazy_command(
        command="align", module_name="cdskit.align", function_name="align_main"
    )
)

p_rpsblast = subparsers.add_parser(
    "rpsblast",
    help="Annotate conserved domains with local RPS-BLAST",
    parents=[p_version, p_infile, p_codon, p_threads, p_domain_input],
)
p_rpsblast.add_argument(
    "--ambiguous_aa_as_x",
    action="store_true",
    help="Translate B/Z/J as X for codon searches.",
)
p_rpsblast.add_argument(
    "-o",
    "--out_file",
    dest="outfile",
    default="-",
    help="Domain TSV, or '-' for stdout.",
)
p_rpsblast.add_argument(
    "--manifest", help="Optional JSON with sequence and database identity."
)
p_rpsblast.set_defaults(
    handler=lazy_command(
        command="rpsblast",
        module_name="cdskit.domain_search",
        function_name="rpsblast_main",
    )
)


def strtobool(val):
    return parse_bool(val)


command_dnds = lazy_command(
    command="dnds", module_name="cdskit.dnds", function_name="dnds_cli"
)
p_dnds = subparsers.add_parser(
    "dnds",
    help="Synonymous/nonsynonymous distances from aligned CDS pairs.",
    parents=[p_version, p_codon, p_threads],
)
p_dnds.add_argument(
    "--pairs_file",
    required=True,
    metavar="PATH",
    help="Headered TSV with pair_id, sequence_1, sequence_2; each row is an independent codon alignment.",
)
p_dnds.add_argument(
    "--method",
    choices=["yn00", "gy94", "gy94-regularized", "gy94-regularized-kappa"],
    default="yn00",
    help="Equal-path YN00 (default), GY94 maximum likelihood, or GY94 with log-ratio and optional log-kappa penalties.",
)
p_dnds.add_argument(
    "--frequency_model",
    choices=["cf3x4", "empirical-shrinkage"],
    help="Codon frequencies for GY94 methods. Defaults to CF3x4.",
)
p_dnds.add_argument(
    "-o",
    "--out_file",
    dest="outfile",
    default="-",
    metavar="PATH",
    help="Output TSV; '-' writes standard output. Saturated dS is NA, never zero.",
)
p_dnds.set_defaults(handler=command_dnds)


command_accession2fasta = lazy_command(
    command="accession2fasta",
    module_name="cdskit.accession2fasta",
    function_name="accession2fasta_main",
)

help_accession2fasta = "Retrieving fasta sequences from a list of GenBank accessions. See `cdskit accession2fasta -h`"
p_accession2fasta = subparsers.add_parser(
    "accession2fasta",
    help=help_accession2fasta,
    parents=[p_version, p_outfile, p_threads],
)
p_accession2fasta.add_argument(
    "--accession_file",
    metavar="PATH",
    type=str,
    required=True,
    action="store",
    help="PATH to the accession-per-line text file.",
)
p_accession2fasta.add_argument(
    "--email",
    metavar="aaa@bbb.com",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Your email address. This is passed to the NCBI's E-utilities. "
    "For details, see here: https://biopython.org/docs/1.75/api/Bio.Entrez.html",
)
p_accession2fasta.add_argument(
    "--extract_cds",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Whether to extract the CDS feature.",
)
p_accession2fasta.add_argument(
    "--ncbi_database",
    metavar="STR",
    default="nucleotide",
    type=str,
    required=False,
    action="store",
    choices=[
        "nucleotide",
    ],
    help="default=%(default)s: NCBI database to search.",
)
p_accession2fasta.add_argument(
    "--seq_name_format",
    dest="seqnamefmt",
    metavar="STR",
    default="organism_accessions",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Underscore-separated annotation keys for output IDs. "
    "Enclose a key containing underscores in brackets, such as [molecule_type]. "
    "Use --list_seq_name_keys to check available values.",
)
p_accession2fasta.add_argument(
    "--list_seq_name_keys",
    dest="list_seqname_keys",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Listing the keys (and values) available for --seq_name_format.",
)
p_accession2fasta.add_argument(
    "--strict",
    metavar="yes|no",
    default=True,
    type=strtobool,
    help="default=%(default)s: Reject missing, duplicate or unexpected retrieved accessions before writing. Use no to accept partial results with a warning.",
)
p_accession2fasta.set_defaults(handler=command_accession2fasta)


command_aggregate = lazy_command(
    command="aggregate", module_name="cdskit.aggregate", function_name="aggregate_main"
)

help_aggregate = "Extracting the longest sequences combined with a sequence name regex. See `cdskit aggregate -h`"
p_aggregate = subparsers.add_parser(
    "aggregate",
    help=help_aggregate,
    parents=[p_version, p_infile, p_outfile, p_seqtype, p_codon, p_threads],
)
p_aggregate.add_argument(
    "-m",
    "--mode",
    metavar="STR",
    default="longest",
    type=str,
    required=False,
    action="store",
    choices=[
        "longest",
    ],
    help="default=%(default)s: Criterion to keep a sequence during aggregation.",
)
p_aggregate.add_argument(
    "-x",
    "--expression",
    metavar="REGEX",
    default=[],
    type=str,
    required=False,
    action="store",
    nargs="+",
    help="default=%(default)s: Regular expression(s) to aggregate sequences. If omitted, no aggregation by regex is applied.",
)
p_aggregate.add_argument(
    "--hit_table",
    default="",
    help="Protein-hit TSV for representative selection (plain or .gz).",
)
p_aggregate.add_argument(
    "--group_table",
    default="",
    help="TSV of transcript_id and group_id (plain or .gz). Apply any --expression to the ID before lookup.",
)
p_aggregate.add_argument(
    "--selection_report",
    default="",
    help="Optional TSV recording hit-based decisions. Use .gz for gzip output.",
)
p_aggregate.add_argument(
    "--orf_transcripts",
    default="",
    help="Source transcript FASTA used to retain longer in-frame ORFs during hit-based selection.",
)
p_aggregate.set_defaults(handler=command_aggregate)


command_regroup = lazy_command(
    command="regroup", module_name="cdskit.regroup", function_name="regroup_main"
)
p_regroup = subparsers.add_parser(
    "regroup",
    help="Audit rnaSPAdes groups and split groups with locus evidence.",
    parents=[p_version],
)
p_regroup.add_argument(
    "--seq_file",
    dest="seqfile",
    required=True,
    help="rnaSPAdes FASTA, optionally gzip-compressed.",
)
p_regroup.add_argument(
    "--out_file", dest="outfile", required=True, help="Transcript-to-group TSV."
)
p_regroup.add_argument("--report", required=True, help="Per-group audit TSV.")
p_regroup.add_argument("--paths", default="", help="rnaSPAdes transcripts.paths.")
p_regroup.add_argument("--fastg", default="", help="Matching assembly_graph.fastg.")
p_regroup.add_argument(
    "--kmer_size", default=0, type=int, help="Final assembly graph k-mer size."
)
p_regroup.add_argument(
    "--locus_table",
    default="",
    help="TSV of transcript_id and uniquely supported locus_id.",
)
p_regroup.add_argument(
    "--junction_table",
    default="",
    help="TSV of externally measured junction read-pair support.",
)
p_regroup.set_defaults(handler=command_regroup)


command_backtrim = lazy_command(
    command="backtrim", module_name="cdskit.backtrim", function_name="backtrim_main"
)

help_backtrim = "Back-translating a trimmed protein alignment. See `cdskit backtrim -h`"
p_backtrim = subparsers.add_parser(
    "backtrim",
    help=help_backtrim,
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_backtrim.add_argument(
    "-a",
    "--trimmed_aa_aln",
    metavar="PATH",
    type=str,
    required=True,
    action="store",
    help="PATH to the trimmed amino acid alignment. "
    "In addition to this, please specify the untrimmed CDS alignment by --seq_file.",
)
p_backtrim.add_argument(
    "--kept_sites",
    metavar="PATH",
    default=None,
    help="Retained source AA alignment columns, including gaps; requires --kept_sites_format.",
)
p_backtrim.add_argument(
    "--kept_sites_format",
    default=None,
    choices=["indices0", "indices1", "clipkit-log", "trimal-colnumbering"],
    help="Explicit coordinate format: one integer per line (0/1-based), ClipKIT log, or trimAl ColumnsMap.",
)
p_backtrim.add_argument(
    "--mapping_policy",
    choices=["legacy", "strict"],
    default="legacy",
    help="default=%(default)s: Without kept sites, strict requires a unique complete mapping; legacy preserves warning-and-selection behavior.",
)
p_backtrim.add_argument(
    "--mapping_report",
    metavar="PATH",
    default=None,
    help="Optional JSON column-mapping report (a file, not stdout).",
)
p_backtrim.set_defaults(handler=command_backtrim)


command_backalign = lazy_command(
    command="backalign", module_name="cdskit.backalign", function_name="backalign_main"
)

help_backalign = (
    "Back-aligning CDS based on an amino acid alignment. See `cdskit backalign -h`"
)
p_backalign = subparsers.add_parser(
    "backalign",
    help=help_backalign,
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_backalign.add_argument(
    "-a",
    "--aa_aln",
    metavar="PATH",
    type=str,
    required=True,
    action="store",
    help="PATH to aligned amino acid sequences. "
    "In addition to this, please specify unaligned CDS by --seq_file.",
)
p_backalign.set_defaults(handler=command_backalign)


command_gapjust = lazy_command(
    command="gapjust", module_name="cdskit.gapjust", function_name="gapjust_main"
)

help_gapjust = "Adjusting consecutive Ns to the fixed length. See `cdskit gapjust -h`"
p_gapjust = subparsers.add_parser(
    "gapjust",
    help=help_gapjust,
    parents=[p_version, p_infile, p_outfile, p_gffio, p_threads],
)
p_gapjust.add_argument(
    "--gap_len",
    metavar="INT",
    default=100,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Gap length. Ns will be added or removed to make the gap length fixed.",
)
p_gapjust.add_argument(
    "--gap_just_min",
    metavar="INT",
    default=None,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Minimum gap length to be adjusted. Ns will be extended if the gap length is equal to or greater than this value.",
)
p_gapjust.add_argument(
    "--gap_just_max",
    metavar="INT",
    default=None,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Maximum gap length to be adjusted. Ns will be shortened if the gap length is equal to or smaller than this value.",
)
p_gapjust.add_argument(
    "--cds_overlap",
    choices=["error", "skip"],
    default="error",
    help="default=%(default)s: Reject CDS-overlapping N length changes, or skip each entire overlapping N run. Requires GFF to check CDS.",
)
p_gapjust.add_argument(
    "--edit_report",
    metavar="PATH",
    default=None,
    help="Write JSON edit/skip history in original 1-based coordinates to a separate file.",
)
p_gapjust.set_defaults(handler=command_gapjust)


command_filter = lazy_command(
    command="filter", module_name="cdskit.filter", function_name="filter_main"
)

help_filter = "Filtering CDS by sequence-level quality rules. See `cdskit filter -h`"
p_filter = subparsers.add_parser(
    "filter",
    help=help_filter,
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_filter.add_argument(
    "--drop_non_triplet",
    metavar="yes|no",
    default=True,
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Drop sequences whose lengths are not multiple of three.",
)
p_filter.add_argument(
    "--drop_internal_stop",
    metavar="yes|no",
    default=False,
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Drop sequences with internal in-frame stop codons.",
)
p_filter.add_argument(
    "--min_clean_codon_fraction",
    metavar="FLOAT",
    default=0.5,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Minimum fraction of clean codons required to retain a sequence. Clean codons contain no missing, ambiguous, or stop codon.",
)
p_filter.add_argument(
    "--dedup",
    metavar="no|keep-first|keep-longest",
    default="no",
    type=str,
    required=False,
    action="store",
    choices=["no", "keep-first", "keep-longest"],
    help="default=%(default)s: How to resolve duplicate sequence IDs after quality filtering.",
)
p_filter.add_argument(
    "--report",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Optional report output path. If PATH ends with ".json", JSON is written; otherwise tab-separated TSV is written.',
)
p_filter.set_defaults(handler=command_filter)


command_hammer = lazy_command(
    command="hammer", module_name="cdskit.hammer", function_name="hammer_main"
)

help_hammer = "Removing less-occupied codon columns from a gappy alignment. See `cdskit hammer -h`"
p_hammer = subparsers.add_parser(
    "hammer",
    help=help_hammer,
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_hammer.add_argument(
    "--nail",
    metavar="INT/all",
    default="4",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Keep codon columns occupied by at least N sequences. "
    "Count translated amino acids except -, ?, X and *. N is a positive integer "
    'capped at the number of input sequences. "all" sets N to that cap.',
)
p_hammer.add_argument(
    "--prevent_gap_only",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help='default=%(default)s: Allow hammer to lower --nail (even "all") if filtering '
    "would leave a sequence with only gaps or missing bases.",
)
p_hammer.set_defaults(handler=command_hammer)

command_intersection = lazy_command(
    command="intersection",
    module_name="cdskit.intersection",
    function_name="intersection_main",
)

help_intersection = "Dropping non-overlapping sequence labels between two sequences files or between a sequence file and a gff file. See `cdskit intersection -h`"
p_intersection = subparsers.add_parser(
    "intersection",
    help=help_intersection,
    parents=[p_version, p_infile, p_outfile, p_seqtype, p_threads],
)
p_intersection_source = p_intersection.add_mutually_exclusive_group(required=True)
p_intersection_source.add_argument(
    "--seq_file_2",
    dest="seqfile2",
    metavar="PATH",
    default=None,
    type=str,
    action="store",
    help="Input sequence file 2.",
)
p_intersection_source.add_argument(
    "--in_gff",
    dest="ingff",
    metavar="PATH",
    default=None,
    type=str,
    action="store",
    help="Input GFF file.",
)
p_intersection.add_argument(
    "--out_gff",
    dest="outgff",
    metavar="PATH",
    default="out.gff",
    type=str,
    action="store",
    help='default=%(default)s: Output GFF file. Use "-" for standard output.',
)
p_intersection.add_argument(
    "--in_seq_format_2",
    dest="inseqformat2",
    metavar="STR",
    default="fasta",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Input sequence format for --seq_file_2.",
)
p_intersection.add_argument(
    "--out_file_2",
    dest="outfile2",
    metavar="PATH",
    default="seqfile2.out",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Output sequence file 2.",
)
p_intersection.add_argument(
    "--out_seq_format_2",
    dest="outseqformat2",
    metavar="STR",
    default="fasta",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Output sequence format for --out_file_2.",
)
p_intersection.add_argument(
    "--fix_out_of_range_gff_records",
    dest="fix_outrange_gff_records",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Fix gff records that have coordinates out of the sequence range.",
)
p_intersection.set_defaults(handler=command_intersection)


command_label = lazy_command(
    command="label", module_name="cdskit.label", function_name="label_main"
)

help_label = "Modifying sequence labels. See `cdskit label -h`"
p_label = subparsers.add_parser(
    "label", help=help_label, parents=[p_version, p_infile, p_outfile, p_seqtype]
)
p_label.add_argument(
    "--replace_chars",
    metavar="FROM1FROM2...--TO",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Replace sequence label characters. For example, "!@#$%%^&*+=/?<>|--_" replaces various characters with underbar ("_").',
)
p_label.add_argument(
    "--clip_len",
    metavar="INT",
    default=0,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Maximum length of sequence labels. Longer labels are truncated.",
)
p_label.add_argument(
    "--unique",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Make sequence labels unique by adding suffix (_1, _2, ...).",
)
p_label.add_argument(
    "--mapping_in",
    "--mapping-in",
    default="",
    help="Apply a frozen old_name/new_name TSV.",
)
p_label.add_argument(
    "--mapping_out",
    "--mapping-out",
    default="",
    help="Export old_name/new_name TSV alongside sequences.",
)
p_label.set_defaults(handler=command_label)


command_longestorf = lazy_command(
    command="longestorf",
    module_name="cdskit.longestorf",
    function_name="longestorf_main",
)
command_longestcds = lazy_command(
    command="longestcds",
    module_name="cdskit.longestorf",
    function_name="longestorf_main",
    warning=(
        "Warning: `cdskit longestcds` is deprecated and may be removed in a future release. "
        "Use `cdskit longestorf` instead."
    ),
)


help_longestorf = "Selecting an ORF from six frames (complete-first by default). See `cdskit longestorf -h`"
p_longestorf = subparsers.add_parser(
    "longestorf",
    help=help_longestorf,
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_longestorf.add_argument(
    "--annotate_seq_name",
    dest="annotate_seqname",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Whether to append strand/frame/coordinate metadata to FASTA headers.",
)
p_longestorf.set_defaults(handler=command_longestorf)


help_longestcds = "Deprecated alias of longestorf. See `cdskit longestorf -h`"
p_longestcds = subparsers.add_parser(
    "longestcds",
    help=help_longestcds,
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_longestcds.add_argument(
    "--annotate_seq_name",
    dest="annotate_seqname",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Whether to append strand/frame/coordinate metadata to FASTA headers.",
)
p_longestcds.set_defaults(handler=command_longestcds)

for orf_parser in (p_longestorf, p_longestcds):
    orf_parser.add_argument(
        "--selection",
        choices=[
            "complete-first",
            "longest",
            "partial-5prime",
            "partial-3prime",
            "partial-both",
        ],
        default="complete-first",
        help="Rank by category then length (default), by length then category, or by length with specified coding ends clipped at the input edges.",
    )
    orf_parser.add_argument(
        "--strand",
        choices=["both", "forward", "reverse"],
        default="both",
        help="Search both strands (default), or only the specified input orientation.",
    )
    orf_parser.add_argument(
        "--start_policy",
        choices=["table", "atg-only"],
        default="table",
        help="Allow all start codons in the selected code (default), or only ATG.",
    )
    orf_parser.add_argument(
        "--report",
        default="",
        help="Optional candidate provenance report (.json or .tsv).",
    )
    orf_parser.add_argument(
        "--alternate_orfs",
        default="",
        help="Write a FASTA of the best distinct alternative start-based and stop-free ORFs per frame.",
    )


command_localize = lazy_command(
    command="localize", module_name="cdskit.localize", function_name="localize_main"
)

help_localize = "Predict targeting peptide or compatible multi-label localization models from CDS/protein input. See `cdskit localize -h`"
p_localize = subparsers.add_parser(
    "localize", help=help_localize, parents=[p_version, p_infile, p_codon, p_threads]
)
p_localize.add_argument(
    "--model",
    metavar="PATH|ALIAS",
    type=str,
    default=DEFAULT_LOCALIZE_MODEL,
    action="store",
    help="default=%(default)s: Model path or pretrained alias. The default uses frozen ESM2 650M with a Light Attention head trained using ordinary BCE. Model weights are downloaded on first use.",
)
p_localize.add_argument(
    "--model_download",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Allow automatic download when --model is a pretrained model alias.",
)
p_localize.add_argument(
    "--allow_unsafe_model",
    metavar="yes|no",
    default="no",
    type=strtobool,
    help="Allow pickle deserialization for an explicitly trusted legacy model path.",
)
p_localize.add_argument(
    "--no_model_download",
    dest="model_download",
    metavar="yes|no",
    type=strtobool,
    action=DeprecatedNegatedBooleanAction,
    replacement="--model_download",
    help=argparse.SUPPRESS,
)
p_localize.add_argument(
    "--report",
    metavar="PATH",
    default="-",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Output report path. Use "-" for STDOUT. If PATH ends with ".json", JSON is written; otherwise tab-separated TSV is written.',
)
p_localize.add_argument(
    "--include_features",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Include internal feature values in the output report.",
)
p_localize.add_argument(
    "--seq_type",
    dest="seqtype",
    metavar="dna|protein",
    default="dna",
    type=str,
    required=False,
    action="store",
    choices=["dna", "protein"],
    help="default=%(default)s: Input sequence type. DNA input is translated as in-frame CDS; protein input is used directly.",
)
p_localize.add_argument(
    "--organism_group",
    metavar="unknown|plant|non_plant",
    default="unknown",
    type=str,
    required=False,
    action="store",
    choices=["unknown", "plant", "non_plant"],
    help="default=%(default)s: Optional organism group used to constrain plant-only cTP/lTP predictions.",
)
p_localize.add_argument(
    "--decision_policy",
    choices=["model", "legacy", "safe-v1"],
    default="model",
    help="default=%(default)s: Use artifact policy, preserve legacy predictions, or abstain on empty/all-X/single-residue inputs.",
)
p_localize.add_argument(
    "--report_schema",
    choices=["model", "legacy", "v2"],
    default="model",
    help="default=%(default)s: v2 adds decision/head/feature provenance and null scores for abstained rows; model selects v2 for safe inference.",
)
p_localize.add_argument(
    "--taxonomy_id",
    default="",
    type=str,
    help="Optional NCBI organism taxonomy ID. Currently only 9606 suppresses chloroplast in ten-label inference; other IDs apply no mask. Requires v2 output.",
)
p_localize.add_argument(
    "--prepare_input",
    action="store_true",
    help="Ungap and normalize IDs, pad DNA and mask internal stops and ambiguous codons.",
)
p_localize.set_defaults(handler=command_localize)


command_localize_learn = lazy_command(
    command="localize-learn",
    module_name="cdskit.localize_learn",
    function_name="localize_learn_main",
)

help_localize_learn = "Training a localization/peroxisome prediction model from tab-separated data. See `cdskit localize-learn -h`"
p_localize_learn = subparsers.add_parser(
    "localize-learn", help=help_localize_learn, parents=[p_version, p_codon]
)
p_localize_learn.add_argument(
    "--training_tsv",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Tab-separated training table path. Use this OR UniProt source options (--uniprot_query/--uniprot_preset).",
)
p_localize_learn.add_argument(
    "--uniprot_query",
    metavar="QUERY",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: UniProt query for automatic training-data download. Example: "taxonomy_id:3702". Use this (optionally with --uniprot_preset) OR --training_tsv.',
)
p_localize_learn.add_argument(
    "--uniprot_preset",
    metavar="none|viridiplantae|eukaryota|metazoa|fungi|non_viridiplantae_euk|protist_core|bacteria_hard_negative",
    default="none",
    type=str,
    required=False,
    action="store",
    choices=[
        "none",
        "viridiplantae",
        "eukaryota",
        "metazoa",
        "fungi",
        "non_viridiplantae_euk",
        "protist_core",
        "bacteria_hard_negative",
    ],
    help="default=%(default)s: Preset UniProt query scope. This can be combined with --uniprot_query by AND.",
)
p_localize_learn.add_argument(
    "--uniprot_reviewed",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Restrict UniProt download to reviewed entries (Swiss-Prot).",
)
p_localize_learn.add_argument(
    "--uniprot_exclude_fragments",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Exclude UniProt entries annotated as fragments from auto-downloaded training data.",
)
p_localize_learn.add_argument(
    "--uniprot_fields",
    metavar="STR",
    default="accession,sequence,cc_subcellular_location",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Comma-separated UniProt fields to download.",
)
p_localize_learn.add_argument(
    "--uniprot_page_size",
    metavar="INT",
    default=500,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: UniProt rows per request page (max 500).",
)
p_localize_learn.add_argument(
    "--uniprot_max_rows",
    metavar="INT",
    default=0,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Maximum number of downloaded rows. 0 means no hard limit.",
)
p_localize_learn.add_argument(
    "--uniprot_sampling",
    metavar="head|random",
    default="head",
    type=str,
    required=False,
    action="store",
    choices=["head", "random"],
    help='default=%(default)s: Sampling mode when --uniprot_max_rows > 0. "head" takes first rows; "random" uses reservoir sampling across all query hits.',
)
p_localize_learn.add_argument(
    "--uniprot_sampling_seed",
    metavar="INT",
    default=1,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Random seed used for --uniprot_sampling random.",
)
p_localize_learn.add_argument(
    "--uniprot_timeout_sec",
    metavar="INT",
    default=60,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Timeout seconds per UniProt HTTP request.",
)
p_localize_learn.add_argument(
    "--uniprot_retries",
    metavar="INT",
    default=2,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Number of retries for failed UniProt HTTP requests.",
)
p_localize_learn.add_argument(
    "--uniprot_out_tsv",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Optional path to save downloaded UniProt rows as TSV before training.",
)
p_localize_learn.add_argument(
    "--cv_split_method",
    choices=["exact", "mmseqs", "random"],
    default="exact",
    help="CV grouping: exact sequence groups by default; mmseqs for similarity groups; random for diagnostic legacy comparisons only.",
)
p_localize_learn.add_argument(
    "--cv_group_col",
    default="",
    help="Optional complete homology-group column; audited also with provided folds.",
)
p_localize_learn.add_argument(
    "--cv_folds",
    metavar="INT",
    default=0,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Number of group cross-validation folds for model evaluation. 0 disables CV.",
)
p_localize_learn.add_argument(
    "--cv_seed",
    metavar="INT",
    default=1,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Random seed for cross-validation fold assignment.",
)
p_localize_learn.add_argument(
    "--cv_fold_col",
    metavar="STR",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Optional fold-id column for fixed CV splits. When set, folds are derived from this column instead of random stratification.",
)
p_localize_learn.add_argument(
    "--model_arch",
    metavar="nearest_centroid|bilstm_attention|esm_head",
    default="nearest_centroid",
    type=str,
    required=False,
    action="store",
    choices=["nearest_centroid", "bilstm_attention", "esm_head"],
    help="default=%(default)s: Localization model architecture.",
)
p_localize_learn.add_argument(
    "--localize_strategy",
    metavar="single_stage|two_stage|two_stage_ctp_ltp",
    default="single_stage",
    type=str,
    required=False,
    action="store",
    choices=["single_stage", "two_stage", "two_stage_ctp_ltp"],
    help='default=%(default)s: Localization class strategy. "two_stage" predicts noTP vs TP first, then TP subclasses. "two_stage_ctp_ltp" adds a cTP-vs-lTP sub-model on top of two_stage.',
)
p_localize_learn.add_argument(
    "--localize_temperature_scale",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Fit temperature scaling on out-of-fold probabilities (requires CV).",
)
p_localize_learn.add_argument(
    "--localize_threshold_tune",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Tune class-specific decision thresholds from out-of-fold probabilities (requires CV).",
)
p_localize_learn.add_argument(
    "--localize_threshold_objective",
    metavar="overall|macro",
    default="macro",
    type=str,
    required=False,
    action="store",
    choices=["overall", "macro"],
    help="default=%(default)s: Objective used by --localize_threshold_tune.",
)
p_localize_learn.add_argument(
    "--dl_seq_len",
    metavar="INT",
    default=200,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: N-terminal amino acid length used by bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_embed_dim",
    metavar="INT",
    default=32,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Embedding dimension for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_hidden_dim",
    metavar="INT",
    default=64,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Hidden dimension per direction for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_num_layers",
    metavar="INT",
    default=1,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Number of BiLSTM layers for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_dropout",
    metavar="FLOAT",
    default=0.2,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Dropout rate for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_epochs",
    metavar="INT",
    default=15,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Number of training epochs for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_batch_size",
    metavar="INT",
    default=128,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Mini-batch size for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_lr",
    metavar="FLOAT",
    default=1e-3,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Learning rate for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_weight_decay",
    metavar="FLOAT",
    default=1e-4,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Weight decay for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_class_weight",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Use inverse-frequency class weights for bilstm_attention.",
)
p_localize_learn.add_argument(
    "--dl_loss",
    metavar="ce|focal",
    default="ce",
    type=str,
    required=False,
    action="store",
    choices=["ce", "focal"],
    help="default=%(default)s: Loss function for bilstm_attention training.",
)
p_localize_learn.add_argument(
    "--dl_balanced_batch",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Use class-balanced mini-batch sampling for bilstm_attention training.",
)
p_localize_learn.add_argument(
    "--dl_aux_tp_weight",
    metavar="FLOAT",
    default=0.0,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Auxiliary loss weight for noTP-vs-TP head in bilstm_attention training.",
)
p_localize_learn.add_argument(
    "--dl_aux_ctp_ltp_weight",
    metavar="FLOAT",
    default=0.0,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Auxiliary loss weight for cTP-vs-lTP head in bilstm_attention training.",
)
p_localize_learn.add_argument(
    "--dl_feature_fusion",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Fuse handcrafted localization features into bilstm_attention training.",
)
p_localize_learn.add_argument(
    "--dl_seed",
    metavar="INT",
    default=1,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Random seed for bilstm_attention training.",
)
p_localize_learn.add_argument(
    "--dl_device",
    metavar="auto|cpu|cuda|mps",
    default="auto",
    type=str,
    required=False,
    action="store",
    choices=["auto", "cpu", "cuda", "mps"],
    help="default=%(default)s: Device for bilstm_attention training and evaluation.",
)
p_localize_learn.add_argument(
    "--esm_model_name",
    metavar="STR",
    default="facebook/esm2_t6_8M_UR50D",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Hugging Face model id used by --model_arch esm_head.",
)
p_localize_learn.add_argument(
    "--esm_model_revision",
    metavar="COMMIT",
    default="c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
    type=str,
    help="Immutable 40-character Hugging Face commit SHA used by --model_arch esm_head.",
)
p_localize_learn.add_argument(
    "--esm_model_local_dir",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Optional local directory for --model_arch esm_head. If empty, model files are auto-downloaded from Hugging Face.",
)
p_localize_learn.add_argument(
    "--esm_pooling",
    metavar="cls|mean",
    default="cls",
    type=str,
    required=False,
    action="store",
    choices=["cls", "mean"],
    help="default=%(default)s: Sequence pooling method for --model_arch esm_head.",
)
p_localize_learn.add_argument(
    "--esm_max_len",
    metavar="INT",
    default=200,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Maximum amino-acid length for --model_arch esm_head tokenization.",
)
p_localize_learn.add_argument(
    "--model_out",
    metavar="PATH",
    default="cdskit_localize_model.json",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Output model path.",
)
p_localize_learn.add_argument(
    "--report",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Optional training report path. If PATH ends with ".json", JSON is written; otherwise tab-separated TSV is written.',
)
p_localize_learn.add_argument(
    "--seq_col",
    metavar="STR",
    default="sequence",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Column name containing sequences.",
)
p_localize_learn.add_argument(
    "--seq_type",
    dest="seqtype",
    metavar="dna|protein|auto",
    default="auto",
    type=str,
    required=False,
    action="store",
    choices=["dna", "protein", "auto"],
    help="default=%(default)s: Sequence type interpretation for --seq_col.",
)
p_localize_learn.add_argument(
    "--label_mode",
    metavar="MODE",
    default="explicit",
    type=str,
    required=False,
    action="store",
    choices=["explicit", "uniprot_cc", "legacy_uniprot_cc", "evidence"],
    help='default=%(default)s: Label extraction mode. "explicit" uses --localization_col/--perox_col (with UniProt source, these columns must exist in --uniprot_fields). "uniprot_cc" produces weak proxies from location text; "legacy_uniprot_cc" reproduces historical missing-as-negative labels. "evidence" reads curated experimental targeting_evidence JSON. Missing perox labels are unknown.',
)
p_localize_learn.add_argument(
    "--localization_col",
    metavar="STR",
    default="localization",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Localization class column for explicit mode or location text column for uniprot_cc mode.",
)
p_localize_learn.add_argument(
    "--perox_col",
    metavar="STR",
    default="peroxisome",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Peroxisome yes/no column for explicit mode.",
)
p_localize_learn.add_argument(
    "--skip_ambiguous",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Skip entries with ambiguous multi-target annotations in uniprot_cc mode.",
)
p_localize_learn.add_argument(
    "--stage",
    choices=("train", "teacher", "predict", "distill", "evaluate", "all"),
    default="train",
    help="Legacy training or a restartable teacher/student stage.",
)
p_localize_learn.add_argument(
    "--config", default="", help="JSON/YAML staged-learning configuration."
)
p_localize_learn.add_argument(
    "--run_dir", default="", help="Owned directory for staged artifacts and provenance."
)
p_localize_learn.add_argument(
    "--teacher_run",
    default="",
    help="Completed source run containing teacher and predictions.",
)
p_localize_learn.add_argument(
    "--resume",
    type=strtobool,
    default=True,
    help="Reuse verified completed stages (yes/no).",
)
p_localize_learn.set_defaults(handler=command_localize_learn)


command_mask = lazy_command(
    command="mask", module_name="cdskit.mask", function_name="mask_main"
)

help_mask = "Masking ambiguous and/or stop codons. See `cdskit mask -h`"
p_mask = subparsers.add_parser(
    "mask", help=help_mask, parents=[p_version, p_infile, p_outfile, p_codon, p_threads]
)
p_mask.add_argument(
    "-c",
    "--mask_char",
    dest="maskchar",
    metavar="CHAR",
    default="N",
    type=str,
    required=False,
    action="store",
    choices=["N", "-"],
    help="default=%(default)s: A character to be used to mask codons.",
)
p_mask.add_argument(
    "-a",
    "--ambiguous_codon",
    dest="ambiguouscodon",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Mask ambiguous codons. "
    'e.g., "AAN", which may code Asn or Lys in the standard genetic code.',
)
p_mask.add_argument(
    "-t",
    "--stop_codon",
    dest="stopcodon",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Mask stop codons.",
)
p_mask.add_argument(
    "--preserve_terminal_stop",
    metavar="yes|no",
    default="no",
    type=strtobool,
    help="default=%(default)s: With --stop_codon yes, preserve a definite stop "
    "in the last codon before any trailing complete gap codons.",
)
p_mask.set_defaults(handler=command_mask)


p_trim = subparsers.add_parser(
    "trim",
    help="Trim aligned protein or codon FASTA by gap fraction or automated conservation.",
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_trim.add_argument(
    "--min_codon_count",
    type=int,
    help="Minimum count of nonmissing translations per codon after gappy or smart-gap "
    "trimming (positive integer, codon input only). As in hammer, the threshold "
    "can fall to avoid gap-only rows.",
)
p_trim.add_argument(
    "--drop_empty_rows",
    action="store_true",
    help="After trimming, keep protein rows with at least one standard amino acid, "
    "B, Z or J. Drop codon rows containing only N, X, - or ?.",
)
p_trim.add_argument(
    "--excluded_rows",
    help="Write removed IDs and reasons to a named TSV file. Requires --drop_empty_rows.",
)
p_trim.add_argument(
    "--column_map",
    help="Write one-based input and final positions to a named TSV file (base "
    "positions for codons). Trimmed columns have a blank final position.",
)
p_trim.add_argument(
    "--mode",
    choices=("gappy", "smart-gap", "automated1"),
    default="gappy",
    help="gappy uses --gaps. smart-gap estimates the cutoff from the alignment. "
    "automated1 uses protein gaps alone or with conservation and block filtering, "
    "and drops all-gap rows.",
)
p_trim.add_argument(
    "--seq_type",
    choices=("aa", "codon"),
    required=True,
    help="Equal-length FASTA rows of proteins (aa) or in-frame CDS (codon). For "
    "codon input, alignment width must be divisible by three and gap filters "
    "remove whole codons.",
)
p_trim.add_argument(
    "--gaps",
    type=finite_float,
    default=0.90,
    help="In gappy mode, remove sites at or above this missing fraction (0 to 1 inclusive).",
)
p_trim.add_argument(
    "--log",
    metavar="PATH",
    help="Write per-site keep/trim decisions to a named file for gappy or smart-gap, "
    "before applying --min_codon_count.",
)
p_trim.add_argument(
    "--pair",
    action="append",
    nargs=2,
    metavar=("INPUT", "OUTPUT"),
    help="Repeat for each pair of named files. Omit -s, -o, --log, --column_map "
    "and --excluded_rows.",
)
p_trim.set_defaults(
    handler=lazy_command(
        command="trim", module_name="cdskit.trim", function_name="trim_main"
    )
)


command_trimcodon = lazy_command(
    command="trimcodon", module_name="cdskit.trimcodon", function_name="trimcodon_main"
)

help_trimcodon = "Trimming aligned CDS codon columns by clean-codon fraction. See `cdskit trimcodon -h`"
p_trimcodon = subparsers.add_parser(
    "trimcodon", help=help_trimcodon, parents=[p_version, p_infile, p_outfile, p_codon]
)
p_trimcodon.add_argument(
    "--min_clean_fraction",
    metavar="FLOAT",
    default=0.5,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Minimum fraction of sequences with a clean codon to retain a site. Clean codons contain no missing, ambiguous, or stop codon.",
)
p_trimcodon.add_argument(
    "--report",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Optional report output path. If PATH ends with ".json", JSON is written; otherwise tab-separated TSV is written.',
)
p_trimcodon.set_defaults(handler=command_trimcodon)


command_maxalign = lazy_command(
    command="maxalign", module_name="cdskit.maxalign", function_name="maxalign_main"
)

help_maxalign = "Removing sequences to maximize codon-based alignment area. See `cdskit maxalign -h`"
p_maxalign = subparsers.add_parser(
    "maxalign", help=help_maxalign, parents=[p_version, p_infile, p_outfile, p_threads]
)
p_maxalign.add_argument(
    "--mode",
    metavar="auto|exact|greedy|branch-and-bound",
    default="auto",
    type=str,
    required=False,
    action="store",
    choices=["auto", "exact", "greedy", "branch-and-bound"],
    help="default=%(default)s: Solver mode for maximizing alignment area.",
)
p_maxalign.add_argument(
    "--max_exact_sequences",
    metavar="INT",
    default=16,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Maximum input sequences for the dense exact solver.",
)
p_maxalign.add_argument(
    "--missing_chars",
    dest="missing_char",
    metavar="STR",
    default="-?.",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Characters treated as missing within a codon.",
)
p_maxalign.add_argument(
    "--keep_seq_name_regex",
    dest="keep",
    metavar="REGEX",
    default=[],
    type=str,
    required=False,
    action="store",
    nargs="+",
    help="default=%(default)s: Regex pattern(s) for sequence names that should not be dropped.",
)
p_maxalign.add_argument(
    "--max_removed",
    metavar="INT",
    default=None,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Maximum number of input sequences that can be removed in total.",
)
p_maxalign.add_argument(
    "--report",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Optional report output path. If PATH ends with ".json", JSON is written; otherwise tab-separated TSV is written.',
)
p_maxalign.set_defaults(handler=command_maxalign)


command_pad = lazy_command(
    command="pad", module_name="cdskit.pad", function_name="pad_main"
)

help_pad = "Making nucleotide sequences in-frame by head and tail paddings. See `cdskit pad -h`"
p_pad = subparsers.add_parser(
    "pad", help=help_pad, parents=[p_version, p_infile, p_outfile, p_codon, p_threads]
)
p_pad.add_argument(
    "-c",
    "--pad_char",
    dest="padchar",
    metavar="CHAR",
    default="N",
    type=str,
    required=False,
    action="store",
    choices=["N", "-"],
    help="default=%(default)s: A character to be used to pad when the sequence length is not multiple of three.",
)
p_pad.add_argument(
    "--drop_internal_stop",
    "--drop_pseudo",
    dest="nopseudo",
    metavar="yes|no",
    default=False,
    type=strtobool,
    help="default=%(default)s: Drop sequences with definite internal stops after padding; does not identify pseudogenes. --drop_pseudo is a compatibility alias.",
)
p_pad.add_argument(
    "-n",
    "--nopseudo",
    dest="nopseudo",
    action=DeprecatedStoreTrueAction,
    replacement="--drop_pseudo yes",
    help=argparse.SUPPRESS,
)
p_pad.add_argument(
    "--normalize_unknown",
    action="store_true",
    help="Convert X and x to N before padding.",
)
p_pad.set_defaults(handler=command_pad)
p_pad.add_argument(
    "--mode",
    choices=["min-stop", "preserve-frame"],
    default="min-stop",
    help="Minimize definite internal stops (default), or add only tail padding to preserve the supplied frame.",
)
p_pad.add_argument(
    "--report", default="", help="Optional padding provenance report (.json or .tsv)."
)


command_parsegb = lazy_command(
    command="parsegb", module_name="cdskit.parsegb", function_name="parsegb_main"
)

help_parsegb = "Converting the GenBank format. See `cdskit parsegb -h`"
p_parsegb = subparsers.add_parser(
    "parsegb", help=help_parsegb, parents=[p_version, p_outfile, p_threads]
)
p_parsegb.add_argument(
    "-s",
    "--seq_file",
    dest="seqfile",
    metavar="PATH",
    default="-",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Input sequence file. Use "-" for STDIN.',
)
p_parsegb.add_argument(
    "-if",
    "--in_seq_format",
    dest="inseqformat",
    metavar="STR",
    default="genbank",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Input sequence format for parsegb. Use "genbank" (or "gb").',
)
p_parsegb.add_argument(
    "--seq_name_format",
    dest="seqnamefmt",
    metavar="STR",
    default="organism_accessions",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Underscore-separated annotation keys for output IDs. "
    "Enclose a key containing underscores in brackets, such as [molecule_type]. "
    "Use --list_seq_name_keys to browse available values.",
)
p_parsegb.add_argument(
    "--list_seq_name_keys",
    dest="list_seqname_keys",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Listing the keys (and values) available for --seq_name_format.",
)
p_parsegb.add_argument(
    "--extract_cds",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Whether to extract the CDS feature.",
)
p_parsegb.add_argument(
    "--all_cds_dir",
    metavar="NEW_DIR",
    help="Stream every CDS into per-gene FASTA, raw copies and features.tsv in a new directory.",
)
p_parsegb.set_defaults(handler=command_parsegb)


p_concat = subparsers.add_parser(
    "concat",
    help="Concatenate aligned codon loci in manifest order",
    parents=[p_version],
)
p_concat.add_argument(
    "--taxa_tsv",
    required=True,
    help="TSV with a taxon column of unique FASTA IDs (first header word) in "
    "matrix row order. Unlisted IDs cause an error. Missing records are filled with gaps.",
)
p_concat.add_argument(
    "--genes_tsv",
    required=True,
    help="TSV with gene (unique name) and alignment (codon FASTA) columns in locus "
    "order. Relative alignment and optional backtrim_json paths resolve from this "
    "TSV's directory. Gaps must span whole codons.",
)
p_concat.add_argument(
    "--out_dir",
    required=True,
    help="Create a directory for alignment.fa, partitions.txt, partitions.tsv, "
    "coverage.tsv and sites.tsv. The directory must not already exist.",
)
p_concat.set_defaults(
    handler=lazy_command(
        command="concat", module_name="cdskit.concat", function_name="concat_main"
    )
)


command_printseq = lazy_command(
    command="printseq", module_name="cdskit.printseq", function_name="printseq_main"
)

help_printseq = "Print a subset of sequences with a regex. See `cdskit printseq -h`"
p_printseq = subparsers.add_parser(
    "printseq", help=help_printseq, parents=[p_version, p_infile, p_seqtype, p_threads]
)
p_printseq.add_argument(
    "-n",
    "--seq_name_regex",
    dest="seqname",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Name of the sequence to print. Regex is supported.",
)
p_printseq.add_argument(
    "--show_seq_name",
    dest="show_seqname",
    metavar="yes|no",
    default="yes",
    type=strtobool,
    required=False,
    action="store",
    help='default=%(default)s: Whether to show sequence name starting with ">". '
    '"no" prints sequences only.',
)
p_printseq.set_defaults(handler=command_printseq)

command_rmseq = lazy_command(
    command="rmseq", module_name="cdskit.rmseq", function_name="rmseq_main"
)

help_rmseq = "Removing a subset of sequences by using a sequence name regex and by detecting problematic sequence characters. See `cdskit rmseq -h`"
p_rmseq = subparsers.add_parser(
    "rmseq",
    help=help_rmseq,
    parents=[p_version, p_infile, p_outfile, p_seqtype, p_threads],
)
p_rmseq.add_argument(
    "--seq_name_regex",
    dest="seqname",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Names of sequences to remove. Regex is supported.",
)
p_rmseq.add_argument(
    "--problematic_chars",
    dest="problematic_char",
    default="NX-?",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Problematic characters considered by --problematic_percent. Without separator.",
)
p_rmseq.add_argument(
    "--problematic_percent",
    default=0,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Sequences containing >= this percentage of --problematic_chars are removed.",
)
p_rmseq.set_defaults(handler=command_rmseq)

command_split = lazy_command(
    command="split", module_name="cdskit.split", function_name="split_main"
)

help_split = "Splitting 1st, 2nd, and 3rd codon positions. See `cdskit split -h`"
p_split = subparsers.add_parser(
    "split", help=help_split, parents=[p_version, p_infile, p_outfile]
)
p_split.add_argument(
    "--prefix",
    default="INFILE",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Output prefix PATH. "
    "If this is INFILE and --out_file is set, --out_file is used as the prefix.",
)
p_split.set_defaults(handler=command_split)


command_degeneracy = lazy_command(
    command="degeneracy",
    module_name="cdskit.degeneracy",
    function_name="degeneracy_main",
)

help_degeneracy = (
    "Extracting aligned 0/2/3/4-fold degenerate sites. See `cdskit degeneracy -h`"
)
p_degeneracy = subparsers.add_parser(
    "degeneracy",
    help=help_degeneracy,
    parents=[p_version, p_infile, p_outfile, p_codon],
)
p_degeneracy.add_argument(
    "--prefix",
    default="INFILE",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Output prefix PATH. "
    "If this is INFILE and --out_file is set, --out_file is used as the prefix.",
)
p_degeneracy.add_argument(
    "--fold",
    metavar="INT",
    default=[0, 2, 3, 4],
    type=int,
    required=False,
    action="store",
    nargs="+",
    choices=[0, 2, 3, 4],
    help="default=%(default)s: Fold class(es) to write out.",
)
p_degeneracy.add_argument(
    "--report",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Optional report output path. If PATH ends with ".json", JSON is written; otherwise tab-separated TSV is written.',
)
p_degeneracy.set_defaults(handler=command_degeneracy)

command_stats = lazy_command(
    command="stats", module_name="cdskit.stats", function_name="stats_main"
)

help_stats = "Printing sequence statistics. See `cdskit stats -h`"
p_stats = subparsers.add_parser(
    "stats", help=help_stats, parents=[p_version, p_infile, p_threads]
)
p_stats.add_argument(
    "--mode",
    choices=["sequence", "alignment"],
    default="sequence",
    help="Sequence: aggregate DNA statistics; alignment: AMAS-compatible TSV.",
)
p_stats.add_argument(
    "--seq_type",
    choices=["dna", "aa"],
    default="dna",
    help="Input alphabet. aa requires --mode alignment; sites are not codons.",
)
p_stats.add_argument(
    "-o",
    "--out_file",
    dest="outfile",
    default="-",
    help="Output path; default: stdout. Alignment mode writes TSV.",
)
p_stats.add_argument(
    "--alignment_name",
    help="Name recorded for alignment statistics (default: input basename).",
)
p_stats.set_defaults(handler=command_stats)


p_asr = subparsers.add_parser(
    "asr",
    help="Export ancestral proteins and posterior probabilities from IQ-TREE.",
    parents=[p_version, p_codon],
)
p_asr.add_argument(
    "-s",
    "--seq_file",
    dest="seqfile",
    required=True,
    help="Aligned tip FASTA used by IQ-TREE.",
)
p_asr.add_argument(
    "--state", required=True, help="IQ-TREE .state file with AA or codon probabilities."
)
p_asr.add_argument(
    "--treefile", required=True, help="IQ-TREE .treefile matching --state."
)
p_asr.add_argument(
    "--rooted_tree",
    help="Rooted Newick with the same unrooted topology. Required for clade masks and branch IDs.",
)
p_asr.add_argument(
    "-o", "--out_dir", required=True, help="New directory for FASTA and TSV outputs."
)
selection = p_asr.add_mutually_exclusive_group()
selection.add_argument(
    "--nodes",
    help="Comma-separated IQ-TREE node names. Default: all fitted internal nodes.",
)
selection.add_argument(
    "--branches",
    help="Comma-separated numerical labels on the rooted tree, e.g. 12,14.",
)
p_asr.add_argument(
    "--include_tips",
    help="Comma-separated tip IDs to include in the alignment for plotting.",
)
p_asr.add_argument(
    "--mask",
    choices=("none", "csubst", "occupancy", "indel"),
    default="none",
    help="Site mask. Default: none. indel uses two-state parsimony.",
)
p_asr.add_argument(
    "--min_occupancy",
    type=finite_float,
    help="Minimum descendant occupancy for --mask occupancy (default 0.5).",
)
p_asr.add_argument(
    "--terminal_gaps",
    choices=("missing", "gap"),
    help="Terminal gaps in --mask indel (default missing).",
)
p_asr.set_defaults(
    handler=lazy_command(
        command="asr", module_name="cdskit.asr", function_name="asr_main"
    )
)

command_plot = lazy_command(
    command="plot", module_name="cdskit.plot", function_name="plot_main"
)

help_plot = (
    "Plot CDS summaries or nucleotide and protein alignments. See `cdskit plot -h`"
)
p_plot = subparsers.add_parser(
    "plot",
    help=help_plot,
    parents=[p_version, p_infile, p_viz_outfile, p_codon, p_threads],
)
p_plot.add_argument(
    "--seq_type",
    choices=("dna", "protein", "aa"),
    default="dna",
    help="Use protein for an amino-acid MSA.",
)
p_plot.add_argument(
    "--posterior_file", help="cdskit asr posterior.tsv.gz for a protein MSA."
)
p_plot.add_argument(
    "--aa_palette",
    choices=tuple(PALETTES),
    default=argparse.SUPPRESS,
    help=f"Amino-acid colors for CDS and protein MSAs (default {DEFAULT_PALETTE}). muted and vivid distinguish 20 residues. cdskit uses the original eight groups.",
)
p_plot.add_argument(
    "--reference", help="Protein FASTA ID for ungapped reference coordinates."
)
p_plot.add_argument(
    "--highlight_sites",
    help="Comma-separated 1-based reference positions, or alignment columns without --reference.",
)
p_plot.add_argument(
    "--hide_all_gap",
    action="store_true",
    help="Hide all-gap protein columns, retaining original coordinate labels.",
)
p_plot.add_argument(
    "--mode",
    metavar="summary|map|msa",
    default="summary",
    type=str,
    required=False,
    action="store",
    choices=["summary", "map", "msa"],
    help="Plot mode. Use summary or map for CDS quality, msa for aligned DNA or proteins.",
)
p_plot.add_argument(
    "--width",
    metavar="INT",
    default=1100,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Figure width in pixels.",
)
p_plot.add_argument(
    "--height",
    metavar="INT",
    default=780,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Figure height in pixels.",
)
p_plot.add_argument(
    "--format",
    metavar="pdf|svg|png",
    default="auto",
    type=str,
    required=False,
    action="store",
    dest="plotformat",
    choices=["auto", "pdf", "svg", "png"],
    help='default=%(default)s: Output format. "auto" infers from --out_file extension, otherwise defaults to PDF.',
)
p_plot.add_argument(
    "--row_height",
    metavar="INT",
    default=argparse.SUPPRESS,
    type=int,
    required=False,
    action="store",
    help="Row height in pixels for map or msa (DNA 18, protein 14). Protein letters and cell width scale with this value.",
)
p_plot.add_argument(
    "--label_width",
    metavar="INT",
    default=180,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Width reserved for sequence labels when --mode=map or --mode=msa.",
)
p_plot.add_argument(
    "--wrap",
    metavar="INT",
    default=60,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Number of alignment columns per MSA block. For DNA use a multiple of three.",
)
p_plot.add_argument(
    "--min_clean_fraction",
    metavar="FLOAT",
    default=0.5,
    type=finite_float,
    required=False,
    action="store",
    help="default=%(default)s: Minimum clean-codon fraction to show as the keep/remove cutoff. Clean codons contain no missing, ambiguous, or stop codon.",
)
p_plot.add_argument(
    "--title",
    metavar="STR",
    default="",
    type=str,
    required=False,
    action="store",
    help="default=%(default)s: Optional figure title.",
)
p_plot.add_argument(
    "--top_n",
    metavar="INT",
    default=0,
    type=int,
    required=False,
    action="store",
    help="default=%(default)s: Number of sequences to show in the ambiguous-codon bar chart for --mode=summary or --mode=map. Use 0 to hide it.",
)
p_plot.set_defaults(handler=command_plot)


command_codonstats = lazy_command(
    command="codonstats",
    module_name="cdskit.codonstats",
    function_name="codonstats_main",
)

help_codonstats = (
    "Printing codon-aware per-sequence and usage statistics. See `cdskit codonstats -h`"
)
p_codonstats = subparsers.add_parser(
    "codonstats", help=help_codonstats, parents=[p_version, p_infile, p_codon]
)
p_codonstats.add_argument(
    "--mode",
    metavar="summary|usage|both",
    default="summary",
    type=str,
    required=False,
    action="store",
    choices=["summary", "usage", "both"],
    help="default=%(default)s: Output summary table, aggregate codon usage table, or both.",
)
p_codonstats.set_defaults(handler=command_codonstats)


command_translate = lazy_command(
    command="translate", module_name="cdskit.translate", function_name="translate_main"
)

help_translate = (
    "Translating CDS nucleotide sequences to amino acids. See `cdskit translate -h`"
)
p_translate = subparsers.add_parser(
    "translate",
    help=help_translate,
    parents=[p_version, p_infile, p_outfile, p_codon, p_threads],
)
p_translate.add_argument(
    "--to_stop",
    metavar="yes|no",
    default="no",
    type=strtobool,
    required=False,
    action="store",
    help="default=%(default)s: Whether to stop translation at the first in-frame stop codon.",
)
p_translate.add_argument(
    "--codon_table_tsv",
    help="Translate in species groups using a species/genetic_code TSV and literal ID prefixes.",
)
p_translate.add_argument(
    "--species", help="Require one literal species prefix with --codon_table_tsv."
)
p_translate.add_argument(
    "--ambiguous_aa_as_x", action="store_true", help="Translate B/Z/J as X."
)
p_translate.add_argument(
    "--prepare_cds",
    action="store_true",
    help="Remove gaps, normalize unknown bases, and tail-pad incomplete codons.",
)
p_translate.set_defaults(handler=command_translate)
p_translate.add_argument(
    "--complete_cds",
    type=strtobool,
    default=False,
    metavar="yes|no",
    help="Explicitly validate a complete CDS, translate its initiator as M, and omit its terminal stop. Default no; does not infer CDS boundaries.",
)


command_validate = lazy_command(
    command="validate", module_name="cdskit.validate", function_name="validate_main"
)

help_validate = (
    "Validating aligned CDS quality and reporting issues. See `cdskit validate -h`"
)
p_validate = subparsers.add_parser(
    "validate", help=help_validate, parents=[p_version, p_infile, p_codon, p_threads]
)
p_validate.add_argument(
    "--report",
    metavar="PATH",
    default="",
    type=str,
    required=False,
    action="store",
    help='default=%(default)s: Optional report output path. If PATH ends with ".json", JSON is written; otherwise tab-separated TSV is written. Use "-" for TSV-only stdout (suppresses the summary).',
)
p_validate.add_argument(
    "--profile",
    choices=("quality", "dna", "protein", "codon"),
    default="quality",
    help="Strict FASTA artifact contract; quality preserves historical reporting.",
)
p_validate.set_defaults(handler=command_validate)


def main(argv=None):
    args = psr.parse_args(argv)
    if not hasattr(args, "handler"):
        psr.print_help()
        return 0

    try:
        from cdskit.command_paths import validate_command_paths

        validate_command_paths(args)
        args.handler(args)
    except Exception as e:
        if getattr(args, "debug", False):
            raise
        txt = str(e)
        if not txt:
            txt = e.__class__.__name__
        sys.stderr.write(txt.rstrip("\n") + "\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
