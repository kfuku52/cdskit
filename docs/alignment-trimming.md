# Alignment trimming

Use `cdskit trim` on a single aligned FASTA. Input and output can be gzip
compressed. Use `-` for stdin or stdout and a file for the optional site log.

```sh
cdskit trim --seq_type codon -s family.fa.gz --mode gappy --gaps 0.90 --log sites.log -o retained.fa.gz
cdskit trim --seq_type aa -s proteins.fa --mode automated1 --threads 4 -o retained.faa
```

- `gappy` removes sites at or above the missing fraction (default 0.90).
  Missing characters are `- ? * X` and ambiguous IUPAC states (including B/Z/J for proteins and N/R/Y for nucleotides), ignoring case.
  Fractions are rounded to four decimals. `smart-gap` estimates the threshold
  from changes in the cumulative distribution of the gappiest half of
  distinct fractions. Removing one nucleotide removes its entire codon.
  The optional ClipKIT-style log gives one-based position, keep/trim,
  site class and missing fraction, one line per original site.
- `automated1` selects a gap-histogram cutoff or adds pair-weighted
  BLOSUM62 conservation and contiguous block filtering, following the
  protein workflow of trimAl 1.5.1. Codon mode scores translated residues
  under `--codon_table` (default 1) and retains the original triplets.
  All-gap output rows are excluded. The pair scan is quadratic in taxa.
  Workers stream pair weights in bounded batches.
- The supported scope is aligned proteins and in-frame CDS. Use
  `trimcodon` for a clean-codon fraction. Empty alignments, duplicate IDs,
  mismatched widths and all-column removal fail before publishing results.

For many small alignments, repeat `--pair INPUT OUTPUT` on one command
instead of `-s` and `-o`. Each pair is processed separately in order. The
batch publishes all files together after every alignment passes. Use a
separate invocation for each family requiring a site log.

Use a C++17 compiler for source installs. After editing the scoring
kernel, rebuild the extension before importing it. The implementation uses
CDSKIT and Biopython. No external trimmer is invoked.

## Final alignment coordinates

For gappy and smart-gap codon trimming, `--min_codon_count 4` applies the
same occupancy and threshold relaxation as `hammer --nail 4` after the gap
mask. Set `--codon_table` for translation. `--drop_empty_rows` then removes
fully missing sequences. In protein mode this keeps sequences with at least
one standard amino acid or B, Z or J. `--excluded_rows FILE` records each
dropped ID and reason. Removing all columns or all requested rows fails.

`--column_map FILE` writes a TSV with `original_position` and `final_position`.
Both are one-based, measured in bases for codon input. The final position is
blank for removed columns. The existing `--log` describes only the gap filter.
Named reports require single-alignment mode.

## Example of trimming a whole codon

At base 6, one of two sequences has `N`. The missing fraction equals the
cutoff of 0.5, so `gappy` removes bases 4–6 from both sequences.

```sh
cat > codons.fa <<'EOF'
>A
ATGGCTAAA
>B
ATGGCNAAG
EOF
cdskit trim --seq_type codon --mode gappy --gaps 0.5 -s codons.fa \
  -o trimmed.fa --log sites.log --column_map columns.tsv
```

The resulting `trimmed.fa` contains both flanking codons.

```fasta
>A
ATGAAA
>B
ATGAAG
```

Lines 4–6 of `sites.log` show why even the two fully observed bases disappear.

```text
4 trim constant 0.0
5 trim constant 0.0
6 trim other 0.5
```

In `columns.tsv`, bases 4–6 have a blank `final_position`. The last three
rows map each remaining `original_position` to its new `final_position`.

```text
7	4
8	5
9	6
```
