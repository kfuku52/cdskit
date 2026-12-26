# cdskit stats

`cdskit stats` reports aggregate nucleotide sequence statistics by default
(`--mode sequence`). Use `--mode alignment` for AMAS-compatible TSV summaries
of DNA or protein alignments. `--seq_type` defaults to `dna`. Only alignment
mode accepts `aa`. `--threads` controls parallel work in sequence mode.
Alignment summaries run serially.

In both modes, the shared reader accepts plain, gzip-compressed (`.gz`), and
bzip2-compressed (`.bz2`) FASTA files directly via `--seq_file PATH`. Standard
input (`--seq_file -`, the default) expects text. `--in_seq_format` accepts
Biopython SeqIO format names and defaults to `fasta`.

Results go to standard output by default (`--out_file -`) and logs to standard
error. `--out_file PATH` saves results atomically. Input and output paths must
differ.

## Examples

### Command
```
cdskit stats --seq_file input.fasta
```

### input.fasta
```
>seq1
ACGTacgtNN--
>seq2
GGCC
```

### stdout
```
Number of sequences: 2
Total length: 16
Total softmasked length: 4
Total N length: 2
Total gap (-) length: 2
GC content: 50.0%
```

Lowercase characters count as soft-masked. The N count includes both `N` and
`n`. GC percentage uses total sequence length, including ambiguous bases and
gaps. Use `--out_file` or redirect standard output to save the summary.

## Alignment mode

Since version 0.31.0, CDSKIT can summarize one alignment as a rectangular TSV
without requiring AMAS. This mode does not perform concatenation, conversion,
trimming, or per-taxon reporting.

### DNA alignment from a gzip file

Use `--alignment_name` to override the input basename. The `cut` command
shows selected columns from the full report.

```bash
gzip -c > dna.fasta.gz <<'EOF'
>a
AATT
>b
AATT
>c
GACT
>d
GA--
EOF
cdskit stats --mode alignment --seq_file dna.fasta.gz --seq_type dna \
  --alignment_name demo --out_file dna.tsv
cut -f1-3,8,10-12 dna.tsv
```

```tsv
Alignment_name	No_of_taxa	Alignment_length	Proportion_variable_sites	Proportion_parsimony_informative	AT_content	GC_content
demo	4	4	0.5	0.25	0.75	0.25
```

Sites 1 and 3 vary. Only site 1 is parsimony-informative.

To read the same alignment from stdin, pipe the decompressed text. The result
matches `dna.tsv` except that `Alignment_name` is `-` instead of `demo`.

```bash
gzip -cd dna.fasta.gz | cdskit stats --mode alignment --seq_type dna > stdin.tsv
```

### Protein alignment

```bash
printf '>p1\nMKT\n>p2\nMRT\n' > proteins.fasta
cdskit stats --mode alignment --seq_file proteins.fasta --seq_type aa > proteins.tsv
cut -f1-3,11-12 proteins.tsv
```

```tsv
Alignment_name	No_of_taxa	Alignment_length	AT_content	GC_content
proteins.fasta	2	3	NA	NA
```

### Output and AMAS compatibility

DNA output has the AMAS `summary` column names, order, character counts, and
numeric rounding. Protein output additionally includes `AT_content` and
`GC_content` as `NA`, so consumers selecting a common schema can read both modes.
The one-table output does not add `schema_version` or `section` columns.

The summary columns are `Alignment_name`, `No_of_taxa`, `Alignment_length`,
`Total_matrix_cells`, `Undetermined_characters`, `Missing_percent`,
`No_variable_sites`, `Proportion_variable_sites`, `Parsimony_informative_sites`,
`Proportion_parsimony_informative`, `AT_content`, and `GC_content`, followed by
per-character counts. `Alignment_name` defaults to the input basename
(`-` for stdin).

- Length and site counts are nucleotide or amino-acid positions, not codons.
  DNA length need not be a multiple of three. Matrix cells = taxa × length.
- Missing characters are `X N O - ?` for DNA and `X . * - ?` for proteins.
  Missing percentage uses all matrix cells and is rounded to
  three decimals. Other ambiguity codes are not counted as missing.
- Variable sites have at least two distinct unambiguous states. Informative
  sites have at least two states each observed in at least two taxa. Only
  `A C G T` (DNA) or the standard 20 amino acids count as states. Ambiguous
  and missing characters are excluded without removing the whole column.
  Site proportions use the full alignment length and three-decimal rounding.
- **GC is an AMAS compatibility statistic on a 0–1 scale, not a pooled GC
  percentage.** Per taxon, AT = `(A+T+W)/(A+T+W+G+C+S)`, rounded to three
  decimals. These AT values are averaged and rounded again. GC = `1−AT`,
  rounded to three decimals. Taxa without any ATW/GCS contribute AT=0.
  An entirely missing DNA alignment therefore reports AT=0 and GC=1.
  This inherited convention must not be interpreted as measured 100% GC.
  Use `codonstats` for per-CDS GC/GC1/GC2/GC3 with its separately documented
  denominator, rather than interpreting this compatibility field as that metric.

Lowercase is normalized to uppercase. The accepted DNA alphabet is
`ACGTKMRYSWBVHDXNO-?`. The accepted protein alphabet is
`ACDEFGHIKLMNPQRSTVWYBJZX.*-?`. Empty alignments, zero-length sequences,
unequal lengths, empty or duplicate record IDs, and other characters are rejected.
These checks deliberately avoid AMAS behavior that can silently overwrite
duplicate taxa or proceed with invalid alignments. FASTA IDs follow SeqIO's
first-whitespace-delimited token convention.

Definitions were checked against the upstream
[AMAS implementation](https://github.com/marekborowiec/AMAS/blob/9ffc9d688bdb701847be931c2e107d9831caa129/amas/AMAS.py).
Repository-owned DNA/protein fixtures include saved AMAS reference outputs.
Tests do not install or run AMAS. CDSKIT implements the statistics independently.

## References

Cite the method or resource actually used and report the CDSKIT version and
options.

- Borowiec ML (2016). AMAS: a fast tool for alignment manipulation and computing of summary statistics. *PeerJ* 4:e1660. [Paper](https://doi.org/10.7717/peerj.1660) — Cite when using AMAS-compatible alignment statistics. CDSKIT computes these independently without running AMAS.
