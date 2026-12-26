# Concatenate codon alignments

Use one `taxon` column listing unique FASTA IDs in the desired matrix order,
including separate IDs for populations. In the gene manifest, supply unique
`gene` names and an `alignment` path for each locus in order. Both `alignment`
and optional `backtrim_json` paths can be absolute or relative to this manifest.
Each FASTA must start with `>` and have equal, nonempty, in-frame rows.
The first word of each header is the record ID. Gaps must occupy entire
codons. The input alphabet is IUPAC DNA, `?` and `-`.

For pre-trim coordinates, set `backtrim_json` to the matching report from
`cdskit backtrim --mapping_report`. Otherwise leave the cell empty or omit
the column. The JSON object must have unique keys, `status` set to `"success"`,
`output_complete` set to `true` and `index_base` set to `0`. Both
`target_column_count` and the length of `selected_sites` must equal the
alignment's codon count. Source positions in `selected_sites` must increase
strictly from one entry to the next and fall between zero and
`source_column_count - 1`. Use JSON integers for the base, counts and positions.

A new output directory contains `alignment.fa`, IQ-TREE DNA gene partitions
in `partitions.txt`, inclusive nucleotide and codon ranges in `partitions.tsv`,
and a one-based `sites.tsv` mapping every matrix codon to its input alignment
column and its pre-trim column when supplied. Without a trimming report, source
coordinates refer to the supplied alignment. In `coverage.tsv`, absent records
have `present=0` and are filled with gaps. Supplied all-missing sequences retain
`present=1`; `nonmissing_nt` excludes N, ? and gaps. Unknown or repeated IDs
and partial codon gaps fail the operation before publication. The matrix is
transposed in bounded batches using temporary space in the output filesystem.

## Example with a missing locus

Run in a fresh directory. The manifests put B before A and the left locus
before the right. B has an explicit `NNN` record only in the left locus.

```sh
printf 'taxon\nB\nA\n' > taxa.tsv
printf 'gene\talignment\nleft\tleft.fa\nright\tright.fa\n' > genes.tsv
cat > left.fa <<'EOF'
>A
ATG
>B
NNN
EOF
cat > right.fa <<'EOF'
>A
GCT
EOF
cdskit concat --taxa_tsv taxa.tsv --genes_tsv genes.tsv --out_dir matrix
```

In `matrix/alignment.fa`, B keeps its `NNN` and receives three gaps for
the absent right locus.

```fasta
>B
NNN---
>A
ATGGCT
```

Both loci contribute zero observed bases for B. The `present` column in
`matrix/coverage.tsv` distinguishes the supplied record from the absent one.

```text
gene	taxon	present	aligned_codons	nonmissing_nt
left	B	1	1	0
left	A	1	1	3
right	B	0	1	0
right	A	1	1	3
```
