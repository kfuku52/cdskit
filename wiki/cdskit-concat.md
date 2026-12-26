# Concatenate codon alignments

Use one `taxon` column listing unique FASTA IDs in the desired matrix order,
including separate IDs for populations. In the gene manifest, supply unique
`gene` names and an `alignment` path relative to that manifest, in locus order.
Each aligned FASTA must have equal, nonempty, in-frame rows. Record IDs are
the first whitespace-delimited header field. Gaps must occupy entire codons.
The input alphabet is IUPAC DNA, `?` and `-`. An optional `backtrim_json`
column points to a successful, complete CDSKIT backtrim mapping report.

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
