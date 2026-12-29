# cdskit aggregate

`cdskit aggregate` groups records by regular expression, a group table, or
both. By default it keeps the longest sequence in each group and preserves
its original ID.

## Example

### Command
```
cdskit aggregate --seq_file input.fasta --out_file output.fasta --expression ":.*" "\|.*"
```

### input.fasta
```
>seq1:1.length=30nt
ATGCTAAGCGGTAATCTAAGCGGTAATTGA
>seq1:2.length=27nt
ATGCTAAGCGGTAATCTAAGCGGTTGA
>seq1:3.length=33nt
ATGCAACTAAGCGGTAATCTAAGCGGTAATTGA
>seq2|1.length=45nt
ATGTCGGAATTGCGAGTAAGCACCAGCTTCTCAAAACCAAAATAA
>seq2|2.length=54nt
ATGTCGAGATCCCGAGAATTGCGAGTAAGCACCAGCTTCTCAAAACCAAAATAA
```

### output.fasta
```
>seq1:3.length=33nt
ATGCAACTAAGCGGTAATCTAAGCGGTAATTGA
>seq2|2.length=54nt
ATGTCGAGATCCCGAGAATTGCGAGTAAGCACCAGCTTCTCAAAACCAAAATAA
```

## Notes

- List patterns after a single `--expression`. Matches are removed from each
  ID in order. Here, `:.*` and `\|.*` reduce the IDs to `seq1` and `seq2`.
- `--mode longest` is currently the only selection mode. Ties retain the first
  record encountered in the input.
- With neither `--expression` nor `--group_table`, records pass through
  without aggregation.

## Protein-supported representatives

Use `--group_table groups.tsv` to supply explicit groups with the columns
`transcript_id` and `group_id`. Each transcript ID must occur once in the
table, and neither field may be empty. Every input ID must have a group
assignment after applying any `--expression` substitutions. For example, this
lets alternative ORFs with a `.cdskit-orf-N` suffix share the source
transcript's group. The representative FASTA retains the original ID.

Use `--hit_table hits.tsv` with `--expression`, `--group_table`, or both to
select representatives by protein homology. FASTA IDs must be unique and
nonempty. Add `--selection_report choices.tsv` to save the decisions. Both
the hit table and the optional report require file paths.

You can mix plain and gzip-compressed tables. For example, use
`--group_table groups.tsv --hit_table hits.tsv.gz --selection_report choices.tsv.gz`.
The `.gz` suffix compresses the report independently of the FASTA output.
If either input table is damaged, the command stops before writing FASTA
or replacing the report.

The hit table requires this header and 1-based inclusive protein coordinates.

```text
query_id	target_id	evalue	bitscore	query_start	query_end	query_length	target_start	target_end	target_length
```

These columns correspond to DIAMOND `blastp --outfmt 6 qseqid sseqid evalue bitscore
qstart qend qlen sstart send slen`. The query ID matches the FASTA ID. Compare
hits from the same search settings and database. A qualifying HSP has
E-value at most 1e-5 and covers at least 60% of both sequences.

The longest candidate remains the baseline. A qualifying alternative can
replace an unsupported baseline if all supported candidates share a near-best
target. For a supported baseline, an alternative must hit the baseline's best
target within a 1.10-fold margin of its own best bitscore, gain at least 10% in bitscore
on that target, and cover at least as much of the target. The report records
the baseline, selected sequence and evidence for every group.

With `--orf_transcripts transcripts.fa`, hit-based selection also checks the
shorter ORF against its source transcript. If both CDSs map uniquely in the
same orientation and the short CDS lies wholly within the baseline in the
same reading frame, the longer CDS is retained. A short CDS without a start
codon can also be held back when at least 98% of its codons match the baseline
exactly through a shared terminal stop. Use `--codon_table` to match the code
used for ORF extraction. Source transcript IDs match input CDS IDs after
removing any `.cdskit-orf-N` suffix. The report records either
`retain_inframe_containing_baseline` or `retain_shared_stop_baseline`.

## Citation

No separate method paper is designated for this utility. Report the CDSKIT
version, command and options; see [citing CDSKIT](https://github.com/kfuku52/cdskit/wiki#citing-cdskit).
