# cdskit filter

`cdskit filter` removes CDS records that fail quality checks before resolving
duplicate IDs.

## Example

Save these records as `input.fasta`.

```fasta
>geneA
ATGTAACCCTTTGGG
>geneA
ATGAAA
>geneA
ATGCCCGGG
>geneB
ATGNNN
```

```bash
cdskit filter \
  --seq_file input.fasta \
  --out_file filtered.fasta \
  --drop_internal_stop yes \
  --min_clean_codon_fraction 0.8 \
  --dedup keep-longest \
  --report filter.json
```

The 15-base `geneA` record meets the 0.8 threshold but fails the internal
stop check because of `TAA`. Only one of the two codons in `geneB` is clean,
so it falls below the threshold. Of the two passing `geneA` records,
`keep-longest` keeps the 9-base sequence and drops the 6-base duplicate.

### filtered.fasta

```fasta
>geneA
ATGCCCGGG
```

### Selected fields from filter.json

IDs can repeat. One `geneA` record was kept and two were dropped.

```json
{
  "num_input_sequences": 4,
  "num_output_sequences": 1,
  "num_dropped_sequences": 3,
  "kept_ids": ["geneA"],
  "dropped_ids": ["geneA", "geneA", "geneB"],
  "drop_counts_by_reason": {
    "non_triplet": 0,
    "internal_stop": 1,
    "clean_codon_fraction": 1,
    "duplicate": 1
  }
}
```

## What can be filtered

CDSKIT checks sequence length, internal stops and the fraction of clean
codons. A clean codon has three unambiguous bases (A, C, G or T) and is
not a definite stop under ordinary translation. Missing characters (`-`,
`?`, `.`) and ambiguous bases such as `N` make a codon unclean. A dual-coding
A/C/G/T codon counts as clean and is also reported as context-dependent.

## Key options

- `--drop_non_triplet yes|no` defaults to `yes`, which drops sequences whose
  length is not divisible by three.
- `--drop_internal_stop yes|no` drops sequences with internal in-frame stops
  when set to `yes`. The default is `no`.
- `--min_clean_codon_fraction FLOAT` sets the minimum fraction of clean codons
  from 0 to 1. The default is `0.5`.
- `--dedup` keeps all passing records by default (`no`). For each ID,
  `keep-first` keeps the first passing record and `keep-longest` keeps the
  longest passing record. The first wins a tie.
- `--report PATH` writes JSON if the path ends in `.json` and TSV otherwise.
  By default, CDSKIT writes no report.

## TSV report format

TSV reports use schema version 2. Every row starts with `schema_version` and
`section`. Use `summary` for run settings/counts, `id_set` for kept or dropped
ID lists, `drop_reason` for per-reason counts, and `sequence` for one row per
input record. List-valued cells such as `ids` and `drop_reasons` contain compact
JSON arrays.

## Notes

The input must be DNA. Filtering removes whole records and preserves all
alignment columns.

## Codon semantics

See [codon meaning and uncertainty](https://github.com/kfuku52/cdskit/wiki/codon-semantics) for definite versus
possible stops, dual-coding tables 27/28/31, overlapping ambiguity/stop counts,
and report compatibility. These quality checks do not establish gene function.

## Citation

No separate method paper is designated for this utility. Report the CDSKIT
version, command and options as described in [citing CDSKIT](https://github.com/kfuku52/cdskit/wiki#citing-cdskit).
