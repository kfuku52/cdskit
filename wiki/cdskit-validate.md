# cdskit validate

`cdskit validate` summarizes CDS alignment quality by default. Strict profiles
check FASTA input and return exit status 1 on a validation error.

## Example

Run these commands in an empty directory. Both records contain valid DNA,
but `short` has only two bases.

```bash
printf '>ref\nATG\n>short\nAT\n' > alignment.fasta
cdskit validate --seq_file alignment.fasta --profile dna
cdskit validate --seq_file alignment.fasta --profile codon || echo "$?"
cdskit validate --seq_file alignment.fasta --codon_table 1 --report validate.json
```

The `dna` check succeeds with exit status 0. The `codon` check exits with 1,
so the shell prints `1`. Look for this diagnostic on stderr.

```text
Codon FASTA is not an alignment: alignment.fasta, record 'short' at header line 3 has length 2, expected 3
```

The last command uses the default `quality` profile. It exits with 0, prints
a summary and writes `validate.json` with `"aligned": false` and
`"non_triplet_ids": ["short"]`.

## Strict FASTA checks

All strict profiles require nonempty sequences and check the alphabet.
`codon` also requires equal aligned lengths and checks that both aligned
and ungapped lengths are divisible by three. Ungapped lengths exclude
`-`, `?` and `.`.

For an empty sequence or a length error, look for the record's header line.
For an alphabet error, the line points to the first offending sequence line,
and the sorted symbols cover the entire input. Line numbers start at 1 and
include blank lines. The ID is the first word after `>`, shortened to 80
characters plus `...` for long IDs.

## Quality checks

- Whether all sequence lengths are identical (`aligned`).
- Sequence lengths that are not multiples of three.
- Duplicate sequence IDs.
- Gap-only sequences.
- Sequences containing internal stop codons.
- Ambiguous codons and ambiguous-codon rate.

## Key options

- `--profile quality` generates the summary and optional report. The strict
  `dna`, `protein`, and `codon` profiles validate FASTA input and signal success
  or failure through the exit status.
- `--codon_table INT` selects the NCBI codon table for internal stop checks.
- `--report PATH` saves an optional quality report (`.json` or tab-separated text).
  No report file is produced unless this option is specified. Use `--report -`
  to write only the TSV report to standard output (CDSKIT >=0.31.7).

## TSV report format

TSV reports use schema version 2 and begin with `schema_version` and `section`.
`summary` rows contain counts and rates; `id_set` rows contain compact JSON
arrays for each category of affected sequence IDs.

## Notes

- The quality profile prints a summary to standard output unless you use
  `--report -`. Saving a report to a named file still prints the summary.
  Successful reporting exits with status 0 even when QC issues are found.
  Inspect the report fields to decide whether an alignment meets your criteria.
- `--report -` suppresses the human-readable summary so stdout contains one
  rectangular TSV. Runtime logs remain on stderr. In versions through 0.31.6,
  this option mixed the summary and TSV; use a named report file on those versions.
- `ambiguous_codon_rate` is a 0–1 ratio: ambiguous complete codons divided by
  evaluable complete codons (excluding codons with `-`, `?`, or `.`). A zero
  denominator reports 0. `gap_only_ids` also includes all-N/all-X sequences,
  not just literal dashes.
- This command does not modify input sequences.

## Codon semantics

See [codon meaning and uncertainty](https://github.com/kfuku52/cdskit/wiki/codon-semantics) for definite versus
possible stops, dual-coding tables 27/28/31, overlapping ambiguity/stop counts,
and report compatibility. These rules describe sequence QC, not gene function.

## Citation

No separate method paper is designated for this utility. Report the CDSKIT
version, command and options; see [citing CDSKIT](https://github.com/kfuku52/cdskit/wiki#citing-cdskit).
