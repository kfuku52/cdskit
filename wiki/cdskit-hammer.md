# cdskit hammer

`cdskit hammer` removes sparsely occupied codon columns from an aligned CDS.
`--nail N` sets the minimum number of sequences that must translate to a
non-missing amino acid in a column. Translated `-`, `?`, `X`, and `*` do
not count as occupied. This translation-based rule differs from the strict
ACGT-only clean-codon rule used by `trimcodon`.

## Example

### Command
```
cdskit hammer --seq_file input.fasta --out_file output.fasta --nail 4
```

### input.fasta
```
>seq1
---ATGTAAATTATGTTGAAG---TGATGA---------
>seq2
---ATGTNAATTATGTTGAAG---TATTGA---------
>seq3
---ATGTGAATTATGTTGAAG---TATTGA---------
>seq4
---ATGTAAATT---TTGANG---TATTGATTTTCATCA
>seq5
---ATGTAAATTATGTTGANG---TATTGATTTTCATCA
>seq6
---ATGTAAATT---TTGANG---TATTGATTTTCATCA
```

### output.fasta
```
>seq1
ATGATTATGTTGTGA
>seq2
ATGATTATGTTGTAT
>seq3
ATGATTATGTTGTAT
>seq4
ATGATT---TTGTAT
>seq5
ATGATTATGTTGTAT
>seq6
ATGATT---TTGTAT
```

The fifth input codon column meets the threshold exactly. Four sequences
have `ATG` there, so the column is kept with gaps in `seq4` and `seq6`.

## Key options

- `--nail` accepts a positive integer (default `4`) or `all`. The threshold
  is capped at the number of input sequences.
- `--prevent_gap_only yes` (the default) can lower the threshold, even for
  `--nail all`, if a retained sequence would contain only gaps or missing
  bases. Use `--nail all --prevent_gap_only no` to require occupancy in
  every sequence.
- `--codon_table INT` selects the genetic code for translation (default `1`,
  the standard code).

Input must be an alignment of equal-length DNA sequences. The alignment
length, including gaps, must be divisible by three.

## References

Cite the method or resource actually used and report the CDSKIT version and
options.

- Fukushima K, Pollock DD (2023). Detecting macroevolutionary genotype–phenotype associations using error-corrected rates of protein convergence. *Nature Ecology & Evolution* 7:155–170. [Paper](https://doi.org/10.1038/s41559-022-01932-7) — Published CDSKIT workflow context; describes pad, mask, backtrim and hammer, not all later options.
