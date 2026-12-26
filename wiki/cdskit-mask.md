# cdskit mask

By default, `cdskit mask` masks codons that translate to `X`, stop codons,
and partial-gap codons. It replaces each whole triplet to preserve the
reading frame. Complete gap codons (`---`) remain gaps.

## Example

### Command
```
cdskit mask --seq_file input.fasta --out_file output.fasta
```

### input.fasta
```
>stop
---ATGTAAATTATGTTGAAG---
>ambiguous1
---ATGTNAATTATGTTGAAG---
>ambiguous2
---ATGT-AATTATGTTGAAG---
>all
---ATGTAAATT--GTTGANG---
```

### output.fasta
```
>stop
---ATGNNNATTATGTTGAAG---
>ambiguous1
---ATGNNNATTATGTTGAAG---
>ambiguous2
---ATGNNNATTATGTTGAAG---
>all
---ATGNNNATTNNNTTGNNN---
```

## Key options

- `--mask_char` accepts `N` (default) or `-`, producing `NNN` or `---` for
  each masked codon.
- `--ambiguous_codon yes|no` controls masking of codons that translate to
  `X` (`yes` by default). Under the standard code, `TNA` is masked but
  `GCN` is kept because it always encodes alanine.
- `--stop_codon yes|no` controls stop-codon masking (`yes` by default).
- `--preserve_terminal_stop yes|no` keeps a definite stop in the last codon
  before trailing complete gap codons when stop-codon masking is enabled
  (`no` by default). This keeps the original protein end for localization
  while allowing internal stops to be masked.
- `--codon_table INT` selects the genetic code (default `1`, the standard code).

Each DNA sequence must have a length divisible by three, including gaps.
Both `-` and `.` count as gaps. Partial-gap codons such as `AT-` are masked
even with `--ambiguous_codon no --stop_codon no`.

## References

Cite the method or resource actually used and report the CDSKIT version and
options.

- Fukushima K, Pollock DD (2023). Detecting macroevolutionary genotype–phenotype associations using error-corrected rates of protein convergence. *Nature Ecology & Evolution* 7:155–170. [Paper](https://doi.org/10.1038/s41559-022-01932-7) — Published CDSKIT workflow context; describes pad, mask, backtrim and hammer, not all later options.
