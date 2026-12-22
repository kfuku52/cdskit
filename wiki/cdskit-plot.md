# cdskit plot

`cdskit plot` renders aligned CDS and protein data in three modes.

- `summary`: Alignment-level QC summary with a clean-fraction line, threshold overlay, stop-codon markers, and a keep/remove strip.
- `map`: Sequence-by-site codon-state map that highlights complete, missing, ambiguous, and stop codons.
- `msa` draws a nucleotide alignment with consensus codons, amino acids and frequency logos, or a protein alignment with optional site posteriors.

### Amino-acid colors

Both CDS and protein alignments default to `muted`. In `--mode msa`,
`--aa_palette` sets the amino-acid colors for the CDS rows, consensus and
frequency logos, or for the protein rows, legend and posterior bars.
Nucleotide colors stay the same.

| Palette | Use |
| --- | --- |
| `muted` (default) | Twenty low-saturation backgrounds with dark letters. Use this to distinguish alternatives within an amino-acid group. |
| `cdskit` | Original eight CDS property colors. For example, I, L and V share a color. White lines separate adjacent probabilities of the same color. See the posterior table to identify these alternatives. |
| `vivid` | Twenty high-contrast colors from the original protein plot, based on GeneGalleon's ggmsa LETTER palette with separate colors for P and Q. |

### Ancestral proteins

Use `--mode msa --seq_type protein` with a protein alignment. To show uncertainty,
pass the matching `--posterior_file` from [cdskit asr](https://github.com/kfuku52/cdskit/wiki/cdskit-asr).
Each ancestor cell shows the top amino acid over a stack of posterior probabilities.
Grey combines amino acids with less than 2% each. Hatching marks masked cells.
Rows without posteriors show observed amino acids in solid colors.

The protein view uses 9 pt letters in 10 by 14 pixel cells at 100 dpi.
Set `--row_height` to scale both the type and the cell dimensions.
Use `--wrap` to change the number of sites per block. A wider canvas
preserves cell dimensions even if the alignment is short.

`--highlight_sites` takes comma-separated, one-based alignment columns or,
with `--reference ID`, ungapped positions in that sequence. `--hide_all_gap`
hides columns containing only gaps in the displayed rows and preserves the
original coordinates. PDF output can span multiple pages. SVG and PNG use
one canvas. See the [working example](https://github.com/kfuku52/cdskit/wiki/cdskit-asr#example).

The default output format is PDF. Use `--format pdf|svg|png`, or let `--out_file` decide the format automatically from its filename extension.

## Examples

The images are saved previews of an illustrative eight-sequence alignment,
with custom figure dimensions. The commands below show the corresponding
modes; your own `alignment.fasta` determines the plotted values and labels.

### Summary plot

```bash
cdskit plot --seq_file alignment.fasta --mode summary --out_file qc-summary.pdf --min_clean_fraction 0.9
```

This mode is useful for choosing a clean-codon fraction threshold before trimming.

![cdskit plot summary](images/cdskit-plot-summary.png)

### Codon-state map

```bash
cdskit plot --seq_file alignment.fasta --mode map --out_file codon-map.svg --format svg --min_clean_fraction 0.9
```

This mode shows how each sequence behaves at each codon site and includes the keep/remove strip derived from the same clean-fraction threshold used by `trimcodon`.

![cdskit plot map](images/cdskit-plot-map.png)

### MSA view

```bash
cdskit plot --seq_file alignment.fasta --mode msa --out_file alignment-view.pdf --wrap 90
```

This mode draws the nucleotide alignment as codon-aware blocks. Each sequence row is split into amino-acid and codon panels, and the consensus plus AA-frequency logo are shown above the alignment. `--wrap` must be a multiple of three; the preview uses `90`, while the default is `60`.

The saved preview uses the original eight colors. Add `--aa_palette cdskit` to reproduce that scheme.

![cdskit plot msa with the original palette](images/cdskit-plot-msa.png)

## Common options

- `--out_file PATH`: Output plot path. Use `-` for standard output.
- `--format auto|pdf|svg|png`: Output format. If `auto` is used, the format is inferred from `--out_file`; otherwise PDF is used by default.
- `--width INT`, `--height INT`: Figure size in pixels.
- `--title STR`: Optional plot title.
- `--codon_table INT`: NCBI codon table ID.
- `--threads INT`: Number of worker threads for data preparation.

## Threshold-related options

- `--min_clean_fraction FLOAT`: Minimum fraction of sequences with a clean codon required to keep a codon site in `summary` and `map`.

A clean codon contains no missing character (`-`, `?`, or `.`), no ambiguous nucleotide (`N`, `R`, `Y`, etc.), and no definite stop codon under ordinary translation. For example, standard-code
`TAR` is a definite stop despite being ambiguous. Dual-coding A/C/G/T codons
remain clean despite their context-dependent termination.

## Layout options

- `--row_height INT` sets row height for `map` and `msa` (18 pixels for DNA, 14 for proteins).
- `--label_width INT`: Width reserved for sequence labels in `map` and `msa`.
- `--wrap INT` sets columns per block in `msa`. Only DNA requires a multiple of three.
- `--top_n INT`: Number of high-ambiguity sequences shown in the side bar chart for `summary` and `map`. The default is `0`, which hides the side chart.

## Input requirements

- All sequences must already be aligned.
- DNA is the default and requires sequence lengths divisible by three.
- Protein input requires `--mode msa --seq_type protein` or its `aa` alias.

## Notes

- `summary` and `map` are useful for alignment QC and trimming decisions.
- `msa` is designed for compact codon-aware visualization of moderate-length alignments.
- The plotting backend uses `matplotlib`, so PDF, SVG, and PNG output are available from the same command.

## Codon semantics

See [codon meaning and uncertainty](https://github.com/kfuku52/cdskit/wiki/codon-semantics) for definite versus
possible stops, dual-coding tables 27/28/31, overlapping ambiguity/stop counts,
and report compatibility. These rules describe sequence QC, not gene function.

## References

Cite the method or resource actually used and report the CDSKIT version and
options.

- Hunter JD (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering* 9:90–95. [Paper](https://doi.org/10.1109/MCSE.2007.55) — Plotting backend. The MSA logo shows amino-acid frequencies, not information content in bits.
