# cdskit asr

Read an IQ-TREE `.state` file, the matching `.treefile` and the aligned
FASTA used for reconstruction. The command exports ancestral proteins
directly, without invoking IQ-TREE or CSUBST. It does not fit a tree or
reconstruct sites omitted from the input alignment.

## Example

This synthetic example has four tips and three columns. Run it in an empty
directory. In your own analysis use files from the same IQ-TREE run.

```bash
python - <<'PY'
from pathlib import Path
Path("tips.fa").write_text(">a\nA-A\n>b\nA--\n>c\nAAA\n>d\nAAA\n")
Path("fit.treefile").write_text("((a,b)N1,c,d)N2;\n")
Path("root.nwk").write_text("((a,b),(c,d));\n")
aa = "ACDEFGHIKLMNPQRSTVWY"
with open("fit.state", "w") as out:
    print("Node", "Site", "State", *("p_" + a for a in aa), sep="\t", file=out)
    for node in ("N1", "N2"):
        for site in range(1, 4):
            pp = {"M": 0.6, "F": 0.4}
            print(node, site, "M", *(pp.get(a, 0) for a in aa), sep="\t", file=out)
PY
cdskit asr -s tips.fa --state fit.state --treefile fit.treefile \
  --rooted_tree root.nwk --nodes N1 --include_tips a --mask csubst -o export
cdskit plot --mode msa --seq_type protein -s export/alignment.fa \
  --posterior_file export/posterior.tsv.gz --reference a --highlight_sites 2 -o msa.pdf
```

`export/alignment.fa` contains the observed reference and masked ancestor.
At column 2 only the sister clade has data. At column 3 both tip a and
the sister clade have data, so the site passes. Reference position 2
highlights column 3 in the PDF.

```text
>a
A-A
>N1
M-M
```

## Input and selection

- `--state` accepts tab-separated IQ-TREE output (also gzip). The first
  three columns must be Node, Site and State, followed by named probability
  columns for all 20 amino acids or all sense codons of `--codon_table`
  (default 1). For codons, provide aligned nucleotides. Each site spans a
  triplet. Synonymous probabilities are summed and normalized for rounding
  before selecting the highest-probability amino acid. Ties follow
  `ACDEFGHIKLMNPQRSTVWY` order. The original State is reported separately.
- Select comma-separated IQ-TREE names with `--nodes` or CSUBST-style
  numerical labels with `--branches`. By default all fitted internal nodes
  are exported. For large files select just the nodes needed to limit memory.
  `--include_tips` adds comma-separated FASTA IDs to the plotted alignment.
- For branch IDs or masking, pass `--rooted_tree` with a bifurcating root,
  the same tip IDs and the same unrooted topology. Vertices are matched by
  their incident sets of tips. Numerical labels are zero-based ranks of
  descendant bit sets, with the alphabetically first tip at the low bit.
  An added drawing root has no inferred state. A named, fitted binary root
  must stay on its original edge.

## Site masks

Each mask decides which positions appear in the protein. None changes the
underlying amino-acid posterior. An unknown IQ-TREE state or a zero posterior
always leaves a gap. For proteins, gaps, X, ?, and * count as missing.
In codon input, triplets made entirely of N and its alias X provide no
evidence of presence. Partially informative ambiguities such as ATN can
support presence even when translated to X for display.

| `--mask` | Rule |
| --- | --- |
| `none` (default) | Apply no additional mask. |
| `csubst` | For a non-root ancestor, count each child clade and each sister clade with at least one observed tip at the site. Require at least two such clades. |
| `occupancy` | Require at least `--min_occupancy` of descendant tips to have data (default 0.5). |
| `indel` | Infer presence and absence by binary parsimony on the whole tree, with one change per gain or loss. Retain sites with descendant data where presence costs strictly less than absence. |

For `indel`, `--terminal_gaps missing` (default) treats gaps outside the
observed tip span as unknown. Use `--terminal_gaps gap` to count these
as absences. A positive `indel_margin` is the extra parsimony cost of
absence. Ties are masked. This is a sitewise criterion. It does not model
indel lengths, determine protein boundaries or identify targeting peptides.

## Output

Choose a new directory with `-o`. The command writes five files together.

| File | Contents |
| --- | --- |
| `alignment.fa` | Selected ancestors with gaps and any requested tips, in the original alignment coordinates. |
| `ancestors.fa` | Ungapped ancestral amino acids. Fully masked ancestors are omitted from this file only. |
| `posterior.tsv.gz` | One row per selected ancestor and site, including masked sites. `site` is the one-based alignment column. `position` indexes the ungapped output, or NA. Includes the emitted residue, IQ-TREE state, mask reason, occupancy, group count, indel margin, top two amino acids and all 20 probabilities. |
| `summary.tsv` | Length, mask settings, mean maximum posterior, uncertainty counts and sum of one minus maximum posterior across retained sites. These statistics condition on the alignment, fitted model and chosen mask. |
| `node_map.tsv` | IQ-TREE names, numerical labels when a rooting is supplied, and selection flags. |

Use [cdskit plot](https://github.com/kfuku52/cdskit/wiki/cdskit-plot) to display the probabilities. A high
amino-acid posterior alone gives no probability that the site was present.
