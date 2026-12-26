# cdskit label

`cdskit label` edits IDs without changing the sequences or their order.
In FASTA, the ID is the first word after `>`. It ends at the first whitespace,
so `--replace_chars` cannot replace spaces in the description.

## Example

Save these records as `input.fasta`.

```fasta
>gene|A.v1 first copy
ATGAAA
>gene/A.v2 second copy
ATGCCC
>gene_A_1 reference
ATGGGT
```

```bash
cdskit label \
  --seq_file input.fasta \
  --out_file labeled.fasta \
  --replace_chars '|/--_' \
  --clip_len 8 \
  --unique yes \
  --mapping_out names.tsv
```

CDSKIT replaces `|` and `/` with `_`, then clips the first two IDs to `gene_A.v`.
The third record already uses `gene_A_1`, so `--unique yes` shortens the
shared ID to fit `_2` and `_3` within eight characters.

### labeled.fasta

```fasta
>gene_A_2
ATGAAA
>gene_A_3
ATGCCC
>gene_A_1 reference
ATGGGT
```

### names.tsv

The tab-separated map lists every ID in input order, including unchanged IDs.

```tsv
old_name	new_name
gene|A.v1	gene_A_2
gene/A.v2	gene_A_3
gene_A_1	gene_A_1
```

## Reuse the mapping

Apply the saved names to the original input. Mapping alone preserves FASTA
descriptions. Replacement, clipping and suffixing clear the description
whenever they change an ID.

```bash
cdskit label --seq_file input.fasta --mapping_in names.tsv --out_file mapped.fasta
```

### mapped.fasta

```fasta
>gene_A_2 first copy
ATGAAA
>gene_A_3 second copy
ATGCCC
>gene_A_1 reference
ATGGGT
```

## Key options

Reordering the flags does not change the order of these steps.

1. `--mapping_in PATH` renames matching IDs and leaves unmatched IDs alone.
   The TSV must have exactly two columns, `old_name` then `new_name`, each
   with unique, nonempty values.
2. `--replace_chars FROM--TO` replaces each character in `FROM` with the single
   character `TO`. Quote the rule to protect shell characters such as `|`.
   By default, no characters are replaced.
3. `--clip_len INT` limits ID length to a positive number of characters.
   The default `0` disables clipping.
4. `--unique yes` adds suffixes to every copy of a duplicate ID in input
   order, starting at `_1` and skipping names already taken. The suffix must
   fit within any length limit. The default is `no`.
5. `--mapping_out PATH` exports original IDs and final IDs. Original IDs
   must be unique for export.

The aliases `--mapping-in` and `--mapping-out` also work. Both mapping options
require TSV paths and reject `-`. Export also requires a named `--out_file`.
Keep outputs separate from each other and from inputs. With either mapping
option, final IDs must be unique, nonempty and free of whitespace.

`--seq_type dna|protein|auto` defaults to `auto`. Label editing runs serially
and has no `--threads` option. CDSKIT reports replacement, clipping and
duplicate counts on standard error when you enable those operations.

## Citation

No separate method paper is designated for this utility. Report the CDSKIT
version, command and options as described in [citing CDSKIT](https://github.com/kfuku52/cdskit/wiki#citing-cdskit).
