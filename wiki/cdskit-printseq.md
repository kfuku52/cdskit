# cdskit printseq

`cdskit printseq` writes records whose sequence IDs fully match a regular
expression to standard output.

## Example

### Command
```
cdskit printseq --seq_file input.fasta --seq_name_regex 'seq_[AG]' > output.fasta
```

### input.fasta
```
>seq_A
AAAAAAAAAAAA
>seq_T
TTTTTTTTTTTT
>seq_G
GGGGGGGGGGGG
>seq_C
CCCCCCCCCCCC
```

### output.fasta
```
>seq_A
AAAAAAAAAAAA
>seq_G
GGGGGGGGGGGG
```

## Notes

- The regex must match the entire ID (the first word of a FASTA header).
  Omitting `--seq_name_regex` uses an empty pattern, so none of the IDs
  above match. Use `--seq_name_regex '.*'` for all records or
  `--seq_name_regex '.*kinase.*'` for a substring.
- `--show_seq_name yes` (default) prints `>` and the ID without the rest of
  the description. Use `--show_seq_name no` for sequence strings alone.
- This command has no `--out_file` option; redirect standard output as shown
  above when a file is required.

## Citation

No separate method paper is designated for this utility. Report the CDSKIT
version, command and options; see [citing CDSKIT](https://github.com/kfuku52/cdskit/wiki#citing-cdskit).
