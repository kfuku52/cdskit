# Domain search and alignment

Put MAFFT on `PATH` for multiple sequence alignment and NCBI BLAST+ for domain
searches. Specify the input sequence type as `dna`, `codon`, or `aa`.
With `codon`, CDSKIT translates in the specified genetic code, aligns in amino
acid space, and maps the original codons back onto that alignment. CDS lengths
must be multiples of three. An optional `--aa_file` supplies existing
translations with matching IDs and residues, allowing `X` at masked sites.

```bash
cdskit align --seq_type dna --seq_file loci.fna --out_file loci.aln.fna
cdskit align --seq_type aa --seq_file family.faa --out_file family.aln.faa.gz
cdskit align --seq_type codon --seq_file family.fna --codon_table 1 \
  --out_file family.codon.aln.fna.gz --threads 8
```

For `codon` alignments, `--mask_codons` masks partial gaps, ambiguous
translations and stops as NNN before removing whole gap triplets. Both
standard and query-backbone strategies use the selected genetic code.

## Align independent families together

Repeat `--pair INPUT OUTPUT` with the standard strategy to reuse one CDSKIT
process. Each family is aligned independently and written in its own input
order. For example, with `first.fa` containing `>a` and `MKT` on separate
lines and `second.fa` containing `>b` and `MST`:

```bash
cdskit align --seq_type aa --pair first.fa first.aln.fa.gz --pair second.fa second.aln.fa.gz
```

The two single-record outputs decompress to the corresponding input records.
Add `--skip-singletons` to leave destinations untouched for inputs with
fewer than two records. Named files are required. Omit `-s`, `-o` and
`--aa_file`. If any alignment fails, none of the batch is published.

## Check FASTA output without MAFFT or BLAST+

`align` reads plain, gzip and bzip2 FASTA. End the output filename with
`.gz` for reproducible gzip or `.bz2` for bzip2. Other filenames and
`--out_file -` produce plain FASTA.

With a single record, you can check the bzip2 round trip using only CDSKIT.

```bash
printf '>sample\nACGT\n' > one.fa
cdskit align --seq_type dna --seq_file one.fa --out_file result.fa.bz2
cdskit align --seq_type dna --seq_file result.fa.bz2 --out_file -
```

The last command prints the original record to stdout.

```text
>sample
ACGT
```

For `align` and `rpsblast`, only one output can use stdout. A stdout write
or flush error leaves named outputs unchanged. A pipe may already have
received part of the output. Use a filename for `--manifest`.

## Search for conserved domains

`cdskit rpsblast` writes a headered BLAST TSV with one row per hit and an
explicit no-hit row for each remaining sequence. Coordinates are amino acid
positions for `aa` and `codon`. The `dna` mode uses `rpstblastn` with all six
frames and reports nucleotide coordinates and `qframe`. `--rps_mt_mode queries`
can improve throughput for batches with enough query sequences. For codon
input, `--ambiguous_aa_as_x` converts translated B, Z and J to X before
search. An ambiguous codon with a unique amino acid retains that amino acid.

```bash
cdskit rpsblast --seq_type codon --seq_file family.fna --threads 8 \
  --out_file family.domains.tsv --manifest family.domains.json
```

Use `--db_prefix` to select an existing BLAST profile database. By default
CDSKIT can use a bundled Pfam database or download and validate NCBI's
`Pfam_LE` distribution into `${XDG_CACHE_HOME:-$HOME/.cache}/cdskit/rpsblast`.
Set `--db_cache` to share a cache across jobs. Downloaders take a lock using
exclusive file creation, validate the database, and publish it with a rename
on the cache filesystem. Other workers reuse the published copy. Use
`--no_download` on nodes that cannot access the download server, or provide a
local archive as a `file://` URL through `--db_url`.

## Select and extend a backbone

```bash
cdskit align --strategy query_backbone --seq_type codon \
  --seq_file family.fna --query_type aa --query_file references.faa \
  --rpsblast_tsv family.domains.tsv --domain_manifest family.domains.json \
  --search_missing_domains --backbone_size 100 --threads 8 \
  --backbone_report backbone.tsv --column_map columns.tsv \
  --out_file family.aln.fna.gz
```

References already present with matching sequences enter the backbone first.
Other candidates are ranked by ordered domain-profile coverage. An optional
`--priority_tsv` with `gene_id` and integer `priority` takes precedence, with
lower values sorted first. An optional `--species_tsv` with `gene_id` and
`species` prioritizes representing distinct species. If the references have
no domain hits, selection uses these inputs and sequence IDs.

Complete precomputed results skip domain searches and can be used offline.
`--domain_manifest` verifies the input and table hashes, coordinate units,
E-value threshold and, for DNA, the genetic code. A separate reference or an
incomplete table requires `--search_missing_domains`.

New manifests (version 2) identify the database by component filenames and
SHA-256 digests, including the alias, listed volumes and shared indexes. A
copy with the same names and bytes can supply missing results. CDSKIT hashes
the components when writing a manifest or verifying a database for an
additional search. Keep the database stable for the duration of the command.
Supported aliases list local volumes and may reference local ID filter files.
Manifest creation rejects nested aliases and unsupported alias directives.

Version 1 manifests record sizes and modification times. When additional
results are requested, CDSKIT searches all candidates and references against
the selected database and uses those results for the alignment. The saved
TSV stays available for reuse. Without a manifest, CDSKIT searches only the
missing sequences and the caller is responsible for database consistency.

Set `--search_translated` to derive domain evidence automatically for DNA. To skip selection and reuse a pre-aligned
backbone, supply `--backbone_file` in the alignment alphabet (AA for codon).

MAFFT adds remaining sequences while retaining insertion columns. Output IDs,
residues and codons are checked. In `--column_map`, an empty backbone column
marks an insertion. The map uses amino acid columns for codon alignments.
