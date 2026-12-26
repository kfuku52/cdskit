# Shared workflow APIs

`cdskit validate --profile dna|protein|codon` applies strict streaming FASTA
artifact contracts. The default `quality` profile retains historical quality
reporting. Codon artifacts require equal aligned lengths and both aligned and
ungapped lengths divisible by three. `fasta_contract` exposes the same checks
for already-open gzip/archive streams.

For named FASTA inputs (`fasta` and `fasta-2line`), `util.read_seqs` and
`util.iter_seq_chunks` use `sequence_io.open_text`. It detects gzip and bzip2
from the first bytes, even on suffixless named pipes (FIFOs). Already-open
streams and stdin (`-`) must supply decompressed text. Both readers leave
these streams open.

For ordinary `.gz` text writes (`wt`), `sequence_io.open_text` makes the header
reproducible by setting `mtime` to zero and omitting the filename, including
any staging basename. Compressed bytes can vary across Python or zlib versions.

[cdskit label](https://github.com/kfuku52/cdskit/wiki/cdskit-label) exports
a TSV with `old_name` and `new_name` columns when you pass `--mapping_out PATH`.
Use `--mapping_in PATH` to apply a saved map. `label_mapping` also offers
deterministic bounded shortening that reserves existing short names.
Its `iter_fasta_headers` and `map_fasta_headers` helpers stream complete headers
without materializing sequence text, preserving descriptions and line endings.
The same TSV can be passed to NWKIT rename. A caller publishing paired FASTA
and tree outputs must validate their ID sets and publish both together.
Mapped IDs must remain unique, including IDs left untouched by a partial map.
Sequence IDs cannot contain whitespace that would change their FASTA meaning.
When clipping creates collisions, use `--unique yes` before exporting the map.

`sequence_selection` provides bounded record iteration, exact-ID selection and
the streaming FASTA tuple protocol. Ordering, duplicate rejection and missing-ID
checks are explicit; this does not replace a workflow's persistent sequence index.

GFF3/GTF attribute syntax, coding streams, ordered feature geometry, phase carry,
strand-aware indexed reconstruction and transcript/UTR coordinates are in
`gff_attributes`, `gff_attribute_syntax`, `coding_gff_stream`,
`gff_feature_structure`, `cds_features` and `transcript_coordinates`.
Embedded `##FASTA` ends feature parsing. Source-model admission and correction
decisions remain the caller's responsibility.
When a separate `stop_codon` annotation covers the next three exonic bases
after the CDS, `transcript_coordinates` starts the 3′ UTR after that stop.
This also covers a stop split across exons. The source CDS blocks retain
their annotated coordinates and phases.

On either strand, `transcript_coordinates.project` reuses an existing junction
when the gap between the projected UTR and the selected CDS exactly matches
a gap between adjacent donor exons. Even if the CDS boundary moved,
`new_junction` stays `False` and both `junction_motif` and `junction_canonical`
stay `None`. All other terminal gaps receive a motif audit, even a one-base gap.

`coordinates.trimmed_mapping` reuses the complete subsequence mapping kernel,
reports ambiguity, and accepts leftmost/unresolved/error policies.
`coordinates.pairwise_identity` uses only amino-acid sites observed in both
members of each pair. R and other clients can call both functions through
[JSON coordinate batches](#json-coordinate-batches). Packaged R coordinate
functions preserve intron phase and unresolved positional evidence.

`protein_similarity` exposes coverage, identity and phase-aware splice-junction
scores without selecting representative isoforms.
Identical-sequence shortcuts check the caller's actual alignment scores;
custom matrices, wildcards and gap rewards still use the supplied aligner.

`alignment_metrics` supplies basic alignment lengths and F3X4 frequencies with
explicit policies: U becomes T, an ambiguous triplet is omitted as a whole, and
unambiguous stops remain in the denominator. These are separate from codon-usage
statistics that omit stops.
Length summaries use constant auxiliary memory regardless of the record count.

`translate.coding_protein` preserves ordinary codon translation; it does not
infer complete-CDS initiation or termination. Use the explicit complete-CDS
translation API only with known CDS boundaries, especially for codes 27/28/31.

`localize_models.resolve_localize_model_path("latest")` resolves a published
checkpoint once per cache and records the selected release and checksum.
`latest_model.resolve` exposes the selection manifest and a configurable cache
namespace. Named model aliases keep their existing semantics. Offline reuse
verifies the selected artifact instead of silently selecting a different model.

For explicit model-family/feature-schema selection, pass `model_family` and `feature_schema` to `latest_model.latest_model` or `resolve`. Selector evidence is a JSON GitHub asset label containing these fields; absent evidence is never guessed from a filename. A frozen cache that differs from the requested selectors is rejected; use a distinct namespace for a distinct model contract.

## JSON coordinate batches

Run `python -m cdskit.coordinates request.json response.json` with two distinct
paths. The request is one UTF-8 JSON object with an optional byte order mark.
Keys must be unique in every object, including sequence IDs. On success the
command writes the JSON response atomically. An invalid request exits nonzero,
reports the problem on stderr and leaves the response path untouched.

### Mapping trimmed sites

Set `operation` to `"mapping"`. Both `trimmed` and `untrimmed` are required
objects keyed by ID. Each value is a flat array of scalar tokens or a single
string. A string such as `"AA"` counts as one token, as for a length-one R
vector. Arrays can include finite numbers and `null`. The optional `gap` token
defaults to `"04"` and is removed from both sides before matching.

```bash
cat > mapping.json <<'JSON'
{
  "operation": "mapping",
  "trimmed": {"a": ["A", "04", "C"], "b": "AA"},
  "untrimmed": {"a": ["A", "04", "G", "C"], "b": ["AA", "AA"]}
}
JSON
python -m cdskit.coordinates mapping.json mapped.json
```

The exact contents of `mapped.json` are

```json
{"a": {"status": "unique", "mapping": [1, null, 3]}, "b": {"status": "ambiguous", "mapping": [1]}}
```

Each trimmed ID gets one result. Positions count non-gap tokens in the
untrimmed sequence starting at 1. Trimmed gaps map to `null`. A missing
untrimmed ID acts like an empty array. If no complete match exists, the
status is `unmatched` and all positions are `null`. For multiple matches,
`ambiguity` selects `"leftmost"` (default), `"unresolved"` (all positions
`null`) or `"error"` (fail the batch). An empty `trimmed` object yields `{}`.

### Pairwise identity

Set `operation` to `"identity"`. Supply `sequences` as an object of equal-length
strings keyed by ID. Each entry in `pairs` must be an array of two string IDs.
For a single comparison use `[["a", "b"]]`. A request with `["ab"]` fails at
`pairs[0]`. Both `mode` (`"protein"` or `"cds"`) and `genetic_code` (a table ID
or name) are required. In `"cds"` mode the alignment length must be divisible
by three. CDSKIT translates uppercase A/C/G/T triplets with the selected code
and masks other triplets.

```bash
cat > identity.json <<'JSON'
{
  "operation": "identity", "mode": "protein", "genetic_code": 1,
  "sequences": {"a": "MAX", "b": "MCG", "x": "---"},
  "pairs": [["a", "b"], ["a", "missing"], ["x", "b"]]
}
JSON
python -m cdskit.coordinates identity.json identities.json
```

The exact contents of `identities.json` are

```json
[0.5, null, null]
```

Results follow pair order. Only sites with a canonical uppercase amino acid
in both sequences count. The first pair matches at one of two such sites.
A missing ID or no jointly observed sites gives `null`. Empty `pairs` yields `[]`.
