# Changelog

This project follows semantic versioning. Deprecated CLI spellings remain
available for at least the 0.24 release series and print their canonical
replacement to standard error.

## Unreleased

## 0.38.17 — 2026-12-30

- Run independent standard alignments in one `align` call with repeated
  `--pair INPUT OUTPUT` options. Use `--skip-singletons` to omit families
  with fewer than two sequences. A failed batch leaves previous outputs intact.

## 0.38.16 — 2026-12-29

- Read gzip-compressed hit and group tables in `aggregate` and write compressed
  selection reports. Damaged input leaves existing outputs intact.
- Support `.gz` files in shared TSV readers and writers, label mappings and
  `backtrim` column maps.

## 0.38.15 — 2026-12-27

- Update the dependency lock to include the `transformers` security upgrade
  from 5.14.1 to 5.25.0.

## 0.38.14 — 2026-12-27

- Reduce memory use in `split` and `stats --mode alignment` by processing
  records in bounded batches.
- Read gzip and bzip2 FASTA consistently from files and pipes, detect damaged
  compressed input and write bzip2 alignments.
- Reject conflicting output paths, protect concurrent writes and flush
  standard output before publishing related reports.
- Preserve carriage returns in TSV cells and row boundaries in GFF streams.
  Report physical line numbers for malformed TSV and strict FASTA input.
- Preserve label mappings on round trips and keep labels and coordinates
  readable in DNA and protein alignment plots.
- Validate model selections before download or offline reuse and check
  out-of-fold predictions before updating caches.
- Require Python callers to pass the boolean `allow_unsafe=True` to
  `load_localize_model` for legacy pickles. Warn before each legacy read.
  The CLI opt-in is unchanged.

## 0.38.13 — 2026-12-26

- Add a square project logo for software listings.

## 0.38.12 — 2026-12-22

- Show a grey swatch for `other` in the protein alignment legend. It matches
  the bar segment that groups amino acids with less than 2% probability each.

## 0.38.11 — 2026-12-22

- Add `asr` to export ancestral proteins and site posteriors from IQ-TREE
  amino-acid or codon output. Select fitted nodes or rooted branch IDs and
  optionally mask sites by clade support, occupancy or binary parsimony.
- Add protein alignments with posterior bars and reference coordinates to
  `plot --mode msa`. Both CDS and protein views default to `muted`.
  Use `--aa_palette cdskit` to reproduce the previous CDS colors.

## 0.38.10 — 2026-12-16

- Let `localize --model latest` reuse an existing project selection through
  `CDSKIT_LATEST_MODEL_NAMESPACE`. Keep the default cache directory and
  checksum verification unchanged.

## 0.38.9 — 2026-12-15

- Fix the Windows MSVC build of the trimming kernel by keeping the column
  block size outside the worker lambda. Scoring and block sizes are unchanged.

## 0.38.8 — 2026-12-15

- Add [`trim`](docs/alignment-trimming.md) for protein and codon alignments
  with threaded scoring, batch processing, site logs and codon projection.
- Prepare family alignments and codons directly in CDSKIT. Translate FASTA
  with species-specific genetic codes and preserve coordinates across filtering.
- Read and write compressed sequence files in family processing commands and
  support explicit alignment names in statistics reports.

## 0.38.7 — 2026-12-15

- Update the tested filelock dependency from 4.2.4 to 4.6.0 to address the
  findings in the dependency audits.

## 0.38.6 — 2026-12-02

- Verify conserved-domain databases by component SHA-256 when extending a
  search. Complete version 1 results remain usable offline. Extending them
  reruns all queries against the selected database.
- Protect alignment and search inputs from output collisions, preserve UTF-8
  and gzip reports, validate input tables and skip unused column-map output.
- Handle dual-coding stops at complete GenBank CDS ends and reject evaluations
  with zero target labels. Publish model checkpoints and selection data together.
- Fix strict FASTA and label-mapping option handling, remove redundant sequence
  and model processing, and report incomplete benchmark comparisons in CI.
- Document exclusive CLI output paths for parallel jobs and update installation
  instructions for the dependencies missing from the Bioconda recipe.

## 0.38.5 — 2026-11-28

- Add MAFFT alignment for DNA, amino acids, and codons, with optional reference-guided
  backbone selection, existing backbone alignments, and a column map.
- Add local conserved-domain searches, reusable results with sequence and TSV
  checksums, and lock-protected Pfam database downloads.

## 0.38.4 — 2026-11-24

- Require Python 3.11 or later to use the security-fixed releases of Pillow and
  filelock. Update the dependency lock and CI's minimum-version checks.

## 0.38.3 — 2026-11-21

- Use source-transcript coordinates to retain longer, in-frame coding sequences
  when protein-guided `aggregate` selects a shorter representation of the
  same ORF. Limit internal-stop scans to candidate pairs with matching sequence.

## 0.38.2 — 2026-11-21

- Support Swiss-Prot hit tables and alternate ORFs in grouped representative selection.
- Audit rnaSPAdes transcript groups using graph, locus, or protein-family evidence.
- Compare supported provisional representatives against the existing peptide catalogue
  to recover missing representatives while suppressing near-duplicate hits.
- Avoid rescanning equivalent ORF starts when enumerating alternate reading frames.

## 0.38.1 — 2026-11-20

- Decode backtrim column maps as UTF-8 on Windows and Unix and accept an optional BOM.

## 0.38.0 — 2026-11-20

- Export all GenBank CDS copies and feature decisions, and concatenate codon alignments with occupancy, gene partitions and site maps.

## 0.37.0 — 2026-11-14

### Added

- Add `dnds --method gy94-regularized-kappa` to regularize the transition to
  transversion rate ratio in pairwise GY94 fits. The
  [simulation evaluation](docs/dnds-kappa-evaluation-2026-11-14.md) reports
  gains on short alignments and higher log-κ error at extreme simulated κ values.

### Fixed

- Recover more GY94 fits that reach the iteration limit or stall during line
  search. Preserve missing estimates at the upper distance bound.

### Performance

- Reduce CPU time and memory use in codon usage, sequence and alignment
  summaries, degeneracy, and complete-CDS translation.
- Reduce temporary arrays and redundant work in dN/dS, MaxAlign, hammer,
  plotting, and codon alignment trimming.
- Stream split and degeneracy output records, and read backtrim position files
  without retaining every log line.

## 0.36.0 — 2026-11-11

### Added

- Add optional pairwise GY94 dN/dS estimation, log-ratio regularization, and
  empirical codon-frequency shrinkage through the `dnds-ml` extra.
- Let `longestorf` restrict the strand and start codons or select an ORF with
  known clipped coding ends.
- Extend dense exact MaxAlign to 24 sequences and add a bounded exact search
  for larger alignments.

### Fixed

- Exclude separately annotated terminal stop codons from derived 3′ UTRs,
  including stops that span exon boundaries.
- Improve GY94 frequency and likelihood convergence for difficult alignments.

### Performance

- Reduce memory use when reading GFF/GTF and pair tables, constructing
  transcript coordinates, and writing ORF and codon-trimming reports.
- Speed up alignment scoring, backalignment, trimming, gap adjustment, and
  CNN input encoding. Parallelize large GY94 CLI batches across processes.

See the [ORF reference evaluation](docs/longestorf-reference-evaluation-2026-11-11.md)
and [dN/dS evaluation](docs/dnds-gy94-evaluation-2026-11-11.md) for results and
reproduction commands.

## 0.35.1 — 2026-11-08

### Fixed

- Decode alignment FASTA as UTF-8 consistently across operating systems.

## 0.35.0 — 2026-11-08

### Added

- Let `mask --preserve_terminal_stop yes` keep a terminal stop while masking
  internal stops for downstream translation and localization.

### Performance

- Avoid allocating gap-detection arrays when masking ungapped CDS.

## 0.34.0 — 2026-11-05

### Added

- Expose reusable strict FASTA, GFF/CDS/UTR geometry, sequence selection,
  coordinate, protein/junction similarity and alignment-summary APIs.
- Add reusable label mapping input/output, streaming whole-header rewriting,
  strict validation profiles and checksum-verified `latest` model selection.
- Package optional R coordinate helpers for alignment and intron displays.

### Fixed

- Preserve ordinary versus complete-CDS translation for context-dependent codes,
  stop GFF parsing at embedded FASTA, and reject empty FASTA headers.
- Reject non-reversible sequence mappings and protect JSON request/output paths;
  honor custom alignment scoring and explicit coordinate ambiguity policies.
- Preserve frozen model-cache selections and explicit family/schema constraints.

### Performance

- Stream alignment length summaries and header rewriting without retaining
  per-record lengths or the complete sequence text.

## 0.33.1 — 2026-10-27

### Security

- Refresh filelock and setuptools after the scheduled dependency audit reported
  vulnerable locked releases. Require filelock 4.2.1+ on Python 3.11+ and
  setuptools 84.1+ for builds; the lock selects 4.2.4 and 84.2.1 respectively.
- Preserve Python 3.10 with filelock 3.20.3, before the affected lock
  implementations were introduced. The patched 4.2.1+ series requires Python
  3.11; remove this compatibility ceiling when a patched upstream release
  supports 3.10 or CDSKIT ends 3.10 support. See the upstream
  [filelock advisory](https://github.com/tox-dev/filelock/security/advisories/GHSA-v4x8-3wr5-3wq8)
  and [setuptools advisory](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w).
- The additional Python 3.10 Linux dependency audit still reports Pillow 12.3.0
  advisories. Upstream [Pillow 13.0.0](https://pypi.org/project/pillow/13.0.0/)
  fixes them but requires Python 3.11; no
  patched Python 3.10 release is available as of this audit. Python 3.10 runtime
  compatibility is retained, with this pre-existing dependency limitation.

## 0.33.0 — 2026-10-27

### Added

- Add opt-in ESM query/value LoRA training and safe `multilabel_plm_lora_v1`
  checkpoints, preserving frozen models and the default localization model.
- Add matched frozen/LoRA development experiments and a reproducible MMseqs
  connected-component preparation command that preserves official fold IDs.

### Correctness and validation

- Preserve head and dropout random streams during adapter initialization. Reject
  shared fitted-embedding caches, incomplete adapter artifacts, and invalid weights
  before changing parameters; failed encoder loads remain errors on retry.
- Reject duplicate experiment seeds and existing output directories before fitting.
- Record the three-seed pilot's inconclusive accuracy result and residual homology
  in historical development splits. Retain published weights and historical
  scores, with an explicit qualification in the model card.

### Performance

- Assemble long LoRA residue sequences from finalized window prefixes, preserving
  overlap order and gradients while avoiding full-protein padding for each window.
  See the [pilot and implementation validation](docs/localize-lora-pilot-2026-10-27.md)
  for measured component timings and the peak-memory tradeoff.

## 0.32.8 — 2026-10-26

### Development

- Remove speculative tests for stateful custom types, malformed internal data,
  incidental exception ordering and fixed execution paths. Retain boundary
  validation, mutation checks, scientific semantics, output compatibility and
  resource bounds.

## 0.32.7 — 2026-10-23

### Development

- Keep performance regression tests portable to Windows: compare split outputs
  against a real reference file with native newline handling, and use bounded
  Unicode test IDs. Retain all inputs, exact byte comparisons and platform checks.

## 0.32.6 — 2026-10-23

### Performance

- Reuse trimming ranges, translation summaries and prepared gap coordinates;
  release each split-position output list before building the next one.
- Reduce sequence-counting, alphabet-validation, backalignment and legacy
  ambiguity-scan overhead while preserving diagnostics and unusual input types.
- Share sparse calibration-bin indices and count string labels once per group,
  preserving floating-point outputs, fold assignments and random state.
- Accelerate long codon summaries, partial-gap masking, clipped-label suffix
  collisions and padding stop scans. Preserve genetic-code and terminal rules,
  candidate ties, output order, metadata and exception behavior.

### Development

- Add independent equivalence and boundary regressions, reproducible paired and
  fresh-process benchmarks, and documented small-input and memory tradeoffs. See
  the [ten-candidate follow-up](docs/performance-followup-2026-10-23.md) and
  [additional candidate validation](docs/performance-additional-2026-10-23.md).

## 0.32.5 — 2026-10-22

### Performance

- Initialize translation lookups for concrete codons first and resolve ambiguous
  triplets on demand. Preserve the complete, mutable public lookup dictionary.
- Use fixed byte lookups for hammer's gap and amino-acid occupancy checks.
- Aggregate long-record codon statistics in bounded blocks, retaining short-record
  scalar handling, genetic-code semantics and codon-usage insertion order.
- Evaluate dense MaxAlign exact-search candidates and long-sequence ORF positions
  in bounded arrays. Preserve removal constraints, tie handling and literal scans
  for short sequences or few start/stop patterns.
- Use batched matrix multiplication for dN/dS contractions. Float64 estimates can
  differ in their last digits; report schemas, correction decisions and NA values
  remain unchanged. Independent PAML tolerances remain unchanged.
- Use PyTorch inference mode inside BiLSTM prediction, preserving model artifacts,
  predictions and training behavior.

### Development

- Add independent equivalence and boundary regressions, NumPy 1.23 compatibility
  checks and fresh-process benchmarks. See the
  [measurements and validation](docs/performance-implementation-2026-10-22.md).

### Security

- Refresh the locked certifi certificate bundle and use Pillow 13 on Python
  3.11+, addressing advisories found by the dependency audit. Python 3.10 retains
  Pillow 12.3 because upstream Pillow 13 requires Python 3.11; this legacy
  resolution is not covered by the clean Python 3.12 dependency audit.

## 0.32.4 — 2026-10-15

### Performance

- Aggregate cluster-level F1 sufficient statistics before bootstrap resampling,
  preserving draws, seeds, unknown labels, intervals and custom metric callbacks.
- Share sparse codon lookup arrays across trimming and visualization, and count
  alignment site states in bounded NumPy blocks. Preserve genetic-code semantics.
- Count problematic sequence symbols with native string operations and validate
  ordinary localization probability rows in one array operation.
- Stream named FASTA/tab masking output transactionally, and hash provenance rows
  incrementally. Skip backtrim provenance hashes when no report is requested and
  reuse partition hashes within model wrapping.
- Select duplicate backtrim column matches with ordered indices and abbreviate
  diagnostic candidate lists above 20 entries without changing selected sites.
- Cache frozen PLM residue features in a bounded 256 MiB LRU per encoder and batch
  equal-length missing windows. Preserve encoder identities, overlap order, model
  artifacts and scientific training settings. Runtime encoder configuration can
  disable memory caching or restrict window batches.

### Development

- Add equivalence, cache-ownership, eviction and late-input rollback regressions,
  plus fresh-process benchmarks using real code and a tiny local ESM checkpoint.
  See [measurements and validation](docs/performance-implementation-2026-10-15.md).

## 0.32.3 — 2026-10-15

### Performance

- Precompute complete-column counts for MaxAlign exact searches with up to
  20 variable sequences, using at most 8 MiB for the count table. Preserve
  protected sequences, removal limits, tie handling and large integer counts.
- Vectorize alignment degeneracy classification with genetic-code-specific
  lookups and per-column reductions, retaining missing, stop and conflict rules.
- Validate TSV header uniqueness and required columns in linear time.

### Development

- Add independent alignment equivalence tests and reproducible sparse/dense
  MaxAlign, mixed-codon degeneracy and wide-TSV benchmark workloads. See the
  [performance audit](docs/performance-audit-2026-10-15.md) for measurements.

## 0.32.2 — 2026-10-09

### Development

- Keep ML subprocess tests in full coverage/CI checks while excluding them
  from the focused `ml` profile; `ml -- -m ml` includes them explicitly.
- Check ML dependencies in the pytest process, reusing imports during testing
  and leaving the parallel-test controller free of unused ML frameworks.
- Reduce bootstrap resampling in synthetic pipeline and frozen-evaluation I/O
  tests, and shorten local download-server shutdown polling. Preserve all
  test cases, production statistical defaults and full-suite coverage.

## 0.32.1 — 2026-10-02

### Fixed

- Send `localize-learn --report -` and `degeneracy --report -` to standard
  output without creating or replacing a file named `-`; retain transactional
  writes for named outputs.
- Dispatch nested two-stage TargetP blend models in single-sequence prediction,
  preserving organism context and matching batch predictions.
- Require immutable 40-character commit SHAs for remote ESM head training and
  inference, including saved artifacts. Local encoders and the default pinned
  revision retain their existing behavior.

### Security

- Update locked urllib3 from 2.7.0 to 2.8.0 to fix CVE-2026-97687,
  CVE-2026-97688 and CVE-2026-97689 in development and audit dependencies.

## 0.32.0 — 2026-09-30

### Added

- Add `cdskit dnds` and a native NumPy pairwise Yang--Nielsen (2000) API for
  equal-weighted sense paths, pair-specific F3x4 frequencies and kappa.
  Headered TSV reports audit retained codons, correction models, saturation
  and missing estimates; no PAML executable is required.
- Add repeatable API, fresh-process CLI and PAML comparison benchmarks with
  input/source hashes, output fingerprints, timing samples and runtime metadata.

### Performance

- Batch ASCII-codon encoding, symmetric kappa-class projection and result-column
  conversion, and size parallel batches to amortize worker overhead. Preserve
  floating-point arithmetic, input order and report values. Parallel dense
  arrays can be up to four times the serial per-worker batch size.
- Reduce shared TSV writer overhead while preserving serialization, mapping
  validation and atomic output behavior.

### Fixed

- Identify definite ambiguous internal stops (for example, `TAR`) instead of
  treating them as deletable uncertainty. Preserve ordinary dual-coding semantics.
- Protect direct dN/dS handlers and benchmark reports from input/output aliases;
  reject malformed benchmark TSV/DNA and normalize RNA before paired deletion.
- Keep nonfinite PAML references as JSON missing values and report incomplete
  comparison coverage explicitly.

## 0.31.10 — 2026-09-28

### Fixed

- Reject input/output path collisions in UniProt preset splitting and TargetP
  benchmark preparation; reject duplicate TargetP FASTA and NPZ accessions.
- Preserve GFF3 `###` feature-group delimiters through GFF output and
  intersection, including filtered feature groups.
- Commit related UniProt split, TargetP benchmark and external-evaluation outputs
  together so a failed run leaves previous results intact.
- Write requested `maxalign` reports for empty alignments, support bracketed
  GenBank annotation keys containing underscores in sequence names, and reject
  nonfinite external-evaluation threshold grids before producing output.

## 0.31.9 — 2026-09-22

### Fixed

- Match filesystem path resolution in output collision checks: resolve symlinks
  before parent components and preserve literal `~` directory names. This prevents
  input files from being overwritten through alternate path spellings and rejects
  duplicate new output destinations before staging. Keep explicit home expansion
  for localization model paths. Add CLI and transactional-output regressions.

## 0.31.8 — 2026-09-22

### Maintenance

- Use a standard context manager for TSV output cleanup, preserving atomic
  file replacement and leaving standard output open. Add regression coverage
  for interrupted row generation, destination preservation and stdout ownership.

## 0.31.7 — 2026-09-22

### Fixed

- Make `validate --report -` emit only the rectangular TSV report, suppressing
  the human-readable summary. Named reports and default summary output retain
  their existing behavior. Add a CLI regression test for report content and
  update the command help and guide.

## 0.31.6 — 2026-09-22

### Documentation

- Reconcile installation requirements, CPU extras and localization offline
  behavior with the current implementation and Bioconda recipe.
- Clarify QC defaults, codon-statistics denominators and output replacement;
  record the unresolved `validate --report -` stream collision.
- Audit executable examples and report verification boundaries in the
  [documentation review](docs/documentation-review-0.31.6.md).

## 0.31.5 — 2026-09-22

### Development

- Add repository-specific agent guidance and a change-to-check map using the
  existing locked validation profiles.
- Clarify setup costs, network checks, generated outputs and scientific contract
  references; add a reusable CLI example verification skill tested on `pad`.

## 0.31.4 — 2026-09-22

### Tests

- Remove redundant helper, parser-default, import-only and repeated command
  tests across the unit, integration and ML suites.
- Consolidate sequence statistics, split outputs and classifier fitting checks;
  assert exact sequence content in retained gapjust and hammer tests.
- Remove unused fixtures while retaining data-safety, genetic-code, model
  compatibility and evaluation-boundary regressions. See the
  [test review](docs/test-pruning-2026-09-22.md) for the decisions.

## 0.31.3 — 2026-09-22

### Fixed

- Reject invalid numerical localization and peroxisome scores instead of silently
  converting failed calculations into successful predictions.
- Reject multiple outputs sharing stdout and multiple inputs sharing stdin.
- Validate accession retrieval IDs regardless of response count; fail before
  writing on missing, duplicate or unexpected records. `--strict no` explicitly
  retains partial-result behavior with a warning.
- Reconcile intersection GFF region directives with retained sequence bounds.
- Preserve existing POSIX output permissions during atomic replacement; keep
  newly created files private.
- Reject stale or malformed OOF cache arrays before resumed evaluation.

### Maintenance

- Separate localization probability handling, OOF artifact persistence and stack
  sequence features while preserving existing helper import locations.
- Extend platform CI selection to localization I/O and OOF cache changes.
- Add numerical-failure, stream-collision, retrieval, GFF, permission, cache and
  trained-model round-trip regression coverage.

## 0.31.2 — 2026-09-17

### Tests

- Remove redundant implementation-copy, library-contract, mock-self-checking,
  and weak fixture tests; consolidate overlapping integration and ML matrices
  while retaining independent safety, rollback, compatibility, and end-to-end
  regression guarantees.

## 0.31.1 — 2026-09-11

### Fixed

- Load the published targeting5 models with scikit-learn 1.9 after removal of
  its generated binomial-loss reconstructor. Restore only the known empty
  legacy state, preserve existing native reconstructors, and reject unknown
  layouts. Published-model outputs match the 1.5.2 reference on the retained
  compatibility fixture.

## 0.31.0 — 2026-09-11

### Added

- `stats --mode alignment` provides DNA/protein alignment TSV summaries with AMAS-compatible
  site statistics, missing-data counts, character frequencies, and DNA GC
  semantics. Protein AT/GC fields are `NA`. Reject malformed alignments and
  preserve existing files on errors. Reference fixtures compare against AMAS.

### Fixed

- Match AMAS's missing-percentage arithmetic order at rounding boundaries;
  reject empty alignment IDs and invalid thread counts in alignment mode.

### Documentation

- Refresh command guides and localization installation guidance, and add
  method/data/software citations to the relevant wiki pages.

## 0.30.4 — 2026-09-11

### Fixed

- Reject incomplete cluster vectors and misaligned bootstrap predictions before
  evaluation, so rows cannot silently disappear from a split or interval.
- Preserve numeric zero cluster IDs across overlap audits, calibration and
  bootstrap consumers; normalize missing identifiers consistently.
- Compute average precision correctly for unsigned/boolean and extreme numeric
  scores; validate dimensions, binary targets and finite scores.
- Report insufficient observations when bootstrap intervals cannot be estimated
  from entirely unknown targets. Published model weights are unchanged.

## 0.30.3 — 2026-09-11

### Fixed

- Export frozen-PLM models without training-machine residue-cache paths or a
  forced local-only backbone setting, while preserving learned weights,
  thresholds, and immutable encoder identity.

### Model distribution

- Distribute `esm2-localization-v1` as the default ten-label localization model:
  frozen ESM2 650M, Light Attention, ordinary BCE, validation-BCE epoch selection.
  Register its release URL and SHA-256; update first-use and offline guidance.
  Experimental accuracy-improvement recipes remain opt-in.

## 0.30.2 — 2026-09-10

### Fixed

- Make the model-artifact digest regression portable to Windows by testing an
  open snapshot while retaining the real atomic-replacement case on POSIX.
  Windows normally prevents replacement of an open file.

## 0.30.1 — 2026-09-10

### Fixed

- Assemble CUDA PLM batches directly on the GPU to avoid padded NumPy host
  allocations that can stall during huge-page reclamation and compaction.
  Preserve CPU/MPS behavior and verify identical batch values and paired
  training results.

### Documentation

- Add a reproducible batch-assembly benchmark and record allocation-stall
  diagnostics, measured latency and memory use, and validation limits.

## 0.30.0 — 2026-09-10

### Added

- Add a restartable localization teacher/student pipeline with frozen ESM
  encoders, terminal attention, optional weighted BCE/ASL losses, and validation
  macro-average-precision model selection.
- Add explicit backtrim column mappings and strict ambiguity handling, codon
  interpretation reports, and padding/ORF candidate uncertainty reports.
- Separate observed, unknown, weak localization and targeting-peptide labels;
  add independent evaluation audits, versioned feature definitions, and optional
  safe localization decisions with explicit score semantics and taxonomy rules.

### Changed

- Reserve `esm2-localization-v1` as the default localization model alias. Its
  checkpoint is not published: supply `--model PATH` or a published alias until
  release. Omitting the model reports an actionable unpublished-model error.
- Respect process CPU affinity when auto-detecting worker counts and serialize
  concurrent pretrained-model downloads with checksum-verified cache reuse.

### Fixed

- Preserve CDS/GFF coordinate integrity during gap normalization and reject
  unsafe CDS-overlapping edits by default.
- Unify ambiguous and context-dependent codon stop semantics and restore fast
  codon scanning for padding and ORF searches.
- Prevent localization inference from mutating caller arrays, bind frozen
  evaluation to label contracts, and remove batch-size-dependent CNN window
  selection and short-input convolution failures.
- Preserve teacher RNG state during frozen-encoder loading and handle trusted
  legacy models referencing relocated Cython loss modules.

### Documentation

- Record scientific and code reviews, regression validation, and reproducible
  runtime/RAM comparisons, including remaining limitations.

## 0.29.2 — 2026-09-08

### Documentation

- Add the published integrated model download, runtime and prediction guide.
- Distinguish legacy targeting5 dependencies and scores from ten-label inference.
- Update README and wiki navigation, MIT model notices and Bioconda status.

## 0.29.1 — 2026-09-08

### Changed

- License CDSKIT code and CDSKIT-trained model weights under MIT. Update package
  metadata and published model license notices; source datasets retain their
  original licenses and attribution requirements. Model weights are unchanged.

## 0.29.0 — 2026-09-08

### Added

- Add calibrated multi-label localization specialists, portable numeric tree
  inference, compact CNN distillation and optional frozen ESM residue heads.
- Add reproducible full-data, homology-aware and experimental peroxisome
  comparisons, with model provenance checks and independent prediction audits.

### Fixed

- Reserve validation partitions before fitting localization models and calibrate
  thresholds independently of training rows.
- Honor thread settings for multi-label prediction and align API peptide
  preprocessing with the CLI.
- Save NumPy scalar metadata in a safe-loadable form and reject malformed
  specialist trees, blend weights and incompatible feature schemas.
- Verify both training and validation partitions when resuming experiments.

### Documentation

- Record the integrated model's development gains and external-data limitations,
  including weak peroxisome recall and the absence of taxonomy masking or
  abstention. Model weights remain separate from source and package releases.

## 0.28.4 — 2026-09-08

### Fixed

- Preserve matching codon columns in `backtrim` when protein alignments use
  lowercase residues or dot gaps.
- Recognize dot gaps in `mask`, preserving complete codons made of mixed gap
  symbols while masking partial gaps.
- Remove GFF features on empty sequences when repairing out-of-range coordinates
  in `intersection`.
- Restore original multi-file outputs on `KeyboardInterrupt` and `SystemExit`,
  including interruptions immediately after a file replacement.
- Support batched prediction with two-stage models trained without noTP samples.
- Send GFF output to standard output for `--out_gff -` instead of overwriting a
  file named `-`.

## 0.28.3 — 2026-08-31

### Documentation

- Reconcile the complete published wiki with version-controlled page/image
  sources and document how to publish both repositories without losing edits.
- Correct Python/ML installation instructions and compensate for missing runtime
  dependencies in the external Bioconda recipe. Document a verified scikit-learn 1.5.2
  environment for the existing pretrained targeting5 artifacts; those artifacts
  fail to load under scikit-learn 1.9.0. Library dependency ranges are unchanged.
- Fix the unaligned `hammer` example and its occupancy boundary, remove obsolete
  `label --threads` guidance, and clarify ambiguous translation, CDS annotations,
  GC denominators, and the two-table `codonstats --mode both` output.
- Document safe model loading, offline caches, original targeting5's constant-zero
  peroxisome score, and current TargetP checkpoint provenance requirements.
- Keep the README concise, separate historical experiments from current guides,
  remove unsupported TargetP-equivalence claims, and clarify CI/release behavior.

See the [documentation review](docs/documentation-review-0.28.3.md) for the
verified examples and remaining external packaging/model-artifact limitations.

## 0.28.2 — 2026-08-31

### Security

- Audit the installed CPU PyTorch wheel against its corresponding upstream
  release's advisories; PyPI does not publish records for `+cpu` versions.
  The audit now fails on any unresolved non-editable dependency instead of
  allowing a skipped package to leave a coverage gap.

## 0.28.1 — 2026-08-31

### Fixed

- Activate the selected check environment for subprocesses as well as pytest.
  Direct executable wrappers now resolve their shebang interpreter inside that
  environment, including on clean Linux/macOS CI runners.
- Include the version source in uv's cache key so changing `__version__` refreshes
  the installed editable package metadata on the next sync.

## 0.28.0 — 2026-08-31

### Fixed

- Protect every CLI input, including auxiliary alignments, accession lists and
  resolved model aliases; validate generated output names and file aliases.
- Reject directory/special-file destinations and overlapping output paths before
  staging. Restore dangling symlinks correctly after a failed multi-file commit.
- Commit `filter` and `trimcodon` sequence outputs and reports together, preserving
  both existing files when either write fails.
- Rebase extracted GenBank CDS locations and translation exceptions, preserve
  per-letter annotations, and remove stale genomic feature/reference coordinates.
- Make backalignment agree with translation for context-dependent genetic codes
  27, 28 and 31 while retaining terminal-stop handling.
- Record data/configuration/fold provenance in every TargetP epoch checkpoint.
  Interrupted nested OOF runs can resume; extending the epoch budget is supported
  without accepting changed data or numerical training settings.
- Aggregate TargetP classification and cleavage losses with their respective
  denominators, independent of validation batch size and ordering.
- Apply offline prediction settings to every nested ESM stage and blend component.

### Performance and development

- Compute frozen ESM embeddings once for head training; share a bounded,
  label-independent cache across folds and classifier stages.
- Share bounded batch prediction between the CLI, training metrics and CV; honor
  the evaluation device and preserve organism constraints and stage-3 OOF details.
- Reuse the optimized specialist feature implementation in training and inference.
- Add `python scripts/check.py` with isolated, locked check environments. Mypy now
  targets its actual interpreter and installed dependency stubs; minimum Python
  support retains compile and core-test checks.
- Add a separate uv `ml-cpu` profile for Linux CI, without changing normal ML
  dependency ranges or GPU installation. Combine short validation jobs and gate
  platform runners on relevant changes, with full scheduled/manual coverage.
- Benchmark JSON schema 2 records environment, output hashes and process peak RSS.
  Scheduled runs compare retained results and flag output changes or slowdowns.
  See [TESTING.md](TESTING.md) for commands and the new report layout.

See the [review follow-up](docs/review-0.28.md) for regression evidence,
before/after measurements and compatibility limits.

## 0.27.0 — 2026-08-10

### Development

- Migrated package metadata, extras, entry points, and tool configuration to
  `pyproject.toml`; replaced the legacy setup and pytest files with one source
  of truth.
- Added a committed `uv.lock`, task-specific dependency groups, cached locked
  CI installs, and pull-request concurrency cancellation. Pull requests now
  run a representative four-environment matrix while pushes retain the full
  nine-environment compatibility matrix.
- Standardized the repository with Ruff formatting and enabled BugBear,
  performance, and Ruff-specific maintenance rules. Tightened the cyclomatic
  complexity ceiling from 38 to 35.

### Changed

- Extracted typed transactional file operations from the high-fan-in utility
  module while retaining compatibility re-exports.
- Replaced repeated CLI command wrappers with a typed, lazily imported command
  runtime, and split TargetP training configuration, resume options, metric
  selection, and scheduler decisions into independently tested pure helpers.
- Enabled checks inside previously untyped functions and require complete
  annotations for the new shared modules and selected common modules.
- Replaced generic user-input exceptions with `ValueError` and made tests
  assert the concrete failure type.

### Testing

- Enabled branch-aware coverage with a project-wide floor and higher floors
  for transactional I/O, CLI dispatch, pretrained-model downloads, and
  TargetP training helpers.
- Raised pretrained-model resolver coverage from 57% to 95%, including
  successful atomic downloads, declared and streamed size limits, network
  failures, cleanup, offline mode, checksums, and unpublished assets.
- Added installed-wheel smoke tests for both sequence processing and plotting,
  plus a scheduled full CPU benchmark whose JSON results are retained as CI
  artifacts.

### Security

- Run dependency audits from a fresh locked environment and retain the weekly
  high-severity source scan. Model downloads remain checksum-verified and now
  have explicit failure-path regression coverage.

## 0.26.0 — 2026-08-09

### Security

- Hardened the privileged release workflow by checking out only the trusted
  default branch, verifying it matches the successful test run, and pinning
  third-party actions to reviewed commit SHAs.
- Pinned DeepLoc 2.1 benchmark inputs by URL and SHA-256, and added per-change
  and weekly checks for known dependency vulnerabilities and new high-severity
  Bandit findings.

### Performance

- Batched composite TargetP localization models, sklearn feature ensembles,
  specialist heads, and peroxisome heads instead of invoking them per record.
- Vectorized codon translation and masking, shared cached codon classification,
  fused validation passes, and reduced repeated sequence conversion in
  degeneracy and drawing paths.
- Selected process parallelism by total sequence workload, streamed large
  translation jobs in bounded chunks, accelerated exact and greedy maxalign,
  and replaced generic GFF parsing and iterative coordinate shifts with typed
  and search-based implementations.
- Avoided duplicate transactional file synchronization and enabled explicit
  CPU worker counts for research tree-ensemble training commands.

### Testing

- Added batching and workload-selection regression coverage plus a reusable
  CPU hot-path benchmark runner.
- Split unit, integration, and optional-ML tests; centralized immutable
  fixtures; added strict pytest markers; and introduced a dependency-light
  development suite.
- Parallelized only the measured-beneficial coverage run, split CI quality and
  package checks into concurrent jobs, and enabled pip dependency caching.
- Added mocked ESM-head training and inference coverage, legacy SVG rendering
  coverage, reduced the maximum function complexity from 68 to 38, and added
  a regression guard at the new ceiling.

### Fixed

- Kept batched TargetP blends and specialist rerankers consistent with
  record-wise prediction for missing classes, non-plant constraints, and
  malformed class-specific thresholds.
- Preserved partial-codon helper behavior, stop-at-first-stop translation,
  legacy same-site gap edit ordering, and incomplete-codon statistics.
- Exposed the hot-path benchmark as the packaged
  `python -m cdskit.benchmark_hotpaths` module.
- Corrected GitHub development installation instructions so the optional ML
  extra no longer assumes that cdskit is published on PyPI.

## 0.25.2 — 2026-08-06

### Changed

- Restricted automated Git tags, GitHub Releases, and downstream Bioconda
  updates to major and minor versions whose patch component is zero.
- Made release creation wait for the full test workflow and use its exact
  tested commit.

## 0.25.1 — 2026-08-01

### Changed

- Removed preventive upper bounds from the optional PyTorch, scikit-learn, and
  Transformers dependencies. Compatibility is now expressed by the supported
  minimum versions instead of excluding untested future major releases.

### Testing

- Verified the full test suite with current stable ML dependencies, including
  Transformers 5.

## 0.25.0 — 2026-07-31

### Security

- Made localize model loading safe by default. Legacy pickle-backed PyTorch
  models now require the explicit `--allow_unsafe_model yes` opt-in; registered
  pretrained aliases are checksum-verified before legacy loading is allowed.
- Disabled pickle-backed NumPy archive loading, pinned remote TargetP and ESM
  resources to immutable revisions, verified TargetP checksums, and bounded
  model, dataset, UniProt, regex, image, sequence, thread, and gap inputs.
- Hardened UniProt pagination and response validation and added timeouts to
  external MMseqs invocations.

### Fixed

- Prevented commands from overwriting an input path or partially replacing
  sequence, GFF, report, and multi-file outputs after failures.
- Preserved or adjusted GFF coordinates correctly when gaps are shortened,
  rejected out-of-range transformed features, and cleared stale sequence
  annotations after length-changing operations.
- Corrected ambiguous-codon masking, duplicate label allocation, label clipping,
  padded-sequence counts, non-finite numeric arguments, malformed benchmark
  rows, and probability validation.
- Added provenance fingerprints to reusable TargetP and PyTorch caches so stale
  artifacts are not silently accepted.

### Changed

- Moved the public CLI into import-safe `cdskit.cli:main`; the checkout script is
  now a thin wrapper and installed packages use a console entry point.
- Limited automatic thread selection to 64 workers by default. The limit can be
  changed with `CDSKIT_MAX_THREADS`; options that did no parallel work were
  removed.
- Added `transformers` to the `ml` extra and recorded model/library provenance
  in trained artifacts.
- Raised the minimum supported Python version to 3.10 and declared support
  through Python 3.14.

### Testing

- Added clean-checkout fixtures and regression coverage for transactional
  outputs, unsafe model and archive rejection, cache provenance, path
  collisions, CLI startup, label/gap/codon edge cases, and finite values.
- Expanded CI across Linux, macOS, Windows, and Python 3.10–3.14, with Ruff,
  mypy, coverage enforcement, distribution builds, and wheel-install checks.

## 0.24.0 — 2026-07-21

### Changed

- Standardized long CLI options on `snake_case`, boolean spellings, thread
  handling, default display, and argument help across the public and research
  commands.
- Standardized TSV encoding, LF line endings, header validation, rectangular
  row validation, canonical biological column names, and boolean output.
- Replaced concatenated multi-table reports from `filter`, `trimcodon`,
  `validate`, and `maxalign` with rectangular report schema version 2. Each row
  now starts with `schema_version` and `section`.
- Changed TSV writing to reject undeclared row keys instead of silently
  discarding them.

### Compatibility

- All renamed long options identified by the compatibility audit remain
  accepted and print a deprecation warning containing the replacement option.
- Supported legacy biological input columns, including `kingdom` and
  `partition`, remain readable where they were accepted and print a warning in
  loaders that normalize them to `organism_group` and `fold_id`.
- JSON report formats are unchanged. TSV report consumers should migrate using
  [MIGRATION.md](MIGRATION.md).

### Testing

- Test imports are configured centrally through `pytest.ini`; individual test
  modules no longer mutate `sys.path` or depend on collection order.
- Checkout-local research wrappers now have consistent shebangs, executable
  modes, and import bootstrapping, so they can be invoked directly.
- Added common TSV contract tests for unknown keys, non-mapping rows, report
  schema versions, and conflicting schema declarations.
