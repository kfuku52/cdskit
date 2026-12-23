<!-- BEGIN KF AGENT POLICY: source=https://github.com/kfuku52/kf-agent-policy; version=15; sha256=5b1ab97e403fd5da6de89933816e78c124a0d6d6cfc52d395f8639cf4d33824d -->
# Common agent policy

Repository-specific instructions refine or override these defaults.

## Goal and deliverables

Identify the requested outcome, deliverables and observable acceptance criteria.
Use relevant examples and contracts to choose a check that could fail. For a review,
investigation or plan, deliver that analysis. For implementation, keep working
through verification within the authorized scope. Resolve routine choices
without asking for approval of intermediate steps.

## Execution and verification

- Choose the simplest approach that meets the criteria. For long work, check
  progress against them and resume unfinished items after interruptions.
- Exercise affected behavior in the actual target. Use the repository's checks
  for the change and phase. On failure, diagnose the cause, correct it within
  scope and rerun affected checks. Change approach if progress stalls. Never
  weaken checks or hide errors to get a pass.
- If a decision, permission or dependency blocks one part, finish independent
  work. Verify the outcome of an uncertain external write before retrying.
  Stop at verified completion, an explicit limit or a concrete blocker
  with no authorized way forward.
- Finish by checking each deliverable and reviewing the diff. Report results,
  evidence and any unmet criteria, including skipped checks and blockers.

## Document editing

In Word and similar editors, use the application's default user name for new
tracked changes and comments, with configured initials as-is where supported,
unless explicitly directed otherwise. Never guess missing values or use the
assistant's name as a fallback. Preserve attribution for the original creator
and existing reviewers. Verify attribution in the saved document.

## Repository constraints

- Inspect the worktree and preserve unrelated edits. Keep the task branch or
  use the default branch for new work unless directed otherwise.
- Preserve public APIs, formats and saved data unless a breaking change is
  authorized. Update affected consumers, tests and docs together.
- Validate at trust boundaries and after relevant mutation. Reuse internal
  guarantees. Add runtime checks for concrete failure modes or requirements.
  Keep one-off audits out of normal runs.
- Require demonstrated incompatibility for library pins or upper bounds.
  Keep reproducibility locks separate.

Use the matching skill in `.agents/skills/` for the work in scope.

| Work | Skill | Acceptance |
| --- | --- | --- |
| GitHub push or release | `prepare-github-push` | Version bumped for push, protections and scope preserved |
| Software performance | `benchmark-performance` | Comparable measurements and equivalent results |
| GitHub Actions | `optimize-github-actions` | Required coverage retained, no untrusted PR code on self-hosted runners |
<!-- END KF AGENT POLICY -->

# Working on CDSKIT

Use [TESTING.md](TESTING.md) for setup and check selection. For CLI or output
changes consult [README.md](README.md) and the affected `wiki/` page. For docs
use [documentation](docs/documentation.md), and for push use
[RELEASING.md](RELEASING.md).

## Start and verify

Run commands from the repository root with Python and uv available:
`python scripts/check.py quick` creates the locked core environment and tests it.
Use `.venvs/core-3.12/bin/cdskit COMMAND --help` to inspect the checkout's CLI
(Windows: `.venvs/core-3.12/Scripts/cdskit.exe`).
`python scripts/check.py quality` runs lint, format, type, complexity and source
security checks; it requires the full ML environment. Select the minimum tests
from [the change map](TESTING.md#choose-checks-by-change), rather than using
`all` for every iteration. `all` includes a network dependency audit.

The parser and dispatch start in `cdskit/cli.py` and `command_runtime.py`;
follow the selected command's lazy import to its implementation. Shared codon
meaning lives in `codonutil.py`; sequence I/O in `util.py`, transactional output
in `atomicio.py`, and TSV contracts in `tsvio.py`. For localization, start with
`localize.py`, `localize_runtime.py` and the specific model backend.

## Preserve scientific and compatibility contracts

- Read [codon semantics](wiki/codon-semantics.md) before changing frame selection,
  ambiguity, missing bases or stops. Genetic codes 27/28/31 distinguish ordinary
  translation from complete-CDS termination; do not replace this with a raw stop
  table lookup. Preserve selected genetic codes and documented tie handling.
- For localization read [the scientific contract](docs/localize-scientific-contract.md)
  and, for artifact loading, [model portability](docs/localize-model-portability.md).
  Feature schemas, legacy decisions, label order and saved model compatibility
  matter; synthetic tests do not validate biological accuracy. Do not retune
  thresholds, splits, seeds, encoder revisions or experiment parameters as cleanup.
- Preserve public imports, deprecated CLI aliases, stdout/stderr separation,
  report columns/schema versions and atomic output behavior. Consult
  [MIGRATION.md](MIGRATION.md) for established compatibility mappings.
- Treat `tests/fixtures/` as immutable inputs during checks. Do not overwrite
  `data/`, model/download caches, experiment run directories, historical results
  under `docs/`, or user environments/settings. Put new test output in `tmp_path`
  or a temporary directory. Change reference artifacts only for an intentional,
  reviewed contract update; do not regenerate them just to make tests pass.
- Keep dependency changes intentional: checks use `uv.lock`; do not upgrade it
  to repair an unrelated environment issue. Pipeline examples include large-model
  training and placeholder revisions, and are not smoke commands.

Check the file list and `git diff --check`. Distinguish local evidence from CI.
CLI example checks can use
[verify-cli-example](.agents/skills/verify-cli-example/SKILL.md).
