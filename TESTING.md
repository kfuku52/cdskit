# Testing CDSKIT

The committed `uv.lock` is shared by local checks and GitHub Actions. Install
[uv](https://docs.astral.sh/uv/getting-started/installation/) and use the same
entry point as CI from the repository root (Python 3.11+ to launch it):

```bash
python scripts/check.py quick
python scripts/check.py core --python 3.11
python scripts/check.py ml
python scripts/check.py quality
python scripts/check.py coverage
python scripts/check.py build
python scripts/check.py all
```

The script creates isolated environments under `.venvs/`, choosing Python 3.12
unless `--python` is supplied. Core, full, and build checks have separate
environments; they do not replace an existing `.venv` or remove another check's
dependencies. Subprocesses and executable script wrappers also inherit the
selected environment, rather than resolving Python from the caller's `PATH`.
Full checks install the test, coverage, quality, build, security
and ML dependencies. Test profiles require ML imports before collection in the
pytest process; missing dependencies fail rather than silently skipping ML tests.
The standalone `quality` profile checks imports in a separate process.
The [uv cache key](https://docs.astral.sh/uv/concepts/cache/#dynamic-metadata)
includes `cdskit/__init__.py` so version changes also refresh installed metadata.

The full environment uses the `ml-cpu` extra. On Linux this selects the official
CPU-only PyTorch index through uv; other packages still come from PyPI.
The normal `ml` extra and library dependency ranges remain unchanged.
For GPU development, use `--ml-backend default` with the same script.
The two backend profiles use separate environments.
See [uv's PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/)
for index configuration. From a repository checkout, pip users can install
`python -m pip install -e '.[ml]'` and select the appropriate PyTorch index
separately; uv source settings are not wheel metadata. Outside a checkout, use
the GitHub URL shown in the README because CDSKIT is not published on PyPI.

## Fast feedback

`quick` runs unit and integration tests without ML or subprocess tests.
`core` also exercises subprocess entry points. Both compile every package and
script module under the selected Python version.
`ml` runs ML tests without subprocess tests. Concurrent model downloads, the
pipeline CLI/export roundtrip and executable MMseqs wrappers remain in
`coverage` and `all`, including CI. To include them in a focused ML run, use
`python scripts/check.py ml -- -m ml`.

Pass focused pytest options after `--`:

```bash
python scripts/check.py quick -- -k backalign -x
python scripts/check.py quick -- --lf
python scripts/check.py ml -- -k targetp
```

For repeated runs without synchronization, use the selected environment directly:

```bash
.venvs/core-3.12/bin/python -m pytest -q tests/unit/test_util.py
```

On Windows, its interpreter is `.venvs/core-3.12/Scripts/python.exe`.
Use `-x` to stop on the first failure; pytest does not provide a built-in file
watcher.

## Choose checks by change

Start with the affected test selection, then run the relevant complete profile
before delivery. These are local checks; CI supplies its declared platform matrix.

| Change | Minimum affected verification |
| --- | --- |
| One sequence command | `quick -- -k COMMAND -x`; then `core` for CLI subprocess coverage |
| Shared codon semantics | `quick -- -k codon`; then `core`, since many commands share the helpers |
| CLI dispatch, sequence/TSV I/O, output paths | `core` (includes command and output-safety regressions) |
| Localization decisions or model loading | Relevant unit/integration tests plus `ml`; use `coverage` for changes spanning backends |
| Localization pipeline CLI/export, concurrent downloads or external executable wrappers | `coverage` (includes ML subprocess tests) |
| Python implementation | Add `quality` to the affected behavior checks |
| Packaging or version | `build` for a fresh installed-wheel smoke check |
| Docs or examples | Compare help and execute affected examples per [documentation maintenance](docs/documentation.md); no text-matching tests |
| Check scripts or test organization | Exercise the affected profiles; `coverage` if test coverage changes |

The table uses profile names as shorthand for `python scripts/check.py PROFILE`.
`-k` matches test names and paths; inspect the collected selection and do not
count zero selected tests or optional-dependency skips as successful coverage.
For a particular test file, use the environment directly as above; the wrapper
already supplies suite paths, so appending another path does not narrow them.

## Setup cost, network access and outputs

- Every profile first runs `uv sync --locked`. An uncached setup can download
  Python and packages. `quick`/`core` need only core/test packages; `quality`,
  `ml`, `coverage` and `all` use the full environment, including large ML packages.
  Prefer an existing matching profile for repeated checks; do not rebuild or
  upgrade another task's environment to obtain it.
- `quick` excludes ML and subprocess tests, **not** the `slow` marker. For a
  deliberately smaller iteration use `python scripts/check.py quick -- -m
  "not ml and not subprocess and not slow"`; this is not the complete core suite.
- The test suites use small fixtures and local/mocked models and services.
  Published model downloads, ESM backbone downloads, accession retrieval against
  live services and full pipeline training are separate integration/experimental
  work. Check the relevant guide and required data/resources before running them;
  do not launch the default `localize` prediction as a lightweight smoke test.
- `all` calls the external vulnerability service through `pip-audit`. `build`
  installs a fresh wheel and dependencies into a temporary environment, which
  can also require network access. An unavailable service is a blocked check,
  not a reason to suppress errors or relax the check.
- Tests use pytest temporary directories; wheel outputs are temporary and removed
  on completion. Coverage writes ignored `.coverage*` and `coverage.json` in the
  repository root; do not run competing coverage jobs there. Compiler and tool
  caches are also local generated files, not source changes.

Success means exit status zero, the intended tests actually passing, and no
unexpected skips. Core profiles can skip the optional PyYAML pipeline-config
cases; use the full profile when that configuration changes. CUDA-only cases
can skip on CPU hosts; report this separately from CPU ML coverage. For missing
tools/packages, report the failed command and missing prerequisite. Static inspection or a reduced selection is not a pass
for an unexecuted profile.

## Quality and compatibility

`quality` runs Ruff lint/format checks, mypy, the complexity guard (ceiling 35),
and high-severity Bandit checks. Mypy checks against the running interpreter and
its installed dependency stubs, including ML dependencies. Hard-coding a Python
3.11 target while loading modern NumPy stubs under Python 3.12 is not supported.
Minimum Python compatibility is instead compiled and exercised by the 3.11
core check, alongside the newest supported Python.

`coverage` runs all tests with two workers and combined branch/statement
coverage. The project-wide 74% floor and the higher transactional I/O, dispatch,
model-download and training-configuration floors are enforced.

`build` and `all` create an sdist and wheel, then install the wheel in a fresh
environment outside the checkout. The smoke test compares the wheel metadata
version with `cdskit.__version__` and `cdskit --version`. It checks the native
`_trim` extension and exact `trim` output on a small alignment. It also verifies
that `coordinates.r_functions_path()` locates a nonempty packaged `coordinates.R`
without running R. Other checks cover padding, alignment statistics, dN/dS
results, SVG output and dependency consistency.

`all` additionally audits the installed dependencies.
Editable distributions are excluded from the dependency audit. Official PyTorch
`+cpu` wheels are checked against their corresponding upstream release's
advisories because PyPI has no record for the local `+cpu` version. Other local
version suffixes are not rewritten. Any unresolved dependency fails the audit;
the script does not install or resolve a second set of packages.

GitHub Actions always runs the Linux Python boundaries and full CPU ML/quality/
package validation. Changes to core I/O, CLI, dependencies, tests or workflow
infrastructure also run macOS and Windows coverage. Localization download, model I/O, pipeline and OOF-cache changes also require
platform coverage. Pure ML computation changes,
tests restricted to `tests/ml`, or
documentation paths alone do not require those platform jobs. A version bump in
`cdskit/__init__.py` does trigger core/platform coverage, including when bundled
with documentation changes. Relevant pull requests use four core combinations;
relevant pushes, scheduled and manual runs cover all eight. Short validation jobs share a
single environment; superseded runs are cancelled.

The weekly security workflow also audits the normal GPU-capable ML resolution,
including dependencies absent from CPU-only CI.

## Benchmarks

Run in one POSIX shell at the repository root with `TMPDIR` outside the
checkout. A fresh directory avoids overwrites and keeps untracked reports
from setting `git_dirty`.

```sh
reports=$(mktemp -d "${TMPDIR:-/tmp}/cdskit-bench.XXXXXXXX") || exit 1
printf 'Reports in %s\n' "$reports"
.venvs/core-3.12/bin/python -m cdskit.benchmark_hotpaths --full --repeats 5 \
  > "$reports/baseline.json" || exit 1

# Apply your change, then run this on the same machine.
.venvs/core-3.12/bin/python -m cdskit.benchmark_hotpaths --full --repeats 5 \
  --baseline "$reports/baseline.json" > "$reports/current.json"
```

Schema 2 reports include `benchmarks`, `environment` (commit, Python, packages
and CPU) and `process_peak_rss_bytes` (whole process, unavailable on Windows).
Each workload warms up once. Outside the timed region, CDSKIT compares each
output hash with the warmup hash.

Without `--baseline`, the report omits `comparison`. In `current.json`, check
`comparison.status` and `comparison.workloads`. Each `time_ratio` is the
current median divided by the baseline median.

- `ok` means all outputs matched and no workload exceeded the slowdown limit.
- `review` flags `changed_output` (check correctness first) or `slowdown`
  (a median increase above 30% by default). Repeat runs to confirm slowdowns.
- `incomparable` means data are missing, invalid or incompatible. Check
  `reason` for differences in schema, workloads or environment.

[Weekly CI](scripts/benchmark_ci.py) retains reports for 30 days and scans up
to 200 successful runs on the same branch. It checks up to 12 prior runs
updated in that window, newest first, with up to 200 artifacts per run.
It uses the newest retained benchmark it finds. The summary shows
`no_baseline` if none qualifies. `review` warns without failing CI.

## Dependencies and test layout

Refresh the lock only as an intentional dependency update and review its diff:

```bash
uv lock --upgrade
uv lock --check
```

Dependency minimums describe API compatibility, not a recommendation to keep old
releases. Test newly resolved compatible packages when updating the lock; do not
add upper bounds merely to freeze the development environment.

- `tests/unit`: isolated helpers and pure transformations.
- `tests/integration`: command-level I/O and multi-component behavior.
- `tests/ml`: optional machine-learning packages.
- `tests/fixtures`: immutable repository-owned inputs and expected outputs.

Directories supply `unit`, `integration`, and `ml` markers automatically.
Mark individual optional tests in otherwise dependency-light modules explicitly.
Use `slow`, `subprocess`, and `serial` when their execution requires it.
Prefer pytest's `tmp_path` and the shared record/FASTA/TSV fixtures. Missing tracked
fixtures are failures, not reasons to skip. Keep assertions in-process except
when checking installed entry points or executable wrappers.
For synthetic pipeline and frozen-evaluation I/O tests, use a small number of
real bootstrap resamples; exercise grouping and interval calculations in their
focused tests. Production statistical defaults and experiment settings are not
test-speed controls.
