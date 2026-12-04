# Assurance in wasmTune

This repository grew the same assurance stack as PentestSAAS, scaled to this
package and to what runs on a pull request. There are no scheduled jobs: every
gate below runs on `pull_request`, and the code-health and formal-property gates
also run on `push` to `main` and `workflow_dispatch`.

## The gates

| Layer | What it proves | Check name | Where |
|---|---|---|---|
| Static | ESLint has zero warnings, the property and monitor manifests hold, and the gate scripts are tested | `static checks` | `.github/workflows/test.yml` |
| Unit (JavaScript) | The suite passes on the supported Node versions, with runtime monitors enabled | `test` | `.github/workflows/test.yml` |
| Unit (Python) | The training and conversion scripts pass their standard-library tests | `python tests` | `.github/workflows/test.yml` |
| Coverage | Lines, branches, functions and statements keep their floors; the inventory floors hold | `coverage floors` | `.github/workflows/test.yml` |
| Fuzz | Five deterministic targets survive the smoke campaign with no new signature | `fuzz smoke` | `.github/workflows/test.yml` |
| Invariants | Seven rules pin the package's cross-module contracts: backends map to real trainers, revisions are pinned, the browser surface is silent, the manifest has one shape | `invariants:check` | `.github/workflows/test.yml` |
| Ontology | Every named capability (tiers, engines, backends, methods, formats) appears in the code that implements it, with share and count floors | `ontology:check` | `.github/workflows/test.yml` |
| Formal properties | Every registered property has exactly one test, with the registered statement, and the suite passes | `formal properties` | `.github/workflows/formal-verification.yml` |
| Code health | Both scored programs keep their desloppify objective floors (minimum 80) | `code health` | `.github/workflows/desloppify.yml` |
| Mutation | Changed lines in the scoped modules keep the mutation-score floor | `mutation gate` | `.github/workflows/mutation-gate.yml` |

The gates also run locally:

```bash
npm run lint
npm test
python -m unittest discover -s python/tests
npm run coverage && npm run assurance:check
npm run fuzz -- --smoke
npm run spec:check && npm run spec:test
npm run invariants:check
npm run ontology:check
npm run check:desloppify
npx stryker run --since origin/main
```

## Invariants and ontology

`spec/invariants.json` holds rules that no change may break, and
`scripts/check-invariants.mjs` enforces them on every pull request. A `forbid`
rule fails on any matching line in scope; a `require` rule fails when a file in
scope never matches. Each rule names the contract it protects, so a violation
tells you what you broke rather than that a regex matched. A new rule lands only
when its violations are fixed, or when the offending file goes under `allow`
with the reason written into the statement.

`spec/ontology.json` turns "what this package promises" into a measurable
surface: each named capability lists the entries and the files that must
implement it. `npm run ontology:check` reports covered/total per surface and
enforces two floors from `infra/ci/ontology-baseline.json` — a share floor and a
covered-count floor — so adding a model tier, an engine or a training method
forces the implementing code in the same change, and deleting entries cannot
inflate the share.

Neither layer needs a JVM. Both are plain Node scripts with their own tests
(`npm run test:gates`), so they run in the same second as the rest of the static
checks.

## API contract and the widget lifecycle

`spec/api-contract.json` is the published surface: every package.json subpath
(including `./chat/react`, `./rag/*`) with its module and export names.
`npm run api:check` imports each entrypoint and diffs it both ways — a name the
contract lists must exist at runtime, and a runtime export must be in the
contract. Subpaths that need an optional peer (`vue`, `.jsx`, `.svelte`) are read
from source instead of imported, so the check runs with no peer installed.
Regenerate after an intentional API change with `npm run api:check -- --write`.

`spec/state-machine.json` models the `<site-chat>` lifecycle, which is the one
place this package has real state: `loading → ready → generating`, plus the
`load-failed` and `hw-mismatch` recovery paths. `npm run state:check` validates
the table structurally (no terminal state with outgoing transitions, no
unreachable state, no ambiguous pair without a guard, no orphan event) and then
runs `spec/machines/site-chat.driver.mjs`, which drives the real element through
a fake worker and asserts every reported transition is declared. The driver
observed 10 transitions across 5 instances, including the case that shipped
broken: an engine reports `ready`, then the artifact fails to load. The table is
the claim, and the driver is evidence for the paths it walks.

## The scoring model

Code health is desloppify's objective score, the mechanical part of its score
that does not depend on a subjective review. The package is scored as two
programs, because the JavaScript library and the Python training pipeline are
separate programs that ship together:

| Program | Path | Language | Floor |
|---|---|---|---:|
| `wasmtune` | `.` | JavaScript | 93 |
| `wasmtune-python` | `python` | Python | 92 |

Both floors live in `infra/ci/desloppify-baseline.json`, and the checker also
enforces a minimum of 80 whatever a stale floor says. Each program also carries
per-dimension floors: Code quality, Security, File health and Test health are
ratcheted independently at the Linux runner's measurement minus about two
points, so a change cannot trade one dimension against another. A dimension the
local scanner does not measure is skipped locally and enforced on the runner.
The Python program's score is driven by the standard-library tests under
`python/tests/`, which import each script with the heavy training dependencies
left out; the scripts keep those imports inside the functions that need them, so
the tests run on a plain Python 3.11 with no torch, MLX, ONNX or Hugging Face
install.

The JavaScript score covers the shipped library surface: `src/` (except the
Worker entry, a browser-only entry point). The CLI `bin/`, the demo, and the
assurance tooling under `scripts/` and `fuzz/` are excluded from the scan in
`.desloppify/config.json`. The CLI and the Worker are exercised by smoke
commands, and the assurance tooling is covered by its own policy tests
(`npm run test:gates`); keeping them out of the library score stops build
tooling from diluting the number that describes what ships.

The per-dimension floors are calibrated from the Linux runner and enforced there
(`DESLOPPIFY_CI=1`); a local run prints them but does not fail on them, because
the local scanner's import graph and ESLint availability differ. One runner
limitation is worth knowing: the JavaScript dependency graph only follows
`import` statements, not `export … from` re-exports, so a module reachable only
through a facade can be reported as orphaned on the runner. The Code quality
floor is calibrated from that measurement; File health and Test health are the
dimensions that catch structural and test regressions.

Coverage is the score that `docs/metrics.md` leads with. c8 runs every test file
under `test/` and every property file under `spec/properties/`, with
`DIAG_RUNTIME_MONITORS=1`, and measures `src/` including files no test imports.
Three browser-only entry points are excluded with a reason in the baseline:
`src/chat/worker.js` runs inside a Web Worker and cannot be imported under Node,
and `src/chat/react.jsx` and `src/chat/vue.mjs` require their framework peer at
import time. The library graph they compose is measured through
`src/chat/index.mjs` and the mount tests.

Floors are whole points with up to two points of headroom below the measured
value. Raise a floor in the change that genuinely improves the score. Lower one
only deliberately, in the commit that accepts the debt, with the reason in the
message. Re-baseline from the Linux CI output, not from a local scan: the
detectors sample files and the runner has capabilities a developer machine may
not.

`infra/ci/assurance-baseline.json` adds inventory floors for the surfaces that
should not disappear quietly: properties, runtime monitors, fuzz targets and
test files.

## Formal properties

Every property is a fast-check test named `[ID] statement` under
`spec/properties/`, and every one is registered in `spec/properties.json` with
its module and test file. `npm run spec:check` fails when a property is deleted,
renamed, skipped, moved, or when its statement drifts from the manifest. The
dedicated `formal properties` job runs the manifest check and the suite with
300 samples; `FAST_CHECK_NUM_RUNS` raises that locally.

A property can also be enforced at runtime. `monitorProperty(id, statement,
predicate)` registers an invariant next to the code that must hold it, and
`checkProperty(id, value)` evaluates it. With `DIAG_RUNTIME_MONITORS=1` a
violation throws `PropertyViolation` naming the id and statement; without the
variable the call is a no-op. `spec/runtime-monitors.json` pins which properties
are monitored and where, and `npm run spec:check` fails when the registration,
the check or the statement drifts.

## Comments

Every comment is an error (local/no-comments in scripts/eslint-local-rules.mjs).
The existing comments are grandfathered in eslint-suppressions.json; ESLint
fails when a new comment appears above the recorded count and also fails when a
recorded comment is removed without pruning the baseline, so the count only ever
goes down. Regenerate after removing comments with
`npx eslint src bin scripts test spec fuzz --prune-suppressions`.

## Fuzzing

`fuzz/run.mjs` holds the targets, each a generator plus an invariant checker.
The campaign is deterministic for a given seed, prints one line per target, and
writes the failing input to `reports/fuzz/` for a new signature. A finding a
person has read lives in `fuzz/known-findings.json` and no longer fails the
build; a new one does. The PR runs `--smoke`; `--cases` and `--seed` are the
knobs for a longer local campaign. The first campaign found a real
`splitWindows` bug (a short paragraph after a long one could produce a window
larger than `maxChars`); the regression test is in
`test/chunk-regressions.test.mjs`.

## Mutation

The mutation gate mutates only the modules in `.stryker.config.json` and only
the lines changed since `origin/main`. The command runner executes the property,
monitor and unit checks for each mutant, so a surviving mutant means the change
is not pinned by a test. The score floor is 80; the JSON report is uploaded as
an artifact. The scope grows deliberately: add a module when its tests can kill
its mutants, not before.

## Merging

The repository's branch protection should require:

- `static checks`
- `test`
- `python tests`
- `coverage floors`
- `fuzz smoke`
- `formal properties`
- `code health`
- `mutation gate`

The invariant and ontology gates are steps inside `static checks`, not separate
check names, so branch protection needs no new entry.

`npm run merge:check -- <pr>` reads the PR's rollup and exits non-zero when any
required check is missing, queued, cancelled or red. Branch protection lives in
GitHub, not in this repository, so the script is a fallback for plans that
cannot enforce it. A green local run is necessary but not sufficient: the PR's
own suite is the gate.
