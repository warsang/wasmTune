# Assurance metrics

Measured at `2026-12-04` on commit `fc51226`. The score is line coverage with a floor of 80; branches, functions and statements hold the same floor. Code health is desloppify's objective score, measured by the `code health` job with a floor of 80. Both are ratchets: a merge may raise a floor, never lower it.

How the score is built: [assurance.md](assurance.md).

## Layers

| Layer | Score | Floor | Status |
|---|---:|---:|---|
| Coverage (lines) | 87.10% | 85% | ok |
| Coverage (branches) | 80.72% | 80% | ok |
| Coverage (functions) | 86.62% | 84% | ok |
| Coverage (statements) | 87.10% | 85% | ok |
| Code health (wasmtune) | 91.7 | 89 | ok |
| Code health (wasmtune-python) | 93.2 | 92 | ok |
| Formal properties | 26 | 26 | ok |
| Runtime monitors | 5 | 5 | ok |
| Fuzz targets | 5 | 5 | ok |
| Test files | 42 | 41 | ok |
| Invariant rules | 7 | 7 | ok |
| API contract | 11 entrypoints | 128 exports | ok |
| State machine (site-chat) | 6 states | 15 transitions | ok |
| Ontology: model tiers | 4/4 (100.0%) | 100% share | ok |
| Ontology: inference engines | 3/3 (100.0%) | 100% share | ok |
| Ontology: training backends | 3/3 (100.0%) | 100% share | ok |
| Ontology: training methods | 4/4 (100.0%) | 100% share | ok |
| Ontology: export formats | 3/3 (100.0%) | 100% share | ok |
| Lint | zero warnings | | |

## Policy

Line, branch, function and statement coverage each keep a floor in `infra/ci/coverage-baseline.json`, and no metric may fall below 80 whatever a stale floor says. The desloppify objective score keeps a floor in `infra/ci/desloppify-baseline.json` with the same 80-point minimum. The formal property and runtime monitor manifests pin each id, statement and module, so a property cannot be deleted, renamed or skipped quietly. `infra/ci/assurance-baseline.json` keeps the inventory floors for properties, monitors, fuzz targets and test files.

Regenerate with `npm run coverage && npm run assurance:readme`.
