# Codebase ledger

## 2026-12-30 | Local release verification

| Module | Responsibility and invariants |
|---|---|
| `crates/cvarport-core/src/lib.rs` | Finite row-major scenarios, equal probabilities, reusable evaluation buffers. CVaR splits tied tail mass. CDaR starts at zero and includes the current point in the peak. |
| `crates/cvarport-core/src/solve.rs` | HiGHS master retains risk and tracking cuts across increasing targets. Rechecks weights, group bounds, net return, turnover, costs, buy-ins and holding count on the original scale. |
| `crates/cvarport-cli/src/main.rs` | Headerless decimal CSV to one JSON object per optimum. Column order preserved. |
| `benchmarks/kernel.rs`, `reference.c`, `check.py` | In-process Rust and C timing, NumPy and SciPy references, independent full epigraph LPs. |

`scripts/verify.sh` exited 0 on local main. Formatting, release Clippy, locked build and four Rust tests passed. Tests cover fractional CVaR and Euler allocation, path resets, an active tracking bound, and a constrained mixed-integer frontier including infeasibility.

SciPy linprog verified six frontier points on a 31-row, six-column numerical fixture. Objective differences were below 3e-8. For CDaR the reference enumerated all preceding peaks. The [benchmark receipt](../benchmarks/results.json) records identical SHA-256 digests of the little-endian CVaR value and all 512 gradient entries across five configurations. Timings exclude optimization. No hosted workflows.
