# Codebase ledger

## 2026-12-30 | SOTA v2, local main

| Module | Responsibility and invariants |
|---|---|
| [data](../data/MANIFEST.md) | October 2026 CRSP vintage. The staged 6,748 × 49 decimal panel matched the value-weighted daily industry table in all dates and returns. The CSV retains four decimal places. |
| [input.rs](../crates/cvarport-core/src/input.rs) | CSV and JSON in asset order. Reject invalid or unordered dates, duplicate labels, ragged returns and nonfinite numbers. Omit missing rows only on explicit request. |
| [lib.rs](../crates/cvarport-core/src/lib.rs) | Equal probabilities, compensated means, 32-row column blocks for projections, row-major storage for gradients. Reject projection and cumulative path overflow. CVaR splits tied mass. Additive CDaR includes zero and the current point among candidate peaks. |
| [rolling.rs](../crates/cvarport-core/src/rolling.rs) | The retained descending prefix bounds all omitted losses from above. Refill when too few remain to identify the cutoff. Circular block resampling keeps portfolio weights fixed. |
| [solve.rs](../crates/cvarport-core/src/solve.rs) | HiGHS master retains risk and tracking cuts across increasing targets. Scale risk and return by 1,000. Check the MIP dual bound separately from the incumbent. Normalize group coefficients and bounds together. Use a cached centered SVD for tracking cuts and recompute tracking error from scenarios. |
| [CLI](../crates/cvarport-cli/src/main.rs) | One JSON line per solution. Constraint files reject unknown keys. Rank and bootstrap diagnostics are optional. |
| [Local verification](../scripts/verify.sh) | Locked formatting, Clippy, build, tests, native Clang, Python references, tracked-file hygiene and receipt consistency. No hosted workflows. Only `--record` replaces the [saved receipt](../benchmarks/results.json) and README tables. |

### Resolved and verified

* The previous kernel used synthetic binary fractions and excluded optimization. The current comparison uses the full panel for 6,497 rolling windows and a two-target frontier. The C and Rust rolling kernels use the same tail maintenance algorithm. NumPy partitions overlapping windows. SciPy solves explicit sparse LPs. All timings exclude process startup.
* A group requiring 100% Agric on the first date and first three industries was silently ignored at coefficient scale $10^{-10}$. After normalization, scales $10^{-10}$, 1 and $10^{10}$ all returned the required allocation. Zero-coefficient rows with bounds excluding zero are infeasible.
* Manual checks covered equivalent JSON null and CSV NaN handling, repeated date rejection, rank-deficient and zero-tracking slices, the README mixed-integer allocation and bootstrap examples. The full centered matrix has rank 49.
* `./scripts/verify.sh --record` exited 0. Four Rust tests passed. Six small frontier points use the first 31 real rows and six industries, with every preceding peak enumerated for CDaR. Full-history LPs separately verify CVaR, CDaR and MAD minima. The largest full LP objective gap was below $1.4 \times 10^{-12}$. The rolling and frontier maximum absolute errors were below $4 \times 10^{-17}$.

### Limits

The solver permits 4,096 iterations per target and has no per-solve MIP time bound. The blocked layout duplicates the matrix. CDaR has one additive path. Removing missing dates joins the remaining path. Bootstrap estimates omit re-optimization uncertainty. Rscript was absent from PATH. No MATLAB or Stata timing was collected.
