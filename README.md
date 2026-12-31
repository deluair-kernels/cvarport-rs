# cvarport-rs

Long-only CVaR, conditional drawdown at risk (CDaR) and mean absolute deviation (MAD) optimization in Rust. A cutting-plane solver separates scenario evaluation from a HiGHS linear or mixed-integer master. It retains cuts across increasing minimum-return targets.

## Results on US industry portfolios

The [included panel](data/ff49.csv) covers 6,748 trading days from 2000-01-03 to 2026-10-30. Each of the 49 columns is a value-weighted industry portfolio from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The [manifest](data/MANIFEST.md) records the vintage, conversion and checksums.

Each row compares an equal allocation across industries with a fully invested minimum-risk portfolio on the same history. Returns and losses are decimals. CVaR and MAD use daily observations. CDaR measures additive drawdown along the entire path. These are in-sample estimates without trading costs or a return floor. Holdings count weights above $10^{-9}$.

<!-- measured -->
### In-sample portfolios

| Objective | Equal-weight risk | Minimum risk | Mean daily return at minimum | Holdings | Master solves | Absolute gap vs SciPy LP |
|---|---:|---:|---:|---:|---:|---:|
| 95% CVaR | 0.02900430 | 0.02065405 | 0.00042118 | 10 | 138 | 1.04e-17 |
| 95% CDaR | 0.36978392 | 0.17284227 | 0.00040622 | 7 | 76 | 1.11e-16 |
| MAD | 0.00825197 | 0.00607591 | 0.00043332 | 16 | 325 | 1.37e-12 |

### Same-host timings

Apple M5 Max, 9 measured runs after 2 warmups. Each rolling sample averages 128 evaluations. Speedup is the engine median divided by the Rust median for that workload.

| Workload | Engine | Median (ms) | Rust speedup | Max absolute difference vs Rust |
|---|---|---:|---:|---:|
| Rolling VaR + CVaR | Rust | 0.054667 | 1.00× | 0 |
| Rolling VaR + CVaR | Clang -O3 -mcpu=native | 0.054688 | 1.00× | 0 |
| Rolling VaR + CVaR | NumPy | 8.325376 | 152.29× | 2.78e-17 |
| Rolling VaR + CVaR | SciPy BLAS + NumPy | 8.341608 | 152.59× | 2.78e-17 |
| CVaR frontier | Rust | 38.806875 | 1.00× | 0 |
| CVaR frontier | SciPy linprog (HiGHS) | 809.317834 | 20.86× | 3.12e-17 |
<!-- /measured -->

[Raw samples, versions, targets, SHA-256 digests and errors](benchmarks/results.json)

* **Rolling risk** projects the entire panel at equal weights and returns a loss cutoff and 95% CVaR for each of 6,497 overlapping 252-day windows. Rust and C use 32-row blocks and maintain a sorted prefix of the worst losses. They refill it by partial selection. NumPy and SciPy BLAS project once and use vectorized NumPy partitioning across windows. The speed ratios include the difference in window algorithms.
* **Frontier** times two 95% CVaR optimizations on the full panel. The first floor is the equal-weight mean return. The second is the 80th percentile of industry means. Rust starts a fresh master per trace and reuses cuts between targets. SciPy solves two full shortfall LPs with preassembled sparse matrices. Both use HiGHS. Clang is a rolling-kernel reference only.
* **Parity** compares all 12,994 rolling outputs and both frontier objectives, with an absolute limit of $10^{-10}$. Different optimal weight vectors can attain the same risk. Verification recomputes portfolio risk, budget and returns and checks Euler additivity. Separate full LPs verify the three budget-only minima above. A smaller real slice also checks six frontier optima, explicitly enumerating preceding peaks for CDaR.
* **Timing** excludes process startup, loading, data layout and output formatting. Native builds target the host CPU. The rolling kernels use one thread and reusable native buffers. BLAS and Rayon thread limits are one. Small timing differences vary with scheduling. Rscript was absent from PATH. MATLAB and Stata were not timed.

## Run locally

Use stable Rust, Cargo, CMake, a C++ compiler and libclang. Verification also needs rustfmt, Clippy, Clang and Python 3.11+ with NumPy and SciPy. Set `PYTHON` to select an interpreter. The script prefers the staged scientific environment when present, then `python3`.

```sh
cargo build --release --locked
target/release/cvarport-cli data/ff49.csv cvar:0.95 --rank
target/release/cvarport-cli data/ff49.csv cdar:0.95 0.0004 0.0005
target/release/cvarport-cli data/ff49.csv mad --bootstrap 1000 20 42
./scripts/verify.sh
```

The CLI prints one JSON object per solution. Targets are nondecreasing minimum net returns per observation. An infeasible target fails the trace. Output includes asset order, weights, gross risk, net return, turnover, costs, tracking error when requested, solve count, master bound and, for CVaR, Euler contributions.

`./scripts/verify.sh` writes fresh measurements to `target/results.json` and checks the published tables against the saved receipt. Use `./scripts/verify.sh --record` to replace the receipt and regenerate the tables locally. There are no hosted workflows.

### Inputs and constraints

CSV accepts a headerless numeric matrix, a row of unique text labels, or a header beginning with `date`. JSON files use a numeric matrix or an object with `assets`, `returns` and optional `dates`. Supply dates as strictly increasing YYYYMMDD or YYYY-MM-DD strings. Each row holds one observation in decimal units. No percentage conversion is applied.

CSV blanks, NA, N/A, NaN and null, and JSON nulls fail by default. `--drop-missing` omits whole incomplete rows and reports the count. This joins the remaining observations into a single CDaR path. Invalid dates, infinities and ragged rows fail.

For a constrained run on the first six industries over the last 252 observations, use the same column order in both JSON files.

```sh
python3 - <<'PY'
import csv, json
from pathlib import Path

with open("data/ff49.csv") as f:
    header, *rows = csv.reader(f)
rows = rows[-252:]
panel = dict(assets=header[1:7], dates=[r[0] for r in rows],
             returns=[list(map(float, r[1:7])) for r in rows])
limits = dict(caps=[0.6]*6, cardinality=3, min_buy=[0.1]*6,
              groups=[[[1, 1, 0, 0, 0, 0], 0.25, 0.75]],
              tracking=[[1/6]*6, 0.01],
              trading=dict(initial=[1/6]*6, rates=[0.0001]*6,
                           max_cost=0.00012, max_turnover=1.2))
Path("target/panel.json").write_text(json.dumps(panel))
Path("target/limits.json").write_text(json.dumps(limits))
PY
target/release/cvarport-cli target/panel.json cvar:0.95 --constraints target/limits.json
```

Each group is a coefficient vector with lower and upper exposure bounds. A binary selector links a held weight to its minimum buy-in and cap. Cardinality limits the number selected. Turnover is the full sum of absolute weight changes. Proportional trading costs reduce the mean return used for targets. Risk uses gross returns.

Tracking error is the population standard deviation of benchmark-relative returns. A thin SVD of centered scenarios supplies a reusable factor for tangent cuts, including when assets are collinear. Singular values at or below the largest times machine epsilon times the larger matrix dimension are discarded. `--rank` reports the retained rank. Final tracking error is recomputed on the original observations.

## Library

Add `cvarport-core` as a path dependency pointing to `crates/cvarport-core`.

```rust
use cvarport_core::{Constraints, Error, Risk, Scenarios};

fn allocate(set: &Scenarios, targets: &[f64]) -> Result<Vec<Vec<f64>>, Error> {
    let points = set.frontier(Risk::Cvar(0.95), &Constraints::default(), targets)?;
    let mut eval = set.evaluator();
    points.iter().map(|p| eval.euler_cvar(&p.weights, 0.95)).collect()
}
```

Use `Panel::read(path, false)?.scenarios` for file input or `Scenarios::new(asset_count, row_major_returns)` for in-memory data. `Evaluator::rolling_cvar` fills a caller-owned slice of cutoff and CVaR pairs, one per complete window. `Evaluator::evaluate` computes a value and stores the latest subgradient.

## Model and limits

* **Rockafellar–Uryasev CVaR** minimizes $q + \sum_t (L_t-q)_+ / [N(1-\alpha)]$ over the cutoff $q$ for losses $L_t=-r_t^T w$ and $0 \le \alpha < 1$. Strict exceedances take full mass. Cutoff ties share the remaining fractional mass. Euler contributions multiply each weight by its selected subgradient component.
* **CDaR** applies the same functional to the running peak minus cumulative additive return. The path starts at zero and includes the current point in the peak. A difference array accumulates peak-to-trough intervals for the subgradient.
* **Konno–Yamazaki MAD** averages absolute deviations from the portfolio mean. Its subgradient uses centered returns and zero at an exact kink.
* **Uncertainty** uses `--bootstrap REPS BLOCK SEED` for a circular moving-block bootstrap of portfolio returns. It reports the sample standard deviation of risk estimates and the central 95% percentile interval with linear interpolation. Weights remain fixed. This omits uncertainty from choosing the portfolio. Regression covariance estimators such as HC, cluster-robust and HAC standard errors are outside this model.

Scenarios have equal probabilities. CDaR uses one path without compounding. There are no short positions or fixed ticket charges. The solver stops at an absolute risk cut tolerance of $5 \times 10^{-11}$ and checks the recomputed risk against the master bound within $10^{-10}$. It allows 4,096 solves per target, with no time limit on an individual integer solve. Ill-scaled or nearly infeasible models can return a numerical error. The blocked projection layout retains a second copy of the return matrix.
