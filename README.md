# cvarport-rs

Long-only portfolio optimization with empirical CVaR, conditional drawdown at risk (CDaR), and mean absolute deviation (MAD). The Rust library separates scenario evaluation from a HiGHS linear or mixed-integer master problem. The CLI reads a headerless matrix of decimal returns, one observation per row and one asset per column.

## Run

Use stable Rust with Cargo, CMake, a C++ compiler and libclang for the native HiGHS build. For local verification install rustfmt, Clippy, Clang and uv.

```sh
cargo build --release --locked
target/release/cvarport-cli returns.csv cvar:0.95
target/release/cvarport-cli returns.csv cdar:0.90 0.0001 0.0002
target/release/cvarport-cli returns.csv mad
scripts/verify.sh
```

Optional arguments are increasing minimum net returns per observation. Each output line is a JSON object containing risk, net return and weights in column order. An infeasible target fails the entire trace. Use the library for additional constraints.

## Library

From a sibling package, add `cvarport-core` as a path dependency pointing to `crates/cvarport-core`.

```rust
use cvarport_core::{Constraints, Error, Risk, Scenarios};

fn allocate(assets: usize, returns: Vec<f64>, targets: &[f64])
    -> Result<Vec<Vec<f64>>, Error>
{
    let scenarios = Scenarios::new(assets, returns)?;
    let limits = Constraints {
        cardinality: Some(assets.min(20)),
        min_buy: Some(vec![0.01; assets]),
        ..Default::default()
    };
    let points = scenarios.frontier(Risk::Cvar(0.95), &limits, targets)?;
    let mut eval = scenarios.evaluator();
    points.iter().map(|p| eval.euler_cvar(&p.weights, 0.95)).collect()
}
```

The example returns per-asset Euler contributions for each portfolio. For a single solution use `scenarios.minimize(risk, &limits, None)`. Reuse an evaluator to compute values and borrow its latest gradient without allocating scenario buffers on each call.

## Model

Let $r_t$ be row $t$, $x_t=r_t^T w$, and $N$ the number of equally weighted observations. The budget is $\sum_j w_j=1$ with nonnegative weights.

* **CVaR** minimizes the Rockafellar–Uryasev tail functional $\min_q [q+\sum_t (L_t-q)_+/(N(1-\alpha))]$ for $L_t=-x_t$ and $0\le\alpha<1$. An order statistic selects the cutoff. Observations above it receive full tail mass and ties split the remainder equally. Euler contributions $w_j g_j$ sum to CVaR for the selected subgradient $g$.
* **CDaR** uses the same functional on $L_t=\max_{0\le s\le t} S_s-S_t$, where $S_0=0$ and $S_t=\sum_{i=1}^t x_i$. Rows must be chronological. A difference array aggregates peak-to-trough intervals for the gradient.
* **Konno–Yamazaki MAD** is $\sum_t |x_t-\bar x|/N$. Its subgradient uses centered returns and zero at an exact kink.

The master adds supporting planes $z\ge g^T w$ until recomputed risk is within an absolute tolerance of $10^{-8}$ of the master objective. Increasing targets retain all previous cuts. Tracking error uses the population standard deviation of $r_t^T(w-b)$ for benchmark weights $b$. Violations add tangent inequalities to the master.

`caps` bounds individual weights. Each `groups` tuple gives coefficients and lower and upper exposure limits. With binary selectors $y_j$, minimum purchases and cardinality impose $m_j y_j\le w_j\le u_j y_j$ and $\sum_j y_j\le K$. `Trading` limits full turnover $\sum_j |w_j-w_j^0|$ and proportional cost $\sum_j c_j |w_j-w_j^0|$. Cost reduces the return used for targets. The risk objective uses gross returns.

## Kernel measurements

[Raw timings, checksums and versions](benchmarks/results.json) on Apple M5 Max. Each run evaluates CVaR at 0.96875 and its full gradient on 16,384 rows by 512 assets. The table uses nine in-process runs after two warmups. Input generation, loading, workspace setup and process startup are excluded.

| Implementation | Median (ms) | Median / Rust (8 workers) |
|---|---:|---:|
| NumPy | 0.611583 | 1.37× |
| SciPy BLAS with NumPy selection | 0.605208 | 1.35× |
| Clang -O3, serial | 0.918000 | 2.05× |
| Rust, serial | 0.936500 | 2.09× |
| Rust, 8 Rayon workers | 0.447750 | 1.00× |

Serial Rust was 2.0% slower than serial C here. BLAS thread limits were set to one. The benchmark uses deterministic binary fractions for exact cross-language checksum comparison. It measures arithmetic throughput only. Full optimization time also depends on the number of cuts and integer search nodes. No MATLAB comparison was run.

## Limits

One additive path for CDaR, equal scenario probabilities, continuous portfolio weights and proportional trading costs. No compounding, short positions or fixed ticket charges. Use decimal-scale inputs. Near-degenerate models are sensitive to solver tolerances. Each target has a 4,096-iteration limit and no time bound on an individual mixed-integer solve. The library returns an error on nonconvergence.
