use super::*;
use highs::{HighsModelStatus, Model, RowProblem, Sense};

use nalgebra::{DMatrix, DVector};
const SCALE: f64 = 1000.;
const TOL: f64 = 5e-11;

#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Constraints {
    pub caps: Option<Vec<f64>>,
    pub groups: Vec<(Vec<f64>, f64, f64)>,
    pub trading: Option<Trading>,
    pub tracking: Option<(Vec<f64>, f64)>,
    pub cardinality: Option<usize>,
    pub min_buy: Option<Vec<f64>>,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trading {
    pub initial: Vec<f64>,
    pub rates: Vec<f64>,
    pub max_turnover: Option<f64>,
    pub max_cost: Option<f64>,
}
#[derive(Debug, serde::Serialize)]
pub struct Portfolio {
    pub weights: Vec<f64>,
    pub risk: f64,
    pub net_return: f64,
    pub cost: f64,
    pub turnover: f64,
    pub tracking_error: Option<f64>,
    pub iterations: usize,
    pub master_bound: f64,
}

fn valid(x: &[f64], n: usize) -> bool {
    x.len() == n && x.iter().all(|v| v.is_finite())
}
fn positive(x: f64) -> bool {
    x >= 0. && x.is_finite()
}

impl Scenarios {
    fn tracking_factor(&self) -> Result<&DMatrix<f64>, Error> {
        if let Some(f) = self.factor.get() {
            return Ok(f);
        }
        let n = self.observations();
        let m = self.means.len();
        let centered = DMatrix::from_fn(n, m, |i, j| self.data[i * m + j] - self.means[j]);
        if !centered.iter().all(|x| x.is_finite()) {
            return Err(Error::Numerical);
        }
        let svd = nalgebra::linalg::SVD::try_new(centered, false, true, f64::EPSILON, 10000)
            .ok_or(Error::Numerical)?;
        let s = svd.singular_values;
        if !s.iter().all(|x| x.is_finite()) {
            return Err(Error::Numerical);
        }
        let cutoff = s[0] * n.max(m) as f64 * f64::EPSILON;
        let rank = s.iter().take_while(|&&x| x > cutoff).count();
        let vt = svd.v_t.ok_or(Error::Numerical)?;
        let scale = (n as f64).sqrt();
        let f = DMatrix::from_fn(rank, m, |i, j| s[i] / scale * vt[(i, j)]);
        Ok(self.factor.get_or_init(|| f))
    }
    pub fn centered_rank(&self) -> Result<usize, Error> {
        Ok(self.tracking_factor()?.nrows())
    }
    pub fn minimize(
        &self,
        risk: Risk,
        c: &Constraints,
        target: Option<f64>,
    ) -> Result<Portfolio, Error> {
        Ok(self.trace(risk, c, &[target])?.remove(0))
    }
    /// Trace increasing minimum net returns, retaining all supporting planes.
    pub fn frontier(
        &self,
        risk: Risk,
        c: &Constraints,
        targets: &[f64],
    ) -> Result<Vec<Portfolio>, Error> {
        if targets.is_empty() || targets.windows(2).any(|s| s[0] > s[1]) {
            return Err(Error::Invalid);
        }
        self.trace(
            risk,
            c,
            &targets.iter().copied().map(Some).collect::<Vec<_>>(),
        )
    }
    fn trace(
        &self,
        risk: Risk,
        c: &Constraints,
        targets: &[Option<f64>],
    ) -> Result<Vec<Portfolio>, Error> {
        let m = self.means.len();
        let caps = c.caps.clone().unwrap_or_else(|| vec![1.; m]);
        let buy = c.min_buy.clone().unwrap_or_else(|| vec![0.; m]);
        if !valid(&caps, m)
            || !valid(&buy, m)
            || caps.iter().chain(&buy).any(|x| !(0.0..=1.).contains(x))
            || c.cardinality.is_some_and(|k| k == 0 || k > m)
            || c.tracking
                .as_ref()
                .is_some_and(|(b, t)| !valid(b, m) || !positive(*t))
            || targets.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(Error::Invalid);
        }
        let mut tracking = if let Some((b, limit)) = &c.tracking {
            let f = self.tracking_factor()?;
            Some((
                f,
                b,
                *limit,
                DVector::zeros(m),
                DVector::zeros(f.nrows()),
                DVector::zeros(m),
            ))
        } else {
            None
        };
        let mut lp = RowProblem::new();
        let x: Vec<_> = caps
            .iter()
            .map(|&cap| lp.add_column(0., 0.0..=cap))
            .collect();
        let z = lp.add_column::<f64, _>(1., ..);
        let row = |a: &[f64]| x.iter().copied().zip(a.iter().copied()).collect::<Vec<_>>();
        lp.add_row(1.0..=1., x.iter().map(|&j| (j, 1.)));
        let mut groups = Vec::with_capacity(c.groups.len());
        for (a, l, h) in &c.groups {
            if !valid(a, m) || !l.is_finite() || !h.is_finite() || l > h {
                return Err(Error::Invalid);
            }
            // HiGHS drops tiny matrix entries on import. A change in units
            // must not erase a whole group or weaken the feasibility check.
            let scale = a.iter().fold(0_f64, |s, x| s.max(x.abs()));
            if scale == 0. {
                if *l > 0. || *h < 0. {
                    return Err(Error::Solver(HighsModelStatus::Infeasible));
                }
                continue;
            }
            if *l > scale || *h < -scale {
                return Err(Error::Solver(HighsModelStatus::Infeasible));
            }
            let lower = (l / scale).max(-1.);
            let upper = (h / scale).min(1.);
            let coeffs: Vec<_> = a.iter().map(|x| x / scale).collect();
            lp.add_row(lower..=upper, row(&coeffs));
            groups.push((coeffs, lower, upper));
        }
        let integer = c.cardinality.is_some_and(|k| k < m) || buy.iter().any(|&v| v > 0.);
        if integer {
            let mut flags = Vec::new();
            for i in 0..m {
                let y = lp.add_integer_column(0., 0..=1);
                lp.add_row(..=0., [(x[i], 1.), (y, -caps[i])]);
                lp.add_row(0.0.., [(x[i], 1.), (y, -buy[i])]);
                flags.push((y, 1.));
            }
            if let Some(k) = c.cardinality {
                lp.add_row(..=k as f64, flags);
            }
        }
        let mut ret = row(&self.means);
        if let Some(t) = &c.trading {
            if !valid(&t.initial, m)
                || !valid(&t.rates, m)
                || t.rates.iter().any(|r| *r < 0.)
                || t.max_cost
                    .into_iter()
                    .chain(t.max_turnover)
                    .any(|v| !positive(v))
            {
                return Err(Error::Invalid);
            }
            let mut trades = Vec::new();
            let mut costs = Vec::new();
            for (i, &j) in x.iter().enumerate() {
                let d = lp.add_column(0., 0.0..);
                lp.add_row(..=t.initial[i], [(j, 1.), (d, -1.)]);
                lp.add_row(..=-t.initial[i], [(j, -1.), (d, -1.)]);
                trades.push((d, 1.));
                costs.push((d, SCALE * t.rates[i]));
                ret.push((d, -t.rates[i]));
            }
            if let Some(v) = t.max_cost {
                lp.add_row(..=v * SCALE, costs);
            }
            if let Some(v) = t.max_turnover {
                lp.add_row(..=v, trades);
            }
        }
        for (_, v) in &mut ret {
            *v *= SCALE;
        }
        let mut eval = self.evaluator();
        eval.evaluate(&vec![1. / m as f64; m], risk)?;
        let plane = |g: &[f64]| {
            let mut r = Vec::with_capacity(m + 1);
            r.extend(x.iter().zip(g).map(|(&j, &a)| (j, a * SCALE)));
            r.push((z, -1.));
            r
        };
        lp.add_row(..=0., plane(eval.gradient()));
        let mut model = lp
            .try_optimise(Sense::Minimise)
            .map_err(|_| Error::Numerical)?;
        model.make_quiet();
        model
            .try_set_option("threads", 1)
            .map_err(|_| Error::Numerical)?;
        for key in [
            "primal_feasibility_tolerance",
            "dual_feasibility_tolerance",
            "mip_feasibility_tolerance",
            "mip_rel_gap",
            "mip_abs_gap",
        ] {
            model
                .try_set_option(key, 1e-10)
                .map_err(|_| Error::Numerical)?;
        }
        model
            .try_set_option("small_matrix_value", 1e-12)
            .map_err(|_| Error::Numerical)?;
        let mut out = Vec::new();
        for &target in targets {
            if let Some(v) = target {
                model
                    .try_add_row(v * SCALE.., ret.iter().copied())
                    .map_err(|_| Error::Numerical)?;
            }
            for iterations in 1..=4096 {
                let solved = model.try_solve().map_err(|_| Error::Numerical)?;
                if solved.status() != HighsModelStatus::Optimal {
                    return Err(Error::Solver(solved.status()));
                }
                let solution = solved.get_solution();
                let w = &solution.columns()[..m];
                let incumbent = solved.objective_value() / SCALE;
                let lower = if integer {
                    solved
                        .double_info_value(c"mip_dual_bound")
                        .map_err(|_| Error::Numerical)?
                        / SCALE
                } else {
                    incumbent
                };
                model = Model::from(solved);
                let value = eval.evaluate(w, risk)?;
                if !lower.is_finite() || !incumbent.is_finite() || lower > value + TOL {
                    return Err(Error::Numerical);
                }
                let mut repeat = value > incumbent + TOL;
                if repeat {
                    model
                        .try_add_row(..=0., plane(eval.gradient()))
                        .map_err(|_| Error::Numerical)?;
                }
                let mut tracking_error = None;
                if let Some((f, b, limit, d, y, g)) = &mut tracking {
                    for j in 0..m {
                        d[j] = w[j] - b[j];
                    }
                    y.gemv(1., f, d, 0.);
                    let te = y.norm();
                    if !te.is_finite() {
                        return Err(Error::Numerical);
                    }
                    if te > *limit + TOL {
                        g.gemv_tr(SCALE / te, f, y, 0.);
                        model
                            .try_add_row(
                                ..=*limit * SCALE + dot(g.as_slice(), b),
                                row(g.as_slice()),
                            )
                            .map_err(|_| Error::Numerical)?;
                        repeat = true;
                    }
                }
                if repeat {
                    if iterations == 4096 {
                        return Err(Error::IterationLimit);
                    }
                    continue;
                }
                let (mut turnover, mut cost) = (0., 0.);
                if let Some(t) = &c.trading {
                    for ((u, v), r) in w.iter().zip(&t.initial).zip(&t.rates) {
                        turnover += (u - v).abs();
                        cost += (u - v).abs() * r;
                    }
                }
                let net_return = dot(w, &self.means) - cost;
                // Recheck the original constraints independently of the scaled master.
                if let Some((b, limit)) = &c.tracking {
                    let mean = dot(w, &self.means) - dot(b, &self.means);
                    let variance = self
                        .data
                        .chunks_exact(m)
                        .map(|r| (dot(r, w) - dot(r, b) - mean).powi(2))
                        .sum::<f64>()
                        / self.observations() as f64;
                    let te = variance.sqrt();
                    if !te.is_finite() || te > *limit + 1e-10 {
                        return Err(Error::Numerical);
                    }
                    tracking_error = Some(te);
                }
                let tol = 1e-9;
                if value - lower > 1e-10
                    || !net_return.is_finite()
                    || !turnover.is_finite()
                    || target.is_some_and(|v| net_return < v - tol)
                    || (w.iter().sum::<f64>() - 1.).abs() > tol
                    || w.iter().enumerate().any(|(i, &v)| {
                        v < -tol || v > caps[i] + tol || (v > tol && v < buy[i] - tol)
                    })
                    || c.cardinality
                        .is_some_and(|k| w.iter().filter(|&&v| v > tol).count() > k)
                    || groups.iter().any(|(a, l, h)| {
                        let exposure = dot(a, w);
                        !exposure.is_finite() || exposure < l - tol || exposure > h + tol
                    })
                    || c.trading.as_ref().is_some_and(|t| {
                        t.max_cost.is_some_and(|v| cost > v + tol)
                            || t.max_turnover.is_some_and(|v| turnover > v + tol)
                    })
                {
                    return Err(Error::Numerical);
                }
                out.push(Portfolio {
                    weights: w.to_vec(),
                    risk: value,
                    net_return,
                    cost,
                    turnover,
                    tracking_error,
                    iterations,
                    master_bound: lower,
                });
                break;
            }
        }
        Ok(out)
    }
}
