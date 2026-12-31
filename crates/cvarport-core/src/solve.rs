use super::*;
use highs::{HighsModelStatus, Model, RowProblem, Sense};

#[derive(Default)]
pub struct Constraints {
    pub caps: Option<Vec<f64>>,
    pub groups: Vec<(Vec<f64>, f64, f64)>,
    pub trading: Option<Trading>,
    pub tracking: Option<(Vec<f64>, f64)>,
    pub cardinality: Option<usize>,
    pub min_buy: Option<Vec<f64>>,
}
pub struct Trading {
    pub initial: Vec<f64>,
    pub rates: Vec<f64>,
    pub max_turnover: Option<f64>,
    pub max_cost: Option<f64>,
}
#[derive(Debug)]
pub struct Portfolio {
    pub weights: Vec<f64>,
    pub risk: f64,
    pub net_return: f64,
    pub cost: f64,
    pub turnover: f64,
    pub tracking_error: Option<f64>,
    pub iterations: usize,
}

fn valid(x: &[f64], n: usize) -> bool {
    x.len() == n && x.iter().all(|v| v.is_finite())
}
fn positive(x: f64) -> bool {
    x >= 0. && x.is_finite()
}

impl Evaluator<'_> {
    fn tracking(&mut self, w: &[f64], b: &[f64]) -> Result<f64, Error> {
        let n = self.values.len() as f64;
        for ((v, x), y) in self.gradient.iter_mut().zip(w).zip(b) {
            *v = x - y;
        }
        let mean = dot(&self.gradient, self.set.means());
        let rows = self.set.data.chunks_exact(w.len());
        let mut sum = 0.;
        for (v, row) in self.values.iter_mut().zip(rows.clone()) {
            *v = dot(row, &self.gradient) - mean;
            sum += *v * *v;
        }
        let te = (sum / n).sqrt();
        self.gradient.fill(0.);
        if te > 0. {
            let mut balance = 0.;
            for (v, row) in self.values.iter().zip(rows) {
                let scale = v / (te * n);
                add(&mut self.gradient, row, scale);
                balance += scale;
            }
            add(&mut self.gradient, self.set.means(), -balance);
        }
        self.checked(te)
    }
}

impl Scenarios {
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
        let mut lp = RowProblem::new();
        let x: Vec<_> = caps
            .iter()
            .map(|&cap| lp.add_column(0., 0.0..=cap))
            .collect();
        let z = lp.add_column::<f64, _>(1., ..);
        let row = |a: &[f64]| x.iter().copied().zip(a.iter().copied()).collect::<Vec<_>>();
        lp.add_row(1.0..=1., x.iter().map(|&j| (j, 1.)));
        for (a, l, h) in &c.groups {
            if !valid(a, m) || !l.is_finite() || !h.is_finite() || l > h {
                return Err(Error::Invalid);
            }
            lp.add_row(*l..=*h, row(a));
        }
        if c.cardinality.is_some() || c.min_buy.is_some() {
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
                costs.push((d, t.rates[i]));
                ret.push((d, -t.rates[i]));
            }
            if let Some(v) = t.max_cost {
                lp.add_row(..=v, costs);
            }
            if let Some(v) = t.max_turnover {
                lp.add_row(..=v, trades);
            }
        }
        let mut eval = self.evaluator();
        eval.evaluate(&vec![1. / m as f64; m], risk)?;
        let plane = |g: &[f64]| {
            let mut r = row(g);
            r.push((z, -1.));
            r
        };
        lp.add_row(..=0., plane(eval.gradient()));
        let mut model = lp
            .try_optimise(Sense::Minimise)
            .map_err(|_| Error::Numerical)?;
        model.make_quiet();
        for key in [
            "primal_feasibility_tolerance",
            "dual_feasibility_tolerance",
            "mip_feasibility_tolerance",
            "mip_rel_gap",
            "mip_abs_gap",
        ] {
            model.set_option(key, 1e-9);
        }
        let mut out = Vec::new();
        for &target in targets {
            if let Some(v) = target {
                model
                    .try_add_row(v.., ret.iter().copied())
                    .map_err(|_| Error::Numerical)?;
            }
            for iterations in 1..=4096 {
                let solved = model.try_solve().map_err(|_| Error::Numerical)?;
                if solved.status() != HighsModelStatus::Optimal {
                    return Err(Error::Solver(solved.status()));
                }
                let solution = solved.get_solution();
                let w = &solution.columns()[..m];
                let lower = solved.objective_value();
                model = Model::from(solved);
                let value = eval.evaluate(w, risk)?;
                if !lower.is_finite() || lower > value + 1e-8 {
                    return Err(Error::Numerical);
                }
                let mut repeat = value > lower + 1e-8;
                if repeat {
                    model
                        .try_add_row(..=0., plane(eval.gradient()))
                        .map_err(|_| Error::Numerical)?;
                }
                let mut tracking_error = None;
                if let Some((b, limit)) = &c.tracking {
                    let te = eval.tracking(w, b)?;
                    tracking_error = Some(te);
                    if te > *limit + 1e-8 {
                        let g = eval.gradient();
                        model
                            .try_add_row(..=limit + dot(g, b), row(g))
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
                let tol = 1e-8;
                if !net_return.is_finite()
                    || !turnover.is_finite()
                    || target.is_some_and(|v| net_return < v - tol)
                    || (w.iter().sum::<f64>() - 1.).abs() > tol
                    || w.iter().enumerate().any(|(i, &v)| {
                        v < -tol || v > caps[i] + tol || (v > tol && v < buy[i] - tol)
                    })
                    || c.cardinality
                        .is_some_and(|k| w.iter().filter(|&&v| v > tol).count() > k)
                    || c.groups.iter().any(|(a, l, h)| {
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
                });
                break;
            }
        }
        Ok(out)
    }
}
