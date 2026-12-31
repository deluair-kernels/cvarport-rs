use super::{Error, Evaluator, Risk};
use rand::{rngs::SmallRng, Rng, SeedableRng};

#[derive(serde::Serialize)]
pub struct Bootstrap {
    pub replicates: usize,
    pub block: usize,
    pub seed: u64,
    pub standard_error: f64,
    pub percentile_95: [f64; 2],
}

impl Evaluator<'_> {
    /// One [loss cutoff, CVaR] per complete window, oldest first.
    pub fn rolling_cvar(
        &mut self,
        w: &[f64],
        window: usize,
        alpha: f64,
        out: &mut [[f64; 2]],
    ) -> Result<(), Error> {
        if window == 0
            || window > self.values.len()
            || !(0.0..1.0).contains(&alpha)
            || out.len() != self.values.len() - window + 1
        {
            return Err(Error::Invalid);
        }
        self.project(w)?;
        let buf = &mut self.scratch[..window];
        let mass = (1. - alpha) * window as f64;
        let k = (mass.ceil() as usize).clamp(1, window) - 1;
        let capacity = (2 * (k + 1)).min(window);
        let mut known = 0;
        let mut previous = [0.; 2];
        for (i, result) in out.iter_mut().enumerate() {
            // Keep a sorted prefix of the worst losses. Anything omitted is
            // <= its minimum, including ties. Refill only if the prefix runs out.
            if i > 0 {
                let old = self.values[i - 1];
                let new = self.values[i + window - 1];
                let sorted = &mut buf[..known];
                let floor = sorted[known - 1];
                if old < floor && new <= floor {
                    *result = previous;
                    continue;
                }
                // If the outgoing loss was outside the prefix, use any spare
                // slot to retain the incoming loss without discarding the floor.
                let from = if old < floor && known < capacity {
                    known
                } else if old <= floor {
                    known - 1
                } else {
                    sorted.partition_point(|&v| v > old)
                };
                if new < floor && known < window {
                    sorted.copy_within(from + 1.., from);
                    known -= 1;
                } else {
                    let to = sorted.partition_point(|&v| v > new);
                    if from == known {
                        buf.copy_within(to..known, to + 1);
                        buf[to] = new;
                        known += 1;
                    } else if from < to {
                        sorted.copy_within(from + 1..to, from);
                        sorted[to - 1] = new;
                    } else {
                        sorted.copy_within(to..from, to + 1);
                        sorted[to] = new;
                    }
                }
            }
            if known <= k {
                buf.copy_from_slice(&self.values[i..i + window]);
                if capacity < window {
                    buf.select_nth_unstable_by(capacity - 1, |a, b| {
                        b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
                buf[..capacity]
                    .sort_unstable_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                known = capacity;
            }
            let sorted = &buf[..known];
            let q = sorted[k];
            let excess = sorted[..k].iter().map(|v| v - q).sum::<f64>();
            *result = [q, q + excess / mass];
            previous = *result;
            if !result[1].is_finite() {
                return Err(Error::Numerical);
            }
        }
        Ok(())
    }

    /// Circular moving blocks of portfolio returns, holding the allocation fixed.
    pub fn bootstrap(
        &mut self,
        w: &[f64],
        risk: Risk,
        replicates: usize,
        block: usize,
        seed: u64,
    ) -> Result<Bootstrap, Error> {
        let n = self.values.len();
        if block == 0 || block > n || replicates < 2 {
            return Err(Error::Invalid);
        }
        self.project(w)?;
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut estimates = Vec::new();
        estimates
            .try_reserve_exact(replicates)
            .map_err(|_| Error::Invalid)?;
        let mut mean = 0.;
        let mut m2 = 0.;
        for i in 1..=replicates {
            for chunk in self.scratch.chunks_mut(block) {
                let first = rng.random_range(0..n);
                for (j, x) in chunk.iter_mut().enumerate() {
                    *x = self.values[(first + j) % n];
                }
            }
            let sample = &mut self.scratch;
            let estimate = match risk {
                Risk::Mad => {
                    let avg = sample.iter().sum::<f64>() / n as f64;
                    sample.iter().map(|x| (x - avg).abs()).sum::<f64>() / n as f64
                }
                Risk::Cvar(a) | Risk::Cdar(a) => {
                    if !(0.0..1.0).contains(&a) {
                        return Err(Error::Invalid);
                    }
                    if matches!(risk, Risk::Cdar(_)) {
                        let mut dd: f64 = 0.;
                        for x in sample.iter_mut() {
                            dd += *x;
                            if !dd.is_finite() {
                                return Err(Error::Numerical);
                            }
                            dd = dd.max(0.);
                            *x = dd;
                        }
                    }
                    let mass = (1. - a) * n as f64;
                    let k = (mass.ceil() as usize).clamp(1, n) - 1;
                    let (above, q, _) = sample.select_nth_unstable_by(k, |x, y| y.total_cmp(x));
                    *q + above.iter().map(|x| x - *q).sum::<f64>() / mass
                }
            };
            let delta = estimate - mean;
            mean += delta / i as f64;
            m2 += delta * (estimate - mean);
            estimates.push(estimate);
        }
        if !m2.is_finite() || m2 < 0. {
            return Err(Error::Numerical);
        }
        estimates.sort_unstable_by(f64::total_cmp);
        let percentile = |p: f64| {
            let h = p * (replicates - 1) as f64;
            let i = h.floor() as usize;
            estimates[i] + (h - i as f64) * (estimates[i + 1] - estimates[i])
        };
        Ok(Bootstrap {
            replicates,
            block,
            seed,
            standard_error: (m2 / (replicates - 1) as f64).sqrt(),
            percentile_95: [percentile(0.025), percentile(0.975)],
        })
    }
}
