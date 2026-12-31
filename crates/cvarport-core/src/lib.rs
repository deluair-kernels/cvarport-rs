//! Equal-probability scenarios, row-major decimal returns.
use rayon::prelude::*;
mod input;
mod rolling;
mod solve;
pub use input::Panel;
pub use rolling::Bootstrap;
const BLOCK: usize = 32;
pub use solve::*;

#[derive(Clone, Copy, Debug)]
pub enum Risk {
    Cvar(f64),
    Cdar(f64),
    Mad,
}

#[derive(Debug)]
pub enum Error {
    Invalid,
    Solver(highs::HighsModelStatus),
    Numerical,
    IterationLimit,
}

pub struct Scenarios {
    data: Vec<f64>,
    means: Vec<f64>,
    blocks: Vec<[f64; BLOCK]>,
    factor: std::sync::OnceLock<nalgebra::DMatrix<f64>>,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut s = [0.; 8];
    let (a, tail) = x.as_chunks::<8>();
    let (b, end) = y.as_chunks::<8>();
    for (u, v) in a.iter().zip(b) {
        for j in 0..8 {
            s[j] += u[j] * v[j];
        }
    }
    s.iter().sum::<f64>() + tail.iter().zip(end).map(|(u, v)| u * v).sum::<f64>()
}
fn add(dst: &mut [f64], src: &[f64], scale: f64) {
    for (a, b) in dst.iter_mut().zip(src) {
        *a += scale * b;
    }
}
impl Scenarios {
    pub fn new(assets: usize, data: Vec<f64>) -> Result<Self, Error> {
        if assets == 0
            || data.is_empty()
            || !data.len().is_multiple_of(assets)
            || data.iter().any(|x| !x.is_finite())
        {
            return Err(Error::Invalid);
        }
        let mut means = vec![0.; assets];
        let n = data.len() / assets;
        let mut correction = vec![0.; assets];
        let mut constant = vec![true; assets];
        let mut blocks = vec![[0.; BLOCK]; n.div_ceil(BLOCK) * assets];
        for (i, row) in data.chunks_exact(assets).enumerate() {
            for (j, &r) in row.iter().enumerate() {
                constant[j] &= r == data[j];
                let y = r / n as f64 - correction[j];
                let sum = means[j] + y;
                correction[j] = (sum - means[j]) - y;
                means[j] = sum;
                blocks[(i / BLOCK) * assets + j][i % BLOCK] = r;
            }
        }
        for j in 0..assets {
            if constant[j] {
                means[j] = data[j];
            }
        }
        if means.iter().any(|x| !x.is_finite()) {
            return Err(Error::Numerical);
        }
        Ok(Self {
            data,
            means,
            blocks,
            factor: Default::default(),
        })
    }
    pub fn observations(&self) -> usize {
        self.data.len() / self.means.len()
    }
    pub fn means(&self) -> &[f64] {
        &self.means
    }
    pub fn evaluator(&self) -> Evaluator<'_> {
        let n = self.data.len() / self.means.len();
        Evaluator {
            set: self,
            values: vec![0.; n],
            scratch: vec![0.; n],
            peaks: vec![0; n],
            gradient: vec![0.; self.means.len()],
        }
    }
}

pub struct Evaluator<'a> {
    set: &'a Scenarios,
    values: Vec<f64>,
    scratch: Vec<f64>,
    peaks: Vec<usize>,
    gradient: Vec<f64>,
}
impl Evaluator<'_> {
    /// Borrowed subgradient from the most recent successful evaluation.
    pub fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    pub fn euler_cvar(&mut self, w: &[f64], alpha: f64) -> Result<Vec<f64>, Error> {
        self.evaluate(w, Risk::Cvar(alpha))?;
        Ok(self.gradient.iter().zip(w).map(|(g, x)| g * x).collect())
    }
    fn project(&mut self, w: &[f64]) -> Result<(), Error> {
        if w.len() != self.gradient.len() || w.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid);
        }
        let block = |dst: &mut [f64], cols: &[[f64; BLOCK]]| {
            let mut sums = [0.; BLOCK];
            for (col, &weight) in cols.iter().zip(w) {
                for j in 0..BLOCK {
                    sums[j] = (-weight).mul_add(col[j], sums[j]);
                }
            }
            dst.copy_from_slice(&sums[..dst.len()]);
        };
        if self.set.data.len() >= 1_048_576 && rayon::current_num_threads() > 1 {
            self.values
                .par_chunks_mut(BLOCK)
                .with_min_len(8)
                .zip(self.set.blocks.par_chunks_exact(w.len()))
                .for_each(|(dst, cols)| block(dst, cols));
        } else {
            for (dst, cols) in self
                .values
                .chunks_mut(BLOCK)
                .zip(self.set.blocks.chunks_exact(w.len()))
            {
                block(dst, cols);
            }
        }
        if !self.values.iter().fold(true, |ok, v| ok & v.is_finite()) {
            return Err(Error::Numerical);
        }
        Ok(())
    }
    pub fn evaluate(&mut self, w: &[f64], risk: Risk) -> Result<f64, Error> {
        self.project(w)?;
        let n = self.values.len();
        let rows = self.set.data.chunks_exact(w.len());
        self.gradient.fill(0.);
        let (alpha, path) = match risk {
            Risk::Cvar(a) => (a, false),
            Risk::Cdar(a) => (a, true),
            Risk::Mad => {
                let mean = dot(w, &self.set.means);
                let mut total = 0.;
                let mut balance = 0.;
                for (row, &loss) in rows.zip(&self.values) {
                    let d = -loss - mean;
                    let s = if d == 0. { 0. } else { d.signum() } / n as f64;
                    total += d.abs();
                    add(&mut self.gradient, row, s);
                    balance += s;
                }
                add(&mut self.gradient, &self.set.means, -balance);
                return self.checked(total / n as f64);
            }
        };
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::Invalid);
        }
        if path {
            let (mut wealth, mut high, mut peak) = (0., 0., 0);
            for (i, v) in self.values.iter_mut().enumerate() {
                wealth -= *v;
                if !wealth.is_finite() {
                    return Err(Error::Numerical);
                }
                if wealth > high {
                    high = wealth;
                    peak = i + 1;
                }
                self.peaks[i] = peak;
                *v = high - wealth;
                if !v.is_finite() {
                    return Err(Error::Numerical);
                }
            }
        }
        self.scratch.copy_from_slice(&self.values);
        let mass = (1. - alpha) * n as f64;
        let k = (mass.ceil() as usize).clamp(1, n);
        let (above, pivot, _) = self
            .scratch
            .select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        let threshold = *pivot;
        let strict = above.iter().filter(|&&x| x > threshold).count();
        let ties = self.values.iter().filter(|&&x| x == threshold).count();
        let share = (mass - strict as f64) / ties as f64;
        let mut total = 0.;
        // Difference array accumulates active drawdown intervals [peak,t].
        if path {
            self.scratch.fill(0.);
        }
        for (i, &v) in self.values.iter().enumerate() {
            if v < threshold {
                continue;
            }
            let p = if v == threshold { share } else { 1. } / mass;
            total += v * p;
            if path {
                let start = self.peaks[i];
                if start <= i {
                    self.scratch[start] -= p;
                    if i + 1 < n {
                        self.scratch[i + 1] += p;
                    }
                }
            } else {
                let j = i * w.len();
                add(&mut self.gradient, &self.set.data[j..j + w.len()], -p);
            }
        }
        if path {
            let mut scale = 0.;
            for (diff, row) in self.scratch.iter().zip(rows) {
                scale += diff;
                if scale != 0. {
                    add(&mut self.gradient, row, scale);
                }
            }
        }
        self.checked(total)
    }
    fn checked(&self, value: f64) -> Result<f64, Error> {
        if value.is_finite() && self.gradient.iter().all(|x| x.is_finite()) {
            Ok(value)
        } else {
            Err(Error::Numerical)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-7, "{a} vs {b}")
    }

    #[test]
    fn fractional_tied_cutoff() {
        let s = Scenarios::new(2, vec![-4., -4., -4., 0., 0., -4., 2., 2.]).unwrap();
        let mut e = s.evaluator();
        let w = [0.5, 0.5];
        let rc = e.euler_cvar(&w, 0.625).unwrap();
        close(rc[0], 5. / 3.);
        close(rc[1], 5. / 3.);
        close(rc.iter().sum(), e.evaluate(&w, Risk::Cvar(0.625)).unwrap());
        close(e.evaluate(&w, Risk::Cvar(0.)).unwrap(), 1.5);
        assert!(e.evaluate(&w, Risk::Cvar(1.)).is_err());
    }

    #[test]
    fn path_starts_at_zero_and_resets() {
        let s = Scenarios::new(2, vec![-2., 0., 4., 4., 0., -2., -4., 0.]).unwrap();
        let mut e = s.evaluator();
        close(e.evaluate(&[0.5, 0.5], Risk::Cdar(0.)).unwrap(), 1.25);
        close(e.gradient()[0], 1.5);
        close(e.gradient()[1], 1.);
    }

    #[test]
    fn active_tracking_bound() {
        let s = Scenarios::new(2, vec![0., 0.1, 0., -0.1]).unwrap();
        let c = Constraints {
            tracking: Some((vec![0., 1.], 0.02)),
            ..Default::default()
        };
        let p = s.minimize(Risk::Mad, &c, None).unwrap();
        close(p.weights[1], 0.8);
        close(p.tracking_error.unwrap(), 0.02);
        close(p.risk, 0.08);
    }

    #[test]
    fn constrained_integer_frontier() {
        let s = Scenarios::new(3, vec![0., -0.1, -0.2, 0., 0.2, 0.4]).unwrap();
        let mut c = Constraints {
            groups: vec![(vec![1., 0., 0.], 0.5, 1.)],
            caps: Some(vec![1., 0.5, 0.5]),
            trading: Some(Trading {
                initial: vec![1., 0., 0.],
                rates: vec![0.01; 3],
                max_turnover: Some(0.8),
                max_cost: Some(0.008),
            }),
            cardinality: Some(2),
            min_buy: Some(vec![0.25; 3]),
            tracking: None,
        };
        let p = s.frontier(Risk::Cvar(0.5), &c, &[0.005, 0.032]).unwrap();
        close(p[0].weights[1], 0.25);
        close(p[1].weights[2], 0.4);
        close(p[1].cost, 0.008);
        close(p[1].turnover, 0.8);
        close(p[1].net_return, 0.032);
        c.cardinality = Some(1);
        assert!(matches!(
            s.minimize(Risk::Mad, &c, Some(0.005)),
            Err(Error::Solver(highs::HighsModelStatus::Infeasible))
        ));
    }
}
