//! AR by Yule-Walker, ARMA by the two-stage Hannan-Rissanen regression, and
//! differencing for ARIMA.

use crate::acf::{autocorrelation, levinson};
use crate::series::{check, SeriesError, TimeSeries};

/// Largest `p`, `q` or `d` accepted.
const MAX_ORDER: usize = 50;
/// Longest forecast accepted.
const MAX_HORIZON: usize = 1_000_000;

#[derive(Debug, Clone)]
pub struct ArimaModel {
    pub p: usize, // AR order
    pub d: usize, // differencing
    pub q: usize, // MA order
    pub ar_coeffs: Vec<f64>,
    pub ma_coeffs: Vec<f64>,
    /// Mean of the differenced series.
    pub mean: f64,
    pub resid_variance: f64,
    /// One-step-ahead predictions on the scale of the input. The first
    /// `d + max(p, q)` entries repeat the input.
    pub fitted_values: Vec<f64>,
    pub residuals: Vec<f64>,
    /// Last value of the input and of each difference of it below `d`.
    tails: Vec<f64>,
    /// The differenced series, for forecasting.
    diffed: Vec<f64>,
}

#[allow(clippy::needless_range_loop)]
/// Solve the square system `a x = b` by Gaussian elimination with pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, SeriesError> {
    let n = b.len();
    let scale = (0..n).fold(0.0_f64, |m, i| m.max(a[i][i].abs()));
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap_or(c);
        if a[pivot][c].is_nan() || a[pivot][c].abs() <= 1e-12 * scale {
            return Err(SeriesError::BadParameter);
        }
        a.swap(c, pivot);
        b.swap(c, pivot);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let tail: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - tail) / a[r][r];
    }
    Ok(x)
}

/// Least squares of `z[t]` on `p` lags of `z` and `q` lags of `e`, for `t >= from`.
fn regress(z: &[f64], e: &[f64], p: usize, q: usize, from: usize) -> Result<Vec<f64>, SeriesError> {
    let k = p + q;
    let mut xx = vec![vec![0.0; k]; k];
    let mut xy = vec![0.0; k];
    for t in from..z.len() {
        let row: Vec<f64> = (1..=p)
            .map(|j| z[t - j])
            .chain((1..=q).map(|j| e[t - j]))
            .collect();
        for i in 0..k {
            for j in 0..k {
                xx[i][j] += row[i] * row[j];
            }
            xy[i] += row[i] * z[t];
        }
    }
    solve(xx, xy)
}

/// True when every root of `1 - a1 z - ... - ap z^p` lies outside the unit circle.
fn stable(a: &[f64]) -> bool {
    let mut a = a.to_vec();
    while let Some(k) = a.pop() {
        if k.abs() >= 1.0 || !k.is_finite() {
            return false;
        }
        let m = a.len();
        a = (0..m)
            .map(|j| (a[j] + k * a[m - 1 - j]) / (1.0 - k * k))
            .collect();
    }
    true
}

fn fit(values: &[f64], p: usize, d: usize, q: usize) -> Result<ArimaModel, SeriesError> {
    check(values)?;
    if p > MAX_ORDER || d > MAX_ORDER || q > MAX_ORDER {
        return Err(SeriesError::BadParameter);
    }
    let mut diffed = values.to_vec();
    let mut tails = Vec::with_capacity(d);
    for _ in 0..d {
        let Some(&last) = diffed.last() else {
            return Err(SeriesError::TooShort);
        };
        tails.push(last);
        diffed = diffed.windows(2).map(|w| w[1] - w[0]).collect();
    }
    check(&diffed)?;
    let n = diffed.len();
    let start = p.max(q);
    if n <= start + p + q {
        return Err(SeriesError::TooShort);
    }
    let constant = diffed.iter().all(|&v| v == diffed[0]);
    let mean = if constant {
        diffed[0]
    } else {
        diffed.iter().sum::<f64>() / n as f64
    };
    let z: Vec<f64> = diffed.iter().map(|v| v - mean).collect();

    let (ar_coeffs, ma_coeffs) = if constant {
        (vec![0.0; p], vec![0.0; q])
    } else if q == 0 {
        let r: Vec<f64> = (0..=p).map(|k| autocorrelation(&diffed, k)).collect();
        (levinson(&r).0, Vec::new())
    } else {
        // Stage 1: a long autoregression estimates the unseen shocks.
        let long = ((n as f64).ln().powi(2) / 2.0).ceil() as usize;
        let long = long.max(p + q).min(MAX_ORDER).min(n / 4);
        if long == 0 || n < long + start + 2 * (p + q) + 1 {
            return Err(SeriesError::TooShort);
        }
        let r: Vec<f64> = (0..=long).map(|k| autocorrelation(&diffed, k)).collect();
        let a = levinson(&r).0;
        let mut e = vec![0.0; n];
        for t in long..n {
            e[t] = z[t] - (0..long).map(|j| a[j] * z[t - 1 - j]).sum::<f64>();
        }
        // Stage 2: regress on lagged values and lagged shocks.
        let power = |x: &[f64]| x[long..].iter().map(|v| v * v).sum::<f64>();
        let beta = if power(&e) <= 1e-12 * power(&z) {
            // No shocks left to explain: the MA part cannot be estimated
            // and is set to zero.
            let mut beta = regress(&z, &e, p, 0, long + q)?;
            beta.resize(p + q, 0.0);
            beta
        } else {
            regress(&z, &e, p, q, long + q)?
        };
        let ma = beta[p..].to_vec();
        // Not invertible: the residuals would grow without bound.
        if !stable(&ma.iter().map(|t| -t).collect::<Vec<_>>()) {
            return Err(SeriesError::BadParameter);
        }
        (beta[..p].to_vec(), ma)
    };

    let mut shocks = vec![0.0; n];
    for t in start..n {
        let ar: f64 = (0..p).map(|j| ar_coeffs[j] * z[t - 1 - j]).sum();
        let ma: f64 = (0..q).map(|j| ma_coeffs[j] * shocks[t - 1 - j]).sum();
        shocks[t] = z[t] - ar - ma;
    }
    let resid_variance = shocks[start..].iter().map(|r| r * r).sum::<f64>() / (n - start) as f64;
    if !resid_variance.is_finite() {
        return Err(SeriesError::NotFinite);
    }
    // A residual of the difference is also the residual of the value itself.
    let mut residuals = vec![0.0; d];
    residuals.extend(&shocks);
    let fitted_values = values.iter().zip(&residuals).map(|(v, r)| v - r).collect();

    Ok(ArimaModel {
        p,
        d,
        q,
        ar_coeffs,
        ma_coeffs,
        mean,
        resid_variance,
        fitted_values,
        residuals,
        tails,
        diffed,
    })
}

pub fn fit_ar(values: &[f64], p: usize) -> Result<ArimaModel, SeriesError> {
    fit(values, p, 0, 0)
}

pub fn fit_arma(values: &[f64], p: usize, q: usize) -> Result<ArimaModel, SeriesError> {
    fit(values, p, 0, q)
}

pub fn fit_arima(ts: &TimeSeries, p: usize, d: usize, q: usize) -> Result<ArimaModel, SeriesError> {
    fit(&ts.values, p, d, q)
}

impl ArimaModel {
    /// The next `h` values (at most one million).
    pub fn forecast(&self, h: usize) -> Result<Vec<f64>, SeriesError> {
        if h > MAX_HORIZON {
            return Err(SeriesError::BadParameter);
        }
        let mut z: Vec<f64> = self.diffed.iter().map(|v| v - self.mean).collect();
        let mut shocks = self.residuals.get(self.d..).unwrap_or(&[]).to_vec();
        let mut tails = self.tails.clone();
        let mut out = Vec::with_capacity(h);
        for _ in 0..h {
            let ar: f64 = self
                .ar_coeffs
                .iter()
                .zip(z.iter().rev())
                .map(|(a, v)| a * v)
                .sum();
            let ma: f64 = self
                .ma_coeffs
                .iter()
                .zip(shocks.iter().rev())
                .map(|(b, e)| b * e)
                .sum();
            z.push(ar + ma);
            shocks.push(0.0);
            // Undo one level of differencing at a time, highest first.
            let mut value = self.mean + ar + ma;
            for tail in tails.iter_mut().rev() {
                *tail += value;
                value = *tail;
            }
            if !value.is_finite() {
                return Err(SeriesError::NotFinite);
            }
            out.push(value);
        }
        Ok(out)
    }

    fn errors(&self, actual: &[f64]) -> Option<Vec<f64>> {
        let start = self.d + self.p.max(self.q);
        if actual.len() != self.fitted_values.len() || start >= actual.len() {
            return None;
        }
        Some(
            actual[start..]
                .iter()
                .zip(&self.fitted_values[start..])
                .map(|(a, f)| a - f)
                .collect(),
        )
    }

    /// Mean absolute one-step error against the fitted input. NaN ("not known")
    /// when `actual` has another length or nothing was predicted.
    pub fn mae(&self, actual: &[f64]) -> f64 {
        self.errors(actual).map_or(f64::NAN, |e| {
            e.iter().map(|x| x.abs()).sum::<f64>() / e.len() as f64
        })
    }

    pub fn rmse(&self, actual: &[f64]) -> f64 {
        self.errors(actual).map_or(f64::NAN, |e| {
            (e.iter().map(|x| x * x).sum::<f64>() / e.len() as f64).sqrt()
        })
    }
}
