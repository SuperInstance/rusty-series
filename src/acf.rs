//! Autocorrelation, partial autocorrelation and the Ljung-Box statistic.

use crate::series::{check, SeriesError};

/// Sample autocorrelation at `lag`. NaN ("not known") for a constant, empty or
/// non-finite series, or a lag of the series length or more.
pub fn autocorrelation(values: &[f64], lag: usize) -> f64 {
    let n = values.len();
    if check(values).is_err() || lag >= n || values.iter().all(|&v| v == values[0]) {
        return f64::NAN;
    }
    let mean: f64 = values.iter().sum::<f64>() / n as f64;
    let var: f64 = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    let cov: f64 = (0..n - lag)
        .map(|i| (values[i] - mean) * (values[i + lag] - mean))
        .sum::<f64>();
    cov / var
}

/// Autocorrelations for lags `0..=max_lag`; `max_lag` must be below the length.
pub fn acf(values: &[f64], max_lag: usize) -> Result<Vec<f64>, SeriesError> {
    check(values)?;
    if max_lag >= values.len() {
        return Err(SeriesError::TooShort);
    }
    let out: Vec<f64> = (0..=max_lag).map(|k| autocorrelation(values, k)).collect();
    if out.iter().any(|r| !r.is_finite()) {
        // A constant series has no autocorrelation.
        return Err(SeriesError::BadParameter);
    }
    Ok(out)
}

/// Durbin-Levinson recursion on autocorrelations `r[0..=p]`. Returns the AR(p)
/// coefficients and the partial autocorrelations for lags `1..=p`.
pub(crate) fn levinson(r: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a: Vec<f64> = Vec::new();
    let mut partial = Vec::new();
    let mut error = 1.0;
    for k in 1..r.len() {
        let num: f64 = r[k] - (0..k - 1).map(|j| a[j] * r[k - 1 - j]).sum::<f64>();
        let phi = if error > 1e-12 { num / error } else { 0.0 };
        let mut next: Vec<f64> = (0..k - 1).map(|j| a[j] - phi * a[k - 2 - j]).collect();
        next.push(phi);
        error *= 1.0 - phi * phi;
        a = next;
        partial.push(phi);
    }
    (a, partial)
}

/// Partial autocorrelations for lags `0..=max_lag`.
pub fn pacf(values: &[f64], max_lag: usize) -> Result<Vec<f64>, SeriesError> {
    let (_, partial) = levinson(&acf(values, max_lag)?);
    let mut out = vec![1.0];
    out.extend(partial);
    Ok(out)
}

/// Ljung-Box Q statistic over lags `1..=lag`. It is only the statistic: compare
/// it with a chi-squared table yourself.
pub fn ljung_box(values: &[f64], lag: usize) -> Result<f64, SeriesError> {
    let r = acf(values, lag)?;
    if lag == 0 {
        return Err(SeriesError::BadParameter);
    }
    let n = values.len() as f64;
    Ok((1..=lag)
        .map(|k| r[k].powi(2) / (n - k as f64))
        .sum::<f64>()
        * n
        * (n + 2.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_acf_perfect_autocorr() {
        // A constant series has no autocorrelation: "not known", not zero.
        let v = vec![5.0; 10];
        assert!(autocorrelation(&v, 1).is_nan());
    }

    #[test]
    fn test_acf_lag0_is_one() {
        let v: Vec<f64> = (0..20).map(|i| (i as f64).sin()).collect();
        let acf0 = autocorrelation(&v, 0);
        assert!((acf0 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_acf_decreasing() {
        let v: Vec<f64> = (0..50).map(|i| i as f64).collect();
        // Linear trend should have high ACF at lag 1
        let acf1 = autocorrelation(&v, 1);
        assert!(acf1 > 0.9);
    }
}
