use crate::series::{check, SeriesError, TimeSeries};

/// Result of decomposing a time series into trend + seasonal + residual.
#[derive(Debug, Clone)]
pub struct Decomposition {
    pub trend: Vec<f64>,
    pub seasonal: Vec<f64>,
    pub residual: Vec<f64>,
    pub period: usize,
}

/// Moving average of width `w` (centred if odd, asymmetric if even).
/// Centred moving average over `w` values; NaN where the window does not fit.
/// An even `w` uses the usual 2×w average (half weight on the two end values).
pub fn moving_average(values: &[f64], w: usize) -> Result<Vec<f64>, SeriesError> {
    check(values)?;
    let n = values.len();
    if w == 0 || w > n {
        return Err(SeriesError::BadParameter);
    }
    let half = w / 2;
    let mut result = vec![f64::NAN; n];
    for i in half..n - half {
        let mut sum: f64 = values[i - half..=i + half].iter().sum();
        if w.is_multiple_of(2) {
            sum -= (values[i - half] + values[i + half]) / 2.0;
        }
        result[i] = sum / w as f64;
    }
    Ok(result)
}

/// The mean of `x` at each position of the period (NaN entries skipped).
fn by_position(x: &[f64], period: usize) -> Result<Vec<f64>, SeriesError> {
    (0..period)
        .map(|s| {
            let seen: Vec<f64> = x
                .iter()
                .skip(s)
                .step_by(period)
                .copied()
                .filter(|v| !v.is_nan())
                .collect();
            if seen.is_empty() {
                Err(SeriesError::TooShort)
            } else {
                Ok(seen.iter().sum::<f64>() / seen.len() as f64)
            }
        })
        .collect()
}

fn check_period(n: usize, period: usize) -> Result<(), SeriesError> {
    if period < 2 {
        Err(SeriesError::BadParameter)
    } else if period > n / 2 {
        Err(SeriesError::TooShort)
    } else {
        Ok(())
    }
}

/// `value = trend + seasonal + residual`, with seasonal effects summing to zero
/// over a period. Needs two full periods. Trend and residual are NaN at the ends.
pub fn decompose(ts: &TimeSeries, period: usize) -> Result<Decomposition, SeriesError> {
    let n = ts.len();
    check(&ts.values)?;
    check_period(n, period)?;
    let trend = moving_average(&ts.values, period)?;
    let detrended: Vec<f64> = ts.values.iter().zip(&trend).map(|(v, t)| v - t).collect();
    let mut index = by_position(&detrended, period)?;
    let centre = index.iter().sum::<f64>() / period as f64;
    index.iter_mut().for_each(|s| *s -= centre);
    let seasonal: Vec<f64> = (0..n).map(|i| index[i % period]).collect();
    let residual = (0..n)
        .map(|i| ts.values[i] - trend[i] - seasonal[i])
        .collect();
    Ok(Decomposition {
        trend,
        seasonal,
        residual,
        period,
    })
}

/// `value = trend × seasonal × residual`, with seasonal factors averaging one.
/// Values must be positive.
pub fn decompose_multiplicative(
    ts: &TimeSeries,
    period: usize,
) -> Result<Decomposition, SeriesError> {
    let n = ts.len();
    check(&ts.values)?;
    check_period(n, period)?;
    if ts.values.iter().any(|&v| v <= 0.0) {
        return Err(SeriesError::BadParameter);
    }
    let trend = moving_average(&ts.values, period)?;
    let ratio: Vec<f64> = ts.values.iter().zip(&trend).map(|(v, t)| v / t).collect();
    let mut index = by_position(&ratio, period)?;
    let centre = index.iter().sum::<f64>() / period as f64;
    index.iter_mut().for_each(|s| *s /= centre);
    let seasonal: Vec<f64> = (0..n).map(|i| index[i % period]).collect();
    let residual = (0..n)
        .map(|i| ts.values[i] / (trend[i] * seasonal[i]))
        .collect();
    Ok(Decomposition {
        trend,
        seasonal,
        residual,
        period,
    })
}

pub fn extract_trend(values: &[f64], window: usize) -> Result<Vec<f64>, SeriesError> {
    moving_average(values, window)
}

pub fn extract_seasonal(ts: &TimeSeries, period: usize) -> Result<Vec<f64>, SeriesError> {
    Ok(decompose(ts, period)?.seasonal)
}
