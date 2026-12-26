use crate::series::{check, SeriesError};

fn check_weights(weights: &[f64]) -> Result<(), SeriesError> {
    if weights.iter().all(|w| (0.0..=1.0).contains(w)) {
        Ok(())
    } else {
        Err(SeriesError::BadParameter)
    }
}

/// Exponential smoothing result.
#[derive(Debug, Clone)]
pub struct SmoothResult {
    pub fitted: Vec<f64>,
    pub level: Vec<f64>,
    pub trend: Vec<f64>,
    pub seasonal: Vec<f64>,
    pub alpha: f64,
    pub beta: Option<f64>,
    pub gamma: Option<f64>,
    /// Season length, for Holt-Winters.
    pub period: Option<usize>,
}

/// Simple exponential smoothing (SES).
pub fn simple_exponential_smoothing(
    values: &[f64],
    alpha: f64,
) -> Result<SmoothResult, SeriesError> {
    check(values)?;
    check_weights(&[alpha])?;
    let n = values.len();
    let mut level = vec![0.0; n];
    let mut fitted = vec![0.0; n];
    level[0] = values[0];
    fitted[0] = values[0];
    for i in 1..n {
        level[i] = alpha * values[i] + (1.0 - alpha) * level[i - 1];
        fitted[i] = level[i - 1]; // forecast is previous level
    }
    Ok(SmoothResult {
        fitted,
        level,
        trend: vec![],
        seasonal: vec![],
        alpha,
        beta: None,
        gamma: None,
        period: None,
    })
}

/// Double exponential smoothing (Holt's linear trend).
pub fn double_exponential_smoothing(
    values: &[f64],
    alpha: f64,
    beta: f64,
) -> Result<SmoothResult, SeriesError> {
    check(values)?;
    check_weights(&[alpha, beta])?;
    let n = values.len();
    let mut level = vec![0.0; n];
    let mut trend = vec![0.0; n];
    let mut fitted = vec![0.0; n];

    level[0] = values[0];
    trend[0] = if n > 1 { values[1] - values[0] } else { 0.0 };
    fitted[0] = values[0];

    for i in 1..n {
        level[i] = alpha * values[i] + (1.0 - alpha) * (level[i - 1] + trend[i - 1]);
        trend[i] = beta * (level[i] - level[i - 1]) + (1.0 - beta) * trend[i - 1];
        fitted[i] = level[i - 1] + trend[i - 1];
    }

    Ok(SmoothResult {
        fitted,
        level,
        trend,
        seasonal: vec![],
        alpha,
        beta: Some(beta),
        gamma: None,
        period: None,
    })
}

/// Holt-Winters (additive) seasonal smoothing.
/// Additive Holt-Winters. Needs a period of at least two and two full periods.
pub fn holt_winters(
    values: &[f64],
    period: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
) -> Result<SmoothResult, SeriesError> {
    check(values)?;
    check_weights(&[alpha, beta, gamma])?;
    let n = values.len();
    if period < 2 {
        return Err(SeriesError::BadParameter);
    }
    if period > n / 2 {
        return Err(SeriesError::TooShort);
    }

    let mut level = vec![0.0; n];
    let mut trend = vec![0.0; n];
    let mut seasonal = vec![0.0; n];
    let mut fitted = vec![0.0; n];

    // Start from the first two periods: their means give the level and slope.
    let p = period as f64;
    let first = values[..period].iter().sum::<f64>() / p;
    let second = values[period..2 * period].iter().sum::<f64>() / p;
    let slope = (second - first) / p;
    for i in 0..period {
        level[i] = first + slope * (i as f64 - (p - 1.0) / 2.0);
        trend[i] = slope;
        seasonal[i] = values[i] - level[i];
        fitted[i] = values[i];
    }

    for i in period..n {
        level[i] = alpha * (values[i] - seasonal[i - period])
            + (1.0 - alpha) * (level[i - 1] + trend[i - 1]);
        trend[i] = beta * (level[i] - level[i - 1]) + (1.0 - beta) * trend[i - 1];
        seasonal[i] = gamma * (values[i] - level[i]) + (1.0 - gamma) * seasonal[i - period];
        fitted[i] = level[i - 1] + trend[i - 1] + seasonal[i - period];
    }

    Ok(SmoothResult {
        fitted,
        level,
        trend,
        seasonal,
        alpha,
        beta: Some(beta),
        gamma: Some(gamma),
        period: Some(period),
    })
}

impl SmoothResult {
    /// The next `h` values (at most one million). `period` must be the season
    /// length of a Holt-Winters fit, and `None` otherwise.
    pub fn forecast(&self, h: usize, period: Option<usize>) -> Result<Vec<f64>, SeriesError> {
        if period != self.period || h > 1_000_000 {
            return Err(SeriesError::BadParameter);
        }
        let Some(&last_level) = self.level.last() else {
            return Err(SeriesError::TooShort);
        };
        let last_trend = self.trend.last().copied().unwrap_or(0.0);
        (1..=h)
            .map(|i| {
                let mut value = last_level + i as f64 * last_trend;
                if let Some(p) = self.period {
                    let season = self
                        .seasonal
                        .len()
                        .checked_sub(p)
                        .filter(|_| p > 0)
                        .ok_or(SeriesError::BadParameter)?;
                    value += self.seasonal[season + (i - 1) % p];
                }
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err(SeriesError::NotFinite)
                }
            })
            .collect()
    }

    /// Mean absolute one-step error, leaving out the first value. NaN ("not
    /// known") when `actual` has another length or holds fewer than two values.
    pub fn mae(&self, actual: &[f64]) -> f64 {
        if actual.len() != self.fitted.len() || actual.len() < 2 {
            return f64::NAN;
        }
        actual[1..]
            .iter()
            .zip(&self.fitted[1..])
            .map(|(a, f)| (a - f).abs())
            .sum::<f64>()
            / (actual.len() - 1) as f64
    }

    pub fn rmse(&self, actual: &[f64]) -> f64 {
        if actual.len() != self.fitted.len() || actual.len() < 2 {
            return f64::NAN;
        }
        let mse: f64 = actual[1..]
            .iter()
            .zip(&self.fitted[1..])
            .map(|(a, f)| (a - f).powi(2))
            .sum::<f64>()
            / (actual.len() - 1) as f64;
        mse.sqrt()
    }
}
