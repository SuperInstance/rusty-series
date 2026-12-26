use serde::{Deserialize, Serialize};
use std::ops::{Index, Range};

/// Why a request could not be answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeriesError {
    /// Too few values for this request.
    TooShort,
    /// Two inputs that must match in length do not.
    LengthMismatch,
    /// An input is NaN or infinite, or the result does not fit in an `f64`.
    NotFinite,
    /// A parameter or value is outside its allowed range.
    BadParameter,
}

impl std::fmt::Display for SeriesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooShort => "too few values",
            Self::LengthMismatch => "lengths differ",
            Self::NotFinite => "a value is NaN, infinite or too large",
            Self::BadParameter => "parameter or value out of range",
        })
    }
}

impl std::error::Error for SeriesError {}

/// `Ok` for a non-empty slice of finite values.
pub(crate) fn check(values: &[f64]) -> Result<(), SeriesError> {
    if values.is_empty() {
        Err(SeriesError::TooShort)
    } else if values.iter().any(|v| !v.is_finite()) {
        Err(SeriesError::NotFinite)
    } else {
        Ok(())
    }
}

/// A time series: a sequence of (timestamp, value) observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeSeries {
    pub timestamps: Vec<f64>,
    pub values: Vec<f64>,
    pub name: String,
}

impl TimeSeries {
    pub fn new(name: &str) -> Self {
        Self {
            timestamps: Vec::new(),
            values: Vec::new(),
            name: name.to_string(),
        }
    }

    pub fn from_vec(
        name: &str,
        timestamps: Vec<f64>,
        values: Vec<f64>,
    ) -> Result<Self, SeriesError> {
        if timestamps.len() != values.len() {
            return Err(SeriesError::LengthMismatch);
        }
        Ok(Self {
            timestamps,
            values,
            name: name.to_string(),
        })
    }

    pub fn from_values(name: &str, values: Vec<f64>) -> Self {
        let timestamps: Vec<f64> = (0..values.len()).map(|i| i as f64).collect();
        Self {
            timestamps,
            values,
            name: name.to_string(),
        }
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn push(&mut self, t: f64, v: f64) {
        self.timestamps.push(t);
        self.values.push(v);
    }

    // --- Statistics ---

    /// NaN ("not known") for an empty series or one holding NaN or infinity.
    pub fn mean(&self) -> f64 {
        if check(&self.values).is_err() {
            return f64::NAN;
        }
        self.values.iter().sum::<f64>() / self.len() as f64
    }

    /// Sample variance. NaN for fewer than two values.
    pub fn variance(&self) -> f64 {
        if self.len() < 2 {
            return f64::NAN;
        }
        let m = self.mean();
        self.values.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (self.len() - 1) as f64
    }

    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    pub fn min(&self) -> f64 {
        if check(&self.values).is_err() {
            return f64::NAN;
        }
        self.values.iter().copied().fold(f64::INFINITY, f64::min)
    }

    pub fn max(&self) -> f64 {
        if check(&self.values).is_err() {
            return f64::NAN;
        }
        self.values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn median(&self) -> f64 {
        if check(&self.values).is_err() {
            return f64::NAN;
        }
        let mut sorted = self.values.clone();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        if n.is_multiple_of(2) {
            sorted[n / 2 - 1] / 2.0 + sorted[n / 2] / 2.0
        } else {
            sorted[n / 2]
        }
    }

    pub fn slice(&self, range: Range<usize>) -> Result<TimeSeries, SeriesError> {
        match (self.timestamps.get(range.clone()), self.values.get(range)) {
            (Some(t), Some(v)) => Self::from_vec(&self.name, t.to_vec(), v.to_vec()),
            _ => Err(SeriesError::BadParameter),
        }
    }

    /// Mean of the values in each bin of width `step`, counted from the earliest
    /// timestamp. Empty bins are left out.
    pub fn resample_mean(&self, step: f64) -> Result<TimeSeries, SeriesError> {
        if self.timestamps.len() != self.values.len() {
            return Err(SeriesError::LengthMismatch);
        }
        check(&self.values)?;
        check(&self.timestamps)?;
        if !(step.is_finite() && step > 0.0) {
            return Err(SeriesError::BadParameter);
        }
        let start = self
            .timestamps
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut binned: Vec<(f64, f64)> = self
            .timestamps
            .iter()
            .zip(&self.values)
            .map(|(t, &v)| (((t - start) / step).floor(), v))
            .collect();
        if binned.iter().any(|b| !b.0.is_finite()) {
            return Err(SeriesError::NotFinite);
        }
        binned.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut ts, mut vs) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < binned.len() {
            let bin = binned[i].0;
            let (mut sum, mut count) = (0.0, 0usize);
            while i < binned.len() && binned[i].0 == bin {
                sum += binned[i].1;
                count += 1;
                i += 1;
            }
            ts.push(start + bin * step + step / 2.0);
            vs.push(sum / count as f64);
        }
        Self::from_vec(&format!("{}_resampled", self.name), ts, vs)
    }

    pub fn diff(&self) -> TimeSeries {
        TimeSeries {
            timestamps: self.timestamps.iter().skip(1).copied().collect(),
            values: self.values.windows(2).map(|w| w[1] - w[0]).collect(),
            name: format!("{}_diff", self.name),
        }
    }

    pub fn cumsum(&self) -> TimeSeries {
        let mut s = 0.0;
        TimeSeries {
            timestamps: self.timestamps.clone(),
            values: self
                .values
                .iter()
                .map(|v| {
                    s += v;
                    s
                })
                .collect(),
            name: format!("{}_cumsum", self.name),
        }
    }
}

impl Index<usize> for TimeSeries {
    type Output = f64;
    fn index(&self, index: usize) -> &f64 {
        &self.values[index]
    }
}
