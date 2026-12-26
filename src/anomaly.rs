use crate::series::{check, SeriesError};
use rand::Rng;

/// Anomaly detected at a specific index.
#[derive(Debug, Clone)]
pub struct Anomaly {
    pub index: usize,
    pub value: f64,
    pub score: f64,
    pub kind: AnomalyKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AnomalyKind {
    ZScore,
    IQR,
    IsolationForest,
}

/// Z-score anomaly detection.
/// Flags values with |z| > threshold.
/// Values further than `threshold` population standard deviations from the mean.
/// With `n` values no score exceeds `sqrt(n - 1)`.
pub fn zscore_detect(values: &[f64], threshold: f64) -> Result<Vec<Anomaly>, SeriesError> {
    check(values)?;
    if threshold.is_nan() || threshold < 0.0 {
        return Err(SeriesError::BadParameter);
    }
    if values.iter().all(|&v| v == values[0]) {
        return Ok(Vec::new());
    }
    let n = values.len() as f64;
    let mean: f64 = values.iter().sum::<f64>() / n;
    let std_dev = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
    if !(std_dev.is_finite() && std_dev > 0.0) {
        return Err(SeriesError::NotFinite);
    }
    Ok(values
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| {
            let score = ((value - mean) / std_dev).abs();
            (score > threshold).then_some(Anomaly {
                index,
                value,
                score,
                kind: AnomalyKind::ZScore,
            })
        })
        .collect())
}

/// Values more than `k` interquartile ranges outside the quartiles (linear
/// interpolation between ranks). The score is the distance beyond the limit in IQRs,
/// infinite when the IQR is zero.
pub fn iqr_detect(values: &[f64], k: f64) -> Result<Vec<Anomaly>, SeriesError> {
    check(values)?;
    if k.is_nan() || k < 0.0 {
        return Err(SeriesError::BadParameter);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let quantile = |q: f64| {
        let pos = q * (sorted.len() - 1) as f64;
        let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
        sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
    };
    let (q1, q3) = (quantile(0.25), quantile(0.75));
    let iqr = q3 - q1;
    let (lower, upper) = (q1 - k * iqr, q3 + k * iqr);
    if lower.is_nan() || upper.is_nan() {
        return Err(SeriesError::NotFinite);
    }
    Ok(values
        .iter()
        .enumerate()
        .filter(|(_, &v)| v < lower || v > upper)
        .map(|(index, &value)| Anomaly {
            index,
            value,
            score: (lower - value).max(value - upper) / iqr,
            kind: AnomalyKind::IQR,
        })
        .collect())
}

/// Simplified Isolation Forest anomaly detection.
/// Uses random splits to isolate points; anomalies need fewer splits.
pub struct IsolationForest {
    sample_size: usize,
    pub num_trees: usize,
    pub max_depth: usize,
    trees: Vec<IsolationTree>,
}

#[derive(Debug, Clone)]
struct IsolationTree {
    split_value: f64,
    left: Option<Box<IsolationTree>>,
    right: Option<Box<IsolationTree>>,
    size: usize,
}

impl IsolationTree {
    fn build(values: &[f64], indices: &[usize], depth: usize, max_depth: usize) -> Self {
        let n = indices.len();
        if n <= 1 || depth >= max_depth {
            return IsolationTree {
                split_value: 0.0,
                left: None,
                right: None,
                size: n,
            };
        }

        let vals: Vec<f64> = indices.iter().map(|&i| values[i]).collect();
        let min_val = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_val = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        if max_val == min_val {
            return IsolationTree {
                split_value: min_val,
                left: None,
                right: None,
                size: n,
            };
        }

        let mut rng = rand::thread_rng();
        let split_value = {
            let r = rng.gen::<f64>();
            min_val * (1.0 - r) + max_val * r
        };

        let left_indices: Vec<usize> = indices
            .iter()
            .filter(|&&i| values[i] < split_value)
            .cloned()
            .collect();
        let right_indices: Vec<usize> = indices
            .iter()
            .filter(|&&i| values[i] >= split_value)
            .cloned()
            .collect();

        if left_indices.is_empty() || right_indices.is_empty() {
            return IsolationTree {
                split_value,
                left: None,
                right: None,
                size: n,
            };
        }

        IsolationTree {
            split_value,
            left: Some(Box::new(Self::build(
                values,
                &left_indices,
                depth + 1,
                max_depth,
            ))),
            right: Some(Box::new(Self::build(
                values,
                &right_indices,
                depth + 1,
                max_depth,
            ))),
            size: n,
        }
    }

    fn path_length(&self, value: f64, depth: usize) -> f64 {
        if self.left.is_none() && self.right.is_none() {
            return depth as f64 + average_path_length(self.size);
        }
        if value < self.split_value {
            if let Some(ref left) = self.left {
                left.path_length(value, depth + 1)
            } else {
                depth as f64
            }
        } else {
            if let Some(ref right) = self.right {
                right.path_length(value, depth + 1)
            } else {
                depth as f64
            }
        }
    }
}

/// Expected path length in a tree over `n` points (Liu, Ting and Zhou, 2008).
// The stable standard library has no name for the Euler-Mascheroni constant.
#[allow(clippy::approx_constant)]
fn average_path_length(n: usize) -> f64 {
    match n {
        0 | 1 => 0.0,
        2 => 1.0,
        _ => {
            let n = n as f64;
            2.0 * ((n - 1.0).ln() + 0.577_215_664_9) - 2.0 * (n - 1.0) / n
        }
    }
}

impl IsolationForest {
    pub fn new(num_trees: usize, max_depth: usize) -> Self {
        IsolationForest {
            sample_size: 0,
            num_trees,
            max_depth,
            trees: Vec::new(),
        }
    }

    /// Build the trees on all of `values` (at least two). Accepts 1 to 10 000
    /// trees, depth 1 to 256, and at most 50 million tree-points in total.
    pub fn fit(&mut self, values: &[f64]) -> Result<(), SeriesError> {
        check(values)?;
        if values.len() < 2 {
            return Err(SeriesError::TooShort);
        }
        if !(1..=10_000).contains(&self.num_trees)
            || !(1..=256).contains(&self.max_depth)
            || self.num_trees.saturating_mul(values.len()) > 50_000_000
        {
            return Err(SeriesError::BadParameter);
        }
        let indices: Vec<usize> = (0..values.len()).collect();
        self.trees = (0..self.num_trees)
            .map(|_| IsolationTree::build(values, &indices, 0, self.max_depth))
            .collect();
        self.sample_size = values.len();
        Ok(())
    }

    /// Score from 0 to 1; higher is easier to isolate. NaN ("not known") before
    /// a successful `fit` or for a value that is not finite.
    pub fn score(&self, value: f64) -> f64 {
        if self.trees.is_empty() || !value.is_finite() {
            return f64::NAN;
        }
        let avg_path: f64 = self
            .trees
            .iter()
            .map(|t| t.path_length(value, 0))
            .sum::<f64>()
            / self.trees.len() as f64;
        2.0_f64.powf(-avg_path / average_path_length(self.sample_size))
    }

    pub fn detect(&self, values: &[f64], threshold: f64) -> Result<Vec<Anomaly>, SeriesError> {
        check(values)?;
        if self.trees.is_empty() || threshold.is_nan() {
            return Err(SeriesError::BadParameter);
        }
        Ok(values
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| {
                let score = self.score(value);
                (score > threshold).then_some(Anomaly {
                    index,
                    value,
                    score,
                    kind: AnomalyKind::IsolationForest,
                })
            })
            .collect())
    }
}
