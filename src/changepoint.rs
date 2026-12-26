use crate::series::{check, SeriesError};

fn check_input(values: &[f64], limit: f64) -> Result<(), SeriesError> {
    check(values)?;
    if limit.is_nan() || limit < 0.0 {
        return Err(SeriesError::BadParameter);
    }
    Ok(())
}

/// Change point detected in a time series.
#[derive(Debug, Clone)]
pub struct ChangePoint {
    pub index: usize,
    pub cost_reduction: f64,
}

/// CUSUM change point detection.
/// Detects shifts in mean by tracking cumulative sums.
/// Alarms of a two-sided CUSUM around the mean of the whole series.
pub fn cusum_detect(values: &[f64], threshold: f64) -> Result<Vec<ChangePoint>, SeriesError> {
    check_input(values, threshold)?;
    if values.iter().all(|&v| v == values[0]) {
        return Ok(Vec::new());
    }
    let mean: f64 = values.iter().sum::<f64>() / values.len() as f64;
    let mut cusum_pos = 0.0;
    let mut cusum_neg = 0.0;
    let mut changepoints = Vec::new();

    for (i, &v) in values.iter().enumerate() {
        let diff = v - mean;
        cusum_pos = (cusum_pos + diff).max(0.0);
        cusum_neg = (cusum_neg - diff).max(0.0);

        if cusum_pos > threshold || cusum_neg > threshold {
            changepoints.push(ChangePoint {
                index: i,
                cost_reduction: cusum_pos.max(cusum_neg),
            });
            cusum_pos = 0.0;
            cusum_neg = 0.0;
        }
    }
    Ok(changepoints)
}

/// Cost function for PELT: sum of squared deviations from segment mean.
fn segment_cost(values: &[f64], start: usize, end: usize) -> f64 {
    if end <= start {
        return 0.0;
    }
    let seg = &values[start..end];
    let mean: f64 = seg.iter().sum::<f64>() / seg.len() as f64;
    seg.iter().map(|x| (x - mean).powi(2)).sum()
}

/// PELT (Pruned Exact Linear Time) change point detection.
/// Finds optimal segmentation minimizing total cost + penalty.
/// Exact least-squares segmentation with `penalty` per segment (PELT). Each
/// change point is the first index of a new segment.
pub fn pelt_detect(values: &[f64], penalty: f64) -> Result<Vec<ChangePoint>, SeriesError> {
    check_input(values, penalty)?;
    let n = values.len();
    if n > 20_000 {
        return Err(SeriesError::BadParameter);
    }

    // cost[i] = optimal cost for data[0..i]
    let mut cost = vec![f64::INFINITY; n + 1];
    cost[0] = 0.0;

    // last_cp[i] = last changepoint before i
    let mut last_cp = vec![0usize; n + 1];

    // Candidate set
    let mut candidates: Vec<usize> = vec![0];

    for tau in 1..=n {
        let mut best_cost = f64::INFINITY;
        let mut best_t = 0;
        for &t in &candidates {
            let c = cost[t] + segment_cost(values, t, tau) + penalty;
            if c < best_cost {
                best_cost = c;
                best_t = t;
            }
        }
        cost[tau] = best_cost;
        last_cp[tau] = best_t;

        // Prune: remove candidates where cost[t] + min_segment_cost >= cost[tau]
        candidates.retain(|&t| cost[t] + segment_cost(values, t, tau) <= cost[tau]);
        candidates.push(tau);
    }

    // Backtrack to find changepoints
    let mut bounds = vec![n];
    let mut tau = n;
    while last_cp[tau] > 0 {
        tau = last_cp[tau];
        bounds.push(tau);
    }
    bounds.push(0);
    bounds.reverse();
    Ok(bounds
        .windows(3)
        .map(|w| ChangePoint {
            index: w[1],
            cost_reduction: segment_cost(values, w[0], w[2])
                - segment_cost(values, w[0], w[1])
                - segment_cost(values, w[1], w[2]),
        })
        .collect())
}

/// Greedy splitting while the gain in squared error exceeds `penalty`.
pub fn binary_segmentation(values: &[f64], penalty: f64) -> Result<Vec<ChangePoint>, SeriesError> {
    check_input(values, penalty)?;
    if values.len() > 20_000 {
        return Err(SeriesError::BadParameter);
    }
    let mut cps = Vec::new();
    // An explicit stack: no recursion depth to run out of.
    let mut pending = vec![(0, values.len())];
    while let Some((start, end)) = pending.pop() {
        if end - start < 2 {
            continue;
        }
        let total_cost = segment_cost(values, start, end);
        let mut best_gain = 0.0;
        let mut best_t = start;
        for t in start + 1..end {
            let gain = total_cost - segment_cost(values, start, t) - segment_cost(values, t, end);
            if gain > best_gain {
                best_gain = gain;
                best_t = t;
            }
        }
        if best_gain > penalty {
            cps.push(ChangePoint {
                index: best_t,
                cost_reduction: best_gain,
            });
            pending.push((start, best_t));
            pending.push((best_t, end));
        }
    }
    cps.sort_by_key(|cp| cp.index);
    Ok(cps)
}
