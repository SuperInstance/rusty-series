//! Telemetry analysis: monitoring system metrics over time.

use crate::anomaly;
use crate::changepoint;
use crate::decomposition;
use crate::series::{check, SeriesError, TimeSeries};
use crate::smoothing;
use crate::spectral;

/// Telemetry metric types for system monitoring.
#[derive(Debug, Clone, PartialEq)]
pub enum MetricKind {
    ResponseTime,
    ErrorRate,
    CpuUsage,
    MemoryUsage,
    RequestCount,
    Custom(String),
}

/// A telemetry event: a timestamped metric observation.
#[derive(Debug, Clone)]
pub struct TelemetryEvent {
    pub timestamp: f64,
    pub metric: MetricKind,
    pub value: f64,
    pub labels: Vec<(String, String)>,
}

/// Aggregated telemetry analysis result.
#[derive(Debug, Clone)]
pub struct TelemetryReport {
    pub metric: MetricKind,
    pub count: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub anomalies: Vec<anomaly::Anomaly>,
    pub changepoints: Vec<changepoint::ChangePoint>,
    pub trend_direction: TrendDirection,
    /// In samples; `None` when the series is too short or constant.
    pub dominant_period: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TrendDirection {
    Up,
    Down,
    Flat,
}

/// Convert telemetry events into a TimeSeries.
pub fn events_to_series(events: &[TelemetryEvent], kind: &MetricKind) -> TimeSeries {
    let filtered: Vec<&TelemetryEvent> = events.iter().filter(|e| e.metric == *kind).collect();
    let mut ts = TimeSeries::new(&format!("{:?}", kind));
    for e in &filtered {
        ts.push(e.timestamp, e.value);
    }
    ts
}

/// Analyze telemetry events and produce a report.
/// Summarise the events of one kind, in timestamp order. No such events, or a
/// value or timestamp that is not finite, is an error.
pub fn analyze_telemetry(
    events: &[TelemetryEvent],
    kind: &MetricKind,
) -> Result<TelemetryReport, SeriesError> {
    let mut pairs: Vec<(f64, f64)> = events
        .iter()
        .filter(|e| e.metric == *kind)
        .map(|e| (e.timestamp, e.value))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (timestamps, values): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
    check(&values)?;
    check(&timestamps)?;
    let ts = TimeSeries::from_vec(&format!("{:?}", kind), timestamps, values)?;

    let spread = if ts.len() > 1 { ts.std_dev() } else { 0.0 };
    let anomalies = anomaly::zscore_detect(&ts.values, 2.5)?;
    let changepoints = changepoint::cusum_detect(&ts.values, spread * 3.0)?;

    let level = smoothing::simple_exponential_smoothing(&ts.values, 0.3)?.level;
    let range = ts.max() - ts.min();
    let change = (level[level.len() - 1] - level[level.len() / 4]) / range;
    let trend_direction = if change > 0.1 {
        TrendDirection::Up
    } else if change < -0.1 {
        TrendDirection::Down
    } else {
        TrendDirection::Flat
    };

    let dominant_period = if ts.len() > 4 {
        spectral::dominant_frequency(&ts.values)
            .ok()
            .map(|f| 1.0 / f)
    } else {
        None
    };

    Ok(TelemetryReport {
        metric: kind.clone(),
        count: ts.len(),
        mean: ts.mean(),
        std_dev: ts.std_dev(),
        min: ts.min(),
        max: ts.max(),
        anomalies,
        changepoints,
        trend_direction,
        dominant_period,
    })
}

/// Points where the moving average over `window` rose more than 20% in one step.
pub fn detect_degradation(
    ts: &TimeSeries,
    window: usize,
) -> Result<Vec<(usize, f64)>, SeriesError> {
    if window == 0 {
        return Err(SeriesError::BadParameter);
    }
    if window > ts.len() / 2 {
        return Err(SeriesError::TooShort);
    }
    let smooth = decomposition::moving_average(&ts.values, window)?;
    Ok((1..ts.len())
        .filter_map(|i| {
            let increase = (smooth[i] - smooth[i - 1]) / smooth[i - 1].abs().max(1e-6);
            (increase > 0.2).then_some((i, increase))
        })
        .collect())
}
