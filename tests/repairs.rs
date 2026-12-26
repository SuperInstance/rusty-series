//! Checks against independent calculations.
use rusty_series::acf::*;
use rusty_series::anomaly::*;
use rusty_series::arima::*;
use rusty_series::changepoint::*;
use rusty_series::decomposition::*;
use rusty_series::smoothing::*;
use rusty_series::spectral::*;
use rusty_series::telemetry::*;
use rusty_series::{SeriesError, TimeSeries};

/// Fixed-seed uniform noise in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 1000) as f64 / 500.0 - 1.0
        })
        .collect()
}

fn ts(v: Vec<f64>) -> TimeSeries {
    TimeSeries::from_values("t", v)
}

/// Yule-Walker AR(k) coefficients by plain elimination.
fn yule_walker(r: &[f64], k: usize) -> Vec<f64> {
    let mut m: Vec<Vec<f64>> = (0..k)
        .map(|i| {
            let mut row: Vec<f64> = (0..k).map(|j| r[i.abs_diff(j)]).collect();
            row.push(r[i + 1]);
            row
        })
        .collect();
    for c in 0..k {
        for i in 0..k {
            if i != c {
                let f = m[i][c] / m[c][c];
                let pivot = m[c].clone();
                for (x, y) in m[i].iter_mut().zip(pivot) {
                    *x -= f * y;
                }
            }
        }
    }
    (0..k).map(|i| m[i][k] / m[i][i]).collect()
}

#[test]
fn levinson_matches_solving_yule_walker() {
    for seed in 1..20 {
        let v: Vec<f64> = noise(60, seed)
            .windows(3)
            .map(|w| w[0] + 0.8 * w[1] - 0.3 * w[2])
            .collect();
        let r = acf(&v, 6).unwrap();
        let partial = pacf(&v, 6).unwrap();
        for k in 1..=6 {
            let direct = yule_walker(&r, k);
            assert!((partial[k] - direct[k - 1]).abs() < 1e-9);
            let model = fit_ar(&v, k).unwrap();
            for (a, b) in model.ar_coeffs.iter().zip(&direct) {
                assert!((a - b).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn differenced_forecasts_return_to_the_input_scale() {
    let line = ts((1..=10).map(f64::from).collect());
    let f = fit_arima(&line, 1, 1, 0).unwrap().forecast(2).unwrap();
    assert!((f[0] - 11.0).abs() < 1e-9 && (f[1] - 12.0).abs() < 1e-9);
    let squares = ts((0..10).map(|i| f64::from(i * i)).collect());
    let m = fit_arima(&squares, 0, 2, 0).unwrap();
    assert!((m.forecast(1).unwrap()[0] - 100.0).abs() < 1e-9);
    assert!(m.mae(&squares.values) < 1e-9);
}

#[test]
fn moving_average_coefficient_is_recovered() {
    let e = noise(20_001, 5);
    let v: Vec<f64> = e.windows(2).map(|w| w[1] + 0.6 * w[0]).collect();
    let m = fit_arma(&v, 0, 1).unwrap();
    assert!((m.ma_coeffs[0] - 0.6).abs() < 0.03, "{:?}", m.ma_coeffs);
}

#[test]
fn holt_winters_follows_a_line_with_seasons() {
    let y: Vec<f64> = (0..24)
        .map(|t| 10.0 + 2.0 * t as f64 + [3., -1., -3., 1.][t % 4])
        .collect();
    let f = holt_winters(&y, 4, 0.3, 0.1, 0.3)
        .unwrap()
        .forecast(4, Some(4))
        .unwrap();
    for (h, v) in f.iter().enumerate() {
        let t = 24 + h;
        let want = 10.0 + 2.0 * t as f64 + [3., -1., -3., 1.][t % 4];
        assert!((v - want).abs() < 1e-9);
    }
}

#[test]
fn decomposition_recovers_known_parts() {
    let season = [3., -1., -3., 1.];
    let y: Vec<f64> = (0..20).map(|t| 5.0 + t as f64 + season[t % 4]).collect();
    let d = decompose(&ts(y), 4).unwrap();
    for t in 2..18 {
        assert!((d.trend[t] - (5.0 + t as f64)).abs() < 1e-9);
        assert!((d.seasonal[t] - season[t % 4]).abs() < 1e-9);
        assert!(d.residual[t].abs() < 1e-9);
    }
    assert!(d.residual[0].is_nan());
    assert!(decompose(&ts(vec![1.; 12]), 0).is_err());
}

#[test]
fn pelt_matches_trying_every_segmentation() {
    let cost = |s: &[f64]| {
        let m = s.iter().sum::<f64>() / s.len() as f64;
        s.iter().map(|x| (x - m) * (x - m)).sum::<f64>()
    };
    for seed in 1..40 {
        let n = 9;
        let v: Vec<f64> = noise(n, seed)
            .iter()
            .enumerate()
            .map(|(i, e)| e + if i > seed as usize % n { 2.0 } else { 0.0 })
            .collect();
        let penalty = 0.5;
        let total = |cuts: &[usize]| {
            let mut from = 0;
            let mut sum = 0.0;
            for &c in cuts.iter().chain([n].iter()) {
                sum += cost(&v[from..c]) + penalty;
                from = c;
            }
            sum
        };
        let best = (0..1u32 << (n - 1))
            .map(|mask| {
                let cuts: Vec<usize> = (1..n).filter(|i| mask >> (i - 1) & 1 == 1).collect();
                total(&cuts)
            })
            .fold(f64::INFINITY, f64::min);
        let found: Vec<usize> = pelt_detect(&v, penalty)
            .unwrap()
            .iter()
            .map(|c| c.index)
            .collect();
        assert!((total(&found) - best).abs() < 1e-9);
    }
}

#[test]
fn isolation_score_uses_the_fitted_sample_size() {
    let mut f = IsolationForest::new(20, 8);
    assert!(f.score(1.0).is_nan());
    f.fit(&[1.0, 1.0]).unwrap();
    assert!((f.score(1.0) - 0.5).abs() < 1e-12);
}

#[test]
fn quartiles_interpolate() {
    // numpy.percentile([1, 2, 3, 10], [25, 75]) gives 1.75 and 4.75.
    let out = iqr_detect(&[1., 2., 3., 10.], 1.5).unwrap();
    assert_eq!(out.len(), 1);
    assert!((out[0].score - (10.0 - (4.75 + 1.5 * 3.0)) / 3.0).abs() < 1e-12);
}

#[test]
fn no_answer_is_an_error_or_nan() {
    assert!(top_frequencies(&[], 3).is_err());
    assert!(dominant_frequency(&[2.0; 8]).is_err());
    assert_eq!(
        ljung_box(&[1., 2., 3.], 3).unwrap_err(),
        SeriesError::TooShort
    );
    assert!(ts(vec![]).median().is_nan());
    assert!(ts(vec![]).mean().is_nan());
    assert_eq!(
        zscore_detect(&[1., f64::NAN], 1.0).unwrap_err(),
        SeriesError::NotFinite
    );
    assert!(detect_degradation(&ts(vec![1.; 5]), 0).is_err());
    assert!(fit_ar(&[], 1).is_err());
    assert!(fit_ar(&[1., 2.], 5).is_err());
    let events: Vec<TelemetryEvent> = (0..20)
        .map(|i| TelemetryEvent {
            timestamp: f64::from(i),
            metric: MetricKind::CpuUsage,
            value: 0.1,
            labels: vec![],
        })
        .collect();
    let report = analyze_telemetry(&events, &MetricKind::CpuUsage).unwrap();
    assert!(report.changepoints.is_empty());
    assert_eq!(report.dominant_period, None);
    let spread = TimeSeries::from_vec("t", vec![0.0, 1e12], vec![1.0, 3.0]).unwrap();
    assert_eq!(spread.resample_mean(1.0).unwrap().values, vec![1.0, 3.0]);
}
