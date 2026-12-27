# rusty-series

> A time-series toolkit in pure Rust.

Decomposition, ARIMA forecasting, exponential smoothing, change point detection, anomaly detection, a DFT periodogram, and telemetry pipelines — all in one crate.

## Why This Exists

Python has `statsmodels`. R has `forecast`. Rust had… fragments. `rusty-series` is a single, cohesive toolkit that takes you from raw data to actionable insights without leaving Rust.

No C dependencies. No Python FFI. Pure Rust.

Every function that can fail returns `Result<_, SeriesError>`; empty, NaN or infinite input is never answered with a made-up number.

## What's Inside

| Module | What It Does |
|--------|-------------|
| **TimeSeries** | Core data structure — stats, slicing, differencing, resampling |
| **Decomposition** | Additive & multiplicative: trend + seasonal + residual |
| **ACF/PACF** | Autocorrelation, partial autocorrelation, Ljung-Box test |
| **ARIMA** | AR by Yule-Walker, ARMA by two-stage Hannan-Rissanen (not maximum likelihood), differencing for ARIMA |
| **Smoothing** | Single, double, and Holt-Winters exponential smoothing |
| **Change Point** | CUSUM, PELT, and binary segmentation |
| **Anomaly** | Z-score, IQR, and isolation forest detection |
| **Spectral** | Periodogram by direct DFT (quadratic time, not an FFT), dominant frequency, band power |
| **Telemetry** | System metrics pipeline with degradation detection |

## Quick Start

```toml
[dependencies]
rusty-series = "0.2"
```

```rust
use rusty_series::*;
use rusty_series::decomposition::*;
use rusty_series::smoothing::*;
use rusty_series::arima::*;
use rusty_series::spectral::*;

fn main() -> Result<(), SeriesError> {
    // Create a time series
    let ts = TimeSeries::from_values("sensor-A", vec![
        10.0, 12.0, 14.0, 11.0, 13.0, 15.0, 12.0, 14.0, 16.0, 13.0,
        15.0, 17.0, 14.0, 16.0, 18.0, 15.0, 17.0, 19.0, 16.0, 18.0,
    ]);

    println!("Mean: {:.2}, Std: {:.2}", ts.mean(), ts.std_dev());

    // Decompose into trend + seasonal + residual
    let decomp = decompose(&ts, 4)?;
    println!("Trend:     {:?}", &decomp.trend[..5]);
    println!("Seasonal:  {:?}", &decomp.seasonal[..4]);

    // Forecast 4 steps ahead with Holt-Winters
    let hw = holt_winters(&ts.values, 4, 0.3, 0.1, 0.3)?;
    let forecast = hw.forecast(4, Some(4))?;
    println!("Forecast:  {:?}", forecast);

    // Find dominant frequency
    let freq = dominant_frequency(&ts.values)?;
    println!("Dominant freq: {:.4}", freq);
    Ok(())
}
```

## API Tour

```rust
use rusty_series::{anomaly::*, arima::*, changepoint::*, decomposition::*, spectral::*};
use rusty_series::{SeriesError, TimeSeries};

fn main() -> Result<(), SeriesError> {
    let values: Vec<f64> = (0..48)
        .map(|i| 20.0 + (i % 4) as f64 + ((i * 7919) % 13) as f64 / 10.0)
        .collect();
    let ts = TimeSeries::from_values("sensor-B", values.clone());

    // Decomposition
    let additive = decompose(&ts, 4)?;
    let multiplicative = decompose_multiplicative(&ts, 4)?;

    // AR and ARIMA
    let ar = fit_ar(&values, 2)?;
    let arima = fit_arima(&ts, 1, 1, 0)?;
    println!("{:?} MAE {:.4}", arima.forecast(10)?, arima.mae(&values));

    // Anomalies
    let z = zscore_detect(&values, 2.5)?;
    let iqr = iqr_detect(&values, 1.5)?;
    let mut forest = IsolationForest::new(100, 8);
    forest.fit(&values)?;
    let odd = forest.detect(&values, 0.6)?;

    // Spectrum
    let spectrum = periodogram(&values)?;
    let top = top_frequencies(&values, 3)?;
    let power = band_power(&values, 0.1, 0.5)?;

    // Change points
    let alarms = cusum_detect(&values, 5.0)?;
    let segments = pelt_detect(&values, 10.0)?;
    let splits = binary_segmentation(&values, 5.0)?;
    Ok(())
}
```

## Limits

- An ARMA estimate that is not invertible is returned as an error. Noise-free data often ends this way.
- Trend and residual are NaN at both ends of a decomposition.
- With `n` values no z-score exceeds `sqrt(n - 1)`.
- The isolation forest is random: scores differ a little between runs.

## Requirements

- Rust 2021 edition or later
- Dependencies: `serde`, `rand`

## Running Tests

```bash
cargo test
```

Tests cover every module, check the main algorithms against independent calculations, and run an end-to-end pipeline.

## Links

- API docs: https://docs.rs/rusty-series
- crates.io: https://crates.io/crates/rusty-series

## License

MIT
