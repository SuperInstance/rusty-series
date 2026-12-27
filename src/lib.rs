//!
//! # Example
//!
//! ```
//! //! Basic example for `rusty-series`, from the README quick-start (verified as a doctest where the crate includes it).
//! #![allow(unused_variables, unused_mut)]
//!
//! use rusty_series::decomposition::*;
//! use rusty_series::smoothing::*;
//! use rusty_series::spectral::*;
//! use rusty_series::*;
//!
//! fn main() -> Result<(), SeriesError> {
//!     // Create a time series
//!     let ts = TimeSeries::from_values(
//!         "sensor-A",
//!         vec![
//!             10.0, 12.0, 14.0, 11.0, 13.0, 15.0, 12.0, 14.0, 16.0, 13.0, 15.0, 17.0, 14.0, 16.0,
//!             18.0, 15.0, 17.0, 19.0, 16.0, 18.0,
//!         ],
//!     );
//!
//!     println!("Mean: {:.2}, Std: {:.2}", ts.mean(), ts.std_dev());
//!
//!     // Decompose into trend + seasonal + residual
//!     let decomp = decompose(&ts, 4)?;
//!     println!("Trend:     {:?}", &decomp.trend[..5]);
//!     println!("Seasonal:  {:?}", &decomp.seasonal[..4]);
//!
//!     // Forecast 4 steps ahead with Holt-Winters
//!     let hw = holt_winters(&ts.values, 4, 0.3, 0.1, 0.3)?;
//!     let forecast = hw.forecast(4, Some(4))?;
//!     println!("Forecast:  {:?}", forecast);
//!
//!     // Find dominant frequency
//!     let freq = dominant_frequency(&ts.values)?;
//!     println!("Dominant freq: {:.4}", freq);
//!     Ok(())
//! }
//! ```
//!
pub mod acf;
pub mod anomaly;
pub mod arima;
pub mod changepoint;
pub mod decomposition;
pub mod series;
pub mod smoothing;
pub mod spectral;
pub mod telemetry;

pub use series::{SeriesError, TimeSeries};
