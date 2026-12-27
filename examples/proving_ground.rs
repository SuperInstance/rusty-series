//! Proving-ground harness for `rusty-series`: runs the README quick-start workload
//! 10 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use rusty_series::decomposition::*;
use rusty_series::smoothing::*;
use rusty_series::spectral::*;
use rusty_series::*;

fn main() {
    let iterations: u64 = 10;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
        (|| -> Result<(), SeriesError> {
            // Create a time series
            let ts = TimeSeries::from_values(
                "sensor-A",
                vec![
                    10.0, 12.0, 14.0, 11.0, 13.0, 15.0, 12.0, 14.0, 16.0, 13.0, 15.0, 17.0, 14.0,
                    16.0, 18.0, 15.0, 17.0, 19.0, 16.0, 18.0,
                ],
            );

            // Decompose into trend + seasonal + residual
            let decomp = decompose(&ts, 4)?;

            // Forecast 4 steps ahead with Holt-Winters
            let hw = holt_winters(&ts.values, 4, 0.3, 0.1, 0.3)?;
            let forecast = hw.forecast(4, Some(4))?;

            // Find dominant frequency
            let freq = dominant_frequency(&ts.values)?;
            Ok(())
        })()
        .expect("proving-ground iteration failed");
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=rusty-series iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
