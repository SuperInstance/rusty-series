# Changelog

## 0.2.0

Breaking: functions that can fail return `Result<_, SeriesError>`.

Wrong answers fixed:
- AR(2) and higher, and partial autocorrelation: a sign error in the Levinson-Durbin recursion.
- Forecasts with differencing were built from the undifferenced series.
- MA coefficients were residual autocorrelations; they are now estimated (Hannan-Rissanen).
- Holt-Winters started its level from zero after the first value.
- Even-period moving averages used one value too many; decomposition treated the missing trend at the ends as zero.
- Isolation forest scores assumed 256 samples whatever the data.
- PELT change points reported segment cost as the cost reduction.

Also: empty, NaN and out-of-range input no longer panics or returns a plausible number. `fft`-style claims removed (the periodogram is a direct DFT). Unused `nalgebra` dependency removed. Licence is MIT.
