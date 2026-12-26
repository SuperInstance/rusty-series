use crate::series::{check, SeriesError};

/// Longest input accepted: the transform here takes quadratic time.
const MAX_LEN: usize = 100_000;

/// Spectral analysis result.
#[derive(Debug, Clone)]
pub struct SpectralResult {
    pub frequencies: Vec<f64>,
    pub periodogram: Vec<f64>,
}

/// Compute periodogram using the Discrete Fourier Transform.
/// Returns frequencies and power spectral density.
/// Power at frequencies `0..=1/2` cycles per sample, by a direct DFT (not an FFT).
pub fn periodogram(values: &[f64]) -> Result<SpectralResult, SeriesError> {
    check(values)?;
    let n = values.len();
    if n > MAX_LEN {
        return Err(SeriesError::BadParameter);
    }

    let mut freqs = Vec::new();
    let mut powers = Vec::new();

    let mean: f64 = values.iter().sum::<f64>() / n as f64;
    let centered: Vec<f64> = values.iter().map(|x| x - mean).collect();

    let half = n / 2 + 1;
    for k in 0..half {
        let freq = k as f64 / n as f64;
        let mut re = 0.0;
        let mut im = 0.0;
        for (t, &x) in centered.iter().enumerate() {
            let angle = 2.0 * std::f64::consts::PI * k as f64 * t as f64 / n as f64;
            re += x * angle.cos();
            im -= x * angle.sin();
        }
        let power = (re * re + im * im) / n as f64;
        freqs.push(freq);
        powers.push(power);
    }

    if powers.iter().any(|p| !p.is_finite()) {
        return Err(SeriesError::NotFinite);
    }
    Ok(SpectralResult {
        frequencies: freqs,
        periodogram: powers,
    })
}

/// Find the dominant frequency (peak in periodogram, excluding DC).
/// The non-zero frequency with the most power. A constant or one-value series
/// has none, which is an error.
pub fn dominant_frequency(values: &[f64]) -> Result<f64, SeriesError> {
    let top = top_frequencies(values, 1)?;
    match top.first() {
        Some(&(f, _)) if values.iter().any(|&v| v != values[0]) => Ok(f),
        _ => Err(SeriesError::TooShort),
    }
}

/// Up to `k` `(frequency, power)` pairs, strongest first, without frequency zero.
pub fn top_frequencies(values: &[f64], k: usize) -> Result<Vec<(f64, f64)>, SeriesError> {
    let result = periodogram(values)?;
    let mut pairs: Vec<(f64, f64)> = result
        .frequencies
        .into_iter()
        .zip(result.periodogram)
        .skip(1)
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    Ok(pairs)
}

/// Sum of the power at frequencies from `f_low` to `f_high`.
pub fn band_power(values: &[f64], f_low: f64, f_high: f64) -> Result<f64, SeriesError> {
    if f_low.is_nan() || f_high.is_nan() || f_low > f_high {
        return Err(SeriesError::BadParameter);
    }
    let result = periodogram(values)?;
    Ok(result
        .frequencies
        .iter()
        .zip(&result.periodogram)
        .filter(|(f, _)| **f >= f_low && **f <= f_high)
        .map(|(_, p)| *p)
        .sum())
}
