use crate::butterworth::DspError;
use std::f64::consts::PI;

/// Modified Bessel function of the first kind, order 0 (`I_0(x)`), for Kaiser window design.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..30 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Zero-phase anti-aliased Kaiser-windowed sinc resampler.
///
/// - When `|sfreq_in - sfreq_out| < 1e-9`, returns an exact clone.
/// - When downsampling, lowpass cutoff automatically scales to `0.95 * (sfreq_out / sfreq_in)`
///   (in input-Nyquist units) with Kaiser `beta = 8.0` (>80 dB stopband attenuation) and
///   `half_width = 16` zero crossings, eliminating aliasing!
/// - Uses reflected boundary indexing and exact per-sample DC unity normalization (`sum(w) = 1.0`).
/// - Output length is exact: `T_out = round(T_in * sfreq_out / sfreq_in)`.
pub fn resample_sinc(x: &[f64], sfreq_in: f64, sfreq_out: f64) -> Result<Vec<f64>, DspError> {
    if !(sfreq_in > 0.0 && sfreq_in.is_finite() && sfreq_out > 0.0 && sfreq_out.is_finite()) {
        return Err(DspError::InvalidParam(format!(
            "Invalid sfreq_in={} or sfreq_out={}",
            sfreq_in, sfreq_out
        )));
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    if (sfreq_in - sfreq_out).abs() <= 1e-9 {
        return Ok(x.to_vec());
    }

    let n_in = x.len();
    let ratio = sfreq_out / sfreq_in;
    let n_out = ((n_in as f64) * ratio).round().max(1.0) as usize;

    // Anti-aliasing cutoff (normalized to input sampling rate; 1.0 = input Nyquist)
    let cutoff = if ratio < 1.0 { 0.95 * ratio } else { 0.98 };
    let half_crossings = 16.0f64;
    let half_width = (half_crossings / cutoff).ceil() as isize;
    let beta = 8.0f64;
    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let max_dist = half_width as f64;

    let mut out = vec![0.0f64; n_out];
    let inv_ratio = sfreq_in / sfreq_out;

    let reflect = |idx: isize, len: isize| -> usize {
        if len <= 1 {
            return 0;
        }
        let mut r = idx;
        loop {
            if r < 0 {
                r = -r;
            } else if r >= len {
                r = 2 * len - 2 - r;
            } else {
                return r as usize;
            }
        }
    };

    for m in 0..n_out {
        let center = (m as f64) * inv_ratio;
        let k_center = center.floor() as isize;
        let k_start = k_center - half_width + 1;
        let k_end = k_center + half_width;

        let mut acc = 0.0f64;
        let mut w_sum = 0.0f64;
        for k in k_start..=k_end {
            let dt = center - (k as f64);
            let norm_u = dt / max_dist;
            if norm_u.abs() >= 1.0 {
                continue;
            }
            let kaiser = bessel_i0(beta * (1.0 - norm_u * norm_u).sqrt()) * inv_i0_beta;
            let w = sinc(dt * cutoff) * kaiser;
            let src_idx = reflect(k, n_in as isize);
            acc += w * x[src_idx];
            w_sum += w;
        }
        out[m] = if w_sum.abs() > 1e-15 { acc / w_sum } else { 0.0 };
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_exact_length_and_anti_aliasing() {
        // 4 seconds at 500 Hz = 2000 samples -> resample to 200 Hz = exact 800 samples!
        // Signal = 10 Hz passband sine + 140 Hz out-of-band sine (which would alias to 60 Hz without AA filter!)
        let sfreq_in = 500.0;
        let sfreq_out = 200.0;
        let n_in = 2000;
        let x: Vec<f64> = (0..n_in)
            .map(|i| {
                let t = (i as f64) / sfreq_in;
                (2.0 * PI * 10.0 * t).sin() + 2.0 * (2.0 * PI * 140.0 * t).sin()
            })
            .collect();

        let y = resample_sinc(&x, sfreq_in, sfreq_out).unwrap();
        assert_eq!(y.len(), 800);

        // Interior samples [100..700] should match pure 10 Hz sine (140 Hz completely rejected!)
        let mut max_err = 0.0f64;
        for m in 100..700 {
            let t = (m as f64) / sfreq_out;
            let expected = (2.0 * PI * 10.0 * t).sin();
            max_err = max_err.max((y[m] - expected).abs());
        }
        assert!(max_err < 1e-2, "aliasing or distortion detected: max_err={max_err}");
    }

    #[test]
    fn test_resample_preserves_dc() {
        let x = vec![42.5f64; 512];
        let y = resample_sinc(&x, 256.0, 200.0).unwrap();
        assert_eq!(y.len(), 400);
        for &v in &y {
            assert!((v - 42.5).abs() < 1e-10);
        }
    }
}
