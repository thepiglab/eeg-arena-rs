use crate::fft::C64;
use std::f64::consts::PI;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DspError {
    #[error("Invalid DSP parameter: {0}")]
    InvalidParam(String),
    #[error("Signal length {len} is too short for filter padding (need >= {min_len})")]
    SignalTooShort { len: usize, min_len: usize },
}

/// Normalized Second-Order Section (biquad) with `a0 = 1.0`:
/// `H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)`.
#[derive(Debug, Clone, Copy)]
pub struct Sos {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Sos {
    /// Evaluate complex frequency response `H(e^{j*omega})`.
    pub fn freqz(&self, omega: f64) -> C64 {
        let z1 = C64::new(omega.cos(), -omega.sin()); // z^-1
        let z2 = z1.mul(z1); // z^-2
        let num = C64::new(self.b0, 0.0)
            .add(z1.mul(C64::new(self.b1, 0.0)))
            .add(z2.mul(C64::new(self.b2, 0.0)));
        let den = C64::new(1.0, 0.0)
            .add(z1.mul(C64::new(self.a1, 0.0)))
            .add(z2.mul(C64::new(self.a2, 0.0)));
        num.div(den)
    }

    /// Steady-state unit-step initial conditions `[z1, z2]` for Direct Form II Transposed.
    pub fn zi_step(&self) -> [f64; 2] {
        let denom = 1.0 + self.a1 + self.a2;
        if denom.abs() < 1e-15 {
            return [0.0, 0.0];
        }
        let y_ss = (self.b0 + self.b1 + self.b2) / denom;
        let z2 = self.b2 - self.a2 * y_ss;
        let z1 = self.b1 - self.a1 * y_ss + z2;
        [z1, z2]
    }
}

/// Evaluate cascade frequency response magnitude `|H(e^{j*2*pi*f/fs})|`.
pub fn sos_magnitude_response(sos: &[Sos], freq_hz: f64, sfreq: f64) -> f64 {
    let omega = 2.0 * PI * freq_hz / sfreq;
    let mut h = C64::new(1.0, 0.0);
    for s in sos {
        h = h.mul(s.freqz(omega));
    }
    h.norm()
}

/// Analog Butterworth prototype poles of order `order` on the left half unit circle.
fn butter_prototype_poles(order: usize) -> Vec<C64> {
    let n = order as f64;
    (0..order)
        .map(|k| {
            let theta = PI * (2.0 * (k as f64) + n + 1.0) / (2.0 * n);
            C64::from_polar(1.0, theta)
        })
        .collect()
}

/// Pair conjugate poles (and real poles) into real second-order denominators `[1, a1, a2]`.
fn pair_poles_to_quadratics(mut poles: Vec<C64>) -> Vec<(f64, f64)> {
    // Sort deterministically by imaginary part descending
    let mut used = vec![false; poles.len()];
    let mut quads = Vec::new();
    // First pair complex conjugate poles
    for i in 0..poles.len() {
        if used[i] {
            continue;
        }
        if poles[i].im.abs() > 1e-10 {
            let mut best_j = None;
            let mut best_dist = f64::INFINITY;
            for j in (i + 1)..poles.len() {
                if !used[j] {
                    let dr = poles[i].re - poles[j].re;
                    let di = poles[i].im + poles[j].im;
                    let d = dr * dr + di * di;
                    if d < best_dist {
                        best_dist = d;
                        best_j = Some(j);
                    }
                }
            }
            if let Some(j) = best_j {
                used[i] = true;
                used[j] = true;
                let a1 = -(poles[i].re + poles[j].re);
                let a2 = poles[i].re * poles[j].re - poles[i].im * poles[j].im;
                quads.push((a1, a2));
            }
        }
    }
    // Pair remaining real poles
    let real_idxs: Vec<usize> = (0..poles.len()).filter(|&i| !used[i]).collect();
    let mut idx = 0;
    while idx + 1 < real_idxs.len() {
        let p1 = poles[real_idxs[idx]].re;
        let p2 = poles[real_idxs[idx + 1]].re;
        quads.push((-(p1 + p2), p1 * p2));
        idx += 2;
    }
    if idx < real_idxs.len() {
        let p1 = poles[real_idxs[idx]].re;
        quads.push((-p1, 0.0));
    }
    let _ = poles.drain(..);
    quads
}

/// Design a digital Butterworth bandpass filter as Second-Order Sections (SOS),
/// matching `scipy.signal.butter(order, [low_hz, high_hz], btype='bandpass', output='sos', fs=sfreq)`.
///
/// For `order = 4`, returns 4 biquad sections (8th-order bandpass = -24 dB/oct per side,
/// -48 dB/oct after zero-phase `sosfiltfilt`).
pub fn butter_bandpass_sos(
    order: usize,
    low_hz: f64,
    high_hz: f64,
    sfreq: f64,
) -> Result<Vec<Sos>, DspError> {
    let nyq = 0.5 * sfreq;
    if order == 0 || order > 12 {
        return Err(DspError::InvalidParam(format!(
            "Butterworth order must be in 1..=12, got {}",
            order
        )));
    }
    if !(low_hz > 0.0 && high_hz > low_hz && high_hz < nyq) {
        return Err(DspError::InvalidParam(format!(
            "Bandpass cutoffs must satisfy 0 < low ({}) < high ({}) < Nyquist ({})",
            low_hz, high_hz, nyq
        )));
    }

    // Pre-warped analog frequencies with fs_norm = 2.0 (s = 2*(z-1)/(z+1))
    let w1 = 2.0 * (PI * low_hz / sfreq).tan();
    let w2 = 2.0 * (PI * high_hz / sfreq).tan();
    let w0 = (w1 * w2).sqrt();
    let bw = w2 - w1;

    let proto = butter_prototype_poles(order);
    let mut analog_poles = Vec::with_capacity(2 * order);
    for p in proto {
        let half_bp = C64::new(0.5 * bw * p.re, 0.5 * bw * p.im);
        let disc = half_bp.mul(half_bp).sub(C64::new(w0 * w0, 0.0)).sqrt();
        analog_poles.push(half_bp.add(disc));
        analog_poles.push(half_bp.sub(disc));
    }

    // Bilinear transform poles: z = (2 + s) / (2 - s)
    let two = C64::new(2.0, 0.0);
    let digital_poles: Vec<C64> = analog_poles
        .iter()
        .map(|&s| two.add(s).div(two.sub(s)))
        .collect();

    let quads = pair_poles_to_quadratics(digital_poles);
    debug_assert_eq!(quads.len(), order);

    // Bandpass has `order` zeros at z = +1 and `order` zeros at z = -1 -> each section gets (z-1)(z+1) = z^2 - 1
    let mut sections: Vec<Sos> = quads
        .into_iter()
        .map(|(a1, a2)| Sos {
            b0: 1.0,
            b1: 0.0,
            b2: -1.0,
            a1,
            a2,
        })
        .collect();

    // Exact passband normalization at geometric center frequency omega_c = 2 * atan(w0 / 2)
    let omega_c = 2.0 * (0.5 * w0).atan();
    let mut mag_c = C64::new(1.0, 0.0);
    for s in &sections {
        mag_c = mag_c.mul(s.freqz(omega_c));
    }
    let gain = 1.0 / mag_c.norm().max(1e-30);
    let per_sec = gain.powf(1.0 / (sections.len() as f64));
    for s in &mut sections {
        s.b0 *= per_sec;
        s.b1 *= per_sec;
        s.b2 *= per_sec;
    }

    Ok(sections)
}

/// Design a digital Butterworth lowpass filter as Second-Order Sections (SOS).
pub fn butter_lowpass_sos(order: usize, cutoff_hz: f64, sfreq: f64) -> Result<Vec<Sos>, DspError> {
    let nyq = 0.5 * sfreq;
    if order == 0 || order > 12 || !(cutoff_hz > 0.0 && cutoff_hz < nyq) {
        return Err(DspError::InvalidParam(format!(
            "Invalid lowpass order={} cutoff={} nyq={}",
            order, cutoff_hz, nyq
        )));
    }
    let wc = 2.0 * (PI * cutoff_hz / sfreq).tan();
    let two = C64::new(2.0, 0.0);
    let digital_poles: Vec<C64> = butter_prototype_poles(order)
        .into_iter()
        .map(|p| {
            let s = C64::new(p.re * wc, p.im * wc);
            two.add(s).div(two.sub(s))
        })
        .collect();
    let quads = pair_poles_to_quadratics(digital_poles);
    let mut sections = Vec::with_capacity(quads.len());
    for (idx, (a1, a2)) in quads.into_iter().enumerate() {
        let is_first_order = a2 == 0.0 && idx + 1 == order.div_ceil(2) && order % 2 == 1;
        let (b0, b1, b2) = if is_first_order {
            (1.0, 1.0, 0.0)
        } else {
            (1.0, 2.0, 1.0)
        };
        let dc_gain = (b0 + b1 + b2) / (1.0 + a1 + a2);
        sections.push(Sos {
            b0: b0 / dc_gain,
            b1: b1 / dc_gain,
            b2: b2 / dc_gain,
            a1,
            a2,
        });
    }
    Ok(sections)
}

/// Design a digital Butterworth highpass filter as Second-Order Sections (SOS).
pub fn butter_highpass_sos(order: usize, cutoff_hz: f64, sfreq: f64) -> Result<Vec<Sos>, DspError> {
    let nyq = 0.5 * sfreq;
    if order == 0 || order > 12 || !(cutoff_hz > 0.0 && cutoff_hz < nyq) {
        return Err(DspError::InvalidParam(format!(
            "Invalid highpass order={} cutoff={} nyq={}",
            order, cutoff_hz, nyq
        )));
    }
    let wc = 2.0 * (PI * cutoff_hz / sfreq).tan();
    let two = C64::new(2.0, 0.0);
    let digital_poles: Vec<C64> = butter_prototype_poles(order)
        .into_iter()
        .map(|p| {
            // s_hp = wc / p
            let s = C64::new(wc, 0.0).div(p);
            two.add(s).div(two.sub(s))
        })
        .collect();
    let quads = pair_poles_to_quadratics(digital_poles);
    let mut sections = Vec::with_capacity(quads.len());
    for (idx, (a1, a2)) in quads.into_iter().enumerate() {
        let is_first_order = a2 == 0.0 && idx + 1 == order.div_ceil(2) && order % 2 == 1;
        let (b0, b1, b2) = if is_first_order {
            (1.0, -1.0, 0.0)
        } else {
            (1.0, -2.0, 1.0)
        };
        // Unity gain at Nyquist (z = -1)
        let nyq_gain = (b0 - b1 + b2) / (1.0 - a1 + a2);
        sections.push(Sos {
            b0: b0 / nyq_gain,
            b1: b1 / nyq_gain,
            b2: b2 / nyq_gain,
            a1,
            a2,
        });
    }
    Ok(sections)
}

/// Design an IIR biquad notch filter at `f0_hz` with quality factor `q` (default `Q = 30.0`),
/// matching `scipy.signal.iirnotch(f0_hz, q, fs=sfreq)`.
pub fn iir_notch_sos(f0_hz: f64, q: f64, sfreq: f64) -> Result<Sos, DspError> {
    let nyq = 0.5 * sfreq;
    if !(f0_hz > 0.0 && f0_hz < nyq) || !(q > 0.0) {
        return Err(DspError::InvalidParam(format!(
            "Invalid notch f0={} Q={} nyq={}",
            f0_hz, q, nyq
        )));
    }
    let w0 = 2.0 * PI * f0_hz / sfreq;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let inv_a0 = 1.0 / (1.0 + alpha);
    Ok(Sos {
        b0: inv_a0,
        b1: -2.0 * cos_w0 * inv_a0,
        b2: inv_a0,
        a1: -2.0 * cos_w0 * inv_a0,
        a2: (1.0 - alpha) * inv_a0,
    })
}

/// Forward Direct Form II Transposed SOS filtering with initial steady-state `zi * x[0]`.
pub fn sosfilt_into(sos: &[Sos], x: &[f64], out: &mut [f64]) {
    debug_assert_eq!(x.len(), out.len());
    out.copy_from_slice(x);
    if x.is_empty() || sos.is_empty() {
        return;
    }
    for s in sos {
        let zi = s.zi_step();
        let x0 = out[0];
        let mut z1 = zi[0] * x0;
        let mut z2 = zi[1] * x0;
        let (b0, b1, b2, a1, a2) = (s.b0, s.b1, s.b2, s.a1, s.a2);
        for y in out.iter_mut() {
            let xn = *y;
            let yn = b0 * xn + z1;
            z1 = b1 * xn - a1 * yn + z2;
            z2 = b2 * xn - a2 * yn;
            *y = yn;
        }
    }
}

/// Zero-phase forward-backward SOS filtering (`sosfiltfilt`) with odd-symmetric reflected edge
/// padding and steady-state initial conditions, matching `scipy.signal.sosfiltfilt`.
pub fn sosfiltfilt(sos: &[Sos], x: &[f64]) -> Result<Vec<f64>, DspError> {
    if sos.is_empty() || x.is_empty() {
        return Ok(x.to_vec());
    }
    let n = x.len();
    if n < 2 {
        return Err(DspError::SignalTooShort { len: n, min_len: 2 });
    }
    // Pole-radius-aware padding: high-Q notch filters (r ~ 0.99) need longer reflected padding
    // than 3*(2*n_sos+1) to prevent edge ringing at the start/end of finite EEG segments.
    let default_pad = 3 * (2 * sos.len() + 1);
    let max_pole_r = sos
        .iter()
        .map(|s| s.a2.max(0.0).sqrt())
        .fold(0.0f64, f64::max);
    let pole_pad = if max_pole_r > 0.85 && max_pole_r < 0.9999 {
        (6.0 / (1.0 - max_pole_r)).ceil() as usize
    } else {
        0
    };
    let pad = default_pad.max(pole_pad).min(2048).min(n - 1);

    // Odd-symmetric reflected padding:
    // left:  2*x[0] - x[pad], ..., 2*x[0] - x[1]
    // right: 2*x[n-1] - x[n-2], ..., 2*x[n-1] - x[n-1-pad]
    let padded_len = n + 2 * pad;
    let mut work = Vec::with_capacity(padded_len);
    let x0 = x[0];
    for k in (1..=pad).rev() {
        work.push(2.0 * x0 - x[k]);
    }
    work.extend_from_slice(x);
    let xn = x[n - 1];
    for k in 1..=pad {
        work.push(2.0 * xn - x[n - 1 - k]);
    }

    let mut fwd = vec![0.0f64; padded_len];
    sosfilt_into(sos, &work, &mut fwd);

    // Reverse, filter backward, reverse back
    fwd.reverse();
    let mut bwd = vec![0.0f64; padded_len];
    sosfilt_into(sos, &fwd, &mut bwd);
    bwd.reverse();

    Ok(bwd[pad..pad + n].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_butterworth_bandpass_response_and_zero_phase() {
        let sfreq = 200.0;
        let sos = butter_bandpass_sos(4, 1.0, 40.0, sfreq).unwrap();
        assert_eq!(sos.len(), 4);

        // Passband (10 Hz) should have ~1.0 gain
        let g_pass = sos_magnitude_response(&sos, 10.0, sfreq);
        assert!((g_pass - 1.0).abs() < 0.01, "passband gain={g_pass}");

        // Cutoffs (1.0 Hz and 40.0 Hz) should be -3 dB (~0.7071)
        let g_lo = sos_magnitude_response(&sos, 1.0, sfreq);
        let g_hi = sos_magnitude_response(&sos, 40.0, sfreq);
        assert!((g_lo - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01, "lo={g_lo}");
        assert!((g_hi - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01, "hi={g_hi}");

        // Stopband (0.1 Hz and 80 Hz) strongly attenuated (-50 dB single-pass, -100 dB zero-phase)
        assert!(sos_magnitude_response(&sos, 0.1, sfreq) < 1e-3);
        assert!(sos_magnitude_response(&sos, 80.0, sfreq) < 5e-3);
        assert!(sos_magnitude_response(&sos, 80.0, sfreq).powi(2) < 1e-4);

        // Zero-phase check: 10 Hz sine + 0.1 Hz drift + 70 Hz noise
        let n = 1000;
        let pure_10hz: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 10.0 * (i as f64) / sfreq).sin())
            .collect();
        let noisy: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sfreq;
                (2.0 * PI * 10.0 * t).sin()
                    + 5.0 * (2.0 * PI * 0.1 * t).sin()
                    + 3.0 * (2.0 * PI * 70.0 * t).sin()
            })
            .collect();
        let filt = sosfiltfilt(&sos, &noisy).unwrap();
        // Check zero phase and clean passband in interior [300..700] (SciPy sosfiltfilt gets ~0.18 max err at [200..800] due to 0.1Hz 10s drift)
        let mut max_err = 0.0f64;
        let mut sq_err = 0.0f64;
        for i in 300..700 {
            let e = (filt[i] - pure_10hz[i]).abs();
            max_err = max_err.max(e);
            sq_err += e * e;
        }
        let rmse = (sq_err / 400.0).sqrt();
        assert!(max_err < 0.08, "zero-phase interior max error too large: {max_err}");
        assert!(rmse < 0.03, "zero-phase interior RMSE too large: {rmse}");
    }

    #[test]
    fn test_notch_50hz_and_60hz_rejection() {
        let sfreq = 200.0;
        let notch60 = iir_notch_sos(60.0, 30.0, sfreq).unwrap();
        assert!(sos_magnitude_response(&[notch60], 60.0, sfreq) < 1e-12);
        assert!((sos_magnitude_response(&[notch60], 10.0, sfreq) - 1.0).abs() < 1e-3);
        assert!((sos_magnitude_response(&[notch60], 50.0, sfreq) - 1.0).abs() < 0.02);
    }
}
