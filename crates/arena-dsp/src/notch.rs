use crate::butterworth::{iir_notch_sos, sosfiltfilt, DspError, Sos};
use crate::fft::welch_psd_real;
use serde::{Deserialize, Serialize};

/// Policy for line-noise notch filtering — NEVER blindly applies 50 Hz notch to 60 Hz US data!
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineNoisePolicy {
    /// Automatically detect 50 Hz vs 60 Hz line noise from PSD narrowband peak-to-flank ratio.
    /// Applies notch (and harmonics below Nyquist) ONLY to the detected line frequency if it
    /// exceeds `threshold_db` (default 6.0 dB = 4x continuum power).
    Auto {
        threshold_db: f64,
        include_harmonics: bool,
        q_factor: f64,
    },
    /// Explicitly notch a fixed line frequency (e.g. 50.0 or 60.0 Hz).
    Fixed {
        freq_hz: f64,
        include_harmonics: bool,
        q_factor: f64,
    },
    /// Disable notch filtering completely.
    Disabled,
}

impl Default for LineNoisePolicy {
    fn default() -> Self {
        Self::Auto {
            threshold_db: 6.0,
            include_harmonics: true,
            q_factor: 30.0,
        }
    }
}

/// Telemetry from line-noise spectral detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineNoiseDetection {
    pub ratio_50hz: f64,
    pub ratio_60hz: f64,
    pub db_50hz: f64,
    pub db_60hz: f64,
    pub detected_hz: Option<f64>,
    pub applied_notches_hz: Vec<f64>,
}

/// Compute narrowband peak-to-flank PSD power ratio at `target_hz ± 1.0 Hz`
/// against flanking continuum `[target-5..target-2] U [target+2..target+5] Hz`.
pub fn narrowband_line_ratio(freqs: &[f64], psd: &[f64], target_hz: f64, sfreq: f64) -> f64 {
    if freqs.is_empty() || target_hz + 2.0 >= 0.5 * sfreq {
        return 0.0;
    }
    let mut peak_max = 0.0f64;
    let mut flank_vals = Vec::new();
    for (&f, &p) in freqs.iter().zip(psd.iter()) {
        if (f - target_hz).abs() <= 1.0 {
            if p > peak_max {
                peak_max = p;
            }
        } else if ((f >= target_hz - 5.0 && f <= target_hz - 2.0)
            || (f >= target_hz + 2.0 && f <= target_hz + 5.0))
            && f > 1.0
            && f < 0.5 * sfreq - 1.0
        {
            flank_vals.push(p);
        }
    }
    if flank_vals.is_empty() || peak_max <= 0.0 {
        return 0.0;
    }
    flank_vals.sort_by(|a, b| a.total_cmp(b));
    let median_flank = flank_vals[flank_vals.len() / 2];
    if median_flank <= 1e-30 {
        return 0.0;
    }
    peak_max / median_flank
}

/// Detect dominant 50 Hz vs 60 Hz line noise across multi-channel EEG `[C, T]` (flattened row-major).
pub fn detect_line_noise(
    channels_ct: &[f32],
    c: usize,
    t: usize,
    sfreq: f64,
    policy: LineNoisePolicy,
) -> LineNoiseDetection {
    let mut avg_psd: Vec<f64> = Vec::new();
    let mut freqs: Vec<f64> = Vec::new();

    if c > 0 && t >= 16 && sfreq > 105.0 {
        let mut x64 = vec![0.0f64; t];
        for ch in 0..c {
            let slice = &channels_ct[ch * t..(ch + 1) * t];
            for (dst, &src) in x64.iter_mut().zip(slice.iter()) {
                *dst = if src.is_finite() { src as f64 } else { 0.0 };
            }
            let (f, p) = welch_psd_real(&x64, sfreq);
            if avg_psd.is_empty() {
                freqs = f;
                avg_psd = p;
            } else {
                for (a, &b) in avg_psd.iter_mut().zip(p.iter()) {
                    *a += b;
                }
            }
        }
        let inv = 1.0 / (c as f64);
        for a in avg_psd.iter_mut() {
            *a *= inv;
        }
    }

    let ratio_50hz = narrowband_line_ratio(&freqs, &avg_psd, 50.0, sfreq);
    let ratio_60hz = narrowband_line_ratio(&freqs, &avg_psd, 60.0, sfreq);
    let db_50hz = if ratio_50hz > 0.0 {
        10.0 * ratio_50hz.log10()
    } else {
        0.0
    };
    let db_60hz = if ratio_60hz > 0.0 {
        10.0 * ratio_60hz.log10()
    } else {
        0.0
    };

    let build_harmonics = |base_hz: f64, include_harmonics: bool| -> Vec<f64> {
        let nyq = 0.5 * sfreq;
        let mut out = Vec::new();
        let mut mult = 1.0;
        loop {
            let f = base_hz * mult;
            if f >= nyq - 2.0 {
                break;
            }
            out.push(f);
            if !include_harmonics {
                break;
            }
            mult += 1.0;
        }
        out
    };

    match policy {
        LineNoisePolicy::Disabled => LineNoiseDetection {
            ratio_50hz,
            ratio_60hz,
            db_50hz,
            db_60hz,
            detected_hz: None,
            applied_notches_hz: Vec::new(),
        },
        LineNoisePolicy::Fixed {
            freq_hz,
            include_harmonics,
            ..
        } => LineNoiseDetection {
            ratio_50hz,
            ratio_60hz,
            db_50hz,
            db_60hz,
            detected_hz: Some(freq_hz),
            applied_notches_hz: build_harmonics(freq_hz, include_harmonics),
        },
        LineNoisePolicy::Auto {
            threshold_db,
            include_harmonics,
            ..
        } => {
            let detected_hz = if db_60hz >= threshold_db && db_60hz >= db_50hz {
                Some(60.0)
            } else if db_50hz >= threshold_db && db_50hz > db_60hz {
                Some(50.0)
            } else {
                None
            };
            let applied_notches_hz = match detected_hz {
                Some(f0) => build_harmonics(f0, include_harmonics),
                None => Vec::new(),
            };
            LineNoiseDetection {
                ratio_50hz,
                ratio_60hz,
                db_50hz,
                db_60hz,
                detected_hz,
                applied_notches_hz,
            }
        }
    }
}

/// Apply zero-phase IIR notch filters for all frequencies in `notches_hz`.
pub fn apply_notches_zero_phase(
    x: &[f64],
    sfreq: f64,
    notches_hz: &[f64],
    q_factor: f64,
) -> Result<Vec<f64>, DspError> {
    if notches_hz.is_empty() {
        return Ok(x.to_vec());
    }
    let mut sos_all: Vec<Sos> = Vec::with_capacity(notches_hz.len());
    for &f0 in notches_hz {
        if f0 > 0.0 && f0 < 0.5 * sfreq - 1.0 {
            sos_all.push(iir_notch_sos(f0, q_factor, sfreq)?);
        }
    }
    if sos_all.is_empty() {
        return Ok(x.to_vec());
    }
    sosfiltfilt(&sos_all, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn make_eeg_with_hum(c: usize, t: usize, sfreq: f64, hum_hz: Option<f64>) -> Vec<f32> {
        let mut out = vec![0.0f32; c * t];
        let mut state: u64 = 0xdead_beef_cafe_babe;
        for ch in 0..c {
            for i in 0..t {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = (((state >> 33) as f64) / (u32::MAX as f64) - 0.5) * 4.0;
                let sec = (i as f64) / sfreq;
                let mut v = 18.0 * (2.0 * PI * 10.0 * sec).sin()
                    + 8.0 * (2.0 * PI * 6.0 * sec).cos()
                    + noise;
                if let Some(fh) = hum_hz {
                    v += 25.0 * (2.0 * PI * fh * sec).sin();
                }
                out[ch * t + i] = v as f32;
            }
        }
        out
    }

    #[test]
    fn test_auto_detects_60hz_us_and_50hz_eu_and_clean() {
        let sfreq = 250.0;
        let t = 2500;
        let policy = LineNoisePolicy::default();

        // US 60 Hz clinical recording -> detects 60 Hz (+ 120 Hz harmonic below 125 Hz Nyquist? 120 < 123 -> yes!)
        let us = make_eeg_with_hum(4, t, sfreq, Some(60.0));
        let det_us = detect_line_noise(&us, 4, t, sfreq, policy);
        assert_eq!(det_us.detected_hz, Some(60.0), "US det: {:?}", det_us);
        assert!(det_us.db_60hz > 15.0 && det_us.db_50hz < 4.0);
        assert!(det_us.applied_notches_hz.contains(&60.0));

        // EU 50 Hz recording -> detects 50 Hz (+ 100 Hz harmonic)
        let eu = make_eeg_with_hum(4, t, sfreq, Some(50.0));
        let det_eu = detect_line_noise(&eu, 4, t, sfreq, policy);
        assert_eq!(det_eu.detected_hz, Some(50.0), "EU det: {:?}", det_eu);
        assert!(det_eu.db_50hz > 15.0 && det_eu.db_60hz < 4.0);
        assert_eq!(det_eu.applied_notches_hz, vec![50.0, 100.0]);

        // Clean recording -> applies NO unnecessary notch!
        let clean = make_eeg_with_hum(4, t, sfreq, None);
        let det_clean = detect_line_noise(&clean, 4, t, sfreq, policy);
        assert_eq!(det_clean.detected_hz, None, "clean det: {:?}", det_clean);
        assert!(det_clean.applied_notches_hz.is_empty());
    }
}
