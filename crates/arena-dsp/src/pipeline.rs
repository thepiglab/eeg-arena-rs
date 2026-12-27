use crate::butterworth::{
    butter_bandpass_sos, butter_highpass_sos, butter_lowpass_sos, sosfiltfilt, DspError,
};
use crate::notch::{apply_notches_zero_phase, detect_line_noise, LineNoiseDetection, LineNoisePolicy};
use crate::resample::resample_sinc;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Complete deterministic EEG DSP configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DspConfig {
    /// Zero-phase Butterworth order (default: 4, matching `scipy.signal.butter(4, ...)`).
    pub filter_order: usize,
    /// Optional highpass cutoff in Hz (e.g. `Some(0.5)`).
    pub low_cut_hz: Option<f64>,
    /// Optional lowpass cutoff in Hz (e.g. `Some(45.0)` or `Some(75.0)`).
    pub high_cut_hz: Option<f64>,
    /// Line-noise notch policy (default: `Auto` detecting 50 Hz vs 60 Hz!).
    pub line_noise: LineNoisePolicy,
    /// Optional target sampling rate in Hz (anti-aliased Kaiser-sinc resampling).
    pub target_sfreq: Option<f64>,
    /// Optional common average reference (CAR) applied per sample across channels.
    pub common_average_ref: bool,
}

impl Default for DspConfig {
    fn default() -> Self {
        Self {
            filter_order: 4,
            low_cut_hz: Some(0.5),
            high_cut_hz: Some(45.0),
            line_noise: LineNoisePolicy::default(),
            target_sfreq: Some(200.0),
            common_average_ref: false,
        }
    }
}

/// Output of preprocessing a continuous multi-channel EEG recording `[C, T]`.
#[derive(Debug, Clone)]
pub struct PreprocessedRecording {
    pub data: Vec<f32>,
    pub n_channels: usize,
    pub n_times: usize,
    pub sfreq: f64,
    pub line_noise: LineNoiseDetection,
}

/// Deterministically preprocess a continuous multi-channel EEG recording `[C, T]` (already in `uV`):
/// 1. Auto-detect (or use fixed) 50 Hz vs 60 Hz line-noise frequency on original sampling rate.
/// 2. Zero-phase IIR notch filter(s) before resampling (so line noise never aliases).
/// 3. Zero-phase 4th-order Butterworth SOS bandpass/highpass/lowpass (clamped safely below Nyquist).
/// 4. Anti-aliased Kaiser-sinc resampling to `target_sfreq` (if specified and different).
/// 5. Optional Common Average Reference (CAR).
///
/// Parallelized cleanly over channels via `rayon`; bitwise deterministic across thread counts!
pub fn preprocess_recording(
    data_ct: &[f32],
    c: usize,
    t: usize,
    sfreq_in: f64,
    cfg: &DspConfig,
) -> Result<PreprocessedRecording, DspError> {
    if data_ct.len() != c * t {
        return Err(DspError::InvalidParam(format!(
            "data len {} != c*t ({}*{})",
            data_ct.len(),
            c,
            t
        )));
    }
    if c == 0 || t == 0 {
        return Err(DspError::InvalidParam("empty recording".into()));
    }

    // 1. Line noise detection on original recording
    let line_noise = detect_line_noise(data_ct, c, t, sfreq_in, cfg.line_noise);
    let q_factor = match cfg.line_noise {
        LineNoisePolicy::Auto { q_factor, .. } | LineNoisePolicy::Fixed { q_factor, .. } => q_factor,
        LineNoisePolicy::Disabled => 30.0,
    };

    // 2. Build Nyquist-safe Butterworth SOS filter at input sampling rate
    let nyq = 0.5 * sfreq_in;
    let lo = cfg.low_cut_hz.filter(|&f| f > 0.0 && f < nyq - 1e-3);
    let hi = cfg.high_cut_hz.map(|f| f.min(nyq - 1.0)).filter(|&f| f > 0.0);
    let sos = match (lo, hi) {
        (Some(l), Some(h)) if h > l => Some(butter_bandpass_sos(cfg.filter_order, l, h, sfreq_in)?),
        (Some(l), None) => Some(butter_highpass_sos(cfg.filter_order, l, sfreq_in)?),
        (None, Some(h)) => Some(butter_lowpass_sos(cfg.filter_order, h, sfreq_in)?),
        _ => None,
    };

    let sfreq_out = cfg.target_sfreq.unwrap_or(sfreq_in);

    // 3. Process every channel independently in parallel (strictly deterministic order)
    let processed_channels: Result<Vec<Vec<f64>>, DspError> = (0..c)
        .into_par_iter()
        .map(|ch| {
            let slice = &data_ct[ch * t..(ch + 1) * t];
            let mut sig: Vec<f64> = slice
                .iter()
                .map(|&v| if v.is_finite() { v as f64 } else { 0.0 })
                .collect();

            if !line_noise.applied_notches_hz.is_empty() {
                sig = apply_notches_zero_phase(
                    &sig,
                    sfreq_in,
                    &line_noise.applied_notches_hz,
                    q_factor,
                )?;
            }

            if let Some(ref sections) = sos {
                sig = sosfiltfilt(sections, &sig)?;
            }

            if (sfreq_out - sfreq_in).abs() > 1e-9 {
                sig = resample_sinc(&sig, sfreq_in, sfreq_out)?;
            }

            Ok(sig)
        })
        .collect();

    let mut channels = processed_channels?;
    let t_out = channels[0].len();

    // 4. Optional Common Average Reference (CAR)
    if cfg.common_average_ref && c > 1 {
        let inv_c = 1.0 / (c as f64);
        for i in 0..t_out {
            let mut mean = 0.0f64;
            for ch in 0..c {
                mean += channels[ch][i];
            }
            mean *= inv_c;
            for ch in 0..c {
                channels[ch][i] -= mean;
            }
        }
    }

    let mut out = Vec::with_capacity(c * t_out);
    for ch in &channels {
        for &v in ch {
            out.push(v as f32);
        }
    }

    Ok(PreprocessedRecording {
        data: out,
        n_channels: c,
        n_times: t_out,
        sfreq: sfreq_out,
        line_noise,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qc::compute_window_qc;
    use std::f64::consts::PI;

    #[test]
    fn test_end_to_end_dsp_removes_60hz_hum_and_resamples() {
        // 5s recording @ 500 Hz with 10 Hz alpha + realistic broadband EEG noise + huge 60 Hz US hum + DC offset
        let c = 4;
        let sfreq_in = 500.0;
        let t_in = 2500;
        let mut raw = vec![0.0f32; c * t_in];
        let mut st: u64 = 0x1234_5678_9abc_def0;
        for ch in 0..c {
            for i in 0..t_in {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bg = (((st >> 33) as f64) / (u32::MAX as f64) - 0.5) * 10.0;
                let sec = (i as f64) / sfreq_in;
                raw[ch * t_in + i] = (150.0
                    + 25.0 * (2.0 * PI * 10.0 * sec + 0.2 * ch as f64).sin()
                    + 40.0 * (2.0 * PI * 60.0 * sec).sin()
                    + bg) as f32;
            }
        }

        let qc_before = compute_window_qc(&raw, c, t_in, sfreq_in);
        assert!(qc_before.line_noise_60hz_ratio > 50.0);

        let cfg = DspConfig {
            filter_order: 4,
            low_cut_hz: Some(0.5),
            high_cut_hz: Some(75.0), // 60 Hz is inside passband, so auto-notch MUST remove it!
            line_noise: LineNoisePolicy::default(),
            target_sfreq: Some(200.0),
            common_average_ref: false,
        };

        let res = preprocess_recording(&raw, c, t_in, sfreq_in, &cfg).unwrap();
        assert_eq!(res.n_times, 1000); // exact 5s @ 200 Hz!
        assert_eq!(res.line_noise.detected_hz, Some(60.0));

        // Verify 60 Hz hum is annihilated while 10 Hz alpha survives cleanly!
        let qc = compute_window_qc(&res.data, c, res.n_times, res.sfreq);
        assert!(qc.line_noise_60hz_ratio < 1.5, "60 Hz still present: {}", qc.line_noise_60hz_ratio);
        assert!((qc.rms_uv - 17.8).abs() < 2.5, "alpha RMS distorted: {}", qc.rms_uv);
    }
}
