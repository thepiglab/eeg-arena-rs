use crate::fft::welch_psd_real;
use crate::notch::narrowband_line_ratio;
use arena_core::{
    WindowQc, QC_FLAG_CLIPPING, QC_FLAG_FLATLINE, QC_FLAG_HIGH_EMG, QC_FLAG_HIGH_LINE_NOISE,
    QC_FLAG_NONE, QC_FLAG_NON_FINITE, QC_FLAG_UNIT_OUT_OF_RANGE,
};

/// Compute per-window EEG quality telemetry for a `[C, T]` window in canonical `uV`.
pub fn compute_window_qc(window_ct: &[f32], c: usize, t: usize, sfreq: f64) -> WindowQc {
    if c == 0 || t == 0 || window_ct.len() < c * t {
        return WindowQc::default();
    }

    let mut non_finite_count = 0u32;
    let mut max_abs_uv = 0.0f64;
    let mut flat_channels = 0usize;
    let mut clipped_samples = 0usize;
    let mut total_finite_samples = 0usize;
    let mut ch_rms = Vec::with_capacity(c);

    let mut avg_psd: Vec<f64> = Vec::new();
    let mut freqs: Vec<f64> = Vec::new();
    let mut x64 = vec![0.0f64; t];

    for ch in 0..c {
        let slice = &window_ct[ch * t..(ch + 1) * t];
        let mut sum = 0.0f64;
        let mut valid = 0usize;
        let mut zero_diffs = 0usize;
        let mut ch_max = 0.0f64;

        for (i, &val) in slice.iter().enumerate() {
            if !val.is_finite() {
                non_finite_count = non_finite_count.saturating_add(1);
                x64[i] = 0.0;
                continue;
            }
            let v = val as f64;
            x64[i] = v;
            sum += v;
            valid += 1;
            total_finite_samples += 1;
            let a = v.abs();
            if a > max_abs_uv {
                max_abs_uv = a;
            }
            if a > ch_max {
                ch_max = a;
            }
            if a > 500.0 {
                clipped_samples += 1;
            }
            if i > 0 && slice[i - 1].is_finite() && (v - slice[i - 1] as f64).abs() < 1e-7 {
                zero_diffs += 1;
            }
        }

        let rms = if valid > 0 {
            let mean = sum / (valid as f64);
            let mut sq = 0.0f64;
            for &val in slice {
                if val.is_finite() {
                    let d = (val as f64) - mean;
                    sq += d * d;
                }
            }
            (sq / (valid as f64)).sqrt()
        } else {
            0.0
        };
        ch_rms.push(rms);

        let zero_diff_frac = if t > 1 {
            (zero_diffs as f64) / ((t - 1) as f64)
        } else {
            1.0
        };
        // Flatline: near-zero std (< 0.05 uV) OR >50% identical consecutive samples
        if rms < 0.05 || zero_diff_frac > 0.50 {
            flat_channels += 1;
        }
        // Rail clipping: repeated consecutive extreme plateau (>= 5% samples near channel max > 100 uV)
        if ch_max > 100.0 && valid > 10 {
            let near_rail = slice
                .iter()
                .filter(|v| v.is_finite() && ((v.abs() as f64) >= 0.999 * ch_max))
                .count();
            if near_rail >= (valid / 20).max(4) {
                clipped_samples = clipped_samples.saturating_add(near_rail);
            }
        }

        if t >= 16 && sfreq > 0.0 {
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
    }

    if !avg_psd.is_empty() {
        let inv_c = 1.0 / (c as f64);
        for a in avg_psd.iter_mut() {
            *a *= inv_c;
        }
    }

    ch_rms.sort_by(|a, b| a.total_cmp(b));
    let median_rms = if ch_rms.is_empty() {
        0.0
    } else if ch_rms.len() % 2 == 1 {
        ch_rms[ch_rms.len() / 2]
    } else {
        0.5 * (ch_rms[ch_rms.len() / 2 - 1] + ch_rms[ch_rms.len() / 2])
    };

    let flatline_fraction = (flat_channels as f64) / (c as f64);
    let clipping_fraction = if total_finite_samples > 0 {
        ((clipped_samples.min(total_finite_samples)) as f64) / (total_finite_samples as f64)
    } else {
        0.0
    };

    let line_50 = narrowband_line_ratio(&freqs, &avg_psd, 50.0, sfreq);
    let line_60 = narrowband_line_ratio(&freqs, &avg_psd, 60.0, sfreq);

    // High-frequency EMG ratio: power in [30..45] Hz / total [1..45] Hz
    let mut p_emg = 0.0f64;
    let mut p_tot = 0.0f64;
    // 1/f aperiodic slope: OLS of log10(PSD) vs log10(freq) over [2..40] Hz (excluding 48-52 & 58-62)
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    let mut n_fit = 0usize;

    for (&f, &p) in freqs.iter().zip(avg_psd.iter()) {
        if (1.0..=45.0).contains(&f) {
            p_tot += p;
            if f >= 30.0 {
                p_emg += p;
            }
        }
        let in_line = (48.0..=52.0).contains(&f) || (58.0..=62.0).contains(&f);
        if (2.0..=40.0).contains(&f) && !in_line && p > 1e-30 {
            let lx = f.log10();
            let ly = p.log10();
            sx += lx;
            sy += ly;
            sxx += lx * lx;
            sxy += lx * ly;
            n_fit += 1;
        }
    }

    let emg_ratio = if p_tot > 1e-30 { p_emg / p_tot } else { 0.0 };
    let aperiodic_slope = if n_fit >= 3 {
        let nf = n_fit as f64;
        let denom = nf * sxx - sx * sx;
        if denom.abs() > 1e-15 {
            // Positive exponent convention: PSD ~ f^(-chi) -> chi = -slope
            -((nf * sxy - sx * sy) / denom)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut flags = QC_FLAG_NONE;
    if non_finite_count > 0 {
        flags |= QC_FLAG_NON_FINITE;
    }
    if flatline_fraction >= 0.25 {
        flags |= QC_FLAG_FLATLINE;
    }
    if clipping_fraction >= 0.05 {
        flags |= QC_FLAG_CLIPPING;
    }
    if !(0.5..=500.0).contains(&median_rms) {
        flags |= QC_FLAG_UNIT_OUT_OF_RANGE;
    }
    if line_50 > 10.0 || line_60 > 10.0 {
        flags |= QC_FLAG_HIGH_LINE_NOISE;
    }
    if emg_ratio > 0.45 {
        flags |= QC_FLAG_HIGH_EMG;
    }

    WindowQc {
        rms_uv: median_rms as f32,
        max_abs_uv: max_abs_uv as f32,
        flatline_fraction: flatline_fraction as f32,
        clipping_fraction: clipping_fraction as f32,
        line_noise_50hz_ratio: line_50 as f32,
        line_noise_60hz_ratio: line_60 as f32,
        emg_high_freq_ratio: emg_ratio as f32,
        aperiodic_slope: aperiodic_slope as f32,
        non_finite_count,
        flags,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_qc_detects_flatline_clipping_and_clean() {
        let sfreq = 200.0;
        let c = 4;
        let t = 800;
        // Clean pink-ish alpha EEG ~20 uV RMS
        let mut clean = vec![0.0f32; c * t];
        for ch in 0..c {
            for i in 0..t {
                let sec = (i as f64) / sfreq;
                clean[ch * t + i] = (20.0 * (2.0 * PI * 10.0 * sec + ch as f64).sin()
                    + 15.0 * (2.0 * PI * 3.0 * sec).cos()
                    + 4.0 * (2.0 * PI * 22.0 * sec).sin()) as f32;
            }
        }
        let qc = compute_window_qc(&clean, c, t, sfreq);
        assert!(qc.is_clean(), "clean window flagged: {:?}", qc);
        assert!(qc.rms_uv > 10.0 && qc.rms_uv < 30.0);
        assert!(qc.aperiodic_slope > 0.5, "1/f slope should be positive: {}", qc.aperiodic_slope);

        // Flatline window
        let flat = vec![0.0f32; c * t];
        let qc_flat = compute_window_qc(&flat, c, t, sfreq);
        assert!(!qc_flat.is_clean());
        assert_ne!(qc_flat.flags & QC_FLAG_FLATLINE, 0);
        assert!((qc_flat.flatline_fraction - 1.0).abs() < 1e-6);

        // Clipped window
        let clipped = vec![1200.0f32; c * t];
        let qc_clip = compute_window_qc(&clipped, c, t, sfreq);
        assert_ne!(qc_clip.flags & QC_FLAG_CLIPPING, 0);
    }
}
