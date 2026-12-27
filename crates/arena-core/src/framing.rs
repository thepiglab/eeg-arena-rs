use crate::error::CoreError;
use serde::{Deserialize, Serialize};

/// Exact window specification. `T` is ALWAYS `round(sfreq * window_sec)`,
/// NEVER MNE's off-by-one `round(sfreq * window_sec) + 1`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WindowSpec {
    pub sfreq: f64,
    pub window_sec: f64,
    pub step_sec: Option<f64>,
}

impl WindowSpec {
    pub fn new(sfreq: f64, window_sec: f64, step_sec: Option<f64>) -> Result<Self, CoreError> {
        exact_window_samples(sfreq, window_sec)?;
        if let Some(step) = step_sec {
            if !step.is_finite() || step <= 0.0 {
                return Err(CoreError::InvalidFraming {
                    sfreq,
                    window_sec,
                    reason: format!("step_sec must be positive finite, got {}", step),
                });
            }
        }
        Ok(Self {
            sfreq,
            window_sec,
            step_sec,
        })
    }

    pub fn n_times(&self) -> Result<usize, CoreError> {
        exact_window_samples(self.sfreq, self.window_sec)
    }

    pub fn step_samples(&self) -> Result<usize, CoreError> {
        match self.step_sec {
            Some(step) => exact_window_samples(self.sfreq, step),
            None => self.n_times(),
        }
    }
}

/// Compute exact window length `T = round(sfreq * window_sec)` with strict sanity validation.
pub fn exact_window_samples(sfreq: f64, window_sec: f64) -> Result<usize, CoreError> {
    if !sfreq.is_finite() || sfreq <= 0.0 {
        return Err(CoreError::InvalidFraming {
            sfreq,
            window_sec,
            reason: "sfreq must be positive finite".into(),
        });
    }
    if !window_sec.is_finite() || window_sec <= 0.0 {
        return Err(CoreError::InvalidFraming {
            sfreq,
            window_sec,
            reason: "window_sec must be positive finite".into(),
        });
    }
    let exact = sfreq * window_sec;
    let rounded = exact.round();
    if rounded < 1.0 {
        return Err(CoreError::InvalidFraming {
            sfreq,
            window_sec,
            reason: "window contains fewer than 1 sample".into(),
        });
    }
    if (exact - rounded).abs() > 1e-2 {
        return Err(CoreError::InvalidFraming {
            sfreq,
            window_sec,
            reason: format!(
                "sfreq * window_sec = {:.6} is not close to an integer sample count",
                exact
            ),
        });
    }
    Ok(rounded as usize)
}

/// Diagnostic result for MNE's off-by-one `T = round(sfreq * sec) + 1` bug.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OffByOneDiagnosis {
    pub observed_t: usize,
    pub expected_exact_t: usize,
    pub implied_sec: f64,
    pub trailing_zero_fraction: f64,
    pub is_mne_plus_one_bug: bool,
}

/// Detect whether `observed_t` matches `round(sfreq * k) + 1` (e.g. `201, 401, 801, 1001, 2001`
/// at `sfreq = 200 Hz`, or `251, 501, 1001` at `sfreq = 250 Hz`), and inspect the trailing sample
/// across `[N, C, T]` for zero-padding.
pub fn diagnose_mne_off_by_one(
    data: Option<&[f32]>,
    n: usize,
    c: usize,
    observed_t: usize,
    sfreq: f64,
) -> Option<OffByOneDiagnosis> {
    if observed_t < 2 || !sfreq.is_finite() || sfreq <= 0.0 {
        return None;
    }
    let exact_t = observed_t - 1;
    // Check if (observed_t - 1) / sfreq is a clean multiple of 0.25s (e.g. 0.5s, 1s, 2s, 4s, 5s, 10s, 30s)
    let implied_sec = (exact_t as f64) / sfreq;
    let quarter_sec = implied_sec * 4.0;
    let is_clean_duration = (quarter_sec - quarter_sec.round()).abs() < 1e-3 && implied_sec >= 0.25;

    // Also check that observed_t / sfreq itself is NOT a clean multiple of 0.25s
    let obs_quarter = ((observed_t as f64) / sfreq) * 4.0;
    let obs_is_clean = (obs_quarter - obs_quarter.round()).abs() < 1e-3;

    if !is_clean_duration || obs_is_clean {
        return None;
    }

    let mut trailing_zero_fraction = 0.0;
    if let Some(buf) = data {
        let total_traces = n * c;
        if total_traces > 0 && buf.len() == total_traces * observed_t {
            let mut zeros = 0usize;
            for tr in 0..total_traces {
                if buf[tr * observed_t + (observed_t - 1)].abs() < 1e-12 {
                    zeros += 1;
                }
            }
            trailing_zero_fraction = (zeros as f64) / (total_traces as f64);
        }
    }

    Some(OffByOneDiagnosis {
        observed_t,
        expected_exact_t: exact_t,
        implied_sec,
        trailing_zero_fraction,
        is_mne_plus_one_bug: true,
    })
}

/// Enforce exact window length `t_expected` on a flat `[N, C, T_in]` tensor.
/// If `allow_strip_mne_plus_one` is true and `t_in == t_expected + 1`, strips the trailing sample
/// cleanly from every channel trace; otherwise hard-fails on any length mismatch.
pub fn enforce_exact_frame(
    data: &[f32],
    n: usize,
    c: usize,
    t_in: usize,
    t_expected: usize,
    allow_strip_mne_plus_one: bool,
) -> Result<Vec<f32>, CoreError> {
    let expected_len = n * c * t_in;
    if data.len() != expected_len {
        return Err(CoreError::ShapeMismatch {
            expected: expected_len,
            got: data.len(),
        });
    }
    if t_in == t_expected {
        return Ok(data.to_vec());
    }
    if allow_strip_mne_plus_one && t_in == t_expected + 1 {
        let mut out = Vec::with_capacity(n * c * t_expected);
        for tr in 0..(n * c) {
            let base = tr * t_in;
            out.extend_from_slice(&data[base..base + t_expected]);
        }
        return Ok(out);
    }
    let hint = if t_in == t_expected + 1 {
        " (looks like MNE off-by-one `tmax` inclusive sample; pass clean/strip mode to drop the trailing sample)"
            .to_string()
    } else {
        String::new()
    };
    Err(CoreError::WindowLengthMismatch {
        got: t_in,
        expected: t_expected,
        hint,
    })
}

/// Audit result detecting consecutive sliding-window sample overlap (e.g., 50% overlap in
/// `physionet_eegmat`, `zenodo_kul`, `zenodo_dtu`, `other_migrainedb:resting` that leaks massively
/// under random within-subject shuffling).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlidingOverlapReport {
    pub n_pairs_checked: usize,
    pub n_overlapping_pairs: usize,
    pub overlap_pair_fraction: f64,
    pub detected_overlap_pct: Option<f64>,
    pub warning: Option<String>,
}

/// Inspect consecutive windows `[N, C, T]` for exact tail-to-head sample overlap
/// (checks 50%, 75%, and 25% overlap across adjacent windows belonging to the same recording).
pub fn detect_sliding_window_overlap(
    data: &[f32],
    recording_ids: &[String],
    c: usize,
    t: usize,
) -> SlidingOverlapReport {
    let n = recording_ids.len();
    if n < 2 || c == 0 || t < 8 || data.len() != n * c * t {
        return SlidingOverlapReport {
            n_pairs_checked: 0,
            n_overlapping_pairs: 0,
            overlap_pair_fraction: 0.0,
            detected_overlap_pct: None,
            warning: None,
        };
    }

    // Candidate overlap lengths: 50%, 75%, 25% of T
    let candidates: [(usize, f64); 3] = [
        (t / 2, 50.0),
        ((3 * t) / 4, 75.0),
        (t / 4, 25.0),
    ];

    let mut pairs_checked = 0usize;
    let mut overlap_counts = [0usize; 3];
    let mut any_overlap = 0usize;
    let check_chs = c.min(4); // fast representative check across first up to 4 channels

    for i in 0..(n - 1) {
        if recording_ids[i] != recording_ids[i + 1] {
            continue;
        }
        pairs_checked += 1;
        let w0 = &data[i * c * t..(i + 1) * c * t];
        let w1 = &data[(i + 1) * c * t..(i + 2) * c * t];

        let mut matched_any = false;
        for (ci, &(ov_len, _)) in candidates.iter().enumerate() {
            if ov_len < 4 || ov_len >= t {
                continue;
            }
            let tail_start = t - ov_len;
            let mut max_diff = 0.0f32;
            let mut max_amp = 0.0f32;
            // Sample up to 64 evenly strided points inside the overlap region
            let stride = (ov_len / 64).max(1);
            for ch in 0..check_chs {
                let row0 = &w0[ch * t..(ch + 1) * t];
                let row1 = &w1[ch * t..(ch + 1) * t];
                let mut k = 0usize;
                while k < ov_len {
                    let a = row0[tail_start + k];
                    let b = row1[k];
                    max_amp = max_amp.max(a.abs()).max(b.abs());
                    max_diff = max_diff.max((a - b).abs());
                    k += stride;
                }
            }
            // Non-trivial signal with near-exact tail==head overlap
            if max_amp > 1e-6 && max_diff <= 1e-4 * max_amp.max(1.0) {
                overlap_counts[ci] += 1;
                matched_any = true;
                break;
            }
        }
        if matched_any {
            any_overlap += 1;
        }
    }

    let frac = if pairs_checked > 0 {
        (any_overlap as f64) / (pairs_checked as f64)
    } else {
        0.0
    };
    let detected_overlap_pct = if any_overlap > 0 {
        let best_ci = (0..3).max_by_key(|&ci| overlap_counts[ci]).unwrap();
        Some(candidates[best_ci].1)
    } else {
        None
    };

    let warning = if frac >= 0.05 {
        Some(format!(
            "SLIDING-WINDOW OVERLAP DETECTED: {}/{} ({:.1}%) consecutive pairs share {:.0}% tail-to-head samples — random WS shuffling WILL LEAK; use recording-blocked WS with guard gap!",
            any_overlap,
            pairs_checked,
            frac * 100.0,
            detected_overlap_pct.unwrap_or(50.0)
        ))
    } else {
        None
    };

    SlidingOverlapReport {
        n_pairs_checked: pairs_checked,
        n_overlapping_pairs: any_overlap,
        overlap_pair_fraction: frac,
        detected_overlap_pct,
        warning,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_framing_no_plus_one() {
        assert_eq!(exact_window_samples(200.0, 4.0).unwrap(), 800);
        assert_eq!(exact_window_samples(200.0, 10.0).unwrap(), 2000);
        assert_eq!(exact_window_samples(250.0, 4.0).unwrap(), 1000);
        assert_eq!(exact_window_samples(128.0, 2.5).unwrap(), 320);
    }

    #[test]
    fn test_detects_and_strips_mne_plus_one() {
        // 2 windows x 2 ch x 801 samples (MNE 4.0s @ 200Hz bug with trailing zero)
        let mut buf = vec![1.5f32; 2 * 2 * 801];
        for tr in 0..4 {
            buf[tr * 801 + 800] = 0.0;
        }
        let diag = diagnose_mne_off_by_one(Some(&buf), 2, 2, 801, 200.0).unwrap();
        assert!(diag.is_mne_plus_one_bug);
        assert_eq!(diag.expected_exact_t, 800);
        assert!((diag.trailing_zero_fraction - 1.0).abs() < 1e-12);

        // Strict fails when allow_strip_mne_plus_one = false
        assert!(enforce_exact_frame(&buf, 2, 2, 801, 800, false).is_err());

        // Clean strips exact trailing sample
        let clean = enforce_exact_frame(&buf, 2, 2, 801, 800, true).unwrap();
        assert_eq!(clean.len(), 2 * 2 * 800);
        assert!(clean.iter().all(|&v| (v - 1.5).abs() < 1e-6));
    }

    #[test]
    fn test_detects_50pct_sliding_window_overlap() {
        // Synthesize continuous recording sliced into 4 windows with 50% overlap (T=200, step=100)
        let c = 2;
        let t = 200;
        let total = 500;
        let cont: Vec<f32> = (0..(c * total))
            .map(|i| 25.0 * ((i as f32) * 0.11).sin() + 10.0 * ((i as f32) * 0.03).cos())
            .collect();
        let mut wins = Vec::with_capacity(4 * c * t);
        for w in 0..4 {
            let start = w * 100;
            for ch in 0..c {
                wins.extend_from_slice(&cont[ch * total + start..ch * total + start + t]);
            }
        }
        let recs = vec!["recA".to_string(); 4];
        let rep = detect_sliding_window_overlap(&wins, &recs, c, t);
        assert_eq!(rep.n_overlapping_pairs, 3);
        assert_eq!(rep.detected_overlap_pct, Some(50.0));
        assert!(rep.warning.is_some());
    }
}
