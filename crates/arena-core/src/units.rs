use crate::error::CoreError;
use serde::{Deserialize, Serialize};

/// Strictly declared physical unit for EEG voltage recordings.
/// Internal canonical storage in `.eegbin` is ALWAYS Microvolts (`uV`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PhysicalUnit {
    #[serde(rename = "V", alias = "v", alias = "volt", alias = "volts")]
    Volts,
    #[serde(rename = "mV", alias = "mv", alias = "millivolt", alias = "millivolts")]
    Millivolts,
    #[serde(rename = "uV", alias = "uv", alias = "µV", alias = "μV", alias = "microvolt", alias = "microvolts")]
    Microvolts,
    #[serde(rename = "0.1uV", alias = "0.1uv", alias = "tenth_uv", alias = "tenth_microvolt")]
    TenthMicrovolts,
    #[serde(rename = "nV", alias = "nv", alias = "nanovolt", alias = "nanovolts")]
    Nanovolts,
}

impl PhysicalUnit {
    /// Multiplicative factor to convert samples from `self` into canonical microvolts (`uV`).
    #[inline]
    pub const fn to_uv_scale(self) -> f64 {
        match self {
            PhysicalUnit::Volts => 1.0e6,
            PhysicalUnit::Millivolts => 1.0e3,
            PhysicalUnit::Microvolts => 1.0,
            PhysicalUnit::TenthMicrovolts => 0.1,
            PhysicalUnit::Nanovolts => 1.0e-3,
        }
    }

    /// Canonical ASCII symbol.
    #[inline]
    pub const fn symbol(self) -> &'static str {
        match self {
            PhysicalUnit::Volts => "V",
            PhysicalUnit::Millivolts => "mV",
            PhysicalUnit::Microvolts => "uV",
            PhysicalUnit::TenthMicrovolts => "0.1uV",
            PhysicalUnit::Nanovolts => "nV",
        }
    }

    /// Strict parser rejecting empty or ambiguous unit strings.
    /// Note: Uppercase `"NV"` (Jaeger-Toennies EDF "Normalized Voltage / No Value") is explicitly
    /// rejected here so it is never silently misread as SI nanovolts (`nV`).
    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        let s = raw.trim();
        let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        if compact == "NV" {
            return Err(CoreError::UnknownUnit(raw.to_string()));
        }
        match compact.to_ascii_lowercase().as_str() {
            "v" | "volt" | "volts" => Ok(PhysicalUnit::Volts),
            "mv" | "millivolt" | "millivolts" => Ok(PhysicalUnit::Millivolts),
            "uv" | "microvolt" | "microvolts" => Ok(PhysicalUnit::Microvolts),
            "0.1uv" | "0.1microvolt" | "0.1microvolts" | "tenth_uv" => {
                Ok(PhysicalUnit::TenthMicrovolts)
            }
            "nv" | "nanovolt" | "nanovolts" => Ok(PhysicalUnit::Nanovolts),
            _ => {
                // Handle Unicode micro signs U+00B5 (µ) and U+03BC (μ)
                if compact == "µV" || compact == "μV" || compact == "µv" || compact == "μv" {
                    Ok(PhysicalUnit::Microvolts)
                } else if compact == "0.1µV"
                    || compact == "0.1μV"
                    || compact == "0.1µv"
                    || compact == "0.1μv"
                {
                    Ok(PhysicalUnit::TenthMicrovolts)
                } else {
                    Err(CoreError::UnknownUnit(raw.to_string()))
                }
            }
        }
    }
}

/// Plausible scalp EEG amplitude bounds in canonical microvolts (`uV`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct UnitBounds {
    /// Minimum plausible median channel-window RMS in uV (default: 0.5 uV).
    pub min_median_rms_uv: f64,
    /// Maximum plausible median channel-window RMS in uV (default: 500.0 uV).
    pub max_median_rms_uv: f64,
    /// Hard ceiling on 99.9th percentile / max absolute voltage in uV (default: 50,000 uV = 50 mV).
    pub max_p999_abs_uv: f64,
}

impl Default for UnitBounds {
    fn default() -> Self {
        Self {
            min_median_rms_uv: 0.5,
            max_median_rms_uv: 500.0,
            max_p999_abs_uv: 50_000.0,
        }
    }
}

/// Enforcement policy when physical unit sanity checks fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitPolicy {
    /// Hard-fail immediately (default for clean benchmark ingestion).
    StrictFail,
    /// Flag windows/recordings as quarantined instead of erroring.
    Quarantine,
    /// Diagnostic audit only — never mutates signals silently.
    ReportOnly,
}

/// Detailed physical unit audit report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnitAuditReport {
    pub declared_unit: PhysicalUnit,
    pub n_windows: usize,
    pub n_channels: usize,
    pub n_times: usize,
    pub non_finite_count: usize,
    pub median_rms_uv: f64,
    pub p10_rms_uv: f64,
    pub p90_rms_uv: f64,
    pub max_abs_uv: f64,
    pub p999_abs_uv: f64,
    /// Count of `(window, channel)` traces with near-zero std (`< 0.05 uV`, catches flat dead channels!).
    pub n_flat_channel_epochs: usize,
    /// Channel indices that are flat in `>= 90%` of windows (e.g. `figshare_stroke` 100%-flat channel bug).
    pub always_flat_channels: Vec<usize>,
    pub passed: bool,
    pub suggested_correction_factor: Option<f64>,
    pub message: String,
}

/// Per-subject RMS scale spread audit (catches unreferenced BioSemi `.bdf` 8,514x spread & 560x subject mismatches).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubjectRmsSpreadReport {
    pub n_subjects: usize,
    pub min_subject_id: String,
    pub min_subject_rms_uv: f64,
    pub max_subject_id: String,
    pub max_subject_rms_uv: f64,
    pub spread_ratio: f64,
    pub max_allowed_ratio: f64,
    pub out_of_bounds_subjects: Vec<(String, f64)>,
    pub passed: bool,
    pub message: String,
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let q = q.clamp(0.0, 1.0);
    let idx = q * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let w = idx - lo as f64;
        sorted[lo] * (1.0 - w) + sorted[hi] * w
    }
}

/// Audit a flat `[N, C, T]` tensor under its declared `PhysicalUnit` and plausible `UnitBounds`.
///
/// Computes per-(window, channel) demeaned RMS in microvolts after scaling by
/// `declared.to_uv_scale()` and checks against `[min_median_rms_uv, max_median_rms_uv]`.
/// Demeaning removes benign DC offsets (e.g. from raw EDF recordings before high-pass)
/// so genuine AC neural amplitude is measured accurately.
pub fn audit_signal_units(
    data: &[f32],
    n: usize,
    c: usize,
    t: usize,
    declared: PhysicalUnit,
    bounds: &UnitBounds,
) -> Result<UnitAuditReport, CoreError> {
    let expected = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(t))
        .ok_or(CoreError::ShapeMismatch {
            expected: usize::MAX,
            got: data.len(),
        })?;
    if data.len() != expected {
        return Err(CoreError::ShapeMismatch {
            expected,
            got: data.len(),
        });
    }

    let scale = declared.to_uv_scale();
    let mut non_finite_count = 0usize;
    let mut rms_values = Vec::with_capacity(n.saturating_mul(c));
    let mut flat_per_channel = vec![0usize; c];
    let mut n_flat_channel_epochs = 0usize;
    let mut max_abs_uv = 0.0f64;
    // Sample abs values (capped to ~200k evenly strided samples for fast p99.9 estimation)
    let abs_stride = (expected / 200_000).max(1);
    let mut abs_samples = Vec::with_capacity((expected / abs_stride) + 1);

    for w in 0..n {
        for ch in 0..c {
            let base = (w * c + ch) * t;
            let slice = &data[base..base + t];
            let mut sum = 0.0f64;
            let mut valid = 0usize;
            for (k, &val) in slice.iter().enumerate() {
                if !val.is_finite() {
                    non_finite_count += 1;
                    continue;
                }
                let uv = (val as f64) * scale;
                sum += uv;
                valid += 1;
                let a = uv.abs();
                if a > max_abs_uv {
                    max_abs_uv = a;
                }
                if (base + k) % abs_stride == 0 {
                    abs_samples.push(a);
                }
            }
            if valid > 0 {
                let mean = sum / (valid as f64);
                let mut sq = 0.0f64;
                for &val in slice {
                    if val.is_finite() {
                        let d = (val as f64) * scale - mean;
                        sq += d * d;
                    }
                }
                let ch_rms = (sq / (valid as f64)).sqrt();
                if ch_rms < 0.05 {
                    flat_per_channel[ch] += 1;
                    n_flat_channel_epochs += 1;
                }
                rms_values.push(ch_rms);
            }
        }
    }

    let always_flat_channels: Vec<usize> = if n > 0 {
        (0..c)
            .filter(|&ch| (flat_per_channel[ch] as f64) / (n as f64) >= 0.90)
            .collect()
    } else {
        Vec::new()
    };

    rms_values.sort_by(|a, b| a.total_cmp(b));
    abs_samples.sort_by(|a, b| a.total_cmp(b));

    let median_rms_uv = percentile_sorted(&rms_values, 0.50);
    let p10_rms_uv = percentile_sorted(&rms_values, 0.10);
    let p90_rms_uv = percentile_sorted(&rms_values, 0.90);
    let p999_abs_uv = percentile_sorted(&abs_samples, 0.999);

    let rms_ok = median_rms_uv >= bounds.min_median_rms_uv
        && median_rms_uv <= bounds.max_median_rms_uv;
    let abs_ok = p999_abs_uv <= bounds.max_p999_abs_uv;
    let flat_ok = always_flat_channels.is_empty();
    let passed = non_finite_count == 0 && rms_ok && abs_ok && flat_ok;

    // If out of bounds, test standard metric decade multipliers for diagnostic hint
    let suggested_correction_factor = if !rms_ok && median_rms_uv > 0.0 {
        const CANDIDATES: [f64; 8] = [1e-6, 1e-4, 1e-3, 1e-2, 1e2, 1e3, 1e4, 1e6];
        let mut best: Option<(f64, f64)> = None;
        for &cand in &CANDIDATES {
            let rescaled = median_rms_uv * cand;
            if (2.0..=150.0).contains(&rescaled) {
                // Prefer closest to typical 25 uV scalp EEG RMS in log space
                let dist = (rescaled / 25.0).ln().abs();
                if best.map_or(true, |(_, d)| dist < d) {
                    best = Some((cand, dist));
                }
            }
        }
        best.map(|(f, _)| f)
    } else {
        None
    };

    let message = if passed {
        format!(
            "PASS: median RMS = {:.2} uV (P10={:.2}, P90={:.2}, P99.9 |x|={:.2} uV, flat_ch={})",
            median_rms_uv, p10_rms_uv, p90_rms_uv, p999_abs_uv, always_flat_channels.len()
        )
    } else if non_finite_count > 0 {
        format!("FAIL: {} non-finite (NaN/Inf) samples detected", non_finite_count)
    } else if !flat_ok && rms_ok && abs_ok {
        format!(
            "FAIL: always-flat zero-variance channels detected at indices {:?} ({} flat channel-epochs)",
            always_flat_channels, n_flat_channel_epochs
        )
    } else {
        let hint = match suggested_correction_factor {
            Some(f) => format!(
                " — likely unit mismatch; multiplying by {:.0e} yields {:.2} uV",
                f,
                median_rms_uv * f
            ),
            None => String::new(),
        };
        format!(
            "FAIL: median RMS = {:.4e} uV outside [{:.2}, {:.2}] uV (P99.9 |x| = {:.4e} uV){}",
            median_rms_uv, bounds.min_median_rms_uv, bounds.max_median_rms_uv, p999_abs_uv, hint
        )
    };

    Ok(UnitAuditReport {
        declared_unit: declared,
        n_windows: n,
        n_channels: c,
        n_times: t,
        non_finite_count,
        median_rms_uv,
        p10_rms_uv,
        p90_rms_uv,
        max_abs_uv,
        p999_abs_uv,
        n_flat_channel_epochs,
        always_flat_channels,
        passed,
        suggested_correction_factor,
        message,
    })
}

/// Audit inter-subject median RMS scale spread (catches unreferenced BioSemi `.bdf` 8,514x spreads
/// or mixed-unit subjects where `max_subject_rms / min_subject_rms > max_allowed_ratio`).
pub fn audit_subject_rms_spread(
    data: &[f32],
    subject_ids: &[String],
    c: usize,
    t: usize,
    declared: PhysicalUnit,
    bounds: &UnitBounds,
    max_allowed_ratio: f64,
) -> Result<SubjectRmsSpreadReport, CoreError> {
    use std::collections::BTreeMap;
    let n = subject_ids.len();
    let expected = n * c * t;
    if data.len() != expected {
        return Err(CoreError::ShapeMismatch {
            expected,
            got: data.len(),
        });
    }
    let scale = declared.to_uv_scale();
    let mut per_sub: BTreeMap<&str, Vec<f64>> = BTreeMap::new();

    for w in 0..n {
        let sub = subject_ids[w].as_str();
        let entry = per_sub.entry(sub).or_default();
        for ch in 0..c {
            let base = (w * c + ch) * t;
            let slice = &data[base..base + t];
            let mut sum = 0.0f64;
            let mut valid = 0usize;
            for &val in slice {
                if val.is_finite() {
                    sum += (val as f64) * scale;
                    valid += 1;
                }
            }
            if valid > 0 {
                let mean = sum / (valid as f64);
                let mut sq = 0.0f64;
                for &val in slice {
                    if val.is_finite() {
                        let d = (val as f64) * scale - mean;
                        sq += d * d;
                    }
                }
                entry.push((sq / (valid as f64)).sqrt());
            }
        }
    }

    let mut min_sub = (String::new(), f64::INFINITY);
    let mut max_sub = (String::new(), 0.0f64);
    let mut out_of_bounds_subjects = Vec::new();

    for (sub, mut vals) in per_sub {
        vals.sort_by(|a, b| a.total_cmp(b));
        let med = percentile_sorted(&vals, 0.50);
        if med < min_sub.1 {
            min_sub = (sub.to_string(), med);
        }
        if med > max_sub.1 {
            max_sub = (sub.to_string(), med);
        }
        if med < bounds.min_median_rms_uv || med > bounds.max_median_rms_uv {
            out_of_bounds_subjects.push((sub.to_string(), med));
        }
    }

    let n_subjects = if min_sub.0.is_empty() { 0 } else { 1 };
    let spread_ratio = if min_sub.1 > 1e-12 && max_sub.1.is_finite() {
        max_sub.1 / min_sub.1
    } else if max_sub.1 > 0.0 {
        f64::INFINITY
    } else {
        1.0
    };
    let n_unique = subject_ids
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let passed = n_subjects > 0
        && spread_ratio <= max_allowed_ratio
        && out_of_bounds_subjects.is_empty();
    let message = if passed {
        format!(
            "PASS: inter-subject RMS spread = {:.2}x (min {} = {:.2} uV, max {} = {:.2} uV <= {:.0}x)",
            spread_ratio, min_sub.0, min_sub.1, max_sub.0, max_sub.1, max_allowed_ratio
        )
    } else {
        format!(
            "FAIL: inter-subject RMS spread = {:.1}x (min {} = {:.3} uV, max {} = {:.3} uV; {} subjects outside [{:.1}, {:.1}] uV)",
            spread_ratio,
            min_sub.0,
            min_sub.1,
            max_sub.0,
            max_sub.1,
            out_of_bounds_subjects.len(),
            bounds.min_median_rms_uv,
            bounds.max_median_rms_uv
        )
    };

    Ok(SubjectRmsSpreadReport {
        n_subjects: n_unique,
        min_subject_id: min_sub.0,
        min_subject_rms_uv: if min_sub.1.is_finite() { min_sub.1 } else { 0.0 },
        max_subject_id: max_sub.0,
        max_subject_rms_uv: max_sub.1,
        spread_ratio,
        max_allowed_ratio,
        out_of_bounds_subjects,
        passed,
        message,
    })
}

/// Convert a flat `[N, C, T]` buffer in-place from `declared` physical units to canonical `uV`,
/// enforcing `UnitPolicy` against `UnitBounds`.
pub fn convert_to_uv_checked(
    data: &mut [f32],
    n: usize,
    c: usize,
    t: usize,
    declared: PhysicalUnit,
    bounds: &UnitBounds,
    policy: UnitPolicy,
) -> Result<UnitAuditReport, CoreError> {
    let report = audit_signal_units(data, n, c, t, declared, bounds)?;

    if policy == UnitPolicy::StrictFail {
        if report.non_finite_count > 0 {
            return Err(CoreError::NonFiniteSignal {
                count: report.non_finite_count,
            });
        }
        if !report.passed {
            let suggestion = match report.suggested_correction_factor {
                Some(f) => format!("; suggested scale correction: {:.0e}", f),
                None => String::new(),
            };
            return Err(CoreError::UnitSanityViolation {
                median_rms_uv: report.median_rms_uv,
                min_uv: bounds.min_median_rms_uv,
                max_uv: bounds.max_median_rms_uv,
                max_abs_uv: report.max_abs_uv,
                suggestion,
            });
        }
    }

    let scale = declared.to_uv_scale();
    if (scale - 1.0).abs() > 0.0 {
        for v in data.iter_mut() {
            *v = ((*v as f64) * scale) as f32;
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_eeg(n: usize, c: usize, t: usize, amp: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; n * c * t];
        for i in 0..out.len() {
            let phase = (i as f32) * 0.13;
            out[i] = amp * phase.sin();
        }
        out
    }

    #[test]
    fn test_unit_parsing() {
        assert_eq!(PhysicalUnit::parse("V").unwrap(), PhysicalUnit::Volts);
        assert_eq!(PhysicalUnit::parse("mV").unwrap(), PhysicalUnit::Millivolts);
        assert_eq!(PhysicalUnit::parse("uV").unwrap(), PhysicalUnit::Microvolts);
        assert_eq!(PhysicalUnit::parse("µV").unwrap(), PhysicalUnit::Microvolts);
        assert_eq!(PhysicalUnit::parse("μV").unwrap(), PhysicalUnit::Microvolts);
        assert_eq!(PhysicalUnit::parse("0.1uV").unwrap(), PhysicalUnit::TenthMicrovolts);
        assert_eq!(PhysicalUnit::parse("0.1 µV").unwrap(), PhysicalUnit::TenthMicrovolts);
        assert_eq!(PhysicalUnit::parse("nV").unwrap(), PhysicalUnit::Nanovolts);
        assert!((PhysicalUnit::TenthMicrovolts.to_uv_scale() - 0.1).abs() < 1e-12);
        assert!((PhysicalUnit::Nanovolts.to_uv_scale() - 1e-3).abs() < 1e-12);
        assert!(PhysicalUnit::parse("arbitrary").is_err());
    }

    #[test]
    fn test_volts_to_uv_passes() {
        // 30 uV peak => ~21.2 uV RMS, stored in Volts (30e-6)
        let mut x = synthetic_eeg(4, 8, 200, 30e-6);
        let rep = convert_to_uv_checked(
            &mut x,
            4,
            8,
            200,
            PhysicalUnit::Volts,
            &UnitBounds::default(),
            UnitPolicy::StrictFail,
        )
        .unwrap();
        assert!(rep.passed);
        assert!((rep.median_rms_uv - 21.21).abs() < 0.5);
        // Converted in-place to uV
        assert!((x[1] - 30.0 * (0.13f32).sin()).abs() < 1e-4);
    }

    #[test]
    fn test_catches_1e6_explosion() {
        // Classic EEG-Arena double-1e6 bug: 3.94e+6 uV!
        let mut x = synthetic_eeg(4, 8, 200, 5.57e6);
        let err = convert_to_uv_checked(
            &mut x,
            4,
            8,
            200,
            PhysicalUnit::Microvolts,
            &UnitBounds::default(),
            UnitPolicy::StrictFail,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Unit") || msg.contains("plausible bounds"), "got: {msg}");
        let audit = audit_signal_units(&x, 4, 8, 200, PhysicalUnit::Microvolts, &UnitBounds::default()).unwrap();
        assert!(!audit.passed);
        assert_eq!(audit.suggested_correction_factor, Some(1e-6));
    }

    #[test]
    fn test_catches_unconverted_volts_declared_as_uv() {
        // Data is in Volts (~25e-6) but mislabeled as uV!
        let x = synthetic_eeg(4, 8, 200, 35e-6);
        let audit = audit_signal_units(&x, 4, 8, 200, PhysicalUnit::Microvolts, &UnitBounds::default()).unwrap();
        assert!(!audit.passed);
        assert_eq!(audit.suggested_correction_factor, Some(1e6));
    }

    #[test]
    fn test_catches_flat_channel_and_inter_subject_rms_spread() {
        // 1. Always-flat channel (like figshare_stroke 2000/2000 epochs dead ch 2!)
        let mut x = synthetic_eeg(6, 4, 200, 30.0);
        for w in 0..6 {
            for s in 0..200 {
                x[(w * 4 + 2) * 200 + s] = 0.0;
            }
        }
        let rep = audit_signal_units(&x, 6, 4, 200, PhysicalUnit::Microvolts, &UnitBounds::default()).unwrap();
        assert!(!rep.passed);
        assert_eq!(rep.always_flat_channels, vec![2]);
        assert_eq!(rep.n_flat_channel_epochs, 6);

        // 2. Inter-subject RMS spread > 100x (like other_migrainedb unreferenced BioSemi 8,514x!)
        let mut x2 = synthetic_eeg(4, 2, 200, 20.0);
        // Scale subject 1 (windows 2,3) up by 500x (10,000 uV)
        for v in &mut x2[2 * 2 * 200..] {
            *v *= 500.0;
        }
        let subs = vec!["S0".into(), "S0".into(), "S1".into(), "S1".into()];
        let spread = audit_subject_rms_spread(
            &x2,
            &subs,
            2,
            200,
            PhysicalUnit::Microvolts,
            &UnitBounds::default(),
            100.0,
        )
        .unwrap();
        assert!(!spread.passed);
        assert!(spread.spread_ratio > 400.0, "spread={}", spread.spread_ratio);
    }
}
