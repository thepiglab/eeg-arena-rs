use serde::{Deserialize, Serialize};

/// Bitmask flags for per-window EEG quality control.
pub const QC_FLAG_NONE: u32 = 0;
pub const QC_FLAG_NON_FINITE: u32 = 1 << 0;
pub const QC_FLAG_FLATLINE: u32 = 1 << 1;
pub const QC_FLAG_CLIPPING: u32 = 1 << 2;
pub const QC_FLAG_UNIT_OUT_OF_RANGE: u32 = 1 << 3;
pub const QC_FLAG_HIGH_LINE_NOISE: u32 = 1 << 4;
pub const QC_FLAG_HIGH_EMG: u32 = 1 << 5;

/// Per-window EEG quality telemetry stored alongside `.eegbin` metadata.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct WindowQc {
    /// Median demeaned RMS across channels in canonical microvolts (`uV`).
    pub rms_uv: f32,
    /// Maximum absolute amplitude across all channels/samples in `uV`.
    pub max_abs_uv: f32,
    /// Fraction of channels exhibiting flatline behavior (std < 0.05 uV or >50% zero-diff).
    pub flatline_fraction: f32,
    /// Fraction of samples exhibiting rail clipping / extreme artifacts (`|x| > 500 uV` or repeated rail peaks).
    pub clipping_fraction: f32,
    /// Ratio of narrowband `50 ± 1 Hz` power to flanking `[45..48, 52..55] Hz` continuum (0 if above Nyquist).
    pub line_noise_50hz_ratio: f32,
    /// Ratio of narrowband `60 ± 1 Hz` power to flanking `[55..58, 62..65] Hz` continuum (0 if above Nyquist).
    pub line_noise_60hz_ratio: f32,
    /// High-frequency EMG ratio: power in `[30..45] Hz` divided by total `[1..45] Hz` power.
    pub emg_high_freq_ratio: f32,
    /// Estimated `1/f` aperiodic spectral exponent (negative OLS slope of `log10(PSD)` vs `log10(f)` on `[2..40] Hz`).
    pub aperiodic_slope: f32,
    /// Count of NaN / Inf samples in this window.
    pub non_finite_count: u32,
    /// Bitmask of `QC_FLAG_*` warnings/failures.
    pub flags: u32,
}

impl WindowQc {
    #[inline]
    pub fn is_clean(&self) -> bool {
        (self.flags & (QC_FLAG_NON_FINITE | QC_FLAG_FLATLINE | QC_FLAG_CLIPPING | QC_FLAG_UNIT_OUT_OF_RANGE)) == 0
    }
}

/// Aggregated dataset-level QC summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetQcSummary {
    pub n_windows: usize,
    pub n_clean_windows: usize,
    pub n_flatline_flagged: usize,
    pub n_clipping_flagged: usize,
    pub n_non_finite_flagged: usize,
    pub n_unit_flagged: usize,
    pub n_line_noise_flagged: usize,
    pub n_emg_flagged: usize,
    pub median_rms_uv: f64,
    pub median_line_50hz_ratio: f64,
    pub median_line_60hz_ratio: f64,
    pub median_emg_ratio: f64,
    pub median_aperiodic_slope: f64,
}

pub fn summarize_qc(qcs: &[WindowQc]) -> DatasetQcSummary {
    if qcs.is_empty() {
        return DatasetQcSummary::default();
    }
    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        let m = v.len();
        if m % 2 == 1 {
            v[m / 2]
        } else {
            0.5 * (v[m / 2 - 1] + v[m / 2])
        }
    };

    DatasetQcSummary {
        n_windows: qcs.len(),
        n_clean_windows: qcs.iter().filter(|q| q.is_clean()).count(),
        n_flatline_flagged: qcs.iter().filter(|q| (q.flags & QC_FLAG_FLATLINE) != 0).count(),
        n_clipping_flagged: qcs.iter().filter(|q| (q.flags & QC_FLAG_CLIPPING) != 0).count(),
        n_non_finite_flagged: qcs.iter().filter(|q| (q.flags & QC_FLAG_NON_FINITE) != 0).count(),
        n_unit_flagged: qcs.iter().filter(|q| (q.flags & QC_FLAG_UNIT_OUT_OF_RANGE) != 0).count(),
        n_line_noise_flagged: qcs.iter().filter(|q| (q.flags & QC_FLAG_HIGH_LINE_NOISE) != 0).count(),
        n_emg_flagged: qcs.iter().filter(|q| (q.flags & QC_FLAG_HIGH_EMG) != 0).count(),
        median_rms_uv: median(qcs.iter().map(|q| q.rms_uv as f64).collect()),
        median_line_50hz_ratio: median(qcs.iter().map(|q| q.line_noise_50hz_ratio as f64).collect()),
        median_line_60hz_ratio: median(qcs.iter().map(|q| q.line_noise_60hz_ratio as f64).collect()),
        median_emg_ratio: median(qcs.iter().map(|q| q.emg_high_freq_ratio as f64).collect()),
        median_aperiodic_slope: median(qcs.iter().map(|q| q.aperiodic_slope as f64).collect()),
    }
}
