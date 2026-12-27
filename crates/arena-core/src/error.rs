use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("Unknown or unsupported physical EEG unit: '{0}' (expected V, mV, or uV)")]
    UnknownUnit(String),

    #[error("Physical unit sanity violation: median RMS = {median_rms_uv:.4} uV is outside plausible bounds [{min_uv:.2}, {max_uv:.2}] uV (max_abs={max_abs_uv:.2} uV){suggestion}")]
    UnitSanityViolation {
        median_rms_uv: f64,
        min_uv: f64,
        max_uv: f64,
        max_abs_uv: f64,
        suggestion: String,
    },

    #[error("Non-finite values detected in EEG tensor: {count} NaN/Inf samples")]
    NonFiniteSignal { count: usize },

    #[error("Invalid window framing: sfreq={sfreq}, window_sec={window_sec} ({reason})")]
    InvalidFraming {
        sfreq: f64,
        window_sec: f64,
        reason: String,
    },

    #[error("Window length mismatch: got T={got}, expected T={expected}{hint}")]
    WindowLengthMismatch {
        got: usize,
        expected: usize,
        hint: String,
    },

    #[error("Channel resolution failed: {unmapped:?} unmapped EEG channels, {duplicates:?} duplicate canonical channels")]
    ChannelResolutionFailed {
        unmapped: Vec<String>,
        duplicates: Vec<String>,
    },

    #[error("No valid EEG channels resolved from input channel list")]
    NoEegChannels,

    #[error("Tensor shape mismatch: expected {expected} elements, got {got}")]
    ShapeMismatch { expected: usize, got: usize },

    #[error("Manifest validation error: {0}")]
    InvalidManifest(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}
