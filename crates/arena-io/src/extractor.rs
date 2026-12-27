use crate::eegbin::EegBinStore;
use crate::error::IoError;

/// Trait for pure-Rust, zero-overhead EEG feature extractors operating directly on `.eegbin` stores.
///
/// Implement this trait to plug any deterministic or compiled EEG feature extractor directly into
/// `eeg-arena-rs` without Python serialization overhead.
pub trait FeatureExtractor: Send + Sync {
    /// Human-readable extractor identifier.
    fn name(&self) -> &str;

    /// Fixed output feature dimension `D` per window.
    fn feature_dim(&self) -> usize;

    /// Extract features for all windows in an `.eegbin` memory-mapped store, returning a row-major
    /// `[N, D]` `f32` buffer.
    fn extract_store(&self, store: &EegBinStore, n_threads: usize) -> Result<Vec<f32>, IoError>;
}
