use thiserror::Error;

#[derive(Debug, Error)]
pub enum DatasetError {
    #[error("Unknown dataset ID '{0}' (run `eeg-arena catalog` to see all 25 supported datasets)")]
    UnknownDataset(String),

    #[error("Unknown task '{task}' for dataset '{dataset}'")]
    UnknownTask { dataset: String, task: String },

    #[error("No matching raw files found for dataset '{dataset}' under '{raw_dir}' ({hint})")]
    NoRawFiles {
        dataset: String,
        raw_dir: String,
        hint: String,
    },

    #[error("Dataset ingestion invariant violation [{dataset}]: {reason}")]
    InvariantViolation { dataset: String, reason: String },

    #[error("Incomplete dataset manifest [{dataset}]: found {found} subjects, expected {expected} (pass --allow-partial to ingest a subset)")]
    IncompleteSubjects {
        dataset: String,
        found: usize,
        expected: usize,
    },

    #[error("Zero epochs extracted for dataset '{dataset}' task '{task}' ({reason})")]
    ZeroEpochs {
        dataset: String,
        task: String,
        reason: String,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Core error: {0}")]
    Core(#[from] arena_core::CoreError),

    #[error("DSP error: {0}")]
    Dsp(#[from] arena_dsp::DspError),

    #[error("Format I/O error: {0}")]
    ArenaIo(#[from] arena_io::IoError),

    #[error("Split/dedup error: {0}")]
    Splits(#[from] arena_splits::SplitError),

    #[error("Regex error: {0}")]
    Regex(#[from] regex::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
