use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Core error: {0}")]
    Core(#[from] arena_core::CoreError),

    #[error("EDF/BDF parse error: {0}")]
    EdfParse(String),

    #[error("GDF parse error: {0}")]
    GdfParse(String),

    #[error("MATLAB Level-5 .mat parse error: {0}")]
    MatParse(String),

    #[error("BrainVision (.vhdr/.vmrk/.eeg) parse error: {0}")]
    BrainVisionParse(String),

    #[error("CSV/TSV/annotation parse error: {0}")]
    CsvParse(String),

    #[error("NPY parse/write error: {0}")]
    Npy(String),

    #[error("Checksum mismatch for '{path}': expected {expected}, actual {actual}")]
    ChecksumMismatch {
        path: String,
        expected: String,
        actual: String,
    },

    #[error("Feature extractor error: {0}")]
    Extractor(String),
}
