use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Core error: {0}")]
    Core(#[from] arena_core::CoreError),

    #[error("EDF/BDF parse error: {0}")]
    EdfParse(String),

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
