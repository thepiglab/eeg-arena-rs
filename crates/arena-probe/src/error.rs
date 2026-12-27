use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProbeError {
    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("Invalid parameter: {0}")]
    InvalidParam(String),

    #[error("Non-finite values encountered in feature matrix or labels: {0}")]
    NonFinite(String),

    #[error("Numerical linear algebra failure: {0}")]
    LinearAlgebra(String),

    #[error("Insufficient classes in training fold: found {0} (need >= 2)")]
    InsufficientClasses(usize),
}
