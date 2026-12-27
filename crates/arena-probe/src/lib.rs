//! `arena-probe`: Blazing multi-threaded Rust linear probe (`LogisticRegression` L-BFGS + `Ridge`),
//! strictly train-only `StandardScaler`, exact `scikit-learn`-parity metrics, fold-propagated 95% CIs,
//! and exact two-sided paired Wilcoxon signed-rank tests.

pub mod error;
pub mod eval;
pub mod lbfgs;
pub mod metrics;
pub mod ridge;
pub mod scaler;
pub mod stats;

pub use error::ProbeError;
pub use eval::{
    evaluate_classification_folds, evaluate_regression_folds, ClassificationEvalSummary,
    ClassificationFoldResult, ProbeConfig, RegressionEvalSummary, RegressionFoldResult,
    ValSelectionMetric,
};
pub use lbfgs::{fit_logistic_lbfgs, ClassWeight, LogisticConfig, LogisticModel};
pub use metrics::{
    compute_classification_metrics, compute_regression_metrics, roc_auc_binary, roc_auc_ovr_macro,
    ClassificationMetrics, RegressionMetrics,
};
pub use ridge::{fit_ridge_grid, RidgeModel};
pub use scaler::StandardScaler;
pub use stats::{fold_ci_95, student_t_crit_95, wilcoxon_signed_rank, ConfidenceInterval95, WilcoxonResult};
