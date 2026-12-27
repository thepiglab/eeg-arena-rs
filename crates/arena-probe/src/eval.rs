use crate::error::ProbeError;
use crate::lbfgs::{fit_logistic_lbfgs, ClassWeight, LogisticConfig, LogisticModel};
use crate::metrics::{
    compute_classification_metrics, compute_regression_metrics, ClassificationMetrics,
    RegressionMetrics,
};
use crate::ridge::fit_ridge_grid;
use crate::scaler::StandardScaler;
use crate::stats::{fold_ci_95, ConfidenceInterval95};
use arena_splits::FoldSplit;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Primary validation metric used for inner-val hyperparameter selection (NEVER touches test!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValSelectionMetric {
    BalancedAccuracy,
    Auroc,
    F1Macro,
    R2,
    NegRmse,
}

/// Configuration for running leak-proof multi-fold linear probe evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeConfig {
    /// Regularization grid for Logistic Regression (default: `[0.01, 0.1, 1.0, 10.0]`).
    pub c_grid: Vec<f64>,
    /// Regularization grid for Ridge Regression (default: `[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]`).
    pub alpha_grid: Vec<f64>,
    pub class_weight: ClassWeight,
    pub max_iter: usize,
    pub tol: f64,
    pub val_metric: ValSelectionMetric,
    /// Warm-start ascending C grid (same strictly convex global optimum, ~2x faster).
    pub warm_start: bool,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            c_grid: vec![0.01, 0.1, 1.0, 10.0],
            alpha_grid: vec![0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
            class_weight: ClassWeight::Balanced,
            max_iter: 500,
            tol: 1e-4,
            val_metric: ValSelectionMetric::BalancedAccuracy,
            warm_start: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationFoldResult {
    pub fold_index: usize,
    pub fold_label: String,
    pub best_c: f64,
    pub val_metrics: ClassificationMetrics,
    pub test_metrics: ClassificationMetrics,
    pub fit_ms: f64,
    pub total_lbfgs_iters: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationEvalSummary {
    pub n_folds: usize,
    pub n_classes: usize,
    pub feature_dim: usize,
    pub folds: Vec<ClassificationFoldResult>,
    pub balanced_accuracy_ci95: ConfidenceInterval95,
    pub accuracy_ci95: ConfidenceInterval95,
    pub auroc_ci95: Option<ConfidenceInterval95>,
    pub f1_macro_ci95: ConfidenceInterval95,
    pub f1_weighted_ci95: ConfidenceInterval95,
    pub cohen_kappa_ci95: ConfidenceInterval95,
    pub total_wall_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionFoldResult {
    pub fold_index: usize,
    pub fold_label: String,
    pub best_alpha: f64,
    pub val_metrics: RegressionMetrics,
    pub test_metrics: RegressionMetrics,
    pub fit_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionEvalSummary {
    pub n_folds: usize,
    pub feature_dim: usize,
    pub folds: Vec<RegressionFoldResult>,
    pub pearson_r_ci95: ConfidenceInterval95,
    pub r2_ci95: ConfidenceInterval95,
    pub rmse_ci95: ConfidenceInterval95,
    pub mae_ci95: ConfidenceInterval95,
    pub total_wall_ms: f64,
}

fn score_val_cls(m: &ClassificationMetrics, metric: ValSelectionMetric) -> f64 {
    match metric {
        ValSelectionMetric::BalancedAccuracy => m.balanced_accuracy,
        ValSelectionMetric::Auroc => m.auroc.unwrap_or(m.balanced_accuracy),
        ValSelectionMetric::F1Macro => m.f1_macro,
        _ => m.balanced_accuracy,
    }
}

/// Run leak-proof multi-fold classification linear probe evaluation:
/// - `StandardScaler` is fitted EXCLUSIVELY on `fold.train_indices`.
/// - `C_GRID` is swept on `train` and the best `C` is chosen EXCLUSIVELY on `fold.val_indices`
///   (if `val_indices` is empty, uses first `C` in grid — NEVER inspects `test`!).
/// - Chosen model is evaluated once on `fold.test_indices`.
pub fn evaluate_classification_folds(
    x: &[f32],
    y: &[usize],
    n_total: usize,
    dim: usize,
    n_classes: usize,
    folds: &[FoldSplit],
    cfg: &ProbeConfig,
) -> Result<ClassificationEvalSummary, ProbeError> {
    if x.len() != n_total * dim || y.len() != n_total {
        return Err(ProbeError::ShapeMismatch(format!(
            "x len {}, y len {}, expected n_total={} dim={}",
            x.len(),
            y.len(),
            n_total,
            dim
        )));
    }
    if cfg.c_grid.is_empty() {
        return Err(ProbeError::InvalidParam("c_grid cannot be empty".into()));
    }

    let t0_all = Instant::now();
    let mut c_sorted = cfg.c_grid.clone();
    c_sorted.sort_by(|a, b| a.total_cmp(b));

    let mut fold_results = Vec::with_capacity(folds.len());

    for fold in folds {
        let t0 = Instant::now();
        // 1. Train-only StandardScaler
        let scaler = StandardScaler::fit(x, n_total, dim, &fold.train_indices)?;
        let x_tr = scaler.transform_subset(x, &fold.train_indices);
        let y_tr: Vec<usize> = fold.train_indices.iter().map(|&i| y[i]).collect();

        let has_val = !fold.val_indices.is_empty();
        let x_va = if has_val {
            scaler.transform_subset(x, &fold.val_indices)
        } else {
            Vec::new()
        };
        let y_va: Vec<usize> = fold.val_indices.iter().map(|&i| y[i]).collect();

        // 2. Sweep C_GRID strictly on train -> select best strictly on val!
        let mut best_model: Option<LogisticModel> = None;
        let mut best_val_metrics: Option<ClassificationMetrics> = None;
        let mut best_val_score = f64::NEG_INFINITY;
        let mut prev_params: Option<Vec<f64>> = None;
        let mut total_iters = 0usize;

        for &c_val in &c_sorted {
            let lcfg = LogisticConfig {
                c: c_val,
                class_weight: cfg.class_weight,
                max_iter: cfg.max_iter,
                tol: cfg.tol,
                history_m: 10,
            };
            let warm = if cfg.warm_start {
                prev_params.as_deref()
            } else {
                None
            };
            let model = fit_logistic_lbfgs(&x_tr, &y_tr, n_classes, dim, &lcfg, warm)?;
            total_iters += model.n_iter;
            prev_params = Some(model.params.clone());

            let val_m = if has_val {
                let probs = model.predict_proba(&x_va, y_va.len());
                let preds = argmax_rows(&probs, y_va.len(), n_classes);
                compute_classification_metrics(&y_va, &preds, Some(&probs), n_classes)
            } else {
                let probs = model.predict_proba(&x_tr, y_tr.len());
                let preds = argmax_rows(&probs, y_tr.len(), n_classes);
                compute_classification_metrics(&y_tr, &preds, Some(&probs), n_classes)
            };

            let score = score_val_cls(&val_m, cfg.val_metric);
            if score > best_val_score || best_model.is_none() {
                best_val_score = score;
                best_model = Some(model);
                best_val_metrics = Some(val_m);
            }
        }

        // 3. Evaluate selected model ONCE on held-out test fold
        let chosen = best_model.unwrap();
        let x_te = scaler.transform_subset(x, &fold.test_indices);
        let y_te: Vec<usize> = fold.test_indices.iter().map(|&i| y[i]).collect();
        let test_probs = chosen.predict_proba(&x_te, y_te.len());
        let test_preds = argmax_rows(&test_probs, y_te.len(), n_classes);
        let test_metrics =
            compute_classification_metrics(&y_te, &test_preds, Some(&test_probs), n_classes);

        fold_results.push(ClassificationFoldResult {
            fold_index: fold.fold_index,
            fold_label: fold.label.clone(),
            best_c: chosen.c,
            val_metrics: best_val_metrics.unwrap(),
            test_metrics,
            fit_ms: t0.elapsed().as_secs_f64() * 1000.0,
            total_lbfgs_iters: total_iters,
        });
    }

    let bacc: Vec<f64> = fold_results
        .iter()
        .map(|f| f.test_metrics.balanced_accuracy)
        .collect();
    let acc: Vec<f64> = fold_results.iter().map(|f| f.test_metrics.accuracy).collect();
    let aurocs: Vec<f64> = fold_results
        .iter()
        .filter_map(|f| f.test_metrics.auroc)
        .collect();
    let f1m: Vec<f64> = fold_results.iter().map(|f| f.test_metrics.f1_macro).collect();
    let f1w: Vec<f64> = fold_results
        .iter()
        .map(|f| f.test_metrics.f1_weighted)
        .collect();
    let kap: Vec<f64> = fold_results
        .iter()
        .map(|f| f.test_metrics.cohen_kappa)
        .collect();

    Ok(ClassificationEvalSummary {
        n_folds: fold_results.len(),
        n_classes,
        feature_dim: dim,
        folds: fold_results,
        balanced_accuracy_ci95: fold_ci_95(&bacc),
        accuracy_ci95: fold_ci_95(&acc),
        auroc_ci95: if aurocs.is_empty() {
            None
        } else {
            Some(fold_ci_95(&aurocs))
        },
        f1_macro_ci95: fold_ci_95(&f1m),
        f1_weighted_ci95: fold_ci_95(&f1w),
        cohen_kappa_ci95: fold_ci_95(&kap),
        total_wall_ms: t0_all.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Run leak-proof multi-fold Ridge regression evaluation.
pub fn evaluate_regression_folds(
    x: &[f32],
    y: &[f64],
    n_total: usize,
    dim: usize,
    folds: &[FoldSplit],
    cfg: &ProbeConfig,
) -> Result<RegressionEvalSummary, ProbeError> {
    if x.len() != n_total * dim || y.len() != n_total {
        return Err(ProbeError::ShapeMismatch(format!(
            "x len {}, y len {}, expected n_total={} dim={}",
            x.len(),
            y.len(),
            n_total,
            dim
        )));
    }
    let t0_all = Instant::now();
    let mut fold_results = Vec::with_capacity(folds.len());

    for fold in folds {
        let t0 = Instant::now();
        let scaler = StandardScaler::fit(x, n_total, dim, &fold.train_indices)?;
        let x_tr = scaler.transform_subset(x, &fold.train_indices);
        let y_tr: Vec<f64> = fold.train_indices.iter().map(|&i| y[i]).collect();

        let has_val = !fold.val_indices.is_empty();
        let x_va = if has_val {
            scaler.transform_subset(x, &fold.val_indices)
        } else {
            Vec::new()
        };
        let y_va: Vec<f64> = fold.val_indices.iter().map(|&i| y[i]).collect();

        let models = fit_ridge_grid(&x_tr, &y_tr, dim, &cfg.alpha_grid)?;
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_val_m = None;

        for (idx, m) in models.iter().enumerate() {
            let vm = if has_val {
                let pred = m.predict(&x_va, y_va.len());
                compute_regression_metrics(&y_va, &pred)
            } else {
                let pred = m.predict(&x_tr, y_tr.len());
                compute_regression_metrics(&y_tr, &pred)
            };
            let s = match cfg.val_metric {
                ValSelectionMetric::NegRmse => -vm.rmse,
                _ => vm.r2,
            };
            if s > best_score || best_val_m.is_none() {
                best_score = s;
                best_idx = idx;
                best_val_m = Some(vm);
            }
        }

        let chosen = &models[best_idx];
        let x_te = scaler.transform_subset(x, &fold.test_indices);
        let y_te: Vec<f64> = fold.test_indices.iter().map(|&i| y[i]).collect();
        let test_pred = chosen.predict(&x_te, y_te.len());
        let test_metrics = compute_regression_metrics(&y_te, &test_pred);

        fold_results.push(RegressionFoldResult {
            fold_index: fold.fold_index,
            fold_label: fold.label.clone(),
            best_alpha: chosen.alpha,
            val_metrics: best_val_m.unwrap(),
            test_metrics,
            fit_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let r_vals: Vec<f64> = fold_results.iter().map(|f| f.test_metrics.pearson_r).collect();
    let r2_vals: Vec<f64> = fold_results.iter().map(|f| f.test_metrics.r2).collect();
    let rmse_vals: Vec<f64> = fold_results.iter().map(|f| f.test_metrics.rmse).collect();
    let mae_vals: Vec<f64> = fold_results.iter().map(|f| f.test_metrics.mae).collect();

    Ok(RegressionEvalSummary {
        n_folds: fold_results.len(),
        feature_dim: dim,
        folds: fold_results,
        pearson_r_ci95: fold_ci_95(&r_vals),
        r2_ci95: fold_ci_95(&r2_vals),
        rmse_ci95: fold_ci_95(&rmse_vals),
        mae_ci95: fold_ci_95(&mae_vals),
        total_wall_ms: t0_all.elapsed().as_secs_f64() * 1000.0,
    })
}

fn argmax_rows(probs: &[f64], n: usize, k: usize) -> Vec<usize> {
    (0..n)
        .map(|i| {
            let row = &probs[i * k..(i + 1) * k];
            let mut best = 0usize;
            let mut best_v = row[0];
            for c in 1..k {
                if row[c] > best_v {
                    best_v = row[c];
                    best = c;
                }
            }
            best
        })
        .collect()
}
