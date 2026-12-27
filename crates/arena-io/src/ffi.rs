//! Clean C-ABI FFI surface for zero-copy Python `ctypes` / PyO3 integration with `arena-probe`.

use arena_probe::{
    compute_classification_metrics, fit_logistic_lbfgs, wilcoxon_signed_rank, ClassWeight,
    LogisticConfig, StandardScaler,
};
use std::slice;

/// Fit train-only StandardScaler + multi-threaded L-BFGS LogisticRegression and write predicted
/// test probabilities `[n_test * n_classes]` (`f64`) directly into caller-allocated `out_probs`.
/// Returns 0 on success, negative error code on failure.
#[no_mangle]
pub unsafe extern "C" fn arena_probe_fit_predict_proba(
    x_train_ptr: *const f32,
    y_train_ptr: *const i64,
    n_train: usize,
    x_test_ptr: *const f32,
    n_test: usize,
    dim: usize,
    n_classes: usize,
    c: f64,
    balanced: i32,
    max_iter: usize,
    tol: f64,
    out_probs_ptr: *mut f64,
) -> i32 {
    if x_train_ptr.is_null()
        || y_train_ptr.is_null()
        || x_test_ptr.is_null()
        || out_probs_ptr.is_null()
        || n_train == 0
        || dim == 0
        || n_classes < 2
    {
        return -1;
    }

    let x_tr_raw = slice::from_raw_parts(x_train_ptr, n_train * dim);
    let y_tr_i64 = slice::from_raw_parts(y_train_ptr, n_train);
    let x_te_raw = slice::from_raw_parts(x_test_ptr, n_test * dim);
    let out_probs = slice::from_raw_parts_mut(out_probs_ptr, n_test * n_classes);

    let y_tr: Vec<usize> = y_tr_i64.iter().map(|&v| v as usize).collect();
    let tr_idx: Vec<usize> = (0..n_train).collect();
    let te_idx: Vec<usize> = (0..n_test).collect();

    let Ok(scaler) = StandardScaler::fit(x_tr_raw, n_train, dim, &tr_idx) else {
        return -2;
    };
    let x_tr = scaler.transform_subset(x_tr_raw, &tr_idx);
    let x_te = scaler.transform_subset(x_te_raw, &te_idx);

    let cfg = LogisticConfig {
        c,
        class_weight: if balanced != 0 {
            ClassWeight::Balanced
        } else {
            ClassWeight::None
        },
        max_iter,
        tol,
        history_m: 10,
    };

    let Ok(model) = fit_logistic_lbfgs(&x_tr, &y_tr, n_classes, dim, &cfg, None) else {
        return -3;
    };
    let probs = model.predict_proba(&x_te, n_test);
    out_probs.copy_from_slice(&probs);
    0
}

/// Compute exact classification metrics from `y_true`, `y_pred`, and optional `probs_nk`.
/// Writes `[balanced_accuracy, accuracy, auroc_or_nan, f1_macro, f1_weighted, cohen_kappa]` into `out_6`.
#[no_mangle]
pub unsafe extern "C" fn arena_probe_metrics_cls(
    y_true_ptr: *const i64,
    y_pred_ptr: *const i64,
    probs_ptr: *const f64,
    n: usize,
    n_classes: usize,
    out_6: *mut f64,
) -> i32 {
    if y_true_ptr.is_null() || y_pred_ptr.is_null() || out_6.is_null() || n == 0 || n_classes < 2 {
        return -1;
    }
    let yt: Vec<usize> = slice::from_raw_parts(y_true_ptr, n)
        .iter()
        .map(|&v| v as usize)
        .collect();
    let yp: Vec<usize> = slice::from_raw_parts(y_pred_ptr, n)
        .iter()
        .map(|&v| v as usize)
        .collect();
    let probs = if probs_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(probs_ptr, n * n_classes))
    };

    let m = compute_classification_metrics(&yt, &yp, probs, n_classes);
    let dst = slice::from_raw_parts_mut(out_6, 6);
    dst[0] = m.balanced_accuracy;
    dst[1] = m.accuracy;
    dst[2] = m.auroc.unwrap_or(f64::NAN);
    dst[3] = m.f1_macro;
    dst[4] = m.f1_weighted;
    dst[5] = m.cohen_kappa;
    0
}

/// Exact two-sided paired Wilcoxon signed-rank test via C-ABI.
/// Writes `[statistic, p_value]` into `out_2`.
#[no_mangle]
pub unsafe extern "C" fn arena_probe_wilcoxon(
    a_ptr: *const f64,
    b_ptr: *const f64,
    n: usize,
    out_2: *mut f64,
) -> i32 {
    if a_ptr.is_null() || b_ptr.is_null() || out_2.is_null() {
        return -1;
    }
    let a = slice::from_raw_parts(a_ptr, n);
    let b = slice::from_raw_parts(b_ptr, n);
    let res = wilcoxon_signed_rank(a, b);
    let dst = slice::from_raw_parts_mut(out_2, 2);
    dst[0] = res.statistic;
    dst[1] = res.p_value;
    0
}
