use serde::{Deserialize, Serialize};

/// Exact classification metrics matching `scikit-learn` (`balanced_accuracy_score`,
/// `roc_auc_score`, `f1_score`, `cohen_kappa_score`, `confusion_matrix`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationMetrics {
    pub balanced_accuracy: f64,
    pub accuracy: f64,
    /// Binary AUROC (for K=2) or OvR Macro AUROC (for K>=3); `None` if probabilities omitted or <2 classes present.
    pub auroc: Option<f64>,
    pub f1_macro: f64,
    pub f1_weighted: f64,
    pub cohen_kappa: f64,
    pub confusion_matrix: Vec<Vec<usize>>,
    pub n_samples: usize,
    pub n_classes: usize,
}

/// Exact regression metrics matching `numpy`/`scikit-learn`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionMetrics {
    pub pearson_r: f64,
    pub r2: f64,
    pub rmse: f64,
    pub mae: f64,
    pub n_samples: usize,
}

/// Exact tie-aware binary ROC-AUC matching `sklearn.metrics.roc_auc_score(y_true_bin, y_score)`
/// to `< 1e-12` (using Mann-Whitney U / mid-ranks, equivalent to trapezoidal ROC curve over unique thresholds).
pub fn roc_auc_binary(y_true_pos: &[bool], y_score: &[f64]) -> Option<f64> {
    let n = y_true_pos.len();
    if n == 0 || y_score.len() != n {
        return None;
    }
    let n_pos = y_true_pos.iter().filter(|&&b| b).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }

    // Sort ascending by score; compute exact mid-ranks for ties!
    let mut pairs: Vec<(f64, bool)> = y_score
        .iter()
        .copied()
        .zip(y_true_pos.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        // 1-indexed average rank for tied group [i..j): ((i+1) + j) / 2.0
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        for p in &pairs[i..j] {
            if p.1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }

    let u_stat = rank_sum_pos - ((n_pos as f64) * ((n_pos + 1) as f64) * 0.5);
    Some(u_stat / ((n_pos as f64) * (n_neg as f64)))
}

/// Compute exact binary or OvR macro AUROC from `[N, K]` class probability matrix.
pub fn roc_auc_ovr_macro(y_true: &[usize], probs_nk: &[f64], n_classes: usize) -> Option<f64> {
    let n = y_true.len();
    if n == 0 || probs_nk.len() != n * n_classes || n_classes < 2 {
        return None;
    }
    if n_classes == 2 {
        let y_pos: Vec<bool> = y_true.iter().map(|&c| c == 1).collect();
        let scores: Vec<f64> = (0..n).map(|i| probs_nk[i * 2 + 1]).collect();
        return roc_auc_binary(&y_pos, &scores);
    }

    let mut auc_sum = 0.0f64;
    let mut valid_classes = 0usize;
    let mut y_pos = vec![false; n];
    let mut scores = vec![0.0f64; n];

    for c in 0..n_classes {
        for i in 0..n {
            y_pos[i] = y_true[i] == c;
            scores[i] = probs_nk[i * n_classes + c];
        }
        if let Some(auc) = roc_auc_binary(&y_pos, &scores) {
            auc_sum += auc;
            valid_classes += 1;
        }
    }

    if valid_classes == 0 {
        None
    } else {
        Some(auc_sum / (valid_classes as f64))
    }
}

/// Compute all classification metrics matching `scikit-learn` to `< 1e-12`.
pub fn compute_classification_metrics(
    y_true: &[usize],
    y_pred: &[usize],
    probs_nk: Option<&[f64]>,
    n_classes: usize,
) -> ClassificationMetrics {
    let n = y_true.len();
    let mut cm = vec![vec![0usize; n_classes]; n_classes];
    let mut correct = 0usize;

    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        if t < n_classes && p < n_classes {
            cm[t][p] += 1;
        }
        if t == p {
            correct += 1;
        }
    }

    let accuracy = if n > 0 {
        (correct as f64) / (n as f64)
    } else {
        0.0
    };

    // Row sums (true support per class) & col sums (predicted count per class)
    let mut row_sum = vec![0usize; n_classes];
    let mut col_sum = vec![0usize; n_classes];
    for r in 0..n_classes {
        for c in 0..n_classes {
            row_sum[r] += cm[r][c];
            col_sum[c] += cm[r][c];
        }
    }

    // Balanced accuracy: mean recall over classes with true support > 0 (matches sklearn)
    let mut recall_sum = 0.0f64;
    let mut active_true_classes = 0usize;
    // Macro/Weighted F1: sklearn averages macro F1 over classes present in union(y_true, y_pred)
    let mut f1_sum = 0.0f64;
    let mut active_union_classes = 0usize;
    let mut f1_weighted_sum = 0.0f64;

    for c in 0..n_classes {
        let tp = cm[c][c] as f64;
        let support = row_sum[c];
        let pred_cnt = col_sum[c];

        if support > 0 {
            recall_sum += tp / (support as f64);
            active_true_classes += 1;
        }

        if support > 0 || pred_cnt > 0 {
            let denom = (support + pred_cnt) as f64;
            let f1_c = if denom > 0.0 { 2.0 * tp / denom } else { 0.0 };
            f1_sum += f1_c;
            active_union_classes += 1;
            f1_weighted_sum += f1_c * (support as f64);
        }
    }

    let balanced_accuracy = if active_true_classes > 0 {
        recall_sum / (active_true_classes as f64)
    } else {
        0.0
    };
    let f1_macro = if active_union_classes > 0 {
        f1_sum / (active_union_classes as f64)
    } else {
        0.0
    };
    let f1_weighted = if n > 0 {
        f1_weighted_sum / (n as f64)
    } else {
        0.0
    };

    // Cohen's Kappa: (p_o - p_e) / (1 - p_e)
    let cohen_kappa = if n > 0 {
        let nf = n as f64;
        let p_o = (correct as f64) / nf;
        let mut expected = 0.0f64;
        for c in 0..n_classes {
            expected += (row_sum[c] as f64) * (col_sum[c] as f64);
        }
        let p_e = expected / (nf * nf);
        let denom = 1.0 - p_e;
        if denom.abs() < 1e-15 {
            if (p_o - 1.0).abs() < 1e-15 { 1.0 } else { 0.0 }
        } else {
            (p_o - p_e) / denom
        }
    } else {
        0.0
    };

    let auroc = probs_nk.and_then(|p| roc_auc_ovr_macro(y_true, p, n_classes));

    ClassificationMetrics {
        balanced_accuracy,
        accuracy,
        auroc,
        f1_macro,
        f1_weighted,
        cohen_kappa,
        confusion_matrix: cm,
        n_samples: n,
        n_classes,
    }
}

/// Compute exact regression metrics matching `numpy`/`scikit-learn` to `< 1e-12`.
pub fn compute_regression_metrics(y_true: &[f64], y_pred: &[f64]) -> RegressionMetrics {
    let n = y_true.len().min(y_pred.len());
    if n == 0 {
        return RegressionMetrics {
            pearson_r: 0.0,
            r2: 0.0,
            rmse: 0.0,
            mae: 0.0,
            n_samples: 0,
        };
    }

    let nf = n as f64;
    let mean_t = y_true[..n].iter().sum::<f64>() / nf;
    let mean_p = y_pred[..n].iter().sum::<f64>() / nf;

    let mut ss_res = 0.0f64;
    let mut ss_tot = 0.0f64;
    let mut ss_pred = 0.0f64;
    let mut cov = 0.0f64;
    let mut mae_sum = 0.0f64;

    for i in 0..n {
        let dt = y_true[i] - mean_t;
        let dp = y_pred[i] - mean_p;
        let err = y_true[i] - y_pred[i];
        ss_res += err * err;
        ss_tot += dt * dt;
        ss_pred += dp * dp;
        cov += dt * dp;
        mae_sum += err.abs();
    }

    let rmse = (ss_res / nf).sqrt();
    let mae = mae_sum / nf;
    let r2 = if ss_tot > 1e-30 {
        1.0 - (ss_res / ss_tot)
    } else if ss_res <= 1e-30 {
        1.0
    } else {
        0.0
    };
    let pearson_r = if ss_tot > 1e-30 && ss_pred > 1e-30 {
        (cov / (ss_tot * ss_pred).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    RegressionMetrics {
        pearson_r,
        r2,
        rmse,
        mae,
        n_samples: n,
    }
}
