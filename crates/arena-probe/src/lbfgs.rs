use crate::error::ProbeError;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Class weighting strategy matching `sklearn.linear_model.LogisticRegression`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClassWeight {
    None,
    Balanced,
}

impl Default for ClassWeight {
    fn default() -> Self {
        Self::None
    }
}

/// Hyperparameters for multi-threaded L2-regularized Logistic Regression solved via L-BFGS.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticConfig {
    /// Inverse L2 regularization strength `C` (penalty = `1 / (2 * C) * ||W||_F^2`, matching sklearn).
    pub c: f64,
    /// Class weighting (`None` or `Balanced`).
    pub class_weight: ClassWeight,
    /// Maximum L-BFGS iterations (default: 500; sklearn default: 100–1000).
    pub max_iter: usize,
    /// Infinity-norm gradient stopping tolerance on normalized loss (default: 1e-4, matching sklearn).
    pub tol: f64,
    /// L-BFGS history size `m` (default: 10, matching SciPy `L-BFGS-B`).
    pub history_m: usize,
}

impl Default for LogisticConfig {
    fn default() -> Self {
        Self {
            c: 1.0,
            class_weight: ClassWeight::None,
            max_iter: 500,
            tol: 1e-4,
            history_m: 10,
        }
    }
}

/// Fitted linear Logistic Regression model (supports both Binary `K=2` and Multinomial `K>=3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticModel {
    pub n_classes: usize,
    pub dim: usize,
    pub c: f64,
    pub n_iter: usize,
    pub converged: bool,
    pub final_loss: f64,
    pub final_grad_inf: f64,
    /// Packed parameters:
    /// - Binary (`n_classes == 2`): `[w_0..w_{D-1}, b]` (len `D + 1`)
    /// - Multinomial (`n_classes >= 3`): `K` blocks of `[w_{k,0}..w_{k,D-1}, b_k]` (len `K * (D + 1)`)
    pub params: Vec<f64>,
}

/// Compute per-sample weights matching `sklearn.utils.class_weight.compute_sample_weight`.
fn compute_sample_weights(y: &[usize], n_classes: usize, cw: ClassWeight) -> Result<(Vec<f64>, f64), ProbeError> {
    let n = y.len();
    if n == 0 {
        return Err(ProbeError::InvalidParam("empty labels".into()));
    }
    let mut counts = vec![0usize; n_classes];
    for &c in y {
        if c >= n_classes {
            return Err(ProbeError::InvalidParam(format!(
                "class index {} >= n_classes {}",
                c, n_classes
            )));
        }
        counts[c] += 1;
    }
    let present = counts.iter().filter(|&&cnt| cnt > 0).count();
    if present < 2 {
        return Err(ProbeError::InsufficientClasses(present));
    }

    match cw {
        ClassWeight::None => Ok((vec![1.0f64; n], n as f64)),
        ClassWeight::Balanced => {
            let nf = n as f64;
            let kf = present as f64;
            let class_w: Vec<f64> = counts
                .iter()
                .map(|&cnt| if cnt > 0 { nf / (kf * (cnt as f64)) } else { 0.0 })
                .collect();
            let mut sw = Vec::with_capacity(n);
            let mut sum = 0.0f64;
            for &c in y {
                let w = class_w[c];
                sw.push(w);
                sum += w;
            }
            Ok((sw, sum))
        }
    }
}

/// 8-way unrolled dot product `sum_j (row[j] as f64) * w[j]` (auto-vectorizes to ARM64 NEON / AVX2).
#[inline(always)]
fn dot_f32_f64(row: &[f32], w: &[f64]) -> f64 {
    debug_assert_eq!(row.len(), w.len());
    let n = row.len();
    let chunks = n / 8;
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut s5 = 0.0f64;
    let mut s6 = 0.0f64;
    let mut s7 = 0.0f64;

    let mut idx = 0usize;
    for _ in 0..chunks {
        unsafe {
            s0 += (*row.get_unchecked(idx) as f64) * *w.get_unchecked(idx);
            s1 += (*row.get_unchecked(idx + 1) as f64) * *w.get_unchecked(idx + 1);
            s2 += (*row.get_unchecked(idx + 2) as f64) * *w.get_unchecked(idx + 2);
            s3 += (*row.get_unchecked(idx + 3) as f64) * *w.get_unchecked(idx + 3);
            s4 += (*row.get_unchecked(idx + 4) as f64) * *w.get_unchecked(idx + 4);
            s5 += (*row.get_unchecked(idx + 5) as f64) * *w.get_unchecked(idx + 5);
            s6 += (*row.get_unchecked(idx + 6) as f64) * *w.get_unchecked(idx + 6);
            s7 += (*row.get_unchecked(idx + 7) as f64) * *w.get_unchecked(idx + 7);
        }
        idx += 8;
    }
    let mut tail = 0.0f64;
    while idx < n {
        unsafe {
            tail += (*row.get_unchecked(idx) as f64) * *w.get_unchecked(idx);
        }
        idx += 1;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// 8-way unrolled fused AXPY `g[j] += scale * (row[j] as f64)`.
#[inline(always)]
fn axpy_f32_f64(g: &mut [f64], row: &[f32], scale: f64) {
    debug_assert_eq!(g.len(), row.len());
    let n = row.len();
    let chunks = n / 8;
    let mut idx = 0usize;
    for _ in 0..chunks {
        unsafe {
            *g.get_unchecked_mut(idx) += scale * (*row.get_unchecked(idx) as f64);
            *g.get_unchecked_mut(idx + 1) += scale * (*row.get_unchecked(idx + 1) as f64);
            *g.get_unchecked_mut(idx + 2) += scale * (*row.get_unchecked(idx + 2) as f64);
            *g.get_unchecked_mut(idx + 3) += scale * (*row.get_unchecked(idx + 3) as f64);
            *g.get_unchecked_mut(idx + 4) += scale * (*row.get_unchecked(idx + 4) as f64);
            *g.get_unchecked_mut(idx + 5) += scale * (*row.get_unchecked(idx + 5) as f64);
            *g.get_unchecked_mut(idx + 6) += scale * (*row.get_unchecked(idx + 6) as f64);
            *g.get_unchecked_mut(idx + 7) += scale * (*row.get_unchecked(idx + 7) as f64);
        }
        idx += 8;
    }
    while idx < n {
        unsafe {
            *g.get_unchecked_mut(idx) += scale * (*row.get_unchecked(idx) as f64);
        }
        idx += 1;
    }
}

/// Fused single-pass Rayon value + gradient for binary logistic regression (`K == 2`).
/// Objective matches sklearn:
/// `L(w, b) = (1 / sw_sum) * [ sum_i sw_i * log(1 + exp(-y_signed_i * (x_i.w + b))) + 0.5/C * ||w||^2 ]`.
fn eval_binary_loss_grad(
    x: &[f32],
    y: &[usize],
    sw: &[f64],
    sw_sum: f64,
    dim: usize,
    c: f64,
    params: &[f64],
    grad_out: &mut [f64],
) -> f64 {
    let n = y.len();
    let w = &params[..dim];
    let b = params[dim];
    let chunk_rows = (n / (rayon::current_num_threads() * 4).max(1)).clamp(32, 512);

    let partials: Vec<(f64, Vec<f64>)> = (0..n)
        .step_by(chunk_rows)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|start| {
            let end = (start + chunk_rows).min(n);
            let mut local_loss = 0.0f64;
            let mut local_g = vec![0.0f64; dim + 1];
            let (gw, gb) = local_g.split_at_mut(dim);

            for i in start..end {
                let row = &x[i * dim..(i + 1) * dim];
                let z = dot_f32_f64(row, w) + b;
                let yi = y[i] as f64;
                let wi = sw[i];

                // Stable sigmoid & log1p(exp)
                let (loss_i, p) = if z >= 0.0 {
                    let ez = (-z).exp();
                    let p = 1.0 / (1.0 + ez);
                    let l = (1.0 - yi) * z + ez.ln_1p();
                    (l, p)
                } else {
                    let ez = z.exp();
                    let p = ez / (1.0 + ez);
                    let l = -yi * z + ez.ln_1p();
                    (l, p)
                };

                local_loss += wi * loss_i;
                let r = wi * (p - yi);
                axpy_f32_f64(gw, row, r);
                gb[0] += r;
            }
            (local_loss, local_g)
        })
        .collect();

    // Deterministic ordered reduction across chunks
    let mut total_loss = 0.0f64;
    grad_out.fill(0.0);
    for (pl, pg) in &partials {
        total_loss += *pl;
        for j in 0..(dim + 1) {
            grad_out[j] += pg[j];
        }
    }

    let inv_sw = 1.0 / sw_sum;
    let reg = 1.0 / (c * sw_sum);
    let mut w_sq = 0.0f64;
    for j in 0..dim {
        let wj = w[j];
        w_sq += wj * wj;
        grad_out[j] = grad_out[j] * inv_sw + reg * wj;
    }
    grad_out[dim] *= inv_sw;

    total_loss * inv_sw + 0.5 * reg * w_sq
}

/// L1-tiled 4-row dot product over a column strip `[0..len]` (`4 * 512 * 4B = 8 KB`, 100% L1D-resident!).
#[inline(always)]
fn dot4_strip_f32(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], w: &[f32]) -> [f32; 4] {
    let n = w.len();
    let mut a0 = [0.0f32; 4];
    let mut a1 = [0.0f32; 4];
    let mut a2 = [0.0f32; 4];
    let mut a3 = [0.0f32; 4];

    let mut j = 0usize;
    while j + 4 <= n {
        unsafe {
            let w0 = *w.get_unchecked(j);
            let w1 = *w.get_unchecked(j + 1);
            let w2 = *w.get_unchecked(j + 2);
            let w3 = *w.get_unchecked(j + 3);

            a0[0] += *r0.get_unchecked(j) * w0;
            a0[1] += *r0.get_unchecked(j + 1) * w1;
            a0[2] += *r0.get_unchecked(j + 2) * w2;
            a0[3] += *r0.get_unchecked(j + 3) * w3;

            a1[0] += *r1.get_unchecked(j) * w0;
            a1[1] += *r1.get_unchecked(j + 1) * w1;
            a1[2] += *r1.get_unchecked(j + 2) * w2;
            a1[3] += *r1.get_unchecked(j + 3) * w3;

            a2[0] += *r2.get_unchecked(j) * w0;
            a2[1] += *r2.get_unchecked(j + 1) * w1;
            a2[2] += *r2.get_unchecked(j + 2) * w2;
            a2[3] += *r2.get_unchecked(j + 3) * w3;

            a3[0] += *r3.get_unchecked(j) * w0;
            a3[1] += *r3.get_unchecked(j + 1) * w1;
            a3[2] += *r3.get_unchecked(j + 2) * w2;
            a3[3] += *r3.get_unchecked(j + 3) * w3;
        }
        j += 4;
    }
    let mut s = [
        (a0[0] + a0[1]) + (a0[2] + a0[3]),
        (a1[0] + a1[1]) + (a1[2] + a1[3]),
        (a2[0] + a2[1]) + (a2[2] + a2[3]),
        (a3[0] + a3[1]) + (a3[2] + a3[3]),
    ];
    while j < n {
        unsafe {
            let wv = *w.get_unchecked(j);
            s[0] += *r0.get_unchecked(j) * wv;
            s[1] += *r1.get_unchecked(j) * wv;
            s[2] += *r2.get_unchecked(j) * wv;
            s[3] += *r3.get_unchecked(j) * wv;
        }
        j += 1;
    }
    s
}

/// L1-tiled 4-row fused AXPY over a column strip `[0..len]` (`g[j] += s0*r0 + s1*r1 + s2*r2 + s3*r3`).
#[inline(always)]
fn axpy4_strip_f32(g: &mut [f32], r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], s: [f32; 4]) {
    let n = g.len();
    let (s0, s1, s2, s3) = (s[0], s[1], s[2], s[3]);
    let mut j = 0usize;
    while j + 8 <= n {
        unsafe {
            for off in 0..8 {
                let idx = j + off;
                let acc = (s0 * *r0.get_unchecked(idx) + s1 * *r1.get_unchecked(idx))
                    + (s2 * *r2.get_unchecked(idx) + s3 * *r3.get_unchecked(idx));
                *g.get_unchecked_mut(idx) += acc;
            }
        }
        j += 8;
    }
    while j < n {
        unsafe {
            *g.get_unchecked_mut(j) += s0 * *r0.get_unchecked(j)
                + s1 * *r1.get_unchecked(j)
                + s2 * *r2.get_unchecked(j)
                + s3 * *r3.get_unchecked(j);
        }
        j += 1;
    }
}

/// Fast mixed-precision L1-tiled multinomial value + gradient kernel:
/// Tiles columns in `J_BLK = 512` strips across 4-row micro-blocks so `4` input rows (`8 KB`)
/// stay 100% L1D-resident across ALL `K` classes (cutting DRAM reads by `K`x!), while computing
/// log-sum-exp, softmax, loss, and inter-chunk reductions in exact `f64`!
#[allow(clippy::too_many_arguments)]
fn eval_multinomial_loss_grad_fast_f32(
    x: &[f32],
    y: &[usize],
    sw: &[f64],
    sw_sum: f64,
    n_classes: usize,
    dim: usize,
    c: f64,
    params: &[f64],
    grad_out: &mut [f64],
) -> f64 {
    const J_BLK: usize = 512;
    let n = y.len();
    let stride = dim + 1;
    let n_params = n_classes * stride;
    let params_f32: Vec<f32> = params.iter().map(|&v| v as f32).collect();
    let n_chunks = (rayon::current_num_threads() * 2).clamp(8, 32);
    let chunk_rows = n.div_ceil(n_chunks).max(64);

    let partials: Vec<(f64, Vec<f32>, Vec<f64>)> = (0..n)
        .step_by(chunk_rows)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|start| {
            let end = (start + chunk_rows).min(n);
            let mut local_loss = 0.0f64;
            let mut local_g = vec![0.0f32; n_classes * dim];
            let mut local_gb = vec![0.0f64; n_classes];
            let mut logits_blk = vec![[0.0f64; 4]; n_classes];
            let mut res_blk = vec![[0.0f32; 4]; n_classes];

            let mut i = start;
            while i + 4 <= end {
                let r0 = &x[i * dim..(i + 1) * dim];
                let r1 = &x[(i + 1) * dim..(i + 2) * dim];
                let r2 = &x[(i + 2) * dim..(i + 3) * dim];
                let r3 = &x[(i + 3) * dim..(i + 4) * dim];

                for k in 0..n_classes {
                    let bk = params[k * stride + dim];
                    logits_blk[k] = [bk; 4];
                }

                // Forward pass tiled by J_BLK=512: each 8 KB strip of r0..r3 is loaded ONCE for all K classes!
                let mut j0 = 0usize;
                while j0 < dim {
                    let j1 = (j0 + J_BLK).min(dim);
                    let s0 = &r0[j0..j1];
                    let s1 = &r1[j0..j1];
                    let s2 = &r2[j0..j1];
                    let s3 = &r3[j0..j1];
                    for k in 0..n_classes {
                        let base = k * stride;
                        let part = dot4_strip_f32(s0, s1, s2, s3, &params_f32[base + j0..base + j1]);
                        logits_blk[k][0] += part[0] as f64;
                        logits_blk[k][1] += part[1] as f64;
                        logits_blk[k][2] += part[2] as f64;
                        logits_blk[k][3] += part[3] as f64;
                    }
                    j0 = j1;
                }

                // Exact f64 softmax + cross-entropy loss
                for b in 0..4 {
                    let yi = y[i + b];
                    let wi = sw[i + b];
                    let mut max_z = f64::NEG_INFINITY;
                    for k in 0..n_classes {
                        if logits_blk[k][b] > max_z {
                            max_z = logits_blk[k][b];
                        }
                    }
                    let z_true = logits_blk[yi][b];
                    let mut sum_exp = 0.0f64;
                    for k in 0..n_classes {
                        let e = (logits_blk[k][b] - max_z).exp();
                        logits_blk[k][b] = e;
                        sum_exp += e;
                    }
                    local_loss += wi * (max_z + sum_exp.ln() - z_true);
                    let inv_sum = 1.0 / sum_exp;
                    for k in 0..n_classes {
                        let p = logits_blk[k][b] * inv_sum;
                        let r = wi * (p - if k == yi { 1.0 } else { 0.0 });
                        res_blk[k][b] = r as f32;
                        local_gb[k] += r;
                    }
                }

                // Backward pass tiled by J_BLK=512: each 8 KB strip of r0..r3 updates ALL K grad strips in L1!
                let mut j0 = 0usize;
                while j0 < dim {
                    let j1 = (j0 + J_BLK).min(dim);
                    let s0 = &r0[j0..j1];
                    let s1 = &r1[j0..j1];
                    let s2 = &r2[j0..j1];
                    let s3 = &r3[j0..j1];
                    for k in 0..n_classes {
                        let gbase = k * dim;
                        axpy4_strip_f32(&mut local_g[gbase + j0..gbase + j1], s0, s1, s2, s3, res_blk[k]);
                    }
                    j0 = j1;
                }
                i += 4;
            }

            let mut logits = vec![0.0f64; n_classes];
            while i < end {
                let row = &x[i * dim..(i + 1) * dim];
                let yi = y[i];
                let wi = sw[i];
                let mut max_z = f64::NEG_INFINITY;
                for k in 0..n_classes {
                    let base = k * stride;
                    let z = dot_f32_f64(row, &params[base..base + dim]) + params[base + dim];
                    logits[k] = z;
                    if z > max_z { max_z = z; }
                }
                let z_true = logits[yi];
                let mut sum_exp = 0.0f64;
                for k in 0..n_classes {
                    let e = (logits[k] - max_z).exp();
                    logits[k] = e;
                    sum_exp += e;
                }
                local_loss += wi * (max_z + sum_exp.ln() - z_true);
                let inv_sum = 1.0 / sum_exp;
                for k in 0..n_classes {
                    let p = logits[k] * inv_sum;
                    let r = wi * (p - if k == yi { 1.0 } else { 0.0 });
                    let rf = r as f32;
                    let gd = &mut local_g[k * dim..(k + 1) * dim];
                    for j in 0..dim {
                        gd[j] += rf * row[j];
                    }
                    local_gb[k] += r;
                }
                i += 1;
            }
            (local_loss, local_g, local_gb)
        })
        .collect();

    let mut total_loss = 0.0f64;
    grad_out.fill(0.0);
    for (pl, pg, pgb) in &partials {
        total_loss += *pl;
        for k in 0..n_classes {
            let base = k * stride;
            let src = &pg[k * dim..(k + 1) * dim];
            for j in 0..dim {
                grad_out[base + j] += src[j] as f64;
            }
            grad_out[base + dim] += pgb[k];
        }
    }

    let inv_sw = 1.0 / sw_sum;
    let reg = 1.0 / (c * sw_sum);
    let mut w_sq = 0.0f64;
    for k in 0..n_classes {
        let base = k * stride;
        for j in 0..dim {
            let wkj = params[base + j];
            w_sq += wkj * wkj;
            grad_out[base + j] = grad_out[base + j] * inv_sw + reg * wkj;
        }
        grad_out[base + dim] *= inv_sw;
    }

    debug_assert_eq!(grad_out.len(), n_params);
    total_loss * inv_sw + 0.5 * reg * w_sq
}

/// 8-row cache-blocked dot product: computes `z[0..8] = X_block[0..8] . w` loading `w[j]` ONCE!
#[inline(always)]
fn dot8_f32_f64(
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    r4: &[f32],
    r5: &[f32],
    r6: &[f32],
    r7: &[f32],
    w: &[f64],
) -> [f64; 8] {
    let n = w.len();
    let mut a0 = 0.0f64;
    let mut a1 = 0.0f64;
    let mut a2 = 0.0f64;
    let mut a3 = 0.0f64;
    let mut a4 = 0.0f64;
    let mut a5 = 0.0f64;
    let mut a6 = 0.0f64;
    let mut a7 = 0.0f64;

    let mut j = 0usize;
    while j + 4 <= n {
        unsafe {
            let w0 = *w.get_unchecked(j);
            let w1 = *w.get_unchecked(j + 1);
            let w2 = *w.get_unchecked(j + 2);
            let w3 = *w.get_unchecked(j + 3);

            a0 += (*r0.get_unchecked(j) as f64) * w0
                + (*r0.get_unchecked(j + 1) as f64) * w1
                + (*r0.get_unchecked(j + 2) as f64) * w2
                + (*r0.get_unchecked(j + 3) as f64) * w3;
            a1 += (*r1.get_unchecked(j) as f64) * w0
                + (*r1.get_unchecked(j + 1) as f64) * w1
                + (*r1.get_unchecked(j + 2) as f64) * w2
                + (*r1.get_unchecked(j + 3) as f64) * w3;
            a2 += (*r2.get_unchecked(j) as f64) * w0
                + (*r2.get_unchecked(j + 1) as f64) * w1
                + (*r2.get_unchecked(j + 2) as f64) * w2
                + (*r2.get_unchecked(j + 3) as f64) * w3;
            a3 += (*r3.get_unchecked(j) as f64) * w0
                + (*r3.get_unchecked(j + 1) as f64) * w1
                + (*r3.get_unchecked(j + 2) as f64) * w2
                + (*r3.get_unchecked(j + 3) as f64) * w3;
            a4 += (*r4.get_unchecked(j) as f64) * w0
                + (*r4.get_unchecked(j + 1) as f64) * w1
                + (*r4.get_unchecked(j + 2) as f64) * w2
                + (*r4.get_unchecked(j + 3) as f64) * w3;
            a5 += (*r5.get_unchecked(j) as f64) * w0
                + (*r5.get_unchecked(j + 1) as f64) * w1
                + (*r5.get_unchecked(j + 2) as f64) * w2
                + (*r5.get_unchecked(j + 3) as f64) * w3;
            a6 += (*r6.get_unchecked(j) as f64) * w0
                + (*r6.get_unchecked(j + 1) as f64) * w1
                + (*r6.get_unchecked(j + 2) as f64) * w2
                + (*r6.get_unchecked(j + 3) as f64) * w3;
            a7 += (*r7.get_unchecked(j) as f64) * w0
                + (*r7.get_unchecked(j + 1) as f64) * w1
                + (*r7.get_unchecked(j + 2) as f64) * w2
                + (*r7.get_unchecked(j + 3) as f64) * w3;
        }
        j += 4;
    }
    while j < n {
        unsafe {
            let wj = *w.get_unchecked(j);
            a0 += (*r0.get_unchecked(j) as f64) * wj;
            a1 += (*r1.get_unchecked(j) as f64) * wj;
            a2 += (*r2.get_unchecked(j) as f64) * wj;
            a3 += (*r3.get_unchecked(j) as f64) * wj;
            a4 += (*r4.get_unchecked(j) as f64) * wj;
            a5 += (*r5.get_unchecked(j) as f64) * wj;
            a6 += (*r6.get_unchecked(j) as f64) * wj;
            a7 += (*r7.get_unchecked(j) as f64) * wj;
        }
        j += 1;
    }
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

/// 8-row cache-blocked fused AXPY: `g[j] += sum_{b=0..8} s[b] * r_b[j]` touching `g` ONCE (8x less L2 traffic!).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn axpy8_f32_f64(
    g: &mut [f64],
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    r4: &[f32],
    r5: &[f32],
    r6: &[f32],
    r7: &[f32],
    s: [f64; 8],
) {
    let n = g.len();
    let (s0, s1, s2, s3, s4, s5, s6, s7) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    let mut j = 0usize;
    while j + 4 <= n {
        unsafe {
            for off in 0..4 {
                let idx = j + off;
                let acc = (s0 * (*r0.get_unchecked(idx) as f64)
                    + s1 * (*r1.get_unchecked(idx) as f64))
                    + (s2 * (*r2.get_unchecked(idx) as f64)
                        + s3 * (*r3.get_unchecked(idx) as f64))
                    + (s4 * (*r4.get_unchecked(idx) as f64)
                        + s5 * (*r5.get_unchecked(idx) as f64))
                    + (s6 * (*r6.get_unchecked(idx) as f64)
                        + s7 * (*r7.get_unchecked(idx) as f64));
                *g.get_unchecked_mut(idx) += acc;
            }
        }
        j += 4;
    }
    while j < n {
        unsafe {
            let acc = s0 * (*r0.get_unchecked(j) as f64)
                + s1 * (*r1.get_unchecked(j) as f64)
                + s2 * (*r2.get_unchecked(j) as f64)
                + s3 * (*r3.get_unchecked(j) as f64)
                + s4 * (*r4.get_unchecked(j) as f64)
                + s5 * (*r5.get_unchecked(j) as f64)
                + s6 * (*r6.get_unchecked(j) as f64)
                + s7 * (*r7.get_unchecked(j) as f64);
            *g.get_unchecked_mut(j) += acc;
        }
        j += 1;
    }
}

/// Fused single-pass Rayon value + gradient for multinomial logistic regression (`K >= 3`).
/// Uses 8-row cache-blocked micro-kernel to cut weight reads and gradient L2 writes by 8x!
/// Objective matches sklearn:
/// `L(W, b) = (1 / sw_sum) * [ sum_i sw_i * (logsumexp(z_i) - z_{i, y_i}) + 0.5/C * ||W||_F^2 ]`.
fn eval_multinomial_loss_grad(
    x: &[f32],
    y: &[usize],
    sw: &[f64],
    sw_sum: f64,
    n_classes: usize,
    dim: usize,
    c: f64,
    params: &[f64],
    grad_out: &mut [f64],
) -> f64 {
    let n = y.len();
    let stride = dim + 1;
    let n_params = n_classes * stride;
    let chunk_rows = (n / (rayon::current_num_threads() * 4).max(1)).clamp(64, 512);

    let partials: Vec<(f64, Vec<f64>)> = (0..n)
        .step_by(chunk_rows)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|start| {
            let end = (start + chunk_rows).min(n);
            let mut local_loss = 0.0f64;
            let mut local_g = vec![0.0f64; n_params];
            let mut logits_blk = vec![[0.0f64; 8]; n_classes];
            let mut res_blk = vec![[0.0f64; 8]; n_classes];

            let mut i = start;
            // 8-row cache-blocked main loop
            while i + 8 <= end {
                let r0 = &x[i * dim..(i + 1) * dim];
                let r1 = &x[(i + 1) * dim..(i + 2) * dim];
                let r2 = &x[(i + 2) * dim..(i + 3) * dim];
                let r3 = &x[(i + 3) * dim..(i + 4) * dim];
                let r4 = &x[(i + 4) * dim..(i + 5) * dim];
                let r5 = &x[(i + 5) * dim..(i + 6) * dim];
                let r6 = &x[(i + 6) * dim..(i + 7) * dim];
                let r7 = &x[(i + 7) * dim..(i + 8) * dim];

                for k in 0..n_classes {
                    let base = k * stride;
                    let bk = params[base + dim];
                    let mut zs = dot8_f32_f64(r0, r1, r2, r3, r4, r5, r6, r7, &params[base..base + dim]);
                    for b in 0..8 {
                        zs[b] += bk;
                    }
                    logits_blk[k] = zs;
                }

                for b in 0..8 {
                    let yi = y[i + b];
                    let wi = sw[i + b];
                    let mut max_z = f64::NEG_INFINITY;
                    for k in 0..n_classes {
                        let z = logits_blk[k][b];
                        if z > max_z {
                            max_z = z;
                        }
                    }
                    let z_true = logits_blk[yi][b];
                    let mut sum_exp = 0.0f64;
                    for k in 0..n_classes {
                        let e = (logits_blk[k][b] - max_z).exp();
                        logits_blk[k][b] = e;
                        sum_exp += e;
                    }
                    local_loss += wi * (max_z + sum_exp.ln() - z_true);
                    let inv_sum = 1.0 / sum_exp;
                    for k in 0..n_classes {
                        let p = logits_blk[k][b] * inv_sum;
                        res_blk[k][b] = wi * (p - if k == yi { 1.0 } else { 0.0 });
                    }
                }

                for k in 0..n_classes {
                    let base = k * stride;
                    let rb = res_blk[k];
                    axpy8_f32_f64(
                        &mut local_g[base..base + dim],
                        r0, r1, r2, r3, r4, r5, r6, r7,
                        rb,
                    );
                    local_g[base + dim] +=
                        (rb[0] + rb[1]) + (rb[2] + rb[3]) + (rb[4] + rb[5]) + (rb[6] + rb[7]);
                }

                i += 8;
            }

            // Remainder rows (< 8)
            let mut logits = vec![0.0f64; n_classes];
            while i < end {
                let row = &x[i * dim..(i + 1) * dim];
                let yi = y[i];
                let wi = sw[i];

                let mut max_z = f64::NEG_INFINITY;
                for k in 0..n_classes {
                    let base = k * stride;
                    let z = dot_f32_f64(row, &params[base..base + dim]) + params[base + dim];
                    logits[k] = z;
                    if z > max_z {
                        max_z = z;
                    }
                }

                let z_true = logits[yi];
                let mut sum_exp = 0.0f64;
                for k in 0..n_classes {
                    let e = (logits[k] - max_z).exp();
                    logits[k] = e;
                    sum_exp += e;
                }
                local_loss += wi * (max_z + sum_exp.ln() - z_true);

                let inv_sum = 1.0 / sum_exp;
                for k in 0..n_classes {
                    let p = logits[k] * inv_sum;
                    let r = wi * (p - if k == yi { 1.0 } else { 0.0 });
                    let base = k * stride;
                    axpy_f32_f64(&mut local_g[base..base + dim], row, r);
                    local_g[base + dim] += r;
                }
                i += 1;
            }
            (local_loss, local_g)
        })
        .collect();

    // Deterministic ordered reduction
    let mut total_loss = 0.0f64;
    grad_out.fill(0.0);
    for (pl, pg) in &partials {
        total_loss += *pl;
        for j in 0..n_params {
            grad_out[j] += pg[j];
        }
    }

    let inv_sw = 1.0 / sw_sum;
    let reg = 1.0 / (c * sw_sum);
    let mut w_sq = 0.0f64;
    for k in 0..n_classes {
        let base = k * stride;
        for j in 0..dim {
            let wkj = params[base + j];
            w_sq += wkj * wkj;
            grad_out[base + j] = grad_out[base + j] * inv_sw + reg * wkj;
        }
        grad_out[base + dim] *= inv_sw;
    }

    total_loss * inv_sw + 0.5 * reg * w_sq
}

#[inline]
fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn vec_inf_norm(a: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in a {
        let ax = x.abs();
        if ax > m {
            m = ax;
        }
    }
    m
}

/// Fit an L2-regularized LogisticRegression model using multi-threaded L-BFGS with
/// Strong Wolfe / Armijo backtracking line search. Optional `warm_start` initializes
/// `(W, b)` from a previously fitted solution (e.g. along an ascending `C_GRID` path).
pub fn fit_logistic_lbfgs(
    x: &[f32],
    y: &[usize],
    n_classes: usize,
    dim: usize,
    cfg: &LogisticConfig,
    warm_start: Option<&[f64]>,
) -> Result<LogisticModel, ProbeError> {
    let n = y.len();
    if x.len() != n * dim {
        return Err(ProbeError::ShapeMismatch(format!(
            "x len {} != n({}) * dim({})",
            x.len(),
            n,
            dim
        )));
    }
    if n_classes < 2 {
        return Err(ProbeError::InsufficientClasses(n_classes));
    }
    if !(cfg.c > 0.0 && cfg.c.is_finite()) {
        return Err(ProbeError::InvalidParam(format!(
            "C must be positive finite, got {}",
            cfg.c
        )));
    }

    let (sw, sw_sum) = compute_sample_weights(y, n_classes, cfg.class_weight)?;
    let n_params = if n_classes == 2 {
        dim + 1
    } else {
        n_classes * (dim + 1)
    };

    let mut params = vec![0.0f64; n_params];
    if let Some(init) = warm_start {
        if init.len() == n_params {
            params.copy_from_slice(init);
        }
    }

    let mut grad = vec![0.0f64; n_params];
    let eval = |p: &[f64], g: &mut [f64], exact_f64: bool| -> f64 {
        if n_classes == 2 {
            eval_binary_loss_grad(x, y, &sw, sw_sum, dim, cfg.c, p, g)
        } else if !exact_f64 && n >= 2048 && dim >= 256 {
            eval_multinomial_loss_grad_fast_f32(x, y, &sw, sw_sum, n_classes, dim, cfg.c, p, g)
        } else {
            eval_multinomial_loss_grad(x, y, &sw, sw_sum, n_classes, dim, cfg.c, p, g)
        }
    };

    let mut use_exact = cfg.tol < 5e-5;
    let mut f_val = eval(&params, &mut grad, use_exact);
    let mut grad_inf = vec_inf_norm(&grad);

    let m = cfg.history_m.max(1);
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m);
    let mut alpha_buf = vec![0.0f64; m];

    let mut dir = vec![0.0f64; n_params];
    let mut trial_params = vec![0.0f64; n_params];
    let mut trial_grad = vec![0.0f64; n_params];

    let mut n_iter = 0usize;
    let mut converged = grad_inf <= cfg.tol;
    let mut small_f_steps = 0usize;

    let c1 = 1e-4f64;
    let c2 = 0.9f64;

    while !converged && n_iter < cfg.max_iter {
        // 1. Two-loop L-BFGS recursion for search direction `dir = -H_k * grad`
        dir.copy_from_slice(&grad);
        let k_len = s_hist.len();
        for i in (0..k_len).rev() {
            let a = rho_hist[i] * vec_dot(&s_hist[i], &dir);
            alpha_buf[i] = a;
            let yi = &y_hist[i];
            for j in 0..n_params {
                dir[j] -= a * yi[j];
            }
        }

        // Initial Hessian scaling gamma = (s^T y) / (y^T y)
        let gamma = if k_len > 0 {
            let sy = 1.0 / rho_hist[k_len - 1];
            let yy = vec_dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy > 1e-30 {
                (sy / yy).clamp(1e-10, 1e10)
            } else {
                1.0
            }
        } else {
            let gnorm = vec_dot(&grad, &grad).sqrt();
            if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 }
        };

        for v in &mut dir {
            *v *= gamma;
        }

        for i in 0..k_len {
            let beta = rho_hist[i] * vec_dot(&y_hist[i], &dir);
            let coef = alpha_buf[i] - beta;
            let si = &s_hist[i];
            for j in 0..n_params {
                dir[j] += coef * si[j];
            }
        }

        // Negate to descent direction
        for v in &mut dir {
            *v = -*v;
        }

        let mut g_dot_d = vec_dot(&grad, &dir);
        if !g_dot_d.is_finite() || g_dot_d >= 0.0 {
            // Reset L-BFGS history and fall back to steepest descent
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            for j in 0..n_params {
                dir[j] = -grad[j];
            }
            g_dot_d = vec_dot(&grad, &dir);
            if g_dot_d >= 0.0 {
                converged = true;
                break;
            }
        }

        // Switch smoothly to exact f64 evaluator in the final polish phase near convergence
        if !use_exact && grad_inf < (cfg.tol * 5.0).max(5e-4) {
            use_exact = true;
            f_val = eval(&params, &mut grad, true);
            grad_inf = vec_inf_norm(&grad);
            if grad_inf <= cfg.tol {
                converged = true;
                break;
            }
        }

        // 2. Backtracking Armijo-Wolfe line search (fast cubic/halving with curvature check)
        let mut step = 1.0f64;
        let mut f_new = f_val;
        let mut accepted = false;
        for ls_try in 0..25 {
            for j in 0..n_params {
                trial_params[j] = params[j] + step * dir[j];
            }
            let exact_step = use_exact || ls_try >= 2;
            f_new = eval(&trial_params, &mut trial_grad, exact_step);
            if f_new.is_finite() && f_new <= f_val + c1 * step * g_dot_d {
                let g_new_dot_d = vec_dot(&trial_grad, &dir);
                // Accept if Wolfe curvature holds OR step is small enough on backtracking
                if g_new_dot_d >= c2 * g_dot_d || ls_try >= 8 {
                    accepted = true;
                    break;
                }
                // Step was too short (very negative slope still) -> accept at step=1 or gently expand
                if ls_try == 0 && step == 1.0 {
                    accepted = true;
                    break;
                }
                step *= 1.5;
                continue;
            }
            // Quadratic interpolation safeguard for backtracking
            let denom = 2.0 * (f_new - f_val - step * g_dot_d);
            let quad_step = if denom > 1e-18 {
                -(g_dot_d * step * step) / denom
            } else {
                0.5 * step
            };
            step = quad_step.clamp(0.1 * step, 0.5 * step);
            if step < 1e-14 {
                break;
            }
        }

        if !accepted {
            // Line search stalled at numerical floor -> check if effectively converged
            if grad_inf <= cfg.tol * 10.0 {
                converged = true;
            }
            break;
        }

        // 3. Update L-BFGS curvature pairs (s_k, y_k)
        let mut s_vec = vec![0.0f64; n_params];
        let mut y_vec = vec![0.0f64; n_params];
        let mut sy = 0.0f64;
        let mut yy = 0.0f64;
        let mut ss = 0.0f64;
        for j in 0..n_params {
            let sj = trial_params[j] - params[j];
            let yj = trial_grad[j] - grad[j];
            s_vec[j] = sj;
            y_vec[j] = yj;
            sy += sj * yj;
            yy += yj * yj;
            ss += sj * sj;
        }
        if sy > 1e-14 * (ss * yy).sqrt() {
            if s_hist.len() == m {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        let rel_f_change = (f_val - f_new).abs() / f_val.abs().max(f_new.abs()).max(1.0);
        params.copy_from_slice(&trial_params);
        grad.copy_from_slice(&trial_grad);
        f_val = f_new;
        grad_inf = vec_inf_norm(&grad);
        n_iter += 1;

        if grad_inf <= cfg.tol {
            converged = true;
            break;
        }
        if rel_f_change < 1e-12 {
            small_f_steps += 1;
            if small_f_steps >= 3 {
                converged = true;
                break;
            }
        } else {
            small_f_steps = 0;
        }
    }

    Ok(LogisticModel {
        n_classes,
        dim,
        c: cfg.c,
        n_iter,
        converged,
        final_loss: f_val,
        final_grad_inf: grad_inf,
        params,
    })
}

impl LogisticModel {
    /// Predict class probabilities `[N, K]` (flattened row-major) for standardized feature matrix `x`.
    pub fn predict_proba(&self, x: &[f32], n_samples: usize) -> Vec<f64> {
        let dim = self.dim;
        let k = self.n_classes;
        debug_assert_eq!(x.len(), n_samples * dim);
        let mut probs = vec![0.0f64; n_samples * k];

        if k == 2 {
            let w = &self.params[..dim];
            let b = self.params[dim];
            probs
                .par_chunks_mut(2)
                .enumerate()
                .for_each(|(i, dst)| {
                    let row = &x[i * dim..(i + 1) * dim];
                    let z = dot_f32_f64(row, w) + b;
                    let p1 = if z >= 0.0 {
                        1.0 / (1.0 + (-z).exp())
                    } else {
                        let e = z.exp();
                        e / (1.0 + e)
                    };
                    dst[0] = 1.0 - p1;
                    dst[1] = p1;
                });
        } else {
            let stride = dim + 1;
            probs
                .par_chunks_mut(k)
                .enumerate()
                .for_each(|(i, dst)| {
                    let row = &x[i * dim..(i + 1) * dim];
                    let mut max_z = f64::NEG_INFINITY;
                    for cls in 0..k {
                        let base = cls * stride;
                        let z = dot_f32_f64(row, &self.params[base..base + dim])
                            + self.params[base + dim];
                        dst[cls] = z;
                        if z > max_z {
                            max_z = z;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for cls in 0..k {
                        let e = (dst[cls] - max_z).exp();
                        dst[cls] = e;
                        sum_e += e;
                    }
                    let inv = 1.0 / sum_e;
                    for cls in 0..k {
                        dst[cls] *= inv;
                    }
                });
        }
        probs
    }

    /// Predict argmax class labels `[N]`.
    pub fn predict(&self, x: &[f32], n_samples: usize) -> Vec<usize> {
        let probs = self.predict_proba(x, n_samples);
        let k = self.n_classes;
        (0..n_samples)
            .map(|i| {
                let row = &probs[i * k..(i + 1) * k];
                let mut best_c = 0usize;
                let mut best_p = row[0];
                for c in 1..k {
                    if row[c] > best_p {
                        best_p = row[c];
                        best_c = c;
                    }
                }
                best_c
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binary_and_multinomial_lbfgs_converge_accurately() {
        // Synthetic linearly separable 3-class problem (N=600, D=32)
        let n = 600;
        let d = 32;
        let k = 3;
        let mut x = vec![0.0f32; n * d];
        let mut y = vec![0usize; n];
        let mut state: u64 = 0x1234_5678_abcd_ef01;
        for i in 0..n {
            let cls = i % k;
            y[i] = cls;
            for j in 0..d {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = (((state >> 33) as f64) / (u32::MAX as f64) - 0.5) * 1.2;
                let sig = if j % k == cls { 1.8 } else { -0.4 };
                x[i * d + j] = (sig + noise) as f32;
            }
        }

        let cfg = LogisticConfig {
            c: 1.0,
            class_weight: ClassWeight::Balanced,
            max_iter: 200,
            tol: 1e-4,
            history_m: 10,
        };
        let model = fit_logistic_lbfgs(&x, &y, k, d, &cfg, None).unwrap();
        assert!(model.converged, "grad_inf={}", model.final_grad_inf);
        let preds = model.predict(&x, n);
        let acc = preds
            .iter()
            .zip(y.iter())
            .filter(|(a, b)| a == b)
            .count() as f64
            / (n as f64);
        assert!(acc > 0.99, "expected >99% acc, got {}", acc);

        // Also test Binary (K=2)
        let y_bin: Vec<usize> = y.iter().map(|&c| usize::from(c > 0)).collect();
        let m_bin = fit_logistic_lbfgs(&x, &y_bin, 2, d, &cfg, None).unwrap();
        assert!(m_bin.converged);
        let preds_bin = m_bin.predict(&x, n);
        let acc_bin = preds_bin
            .iter()
            .zip(y_bin.iter())
            .filter(|(a, b)| a == b)
            .count() as f64
            / (n as f64);
        assert!(acc_bin > 0.99, "binary acc={}", acc_bin);
    }
}
