use crate::error::ProbeError;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Fitted L2 Ridge Regression model (`min_w ||Xw + b - y||_2^2 + alpha * ||w||_2^2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RidgeModel {
    pub dim: usize,
    pub alpha: f64,
    pub weights: Vec<f64>,
    pub intercept: f64,
}

impl RidgeModel {
    pub fn predict(&self, x: &[f32], n_samples: usize) -> Vec<f64> {
        let d = self.dim;
        debug_assert_eq!(x.len(), n_samples * d);
        (0..n_samples)
            .into_par_iter()
            .map(|i| {
                let row = &x[i * d..(i + 1) * d];
                let mut s = self.intercept;
                for j in 0..d {
                    s += (row[j] as f64) * self.weights[j];
                }
                s
            })
            .collect()
    }
}

/// In-place Cholesky factorization `A = L L^T` for symmetric positive-definite `n x n` row-major matrix,
/// followed by forward/backward triangular solve `A x = b`.
fn cholesky_solve(a_in: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, ProbeError> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a_in[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-18 || !sum.is_finite() {
                    return Err(ProbeError::LinearAlgebra(format!(
                        "Cholesky non-SPD pivot {} at row {}",
                        sum, i
                    )));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward solve L y = b
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }

    // Backward solve L^T x = y
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    Ok(x)
}

/// Fit Ridge Regression over an entire `alpha_grid` simultaneously, reusing the centered Gram
/// matrix (`X_c^T X_c` primal when `D <= N`, or Woodbury dual `X_c X_c^T` when `N < D`, or
/// multi-threaded Conjugate Gradient when `min(N, D) > 4096`).
pub fn fit_ridge_grid(
    x: &[f32],
    y: &[f64],
    dim: usize,
    alpha_grid: &[f64],
) -> Result<Vec<RidgeModel>, ProbeError> {
    let n = y.len();
    if x.len() != n * dim {
        return Err(ProbeError::ShapeMismatch(format!(
            "x len {} != n({}) * dim({})",
            x.len(),
            n,
            dim
        )));
    }
    if n == 0 || dim == 0 || alpha_grid.is_empty() {
        return Err(ProbeError::InvalidParam("empty input or alpha_grid".into()));
    }

    // Compute exact column means of X and mean of y
    let y_mean = y.iter().copied().sum::<f64>() / (n as f64);
    let yc: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();

    let mut x_mean = vec![0.0f64; dim];
    for i in 0..n {
        let row = &x[i * dim..(i + 1) * dim];
        for j in 0..dim {
            x_mean[j] += row[j] as f64;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for m in &mut x_mean {
        *m *= inv_n;
    }

    // Center X into f64 buffer for exact closed-form linear algebra
    let mut xc = vec![0.0f64; n * dim];
    xc.par_chunks_mut(dim).enumerate().for_each(|(i, dst)| {
        let row = &x[i * dim..(i + 1) * dim];
        for j in 0..dim {
            dst[j] = (row[j] as f64) - x_mean[j];
        }
    });

    const MAX_CHOLESKY_DIM: usize = 4096;

    if dim <= n && dim <= MAX_CHOLESKY_DIM {
        // Primal closed-form: G = X_c^T X_c [D x D], rhs = X_c^T y_c [D]
        let gram_rows: Vec<Vec<f64>> = (0..dim)
            .into_par_iter()
            .map(|r| {
                let mut gr = vec![0.0f64; dim];
                for i in 0..n {
                    let xir = xc[i * dim + r];
                    let row = &xc[i * dim..(i + 1) * dim];
                    for c in r..dim {
                        gr[c] += xir * row[c];
                    }
                }
                gr
            })
            .collect();

        let mut gram = vec![0.0f64; dim * dim];
        for r in 0..dim {
            for c in r..dim {
                let v = gram_rows[r][c];
                gram[r * dim + c] = v;
                gram[c * dim + r] = v;
            }
        }

        let mut rhs = vec![0.0f64; dim];
        for i in 0..n {
            let yi = yc[i];
            let row = &xc[i * dim..(i + 1) * dim];
            for j in 0..dim {
                rhs[j] += row[j] * yi;
            }
        }

        let mut models = Vec::with_capacity(alpha_grid.len());
        for &alpha in alpha_grid {
            let mut a = gram.clone();
            for j in 0..dim {
                a[j * dim + j] += alpha.max(1e-12);
            }
            let w = cholesky_solve(&a, &rhs, dim)?;
            let mut dot_xm = 0.0f64;
            for j in 0..dim {
                dot_xm += x_mean[j] * w[j];
            }
            models.push(RidgeModel {
                dim,
                alpha,
                weights: w,
                intercept: y_mean - dot_xm,
            });
        }
        Ok(models)
    } else if n < dim && n <= MAX_CHOLESKY_DIM {
        // Dual Woodbury closed-form: K = X_c X_c^T [N x N], (K + alpha*I) u = y_c, w = X_c^T u
        let kernel_rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|r| {
                let mut kr = vec![0.0f64; n];
                let row_r = &xc[r * dim..(r + 1) * dim];
                for c in r..n {
                    let row_c = &xc[c * dim..(c + 1) * dim];
                    let mut s = 0.0f64;
                    for j in 0..dim {
                        s += row_r[j] * row_c[j];
                    }
                    kr[c] = s;
                }
                kr
            })
            .collect();

        let mut kernel = vec![0.0f64; n * n];
        for r in 0..n {
            for c in r..n {
                let v = kernel_rows[r][c];
                kernel[r * n + c] = v;
                kernel[c * n + r] = v;
            }
        }

        let mut models = Vec::with_capacity(alpha_grid.len());
        for &alpha in alpha_grid {
            let mut a = kernel.clone();
            for i in 0..n {
                a[i * n + i] += alpha.max(1e-12);
            }
            let u = cholesky_solve(&a, &yc, n)?;
            let mut w = vec![0.0f64; dim];
            for i in 0..n {
                let ui = u[i];
                let row = &xc[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    w[j] += row[j] * ui;
                }
            }
            let mut dot_xm = 0.0f64;
            for j in 0..dim {
                dot_xm += x_mean[j] * w[j];
            }
            models.push(RidgeModel {
                dim,
                alpha,
                weights: w,
                intercept: y_mean - dot_xm,
            });
        }
        Ok(models)
    } else {
        // Large-scale Conjugate Gradient solver: solves (X_c^T X_c + alpha*I) w = X_c^T y_c
        let mut rhs = vec![0.0f64; dim];
        for i in 0..n {
            let yi = yc[i];
            let row = &xc[i * dim..(i + 1) * dim];
            for j in 0..dim {
                rhs[j] += row[j] * yi;
            }
        }

        let mut models = Vec::with_capacity(alpha_grid.len());
        for &alpha in alpha_grid {
            let mut w = vec![0.0f64; dim];
            let mut r = rhs.clone();
            let mut p = r.clone();
            let mut rs_old: f64 = r.iter().map(|v| v * v).sum();
            let tol_sq = 1e-12 * rs_old.max(1.0);

            for _iter in 0..500 {
                if rs_old <= tol_sq {
                    break;
                }
                // ap = X_c^T (X_c p) + alpha * p
                let xp: Vec<f64> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let row = &xc[i * dim..(i + 1) * dim];
                        let mut s = 0.0f64;
                        for j in 0..dim {
                            s += row[j] * p[j];
                        }
                        s
                    })
                    .collect();

                let chunk_rows = (n / 16).clamp(32, 512);
                let partial_ap: Vec<Vec<f64>> = (0..n)
                    .step_by(chunk_rows)
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|start| {
                        let end = (start + chunk_rows).min(n);
                        let mut loc = vec![0.0f64; dim];
                        for i in start..end {
                            let xpi = xp[i];
                            let row = &xc[i * dim..(i + 1) * dim];
                            for j in 0..dim {
                                loc[j] += row[j] * xpi;
                            }
                        }
                        loc
                    })
                    .collect();

                let mut ap = vec![0.0f64; dim];
                for loc in &partial_ap {
                    for j in 0..dim {
                        ap[j] += loc[j];
                    }
                }
                for j in 0..dim {
                    ap[j] += alpha * p[j];
                }

                let p_ap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
                if p_ap <= 1e-30 {
                    break;
                }
                let step = rs_old / p_ap;
                let mut rs_new = 0.0f64;
                for j in 0..dim {
                    w[j] += step * p[j];
                    r[j] -= step * ap[j];
                    rs_new += r[j] * r[j];
                }
                let beta = rs_new / rs_old;
                for j in 0..dim {
                    p[j] = r[j] + beta * p[j];
                }
                rs_old = rs_new;
            }

            let mut dot_xm = 0.0f64;
            for j in 0..dim {
                dot_xm += x_mean[j] * w[j];
            }
            models.push(RidgeModel {
                dim,
                alpha,
                weights: w,
                intercept: y_mean - dot_xm,
            });
        }
        Ok(models)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ridge_primal_and_dual_match_exact() {
        // Test both N > D (primal) and N < D (dual Woodbury)
        for &(n, d) in &[(80usize, 12usize), (20usize, 60usize)] {
            let mut x = vec![0.0f32; n * d];
            let mut true_w = vec![0.0f64; d];
            let mut st: u64 = 987654321;
            for j in 0..d {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                true_w[j] = (((st >> 33) as f64) / (u32::MAX as f64) - 0.5) * 2.0;
            }
            let mut y = vec![0.0f64; n];
            for i in 0..n {
                let mut acc = 3.25f64;
                for j in 0..d {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let v = (((st >> 33) as f64) / (u32::MAX as f64) - 0.5) * 2.0;
                    x[i * d + j] = v as f32;
                    acc += v * true_w[j];
                }
                y[i] = acc;
            }
            let models = fit_ridge_grid(&x, &y, d, &[1e-4, 1.0]).unwrap();
            let pred = models[0].predict(&x, n);
            let mse: f64 = pred
                .iter()
                .zip(y.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / (n as f64);
            assert!(mse < 1e-4, "n={} d={} mse={}", n, d, mse);
        }
    }
}
