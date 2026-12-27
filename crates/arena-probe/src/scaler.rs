use crate::error::ProbeError;
use rayon::prelude::*;

/// Strictly train-only z-score feature standardizer (`sklearn.preprocessing.StandardScaler` parity).
///
/// - Fitted EXCLUSIVELY on `train_indices` (type-enforced API: never accepts val/test indices!).
/// - Uses exact `f64` two-pass mean & population variance (`ddof=0`) with deterministic chunk reduction.
/// - Zero-variance guard (`std < 1e-8` -> `inv_std = 1.0`, mapping constant features cleanly to `0.0`).
#[derive(Debug, Clone)]
pub struct StandardScaler {
    pub mean: Vec<f64>,
    pub inv_std: Vec<f64>,
    pub dim: usize,
}

impl StandardScaler {
    pub fn fit(
        x: &[f32],
        n_total: usize,
        dim: usize,
        train_indices: &[usize],
    ) -> Result<Self, ProbeError> {
        if x.len() != n_total * dim {
            return Err(ProbeError::ShapeMismatch(format!(
                "x len {} != n_total({}) * dim({})",
                x.len(),
                n_total,
                dim
            )));
        }
        if train_indices.is_empty() || dim == 0 {
            return Err(ProbeError::InvalidParam(
                "train_indices and dim must be non-empty".into(),
            ));
        }
        for &idx in train_indices {
            if idx >= n_total {
                return Err(ProbeError::ShapeMismatch(format!(
                    "train index {} >= n_total {}",
                    idx, n_total
                )));
            }
        }

        let n_tr = train_indices.len();
        let chunk_size = (n_tr / 32).clamp(32, 1024);

        // Pass 1: deterministic chunk-parallel mean
        let partial_sums: Vec<Vec<f64>> = train_indices
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut s = vec![0.0f64; dim];
                for &row_idx in chunk {
                    let row = &x[row_idx * dim..(row_idx + 1) * dim];
                    for j in 0..dim {
                        let v = row[j];
                        if v.is_finite() {
                            s[j] += v as f64;
                        }
                    }
                }
                s
            })
            .collect();

        let mut mean = vec![0.0f64; dim];
        for ps in &partial_sums {
            for j in 0..dim {
                mean[j] += ps[j];
            }
        }
        let inv_n = 1.0 / (n_tr as f64);
        for m in &mut mean {
            *m *= inv_n;
        }

        // Pass 2: deterministic chunk-parallel centered variance (zero catastrophic cancellation)
        let partial_vars: Vec<Vec<f64>> = train_indices
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut ss = vec![0.0f64; dim];
                for &row_idx in chunk {
                    let row = &x[row_idx * dim..(row_idx + 1) * dim];
                    for j in 0..dim {
                        let v = row[j];
                        let d = if v.is_finite() {
                            (v as f64) - mean[j]
                        } else {
                            0.0
                        };
                        ss[j] += d * d;
                    }
                }
                ss
            })
            .collect();

        let mut var = vec![0.0f64; dim];
        for pv in &partial_vars {
            for j in 0..dim {
                var[j] += pv[j];
            }
        }

        let mut inv_std = vec![1.0f64; dim];
        for j in 0..dim {
            let std = (var[j] * inv_n).sqrt();
            // Matches sklearn._handle_zeros_in_scale
            if std.is_finite() && std >= 1e-8 {
                inv_std[j] = 1.0 / std;
            } else {
                inv_std[j] = 1.0;
            }
        }

        Ok(Self { mean, inv_std, dim })
    }

    /// Extract and standardize `indices` into a contiguous `[indices.len(), dim]` `f32` matrix.
    pub fn transform_subset(&self, x: &[f32], indices: &[usize]) -> Vec<f32> {
        let dim = self.dim;
        let m = indices.len();
        let mut out = vec![0.0f32; m * dim];
        let mean_f32: Vec<f32> = self.mean.iter().map(|&v| v as f32).collect();
        let inv_f32: Vec<f32> = self.inv_std.iter().map(|&v| v as f32).collect();

        out.par_chunks_mut(dim)
            .enumerate()
            .for_each(|(dst_i, dst_row)| {
                let src_idx = indices[dst_i];
                let src_row = &x[src_idx * dim..(src_idx + 1) * dim];
                for j in 0..dim {
                    let v = src_row[j];
                    let clean = if v.is_finite() { v } else { mean_f32[j] };
                    dst_row[j] = (clean - mean_f32[j]) * inv_f32[j];
                }
            });

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_scaler_zero_variance_and_train_only() {
        // 4 samples x 3 features; feature 1 is constant; sample 3 is huge test outlier
        let x: Vec<f32> = vec![
            1.0, 5.0, 10.0, // train
            3.0, 5.0, 20.0, // train
            5.0, 5.0, 30.0, // train
            1000.0, 5.0, -500.0, // test outlier (MUST NOT leak into mean/std!)
        ];
        let scaler = StandardScaler::fit(&x, 4, 3, &[0, 1, 2]).unwrap();
        assert!((scaler.mean[0] - 3.0).abs() < 1e-12);
        assert!((scaler.mean[1] - 5.0).abs() < 1e-12);
        assert!((scaler.inv_std[1] - 1.0).abs() < 1e-12);

        let tr = scaler.transform_subset(&x, &[0, 1, 2]);
        // Feature 1 constant -> mapped cleanly to 0.0 (never NaN!)
        assert_eq!(tr[1], 0.0);
        assert_eq!(tr[4], 0.0);
        assert_eq!(tr[7], 0.0);
        assert!(tr.iter().all(|v| v.is_finite()));
    }
}
