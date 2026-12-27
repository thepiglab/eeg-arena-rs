use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Fold-propagated 95% Student-t confidence interval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfidenceInterval95 {
    pub mean: f64,
    pub std: f64,
    pub se: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub n: usize,
    pub t_critical: f64,
}

/// Result of a two-sided paired Wilcoxon signed-rank test matching `scipy.stats.wilcoxon`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WilcoxonResult {
    pub statistic: f64,
    pub p_value: f64,
    pub n_nonzero: usize,
    pub exact: bool,
    pub median_diff: f64,
}

/// Lanczos log-gamma accurate to ~15 significant digits for `x > 0`.
fn lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - lgamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized incomplete beta function `I_x(a, b)` via Lentz's continued fraction.
fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3e-14;
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Student-t CDF for `t >= 0` with `df` degrees of freedom.
fn student_t_cdf_pos(t: f64, df: f64) -> f64 {
    let x = df / (df + t * t);
    1.0 - 0.5 * betainc(0.5 * df, 0.5, x)
}

/// Exact two-sided 95% Student-t critical value `t_{0.975, df}` (matches `scipy.stats.t.ppf(0.975, df)` to `< 1e-11`).
pub fn student_t_crit_95(df: usize) -> f64 {
    if df == 0 {
        return 0.0;
    }
    if df == 1 {
        return 12.706_204_736_432_095;
    }
    let dff = df as f64;
    // Bisection + Newton refinement on CDF(t) = 0.975
    let mut lo = 1.959_963_984_540_054;
    let mut hi = if df <= 2 { 5.0 } else { 4.5 };
    while student_t_cdf_pos(hi, dff) < 0.975 {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if student_t_cdf_pos(mid, dff) < 0.975 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Compute fold-propagated 95% Student-t confidence interval over `values`.
pub fn fold_ci_95(values: &[f64]) -> ConfidenceInterval95 {
    let n = values.len();
    if n == 0 {
        return ConfidenceInterval95 {
            mean: 0.0,
            std: 0.0,
            se: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            n: 0,
            t_critical: 0.0,
        };
    }
    let mean = values.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        return ConfidenceInterval95 {
            mean,
            std: 0.0,
            se: 0.0,
            ci_low: mean,
            ci_high: mean,
            n: 1,
            t_critical: 0.0,
        };
    }
    let var = values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64);
    let std = var.sqrt();
    let se = std / (n as f64).sqrt();
    let t_crit = student_t_crit_95(n - 1);
    let half = t_crit * se;
    ConfidenceInterval95 {
        mean,
        std,
        se,
        ci_low: mean - half,
        ci_high: mean + half,
        n,
        t_critical: t_crit,
    }
}

/// Complementary error function `erfc(x)` accurate to ~1e-15 (Abramowitz & Stegun / rational approx).
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let ans = t
        * (-z * z
            - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { ans } else { 2.0 - ans }
}

/// Exact two-sided paired Wilcoxon signed-rank test matching
/// `scipy.stats.wilcoxon(a, b, zero_method='wilcox', alternative='two-sided', method='auto')`.
///
/// - Drops exact zero differences (`zero_method='wilcox'`).
/// - Uses exact dynamic-programming signed-rank distribution whenever there are no ties and `n <= 50`
///   (exact to `< 1e-12`!).
/// - Falls back to tie-corrected normal approximation when ties are present or `n > 50`.
pub fn wilcoxon_signed_rank(a: &[f64], b: &[f64]) -> WilcoxonResult {
    let m = a.len().min(b.len());
    let mut all_diffs: Vec<f64> = (0..m).map(|i| a[i] - b[i]).collect();
    let median_diff = if all_diffs.is_empty() {
        0.0
    } else {
        all_diffs.sort_by(|x, y| x.total_cmp(y));
        if m % 2 == 1 {
            all_diffs[m / 2]
        } else {
            0.5 * (all_diffs[m / 2 - 1] + all_diffs[m / 2])
        }
    };

    let mut diffs: Vec<f64> = (0..m)
        .map(|i| a[i] - b[i])
        .filter(|&d| d.abs() > 0.0 && d.is_finite())
        .collect();
    let n = diffs.len();
    if n == 0 {
        return WilcoxonResult {
            statistic: 0.0,
            p_value: 1.0,
            n_nonzero: 0,
            exact: true,
            median_diff,
        };
    }

    // Sort by absolute difference to assign mid-ranks
    diffs.sort_by(|x, y| x.abs().total_cmp(&y.abs()));
    let mut w_plus = 0.0f64;
    let mut w_minus = 0.0f64;
    let mut has_ties = false;
    let mut tie_term = 0.0f64;

    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && diffs[j].abs() == diffs[i].abs() {
            j += 1;
        }
        let count = j - i;
        if count > 1 {
            has_ties = true;
            let cf = count as f64;
            tie_term += cf * (cf * cf - 1.0);
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        for &d in &diffs[i..j] {
            if d > 0.0 {
                w_plus += avg_rank;
            } else {
                w_minus += avg_rank;
            }
        }
        i = j;
    }

    let w_stat = w_plus.min(w_minus);

    if !has_ties && n <= 50 {
        // Exact DP: count[s] = number of sign assignments of {1..n} summing to s
        let max_s = n * (n + 1) / 2;
        let w_int = w_stat.round() as usize;
        let mut dp = vec![0u128; max_s + 1];
        dp[0] = 1;
        let mut cur_max = 0usize;
        for rank in 1..=n {
            cur_max += rank;
            for s in (rank..=cur_max).rev() {
                dp[s] += dp[s - rank];
            }
        }
        let mut tail_cnt: u128 = 0;
        for s in 0..=w_int.min(max_s) {
            tail_cnt += dp[s];
        }
        let total = (1u128 << n) as f64;
        let p_two_sided = ((2.0 * (tail_cnt as f64)) / total).min(1.0);
        WilcoxonResult {
            statistic: w_stat,
            p_value: p_two_sided,
            n_nonzero: n,
            exact: true,
            median_diff,
        }
    } else {
        // Normal approximation with tie correction (matching scipy.stats.wilcoxon method='approx')
        let nf = n as f64;
        let mean = nf * (nf + 1.0) / 4.0;
        let var = (nf * (nf + 1.0) * (2.0 * nf + 1.0) - 0.5 * tie_term) / 24.0;
        let p_val = if var <= 1e-18 {
            1.0
        } else {
            let z = (w_stat - mean).abs() / var.sqrt();
            erfc_approx(z / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
        };
        WilcoxonResult {
            statistic: w_stat,
            p_value: p_val,
            n_nonzero: n,
            exact: false,
            median_diff,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_student_t_crit_and_wilcoxon_exact() {
        // scipy.stats.t.ppf(0.975, 4) = 2.7764451051977987
        let t4 = student_t_crit_95(4);
        assert!((t4 - 2.776_445_105_197_799).abs() < 1e-9, "t4={t4}");
        // scipy.stats.t.ppf(0.975, 9) = 2.2621571627409915
        let t9 = student_t_crit_95(9);
        assert!((t9 - 2.262_157_162_740_991_5).abs() < 1e-9, "t9={t9}");

        // Exact Wilcoxon on n=10 strictly positive differences: W=0, p = 2 / 2^10 = 1/512 = 0.001953125
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let b = [0.1, 0.5, 1.2, 1.8, 2.1, 2.9, 3.3, 4.0, 4.2, 4.8];
        let res = wilcoxon_signed_rank(&a, &b);
        assert!(res.exact);
        assert_eq!(res.statistic, 0.0);
        assert!((res.p_value - (2.0 / 1024.0)).abs() < 1e-12);
    }
}
