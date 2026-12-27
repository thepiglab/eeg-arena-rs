use std::f64::consts::PI;

/// Lightweight complex number for pure-Rust FFT and pole/zero math.
#[derive(Debug, Clone, Copy, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    pub fn div(self, o: Self) -> Self {
        let d = o.norm_sq().max(1e-30);
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.norm();
        let re = ((r + self.re).max(0.0) * 0.5).sqrt();
        let im = ((r - self.re).max(0.0) * 0.5).sqrt();
        Self::new(re, if self.im < 0.0 { -im } else { im })
    }
}

/// In-place iterative radix-2 Cooley-Tukey FFT (`buf.len()` must be a power of 2).
pub fn fft_radix2_inplace(buf: &mut [C64]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Butterfly stages
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / (len as f64);
        let wlen = C64::new(ang.cos(), ang.sin());
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let mut w = C64::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half].mul(w);
                buf[i + k] = u.add(v);
                buf[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Compute one-sided Hann-windowed Welch PSD `(freqs_hz, psd)` for a real signal `x`.
/// Uses 50%-overlapping Hann segments (segment length chosen as power of 2 up to `min(n, 4*sfreq)`
/// for clean ~0.5–1.0 Hz spectral resolution).
pub fn welch_psd_real(x: &[f64], sfreq: f64) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    if n < 8 || sfreq <= 0.0 {
        return (Vec::new(), Vec::new());
    }

    // Choose nperseg as power of 2 aiming for <= 0.5 Hz bin spacing when possible
    let desired = ((2.0 * sfreq).round() as usize).clamp(64, 4096);
    let mut nperseg = 1usize;
    while nperseg < desired && (nperseg << 1) <= n {
        nperseg <<= 1;
    }
    let nfft = if nperseg < 256 {
        // Zero-pad short signals to >= 256 (or next power of 2 >= n) for finer bin resolution
        n.next_power_of_two().max(256)
    } else {
        nperseg
    };
    let nseg = n.min(nperseg);
    let step = (nseg / 2).max(1);

    // Precompute Hann window and normalization
    let mut win = vec![0.0f64; nseg];
    let mut win_norm = 0.0f64;
    for i in 0..nseg {
        let w = if nseg > 1 {
            0.5 * (1.0 - (2.0 * PI * (i as f64) / ((nseg - 1) as f64)).cos())
        } else {
            1.0
        };
        win[i] = w;
        win_norm += w * w;
    }
    let scale = 1.0 / (sfreq * win_norm.max(1e-30));

    let n_bins = nfft / 2 + 1;
    let mut psd = vec![0.0f64; n_bins];
    let mut buf = vec![C64::default(); nfft];

    let mut seg_count = 0usize;
    let mut start = 0usize;
    loop {
        let end = (start + nseg).min(n);
        let seg_len = end - start;
        if seg_len < 4 {
            break;
        }
        let mut mean = 0.0f64;
        for &v in &x[start..end] {
            mean += v;
        }
        mean /= seg_len as f64;

        for b in buf.iter_mut() {
            *b = C64::default();
        }
        for i in 0..seg_len {
            buf[i] = C64::new((x[start + i] - mean) * win[i], 0.0);
        }

        fft_radix2_inplace(&mut buf);

        for k in 0..n_bins {
            let mut p = buf[k].norm_sq() * scale;
            if k > 0 && k < n_bins - 1 {
                p *= 2.0; // one-sided PSD doubling
            }
            psd[k] += p;
        }
        seg_count += 1;

        if end >= n {
            break;
        }
        start += step;
        if start + nseg > n {
            break;
        }
    }

    if seg_count > 1 {
        let inv = 1.0 / (seg_count as f64);
        for p in psd.iter_mut() {
            *p *= inv;
        }
    }

    let df = sfreq / (nfft as f64);
    let freqs: Vec<f64> = (0..n_bins).map(|k| (k as f64) * df).collect();
    (freqs, psd)
}
