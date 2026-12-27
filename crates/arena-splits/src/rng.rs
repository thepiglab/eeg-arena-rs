/// Strictly deterministic PRNG seeded via Blake3 domain separation (zero global state).
/// Uses Xoshiro256** initialized from a 32-byte Blake3 digest for portable, reproducible shuffles.
#[derive(Debug, Clone)]
pub struct SplitRng {
    s: [u64; 4],
}

impl SplitRng {
    pub fn from_seed(domain: &str, seed: u64, salt: &str) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"arena-splits-rng-v1:");
        hasher.update(domain.as_bytes());
        hasher.update(b"|");
        hasher.update(&seed.to_le_bytes());
        hasher.update(b"|");
        hasher.update(salt.as_bytes());
        let digest = hasher.finalize();
        let b = digest.as_bytes();
        let mut s = [
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
            u64::from_le_bytes(b[24..32].try_into().unwrap()),
        ];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform integer in `0..bound` using Lemire's unbiased rejection sampling.
    pub fn gen_range(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % b) as usize;
            }
        }
    }

    /// Fisher-Yates deterministic in-place shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rng_determinism_and_domain_separation() {
        let mut r1 = SplitRng::from_seed("cs-folds", 42, "dataset-a");
        let mut r2 = SplitRng::from_seed("cs-folds", 42, "dataset-a");
        let mut r3 = SplitRng::from_seed("cs-folds", 42, "dataset-b");

        let mut a = (0..20).collect::<Vec<_>>();
        let mut b = (0..20).collect::<Vec<_>>();
        let mut c = (0..20).collect::<Vec<_>>();
        r1.shuffle(&mut a);
        r2.shuffle(&mut b);
        r3.shuffle(&mut c);

        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
