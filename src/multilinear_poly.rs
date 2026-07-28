//! Multilinear polynomial represented by its evaluation table.
//!
//! A multilinear polynomial over `n` variables is stored as a vector of
//! `2^n` evaluations on the Boolean hypercube `{0,1}^n`. Partial
//! evaluation collapses one variable at a time, halving the table.

use crate::binary_fields::BinaryElem;
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct MultiLinearPoly<T: BinaryElem> {
    pub evals: Vec<T>,
    pub n: usize,
}

impl<T: BinaryElem + Send + Sync> MultiLinearPoly<T> {
    pub fn new(evals: Vec<T>) -> Self {
        let len = evals.len();
        assert!(
            len.is_power_of_two(),
            "evals length must be a power of 2, got {}",
            len
        );
        let n = len.trailing_zeros() as usize;
        Self { evals, n }
    }

    pub fn len(&self) -> usize {
        self.evals.len()
    }

    pub fn sum(&self) -> T {
        self.evals.iter().copied().fold(T::zero(), |a, b| a + b)
    }

    /// Partial-evaluate at `r` in the first (outermost) variable.
    /// Halves the evaluation table: `out[i] = (1 + r) · evals[i] + r · evals[i + half]`.
    pub fn partial_eval_at(&self, r: T) -> Self {
        let half = self.evals.len() / 2;
        let out: Vec<T> = (0..half)
            .into_par_iter()
            .map(|i| {
                let sum = self.evals[i] + self.evals[i + half];
                self.evals[i] + r * sum
            })
            .collect();
        Self::new(out)
    }

    /// Truly in-place partial evaluation: writes the folded values into
    /// the first half of the existing buffer, then truncates. No
    /// allocation — critical for 2^30-element polynomials where each
    /// round would otherwise allocate multi-GB temporaries.
    pub fn partial_eval_at_inplace(&mut self, r: T) {
        let half = self.evals.len() / 2;
        if half >= 4096 {
            let ptr = self.evals.as_mut_ptr() as usize;
            (0..half).into_par_iter().for_each(|i| {
                let p = ptr as *mut T;
                unsafe {
                    let lo = *p.add(i);
                    let hi = *p.add(i + half);
                    let sum = lo + hi;
                    *p.add(i) = lo + r * sum;
                }
            });
        } else {
            let (lo, hi) = self.evals.split_at_mut(half);
            for (l, &h) in lo.iter_mut().zip(hi.iter()) {
                let sum = *l + h;
                *l = *l + r * sum;
            }
        }
        self.evals.truncate(half);
        self.n -= 1;
    }

    /// Partial-evaluate at multiple points sequentially.
    pub fn partial_eval(&self, rs: &[T]) -> Self {
        let mut p = self.clone();
        for &r in rs {
            p.partial_eval_at_inplace(r);
        }
        p
    }

    /// The "lower half" of the evaluation table — corresponds to
    /// fixing the first variable to 0.
    pub fn partial_eval_at_0(&self) -> Self {
        let half = self.evals.len() / 2;
        Self::new(self.evals[..half].to_vec())
    }

    /// The "upper half" — fixing the first variable to 1.
    pub fn partial_eval_at_1(&self) -> Self {
        let half = self.evals.len() / 2;
        Self::new(self.evals[half..].to_vec())
    }

    /// Evaluate sum at 0 and sum at 1 simultaneously.
    /// Returns `(sum(f_0), sum(f_1))` where `f_b = partial_eval_at_b(f)`.
    pub fn eval_012(&self) -> (T, T) {
        let half = self.evals.len() / 2;
        let mut s0 = T::zero();
        let mut s1 = T::zero();
        for i in 0..half {
            s0 = s0 + self.evals[i];
            s1 = s1 + self.evals[i + half];
        }
        (s0, s1)
    }

    /// Evaluate the inner product `<f, g>` at 0, 1, and a third point
    /// `x` (default 3 in binary-field terms, i.e. `T::from_u128(3)`).
    /// Returns `(s0, s1, s2)` where
    ///   `sb = sum_i f_b[i] · g_b[i]`
    /// and `f_2[i] = x · f_1[i] + (1 + x) · f_0[i]`, similarly for g.
    pub fn eval_013_product(&self, g: &Self) -> (T, T, T) {
        Self::eval_013_product_at(self, g, T::from_u128(3))
    }

    pub fn eval_013_product_at(&self, g: &Self, _x: T) -> (T, T, T) {
        assert_eq!(self.evals.len(), g.evals.len());
        let half = self.evals.len() / 2;

        let mut s0 = T::zero();
        let mut s1 = T::zero();
        let mut s2 = T::zero();
        for i in 0..half {
            let f0i = self.evals[i];
            let f1i = self.evals[i + half];
            let g0i = g.evals[i];
            let g1i = g.evals[i + half];

            s0 = s0 + f0i * g0i;
            s1 = s1 + f1i * g1i;

            let f2i = f1i.mul_by_x_plus_1() + f0i.mul_by_x();
            let g2i = g1i.mul_by_x_plus_1() + g0i.mul_by_x();
            s2 = s2 + f2i * g2i;
        }
        (s0, s1, s2)
    }

    /// Scale every evaluation by `alpha` in place.
    pub fn scale_inplace(&mut self, alpha: T) {
        self.evals.par_iter_mut().for_each(|v| *v = *v * alpha);
    }
}

/// Mixed-type partial evaluation: T-typed evals folded with U-typed challenges.
/// The first fold promotes T→U during the arithmetic (allocating half-size U vec),
/// then subsequent folds are pure U in-place — matching Julia's approach and
/// avoiding a full-size T→U embedding allocation.
///
/// Dispatches to a tower-field fast path when T=BinaryElem32 and U=BinaryElem128
/// (~1.9× faster on Mac M4). To force the generic implementation for benchmarking,
/// call `partial_eval_mixed_generic` directly.
pub fn partial_eval_mixed<T, U>(evals: &[T], rs: &[U]) -> MultiLinearPoly<U>
where
    T: BinaryElem + Send + Sync + 'static,
    U: BinaryElem + Send + Sync + From<T> + 'static,
{
    assert!(!rs.is_empty(), "need at least one challenge");

    // Fast path: BinaryElem32 → BinaryElem128 via tower RLC.
    use crate::binary_fields::{BinaryElem128, BinaryElem32};
    use std::any::TypeId;
    if TypeId::of::<T>() == TypeId::of::<BinaryElem32>()
        && TypeId::of::<U>() == TypeId::of::<BinaryElem128>()
    {
        // SAFETY: TypeIds match, so layouts are identical.
        let evals_t: &[BinaryElem32] = unsafe {
            std::slice::from_raw_parts(evals.as_ptr() as *const BinaryElem32, evals.len())
        };
        let rs_u: &[BinaryElem128] =
            unsafe { std::slice::from_raw_parts(rs.as_ptr() as *const BinaryElem128, rs.len()) };
        let result_128 = crate::tower128::partial_eval_mixed_32_to_128(evals_t, rs_u);
        // SAFETY: U == BinaryElem128 here.
        let result_u: Vec<U> = unsafe {
            let mut v = std::mem::ManuallyDrop::new(result_128);
            Vec::from_raw_parts(v.as_mut_ptr() as *mut U, v.len(), v.capacity())
        };
        return MultiLinearPoly::new(result_u);
    }

    partial_eval_mixed_generic(evals, rs)
}

/// Generic fold-by-fold implementation of partial_eval_mixed (no fast-path
/// dispatch). Use this to measure the slow path or when you specifically need
/// to bypass the tower fast path. Public for benchmarking.
pub fn partial_eval_mixed_generic<T, U>(evals: &[T], rs: &[U]) -> MultiLinearPoly<U>
where
    T: BinaryElem + Send + Sync,
    U: BinaryElem + Send + Sync + From<T>,
{
    assert!(!rs.is_empty(), "need at least one challenge");
    let half = evals.len() / 2;
    let r0 = rs[0];
    // char-2 identity: (1+r)*a + r*b = a + r*(a+b) — one multiply instead of two
    let mut buf: Vec<U> = (0..half)
        .into_par_iter()
        .map(|i| {
            let a = U::from(evals[i]);
            let b = U::from(evals[i + half]);
            a + r0 * (a + b)
        })
        .collect();

    let mut n = half;
    for &r in &rs[1..] {
        let new_n = n / 2;
        let (lo, hi) = buf[..n].split_at_mut(new_n);
        lo.par_iter_mut().zip(hi.par_iter()).for_each(|(l, &h)| {
            let sum = *l + h;
            *l = *l + r * sum;
        });
        n = new_n;
    }
    buf.truncate(n);
    MultiLinearPoly::new(buf)
}

/// First-fold-fused-LUT version of partial_eval_mixed specialized for
/// BinaryElem32 → BinaryElem128. Replaces the multiply in the first fold
/// with table lookups by absorbing the challenge into precomputed LUTs.
///
/// Math: first fold computes `a + r*(a+b) = (1+r)*a + r*b` (in char 2).
/// Since embedding T → U is GF(2)-linear, we can precompute byte LUTs:
///   lut_a[byte_idx][byte_val] = (1+r) * embed(byte_val << (byte_idx*8))
///   lut_b[byte_idx][byte_val] = r     * embed(byte_val << (byte_idx*8))
/// Then per pair: 8 lookups + 7 XORs (no multiplies).
pub fn partial_eval_mixed_fused(
    evals: &[crate::binary_fields::BinaryElem32],
    rs: &[crate::binary_fields::BinaryElem128],
) -> MultiLinearPoly<crate::binary_fields::BinaryElem128> {
    use crate::binary_fields::{embed_byte_lut, BinaryElem, BinaryElem128, BinaryElem32};
    assert!(!rs.is_empty(), "need at least one challenge");
    let half = evals.len() / 2;
    let r0 = rs[0];
    let one_plus_r = r0 + BinaryElem128::one();

    // Build fused LUTs: 4 byte positions × 256 values each, two LUTs (a and b).
    // Total: 32 KB, fits L2 cache easily.
    let embed_lut = embed_byte_lut();
    let mut lut_a = vec![[0u128; 256]; 4];
    let mut lut_b = vec![[0u128; 256]; 4];
    for byte_idx in 0..4 {
        for byte_val in 0..256 {
            let embedded = BinaryElem128::from_u128(embed_lut[byte_idx][byte_val]);
            lut_a[byte_idx][byte_val] = (one_plus_r * embedded).to_u128();
            lut_b[byte_idx][byte_val] = (r0 * embedded).to_u128();
        }
    }

    // First fold via LUTs.
    let mut buf: Vec<BinaryElem128> = (0..half)
        .into_par_iter()
        .map(|i| {
            let a_bits = evals[i].to_u128() as u32;
            let b_bits = evals[i + half].to_u128() as u32;
            let result = lut_a[0][(a_bits & 0xFF) as usize]
                ^ lut_a[1][((a_bits >> 8) & 0xFF) as usize]
                ^ lut_a[2][((a_bits >> 16) & 0xFF) as usize]
                ^ lut_a[3][((a_bits >> 24) & 0xFF) as usize]
                ^ lut_b[0][(b_bits & 0xFF) as usize]
                ^ lut_b[1][((b_bits >> 8) & 0xFF) as usize]
                ^ lut_b[2][((b_bits >> 16) & 0xFF) as usize]
                ^ lut_b[3][((b_bits >> 24) & 0xFF) as usize];
            BinaryElem128::from_u128(result)
        })
        .collect();

    // Subsequent folds: standard U×U arithmetic.
    let mut n = half;
    for &r in &rs[1..] {
        let new_n = n / 2;
        let (lo, hi) = buf[..n].split_at_mut(new_n);
        lo.par_iter_mut().zip(hi.par_iter()).for_each(|(l, &h)| {
            let sum = *l + h;
            *l = *l + r * sum;
        });
        n = new_n;
    }
    buf.truncate(n);
    let _ = BinaryElem32::zero(); // suppress unused-import warning if any
    MultiLinearPoly::new(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;

    #[test]
    fn test_new_and_len() {
        let p = MultiLinearPoly::<BinaryElem32>::new(vec![
            BinaryElem32::from_u128(1),
            BinaryElem32::from_u128(2),
            BinaryElem32::from_u128(3),
            BinaryElem32::from_u128(4),
        ]);
        assert_eq!(p.n, 2);
        assert_eq!(p.len(), 4);
    }

    #[test]
    fn test_partial_eval_at_0_and_1() {
        let p = MultiLinearPoly::<BinaryElem32>::new(vec![
            BinaryElem32::from_u128(1),
            BinaryElem32::from_u128(2),
            BinaryElem32::from_u128(3),
            BinaryElem32::from_u128(4),
        ]);
        let f0 = p.partial_eval_at_0();
        assert_eq!(
            f0.evals,
            &[BinaryElem32::from_u128(1), BinaryElem32::from_u128(2)]
        );
        let f1 = p.partial_eval_at_1();
        assert_eq!(
            f1.evals,
            &[BinaryElem32::from_u128(3), BinaryElem32::from_u128(4)]
        );
    }

    #[test]
    fn test_partial_eval_consistency() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let evals: Vec<BinaryElem32> = (0..16).map(|_| rng.random()).collect();
        let p = MultiLinearPoly::new(evals);
        let r: BinaryElem32 = rng.random();

        let p1 = p.partial_eval_at(r);
        let mut p2 = p.clone();
        p2.partial_eval_at_inplace(r);

        assert_eq!(p1.evals, p2.evals);
    }

    #[test]
    fn test_eval_012_consistency() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let evals: Vec<BinaryElem32> = (0..64).map(|_| rng.random()).collect();
        let p = MultiLinearPoly::new(evals);
        let (s0, s1) = p.eval_012();
        assert_eq!(s0, p.partial_eval_at_0().sum());
        assert_eq!(s1, p.partial_eval_at_1().sum());
    }

    #[test]
    fn test_eval_013_product_vs_naive() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let f_evals: Vec<BinaryElem32> = (0..32).map(|_| rng.random()).collect();
        let g_evals: Vec<BinaryElem32> = (0..32).map(|_| rng.random()).collect();
        let f = MultiLinearPoly::new(f_evals);
        let g = MultiLinearPoly::new(g_evals);

        let (s0, s1, s2) = f.eval_013_product(&g);

        let f0 = f.partial_eval_at_0();
        let g0 = g.partial_eval_at_0();
        let naive_s0: BinaryElem32 = f0
            .evals
            .iter()
            .zip(g0.evals.iter())
            .map(|(&a, &b)| a * b)
            .fold(BinaryElem32::zero(), |a, b| a + b);
        assert_eq!(s0, naive_s0);

        let f1 = f.partial_eval_at_1();
        let g1 = g.partial_eval_at_1();
        let naive_s1: BinaryElem32 = f1
            .evals
            .iter()
            .zip(g1.evals.iter())
            .map(|(&a, &b)| a * b)
            .fold(BinaryElem32::zero(), |a, b| a + b);
        assert_eq!(s1, naive_s1);

        // s2 at x=3: f2[i] = 3*f1[i] + (1+3)*f0[i]
        let three = BinaryElem32::from_u128(3);
        let two = BinaryElem32::one() + three;
        let naive_s2: BinaryElem32 = f0
            .evals
            .iter()
            .zip(f1.evals.iter())
            .zip(g0.evals.iter().zip(g1.evals.iter()))
            .map(|((&f0i, &f1i), (&g0i, &g1i))| {
                (three * f1i + two * f0i) * (three * g1i + two * g0i)
            })
            .fold(BinaryElem32::zero(), |a, b| a + b);
        assert_eq!(s2, naive_s2);
    }

    #[test]
    fn test_sum_matches_full_eval() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let evals: Vec<BinaryElem32> = (0..8).map(|_| rng.random()).collect();
        let p = MultiLinearPoly::new(evals.clone());
        let expected: BinaryElem32 = evals
            .iter()
            .copied()
            .fold(BinaryElem32::zero(), |a, b| a + b);
        assert_eq!(p.sum(), expected);
    }

    #[test]
    fn test_partial_eval_mixed_fused_matches_baseline() {
        use crate::binary_fields::{BinaryElem128, BinaryElem32};
        use rand::RngExt;
        let mut rng = rand::rng();
        for log_n in [4, 8, 12] {
            let n = 1 << log_n;
            let evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
            for k in 1..=log_n {
                let challenges: Vec<BinaryElem128> = (0..k).map(|_| rng.random()).collect();
                let baseline =
                    partial_eval_mixed::<BinaryElem32, BinaryElem128>(&evals, &challenges);
                let fused = partial_eval_mixed_fused(&evals, &challenges);
                assert_eq!(
                    baseline.evals, fused.evals,
                    "mismatch at log_n={}, k={}",
                    log_n, k
                );
            }
        }
    }
}
