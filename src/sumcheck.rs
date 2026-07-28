//! Sumcheck protocol for multilinear inner-product claims.
//!
//! Implements the basic sum-check and double sum-check (inner-product
//! claim) protocols, plus the Ligerito-specific stateful prover and
//! verifier instances that support fold / introduce_new / glue
//! operations for the multi-round IOP.

use crate::binary_fields::BinaryElem;
use crate::multilinear_poly::MultiLinearPoly;

// =====================================================================
// Quadratic polynomial: aX² + bX + c over a binary field.
// =====================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadraticEvals<T: BinaryElem> {
    pub e0: T,
    pub e1: T,
    pub e2: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadraticPoly<T: BinaryElem> {
    pub a: T,
    pub b: T,
    pub c: T,
}

impl<T: BinaryElem> QuadraticPoly<T> {
    /// Interpolate `aX² + bX + c` from evaluations at 0, 1, and `x`
    /// (default `x = 3` in the binary field).
    pub fn from_evals(at0: T, at1: T, atx: T, x: T) -> Self {
        let numerator = atx + at0 + x * (at1 + at0);
        let denominator = x * x + x;
        let a = numerator * denominator.inv();
        let b = at1 + at0 + a;
        let c = at0;
        Self { a, b, c }
    }

    pub fn from_evals_default(at0: T, at1: T, atx: T) -> Self {
        Self::from_evals(at0, at1, atx, T::from_u128(3))
    }

    pub fn eval(&self, r: T) -> T {
        self.a * r * r + self.b * r + self.c
    }

    /// Fold two quadratic polynomials: `p1 + alpha · p2`.
    pub fn fold(p1: &Self, p2: &Self, alpha: T) -> Self {
        Self {
            a: p1.a + alpha * p2.a,
            b: p1.b + alpha * p2.b,
            c: p1.c + alpha * p2.c,
        }
    }
}

// =====================================================================
// Basic sum-check prover / verifier (single polynomial, no products).
// =====================================================================

/// Run the basic sum-check protocol for `sum_i f(i) = claimed_sum`.
/// Returns `(transcript, random_challenges)`.
#[cfg(test)]
fn sumcheck_prover<T: BinaryElem + Send + Sync>(
    f: &MultiLinearPoly<T>,
    claimed_sum: T,
) -> (Vec<(T, T)>, Vec<T>)
where
    rand::distr::StandardUniform: rand::distr::Distribution<T>,
{
    let mut current = f.clone();
    let mut current_sum = claimed_sum;
    let mut transcript = Vec::with_capacity(current.n);
    let mut ris = Vec::with_capacity(current.n);

    for _ in 0..f.n {
        let (s0, s1) = current.eval_012();
        assert_eq!(s0 + s1, current_sum, "sumcheck round consistency failed");
        transcript.push((s0, s1));

        let ri: T = rand::RngExt::random(&mut rand::rng());
        ris.push(ri);
        current.partial_eval_at_inplace(ri);
        current_sum = s0 * (T::one() + ri) + s1 * ri;
    }
    (transcript, ris)
}

/// Verify a basic sum-check proof.
#[cfg(test)]
fn sumcheck_verifier<T: BinaryElem + Send + Sync>(
    transcript: &[(T, T)],
    ris: &[T],
    claimed_sum: T,
    f: &MultiLinearPoly<T>,
) -> bool {
    let mut h = claimed_sum;
    for (i, &(g0, g1)) in transcript.iter().enumerate() {
        if g0 + g1 != h {
            return false;
        }
        h = g0 * (T::one() + ris[i]) + g1 * ris[i];
    }
    let f_eval = f.partial_eval(ris).evals[0];
    f_eval == h
}

// =====================================================================
// Double sum-check: inner product claim <f, g> = H.
// =====================================================================

#[cfg(test)]
fn double_sumcheck_prover<T: BinaryElem + Send + Sync>(
    f: &MultiLinearPoly<T>,
    g: &MultiLinearPoly<T>,
) -> (Vec<(T, T, T)>, Vec<T>)
where
    rand::distr::StandardUniform: rand::distr::Distribution<T>,
{
    let mut cf = f.clone();
    let mut cg = g.clone();
    let n = f.n;
    let mut transcript = Vec::with_capacity(n);
    let mut ris = Vec::with_capacity(n);

    for _ in 0..n {
        let (s0, s1, s2) = cf.eval_013_product(&cg);
        transcript.push((s0, s1, s2));
        let ri: T = rand::RngExt::random(&mut rand::rng());
        ris.push(ri);
        cf.partial_eval_at_inplace(ri);
        cg.partial_eval_at_inplace(ri);
    }
    (transcript, ris)
}

#[cfg(test)]
fn double_sumcheck_verifier<T: BinaryElem + Send + Sync>(
    f: &MultiLinearPoly<T>,
    g: &MultiLinearPoly<T>,
    claimed_sum: T,
    transcript: &[(T, T, T)],
    ris: &[T],
) -> bool {
    let mut h = claimed_sum;
    for (i, &(g0, g1, g2)) in transcript.iter().enumerate() {
        if g0 + g1 != h {
            return false;
        }
        let gi = QuadraticPoly::from_evals_default(g0, g1, g2);
        h = gi.eval(ris[i]);
    }
    let f_eval = f.partial_eval(ris).evals[0];
    let g_eval = g.partial_eval(ris).evals[0];
    f_eval * g_eval == h
}

// =====================================================================
// Ligerito-specific sumcheck prover instance.
//
// Tracks a running polynomial `f` and a set of basis polynomials
// `b_1, b_2, …`. Supports:
//   * fold!(r)           — partially evaluate everything at r
//   * introduce_new!(b, h) — prepare a new basis for gluing
//   * glue!(alpha)       — merge the pending basis scaled by alpha
// =====================================================================

pub struct SumcheckProverInstance<T: BinaryElem> {
    pub f: MultiLinearPoly<T>,
    pub basis_polys: Vec<MultiLinearPoly<T>>,
    /// Running sum: tracks <f, sum_of_basis_polys> through folds and glues.
    sum: T,
    /// Running quadratic polynomial (for evaluating at fold challenge).
    running_quad: Option<QuadraticPoly<T>>,
    pub transcript: Vec<(T, T, T)>,
    to_be_glued: Option<MultiLinearPoly<T>>,
    /// Saved introduce_new quadratic, applied at glue time.
    pending_glue_quad: Option<QuadraticPoly<T>>,
}

impl<T: BinaryElem + Send + Sync> SumcheckProverInstance<T> {
    pub fn new(f: MultiLinearPoly<T>, b1: MultiLinearPoly<T>, h1: T) -> (Self, QuadraticEvals<T>) {
        let mut inst = Self {
            f,
            basis_polys: vec![b1],
            sum: h1,
            running_quad: None,
            transcript: Vec::new(),
            to_be_glued: None,
            pending_glue_quad: None,
        };
        let evals = inst.start();
        (inst, evals)
    }

    fn start(&mut self) -> QuadraticEvals<T> {
        let (s0, s1, s2) = self.f.eval_013_product(&self.basis_polys[0]);
        assert_eq!(s0 + s1, self.sum, "prover start: s0+s1 != claimed sum");
        self.running_quad = Some(QuadraticPoly::from_evals_default(s0, s1, s2));
        self.transcript.push((s0, s1, s2));
        QuadraticEvals {
            e0: s0,
            e1: s1,
            e2: s2,
        }
    }

    pub fn fold(&mut self, r: T) -> QuadraticEvals<T> {
        use rayon::prelude::*;

        // Update running sum by evaluating the running quadratic at r.
        self.sum = self.running_quad.as_ref().unwrap().eval(r);

        let half = self.f.evals.len() / 2;

        // Fuse partial_eval of f and all basis_polys into one parallel pass,
        // halving rayon fork/join overhead and improving cache locality.
        if half >= 4096 {
            let f_ptr = self.f.evals.as_mut_ptr() as usize;
            let bp_ptrs: Vec<usize> = self
                .basis_polys
                .iter_mut()
                .map(|bp| bp.evals.as_mut_ptr() as usize)
                .collect();

            (0..half).into_par_iter().for_each(|i| {
                // Fold f
                let fp = f_ptr as *mut T;
                unsafe {
                    let lo = *fp.add(i);
                    let hi = *fp.add(i + half);
                    *fp.add(i) = lo + r * (lo + hi);
                }
                // Fold each basis poly
                for &bp_addr in &bp_ptrs {
                    let bp = bp_addr as *mut T;
                    unsafe {
                        let lo = *bp.add(i);
                        let hi = *bp.add(i + half);
                        *bp.add(i) = lo + r * (lo + hi);
                    }
                }
            });
        } else {
            let (f_lo, f_hi) = self.f.evals.split_at_mut(half);
            for (l, &h) in f_lo.iter_mut().zip(f_hi.iter()) {
                let sum = *l + h;
                *l = *l + r * sum;
            }
            for bp in &mut self.basis_polys {
                let (bp_lo, bp_hi) = bp.evals.split_at_mut(half);
                for (l, &h) in bp_lo.iter_mut().zip(bp_hi.iter()) {
                    let sum = *l + h;
                    *l = *l + r * sum;
                }
            }
        }

        self.f.evals.truncate(half);
        self.f.n -= 1;
        for bp in self.basis_polys.iter_mut() {
            bp.evals.truncate(half);
            bp.n -= 1;
        }

        let (s0, s1, s2) = self.eval_01x_product();
        self.running_quad = Some(QuadraticPoly::from_evals_default(s0, s1, s2));
        self.transcript.push((s0, s1, s2));
        QuadraticEvals {
            e0: s0,
            e1: s1,
            e2: s2,
        }
    }

    pub fn introduce_new(&mut self, bi: MultiLinearPoly<T>, h: T) -> QuadraticEvals<T> {
        let (s0, s1, s2) = self.f.eval_013_product(&bi);
        assert_eq!(s0 + s1, h, "introduce_new: s0+s1 != h");
        self.pending_glue_quad = Some(QuadraticPoly::from_evals_default(s0, s1, s2));
        self.transcript.push((s0, s1, s2));
        self.to_be_glued = Some(bi);
        QuadraticEvals {
            e0: s0,
            e1: s1,
            e2: s2,
        }
    }

    pub fn glue(&mut self, alpha: T) {
        // Combine running quadratic with the introduce_new quadratic.
        let glue_quad = self.pending_glue_quad.take().unwrap();
        let rq = self.running_quad.as_ref().unwrap();
        self.running_quad = Some(QuadraticPoly::fold(rq, &glue_quad, alpha));
        // Update running sum to match the combined quadratic at x=0:
        // sum = combined.eval(0) + combined.eval(1) = (s0 + alpha*g0) + (s1 + alpha*g1)
        // = (s0+s1) + alpha*(g0+g1) = sum + alpha * h
        // sum = eval(0) + eval(1) = c + (a+b+c) = a + b (char 2)
        let combined = self.running_quad.as_ref().unwrap();
        self.sum = combined.a + combined.b;

        let mut bp = self
            .to_be_glued
            .take()
            .expect("glue called without introduce_new");
        bp.scale_inplace(alpha);
        self.basis_polys.push(bp);
    }

    /// Inner product of `f` with the running sum of the polynomial
    /// evaluations at a given point, used as an oracle query.
    pub fn inner_from_running(&self, b: &MultiLinearPoly<T>) -> T {
        self.f
            .evals
            .iter()
            .zip(b.evals.iter())
            .map(|(&fi, &bi)| fi * bi)
            .fold(T::zero(), |a, v| a + v)
    }

    /// Compute (s0, s1, s2) for the inner product of `f` with the sum
    /// of all basis polynomials, at evaluation points 0, 1, `x`.
    /// Compute round evaluations using the Karatsuba infinity trick:
    /// evaluate at points 0, 1, and ∞ (leading coefficient).
    ///
    /// y_1 = sum(f1[i] * b1[i])                    — 1 multiply per element
    /// y_inf = sum((f0[i]+f1[i]) * (b0[i]+b1[i]))  — 1 multiply per element
    /// y_0 = self.sum + y_1                         — FREE (from sumcheck invariant)
    ///
    /// Then convert (y_0, y_1, y_inf) to (s0, s1, s2) at points (0, 1, x=3):
    ///   s0 = y_0, s1 = y_1
    ///   s2 = c2*9 + c1*3 + c0 where c0=y_0, c2=y_inf, c1=y_1+y_0+y_inf
    fn eval_01x_product(&self) -> (T, T, T) {
        use rayon::prelude::*;
        let half = self.f.evals.len() / 2;
        let f_lo = &self.f.evals[..half];
        let f_hi = &self.f.evals[half..];

        let bp_slices: Vec<(&[T], &[T])> = self
            .basis_polys
            .iter()
            .map(|bp| (&bp.evals[..half], &bp.evals[half..]))
            .collect();

        // Deferred reduction: accumulate unreduced products as (lo, hi) pairs,
        // reduce once at the end. This saves 2 CLMUL reductions per element.
        let eval_inner = |range: std::ops::Range<usize>| -> (u128, u128, u128, u128) {
            let mut y1l = 0u128;
            let mut y1h = 0u128;
            let mut yil = 0u128;
            let mut yih = 0u128;
            for i in range {
                let f0i = f_lo[i];
                let f1i = f_hi[i];
                let mut b1sum = T::zero();
                let mut b_inf_sum = T::zero();
                for &(bp_lo, bp_hi) in &bp_slices {
                    b1sum = b1sum + bp_hi[i];
                    b_inf_sum = b_inf_sum + (bp_lo[i] + bp_hi[i]);
                }
                let (h1, l1) = T::mul_unreduced(f1i, b1sum);
                y1l ^= l1;
                y1h ^= h1;
                let (hi, li) = T::mul_unreduced(f0i + f1i, b_inf_sum);
                yil ^= li;
                yih ^= hi;
            }
            (y1l, y1h, yil, yih)
        };

        let (y1_lo, y1_hi, yinf_lo, yinf_hi) = if half >= 4096 {
            (0..half)
                .into_par_iter()
                .fold(
                    || (0u128, 0u128, 0u128, 0u128),
                    |(mut y1l, mut y1h, mut yil, mut yih), i| {
                        let f0i = f_lo[i];
                        let f1i = f_hi[i];
                        let mut b1sum = T::zero();
                        let mut b_inf_sum = T::zero();
                        for &(bp_lo, bp_hi) in &bp_slices {
                            b1sum = b1sum + bp_hi[i];
                            b_inf_sum = b_inf_sum + (bp_lo[i] + bp_hi[i]);
                        }
                        let (h1, l1) = T::mul_unreduced(f1i, b1sum);
                        y1l ^= l1;
                        y1h ^= h1;
                        let (hi, li) = T::mul_unreduced(f0i + f1i, b_inf_sum);
                        yil ^= li;
                        yih ^= hi;
                        (y1l, y1h, yil, yih)
                    },
                )
                .reduce(
                    || (0u128, 0u128, 0u128, 0u128),
                    |(a1l, a1h, ail, aih), (b1l, b1h, bil, bih)| {
                        (a1l ^ b1l, a1h ^ b1h, ail ^ bil, aih ^ bih)
                    },
                )
        } else {
            eval_inner(0..half)
        };

        let y_1 = T::reduce_unreduced(y1_lo, y1_hi);
        let y_inf = T::reduce_unreduced(yinf_lo, yinf_hi);

        let y_0 = self.sum + y_1;

        // Convert from (y_0, y_1, y_inf) evaluated at (0, 1, ∞) to (s0, s1, s2) at (0, 1, 3).
        // The quadratic P(X) = c2*X^2 + c1*X + c0 satisfies:
        //   P(0) = c0 = y_0
        //   P(1) = c2 + c1 + c0 = y_1
        //   P(∞) = c2 = y_inf  (leading coefficient)
        // So c0 = y_0, c2 = y_inf, c1 = y_1 + y_0 + y_inf (char 2: minus = plus)
        // P(3) = c2*9 + c1*3 + c0 = c2*(x+1)^2 + c1*(x+1) + c0  (where 3 = x+1)
        // In char 2: (x+1)^2 = x^2 + 1  (since 2x = 0)
        // So P(3) = c2*(x^2+1) + c1*(x+1) + c0
        //         = c2.mul_by_x().mul_by_x() + c2 + c1.mul_by_x_plus_1() + c0
        let c0 = y_0;
        let c2 = y_inf;
        let c1 = y_1 + y_0 + y_inf;
        // P(x+1) = c2*(x^2+1) + c1*(x+1) + c0
        let s2 = c2.mul_by_x().mul_by_x() + c2 + c1.mul_by_x_plus_1() + c0;

        (y_0, y_1, s2)
    }
}

// =====================================================================
// Ligerito-specific sumcheck verifier instance.
// =====================================================================

pub struct SumcheckVerifierInstance<T: BinaryElem> {
    pub basis_polys: Vec<MultiLinearPoly<T>>,
    pub separation_challenges: Vec<T>,
    pub sum: T,
    pub transcript: Vec<(T, T, T)>,
    pub ris: Vec<T>,
    basis_ris_start: Vec<usize>,
    tr_reader: usize,
    running_poly: Option<QuadraticPoly<T>>,
    to_glue: Option<QuadraticPoly<T>>,
}

impl<T: BinaryElem + Send + Sync> SumcheckVerifierInstance<T> {
    pub fn new(
        b1: MultiLinearPoly<T>,
        h1: T,
        transcript: Vec<(T, T, T)>,
    ) -> (Self, QuadraticEvals<T>) {
        let mut inst = Self {
            basis_polys: vec![b1],
            separation_challenges: Vec::new(),
            sum: h1,
            transcript,
            ris: Vec::new(),
            basis_ris_start: vec![0],
            tr_reader: 0,
            running_poly: None,
            to_glue: None,
        };
        let evals = inst.start();
        (inst, evals)
    }

    fn start(&mut self) -> QuadraticEvals<T> {
        let (g0, g1, g2) = self.read_tr();
        assert_eq!(g0 + g1, self.sum, "verifier start: g0+g1 != sum");
        self.running_poly = Some(QuadraticPoly::from_evals_default(g0, g1, g2));
        QuadraticEvals {
            e0: g0,
            e1: g1,
            e2: g2,
        }
    }

    fn read_tr(&mut self) -> (T, T, T) {
        assert!(
            self.tr_reader < self.transcript.len(),
            "transcript exhausted"
        );
        let entry = self.transcript[self.tr_reader];
        self.tr_reader += 1;
        entry
    }

    pub fn fold(&mut self, r: T) -> QuadraticEvals<T> {
        self.ris.push(r);
        self.sum = self.running_poly.as_ref().unwrap().eval(r);
        let (g0, g1, g2) = self.read_tr();
        assert_eq!(g0 + g1, self.sum, "verifier fold: g0+g1 != sum");
        self.running_poly = Some(QuadraticPoly::from_evals_default(g0, g1, g2));
        QuadraticEvals {
            e0: g0,
            e1: g1,
            e2: g2,
        }
    }

    pub fn introduce_new(&mut self, bi: MultiLinearPoly<T>, h: T) -> QuadraticEvals<T> {
        let (g0, g1, g2) = self.read_tr();
        assert_eq!(g0 + g1, h, "verifier introduce_new: g0+g1 != h");
        self.basis_ris_start.push(self.ris.len());
        self.basis_polys.push(bi);
        self.to_glue = Some(QuadraticPoly::from_evals_default(g0, g1, g2));
        QuadraticEvals {
            e0: g0,
            e1: g1,
            e2: g2,
        }
    }

    pub fn glue(&mut self, alpha: T) {
        self.separation_challenges.push(alpha);
        let to_glue = self.to_glue.take().expect("glue without introduce_new");
        let rp = self.running_poly.as_ref().unwrap();
        self.running_poly = Some(QuadraticPoly::fold(rp, &to_glue, alpha));
    }

    /// Final verification. Receives the last random challenge `r` and
    /// the prover's oracle evaluation of `f` at the fully-determined
    /// point.
    pub fn verify(&mut self, r: T, f_eval: T) -> bool {
        self.sum = self.running_poly.as_ref().unwrap().eval(r);
        let basis_eval = self.evaluate_basis_polys(r);
        f_eval * basis_eval == self.sum
    }

    /// Final verification against a partial evaluation (the prover
    /// hasn't fully collapsed `f` — it sends the remaining evaluation
    /// table).
    pub fn verify_partial(&mut self, r: T, f_partial_eval: &[T]) -> bool {
        self.sum = self.running_poly.as_ref().unwrap().eval(r);
        let basis_evals = self.evaluate_basis_polys_partially(r, f_partial_eval.len());
        assert_eq!(f_partial_eval.len(), basis_evals.len());
        let inner: T = f_partial_eval
            .iter()
            .zip(basis_evals.iter())
            .map(|(&f, &b)| f * b)
            .fold(T::zero(), |a, v| a + v);
        inner == self.sum
    }

    fn evaluate_basis_polys(&mut self, r: T) -> T {
        self.ris.push(r);
        // Each basis poly was introduced at a different round, so it
        // should only be partially evaluated with the ris generated
        // AFTER its introduction. basis_ris_start[i] records how many
        // ris existed when basis_polys[i] was added.
        let mut acc = self.basis_polys[0]
            .partial_eval(&self.ris[self.basis_ris_start[0]..])
            .evals[0];
        for i in 1..self.basis_polys.len() {
            let start = self.basis_ris_start[i];
            let bi_eval = self.basis_polys[i].partial_eval(&self.ris[start..]).evals[0];
            acc = acc + self.separation_challenges[i - 1] * bi_eval;
        }
        acc
    }

    fn evaluate_basis_polys_partially(&mut self, r: T, k: usize) -> Vec<T> {
        self.ris.push(r);
        let start0 = self.basis_ris_start[0];
        let mut acc = self.basis_polys[0]
            .partial_eval(&self.ris[start0..])
            .evals
            .clone();
        acc.truncate(k);
        for i in 1..self.basis_polys.len() {
            let start = self.basis_ris_start[i];
            let bi_partial = self.basis_polys[i]
                .partial_eval(&self.ris[start..])
                .evals
                .clone();
            let alpha = self.separation_challenges[i - 1];
            for j in 0..k.min(acc.len()).min(bi_partial.len()) {
                acc[j] = acc[j] + alpha * bi_partial[j];
            }
        }
        acc
    }
}

// =====================================================================
// Tests
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;
    use rand::RngExt;

    #[test]
    fn test_quadratic_interpolation_roundtrip() {
        let mut rng = rand::rng();
        let a: BinaryElem32 = rng.random();
        let b: BinaryElem32 = rng.random();
        let c: BinaryElem32 = rng.random();
        let poly = QuadraticPoly { a, b, c };

        let zero = BinaryElem32::zero();
        let one = BinaryElem32::one();
        let three = BinaryElem32::from_u128(3);

        let at0 = poly.eval(zero);
        let at1 = poly.eval(one);
        let at3 = poly.eval(three);

        let recovered = QuadraticPoly::from_evals_default(at0, at1, at3);
        assert_eq!(recovered.a, a);
        assert_eq!(recovered.b, b);
        assert_eq!(recovered.c, c);
    }

    #[test]
    fn test_quadratic_fold() {
        let mut rng = rand::rng();
        let p1 = QuadraticPoly {
            a: rng.random::<BinaryElem32>(),
            b: rng.random(),
            c: rng.random(),
        };
        let p2 = QuadraticPoly {
            a: rng.random::<BinaryElem32>(),
            b: rng.random(),
            c: rng.random(),
        };
        let alpha: BinaryElem32 = rng.random();
        let folded = QuadraticPoly::fold(&p1, &p2, alpha);

        let r: BinaryElem32 = rng.random();
        assert_eq!(folded.eval(r), p1.eval(r) + alpha * p2.eval(r));
    }

    #[test]
    fn test_basic_sumcheck() {
        let mut rng = rand::rng();
        let evals: Vec<BinaryElem32> = (0..16).map(|_| rng.random()).collect();
        let f = MultiLinearPoly::new(evals);
        let claimed_sum = f.sum();

        let (transcript, ris) = sumcheck_prover(&f, claimed_sum);
        assert!(sumcheck_verifier(&transcript, &ris, claimed_sum, &f));
    }

    #[test]
    fn test_double_sumcheck() {
        let mut rng = rand::rng();
        let f_evals: Vec<BinaryElem32> = (0..16).map(|_| rng.random()).collect();
        let g_evals: Vec<BinaryElem32> = (0..16).map(|_| rng.random()).collect();
        let f = MultiLinearPoly::new(f_evals);
        let g = MultiLinearPoly::new(g_evals);
        let claimed_sum: BinaryElem32 = f
            .evals
            .iter()
            .zip(g.evals.iter())
            .map(|(&a, &b)| a * b)
            .fold(BinaryElem32::zero(), |a, v| a + v);

        let (transcript, ris) = double_sumcheck_prover(&f, &g);
        assert!(double_sumcheck_verifier(
            &f,
            &g,
            claimed_sum,
            &transcript,
            &ris
        ));
    }

    #[test]
    fn test_ligerito_prover_verifier_basic() {
        let mut rng = rand::rng();
        let k = 5;
        let n = 1 << k;

        let f_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let b1_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let f = MultiLinearPoly::new(f_evals);
        let b1 = MultiLinearPoly::new(b1_evals);

        let h1: BinaryElem32 = f
            .evals
            .iter()
            .zip(b1.evals.iter())
            .map(|(&a, &b)| a * b)
            .fold(BinaryElem32::zero(), |a, v| a + v);

        let (mut prover, _s1) = SumcheckProverInstance::new(f.clone(), b1.clone(), h1);
        let (mut verifier, _g1) =
            SumcheckVerifierInstance::new(b1.clone(), h1, prover.transcript.clone());

        // Fold k-1 rounds.
        for _ in 0..(k - 1) {
            let ri: BinaryElem32 = rng.random();
            let _si = prover.fold(ri);
            // Verifier needs up-to-date transcript.
            verifier.transcript = prover.transcript.clone();
            let _gi = verifier.fold(ri);
        }

        // Final check.
        let rs: Vec<BinaryElem32> = verifier.ris.clone();
        let ri: BinaryElem32 = rng.random();
        let mut all_rs = rs;
        all_rs.push(ri);
        let f_eval = f.partial_eval(&all_rs).evals[0];

        verifier.transcript = prover.transcript.clone();
        assert!(verifier.verify(ri, f_eval));
    }

    #[test]
    fn test_ligerito_with_glue() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xDEAD);
        let k = 6;
        let n = 1 << k;
        let glue_at = 3; // introduce_new after fold 3

        let f_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let b1_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let f = MultiLinearPoly::new(f_evals);
        let b1 = MultiLinearPoly::new(b1_evals);

        let h1: BinaryElem32 = f
            .evals
            .iter()
            .zip(b1.evals.iter())
            .map(|(&a, &b)| a * b)
            .fold(BinaryElem32::zero(), |a, v| a + v);

        // Pre-generate all randomness.
        let fold_ris: Vec<BinaryElem32> = (0..(k - 1)).map(|_| rng.random()).collect();
        let b2_evals_template: Vec<BinaryElem32> =
            (0..(1 << (k - glue_at))).map(|_| rng.random()).collect();
        let alpha: BinaryElem32 = rng.random();
        let final_r: BinaryElem32 = rng.random();

        // ---- Prover phase ----
        let (mut prover, _s1) = SumcheckProverInstance::new(f.clone(), b1.clone(), h1);
        let mut saved_h2 = BinaryElem32::zero();
        let b2 = MultiLinearPoly::new(b2_evals_template.clone());

        for round in 0..(k - 1) {
            let _si = prover.fold(fold_ris[round]);
            if round + 1 == glue_at {
                saved_h2 = prover.inner_from_running(&b2);
                let _gi = prover.introduce_new(b2.clone(), saved_h2);
                prover.glue(alpha);
            }
        }

        // ---- Verifier phase (replay with same transcript) ----
        let (mut verifier, _g1) =
            SumcheckVerifierInstance::new(b1.clone(), h1, prover.transcript.clone());

        for round in 0..(k - 1) {
            let _gi = verifier.fold(fold_ris[round]);
            if round + 1 == glue_at {
                let _gi = verifier.introduce_new(b2.clone(), saved_h2);
                verifier.glue(alpha);
            }
        }

        // Final verification: evaluate f at the full point.
        let mut all_rs: Vec<BinaryElem32> = fold_ris.clone();
        all_rs.push(final_r);
        let f_eval = f.partial_eval(&all_rs).evals[0];
        assert!(
            verifier.verify(final_r, f_eval),
            "verifier rejected the transcript with glue!"
        );
    }

    /// Naive (unoptimized) reference implementation of the sumcheck round.
    /// Computes (s0, s1, s2) by explicit inner products without any
    /// mul_by_x, deferred reduction, or s1-shortcut optimizations.
    fn naive_eval_01x<T: BinaryElem>(
        f: &MultiLinearPoly<T>,
        basis_polys: &[MultiLinearPoly<T>],
    ) -> (T, T, T) {
        let half = f.evals.len() / 2;
        let x = T::from_u128(3);
        let one_plus_x = T::one() + x;
        let mut s0 = T::zero();
        let mut s1 = T::zero();
        let mut s2 = T::zero();

        for i in 0..half {
            let f0i = f.evals[i];
            let f1i = f.evals[i + half];

            let mut b0sum = T::zero();
            let mut b1sum = T::zero();
            let mut b2sum = T::zero();
            for bp in basis_polys {
                let bp0 = bp.evals[i];
                let bp1 = bp.evals[i + half];
                b0sum = b0sum + bp0;
                b1sum = b1sum + bp1;
                b2sum = b2sum + x * bp1 + one_plus_x * bp0;
            }

            s0 = s0 + f0i * b0sum;
            s1 = s1 + f1i * b1sum;
            let f2i = x * f1i + one_plus_x * f0i;
            s2 = s2 + f2i * b2sum;
        }
        (s0, s1, s2)
    }

    /// Test that the optimized prover produces the same transcript as
    /// a naive reference implementation, entry by entry.
    #[test]
    fn test_optimized_matches_naive_transcript() {
        use rand::SeedableRng;

        for log_n in [8, 12, 16] {
            let n = 1usize << log_n;
            let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF + log_n as u64);
            let f_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
            let b_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
            let f = MultiLinearPoly::new(f_evals);
            let b = MultiLinearPoly::new(b_evals);
            let h: BinaryElem32 = f
                .evals
                .iter()
                .zip(b.evals.iter())
                .map(|(&fi, &bi)| fi * bi)
                .fold(BinaryElem32::zero(), |a, v| a + v);

            // Run optimized prover
            let (mut opt_prover, _) = SumcheckProverInstance::new(f.clone(), b.clone(), h);
            let fold_rs: Vec<BinaryElem32> = (0..(log_n - 1)).map(|_| rng.random()).collect();
            for &ri in &fold_rs {
                opt_prover.fold(ri);
            }
            let opt_transcript = opt_prover.transcript.clone();

            // Run naive reference
            let mut naive_f = f.clone();
            let mut naive_b = b.clone();
            let mut naive_transcript = Vec::new();

            // Start: compute initial (s0, s1, s2)
            let (s0, s1, s2) = naive_eval_01x(&naive_f, &[naive_b.clone()]);
            assert_eq!(s0 + s1, h, "naive start: s0+s1 != h at n=2^{}", log_n);
            naive_transcript.push((s0, s1, s2));

            // Fold rounds
            for &ri in &fold_rs {
                naive_f.partial_eval_at_inplace(ri);
                naive_b.partial_eval_at_inplace(ri);
                let (s0, s1, s2) = naive_eval_01x(&naive_f, &[naive_b.clone()]);
                naive_transcript.push((s0, s1, s2));
            }

            // Compare transcripts entry by entry
            assert_eq!(
                opt_transcript.len(),
                naive_transcript.len(),
                "transcript length mismatch at n=2^{}: opt={} naive={}",
                log_n,
                opt_transcript.len(),
                naive_transcript.len()
            );

            for (round, (opt, naive)) in opt_transcript
                .iter()
                .zip(naive_transcript.iter())
                .enumerate()
            {
                assert_eq!(
                    opt.0, naive.0,
                    "s0 mismatch at round {} (n=2^{})",
                    round, log_n
                );
                assert_eq!(
                    opt.1, naive.1,
                    "s1 mismatch at round {} (n=2^{})",
                    round, log_n
                );
                assert_eq!(
                    opt.2, naive.2,
                    "s2 mismatch at round {} (n=2^{})",
                    round, log_n
                );
            }
        }
    }

    /// Same test but for BinaryElem128 (the production field).
    #[test]
    fn test_optimized_matches_naive_transcript_128() {
        use crate::binary_fields::BinaryElem128;
        use rand::SeedableRng;

        for log_n in [8, 12, 14] {
            let n = 1usize << log_n;
            let mut rng = rand::rngs::StdRng::seed_from_u64(0xCAFE + log_n as u64);
            let f_evals: Vec<BinaryElem128> = (0..n).map(|_| rng.random()).collect();
            let b_evals: Vec<BinaryElem128> = (0..n).map(|_| rng.random()).collect();
            let f = MultiLinearPoly::new(f_evals);
            let b = MultiLinearPoly::new(b_evals);
            let h: BinaryElem128 = f
                .evals
                .iter()
                .zip(b.evals.iter())
                .map(|(&fi, &bi)| fi * bi)
                .fold(BinaryElem128::zero(), |a, v| a + v);

            let (mut opt_prover, _) = SumcheckProverInstance::new(f.clone(), b.clone(), h);
            let fold_rs: Vec<BinaryElem128> = (0..(log_n - 1)).map(|_| rng.random()).collect();
            for &ri in &fold_rs {
                opt_prover.fold(ri);
            }
            let opt_transcript = opt_prover.transcript.clone();

            let mut naive_f = f.clone();
            let mut naive_b = b.clone();
            let mut naive_transcript = Vec::new();

            let (s0, s1, s2) = naive_eval_01x(&naive_f, &[naive_b.clone()]);
            assert_eq!(s0 + s1, h, "naive start: s0+s1 != h at n=2^{}", log_n);
            naive_transcript.push((s0, s1, s2));

            for &ri in &fold_rs {
                naive_f.partial_eval_at_inplace(ri);
                naive_b.partial_eval_at_inplace(ri);
                let (s0, s1, s2) = naive_eval_01x(&naive_f, &[naive_b.clone()]);
                naive_transcript.push((s0, s1, s2));
            }

            assert_eq!(
                opt_transcript.len(),
                naive_transcript.len(),
                "transcript length mismatch at n=2^{}",
                log_n
            );

            for (round, (opt, naive)) in opt_transcript
                .iter()
                .zip(naive_transcript.iter())
                .enumerate()
            {
                assert_eq!(
                    opt.0, naive.0,
                    "s0 mismatch at round {} (n=2^{}, GF(2^128))",
                    round, log_n
                );
                assert_eq!(
                    opt.1, naive.1,
                    "s1 mismatch at round {} (n=2^{}, GF(2^128))",
                    round, log_n
                );
                assert_eq!(
                    opt.2, naive.2,
                    "s2 mismatch at round {} (n=2^{}, GF(2^128))",
                    round, log_n
                );
            }
        }
    }

    /// Test that the transcript has exactly the right number of entries
    /// and that the verifier consumes ALL of them.
    #[test]
    fn test_transcript_completeness() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xF00D);
        let k = 10;
        let n = 1usize << k;

        let f_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let b_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let f = MultiLinearPoly::new(f_evals);
        let b = MultiLinearPoly::new(b_evals);
        let h: BinaryElem32 = f
            .evals
            .iter()
            .zip(b.evals.iter())
            .map(|(&fi, &bi)| fi * bi)
            .fold(BinaryElem32::zero(), |a, v| a + v);

        let (mut prover, _) = SumcheckProverInstance::new(f.clone(), b.clone(), h);
        let fold_rs: Vec<BinaryElem32> = (0..(k - 1)).map(|_| rng.random()).collect();
        for &ri in &fold_rs {
            prover.fold(ri);
        }

        // Transcript should have exactly k entries: 1 from start + (k-1) from folds
        assert_eq!(
            prover.transcript.len(),
            k,
            "transcript should have {} entries, got {}",
            k,
            prover.transcript.len()
        );

        // Verifier should consume ALL transcript entries
        let (mut verifier, _) =
            SumcheckVerifierInstance::new(b.clone(), h, prover.transcript.clone());
        for &ri in &fold_rs {
            verifier.fold(ri);
        }
        assert_eq!(
            verifier.tr_reader,
            prover.transcript.len(),
            "verifier did not consume all transcript entries: read {} of {}",
            verifier.tr_reader,
            prover.transcript.len()
        );

        // Final verify should succeed
        let final_r: BinaryElem32 = rng.random();
        let f_eval = f.partial_eval(&[&fold_rs[..], &[final_r]].concat()).evals[0];
        assert!(
            verifier.verify(final_r, f_eval),
            "final verification failed"
        );
    }

    /// Test with glue that the transcript is complete and correct.
    #[test]
    fn test_transcript_completeness_with_glue() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xABCD);
        let k = 8;
        let n = 1usize << k;
        let glue_at = 4;

        let f_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let b1_evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
        let f = MultiLinearPoly::new(f_evals);
        let b1 = MultiLinearPoly::new(b1_evals);
        let h1: BinaryElem32 = f
            .evals
            .iter()
            .zip(b1.evals.iter())
            .map(|(&a, &b)| a * b)
            .fold(BinaryElem32::zero(), |a, v| a + v);

        let fold_rs: Vec<BinaryElem32> = (0..(k - 1)).map(|_| rng.random()).collect();
        let b2_evals: Vec<BinaryElem32> = (0..(1 << (k - glue_at))).map(|_| rng.random()).collect();
        let b2 = MultiLinearPoly::new(b2_evals);
        let alpha: BinaryElem32 = rng.random();
        let final_r: BinaryElem32 = rng.random();

        let (mut prover, _) = SumcheckProverInstance::new(f.clone(), b1.clone(), h1);
        let mut h2 = BinaryElem32::zero();
        for round in 0..(k - 1) {
            prover.fold(fold_rs[round]);
            if round + 1 == glue_at {
                h2 = prover.inner_from_running(&b2);
                prover.introduce_new(b2.clone(), h2);
                prover.glue(alpha);
            }
        }

        // With glue: k folds + 1 introduce_new = k + 1 transcript entries
        // start(1) + folds(k-1) + introduce_new(1) = k + 1
        let expected_entries = k + 1;
        assert_eq!(
            prover.transcript.len(),
            expected_entries,
            "transcript with glue should have {} entries, got {}",
            expected_entries,
            prover.transcript.len()
        );

        // Verifier should consume ALL entries and verify
        let (mut verifier, _) =
            SumcheckVerifierInstance::new(b1.clone(), h1, prover.transcript.clone());
        for round in 0..(k - 1) {
            verifier.fold(fold_rs[round]);
            if round + 1 == glue_at {
                verifier.introduce_new(b2.clone(), h2);
                verifier.glue(alpha);
            }
        }
        assert_eq!(
            verifier.tr_reader,
            prover.transcript.len(),
            "verifier did not consume all transcript entries with glue"
        );

        let f_eval = f.partial_eval(&[&fold_rs[..], &[final_r]].concat()).evals[0];
        assert!(
            verifier.verify(final_r, f_eval),
            "final verification with glue failed"
        );
    }
}
