//! GF(2^128) as a degree-4 extension over GF(2^32):
//!   GF(2^32)[y] / p(y)
//!
//! where p(y) is an irreducible degree-4 polynomial over GF(2^32).
//!
//! Elements are [a0, a1, a2, a3] representing a0 + a1*y + a2*y^2 + a3*y^3.
//! Embedding from GF(2^32) is free: x → [x, 0, 0, 0].
//!
//! To find p(y), we pick an element γ ∈ GF(2^128) \ GF(2^32) whose minimal
//! polynomial over GF(2^32) has degree 4 (i.e., γ is not in any intermediate
//! subfield). The minimal polynomial is:
//!   p(y) = (y - γ)(y - γ^(2^32))(y - γ^(2^64))(y - γ^(2^96))
//! (conjugates under Frobenius σ: x ↦ x^(2^32)).

use crate::binary_fields::{BinaryElem, BinaryElem128, BinaryElem32};
use std::ops::{Add, Mul};
use std::sync::OnceLock;

// ============================================================================
// Finding the irreducible polynomial
// ============================================================================

/// Compute x^(2^32) in GF(2^128) via repeated squaring (32 squarings).
fn frobenius32(x: BinaryElem128) -> BinaryElem128 {
    let mut r = x;
    for _ in 0..32 {
        r = r * r;
    }
    r
}

/// Compute the minimal polynomial of γ over GF(2^32).
/// Returns coefficients [c0, c1, c2, c3, 1] of c0 + c1*y + c2*y^2 + c3*y^3 + y^4.
/// The coefficients are in GF(2^32) (embedded in GF(2^128) for computation).
fn minimal_poly_over_gf2_32(gamma: BinaryElem128) -> [BinaryElem128; 4] {
    // Conjugates: γ, γ^(2^32), γ^(2^64), γ^(2^96)
    let g0 = gamma;
    let g1 = frobenius32(g0);
    let g2 = frobenius32(g1);
    let g3 = frobenius32(g2);

    // p(y) = (y-g0)(y-g1)(y-g2)(y-g3) in char 2 (minus = plus)
    // = y^4 - (g0+g1+g2+g3)y^3 + (g0g1+g0g2+g0g3+g1g2+g1g3+g2g3)y^2
    //       - (g0g1g2+g0g1g3+g0g2g3+g1g2g3)y + g0g1g2g3
    //
    // In char 2, signs don't matter:
    let e1 = g0 + g1 + g2 + g3; // coeff of y^3
    let e2 = g0 * g1 + g0 * g2 + g0 * g3 + g1 * g2 + g1 * g3 + g2 * g3; // coeff of y^2
    let e3 = g0 * g1 * g2 + g0 * g1 * g3 + g0 * g2 * g3 + g1 * g2 * g3; // coeff of y
    let e4 = g0 * g1 * g2 * g3; // constant

    [e4, e3, e2, e1]
}

/// Check that an element of GF(2^128) is actually in GF(2^32):
/// x ∈ GF(2^32) iff x^(2^32) = x.
fn is_in_gf2_32(x: BinaryElem128) -> bool {
    frobenius32(x) == x
}

/// Find a suitable γ and its minimal polynomial. We need γ such that its
/// minimal polynomial over GF(2^32) has degree exactly 4 (not 1 or 2).
/// This means γ ∉ GF(2^32) and γ ∉ GF(2^64).
fn find_tower_generator() -> (BinaryElem128, [BinaryElem128; 4]) {
    // Try γ = α^k for small k, where α = 2 (generator of GF(2^128)).
    let alpha = BinaryElem128::from_u128(2);
    let mut candidate = alpha;
    for _ in 0..100 {
        // Check γ not in GF(2^32): γ^(2^32) ≠ γ
        let g1 = frobenius32(candidate);
        if g1 == candidate {
            candidate = candidate * alpha;
            continue;
        }
        // Check γ not in GF(2^64): γ^(2^64) ≠ γ
        let g2 = frobenius32(g1);
        if g2 == candidate {
            candidate = candidate * alpha;
            continue;
        }

        // Compute minimal polynomial and verify coefficients are in GF(2^32)
        let coeffs = minimal_poly_over_gf2_32(candidate);
        let all_in_base = coeffs.iter().all(|c| is_in_gf2_32(*c));
        if all_in_base {
            return (candidate, coeffs);
        }
        candidate = candidate * alpha;
    }
    panic!("Could not find suitable tower generator");
}

/// Cached tower data: the generator γ and reduction coefficients.
struct TowerData {
    /// Minimal polynomial coefficients [c0, c1, c2, c3] where p(y) = y^4 + c3*y^3 + c2*y^2 + c1*y + c0
    /// All ci ∈ GF(2^32) (stored as BinaryElem32 for reduction).
    min_poly: [BinaryElem32; 4],
    /// Powers of γ for forward map: [1, γ, γ^2, γ^3]
    gamma_pows: [BinaryElem128; 4],
    /// Inverse matrix for mono_to_tower (128 rows of u128 masks)
    inv_matrix: [u128; 128],
}

/// Apply the inverse matrix to extract GF(2^32) coefficients from a BinaryElem128.
fn inv_matrix_apply(inv: &[u128; 128], x: BinaryElem128) -> [BinaryElem32; 4] {
    let bits = x.to_u128();
    let mut result = [0u32; 4];
    for row in 0..128 {
        let dot = (bits & inv[row]).count_ones() & 1;
        result[row / 32] |= (dot as u32) << (row % 32);
    }
    [
        BinaryElem32::from_u128(result[0] as u128),
        BinaryElem32::from_u128(result[1] as u128),
        BinaryElem32::from_u128(result[2] as u128),
        BinaryElem32::from_u128(result[3] as u128),
    ]
}

fn tower_data() -> &'static TowerData {
    static DATA: OnceLock<TowerData> = OnceLock::new();
    DATA.get_or_init(|| {
        let (gamma, coeffs_128) = find_tower_generator();

        let gamma_pows = [
            BinaryElem128::from_u128(1),
            gamma,
            gamma * gamma,
            gamma * gamma * gamma,
        ];

        // Build forward matrix: basis vector (j, k) → BinaryElem128
        let mut fwd_columns = [0u128; 128];
        for k in 0..4 {
            for j in 0..32u32 {
                let alpha_j = BinaryElem32::from_u128(1u128 << j);
                let embedded = BinaryElem128::from(alpha_j);
                let image = embedded * gamma_pows[k];
                fwd_columns[k * 32 + j as usize] = image.to_u128();
            }
        }

        // Invert via Gaussian elimination (augmented matrix)
        let mut aug = vec![[false; 256]; 128];
        for row in 0..128 {
            for col in 0..128 {
                aug[row][col] = (fwd_columns[col] >> row) & 1 == 1;
            }
            aug[row][128 + row] = true;
        }

        for pivot in 0..128 {
            let pr = (pivot..128)
                .find(|&r| aug[r][pivot])
                .expect("tower basis matrix must be invertible — check irreducible");
            aug.swap(pivot, pr);
            for row in 0..128 {
                if row != pivot && aug[row][pivot] {
                    let pivot_row = aug[pivot].clone();
                    for col in 0..256 {
                        aug[row][col] ^= pivot_row[col];
                    }
                }
            }
        }

        let mut inv_matrix = [0u128; 128];
        for row in 0..128 {
            let mut mask = 0u128;
            for col in 0..128 {
                if aug[row][128 + col] {
                    mask |= 1u128 << col;
                }
            }
            inv_matrix[row] = mask;
        }

        // Extract min_poly coefficients via the inverse matrix.
        // coeffs_128[i] are in GF(2^32) embedded in GF(2^128).
        // Use the inverse to get their tower representation — since they're
        // in the base field, only coeffs[0] should be nonzero.
        let min_poly: [BinaryElem32; 4] = std::array::from_fn(|i| {
            let tower_coeffs = inv_matrix_apply(&inv_matrix, coeffs_128[i]);
            // Verify it's a base field element (only coeff 0 nonzero)
            debug_assert_eq!(
                tower_coeffs[1],
                BinaryElem32::zero(),
                "min_poly coeff {} has nonzero y^1",
                i
            );
            debug_assert_eq!(
                tower_coeffs[2],
                BinaryElem32::zero(),
                "min_poly coeff {} has nonzero y^2",
                i
            );
            debug_assert_eq!(
                tower_coeffs[3],
                BinaryElem32::zero(),
                "min_poly coeff {} has nonzero y^3",
                i
            );
            tower_coeffs[0]
        });

        TowerData {
            min_poly,
            gamma_pows,
            inv_matrix,
        }
    })
}

// ============================================================================
// Tower field type
// ============================================================================

/// GF(2^128) represented as GF(2^32)[y]/p(y) where p(y) is the minimal polynomial
/// of a chosen generator γ.
/// Elements: a0 + a1*y + a2*y^2 + a3*y^3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerGf128 {
    pub coeffs: [BinaryElem32; 4],
}

impl TowerGf128 {
    #[inline]
    pub fn zero() -> Self {
        TowerGf128 {
            coeffs: [BinaryElem32::zero(); 4],
        }
    }

    #[inline]
    pub fn one() -> Self {
        TowerGf128 {
            coeffs: [
                BinaryElem32::one(),
                BinaryElem32::zero(),
                BinaryElem32::zero(),
                BinaryElem32::zero(),
            ],
        }
    }

    /// Free embedding from GF(2^32).
    #[inline]
    pub fn from_base(x: BinaryElem32) -> Self {
        TowerGf128 {
            coeffs: [
                x,
                BinaryElem32::zero(),
                BinaryElem32::zero(),
                BinaryElem32::zero(),
            ],
        }
    }
}

impl Add for TowerGf128 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        TowerGf128 {
            coeffs: [
                self.coeffs[0] + rhs.coeffs[0],
                self.coeffs[1] + rhs.coeffs[1],
                self.coeffs[2] + rhs.coeffs[2],
                self.coeffs[3] + rhs.coeffs[3],
            ],
        }
    }
}

impl Mul for TowerGf128 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let td = tower_data();
        let a = self.coeffs;
        let b = rhs.coeffs;

        // Schoolbook: degree-3 × degree-3 → degree-6
        let c0 = a[0] * b[0];
        let c1 = a[0] * b[1] + a[1] * b[0];
        let c2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0];
        let c3 = a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0];
        let c4 = a[1] * b[3] + a[2] * b[2] + a[3] * b[1];
        let c5 = a[2] * b[3] + a[3] * b[2];
        let c6 = a[3] * b[3];

        // Reduce mod p(y) = y^4 + c3*y^3 + c2*y^2 + c1*y + c0
        // y^4 = c3*y^3 + c2*y^2 + c1*y + c0 (in char 2, + = -)
        //
        // Reduce c6*y^6 first, then c5*y^5, then c4*y^4.
        // y^6 = y^2 * y^4 = y^2 * (c3*y^3 + c2*y^2 + c1*y + c0)
        //      = c3*y^5 + c2*y^4 + c1*y^3 + c0*y^2
        // This gets recursive... easier to reduce iteratively from top:
        let [p0, p1, p2, p3] = td.min_poly;

        // Start with [c0, c1, c2, c3, c4, c5, c6] and reduce from top.
        // r6: c6*y^6 → subtract c6 * y^2 * p(y) ... no, just reduce one at a time.
        //
        // y^4 = p3*y^3 + p2*y^2 + p1*y + p0
        // y^5 = y*y^4 = p3*y^4 + p2*y^3 + p1*y^2 + p0*y
        //             = p3*(p3*y^3+p2*y^2+p1*y+p0) + p2*y^3 + p1*y^2 + p0*y
        //             = (p3*p3+p2)*y^3 + (p3*p2+p1)*y^2 + (p3*p1+p0)*y + p3*p0
        // y^6 = y*y^5 = ... (gets complicated)
        //
        // Simpler: reduce iteratively. Process from degree 6 down to 4.
        let mut r = [c0, c1, c2, c3, c4, c5, c6];

        // Reduce y^6: r[6]*y^6 = r[6]*y^2 * y^4 = r[6]*y^2*(p3*y^3+p2*y^2+p1*y+p0)
        // Actually easier: y^6 = y^2 * y^4. But let's just do it step by step:
        // Process degree 6: r[6] * y^6 = r[6] * y^2 * y^4
        // Instead, note: if we have coeff d at position k >= 4, then
        // d*y^k = d*y^(k-4) * y^4 = d*y^(k-4) * (p3*y^3 + p2*y^2 + p1*y + p0)
        // = d*p0*y^(k-4) + d*p1*y^(k-3) + d*p2*y^(k-2) + d*p3*y^(k-1)
        //
        // For k=6: adds to positions 2,3,4,5
        // For k=5: adds to positions 1,2,3,4
        // For k=4: adds to positions 0,1,2,3

        // Reduce degree 6
        let d = r[6];
        r[6] = BinaryElem32::zero();
        r[2] = r[2] + d * p0;
        r[3] = r[3] + d * p1;
        r[4] = r[4] + d * p2;
        r[5] = r[5] + d * p3;

        // Reduce degree 5
        let d = r[5];
        r[5] = BinaryElem32::zero();
        r[1] = r[1] + d * p0;
        r[2] = r[2] + d * p1;
        r[3] = r[3] + d * p2;
        r[4] = r[4] + d * p3;

        // Reduce degree 4
        let d = r[4];
        r[0] = r[0] + d * p0;
        r[1] = r[1] + d * p1;
        r[2] = r[2] + d * p2;
        r[3] = r[3] + d * p3;

        TowerGf128 {
            coeffs: [r[0], r[1], r[2], r[3]],
        }
    }
}

/// Multiply a TowerGf128 element by a base field scalar.
/// Much cheaper: just 4 GF(2^32) multiplies, no reduction needed.
///
/// On aarch64, batches the 4 muls and reduction via NEON
/// (`simd_mod_irreducible_32_x4`).
impl Mul<BinaryElem32> for TowerGf128 {
    type Output = Self;
    #[inline]
    fn mul(self, scalar: BinaryElem32) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            return tower_scalar_mul_neon(self, scalar);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            TowerGf128 {
                coeffs: [
                    self.coeffs[0] * scalar,
                    self.coeffs[1] * scalar,
                    self.coeffs[2] * scalar,
                    self.coeffs[3] * scalar,
                ],
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn tower_scalar_mul_neon(t: TowerGf128, scalar: BinaryElem32) -> TowerGf128 {
    use crate::binary_fields::simd_mod_irreducible_32_x4;
    use std::arch::aarch64::*;
    unsafe {
        let s = scalar.to_u128() as u64;
        // 4 PMULL64 (32×32 → 64), one per coeff. The compiler should pipeline these.
        let p0: u128 = std::mem::transmute(vmull_p64(t.coeffs[0].to_u128() as u64, s));
        let p1: u128 = std::mem::transmute(vmull_p64(t.coeffs[1].to_u128() as u64, s));
        let p2: u128 = std::mem::transmute(vmull_p64(t.coeffs[2].to_u128() as u64, s));
        let p3: u128 = std::mem::transmute(vmull_p64(t.coeffs[3].to_u128() as u64, s));

        // Pack lo (low 32 bits of each product) and hi (bits 32..63) into NEON u32x4.
        let lo = vsetq_lane_u32(
            p3 as u32,
            vsetq_lane_u32(
                p2 as u32,
                vsetq_lane_u32(p1 as u32, vsetq_lane_u32(p0 as u32, vdupq_n_u32(0), 0), 1),
                2,
            ),
            3,
        );
        let hi = vsetq_lane_u32(
            (p3 >> 32) as u32,
            vsetq_lane_u32(
                (p2 >> 32) as u32,
                vsetq_lane_u32(
                    (p1 >> 32) as u32,
                    vsetq_lane_u32((p0 >> 32) as u32, vdupq_n_u32(0), 0),
                    1,
                ),
                2,
            ),
            3,
        );

        // Batched 4-wide reduction.
        let reduced = simd_mod_irreducible_32_x4(hi, lo);
        let mut out = [0u32; 4];
        vst1q_u32(out.as_mut_ptr(), reduced);
        TowerGf128 {
            coeffs: [
                BinaryElem32::from_u128(out[0] as u128),
                BinaryElem32::from_u128(out[1] as u128),
                BinaryElem32::from_u128(out[2] as u128),
                BinaryElem32::from_u128(out[3] as u128),
            ],
        }
    }
}

// ============================================================================
// Isomorphism: TowerGf128 ↔ BinaryElem128
// ============================================================================

/// Convert TowerGf128 → BinaryElem128 via the isomorphism.
/// Maps [a0, a1, a2, a3] → embed(a0) + embed(a1)*γ + embed(a2)*γ² + embed(a3)*γ³
pub fn tower_to_mono(t: TowerGf128) -> BinaryElem128 {
    let td = tower_data();
    let e0 = BinaryElem128::from(t.coeffs[0]);
    let e1 = BinaryElem128::from(t.coeffs[1]);
    let e2 = BinaryElem128::from(t.coeffs[2]);
    let e3 = BinaryElem128::from(t.coeffs[3]);

    e0 + e1 * td.gamma_pows[1] + e2 * td.gamma_pows[2] + e3 * td.gamma_pows[3]
}

/// Convert BinaryElem128 → TowerGf128 via precomputed inverse matrix.
pub fn mono_to_tower(x: BinaryElem128) -> TowerGf128 {
    let td = tower_data();
    let bits = x.to_u128();
    let mut result = [0u32; 4];
    for row in 0..128 {
        let dot = (bits & td.inv_matrix[row]).count_ones() & 1;
        let coeff_idx = row / 32;
        let bit_idx = row % 32;
        result[coeff_idx] |= (dot as u32) << bit_idx;
    }
    TowerGf128 {
        coeffs: [
            BinaryElem32::from_u128(result[0] as u128),
            BinaryElem32::from_u128(result[1] as u128),
            BinaryElem32::from_u128(result[2] as u128),
            BinaryElem32::from_u128(result[3] as u128),
        ],
    }
}

// ============================================================================
// Fast tower→mono iso via byte LUT
// ============================================================================

/// Combined byte LUT for the iso: for each k=0..3 (γ-power) and byte_idx=0..3
/// (byte position within coeff k), and byte_val=0..256, precompute
///   γ^k * embed(byte_val << (byte_idx * 8))
/// Total: 4 × 4 × 256 × 16 bytes = 64 KB (fits L1).
fn iso_byte_lut() -> &'static [[[u128; 256]; 4]; 4] {
    static LUT: OnceLock<Box<[[[u128; 256]; 4]; 4]>> = OnceLock::new();
    let r = LUT.get_or_init(|| {
        let td = tower_data();
        let embed_lut = crate::binary_fields::embed_byte_lut();
        let mut lut = Box::new([[[0u128; 256]; 4]; 4]);
        for k in 0..4 {
            let gamma_k = td.gamma_pows[k];
            for byte_idx in 0..4 {
                for byte_val in 0..256 {
                    let embedded = BinaryElem128::from_u128(embed_lut[byte_idx][byte_val]);
                    lut[k][byte_idx][byte_val] = (gamma_k * embedded).to_u128();
                }
            }
        }
        lut
    });
    &**r
}

/// Fast TowerGf128 → BinaryElem128 via byte LUT (16 lookups + 15 XORs, no muls).
pub fn tower_to_mono_lut(t: TowerGf128) -> BinaryElem128 {
    let lut = iso_byte_lut();
    let mut acc = 0u128;
    for k in 0..4 {
        let bits = t.coeffs[k].to_u128() as u32;
        acc ^= lut[k][0][(bits & 0xFF) as usize];
        acc ^= lut[k][1][((bits >> 8) & 0xFF) as usize];
        acc ^= lut[k][2][((bits >> 16) & 0xFF) as usize];
        acc ^= lut[k][3][((bits >> 24) & 0xFF) as usize];
    }
    BinaryElem128::from_u128(acc)
}

// ============================================================================
// Multi-fold partial eval as RLC in tower form
// ============================================================================

/// Compute the full k-fold partial evaluation as a single RLC pass over the
/// input, in tower form. No embedding needed — the multiply
/// `TowerGf128 × BinaryElem32` is just 4 base-field multiplies (scalar mul).
///
/// Input: BinaryElem32 polynomial of length 2^n.
/// Challenges: BinaryElem128 (mono) values, k of them.
/// Output: TowerGf128 polynomial of length 2^(n-k).
///
/// Internally:
/// - Converts the k mono challenges to tower form (one-time, k × ~128 ops).
/// - Computes 2^k Lagrange weights in tower (one-time, ~2^k tower×tower muls).
/// - For each output j ∈ [0, 2^(n-k)):
///     output[j] = sum_{b=0..2^k} weights[b] * input[j + b * 2^(n-k)]
///   using scalar tower mul (4 base muls per term).
pub fn partial_eval_tower_rlc(
    evals: &[BinaryElem32],
    rs_mono: &[BinaryElem128],
) -> Vec<TowerGf128> {
    use rayon::prelude::*;
    let n = evals.len();
    assert!(n.is_power_of_two());
    let k = rs_mono.len();
    let new_n = n >> k;
    let num_weights = 1usize << k;

    // Convert challenges to tower form.
    let rs_tower: Vec<TowerGf128> = rs_mono.iter().map(|&r| mono_to_tower(r)).collect();

    // Compute Lagrange weights in tower via doubling.
    // After processing fold k_idx, weights[b] for b ∈ [0, 2^(k_idx+1))
    //   = product over k' = 0..=k_idx of Lag(bit k' of b, r_{k_idx - k'}).
    //
    // We arrange so that, in the final pass:
    //   input_index(j, b) = j + b * new_n
    // and weight[b] is the corresponding Lagrange product.
    //
    // The first fold uses challenge r_0 and folds the topmost bit (msb of input
    // index). To get input_index = j + b * new_n with bit (k-1) of b = e_0
    // (msb chosen by fold 0), we apply folds in REVERSE order to the doubling.
    let mut weights = vec![TowerGf128::zero(); num_weights];
    weights[0] = TowerGf128::one();
    let mut len = 1usize;
    // Apply in reverse so the LSB of b corresponds to the LAST fold,
    // and the MSB to the FIRST fold (matching input striding).
    for k_idx in (0..k).rev() {
        let r = rs_tower[k_idx];
        let one_plus_r = r + TowerGf128::one();
        for b in 0..len {
            let w = weights[b];
            weights[b] = w * one_plus_r; // bit = 0 contribution: 1+r
            weights[b + len] = w * r; // bit = 1 contribution: r
        }
        len <<= 1;
    }

    // Compute output via scalar tower mul.
    (0..new_n)
        .into_par_iter()
        .map(|j| {
            let mut acc = TowerGf128::zero();
            for b in 0..num_weights {
                let idx = j + b * new_n;
                // Scalar mul: TowerGf128 × BinaryElem32 (4 base muls, no reduction).
                acc = acc + weights[b] * evals[idx];
            }
            acc
        })
        .collect()
}

/// Specialized fast path for partial_eval_mixed when T=BinaryElem32, U=BinaryElem128.
/// Combines the tiled tower-RLC computation + iso-to-mono into a single function.
///
/// Pipeline:
///   1. Convert challenges to tower form (one-time, k × 128 binary ops)
///   2. Compute 2^k Lagrange weights in tower (one-time, ~2^k tower×tower muls)
///   3. Tiled accumulation with per-w byte LUT: 4 lookups + 3 XORs per scalar mul
///   4. Iso each tower output to mono via byte LUT
pub fn partial_eval_mixed_32_to_128(
    evals: &[BinaryElem32],
    rs: &[BinaryElem128],
) -> Vec<BinaryElem128> {
    use rayon::prelude::*;
    let tower_result = partial_eval_tower_rlc_tiled_lut(evals, rs);
    tower_result
        .par_iter()
        .map(|&t| tower_to_mono_lut(t))
        .collect()
}

/// LUT-based tiled version: exploits that `w` is constant across the inner
/// loop by precomputing a byte LUT for `w * scalar`. Per inner iteration:
/// 4 u128 lookups + 3 XORs, ZERO multiplies.
///
/// LUT structure: lut[byte_idx][byte_val] = w * (byte_val << (byte_idx * 8))
/// Size per w: 4 × 256 × 16 bytes = 16 KB (fits L1).
pub fn partial_eval_tower_rlc_tiled_lut(
    evals: &[BinaryElem32],
    rs_mono: &[BinaryElem128],
) -> Vec<TowerGf128> {
    use rayon::prelude::*;
    const BLOCK: usize = 4096;
    let n = evals.len();
    assert!(n.is_power_of_two());
    let k = rs_mono.len();
    let new_n = n >> k;
    let num_weights = 1usize << k;

    let rs_tower: Vec<TowerGf128> = rs_mono.iter().map(|&r| mono_to_tower(r)).collect();
    let mut weights = vec![TowerGf128::zero(); num_weights];
    weights[0] = TowerGf128::one();
    let mut len = 1usize;
    for k_idx in (0..k).rev() {
        let r = rs_tower[k_idx];
        let one_plus_r = r + TowerGf128::one();
        for b in 0..len {
            let w = weights[b];
            weights[b] = w * one_plus_r;
            weights[b + len] = w * r;
        }
        len <<= 1;
    }

    let mut output = vec![TowerGf128::zero(); new_n];
    let block_size = BLOCK.min(new_n);

    output
        .par_chunks_mut(block_size)
        .enumerate()
        .for_each(|(blk_idx, out_block)| {
            let j_block = blk_idx * block_size;
            let actual_block = out_block.len();
            for o in out_block.iter_mut() {
                *o = TowerGf128::zero();
            }

            // Per-thread scratch LUT (16 KB), reused across b values.
            // Layout: lut[byte_idx * 256 + byte_val] = w * (byte_val << (byte_idx*8))
            let mut lut: [TowerGf128; 4 * 256] = [TowerGf128::zero(); 4 * 256];

            for b in 0..num_weights {
                let w = weights[b];
                // Build LUT: for each byte_idx, doubling within the 256-entry table.
                // lut[byte_idx][1] = w * α^(byte_idx*8), then doubling: [2v] = [v]*α, [2v+1] = [2v] + [byte_idx][1]
                // Simpler: compute 32 base products w * α^0..α^31, then XOR-combine for each byte_val.
                //
                // Even simpler (and slightly slower to build but easier to read):
                // for each byte_idx, byte_val: lut[byte_idx][byte_val] = w * scalar where
                // scalar = byte_val << (byte_idx * 8).
                //
                // Optimized: lut[byte_idx][byte_val] = sum_{bit set in byte_val} w * α^(byte_idx*8 + bit)
                // Precompute basis = [w * α^0, w * α^1, ..., w * α^31].
                let mut basis = [TowerGf128::zero(); 32];
                basis[0] = w;
                for i in 1..32 {
                    basis[i] = basis[i - 1] * BinaryElem32::from_u128(2);
                }
                // Build LUT via XOR combinations.
                for byte_idx in 0..4 {
                    let off = byte_idx * 256;
                    lut[off] = TowerGf128::zero();
                    let bit_base = byte_idx * 8;
                    for byte_val in 1u32..256 {
                        let lsb = byte_val.trailing_zeros() as usize;
                        let prev = (byte_val & (byte_val - 1)) as usize;
                        let bv = byte_val as usize;
                        lut[off + bv] = lut[off + prev] + basis[bit_base + lsb];
                    }
                }

                let in_base = b * new_n + j_block;
                for j_local in 0..actual_block {
                    let s = evals[in_base + j_local].to_u128() as u32;
                    let mul_result = lut[(s & 0xFF) as usize]
                        + lut[256 + ((s >> 8) & 0xFF) as usize]
                        + lut[512 + ((s >> 16) & 0xFF) as usize]
                        + lut[768 + ((s >> 24) & 0xFF) as usize];
                    out_block[j_local] = out_block[j_local] + mul_result;
                }
            }
        });
    output
}

/// Tiled version: loops swapped so that memory access is 1 sequential read
/// stream per b, and outputs are kept in cache during the b iteration.
///
/// For each output block:
///   - Initialize accumulator block to zero
///   - For each b ∈ [0, num_weights):
///       For each j_local ∈ [0, BLOCK):
///           acc[j_local] += weights[b] * evals[b * new_n + j_block + j_local]
///   - Write accumulator block to output
///
/// This avoids 128-way strided reads, replacing them with sequential streams.
pub fn partial_eval_tower_rlc_tiled(
    evals: &[BinaryElem32],
    rs_mono: &[BinaryElem128],
) -> Vec<TowerGf128> {
    use rayon::prelude::*;
    const BLOCK: usize = 4096; // 4096 outputs × 16 bytes = 64 KB block (fits L1)
    let n = evals.len();
    assert!(n.is_power_of_two());
    let k = rs_mono.len();
    let new_n = n >> k;
    let num_weights = 1usize << k;

    // Convert challenges to tower form & build Lagrange weights (same as above).
    let rs_tower: Vec<TowerGf128> = rs_mono.iter().map(|&r| mono_to_tower(r)).collect();
    let mut weights = vec![TowerGf128::zero(); num_weights];
    weights[0] = TowerGf128::one();
    let mut len = 1usize;
    for k_idx in (0..k).rev() {
        let r = rs_tower[k_idx];
        let one_plus_r = r + TowerGf128::one();
        for b in 0..len {
            let w = weights[b];
            weights[b] = w * one_plus_r;
            weights[b + len] = w * r;
        }
        len <<= 1;
    }

    // Process output in BLOCK-sized chunks in parallel.
    let mut output = vec![TowerGf128::zero(); new_n];
    let block_size = BLOCK.min(new_n);
    output
        .par_chunks_mut(block_size)
        .enumerate()
        .for_each(|(blk_idx, out_block)| {
            let j_block = blk_idx * block_size;
            let actual_block = out_block.len();
            // Zero-init the block (already zero from vec! but just to be explicit)
            for o in out_block.iter_mut() {
                *o = TowerGf128::zero();
            }
            for b in 0..num_weights {
                let in_base = b * new_n + j_block;
                let w = weights[b];
                for j_local in 0..actual_block {
                    out_block[j_local] = out_block[j_local] + w * evals[in_base + j_local];
                }
            }
        });
    output
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    #[test]
    fn test_find_generator() {
        let (gamma, coeffs) = find_tower_generator();
        eprintln!("Tower generator γ = {}", gamma.to_u128());
        eprintln!("Minimal poly coeffs (in GF(2^32)):");
        for (i, c) in coeffs.iter().enumerate() {
            eprintln!("  c{} = {:#010x}", i, c.to_u128());
            assert!(is_in_gf2_32(*c), "c{} not in GF(2^32)!", i);
        }
        // Verify γ is a root of p(y) = y^4 + c3*y^3 + c2*y^2 + c1*y + c0
        let g = gamma;
        let g2 = g * g;
        let g3 = g2 * g;
        let g4 = g3 * g;
        let val = g4 + coeffs[3] * g3 + coeffs[2] * g2 + coeffs[1] * g + coeffs[0];
        assert_eq!(
            val,
            BinaryElem128::zero(),
            "γ is not a root of its minimal poly!"
        );
    }

    #[test]
    fn test_tower_add() {
        let a = TowerGf128 {
            coeffs: [
                BinaryElem32::from_u128(1),
                BinaryElem32::from_u128(2),
                BinaryElem32::from_u128(3),
                BinaryElem32::from_u128(4),
            ],
        };
        let b = TowerGf128 {
            coeffs: [
                BinaryElem32::from_u128(5),
                BinaryElem32::from_u128(6),
                BinaryElem32::from_u128(7),
                BinaryElem32::from_u128(8),
            ],
        };
        let c = a + b;
        assert_eq!(c.coeffs[0], BinaryElem32::from_u128(1 ^ 5));
        assert_eq!(c.coeffs[1], BinaryElem32::from_u128(2 ^ 6));
    }

    #[test]
    fn test_tower_mul_by_one() {
        let a = TowerGf128 {
            coeffs: [
                BinaryElem32::from_u128(0x12345678),
                BinaryElem32::from_u128(0xDEADBEEF),
                BinaryElem32::from_u128(0xCAFEBABE),
                BinaryElem32::from_u128(0x01020304),
            ],
        };
        let one = TowerGf128::one();
        assert_eq!(a * one, a);
        assert_eq!(one * a, a);
    }

    #[test]
    fn test_roundtrip_iso() {
        let mut rng = rand::rng();
        for _ in 0..100 {
            let t = TowerGf128 {
                coeffs: [rng.random(), rng.random(), rng.random(), rng.random()],
            };
            let mono = tower_to_mono(t);
            let back = mono_to_tower(mono);
            assert_eq!(t, back, "roundtrip failed for {:?}", t);
        }
    }

    #[test]
    fn test_iso_preserves_mul() {
        let mut rng = rand::rng();
        for _ in 0..100 {
            let a = TowerGf128 {
                coeffs: [rng.random(), rng.random(), rng.random(), rng.random()],
            };
            let b = TowerGf128 {
                coeffs: [rng.random(), rng.random(), rng.random(), rng.random()],
            };
            let tower_prod = tower_to_mono(a * b);
            let mono_prod = tower_to_mono(a) * tower_to_mono(b);
            assert_eq!(
                tower_prod, mono_prod,
                "isomorphism doesn't preserve multiplication"
            );
        }
    }

    #[test]
    fn test_iso_preserves_base_embed() {
        let mut rng = rand::rng();
        for _ in 0..100 {
            let x: BinaryElem32 = rng.random();
            let tower = TowerGf128::from_base(x);
            let via_tower = tower_to_mono(tower);
            let direct = BinaryElem128::from(x);
            assert_eq!(via_tower, direct, "base embedding mismatch for {:?}", x);
        }
    }

    #[test]
    fn test_tower_to_mono_lut_matches() {
        let mut rng = rand::rng();
        for _ in 0..100 {
            let t = TowerGf128 {
                coeffs: [rng.random(), rng.random(), rng.random(), rng.random()],
            };
            let slow = tower_to_mono(t);
            let fast = tower_to_mono_lut(t);
            assert_eq!(slow, fast, "byte-LUT iso mismatch for {:?}", t);
        }
    }

    /// Reference scalar mul (no SIMD), used by NEON correctness test.
    fn tower_scalar_mul_ref(t: TowerGf128, scalar: BinaryElem32) -> TowerGf128 {
        TowerGf128 {
            coeffs: [
                t.coeffs[0] * scalar,
                t.coeffs[1] * scalar,
                t.coeffs[2] * scalar,
                t.coeffs[3] * scalar,
            ],
        }
    }

    #[test]
    fn test_scalar_mul_dispatch_matches_ref() {
        let mut rng = rand::rng();
        for _ in 0..1000 {
            let t = TowerGf128 {
                coeffs: [rng.random(), rng.random(), rng.random(), rng.random()],
            };
            let s: BinaryElem32 = rng.random();
            let via_op = t * s; // hits NEON on aarch64
            let via_ref = tower_scalar_mul_ref(t, s); // pure portable
            assert_eq!(via_op, via_ref, "scalar mul mismatch: t={:?}, s={:?}", t, s);
        }
    }

    #[test]
    fn test_partial_eval_mixed_dispatch_matches_generic() {
        // Verifies the TypeId dispatch in partial_eval_mixed correctly
        // routes BinaryElem32 → BinaryElem128 to the fast tower path,
        // and that fast and slow paths agree on output.
        use crate::multilinear_poly::{partial_eval_mixed, MultiLinearPoly};
        let mut rng = rand::rng();
        for log_n in [4, 8, 12] {
            let n = 1usize << log_n;
            let evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
            for k in 1..=log_n {
                let challenges: Vec<BinaryElem128> = (0..k).map(|_| rng.random()).collect();

                // Goes through fast path (TypeId match)
                let fast = partial_eval_mixed::<BinaryElem32, BinaryElem128>(&evals, &challenges);

                // Manual generic computation (slow path equivalent)
                let mut buf: Vec<BinaryElem128> =
                    evals.iter().map(|&t| BinaryElem128::from(t)).collect();
                for &r in &challenges {
                    let half = buf.len() / 2;
                    let mut next = vec![BinaryElem128::zero(); half];
                    for i in 0..half {
                        let a = buf[i];
                        let b = buf[i + half];
                        next[i] = a + r * (a + b);
                    }
                    buf = next;
                }
                let slow = MultiLinearPoly::new(buf);

                assert_eq!(
                    fast.evals, slow.evals,
                    "fast vs slow mismatch at log_n={}, k={}",
                    log_n, k
                );
            }
        }
    }

    #[test]
    fn test_partial_eval_tower_rlc_tiled_matches() {
        let mut rng = rand::rng();
        for log_n in [4, 8, 14] {
            let n = 1usize << log_n;
            let evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
            for k in 1..=log_n {
                let challenges: Vec<BinaryElem128> = (0..k).map(|_| rng.random()).collect();
                let untiled = partial_eval_tower_rlc(&evals, &challenges);
                let tiled = partial_eval_tower_rlc_tiled(&evals, &challenges);
                let tiled_lut = partial_eval_tower_rlc_tiled_lut(&evals, &challenges);
                assert_eq!(
                    untiled, tiled,
                    "tiled vs untiled mismatch at log_n={}, k={}",
                    log_n, k
                );
                assert_eq!(
                    untiled, tiled_lut,
                    "tiled_lut vs untiled mismatch at log_n={}, k={}",
                    log_n, k
                );
            }
        }
    }

    #[test]
    fn test_partial_eval_tower_rlc_matches_mono() {
        use crate::multilinear_poly::partial_eval_mixed;
        let mut rng = rand::rng();
        for log_n in [4, 8, 10] {
            let n = 1usize << log_n;
            let evals: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
            for k in 1..=log_n {
                let challenges: Vec<BinaryElem128> = (0..k).map(|_| rng.random()).collect();
                let mono_result =
                    partial_eval_mixed::<BinaryElem32, BinaryElem128>(&evals, &challenges);
                let tower_result = partial_eval_tower_rlc(&evals, &challenges);
                let tower_iso: Vec<BinaryElem128> =
                    tower_result.iter().map(|&t| tower_to_mono_lut(t)).collect();
                assert_eq!(
                    mono_result.evals, tower_iso,
                    "tower RLC mismatch at log_n={}, k={}",
                    log_n, k
                );
            }
        }
    }
}
