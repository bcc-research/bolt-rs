//! Optimized expander encode for the GF(2^8)-extension field (Gf2p32Direct).
//!
//! 8-bit coefficient × 4-byte element = 4 independent GF(2^8) multiplies.
//! Using packed CLMUL: zero-extend each 4-byte element to 8 bytes (16-bit spacing),
//! CLMUL with 8-bit coeff, accumulate in 64-bit, reduce 4 × 16-bit mod GF(2^8).
//!
//! Data is stored as ColMajorMatrix<BinaryElem32> (same 4-byte layout as Gf2p32Direct).

use super::ExpanderMatrix;
use crate::binary_fields::{BinaryElem32, BinaryElem8};
use crate::extension_fields::ConwayGf8;
use crate::matrix::ColMajorMatrix;

#[cfg(target_arch = "aarch64")]
const CACHE_LINE_SIZE: usize = 128;
#[cfg(not(target_arch = "aarch64"))]
const CACHE_LINE_SIZE: usize = 64;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_l1(ptr: *const u8) {
    std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
}
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_l1(ptr: *const u8) {
    std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) ptr, options(nostack, preserves_flags));
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn prefetch_l1(_ptr: *const u8) {}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_l2(ptr: *const u8) {
    std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T1);
}
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_l2(ptr: *const u8) {
    std::arch::asm!("prfm pldl2keep, [{ptr}]", ptr = in(reg) ptr, options(nostack, preserves_flags));
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn prefetch_l2(_ptr: *const u8) {}

#[inline(always)]
unsafe fn prefetch_column_l1(ptr: *const u8, byte_stride: usize) {
    let mut off = 0;
    while off < byte_stride {
        prefetch_l1(ptr.add(off));
        off += CACHE_LINE_SIZE;
    }
}

#[inline(always)]
unsafe fn prefetch_column_l2(ptr: *const u8, byte_stride: usize) {
    let mut off = 0;
    while off < byte_stride {
        prefetch_l2(ptr.add(off));
        off += CACHE_LINE_SIZE;
    }
}

impl ExpanderMatrix<BinaryElem8> {
    /// Extension-field expander encode: 8-bit coefficients × Gf2p32Direct data.
    ///
    /// Each coefficient × element does 4 independent GF(2^8) multiplies,
    /// computed via packed CLMUL (16-bit byte spacing). Data is stored as
    /// ColMajorMatrix<BinaryElem32> (same byte layout as Gf2p32Direct).
    ///
    /// L1/L2 prefetching, Rayon parallel over constraints.
    pub fn encode_matrix_ext_field_8(&self, mat: &mut ColMajorMatrix<BinaryElem32>) {
        use rayon::prelude::*;

        let nrows = mat.num_rows();
        let num_constraints = self.constraints.len();
        let col_stride = nrows * 4;

        assert!(
            mat.num_cols() >= self.msg_len + num_constraints,
            "Matrix must have at least msg_len + num_constraints columns"
        );

        let data_addr = mat.as_mut_slice().as_mut_ptr() as usize;
        let msg_len = self.msg_len;
        let constraints = &self.constraints;

        let cache = crate::cache_info::CacheInfo::get();
        let pf = cache.prefetch_config(col_stride, nrows * 8);
        let prefetch_depth = pf.l1_depth;

        constraints
            .par_iter()
            .enumerate()
            .for_each(|(ci, constraint)| {
                // Accumulator: nrows × u64, each holding 4 × 16-bit GF(2^8) partial products.
                let mut acc = vec![0u64; nrows];
                let parity_off = (msg_len + ci) * nrows;
                unsafe {
                    let parity_ptr = (data_addr as *mut u32).add(parity_off);
                    let acc_ptr = acc.as_mut_ptr();

                    prefetch_column_l1(parity_ptr as *const u8, col_stride);
                    prefetch_column_l1(acc_ptr as *const u8, nrows * 8);

                    let ramp = constraint.len().min(prefetch_depth);
                    for i in 0..ramp {
                        let col_ptr = (data_addr as *const u8).add(constraint[i].0 * col_stride);
                        prefetch_column_l1(col_ptr, col_stride);
                    }

                    let d = constraint.len();
                    for (entry_idx, &(idx, coeff)) in constraint.iter().enumerate() {
                        let src_ptr = (data_addr as *const u32).add(idx * nrows);

                        if entry_idx + prefetch_depth < d {
                            let ahead_idx = constraint[entry_idx + prefetch_depth].0;
                            let ahead_ptr = (data_addr as *const u8).add(ahead_idx * col_stride);
                            prefetch_column_l1(ahead_ptr, col_stride);
                        }

                        if pf.l2_depth > 0
                            && entry_idx < pf.l2_depth
                            && ci + 1 < num_constraints
                            && entry_idx < constraints[ci + 1].len()
                        {
                            let next_idx = constraints[ci + 1][entry_idx].0;
                            let next_ptr = (data_addr as *const u8).add(next_idx * col_stride);
                            prefetch_column_l2(next_ptr, col_stride);
                        }

                        let coeff_raw = coeff.0 .0;
                        ext_clmul_accumulate(acc_ptr, src_ptr, coeff_raw, nrows);
                    }

                    // Reduce 4 × 16-bit slots to 4 × 8-bit GF(2^8), XOR into parity.
                    ext_reduce_acc_to_parity(parity_ptr, acc_ptr, nrows);
                }
            });
    }
}

impl ExpanderMatrix<ConwayGf8> {
    /// Conway GF(2^8) expander encode: ConwayGf8 coefficients × Conway 4-byte data.
    /// Operates directly on ColMajorMatrix<Gf2p32Direct>.
    pub fn encode_matrix_conway(
        &self,
        mat: &mut ColMajorMatrix<crate::extension_fields::Gf2p32Direct>,
    ) {
        use rayon::prelude::*;

        let nrows = mat.num_rows();
        let num_constraints = self.constraints.len();
        let col_stride = nrows * 4;

        assert!(mat.num_cols() >= self.msg_len + num_constraints);

        let data_addr = mat.as_mut_slice().as_mut_ptr() as usize;
        let msg_len = self.msg_len;
        let constraints = &self.constraints;
        let cache = crate::cache_info::CacheInfo::get();
        let pf = cache.prefetch_config(col_stride, nrows * 8);
        let prefetch_depth = pf.l1_depth;

        constraints
            .par_iter()
            .enumerate()
            .for_each(|(ci, constraint)| {
                let mut acc = vec![0u64; nrows];
                let parity_off = (msg_len + ci) * nrows;
                unsafe {
                    let parity_ptr = (data_addr as *mut u32).add(parity_off);
                    let acc_ptr = acc.as_mut_ptr();

                    prefetch_column_l1(parity_ptr as *const u8, col_stride);
                    prefetch_column_l1(acc_ptr as *const u8, nrows * 8);

                    let ramp = constraint.len().min(prefetch_depth);
                    for i in 0..ramp {
                        let col_ptr = (data_addr as *const u8).add(constraint[i].0 * col_stride);
                        prefetch_column_l1(col_ptr, col_stride);
                    }

                    let d = constraint.len();
                    for (entry_idx, &(idx, coeff)) in constraint.iter().enumerate() {
                        let src_ptr = (data_addr as *const u32).add(idx * nrows);

                        if entry_idx + prefetch_depth < d {
                            let ahead_idx = constraint[entry_idx + prefetch_depth].0;
                            prefetch_column_l1(
                                (data_addr as *const u8).add(ahead_idx * col_stride),
                                col_stride,
                            );
                        }
                        if pf.l2_depth > 0
                            && entry_idx < pf.l2_depth
                            && ci + 1 < num_constraints
                            && entry_idx < constraints[ci + 1].len()
                        {
                            let next_idx = constraints[ci + 1][entry_idx].0;
                            prefetch_column_l2(
                                (data_addr as *const u8).add(next_idx * col_stride),
                                col_stride,
                            );
                        }

                        let coeff_raw = coeff.0; // ConwayGf8 → raw byte
                        ext_clmul_accumulate(acc_ptr, src_ptr, coeff_raw, nrows);
                    }

                    ext_reduce_acc_to_parity(parity_ptr, acc_ptr, nrows);
                }
            });
    }
}

// ── Packed CLMUL accumulate (extension field) ──────────────────────────────

/// Accumulate: for each row, zero-extend src[row] bytes to 16-bit spacing,
/// CLMUL with 8-bit coeff, XOR into acc[row].
fn ext_clmul_accumulate(acc: *mut u64, src: *const u32, coeff: u8, nrows: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        ext_clmul_accumulate_x86(acc, src, coeff, nrows);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        ext_clmul_accumulate_arm(acc, src, coeff, nrows);
        return;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        target_arch = "aarch64"
    )))]
    {
        // Scalar fallback
        for r in 0..nrows {
            unsafe {
                let val = *src.add(r);
                let expanded = (val & 0xFF) as u64
                    | (((val >> 8) & 0xFF) as u64) << 16
                    | (((val >> 16) & 0xFF) as u64) << 32
                    | (((val >> 24) & 0xFF) as u64) << 48;
                // Software carryless multiply 8×64
                let mut prod = 0u64;
                for i in 0..8 {
                    if (coeff >> i) & 1 != 0 {
                        prod ^= expanded << i;
                    }
                }
                *acc.add(r) ^= prod;
            }
        }
    }
}

/// Reduce acc (4×16-bit slots per u64) → 4×8-bit GF(2^8), XOR into parity column.
fn ext_reduce_acc_to_parity(parity: *mut u32, acc: *const u64, nrows: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        ext_reduce_acc_to_parity_x86(parity, acc, nrows);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        ext_reduce_acc_to_parity_arm(parity, acc, nrows);
        return;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64"
    )))]
    for r in 0..nrows {
        unsafe {
            let val = *acc.add(r);
            let b0 = mod_conway_8((val & 0xFFFF) as u16);
            let b1 = mod_conway_8(((val >> 16) & 0xFFFF) as u16);
            let b2 = mod_conway_8(((val >> 32) & 0xFFFF) as u16);
            let b3 = mod_conway_8((val >> 48) as u16);
            let reduced =
                b0 as u32 | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24);
            *parity.add(r) ^= reduced;
        }
    }
}

// ── x86_64 ─────────────────────────────────────────────────────────────────

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
unsafe fn ext_clmul_accumulate_x86(acc: *mut u64, src: *const u32, coeff: u8, nrows: usize) {
    use std::arch::x86_64::*;

    let c_vec = _mm_set_epi64x(0, coeff as i64);
    let zero = _mm_setzero_si128();
    let mut row = 0usize;

    while row + 2 <= nrows {
        // Load 2 × u32
        let s0 = *src.add(row);
        let s1 = *src.add(row + 1);

        // Zero-extend bytes to 16-bit: _mm_unpacklo_epi8 with zeros
        let d0 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(s0 as i32), zero);
        let d1 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(s1 as i32), zero);

        // CLMUL: coeff(8-bit) × packed-data(64-bit) → 64-bit products
        let p0 = _mm_clmulepi64_si128(c_vec, d0, 0x00);
        let p1 = _mm_clmulepi64_si128(c_vec, d1, 0x00);

        *acc.add(row) ^= _mm_extract_epi64(p0, 0) as u64;
        *acc.add(row + 1) ^= _mm_extract_epi64(p1, 0) as u64;
        row += 2;
    }
    if row < nrows {
        let s = *src.add(row);
        let d = _mm_unpacklo_epi8(_mm_cvtsi32_si128(s as i32), zero);
        let p = _mm_clmulepi64_si128(c_vec, d, 0x00);
        *acc.add(row) ^= _mm_extract_epi64(p, 0) as u64;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
unsafe fn ext_reduce_acc_to_parity_x86(parity: *mut u32, acc: *const u64, nrows: usize) {
    use std::arch::x86_64::*;

    let mask_ff = _mm_set1_epi16(0xFF);

    let mut row = 0usize;
    while row + 2 <= nrows {
        // Load 2 × u64 accumulators
        let a0 = _mm_set_epi64x(0, *acc.add(row) as i64);
        let a1 = _mm_set_epi64x(0, *acc.add(row + 1) as i64);

        // Barrett reduce each: 4 × 16-bit → 4 × 8-bit
        let r0 = ext_barrett_reduce_x86(a0, mask_ff);
        let r1 = ext_barrett_reduce_x86(a1, mask_ff);

        // XOR into parity
        *parity.add(row) ^= r0;
        *parity.add(row + 1) ^= r1;
        row += 2;
    }
    if row < nrows {
        let a = _mm_set_epi64x(0, *acc.add(row) as i64);
        *parity.add(row) ^= ext_barrett_reduce_x86(a, mask_ff);
    }
}

/// Reduce 4 × 16-bit slots → u32 with 4 × 8-bit Conway-GF(2^8).
/// Conway polynomial: x^8+x^4+x^3+x^2+1 (0x11D), R = 0x1D.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
unsafe fn ext_barrett_reduce_x86(
    val: std::arch::x86_64::__m128i,
    mask_ff: std::arch::x86_64::__m128i,
) -> u32 {
    use std::arch::x86_64::*;

    let hi = _mm_srli_epi16(val, 8);
    let lo = _mm_and_si128(val, mask_ff);

    // hi * R = hi ^ (hi<<2) ^ (hi<<3) ^ (hi<<4), where R = x^4+x^3+x^2+1
    let prod = _mm_xor_si128(
        _mm_xor_si128(hi, _mm_slli_epi16(hi, 2)),
        _mm_xor_si128(_mm_slli_epi16(hi, 3), _mm_slli_epi16(hi, 4)),
    );
    let combined = _mm_xor_si128(lo, _mm_and_si128(prod, mask_ff));
    // Re-reduce overflow bits 8-10
    let overflow = _mm_srli_epi16(prod, 8);
    let prod2 = _mm_xor_si128(
        _mm_xor_si128(overflow, _mm_slli_epi16(overflow, 2)),
        _mm_xor_si128(_mm_slli_epi16(overflow, 3), _mm_slli_epi16(overflow, 4)),
    );
    let res = _mm_and_si128(_mm_xor_si128(combined, prod2), mask_ff);
    let packed = _mm_packus_epi16(res, res);
    _mm_cvtsi128_si32(packed) as u32
}

// ── aarch64 ────────────────────────────────────────────────────────────────

#[cfg(target_arch = "aarch64")]
unsafe fn ext_clmul_accumulate_arm(acc: *mut u64, src: *const u32, coeff: u8, nrows: usize) {
    use std::arch::aarch64::*;

    let c = coeff as u64;
    let mut row = 0usize;

    while row + 2 <= nrows {
        let s0 = *src.add(row) as u64;
        let s1 = *src.add(row + 1) as u64;

        // Zero-extend bytes: use NEON
        let d0 = vget_lane_u64(
            vreinterpret_u64_u16(vget_low_u16(vmovl_u8(vcreate_u8(s0)))),
            0,
        );
        let d1 = vget_lane_u64(
            vreinterpret_u64_u16(vget_low_u16(vmovl_u8(vcreate_u8(s1)))),
            0,
        );

        let p0 = vmull_p64(c, d0);
        let p1 = vmull_p64(c, d1);
        *acc.add(row) ^= vgetq_lane_u64(vreinterpretq_u64_p128(p0), 0);
        *acc.add(row + 1) ^= vgetq_lane_u64(vreinterpretq_u64_p128(p1), 0);
        row += 2;
    }
    if row < nrows {
        let s = *src.add(row) as u64;
        let d = vget_lane_u64(
            vreinterpret_u64_u16(vget_low_u16(vmovl_u8(vcreate_u8(s)))),
            0,
        );
        let p = vmull_p64(c, d);
        *acc.add(row) ^= vgetq_lane_u64(vreinterpretq_u64_p128(p), 0);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn ext_reduce_acc_to_parity_arm(parity: *mut u32, acc: *const u64, nrows: usize) {
    use std::arch::aarch64::*;

    let mask_ff = vdup_n_u16(0xFF);

    for row in 0..nrows {
        let val = *acc.add(row);
        let v = vreinterpret_u16_u64(vcreate_u64(val));

        let hi = vshr_n_u16(v, 8);
        let lo = vand_u16(v, mask_ff);

        // Conway Barrett: hi * R where R = x^4+x^3+x^2+1 = 0x1D
        let prod = veor_u16(
            veor_u16(hi, vshl_n_u16(hi, 2)),
            veor_u16(vshl_n_u16(hi, 3), vshl_n_u16(hi, 4)),
        );
        let combined = veor_u16(lo, vand_u16(prod, mask_ff));
        let overflow = vshr_n_u16(prod, 8);
        let prod2 = veor_u16(
            veor_u16(overflow, vshl_n_u16(overflow, 2)),
            veor_u16(vshl_n_u16(overflow, 3), vshl_n_u16(overflow, 4)),
        );
        let res = vand_u16(veor_u16(combined, prod2), mask_ff);

        let narrow = vmovn_u16(vcombine_u16(res, res));
        let reduced = vget_lane_u32(vreinterpret_u32_u8(narrow), 0);
        *parity.add(row) ^= reduced;
    }
}
