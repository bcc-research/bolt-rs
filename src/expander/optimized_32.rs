//! Optimized 32-bit coefficient expander encode.
//!
//! CLMUL(coeff_32, data_32) → u64 accumulator, then mod_irreducible_32 reduction.
//! Rayon parallelism, cache blocking, L1/L2 prefetching.

use super::ExpanderMatrix;
use crate::binary_fields::{BinaryElem, BinaryElem32};
use crate::matrix::ColMajorMatrix;

/// L1-block size for fused accumulate + reduce.
/// 2 × BLOCK_ROWS × 8 bytes (acc) + BLOCK_ROWS × 4 bytes (src) ≈ 20 KB fits in L1.
const BLOCK_ROWS: usize = 1024;

#[cfg(target_arch = "aarch64")]
const CACHE_LINE_SIZE: usize = 128;
#[cfg(not(target_arch = "aarch64"))]
const CACHE_LINE_SIZE: usize = 64;

// ── Prefetch helpers ────────────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_l1(ptr: *const u8) {
    use std::arch::x86_64::*;
    _mm_prefetch(ptr as *const i8, _MM_HINT_T0);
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
    use std::arch::x86_64::*;
    _mm_prefetch(ptr as *const i8, _MM_HINT_T1);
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

// ── Encode implementation ──────────────────────────────────────────────────

impl ExpanderMatrix<BinaryElem32> {
    /// Deferred-reduce inner product encode for BinaryElem32 coefficients.
    ///
    /// CLMUL(coeff_32, data_32) → u64 accumulator, then mod_irreducible_32 reduction.
    /// Dynamic L1 prefetch + L2 cross-constraint prefetch. Rayon parallel.
    pub fn encode_matrix_inner_product_deferred_32(&self, mat: &mut ColMajorMatrix<BinaryElem32>) {
        self.encode_matrix_inner_product_deferred_32_offset(mat, 0, self.msg_len);
    }

    /// Encode with explicit src/dst base offsets (used by Brakedown).
    pub fn encode_matrix_inner_product_deferred_32_offset(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        src_base: usize,
        dst_base: usize,
    ) {
        use rayon::prelude::*;

        let nrows = mat.num_rows();
        let mat_ptr = mat.as_mut_slice().as_mut_ptr() as *mut u32 as usize;
        let src_byte_base = mat_ptr + src_base * nrows * 4;
        let dst_byte_base = mat_ptr + dst_base * nrows * 4;
        let col_stride = nrows * 4;

        let cache = crate::cache_info::CacheInfo::get();
        let acc_overhead = nrows.min(BLOCK_ROWS) * 8;
        let pf = cache.prefetch_config(col_stride, acc_overhead);
        let prefetch_depth = pf.l1_depth;

        let num_constraints = self.constraints.len();
        let constraints = &self.constraints;

        constraints
            .par_iter()
            .enumerate()
            .for_each(|(ci, constraint)| {
                let dst_ptr = (dst_byte_base + ci * col_stride) as *mut u32;

                if nrows <= BLOCK_ROWS {
                    let mut acc = vec![0u64; nrows];
                    unsafe {
                        // Prefetch dst and acc
                        prefetch_column_l1(dst_ptr as *const u8, col_stride);
                        prefetch_column_l1(acc.as_ptr() as *const u8, nrows * 8);

                        // Ramp-up: prefetch first few source columns
                        let ramp = constraint.len().min(prefetch_depth);
                        for i in 0..ramp {
                            let col_ptr =
                                (src_byte_base + constraint[i].0 * col_stride) as *const u8;
                            prefetch_column_l1(col_ptr, col_stride);
                        }

                        let d = constraint.len();
                        for (entry_idx, &(pos, coeff)) in constraint.iter().enumerate() {
                            let src_ptr = (src_byte_base + pos * col_stride) as *const u32;

                            // L1 prefetch: sliding window
                            if entry_idx + prefetch_depth < d {
                                let ahead_pos = constraint[entry_idx + prefetch_depth].0;
                                let ahead_ptr =
                                    (src_byte_base + ahead_pos * col_stride) as *const u8;
                                prefetch_column_l1(ahead_ptr, col_stride);
                            }

                            // L2 prefetch: next constraint's columns
                            if pf.l2_depth > 0
                                && entry_idx < pf.l2_depth
                                && ci + 1 < num_constraints
                                && entry_idx < constraints[ci + 1].len()
                            {
                                let next_pos = constraints[ci + 1][entry_idx].0;
                                let next_ptr = (src_byte_base + next_pos * col_stride) as *const u8;
                                prefetch_column_l2(next_ptr, col_stride);
                            }

                            clmul_accumulate_32(
                                acc.as_mut_ptr(),
                                src_ptr,
                                coeff.to_u128() as u32,
                                nrows,
                            );
                        }
                    }
                    reduce_acc_to_column(dst_ptr, acc.as_ptr(), nrows);
                } else {
                    let mut acc = vec![0u64; BLOCK_ROWS];
                    let full_blocks = nrows / BLOCK_ROWS;
                    let tail = nrows % BLOCK_ROWS;

                    for blk in 0..full_blocks {
                        let row_off = blk * BLOCK_ROWS;
                        for v in acc.iter_mut() {
                            *v = 0;
                        }
                        for &(pos, coeff) in constraint.iter() {
                            let src_ptr = (src_byte_base + pos * col_stride) as *const u32;
                            clmul_accumulate_32(
                                acc.as_mut_ptr(),
                                unsafe { src_ptr.add(row_off) },
                                coeff.to_u128() as u32,
                                BLOCK_ROWS,
                            );
                        }
                        reduce_acc_to_column(
                            unsafe { dst_ptr.add(row_off) },
                            acc.as_ptr(),
                            BLOCK_ROWS,
                        );
                    }

                    if tail > 0 {
                        let row_off = full_blocks * BLOCK_ROWS;
                        for v in acc[..tail].iter_mut() {
                            *v = 0;
                        }
                        for &(pos, coeff) in constraint.iter() {
                            let src_ptr = (src_byte_base + pos * col_stride) as *const u32;
                            clmul_accumulate_32(
                                acc.as_mut_ptr(),
                                unsafe { src_ptr.add(row_off) },
                                coeff.to_u128() as u32,
                                tail,
                            );
                        }
                        reduce_acc_to_column(unsafe { dst_ptr.add(row_off) }, acc.as_ptr(), tail);
                    }
                }
            });
    }

    /// XOR-only encode for GF(2) expanders (all coefficients are 1).
    /// Uses the same pipeline structure as CLMUL (SIMD loads, L1/L2 prefetch,
    /// local accumulator) but with XOR instead of CLMUL+reduce.
    pub fn encode_matrix_xor_only(&self, mat: &mut ColMajorMatrix<BinaryElem32>) {
        self.encode_matrix_xor_only_offset(mat, 0, self.msg_len);
    }

    pub fn encode_matrix_xor_only_offset(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        src_base: usize,
        dst_base: usize,
    ) {
        use rayon::prelude::*;

        let nrows = mat.num_rows();
        let mat_ptr = mat.as_mut_slice().as_mut_ptr() as *mut u32 as usize;
        let src_byte_base = mat_ptr + src_base * nrows * 4;
        let dst_byte_base = mat_ptr + dst_base * nrows * 4;
        let col_stride = nrows * 4;

        let cache = crate::cache_info::CacheInfo::get();
        let pf = cache.prefetch_config(col_stride, 0);
        let prefetch_depth = pf.l1_depth;

        let num_constraints = self.constraints.len();
        let constraints = &self.constraints;

        constraints
            .par_iter()
            .enumerate()
            .for_each(|(ci, constraint)| {
                let dst_ptr = (dst_byte_base + ci * col_stride) as *mut u32;

                // Local vec accumulator — same pattern as CLMUL path
                let mut acc = vec![0u32; nrows];
                unsafe {
                    prefetch_column_l1(dst_ptr as *const u8, col_stride);
                    prefetch_column_l1(acc.as_ptr() as *const u8, nrows * 4);

                    let ramp = constraint.len().min(prefetch_depth);
                    for i in 0..ramp {
                        let col_ptr = (src_byte_base + constraint[i].0 * col_stride) as *const u8;
                        prefetch_column_l1(col_ptr, col_stride);
                    }

                    let d = constraint.len();
                    for (entry_idx, &(pos, _)) in constraint.iter().enumerate() {
                        let src_ptr = (src_byte_base + pos * col_stride) as *const u32;

                        if entry_idx + prefetch_depth < d {
                            let ahead_pos = constraint[entry_idx + prefetch_depth].0;
                            prefetch_column_l1(
                                (src_byte_base + ahead_pos * col_stride) as *const u8,
                                col_stride,
                            );
                        }

                        if pf.l2_depth > 0
                            && entry_idx < pf.l2_depth
                            && ci + 1 < num_constraints
                            && entry_idx < constraints[ci + 1].len()
                        {
                            let next_pos = constraints[ci + 1][entry_idx].0;
                            prefetch_column_l2(
                                (src_byte_base + next_pos * col_stride) as *const u8,
                                col_stride,
                            );
                        }

                        // Inline SIMD XOR — avoid function call dispatch overhead
                        {
                            let dp = acc.as_mut_ptr();
                            let sp = src_ptr;
                            let mut r = 0;
                            #[cfg(target_arch = "aarch64")]
                            {
                                use std::arch::aarch64::*;
                                while r + 8 <= nrows {
                                    let d0 = dp.add(r);
                                    let d1 = dp.add(r + 4);
                                    vst1q_u32(d0, veorq_u32(vld1q_u32(d0), vld1q_u32(sp.add(r))));
                                    vst1q_u32(
                                        d1,
                                        veorq_u32(vld1q_u32(d1), vld1q_u32(sp.add(r + 4))),
                                    );
                                    r += 8;
                                }
                            }
                            // Scalar tail (also main loop on non-SIMD platforms)
                            while r + 4 <= nrows {
                                *dp.add(r) ^= *sp.add(r);
                                *dp.add(r + 1) ^= *sp.add(r + 1);
                                *dp.add(r + 2) ^= *sp.add(r + 2);
                                *dp.add(r + 3) ^= *sp.add(r + 3);
                                r += 4;
                            }
                        }
                    }

                    // Single write to destination
                    std::ptr::copy_nonoverlapping(acc.as_ptr(), dst_ptr, nrows);
                }
            });
    }
}

// ── CLMUL accumulate ────────────────────────────────────────────────────────

pub(crate) fn clmul_accumulate_32(acc: *mut u64, src: *const u32, coeff: u32, nrows: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("pclmulqdq") {
            unsafe {
                clmul_accumulate_32_x86(acc, src, coeff, nrows);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            clmul_accumulate_32_arm(acc, src, coeff, nrows);
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for r in 0..nrows {
        unsafe {
            *acc.add(r) ^= clmul_scalar(*src.add(r) as u64, coeff as u64);
        }
    }
}

pub(crate) fn reduce_acc_to_column(dst: *mut u32, acc: *const u64, nrows: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("sse2") {
            unsafe {
                reduce_acc_to_column_x86(dst, acc, nrows);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            reduce_acc_to_column_arm(dst, acc, nrows);
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for r in 0..nrows {
        unsafe {
            let val = *acc.add(r);
            *dst.add(r) = mod_reduce_32((val >> 32) as u32, val as u32);
        }
    }
}

// ── x86_64 implementations ─────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn clmul_accumulate_32_x86(acc: *mut u64, src: *const u32, coeff: u32, nrows: usize) {
    use std::arch::x86_64::*;

    let c_vec = _mm_set_epi64x(coeff as i64, coeff as i64);
    let zeros = _mm_setzero_si128();
    let quads = nrows / 4;

    for i in 0..quads {
        let base = i * 4;
        let raw = _mm_loadu_si128(src.add(base) as *const __m128i);
        let d01 = _mm_unpacklo_epi32(raw, zeros);
        let d23 = _mm_unpackhi_epi32(raw, zeros);

        let p0 = _mm_clmulepi64_si128(c_vec, d01, 0x00);
        let p1 = _mm_clmulepi64_si128(c_vec, d01, 0x11);
        let p2 = _mm_clmulepi64_si128(c_vec, d23, 0x00);
        let p3 = _mm_clmulepi64_si128(c_vec, d23, 0x11);

        *acc.add(base) ^= _mm_extract_epi64(p0, 0) as u64;
        *acc.add(base + 1) ^= _mm_extract_epi64(p1, 0) as u64;
        *acc.add(base + 2) ^= _mm_extract_epi64(p2, 0) as u64;
        *acc.add(base + 3) ^= _mm_extract_epi64(p3, 0) as u64;
    }

    for r in (quads * 4)..nrows {
        let d = _mm_set_epi64x(0, *src.add(r) as i64);
        let p = _mm_clmulepi64_si128(_mm_set_epi64x(0, coeff as i64), d, 0x00);
        *acc.add(r) ^= _mm_extract_epi64(p, 0) as u64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn reduce_acc_to_column_x86(dst: *mut u32, acc: *const u64, nrows: usize) {
    use std::arch::x86_64::*;

    let quads = nrows / 4;
    for i in 0..quads {
        let base = i * 4;
        let a0 = *acc.add(base);
        let a1 = *acc.add(base + 1);
        let a2 = *acc.add(base + 2);
        let a3 = *acc.add(base + 3);
        let hi = _mm_set_epi32(
            (a3 >> 32) as i32,
            (a2 >> 32) as i32,
            (a1 >> 32) as i32,
            (a0 >> 32) as i32,
        );
        let lo = _mm_set_epi32(a3 as i32, a2 as i32, a1 as i32, a0 as i32);
        let result = crate::binary_fields::simd_mod_irreducible_32_x4(hi, lo);
        _mm_storeu_si128(dst.add(base) as *mut __m128i, result);
    }
    for r in (quads * 4)..nrows {
        let val = *acc.add(r);
        *dst.add(r) = mod_reduce_32((val >> 32) as u32, val as u32);
    }
}

// ── aarch64 implementations ────────────────────────────────────────────────

#[cfg(target_arch = "aarch64")]
unsafe fn clmul_accumulate_32_arm(acc: *mut u64, src: *const u32, coeff: u32, nrows: usize) {
    use std::arch::aarch64::*;

    let c = coeff as u64;
    let mut r = 0usize;

    while r + 2 <= nrows {
        let s0 = *src.add(r) as u64;
        let s1 = *src.add(r + 1) as u64;
        let p0 = vmull_p64(s0, c);
        let p1 = vmull_p64(s1, c);
        *acc.add(r) ^= vgetq_lane_u64(vreinterpretq_u64_p128(p0), 0);
        *acc.add(r + 1) ^= vgetq_lane_u64(vreinterpretq_u64_p128(p1), 0);
        r += 2;
    }
    if r < nrows {
        let s = *src.add(r) as u64;
        let p = vmull_p64(s, c);
        *acc.add(r) ^= vgetq_lane_u64(vreinterpretq_u64_p128(p), 0);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn reduce_acc_to_column_arm(dst: *mut u32, acc: *const u64, nrows: usize) {
    use std::arch::aarch64::*;

    let quads = nrows / 4;
    for i in 0..quads {
        let base = i * 4;
        let a0 = *acc.add(base);
        let a1 = *acc.add(base + 1);
        let a2 = *acc.add(base + 2);
        let a3 = *acc.add(base + 3);

        let hi = vcreate_u32((((a0 >> 32) as u32) as u64) | ((((a1 >> 32) as u32) as u64) << 32));
        let hi2 = vcreate_u32((((a2 >> 32) as u32) as u64) | ((((a3 >> 32) as u32) as u64) << 32));
        let lo = vcreate_u32(((a0 as u32) as u64) | (((a1 as u32) as u64) << 32));
        let lo2 = vcreate_u32(((a2 as u32) as u64) | (((a3 as u32) as u64) << 32));

        let hi_q = vcombine_u32(hi, hi2);
        let lo_q = vcombine_u32(lo, lo2);
        let result = crate::binary_fields::simd_mod_irreducible_32_x4(hi_q, lo_q);
        vst1q_u32(dst.add(base), result);
    }
    for r in (quads * 4)..nrows {
        let val = *acc.add(r);
        *dst.add(r) = mod_reduce_32((val >> 32) as u32, val as u32);
    }
}

// ── Scalar helpers ──────────────────────────────────────────────────────────

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn clmul_scalar(a: u64, b: u64) -> u64 {
    let mut result = 0u64;
    for i in 0..32 {
        if (b >> i) & 1 != 0 {
            result ^= a << i;
        }
    }
    result
}

#[inline]
fn mod_reduce_32(hi: u32, lo: u32) -> u32 {
    let mut tmp = hi;
    tmp ^= hi >> 17;
    tmp ^= hi >> 23;
    tmp ^= hi >> 25;
    tmp ^= hi >> 28;
    tmp ^= hi >> 29;
    let mut res = lo;
    res ^= tmp;
    res ^= tmp << 15;
    res ^= tmp << 9;
    res ^= tmp << 7;
    res ^= tmp << 4;
    res ^= tmp << 3;
    res
}
