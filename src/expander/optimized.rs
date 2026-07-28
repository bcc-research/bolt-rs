//! Optimized expander encode implementations.
//!
//! Hardware CLMUL, dynamic prefetching, Rayon parallelism,
//! and Metal GPU dispatch.

use super::ExpanderMatrix;

// --- Prefetch helpers ---

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_read(ptr: *const u8) {
    use std::arch::x86_64::*;
    _mm_prefetch(ptr as *const i8, _MM_HINT_T0);
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_read(ptr: *const u8) {
    std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) ptr, options(nostack, preserves_flags));
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn prefetch_read(_ptr: *const u8) {}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_read_l2(ptr: *const u8) {
    use std::arch::x86_64::*;
    _mm_prefetch(ptr as *const i8, _MM_HINT_T1);
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_read_l2(ptr: *const u8) {
    std::arch::asm!("prfm pldl2keep, [{ptr}]", ptr = in(reg) ptr, options(nostack, preserves_flags));
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn prefetch_read_l2(_ptr: *const u8) {}

#[cfg(target_arch = "aarch64")]
const CACHE_LINE_SIZE: usize = 128;
#[cfg(not(target_arch = "aarch64"))]
const CACHE_LINE_SIZE: usize = 64;

#[inline(always)]
unsafe fn prefetch_column(ptr: *const u8, byte_stride: usize) {
    let mut off = 0;
    while off < byte_stride {
        prefetch_read(ptr.add(off));
        off += CACHE_LINE_SIZE;
    }
}

#[inline(always)]
unsafe fn prefetch_column_l2(ptr: *const u8, byte_stride: usize) {
    let mut off = 0;
    while off < byte_stride {
        prefetch_read_l2(ptr.add(off));
        off += CACHE_LINE_SIZE;
    }
}

// --- CLMUL helpers ---

/// 4-wide x86_64 CLMUL accumulate for ILP.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "pclmulqdq",
    target_feature = "sse2"
))]
#[inline(always)]
unsafe fn clmul_accumulate_x86(
    acc: *mut u64,
    src_ptr: *const u32,
    coeff_vec: std::arch::x86_64::__m128i,
    n: usize,
) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let mut row = 0usize;
    while row + 4 <= n {
        let src_4 = _mm_loadu_si128(src_ptr.add(row) as *const __m128i);
        let src_01 = _mm_unpacklo_epi32(src_4, zero);
        let src_23 = _mm_unpackhi_epi32(src_4, zero);

        let prod_0 = _mm_clmulepi64_si128(src_01, coeff_vec, 0x00);
        let prod_1 = _mm_clmulepi64_si128(src_01, coeff_vec, 0x11);
        let prod_2 = _mm_clmulepi64_si128(src_23, coeff_vec, 0x00);
        let prod_3 = _mm_clmulepi64_si128(src_23, coeff_vec, 0x11);

        let prods_01 = _mm_unpacklo_epi64(prod_0, prod_1);
        let prods_23 = _mm_unpacklo_epi64(prod_2, prod_3);

        let acc_01 = _mm_loadu_si128(acc.add(row) as *const __m128i);
        let acc_23 = _mm_loadu_si128(acc.add(row + 2) as *const __m128i);
        _mm_storeu_si128(
            acc.add(row) as *mut __m128i,
            _mm_xor_si128(acc_01, prods_01),
        );
        _mm_storeu_si128(
            acc.add(row + 2) as *mut __m128i,
            _mm_xor_si128(acc_23, prods_23),
        );

        row += 4;
    }
    while row < n {
        let s = *src_ptr.add(row) as u64;
        let prod = _mm_clmulepi64_si128(_mm_set_epi64x(0, s as i64), coeff_vec, 0x00);
        *acc.add(row) ^= _mm_cvtsi128_si64(prod) as u64;
        row += 1;
    }
}

/// x86_64 SIMD reduction: 64-bit accumulators → 32-bit GF(2^32) via mod_irreducible_32.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
unsafe fn reduce_acc_to_parity_x86(parity_ptr: *mut u32, acc: *const u64, n: usize) {
    use crate::binary_fields::simd_mod_irreducible_32_x4;
    use std::arch::x86_64::*;

    let mut row = 0usize;
    while row + 4 <= n {
        let acc_01 = _mm_loadu_si128(acc.add(row) as *const __m128i);
        let acc_23 = _mm_loadu_si128(acc.add(row + 2) as *const __m128i);

        let mask_lo = _mm_set1_epi64x(0xFFFFFFFF);
        let lo_01 = _mm_and_si128(acc_01, mask_lo);
        let hi_01 = _mm_srli_epi64(acc_01, 32);
        let lo_23 = _mm_and_si128(acc_23, mask_lo);
        let hi_23 = _mm_srli_epi64(acc_23, 32);

        let lo = _mm_castps_si128(_mm_shuffle_ps(
            _mm_castsi128_ps(lo_01),
            _mm_castsi128_ps(lo_23),
            0b10_00_10_00,
        ));
        let hi = _mm_castps_si128(_mm_shuffle_ps(
            _mm_castsi128_ps(hi_01),
            _mm_castsi128_ps(hi_23),
            0b10_00_10_00,
        ));

        let reduced = simd_mod_irreducible_32_x4(hi, lo);
        let parity_4 = _mm_loadu_si128(parity_ptr.add(row) as *const __m128i);
        _mm_storeu_si128(
            parity_ptr.add(row) as *mut __m128i,
            _mm_xor_si128(parity_4, reduced),
        );

        row += 4;
    }
    use crate::binary_fields::{mod_irreducible_32, BinaryElem32, BinaryPoly64};
    while row < n {
        let val = *acc.add(row);
        let reduced = mod_irreducible_32(BinaryPoly64(val));
        let p = parity_ptr.add(row) as *mut BinaryElem32;
        *p = *p + reduced;
        row += 1;
    }
}

/// aarch64 NEON reduction: 64-bit accumulators → 32-bit GF(2^32).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reduce_acc_to_parity_arm(parity_ptr: *mut u32, acc: *const u64, n: usize) {
    use crate::binary_fields::simd_mod_irreducible_32_x4;
    use std::arch::aarch64::*;

    let mut row = 0usize;
    while row + 4 <= n {
        let a0 = *acc.add(row);
        let a1 = *acc.add(row + 1);
        let a2 = *acc.add(row + 2);
        let a3 = *acc.add(row + 3);

        let lo_arr = [a0 as u32, a1 as u32, a2 as u32, a3 as u32];
        let hi_arr = [
            (a0 >> 32) as u32,
            (a1 >> 32) as u32,
            (a2 >> 32) as u32,
            (a3 >> 32) as u32,
        ];
        let lo = vld1q_u32(lo_arr.as_ptr());
        let hi = vld1q_u32(hi_arr.as_ptr());

        let reduced = simd_mod_irreducible_32_x4(hi, lo);
        let parity_4 = vld1q_u32(parity_ptr.add(row));
        vst1q_u32(parity_ptr.add(row), veorq_u32(parity_4, reduced));

        row += 4;
    }
    use crate::binary_fields::{mod_irreducible_32, BinaryElem32, BinaryPoly64};
    while row < n {
        let val = *acc.add(row);
        let reduced = mod_irreducible_32(BinaryPoly64(val));
        let p = parity_ptr.add(row) as *mut BinaryElem32;
        *p = *p + reduced;
        row += 1;
    }
}

// --- 8-bit CLMUL helpers ---

/// 8-bit×32-bit CLMUL via vmull_p8 + byte shuffle on aarch64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn clmul_accumulate_arm_8bit(acc: *mut u64, src_ptr: *const u32, coeff_u8: u8, n: usize) {
    use std::arch::aarch64::*;

    let coeff_vec = vdup_n_p8(coeff_u8);

    let idx_a = vld1q_u8(
        [
            0u8, 1, 3, 5, 7, 0xFF, 0xFF, 0xFF, 8, 9, 11, 13, 15, 0xFF, 0xFF, 0xFF,
        ]
        .as_ptr(),
    );
    let idx_b = vld1q_u8(
        [
            0xFFu8, 2, 4, 6, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 10, 12, 14, 0xFF, 0xFF, 0xFF, 0xFF,
        ]
        .as_ptr(),
    );

    let mut row = 0usize;
    while row + 2 <= n {
        let src_bytes = vld1_p8(src_ptr.add(row) as *const u8);
        let prods = vmull_p8(src_bytes, coeff_vec);
        let prods_bytes = vreinterpretq_u8_p16(prods);

        let a = vqtbl1q_u8(prods_bytes, idx_a);
        let b = vqtbl1q_u8(prods_bytes, idx_b);
        let result = vreinterpretq_u64_u8(veorq_u8(a, b));

        let acc_val = vld1q_u64(acc.add(row));
        vst1q_u64(acc.add(row), veorq_u64(acc_val, result));

        row += 2;
    }
    while row < n {
        let s = *src_ptr.add(row) as u64;
        let p = vmull_p64(s, coeff_u8 as u64);
        *acc.add(row) ^= vgetq_lane_u64(vreinterpretq_u64_p128(p), 0);
        row += 1;
    }
}

/// 8-bit×32-bit CLMUL on x86_64 (delegates to 32-bit PCLMULQDQ helper).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "pclmulqdq",
    target_feature = "sse2"
))]
#[inline(always)]
unsafe fn clmul_accumulate_x86_8bit(
    acc: *mut u64,
    src_ptr: *const u32,
    coeff_vec: std::arch::x86_64::__m128i,
    n: usize,
) {
    clmul_accumulate_x86(acc, src_ptr, coeff_vec, n);
}

// --- Optimized 8-bit inner product encode ---

impl ExpanderMatrix<crate::binary_fields::BinaryElem8> {
    /// Deferred-reduce inner product encode for BinaryElem8.
    ///
    /// CLMUL(coeff_8, data_32) → u64 accumulator, then mod_irreducible_32 reduction.
    /// Dynamic L1 prefetch + guarded L2 cross-constraint prefetch.
    pub fn encode_matrix_inner_product_deferred_opt_8(
        &self,
        mat: &mut crate::matrix::ColMajorMatrix<crate::binary_fields::BinaryElem32>,
    ) {
        use crate::binary_fields::BinaryElem32;
        let n = mat.num_rows();
        let byte_stride = n * std::mem::size_of::<BinaryElem32>();
        let cache = crate::cache_info::CacheInfo::get();
        let pf = cache.prefetch_config(byte_stride, byte_stride + n * 8);
        self.encode_matrix_inner_product_deferred_opt_8_impl(mat, pf);
    }

    fn encode_matrix_inner_product_deferred_opt_8_impl(
        &self,
        mat: &mut crate::matrix::ColMajorMatrix<crate::binary_fields::BinaryElem32>,
        pf: crate::cache_info::PrefetchConfig,
    ) {
        use crate::binary_fields::BinaryElem32;
        use rayon::prelude::*;

        let num_constraints = self.constraints.len();
        let n = mat.num_rows();
        let byte_stride = n * std::mem::size_of::<BinaryElem32>();
        assert!(
            mat.num_cols() >= self.msg_len + num_constraints,
            "Matrix must have at least msg_len + num_constraints columns"
        );

        let data_addr = mat.as_mut_slice().as_mut_ptr() as usize;
        let msg_len = self.msg_len;
        let constraints = &self.constraints;

        let prefetch_depth = pf.l1_depth;

        constraints
            .par_iter()
            .enumerate()
            .for_each(|(ci, constraint)| {
                let mut acc = vec![0u64; n];
                let parity_off = (msg_len + ci) * n;
                unsafe {
                    let parity_ptr = (data_addr as *mut u32).add(parity_off);
                    let acc_ptr = acc.as_mut_ptr();

                    prefetch_column(parity_ptr as *const u8, byte_stride);
                    prefetch_column(acc_ptr as *const u8, n * 8);

                    let ramp = constraint.len().min(prefetch_depth);
                    for i in 0..ramp {
                        let col_ptr = (data_addr as *const u8).add(constraint[i].0 * byte_stride);
                        prefetch_column(col_ptr, byte_stride);
                    }

                    let d = constraint.len();
                    for (entry_idx, &(idx, coeff)) in constraint.iter().enumerate() {
                        let src_ptr = (data_addr as *const u32).add(idx * n);

                        if entry_idx + prefetch_depth < d {
                            let ahead_idx = constraint[entry_idx + prefetch_depth].0;
                            let ahead_ptr = (data_addr as *const u8).add(ahead_idx * byte_stride);
                            prefetch_column(ahead_ptr, byte_stride);
                        }

                        if pf.l2_depth > 0
                            && entry_idx < pf.l2_depth
                            && ci + 1 < num_constraints
                            && entry_idx < constraints[ci + 1].len()
                        {
                            let next_idx = constraints[ci + 1][entry_idx].0;
                            let next_ptr = (data_addr as *const u8).add(next_idx * byte_stride);
                            prefetch_column_l2(next_ptr, byte_stride);
                        }

                        let coeff_raw = coeff.0 .0;
                        #[cfg(all(
                            target_arch = "x86_64",
                            target_feature = "pclmulqdq",
                            target_feature = "sse2"
                        ))]
                        {
                            let coeff_vec = std::arch::x86_64::_mm_set1_epi64x(coeff_raw as i64);
                            clmul_accumulate_x86_8bit(acc_ptr, src_ptr, coeff_vec, n);
                        }
                        #[cfg(target_arch = "aarch64")]
                        {
                            clmul_accumulate_arm_8bit(acc_ptr, src_ptr, coeff_raw, n);
                        }
                        #[cfg(not(any(
                            all(
                                target_arch = "x86_64",
                                target_feature = "pclmulqdq",
                                target_feature = "sse2"
                            ),
                            target_arch = "aarch64"
                        )))]
                        {
                            use crate::binary_fields::BinaryPoly32;
                            let coeff_raw32 = coeff_raw as u32;
                            let coeff_elem = BinaryElem32(BinaryPoly32(coeff_raw32));
                            for row in 0..n {
                                let s = *(src_ptr.add(row) as *const BinaryElem32);
                                let p = parity_ptr.add(row) as *mut BinaryElem32;
                                *p = *p + coeff_elem * s;
                            }
                        }
                    }

                    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                    {
                        reduce_acc_to_parity_x86(parity_ptr, acc_ptr, n);
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        reduce_acc_to_parity_arm(parity_ptr, acc_ptr, n);
                    }
                    // scalar fallback already wrote directly to parity above
                }
            });
    }
}

// --- Metal GPU dispatch ---

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
impl ExpanderMatrix<crate::binary_fields::BinaryElem8> {
    /// Encode parity columns using 8-bit Metal GPU global nibble LUT kernel.
    pub fn encode_matrix_inner_product_metal_8(
        &self,
        mat: &mut crate::matrix::ColMajorMatrix<crate::binary_fields::BinaryElem32>,
        ws: &crate::metal_gpu::MetalWorkspace8,
        constraints_per_group: u32,
    ) {
        let num_constraints = self.constraints.len();
        assert!(
            mat.num_cols() >= self.msg_len + num_constraints,
            "Matrix must have at least msg_len + num_constraints columns"
        );

        let ctx = crate::metal_gpu::MetalContext::get();
        ctx.dispatch_inner_product_8(mat, ws, self.msg_len, constraints_per_group);
    }
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
impl ExpanderMatrix<crate::binary_fields::BinaryElem32> {
    /// Encode using the 32-bit CLMUL Metal kernel.
    /// Use for bolt32 and bolt-preprocess.
    pub fn encode_matrix_inner_product_metal_32(
        &self,
        mat: &mut crate::matrix::ColMajorMatrix<crate::binary_fields::BinaryElem32>,
        ws: &crate::metal_gpu::MetalWorkspace32,
        constraints_per_group: u32,
    ) {
        let num_constraints = self.constraints.len();
        assert!(mat.num_cols() >= self.msg_len + num_constraints);
        let ctx = crate::metal_gpu::MetalContext::get();
        ctx.dispatch_inner_product_32(mat, ws, self.msg_len, constraints_per_group);
    }

    /// Encode using the XOR-only Metal kernel (GF(2) expanders).
    pub fn encode_matrix_inner_product_metal_xor(
        &self,
        mat: &mut crate::matrix::ColMajorMatrix<crate::binary_fields::BinaryElem32>,
        ws: &crate::metal_gpu::MetalWorkspaceXor,
        constraints_per_group: u32,
    ) {
        let num_constraints = self.constraints.len();
        assert!(mat.num_cols() >= self.msg_len + num_constraints);
        let ctx = crate::metal_gpu::MetalContext::get();
        ctx.dispatch_inner_product_xor(mat, ws, self.msg_len, constraints_per_group);
    }
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
impl ExpanderMatrix<crate::extension_fields::ConwayGf8> {
    /// Encode using the Conway GF(2^8) Metal kernel (bolt-iso).
    pub fn encode_matrix_inner_product_metal_conway_8(
        &self,
        mat: &mut crate::matrix::ColMajorMatrix<crate::extension_fields::Gf2p32Direct>,
        ws: &crate::metal_gpu::MetalWorkspaceConway8,
        constraints_per_group: u32,
    ) {
        let num_constraints = self.constraints.len();
        assert!(mat.num_cols() >= self.msg_len + num_constraints);
        let ctx = crate::metal_gpu::MetalContext::get();
        ctx.dispatch_inner_product_conway_8(mat, ws, self.msg_len, constraints_per_group);
    }
}
