//! FFT over binary fields
//!
//! This module implements the Fast Fourier Transform for binary extension fields.
//! The FFT uses a recursive algorithm with pre-computed twiddle factors.

use crate::binary_fields::BinaryElem;

/// Computes the next subspace polynomial value
/// s_{i}(x) = s_{i-1}(x)^2 + s_{i-1}(v_{i-1}) * s_{i-1}(x)
#[inline]
pub fn next_s<T: BinaryElem>(s_prev: T, s_prev_at_root: T) -> T {
    s_prev * s_prev + s_prev_at_root * s_prev
}

/// Computes s_k(v_k) from the previous layer
fn compute_s_at_root<T: BinaryElem>(prev_layer: &[T], s_prev_at_root: T) -> T {
    // s_i(v_i) = s_{i-1}(v_i)^2 - s_{i-1}(v_{i-1})*s_{i-1}(v_i)
    // prev_layer starts with: [s_{i-1}(beta), s_{i-1}(beta + v_i), ...]
    // s_{i-1}(v_i) = s_{i-1}(beta + v_i) + s_{i-1}(beta)
    let s_prev_at_vi = prev_layer[1] + prev_layer[0];
    next_s(s_prev_at_vi, s_prev_at_root)
}

/// Initialize layer 0 for twiddle factor computation
fn layer_0<T: BinaryElem>(beta: T, k: usize) -> (Vec<T>, T) {
    let len = 1 << (k - 1);
    let mut layer = Vec::with_capacity(len);

    for i in 0..len {
        let l0i = beta + T::from_u128(((i as u128) << 1) as u128);
        layer.push(l0i);
    }

    // s0(v0) = 1
    (layer, T::one())
}

/// Compute layer i from layer i-1
fn layer_i<T: BinaryElem>(layer: &mut [T], layer_len: usize, s_prev_at_root: T) -> T {
    let s_at_root = compute_s_at_root(layer, s_prev_at_root);

    // Process every other element
    for idx in 0..layer_len {
        let s_prev = layer[2 * idx];
        layer[idx] = next_s(s_prev, s_prev_at_root);
    }

    s_at_root
}

/// Compute twiddle factors for FFT of size 2^k
pub fn compute_twiddles<T: BinaryElem>(k: usize, beta: T) -> Vec<T> {
    if k == 0 {
        return Vec::new();
    }

    let twiddle_len = (1 << k) - 1;
    let mut twiddles = vec![T::zero(); twiddle_len];

    let (mut layer, mut s_prev_at_root) = layer_0(beta, k);
    let mut write_at = 1 << (k - 1);

    // Copy layer 0 to twiddles
    for (i, &val) in layer.iter().enumerate() {
        twiddles[write_at - 1 + i] = val;
    }

    for _ in 1..k {
        write_at >>= 1;
        let layer_len = write_at;
        s_prev_at_root = layer_i(&mut layer, layer_len, s_prev_at_root);

        let s_inv = s_prev_at_root.inv();
        for i in 0..layer_len {
            twiddles[write_at - 1 + i] = s_inv * layer[i];
        }
    }

    twiddles
}

/// Compute twiddles using the default beta (zero)
pub fn compute_twiddles_default<T: BinaryElem>(k: usize) -> Vec<T> {
    compute_twiddles(k, T::zero())
}

/// FFT multiplication step
/// Applies the matrix:
/// [I      λI    ]
/// [I   (λ+1)I   ]
///
/// In-place: u += λ*w; w += u
#[inline]
fn fft_mul<T: BinaryElem>(v: &mut [T], lambda: T) {
    let n = v.len();
    let half = n / 2;

    for i in 0..half {
        let w_i = v[half + i];
        v[i] += lambda * w_i;
        v[half + i] += v[i];
    }
}

/// SIMD-optimized FFT butterfly for BinaryElem32.
/// Processes 4 elements per iteration using batched CLMUL.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[inline]
fn fft_mul_bf32(
    v: &mut [crate::binary_fields::BinaryElem32],
    lambda: crate::binary_fields::BinaryElem32,
) {
    use crate::binary_fields::simd_mod_irreducible_32_x4;
    use std::arch::x86_64::*;

    let half = v.len() / 2;
    let ptr = v.as_mut_ptr() as *mut u32;

    unsafe {
        let lam = lambda.0 .0;
        let lam_vec = _mm_set_epi64x(lam as i64, lam as i64);
        let zero = _mm_setzero_si128();

        // Helper: process 4 elements, return products
        #[inline(always)]
        unsafe fn batch4(
            ptr: *mut u32,
            half: usize,
            i: usize,
            lam_vec: __m128i,
            zero: __m128i,
        ) -> (__m128i, *mut u32, __m128i) {
            let w_ptr = ptr.add(half + i);
            let w_raw = _mm_loadu_si128(w_ptr as *const __m128i);
            let w01 = _mm_unpacklo_epi32(w_raw, zero);
            let w23 = _mm_unpackhi_epi32(w_raw, zero);
            let p0 = _mm_clmulepi64_si128(lam_vec, w01, 0x00);
            let p1 = _mm_clmulepi64_si128(lam_vec, w01, 0x11);
            let p2 = _mm_clmulepi64_si128(lam_vec, w23, 0x00);
            let p3 = _mm_clmulepi64_si128(lam_vec, w23, 0x11);
            let a0 = _mm_extract_epi64(p0, 0) as u64;
            let a1 = _mm_extract_epi64(p1, 0) as u64;
            let a2 = _mm_extract_epi64(p2, 0) as u64;
            let a3 = _mm_extract_epi64(p3, 0) as u64;
            let hi = _mm_set_epi32(
                (a3 >> 32) as i32,
                (a2 >> 32) as i32,
                (a1 >> 32) as i32,
                (a0 >> 32) as i32,
            );
            let lo = _mm_set_epi32(a3 as i32, a2 as i32, a1 as i32, a0 as i32);
            (simd_mod_irreducible_32_x4(hi, lo), w_ptr, w_raw)
        }

        let mut i = 0usize;
        // Unrolled: 8 elements (2 batches of 4) per iteration
        while i + 8 <= half {
            _mm_prefetch(ptr.add(half + i + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(ptr.add(i + 32) as *const i8, _MM_HINT_T0);

            let (prod_a, w_ptr_a, w_raw_a) = batch4(ptr, half, i, lam_vec, zero);
            let (prod_b, w_ptr_b, w_raw_b) = batch4(ptr, half, i + 4, lam_vec, zero);

            // Butterfly batch A
            let va_ptr = ptr.add(i);
            let va_new = _mm_xor_si128(_mm_loadu_si128(va_ptr as *const __m128i), prod_a);
            _mm_storeu_si128(va_ptr as *mut __m128i, va_new);
            _mm_storeu_si128(w_ptr_a as *mut __m128i, _mm_xor_si128(w_raw_a, va_new));

            // Butterfly batch B
            let vb_ptr = ptr.add(i + 4);
            let vb_new = _mm_xor_si128(_mm_loadu_si128(vb_ptr as *const __m128i), prod_b);
            _mm_storeu_si128(vb_ptr as *mut __m128i, vb_new);
            _mm_storeu_si128(w_ptr_b as *mut __m128i, _mm_xor_si128(w_raw_b, vb_new));

            i += 8;
        }
        // Remaining 4-element batch
        while i + 4 <= half {
            let (products, w_ptr, w_raw) = batch4(ptr, half, i, lam_vec, zero);
            let v_ptr = ptr.add(i);
            let v_new = _mm_xor_si128(_mm_loadu_si128(v_ptr as *const __m128i), products);
            _mm_storeu_si128(v_ptr as *mut __m128i, v_new);
            _mm_storeu_si128(w_ptr as *mut __m128i, _mm_xor_si128(w_raw, v_new));
            i += 4;
        }

        // Scalar tail
        while i < half {
            let w_i = *ptr.add(half + i);
            let prod = _mm_clmulepi64_si128(
                _mm_set_epi64x(0, lam as i64),
                _mm_set_epi64x(0, w_i as i64),
                0x00,
            );
            let val = _mm_extract_epi64(prod, 0) as u64;
            let reduced =
                crate::binary_fields::mod_irreducible_32(crate::binary_fields::BinaryPoly64(val))
                    .0
                     .0;
            let vi = *ptr.add(i) ^ reduced;
            *ptr.add(i) = vi;
            *ptr.add(half + i) ^= vi;
            i += 1;
        }
    }
}

/// NEON-optimized FFT butterfly for BinaryElem32.
/// Processes 4 elements per batch using PMULL + vectorized Barrett reduction.
#[cfg(target_arch = "aarch64")]
#[inline]
fn fft_mul_bf32(
    v: &mut [crate::binary_fields::BinaryElem32],
    lambda: crate::binary_fields::BinaryElem32,
) {
    use crate::binary_fields::simd_mod_irreducible_32_x4;
    use std::arch::aarch64::*;

    let half = v.len() / 2;
    let ptr = v.as_mut_ptr() as *mut u32;

    unsafe {
        let lam = lambda.0 .0 as u64;

        // batch4: PMULL-multiply 4 elements by lambda and reduce.
        // Returns (products_vec, w_ptr, w_raw_vec).
        #[inline(always)]
        unsafe fn batch4(
            ptr: *mut u32,
            half: usize,
            i: usize,
            lam: u64,
        ) -> (uint32x4_t, *mut u32, uint32x4_t) {
            let w_ptr = ptr.add(half + i);
            let w_raw = vld1q_u32(w_ptr);

            // Extract 4 u32 elements and PMULL each with lambda
            let w0 = vgetq_lane_u32(w_raw, 0) as u64;
            let w1 = vgetq_lane_u32(w_raw, 1) as u64;
            let w2 = vgetq_lane_u32(w_raw, 2) as u64;
            let w3 = vgetq_lane_u32(w_raw, 3) as u64;

            let p0 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w0)), 0);
            let p1 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w1)), 0);
            let p2 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w2)), 0);
            let p3 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w3)), 0);

            // Pack hi32 and lo32 into NEON vectors using vcreate + vcombine
            // (avoids stack arrays entirely)
            let lo_01 = vcreate_u32(p0 as u32 as u64 | ((p1 as u32 as u64) << 32));
            let lo_23 = vcreate_u32(p2 as u32 as u64 | ((p3 as u32 as u64) << 32));
            let lo = vcombine_u32(lo_01, lo_23);

            let hi_01 = vcreate_u32((p0 >> 32) as u32 as u64 | (((p1 >> 32) as u32 as u64) << 32));
            let hi_23 = vcreate_u32((p2 >> 32) as u32 as u64 | (((p3 >> 32) as u32 as u64) << 32));
            let hi = vcombine_u32(hi_01, hi_23);

            (simd_mod_irreducible_32_x4(hi, lo), w_ptr, w_raw)
        }

        let mut i = 0usize;
        // Unrolled: 8 elements (2 batches of 4) per iteration
        while i + 8 <= half {
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) ptr.add(half + i + 32) as *const u8, options(nostack, preserves_flags));
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) ptr.add(i + 32) as *const u8, options(nostack, preserves_flags));

            let (prod_a, w_ptr_a, w_raw_a) = batch4(ptr, half, i, lam);
            let (prod_b, w_ptr_b, w_raw_b) = batch4(ptr, half, i + 4, lam);

            // Butterfly batch A
            let va_ptr = ptr.add(i);
            let va_new = veorq_u32(vld1q_u32(va_ptr), prod_a);
            vst1q_u32(va_ptr, va_new);
            vst1q_u32(w_ptr_a, veorq_u32(w_raw_a, va_new));

            // Butterfly batch B
            let vb_ptr = ptr.add(i + 4);
            let vb_new = veorq_u32(vld1q_u32(vb_ptr), prod_b);
            vst1q_u32(vb_ptr, vb_new);
            vst1q_u32(w_ptr_b, veorq_u32(w_raw_b, vb_new));

            i += 8;
        }
        // Remaining 4-element batch
        while i + 4 <= half {
            let (products, w_ptr_r, w_raw) = batch4(ptr, half, i, lam);
            let v_ptr = ptr.add(i);
            let v_new = veorq_u32(vld1q_u32(v_ptr), products);
            vst1q_u32(v_ptr, v_new);
            vst1q_u32(w_ptr_r, veorq_u32(w_raw, v_new));
            i += 4;
        }
        // Scalar tail
        while i < half {
            let w_i = *ptr.add(half + i) as u64;
            let p = vmull_p64(lam, w_i);
            let val = vgetq_lane_u64(vreinterpretq_u64_p128(p), 0);
            let reduced =
                crate::binary_fields::mod_irreducible_32(crate::binary_fields::BinaryPoly64(val))
                    .0
                     .0;
            let vi = *ptr.add(i) ^ reduced;
            *ptr.add(i) = vi;
            *ptr.add(half + i) ^= vi;
            i += 1;
        }
    }
}

/// x86 paired FFT butterfly: processes 2 rows' butterflies interleaved.
/// Doubles the outstanding memory requests and keeps CLMUL units saturated
/// even when one row's memory loads are pending.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[inline]
fn fft_mul_bf32_pair(
    v1: &mut [crate::binary_fields::BinaryElem32],
    v2: &mut [crate::binary_fields::BinaryElem32],
    lambda: crate::binary_fields::BinaryElem32,
) {
    use crate::binary_fields::simd_mod_irreducible_32_x4;
    use std::arch::x86_64::*;

    debug_assert_eq!(v1.len(), v2.len());
    let half = v1.len() / 2;
    let p1 = v1.as_mut_ptr() as *mut u32;
    let p2 = v2.as_mut_ptr() as *mut u32;

    unsafe {
        let lam = lambda.0 .0;
        let lam_vec = _mm_set_epi64x(lam as i64, lam as i64);
        let zero = _mm_setzero_si128();

        #[inline(always)]
        unsafe fn batch4(
            ptr: *mut u32,
            half: usize,
            i: usize,
            lam_vec: __m128i,
            zero: __m128i,
        ) -> (__m128i, __m128i) {
            let w_ptr = ptr.add(half + i);
            let w_raw = _mm_loadu_si128(w_ptr as *const __m128i);
            let w01 = _mm_unpacklo_epi32(w_raw, zero);
            let w23 = _mm_unpackhi_epi32(w_raw, zero);
            let p0 = _mm_clmulepi64_si128(lam_vec, w01, 0x00);
            let p1 = _mm_clmulepi64_si128(lam_vec, w01, 0x11);
            let p2 = _mm_clmulepi64_si128(lam_vec, w23, 0x00);
            let p3 = _mm_clmulepi64_si128(lam_vec, w23, 0x11);
            let a0 = _mm_extract_epi64(p0, 0) as u64;
            let a1 = _mm_extract_epi64(p1, 0) as u64;
            let a2 = _mm_extract_epi64(p2, 0) as u64;
            let a3 = _mm_extract_epi64(p3, 0) as u64;
            let hi = _mm_set_epi32(
                (a3 >> 32) as i32,
                (a2 >> 32) as i32,
                (a1 >> 32) as i32,
                (a0 >> 32) as i32,
            );
            let lo = _mm_set_epi32(a3 as i32, a2 as i32, a1 as i32, a0 as i32);
            (simd_mod_irreducible_32_x4(hi, lo), w_raw)
        }

        let mut i = 0usize;
        // Process 4 elements from each of 2 rows per iteration (8 butterflies total).
        // Interleave operations across rows to hide memory + CLMUL latency.
        while i + 4 <= half {
            // Prefetch upcoming data for both rows, both halves
            _mm_prefetch(p1.add(half + i + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p1.add(i + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p2.add(half + i + 32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(p2.add(i + 32) as *const i8, _MM_HINT_T0);

            // Interleaved compute: load both rows' w data, then CLMUL both,
            // then load both rows' u data, then XOR/store both.
            let (prod1, w_raw1) = batch4(p1, half, i, lam_vec, zero);
            let (prod2, w_raw2) = batch4(p2, half, i, lam_vec, zero);

            let v1_ptr = p1.add(i);
            let v2_ptr = p2.add(i);
            let v1_old = _mm_loadu_si128(v1_ptr as *const __m128i);
            let v2_old = _mm_loadu_si128(v2_ptr as *const __m128i);

            let v1_new = _mm_xor_si128(v1_old, prod1);
            let v2_new = _mm_xor_si128(v2_old, prod2);

            _mm_storeu_si128(v1_ptr as *mut __m128i, v1_new);
            _mm_storeu_si128(v2_ptr as *mut __m128i, v2_new);

            let w1_ptr = p1.add(half + i);
            let w2_ptr = p2.add(half + i);
            _mm_storeu_si128(w1_ptr as *mut __m128i, _mm_xor_si128(w_raw1, v1_new));
            _mm_storeu_si128(w2_ptr as *mut __m128i, _mm_xor_si128(w_raw2, v2_new));

            i += 4;
        }

        // Scalar tail (both rows)
        while i < half {
            for (ptr, _) in [(p1, 0usize), (p2, 1)] {
                let w_i = *ptr.add(half + i);
                let prod = _mm_clmulepi64_si128(
                    _mm_set_epi64x(0, lam as i64),
                    _mm_set_epi64x(0, w_i as i64),
                    0x00,
                );
                let val = _mm_extract_epi64(prod, 0) as u64;
                let reduced = crate::binary_fields::mod_irreducible_32(
                    crate::binary_fields::BinaryPoly64(val),
                )
                .0
                 .0;
                let vi = *ptr.add(i) ^ reduced;
                *ptr.add(i) = vi;
                *ptr.add(half + i) ^= vi;
            }
            i += 1;
        }
    }
}

/// aarch64 NEON paired FFT butterfly: processes 2 rows interleaved.
#[cfg(target_arch = "aarch64")]
#[inline]
fn fft_mul_bf32_pair(
    v1: &mut [crate::binary_fields::BinaryElem32],
    v2: &mut [crate::binary_fields::BinaryElem32],
    lambda: crate::binary_fields::BinaryElem32,
) {
    use crate::binary_fields::simd_mod_irreducible_32_x4;
    use std::arch::aarch64::*;

    debug_assert_eq!(v1.len(), v2.len());
    let half = v1.len() / 2;
    let p1 = v1.as_mut_ptr() as *mut u32;
    let p2 = v2.as_mut_ptr() as *mut u32;

    unsafe {
        let lam = lambda.0 .0 as u64;

        #[inline(always)]
        unsafe fn batch4(
            ptr: *mut u32,
            half: usize,
            i: usize,
            lam: u64,
        ) -> (uint32x4_t, uint32x4_t) {
            let w_ptr = ptr.add(half + i);
            let w_raw = vld1q_u32(w_ptr);

            let w0 = vgetq_lane_u32(w_raw, 0) as u64;
            let w1 = vgetq_lane_u32(w_raw, 1) as u64;
            let w2 = vgetq_lane_u32(w_raw, 2) as u64;
            let w3 = vgetq_lane_u32(w_raw, 3) as u64;

            let p0 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w0)), 0);
            let p1 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w1)), 0);
            let p2 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w2)), 0);
            let p3 = vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(lam, w3)), 0);

            let lo_01 = vcreate_u32(p0 as u32 as u64 | ((p1 as u32 as u64) << 32));
            let lo_23 = vcreate_u32(p2 as u32 as u64 | ((p3 as u32 as u64) << 32));
            let lo = vcombine_u32(lo_01, lo_23);

            let hi_01 = vcreate_u32((p0 >> 32) as u32 as u64 | (((p1 >> 32) as u32 as u64) << 32));
            let hi_23 = vcreate_u32((p2 >> 32) as u32 as u64 | (((p3 >> 32) as u32 as u64) << 32));
            let hi = vcombine_u32(hi_01, hi_23);

            (simd_mod_irreducible_32_x4(hi, lo), w_raw)
        }

        let mut i = 0usize;
        while i + 4 <= half {
            // Prefetch both rows
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p1.add(half + i + 32) as *const u8, options(nostack, preserves_flags));
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p1.add(i + 32) as *const u8, options(nostack, preserves_flags));
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p2.add(half + i + 32) as *const u8, options(nostack, preserves_flags));
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p2.add(i + 32) as *const u8, options(nostack, preserves_flags));

            let (prod1, w_raw1) = batch4(p1, half, i, lam);
            let (prod2, w_raw2) = batch4(p2, half, i, lam);

            let v1_ptr = p1.add(i);
            let v2_ptr = p2.add(i);
            let v1_old = vld1q_u32(v1_ptr);
            let v2_old = vld1q_u32(v2_ptr);
            let v1_new = veorq_u32(v1_old, prod1);
            let v2_new = veorq_u32(v2_old, prod2);
            vst1q_u32(v1_ptr, v1_new);
            vst1q_u32(v2_ptr, v2_new);

            let w1_ptr = p1.add(half + i);
            let w2_ptr = p2.add(half + i);
            vst1q_u32(w1_ptr, veorq_u32(w_raw1, v1_new));
            vst1q_u32(w2_ptr, veorq_u32(w_raw2, v2_new));

            i += 4;
        }

        // Scalar tail for both rows
        while i < half {
            for ptr in [p1, p2] {
                let w_i = *ptr.add(half + i) as u64;
                let p = vmull_p64(lam, w_i);
                let val = vgetq_lane_u64(vreinterpretq_u64_p128(p), 0);
                let reduced = crate::binary_fields::mod_irreducible_32(
                    crate::binary_fields::BinaryPoly64(val),
                )
                .0
                 .0;
                let vi = *ptr.add(i) ^ reduced;
                *ptr.add(i) = vi;
                *ptr.add(half + i) ^= vi;
            }
            i += 1;
        }
    }
}

/// Fallback: scalar paired FFT butterfly
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    target_arch = "aarch64"
)))]
#[inline]
fn fft_mul_bf32_pair(
    v1: &mut [crate::binary_fields::BinaryElem32],
    v2: &mut [crate::binary_fields::BinaryElem32],
    lambda: crate::binary_fields::BinaryElem32,
) {
    fft_mul_bf32(v1, lambda);
    fft_mul_bf32(v2, lambda);
}

/// Fallback: no SIMD butterfly available
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    target_arch = "aarch64"
)))]
#[inline]
fn fft_mul_bf32(
    v: &mut [crate::binary_fields::BinaryElem32],
    lambda: crate::binary_fields::BinaryElem32,
) {
    fft_mul(v, lambda);
}

/// Inverse FFT multiplication step
/// Reverses the FFT multiplication
#[inline]
fn ifft_mul<T: BinaryElem>(v: &mut [T], lambda: T) {
    let n = v.len();
    let half = n / 2;

    for i in 0..half {
        let lo = v[i];
        v[half + i] += lo;
        v[i] += lambda * v[half + i];
    }
}

/// Recursive FFT using pre-computed twiddle factors
fn fft_twiddles<T: BinaryElem>(v: &mut [T], twiddles: &[T], idx: usize) {
    if v.len() == 1 {
        return;
    }

    fft_mul(v, twiddles[idx - 1]);

    let half = v.len() / 2;
    let (u, w) = v.split_at_mut(half);

    fft_twiddles(u, twiddles, 2 * idx);
    fft_twiddles(w, twiddles, 2 * idx + 1);
}

/// Specialized recursive FFT for BinaryElem32 using SIMD butterfly.
fn fft_twiddles_bf32(
    v: &mut [crate::binary_fields::BinaryElem32],
    twiddles: &[crate::binary_fields::BinaryElem32],
    idx: usize,
) {
    if v.len() == 1 {
        return;
    }
    fft_mul_bf32(v, twiddles[idx - 1]);
    let half = v.len() / 2;
    let (u, w) = v.split_at_mut(half);
    fft_twiddles_bf32(u, twiddles, 2 * idx);
    fft_twiddles_bf32(w, twiddles, 2 * idx + 1);
}

/// Specialized FFT butterfly for `Gf2p32Direct` that precomputes a
/// lambda-specific 4×256 u32 LUT at the start of each butterfly:
///   lut[i][x] = (lambda * (x * α^i)).to_u32()
/// Then each multiplication becomes 4 aligned u32 loads + 3 XORs:
///   lambda * (w0,w1,w2,w3) = lut[0][w0] ^ lut[1][w1] ^ lut[2][w2] ^ lut[3][w3]
///
/// LUT precomputation cost: 1024 `mul_x4_x_1` calls (~50K cycles). For
/// sub-butterflies with >= ~80 elements, the LUT pays off vs the CLMUL path.
/// Smaller sub-butterflies fall back to the CLMUL path.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fft_mul_direct(
    v: &mut [crate::extension_fields::Gf2p32Direct],
    lambda: crate::extension_fields::Gf2p32Direct,
) {
    use crate::extension_fields::Gf2p32Direct;
    use std::arch::x86_64::*;

    let half = v.len() / 2;
    let ptr = v.as_mut_ptr() as *mut u32;

    // Fast LUT precompute:
    //   1. Compute base[i] = (lambda * α^i) as u32, for i in 0..4 (4 muls)
    //   2. base_shifts[i][k] = byte-parallel mul2^k on base[i] (7 doublings per i)
    //   3. Build 4 × 256 LUT via subset-XOR expansion (~1024 XORs)
    // Total cost: ~4 mul_x4_x_1_lut + ~28 mul2_u32 + ~1024 XORs ≈ 500 cycles.
    if half >= 128 {
        // Per-byte GF(2^8) doubling packed as u32: for each byte,
        //   new = (byte << 1) XOR (0x1D if top bit was set else 0)
        #[inline(always)]
        fn mul2_u32(v: u32) -> u32 {
            let shifted = (v & 0x7F7F7F7F) << 1;
            let xor_mask = ((v & 0x80808080) >> 7).wrapping_mul(0x1D);
            shifted ^ xor_mask
        }

        // Step 1: base[i] = (lambda * α^i).to_u32()
        let mut base_shifts = [[0u32; 8]; 4];
        for i in 0..4 {
            let mut coeffs = [0u8; 4];
            coeffs[i] = 1;
            let base_i = u32::from_le_bytes(lambda.mul_x4_x_1_lut(Gf2p32Direct { coeffs }).coeffs);
            base_shifts[i][0] = base_i;
            // Step 2: base_shifts[i][k] = mul2^k(base_i) (byte-parallel)
            for k in 1..8 {
                base_shifts[i][k] = mul2_u32(base_shifts[i][k - 1]);
            }
        }

        // Step 3: build the 4 × 256 LUT via subset expansion.
        // For large k (where we XOR many entries in parallel), use SIMD
        // _mm_xor_si128 to process 4 u32 per op.
        let mut lut: [[u32; 256]; 4] = [[0u32; 256]; 4];
        for i in 0..4 {
            // Scalar for k=0,1,2 (small loops, SIMD overhead not worth it)
            for k in 0..3 {
                let bit = 1usize << k;
                let bs = base_shifts[i][k];
                for x in 0..bit {
                    lut[i][x | bit] = lut[i][x] ^ bs;
                }
            }
            // SIMD for k=3..8 (loops of 8, 16, 32, 64, 128 XORs)
            for k in 3..8 {
                let bit = 1usize << k;
                let bs = base_shifts[i][k];
                let bs_vec = _mm_set1_epi32(bs as i32);
                let src_ptr = lut[i].as_ptr();
                let dst_ptr = lut[i].as_mut_ptr().add(bit);
                let mut x = 0usize;
                while x + 4 <= bit {
                    let v = _mm_loadu_si128(src_ptr.add(x) as *const __m128i);
                    let r = _mm_xor_si128(v, bs_vec);
                    _mm_storeu_si128(dst_ptr.add(x) as *mut __m128i, r);
                    x += 4;
                }
                while x < bit {
                    *dst_ptr.add(x) = *src_ptr.add(x) ^ bs;
                    x += 1;
                }
            }
        }

        unsafe {
            let lut_ptr = lut.as_ptr() as *const u32;
            // lut[0][0..256], lut[1][0..256], lut[2][0..256], lut[3][0..256] laid out sequentially.
            let lut0 = lut_ptr;
            let lut1 = lut_ptr.add(256);
            let lut2 = lut_ptr.add(512);
            let lut3 = lut_ptr.add(768);

            let mut i = 0usize;
            while i + 8 <= half {
                let w_ptr = ptr.add(half + i);
                let w0 = *w_ptr;
                let w1 = *w_ptr.add(1);
                let w2 = *w_ptr.add(2);
                let w3 = *w_ptr.add(3);
                let w4 = *w_ptr.add(4);
                let w5 = *w_ptr.add(5);
                let w6 = *w_ptr.add(6);
                let w7 = *w_ptr.add(7);

                let p0 = *lut0.add((w0 & 0xFF) as usize)
                    ^ *lut1.add(((w0 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w0 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w0 >> 24) & 0xFF) as usize);
                let p1 = *lut0.add((w1 & 0xFF) as usize)
                    ^ *lut1.add(((w1 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w1 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w1 >> 24) & 0xFF) as usize);
                let p2 = *lut0.add((w2 & 0xFF) as usize)
                    ^ *lut1.add(((w2 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w2 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w2 >> 24) & 0xFF) as usize);
                let p3 = *lut0.add((w3 & 0xFF) as usize)
                    ^ *lut1.add(((w3 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w3 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w3 >> 24) & 0xFF) as usize);
                let p4 = *lut0.add((w4 & 0xFF) as usize)
                    ^ *lut1.add(((w4 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w4 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w4 >> 24) & 0xFF) as usize);
                let p5 = *lut0.add((w5 & 0xFF) as usize)
                    ^ *lut1.add(((w5 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w5 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w5 >> 24) & 0xFF) as usize);
                let p6 = *lut0.add((w6 & 0xFF) as usize)
                    ^ *lut1.add(((w6 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w6 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w6 >> 24) & 0xFF) as usize);
                let p7 = *lut0.add((w7 & 0xFF) as usize)
                    ^ *lut1.add(((w7 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w7 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w7 >> 24) & 0xFF) as usize);

                let u_ptr = ptr.add(i);
                let u0 = *u_ptr ^ p0;
                let u1 = *u_ptr.add(1) ^ p1;
                let u2 = *u_ptr.add(2) ^ p2;
                let u3 = *u_ptr.add(3) ^ p3;
                let u4 = *u_ptr.add(4) ^ p4;
                let u5 = *u_ptr.add(5) ^ p5;
                let u6 = *u_ptr.add(6) ^ p6;
                let u7 = *u_ptr.add(7) ^ p7;
                *u_ptr = u0;
                *u_ptr.add(1) = u1;
                *u_ptr.add(2) = u2;
                *u_ptr.add(3) = u3;
                *u_ptr.add(4) = u4;
                *u_ptr.add(5) = u5;
                *u_ptr.add(6) = u6;
                *u_ptr.add(7) = u7;
                *w_ptr = w0 ^ u0;
                *w_ptr.add(1) = w1 ^ u1;
                *w_ptr.add(2) = w2 ^ u2;
                *w_ptr.add(3) = w3 ^ u3;
                *w_ptr.add(4) = w4 ^ u4;
                *w_ptr.add(5) = w5 ^ u5;
                *w_ptr.add(6) = w6 ^ u6;
                *w_ptr.add(7) = w7 ^ u7;
                i += 8;
            }
            while i < half {
                let w_i = *ptr.add(half + i);
                let p = *lut0.add((w_i & 0xFF) as usize)
                    ^ *lut1.add(((w_i >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w_i >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w_i >> 24) & 0xFF) as usize);
                let u_new = *ptr.add(i) ^ p;
                *ptr.add(i) = u_new;
                *ptr.add(half + i) = w_i ^ u_new;
                i += 1;
            }
        }
        return;
    }

    // Fall back to CLMUL path for small sub-butterflies.
    unsafe {
        // Pack lambda once
        let zero = _mm_setzero_si128();
        let lam_packed = _mm_unpacklo_epi8(
            _mm_cvtsi32_si128(u32::from_le_bytes(lambda.coeffs) as i32),
            zero,
        );
        let mask_ff = _mm_set1_epi16(0xFF);
        let lut_packed = crate::extension_fields::irred_mul_lut_packed_ptr();

        // Compute lambda * w, returning u32. Uses packed u32 LUT: one lookup
        // per reduction stage (3 total) instead of 4 byte loads per stage.
        #[inline(always)]
        unsafe fn mul_one_u32(
            lam_packed: __m128i,
            zero: __m128i,
            mask_ff: __m128i,
            lut: *const u32,
            w: u32,
        ) -> u32 {
            let b = _mm_unpacklo_epi8(_mm_cvtsi32_si128(w as i32), zero);
            let prod = _mm_clmulepi64_si128(lam_packed, b, 0x00);
            let hi = _mm_srli_epi16(prod, 8);
            let lo = _mm_and_si128(prod, mask_ff);
            let p = _mm_xor_si128(
                _mm_xor_si128(hi, _mm_slli_epi16(hi, 2)),
                _mm_xor_si128(_mm_slli_epi16(hi, 3), _mm_slli_epi16(hi, 4)),
            );
            let combined = _mm_xor_si128(lo, _mm_and_si128(p, mask_ff));
            let overflow = _mm_srli_epi16(p, 8);
            let p2 = _mm_xor_si128(
                _mm_xor_si128(overflow, _mm_slli_epi16(overflow, 2)),
                _mm_xor_si128(_mm_slli_epi16(overflow, 3), _mm_slli_epi16(overflow, 4)),
            );
            let res = _mm_and_si128(_mm_xor_si128(combined, p2), mask_ff);

            // Pack to 8 bytes (lower 64 bits). Treat as u64 then split.
            let packed = _mm_packus_epi16(res, res);
            let bytes = _mm_extract_epi64(packed, 0) as u64;

            // 7 relevant bytes: b0..b6 in low 56 bits.
            // Use packed u32 LUT where each entry is
            //   (gf8_mul(x, r0) << 0) | (gf8_mul(x, r1) << 8) | ...
            // so each "shift by k bytes" lands the contributions in the
            // correct positions for c[k..k+4] via u32 XOR.
            //
            // Reduction semantics (byte positions 0..6):
            //   t = b6; c[k+2..k+6] ^= lut_packed[t] shifted; with k=0
            //   t = b5 (after update); c[k+1..k+5] ^= lut_packed[t] shifted with k=0
            //   t = b4 (after update); c[k..k+4] ^= lut_packed[t]; with k=0
            // Since the packed LUT is already in the c[0..3] layout,
            // we need different shifts for the earlier stages.

            let b0 = (bytes & 0xFF) as u32;
            let b1 = ((bytes >> 8) & 0xFF) as u32;
            let b2 = ((bytes >> 16) & 0xFF) as u32;
            let b3 = ((bytes >> 24) & 0xFF) as u32;
            let b4 = ((bytes >> 32) & 0xFF) as u8;
            let b5 = ((bytes >> 40) & 0xFF) as u8;
            let b6 = ((bytes >> 48) & 0xFF) as u8;

            // Start with lower 4 bytes as c[0..3].
            let mut c = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            // Also track "virtual c[4..6]" which will be XORed in sequence.
            // Stage 1: t=b6. Contributes to c[2..5]. Contribution pattern is
            // shifted by 2 bytes, so lut[b6] << 16 affects c[2,3,4,5] where
            // c[4,5] are still in b4,b5.
            let l6 = *lut.add(b6 as usize);
            let mut c4 = b4 ^ (((l6 >> 16) & 0xFF) as u8);
            let c5 = b5 ^ (((l6 >> 24) & 0xFF) as u8);
            c ^= l6 << 16; // affects c[2..5] bytes; c[4..5] ignored here
                           // Only the lower 16 bits of (l6 << 16) land in c[2..3]; c[4..5]
                           // portion was meant for b4,b5 which we handle separately above.
                           // So we need to mask: only XOR the low 16 bits into c's upper 16 bits.
                           // Actually (l6 << 16) already lands in c[2..3] of a u32; c[4..5] spill out of u32.
                           // Good — no masking needed.

            // Stage 2: t=c5. Contributes to c[1..4].
            let l5 = *lut.add(c5 as usize);
            c4 ^= ((l5 >> 24) & 0xFF) as u8; // c5 -> r3 -> c[4]
            c ^= l5 << 8; // l5 shifted by 1 byte: c[1..4]
                          // The c[4] byte spilled out of the u32; it's handled via c4.
                          // Need to XOR c[4] portion of l5 into c4 (already done above).

            // Stage 3: t=c4. Contributes to c[0..3].
            let l4 = *lut.add(c4 as usize);
            c ^= l4; // l4 in c[0..3]

            c
        }

        let mut i = 0usize;
        while i + 8 <= half {
            // Load 8 × u32 w-values (32 bytes = 2 __m128i)
            let w_ptr = ptr.add(half + i);
            let w0 = *w_ptr;
            let w1 = *w_ptr.add(1);
            let w2 = *w_ptr.add(2);
            let w3 = *w_ptr.add(3);
            let w4 = *w_ptr.add(4);
            let w5 = *w_ptr.add(5);
            let w6 = *w_ptr.add(6);
            let w7 = *w_ptr.add(7);

            let p0 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w0);
            let p1 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w1);
            let p2 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w2);
            let p3 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w3);
            let p4 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w4);
            let p5 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w5);
            let p6 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w6);
            let p7 = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w7);

            let u_ptr = ptr.add(i);
            let u0 = *u_ptr ^ p0;
            let u1 = *u_ptr.add(1) ^ p1;
            let u2 = *u_ptr.add(2) ^ p2;
            let u3 = *u_ptr.add(3) ^ p3;
            let u4 = *u_ptr.add(4) ^ p4;
            let u5 = *u_ptr.add(5) ^ p5;
            let u6 = *u_ptr.add(6) ^ p6;
            let u7 = *u_ptr.add(7) ^ p7;
            *u_ptr = u0;
            *u_ptr.add(1) = u1;
            *u_ptr.add(2) = u2;
            *u_ptr.add(3) = u3;
            *u_ptr.add(4) = u4;
            *u_ptr.add(5) = u5;
            *u_ptr.add(6) = u6;
            *u_ptr.add(7) = u7;
            *w_ptr = w0 ^ u0;
            *w_ptr.add(1) = w1 ^ u1;
            *w_ptr.add(2) = w2 ^ u2;
            *w_ptr.add(3) = w3 ^ u3;
            *w_ptr.add(4) = w4 ^ u4;
            *w_ptr.add(5) = w5 ^ u5;
            *w_ptr.add(6) = w6 ^ u6;
            *w_ptr.add(7) = w7 ^ u7;
            i += 8;
        }
        while i < half {
            let w_i = *ptr.add(half + i);
            let p = mul_one_u32(lam_packed, zero, mask_ff, lut_packed, w_i);
            let u_new = *ptr.add(i) ^ p;
            *ptr.add(i) = u_new;
            *ptr.add(half + i) = w_i ^ u_new;
            i += 1;
        }
    }
}

/// NEON-optimized FFT butterfly for Gf2p32Direct on aarch64 (Apple Silicon).
///
/// Mirrors the x86 implementation:
///   - `half >= 128`: build a 4×256 u32 byte-LUT for the GF(2)-linear map
///     `x → lambda * x`, then run an 8-way-unrolled scalar inner loop. Apple
///     cores have very high load throughput, so the scalar u32 lookups are
///     fast. Precompute uses NEON `veorq_u32` for the subset-XOR expansion.
///   - `half < 128`: per-element PMULL + Conway Barrett + 3-stage byte-LUT
///     reduction. Apple PMULL is 1-cycle latency / 2-per-cycle throughput
///     (vs Intel's 7/1), so this path is much cheaper than on x86.
#[cfg(target_arch = "aarch64")]
#[inline]
fn fft_mul_direct(
    v: &mut [crate::extension_fields::Gf2p32Direct],
    lambda: crate::extension_fields::Gf2p32Direct,
) {
    use crate::extension_fields::Gf2p32Direct;
    use std::arch::aarch64::*;

    let half = v.len() / 2;
    let ptr = v.as_mut_ptr() as *mut u32;

    // Per-byte GF(2^8) doubling packed as u32 (Conway: x^8 = x^4+x^3+x^2+1, R=0x1D)
    #[inline(always)]
    fn mul2_u32(v: u32) -> u32 {
        let shifted = (v & 0x7F7F7F7F) << 1;
        let xor_mask = ((v & 0x80808080) >> 7).wrapping_mul(0x1D);
        shifted ^ xor_mask
    }

    if half >= 128 {
        unsafe {
            // Step 1: base[i] = (lambda * α^i).to_u32() and powers of 2 thereof.
            let mut base_shifts = [[0u32; 8]; 4];
            for i in 0..4 {
                let mut coeffs = [0u8; 4];
                coeffs[i] = 1;
                let base_i =
                    u32::from_le_bytes(lambda.mul_x4_x_1_lut(Gf2p32Direct { coeffs }).coeffs);
                base_shifts[i][0] = base_i;
                for k in 1..8 {
                    base_shifts[i][k] = mul2_u32(base_shifts[i][k - 1]);
                }
            }

            // Step 2: build the 4 × 256 LUT via subset expansion.
            // For k=0..2 (loops of 1, 2, 4 XORs) — scalar.
            // For k=3..8 (loops of 8..128 XORs) — NEON `veorq_u32` (4 u32 / op).
            let mut lut: [[u32; 256]; 4] = [[0u32; 256]; 4];
            for i in 0..4 {
                for k in 0..3 {
                    let bit = 1usize << k;
                    let bs = base_shifts[i][k];
                    for x in 0..bit {
                        lut[i][x | bit] = lut[i][x] ^ bs;
                    }
                }
                for k in 3..8 {
                    let bit = 1usize << k;
                    let bs = base_shifts[i][k];
                    let bs_vec = vdupq_n_u32(bs);
                    let src_ptr = lut[i].as_ptr();
                    let dst_ptr = lut[i].as_mut_ptr().add(bit);
                    let mut x = 0usize;
                    while x + 4 <= bit {
                        let val = vld1q_u32(src_ptr.add(x));
                        let r = veorq_u32(val, bs_vec);
                        vst1q_u32(dst_ptr.add(x), r);
                        x += 4;
                    }
                    while x < bit {
                        *dst_ptr.add(x) = *src_ptr.add(x) ^ bs;
                        x += 1;
                    }
                }
            }

            let lut_ptr = lut.as_ptr() as *const u32;
            let lut0 = lut_ptr;
            let lut1 = lut_ptr.add(256);
            let lut2 = lut_ptr.add(512);
            let lut3 = lut_ptr.add(768);

            // 8-way unrolled inner loop (scalar u32 ops; Apple has 3+ loads/cycle).
            let mut i = 0usize;
            while i + 8 <= half {
                let w_ptr = ptr.add(half + i);
                let w0 = *w_ptr;
                let w1 = *w_ptr.add(1);
                let w2 = *w_ptr.add(2);
                let w3 = *w_ptr.add(3);
                let w4 = *w_ptr.add(4);
                let w5 = *w_ptr.add(5);
                let w6 = *w_ptr.add(6);
                let w7 = *w_ptr.add(7);

                let p0 = *lut0.add((w0 & 0xFF) as usize)
                    ^ *lut1.add(((w0 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w0 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w0 >> 24) & 0xFF) as usize);
                let p1 = *lut0.add((w1 & 0xFF) as usize)
                    ^ *lut1.add(((w1 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w1 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w1 >> 24) & 0xFF) as usize);
                let p2 = *lut0.add((w2 & 0xFF) as usize)
                    ^ *lut1.add(((w2 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w2 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w2 >> 24) & 0xFF) as usize);
                let p3 = *lut0.add((w3 & 0xFF) as usize)
                    ^ *lut1.add(((w3 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w3 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w3 >> 24) & 0xFF) as usize);
                let p4 = *lut0.add((w4 & 0xFF) as usize)
                    ^ *lut1.add(((w4 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w4 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w4 >> 24) & 0xFF) as usize);
                let p5 = *lut0.add((w5 & 0xFF) as usize)
                    ^ *lut1.add(((w5 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w5 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w5 >> 24) & 0xFF) as usize);
                let p6 = *lut0.add((w6 & 0xFF) as usize)
                    ^ *lut1.add(((w6 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w6 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w6 >> 24) & 0xFF) as usize);
                let p7 = *lut0.add((w7 & 0xFF) as usize)
                    ^ *lut1.add(((w7 >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w7 >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w7 >> 24) & 0xFF) as usize);

                let u_ptr = ptr.add(i);
                let u0 = *u_ptr ^ p0;
                let u1 = *u_ptr.add(1) ^ p1;
                let u2 = *u_ptr.add(2) ^ p2;
                let u3 = *u_ptr.add(3) ^ p3;
                let u4 = *u_ptr.add(4) ^ p4;
                let u5 = *u_ptr.add(5) ^ p5;
                let u6 = *u_ptr.add(6) ^ p6;
                let u7 = *u_ptr.add(7) ^ p7;
                *u_ptr = u0;
                *u_ptr.add(1) = u1;
                *u_ptr.add(2) = u2;
                *u_ptr.add(3) = u3;
                *u_ptr.add(4) = u4;
                *u_ptr.add(5) = u5;
                *u_ptr.add(6) = u6;
                *u_ptr.add(7) = u7;
                *w_ptr = w0 ^ u0;
                *w_ptr.add(1) = w1 ^ u1;
                *w_ptr.add(2) = w2 ^ u2;
                *w_ptr.add(3) = w3 ^ u3;
                *w_ptr.add(4) = w4 ^ u4;
                *w_ptr.add(5) = w5 ^ u5;
                *w_ptr.add(6) = w6 ^ u6;
                *w_ptr.add(7) = w7 ^ u7;
                i += 8;
            }
            while i < half {
                let w_i = *ptr.add(half + i);
                let p = *lut0.add((w_i & 0xFF) as usize)
                    ^ *lut1.add(((w_i >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w_i >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w_i >> 24) & 0xFF) as usize);
                let u_new = *ptr.add(i) ^ p;
                *ptr.add(i) = u_new;
                *ptr.add(half + i) = w_i ^ u_new;
                i += 1;
            }
        }
        return;
    }

    // Small-half path: PMULL-based per-element multiply.
    // Apple PMULL is 1-cyc lat / 2-per-cyc throughput, so this is genuinely
    // fast on M-series — far better than the 7-cyc-latency Intel CLMUL.
    unsafe {
        // Pack lambda's 4 bytes into 4 × 16-bit lanes (low 64 bits of vector)
        let lam_u64 = u32::from_le_bytes(lambda.coeffs) as u64;
        let lam_bytes = vcreate_u8(lam_u64);
        let lam_wide = vmovl_u8(lam_bytes); // u8x8 → u16x8
        let lam_packed = vgetq_lane_u64(vreinterpretq_u64_u16(lam_wide), 0);
        let lut = crate::extension_fields::irred_mul_lut_packed_ptr();

        #[inline(always)]
        unsafe fn mul_one_u32(lam_packed: u64, lut: *const u32, w: u32) -> u32 {
            use std::arch::aarch64::*;

            // Spread w's 4 bytes into 4 × 16-bit lanes (low 64 bits)
            let w_bytes = vcreate_u8(w as u64);
            let w_wide = vmovl_u8(w_bytes);
            let w_packed = vgetq_lane_u64(vreinterpretq_u64_u16(w_wide), 0);

            // PMULL: 8-byte * 8-byte polynomial product → 16-byte result.
            // The 4 byte-byte products land in 4 × 16-bit slots [s0..s3, s4..s6, 0]
            // (s0..s6 hold the unreduced byte-coefficient products).
            let prod = vmull_p64(lam_packed, w_packed);
            let prod_u16 = vreinterpretq_u16_p128(prod);

            // NEON Conway Barrett over all 8 × 16-bit lanes (matches the
            // existing `mul_x4_x_1` implementation).
            let mask_ff = vdupq_n_u16(0xFF);
            let hi = vshrq_n_u16(prod_u16, 8);
            let lo = vandq_u16(prod_u16, mask_ff);
            let p = veorq_u16(
                veorq_u16(hi, vshlq_n_u16(hi, 2)),
                veorq_u16(vshlq_n_u16(hi, 3), vshlq_n_u16(hi, 4)),
            );
            let combined = veorq_u16(lo, vandq_u16(p, mask_ff));
            let overflow = vshrq_n_u16(p, 8);
            let p2 = veorq_u16(
                veorq_u16(overflow, vshlq_n_u16(overflow, 2)),
                veorq_u16(vshlq_n_u16(overflow, 3), vshlq_n_u16(overflow, 4)),
            );
            let res = vandq_u16(veorq_u16(combined, p2), mask_ff);

            // Pack 8 × 16-bit lanes back to 8 × 8-bit (low 64 bits).
            let res_u8 = vmovn_u16(res);
            let bytes = vget_lane_u64(vreinterpret_u64_u8(res_u8), 0);

            let b0 = (bytes & 0xFF) as u32;
            let b1 = ((bytes >> 8) & 0xFF) as u32;
            let b2 = ((bytes >> 16) & 0xFF) as u32;
            let b3 = ((bytes >> 24) & 0xFF) as u32;
            let b4 = ((bytes >> 32) & 0xFF) as u8;
            let b5 = ((bytes >> 40) & 0xFF) as u8;
            let b6 = ((bytes >> 48) & 0xFF) as u8;

            let mut c = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

            // 3-stage Conway polynomial reduction (matches x86 path layout).
            let l6 = *lut.add(b6 as usize);
            let mut c4 = b4 ^ (((l6 >> 16) & 0xFF) as u8);
            let c5 = b5 ^ (((l6 >> 24) & 0xFF) as u8);
            c ^= l6 << 16;

            let l5 = *lut.add(c5 as usize);
            c4 ^= ((l5 >> 24) & 0xFF) as u8;
            c ^= l5 << 8;

            let l4 = *lut.add(c4 as usize);
            c ^= l4;

            c
        }

        let mut i = 0usize;
        while i + 8 <= half {
            let w_ptr = ptr.add(half + i);
            let w0 = *w_ptr;
            let w1 = *w_ptr.add(1);
            let w2 = *w_ptr.add(2);
            let w3 = *w_ptr.add(3);
            let w4 = *w_ptr.add(4);
            let w5 = *w_ptr.add(5);
            let w6 = *w_ptr.add(6);
            let w7 = *w_ptr.add(7);

            let p0 = mul_one_u32(lam_packed, lut, w0);
            let p1 = mul_one_u32(lam_packed, lut, w1);
            let p2 = mul_one_u32(lam_packed, lut, w2);
            let p3 = mul_one_u32(lam_packed, lut, w3);
            let p4 = mul_one_u32(lam_packed, lut, w4);
            let p5 = mul_one_u32(lam_packed, lut, w5);
            let p6 = mul_one_u32(lam_packed, lut, w6);
            let p7 = mul_one_u32(lam_packed, lut, w7);

            let u_ptr = ptr.add(i);
            let u0 = *u_ptr ^ p0;
            let u1 = *u_ptr.add(1) ^ p1;
            let u2 = *u_ptr.add(2) ^ p2;
            let u3 = *u_ptr.add(3) ^ p3;
            let u4 = *u_ptr.add(4) ^ p4;
            let u5 = *u_ptr.add(5) ^ p5;
            let u6 = *u_ptr.add(6) ^ p6;
            let u7 = *u_ptr.add(7) ^ p7;
            *u_ptr = u0;
            *u_ptr.add(1) = u1;
            *u_ptr.add(2) = u2;
            *u_ptr.add(3) = u3;
            *u_ptr.add(4) = u4;
            *u_ptr.add(5) = u5;
            *u_ptr.add(6) = u6;
            *u_ptr.add(7) = u7;
            *w_ptr = w0 ^ u0;
            *w_ptr.add(1) = w1 ^ u1;
            *w_ptr.add(2) = w2 ^ u2;
            *w_ptr.add(3) = w3 ^ u3;
            *w_ptr.add(4) = w4 ^ u4;
            *w_ptr.add(5) = w5 ^ u5;
            *w_ptr.add(6) = w6 ^ u6;
            *w_ptr.add(7) = w7 ^ u7;
            i += 8;
        }
        while i < half {
            let w_i = *ptr.add(half + i);
            let p = mul_one_u32(lam_packed, lut, w_i);
            let u_new = *ptr.add(i) ^ p;
            *ptr.add(i) = u_new;
            *ptr.add(half + i) = w_i ^ u_new;
            i += 1;
        }
    }
}

/// aarch64 NEON paired FFT butterfly for Gf2p32Direct: processes 2 rows
/// interleaved. Doubles outstanding loads/stores so the OoO engine can
/// hide the latency of LUT loads + memory write/read chains. Uses the same
/// LUT for both rows (lambda is shared per butterfly).
#[cfg(target_arch = "aarch64")]
#[inline]
fn fft_mul_direct_pair(
    v1: &mut [crate::extension_fields::Gf2p32Direct],
    v2: &mut [crate::extension_fields::Gf2p32Direct],
    lambda: crate::extension_fields::Gf2p32Direct,
) {
    use crate::extension_fields::Gf2p32Direct;
    use std::arch::aarch64::*;

    debug_assert_eq!(v1.len(), v2.len());
    let half = v1.len() / 2;
    let p1 = v1.as_mut_ptr() as *mut u32;
    let p2 = v2.as_mut_ptr() as *mut u32;

    #[inline(always)]
    fn mul2_u32(v: u32) -> u32 {
        let shifted = (v & 0x7F7F7F7F) << 1;
        let xor_mask = ((v & 0x80808080) >> 7).wrapping_mul(0x1D);
        shifted ^ xor_mask
    }

    if half >= 128 {
        unsafe {
            // Build the same 4×256 byte-LUT as fft_mul_direct does — shared
            // by both rows since they use the same lambda.
            let mut base_shifts = [[0u32; 8]; 4];
            for i in 0..4 {
                let mut coeffs = [0u8; 4];
                coeffs[i] = 1;
                let base_i =
                    u32::from_le_bytes(lambda.mul_x4_x_1_lut(Gf2p32Direct { coeffs }).coeffs);
                base_shifts[i][0] = base_i;
                for k in 1..8 {
                    base_shifts[i][k] = mul2_u32(base_shifts[i][k - 1]);
                }
            }

            let mut lut: [[u32; 256]; 4] = [[0u32; 256]; 4];
            for i in 0..4 {
                for k in 0..3 {
                    let bit = 1usize << k;
                    let bs = base_shifts[i][k];
                    for x in 0..bit {
                        lut[i][x | bit] = lut[i][x] ^ bs;
                    }
                }
                for k in 3..8 {
                    let bit = 1usize << k;
                    let bs = base_shifts[i][k];
                    let bs_vec = vdupq_n_u32(bs);
                    let src_ptr = lut[i].as_ptr();
                    let dst_ptr = lut[i].as_mut_ptr().add(bit);
                    let mut x = 0usize;
                    while x + 4 <= bit {
                        let val = vld1q_u32(src_ptr.add(x));
                        let r = veorq_u32(val, bs_vec);
                        vst1q_u32(dst_ptr.add(x), r);
                        x += 4;
                    }
                    while x < bit {
                        *dst_ptr.add(x) = *src_ptr.add(x) ^ bs;
                        x += 1;
                    }
                }
            }

            let lut_ptr = lut.as_ptr() as *const u32;
            let lut0 = lut_ptr;
            let lut1 = lut_ptr.add(256);
            let lut2 = lut_ptr.add(512);
            let lut3 = lut_ptr.add(768);

            // 8-way unrolled inner loop, BUT processing 8 elements from
            // each of v1 and v2 interleaved → 16 in-flight elements per iter.
            // Doubles the outstanding LUT loads + u/w accesses, giving the
            // OoO engine more independent work to schedule.
            #[inline(always)]
            unsafe fn lookup4(
                lut0: *const u32,
                lut1: *const u32,
                lut2: *const u32,
                lut3: *const u32,
                w: u32,
            ) -> u32 {
                *lut0.add((w & 0xFF) as usize)
                    ^ *lut1.add(((w >> 8) & 0xFF) as usize)
                    ^ *lut2.add(((w >> 16) & 0xFF) as usize)
                    ^ *lut3.add(((w >> 24) & 0xFF) as usize)
            }

            let mut i = 0usize;
            while i + 8 <= half {
                // Hint the prefetcher for both rows
                std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p1.add(half + i + 32) as *const u8, options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p2.add(half + i + 32) as *const u8, options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p1.add(i + 32) as *const u8, options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p2.add(i + 32) as *const u8, options(nostack, preserves_flags));

                // Load all 16 w values up front (8 per row)
                let w1_ptr = p1.add(half + i);
                let w2_ptr = p2.add(half + i);
                let a0 = *w1_ptr;
                let b0 = *w2_ptr;
                let a1 = *w1_ptr.add(1);
                let b1 = *w2_ptr.add(1);
                let a2 = *w1_ptr.add(2);
                let b2 = *w2_ptr.add(2);
                let a3 = *w1_ptr.add(3);
                let b3 = *w2_ptr.add(3);
                let a4 = *w1_ptr.add(4);
                let b4 = *w2_ptr.add(4);
                let a5 = *w1_ptr.add(5);
                let b5 = *w2_ptr.add(5);
                let a6 = *w1_ptr.add(6);
                let b6 = *w2_ptr.add(6);
                let a7 = *w1_ptr.add(7);
                let b7 = *w2_ptr.add(7);

                // Compute all 16 products. Loads from the LUT are independent
                // across both rows and across the 8 elements within each row,
                // so the OoO engine has 64 independent loads to schedule.
                let pa0 = lookup4(lut0, lut1, lut2, lut3, a0);
                let pb0 = lookup4(lut0, lut1, lut2, lut3, b0);
                let pa1 = lookup4(lut0, lut1, lut2, lut3, a1);
                let pb1 = lookup4(lut0, lut1, lut2, lut3, b1);
                let pa2 = lookup4(lut0, lut1, lut2, lut3, a2);
                let pb2 = lookup4(lut0, lut1, lut2, lut3, b2);
                let pa3 = lookup4(lut0, lut1, lut2, lut3, a3);
                let pb3 = lookup4(lut0, lut1, lut2, lut3, b3);
                let pa4 = lookup4(lut0, lut1, lut2, lut3, a4);
                let pb4 = lookup4(lut0, lut1, lut2, lut3, b4);
                let pa5 = lookup4(lut0, lut1, lut2, lut3, a5);
                let pb5 = lookup4(lut0, lut1, lut2, lut3, b5);
                let pa6 = lookup4(lut0, lut1, lut2, lut3, a6);
                let pb6 = lookup4(lut0, lut1, lut2, lut3, b6);
                let pa7 = lookup4(lut0, lut1, lut2, lut3, a7);
                let pb7 = lookup4(lut0, lut1, lut2, lut3, b7);

                // Read u (16 loads), XOR with products, write u_new (16 stores)
                let u1_ptr = p1.add(i);
                let u2_ptr = p2.add(i);
                let ua0 = *u1_ptr ^ pa0;
                let ub0 = *u2_ptr ^ pb0;
                let ua1 = *u1_ptr.add(1) ^ pa1;
                let ub1 = *u2_ptr.add(1) ^ pb1;
                let ua2 = *u1_ptr.add(2) ^ pa2;
                let ub2 = *u2_ptr.add(2) ^ pb2;
                let ua3 = *u1_ptr.add(3) ^ pa3;
                let ub3 = *u2_ptr.add(3) ^ pb3;
                let ua4 = *u1_ptr.add(4) ^ pa4;
                let ub4 = *u2_ptr.add(4) ^ pb4;
                let ua5 = *u1_ptr.add(5) ^ pa5;
                let ub5 = *u2_ptr.add(5) ^ pb5;
                let ua6 = *u1_ptr.add(6) ^ pa6;
                let ub6 = *u2_ptr.add(6) ^ pb6;
                let ua7 = *u1_ptr.add(7) ^ pa7;
                let ub7 = *u2_ptr.add(7) ^ pb7;

                *u1_ptr = ua0;
                *u2_ptr = ub0;
                *u1_ptr.add(1) = ua1;
                *u2_ptr.add(1) = ub1;
                *u1_ptr.add(2) = ua2;
                *u2_ptr.add(2) = ub2;
                *u1_ptr.add(3) = ua3;
                *u2_ptr.add(3) = ub3;
                *u1_ptr.add(4) = ua4;
                *u2_ptr.add(4) = ub4;
                *u1_ptr.add(5) = ua5;
                *u2_ptr.add(5) = ub5;
                *u1_ptr.add(6) = ua6;
                *u2_ptr.add(6) = ub6;
                *u1_ptr.add(7) = ua7;
                *u2_ptr.add(7) = ub7;

                *w1_ptr = a0 ^ ua0;
                *w2_ptr = b0 ^ ub0;
                *w1_ptr.add(1) = a1 ^ ua1;
                *w2_ptr.add(1) = b1 ^ ub1;
                *w1_ptr.add(2) = a2 ^ ua2;
                *w2_ptr.add(2) = b2 ^ ub2;
                *w1_ptr.add(3) = a3 ^ ua3;
                *w2_ptr.add(3) = b3 ^ ub3;
                *w1_ptr.add(4) = a4 ^ ua4;
                *w2_ptr.add(4) = b4 ^ ub4;
                *w1_ptr.add(5) = a5 ^ ua5;
                *w2_ptr.add(5) = b5 ^ ub5;
                *w1_ptr.add(6) = a6 ^ ua6;
                *w2_ptr.add(6) = b6 ^ ub6;
                *w1_ptr.add(7) = a7 ^ ua7;
                *w2_ptr.add(7) = b7 ^ ub7;

                i += 8;
            }
            // Tail: do the leftover one row at a time using the LUT
            while i < half {
                for ptr in [p1, p2] {
                    let w_i = *ptr.add(half + i);
                    let p = lookup4(lut0, lut1, lut2, lut3, w_i);
                    let u_new = *ptr.add(i) ^ p;
                    *ptr.add(i) = u_new;
                    *ptr.add(half + i) = w_i ^ u_new;
                }
                i += 1;
            }
        }
        return;
    }

    // Small-half path: paired PMULL multiply. Same lambda for both rows,
    // so we share lam_packed and the reduction LUT pointer.
    unsafe {
        let lam_u64 = u32::from_le_bytes(lambda.coeffs) as u64;
        let lam_bytes = vcreate_u8(lam_u64);
        let lam_wide = vmovl_u8(lam_bytes);
        let lam_packed = vgetq_lane_u64(vreinterpretq_u64_u16(lam_wide), 0);
        let lut = crate::extension_fields::irred_mul_lut_packed_ptr();

        #[inline(always)]
        unsafe fn mul_one_u32(lam_packed: u64, lut: *const u32, w: u32) -> u32 {
            use std::arch::aarch64::*;
            let w_bytes = vcreate_u8(w as u64);
            let w_wide = vmovl_u8(w_bytes);
            let w_packed = vgetq_lane_u64(vreinterpretq_u64_u16(w_wide), 0);
            let prod = vmull_p64(lam_packed, w_packed);
            let prod_u16 = vreinterpretq_u16_p128(prod);
            let mask_ff = vdupq_n_u16(0xFF);
            let hi = vshrq_n_u16(prod_u16, 8);
            let lo = vandq_u16(prod_u16, mask_ff);
            let p = veorq_u16(
                veorq_u16(hi, vshlq_n_u16(hi, 2)),
                veorq_u16(vshlq_n_u16(hi, 3), vshlq_n_u16(hi, 4)),
            );
            let combined = veorq_u16(lo, vandq_u16(p, mask_ff));
            let overflow = vshrq_n_u16(p, 8);
            let p2 = veorq_u16(
                veorq_u16(overflow, vshlq_n_u16(overflow, 2)),
                veorq_u16(vshlq_n_u16(overflow, 3), vshlq_n_u16(overflow, 4)),
            );
            let res = vandq_u16(veorq_u16(combined, p2), mask_ff);
            let res_u8 = vmovn_u16(res);
            let bytes = vget_lane_u64(vreinterpret_u64_u8(res_u8), 0);

            let b0 = (bytes & 0xFF) as u32;
            let b1 = ((bytes >> 8) & 0xFF) as u32;
            let b2 = ((bytes >> 16) & 0xFF) as u32;
            let b3 = ((bytes >> 24) & 0xFF) as u32;
            let b4 = ((bytes >> 32) & 0xFF) as u8;
            let b5 = ((bytes >> 40) & 0xFF) as u8;
            let b6 = ((bytes >> 48) & 0xFF) as u8;

            let mut c = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            let l6 = *lut.add(b6 as usize);
            let mut c4 = b4 ^ (((l6 >> 16) & 0xFF) as u8);
            let c5 = b5 ^ (((l6 >> 24) & 0xFF) as u8);
            c ^= l6 << 16;
            let l5 = *lut.add(c5 as usize);
            c4 ^= ((l5 >> 24) & 0xFF) as u8;
            c ^= l5 << 8;
            let l4 = *lut.add(c4 as usize);
            c ^= l4;
            c
        }

        // 4-way per row × 2 rows interleaved = 8 in-flight PMULL chains.
        // Apple PMULL is 1-cycle latency / 2-per-cycle throughput, so 8
        // in-flight is plenty to keep both PMULL ports busy.
        let mut i = 0usize;
        while i + 4 <= half {
            let w1_ptr = p1.add(half + i);
            let w2_ptr = p2.add(half + i);
            let a0 = *w1_ptr;
            let b0 = *w2_ptr;
            let a1 = *w1_ptr.add(1);
            let b1 = *w2_ptr.add(1);
            let a2 = *w1_ptr.add(2);
            let b2 = *w2_ptr.add(2);
            let a3 = *w1_ptr.add(3);
            let b3 = *w2_ptr.add(3);

            let pa0 = mul_one_u32(lam_packed, lut, a0);
            let pb0 = mul_one_u32(lam_packed, lut, b0);
            let pa1 = mul_one_u32(lam_packed, lut, a1);
            let pb1 = mul_one_u32(lam_packed, lut, b1);
            let pa2 = mul_one_u32(lam_packed, lut, a2);
            let pb2 = mul_one_u32(lam_packed, lut, b2);
            let pa3 = mul_one_u32(lam_packed, lut, a3);
            let pb3 = mul_one_u32(lam_packed, lut, b3);

            let u1_ptr = p1.add(i);
            let u2_ptr = p2.add(i);
            let ua0 = *u1_ptr ^ pa0;
            let ub0 = *u2_ptr ^ pb0;
            let ua1 = *u1_ptr.add(1) ^ pa1;
            let ub1 = *u2_ptr.add(1) ^ pb1;
            let ua2 = *u1_ptr.add(2) ^ pa2;
            let ub2 = *u2_ptr.add(2) ^ pb2;
            let ua3 = *u1_ptr.add(3) ^ pa3;
            let ub3 = *u2_ptr.add(3) ^ pb3;

            *u1_ptr = ua0;
            *u2_ptr = ub0;
            *u1_ptr.add(1) = ua1;
            *u2_ptr.add(1) = ub1;
            *u1_ptr.add(2) = ua2;
            *u2_ptr.add(2) = ub2;
            *u1_ptr.add(3) = ua3;
            *u2_ptr.add(3) = ub3;
            *w1_ptr = a0 ^ ua0;
            *w2_ptr = b0 ^ ub0;
            *w1_ptr.add(1) = a1 ^ ua1;
            *w2_ptr.add(1) = b1 ^ ub1;
            *w1_ptr.add(2) = a2 ^ ua2;
            *w2_ptr.add(2) = b2 ^ ub2;
            *w1_ptr.add(3) = a3 ^ ua3;
            *w2_ptr.add(3) = b3 ^ ub3;

            i += 4;
        }
        // Tail: scalar per-row
        while i < half {
            for ptr in [p1, p2] {
                let w_i = *ptr.add(half + i);
                let p = mul_one_u32(lam_packed, lut, w_i);
                let u_new = *ptr.add(i) ^ p;
                *ptr.add(i) = u_new;
                *ptr.add(half + i) = w_i ^ u_new;
            }
            i += 1;
        }
    }
}

/// Fallback for x86_64 and other archs: just call fft_mul_direct twice.
/// The single-row x86 path is already heavily optimized; pairing wouldn't
/// add much because Intel CLMUL has 7-cycle latency and the bottleneck is
/// throughput, not latency hiding.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn fft_mul_direct_pair(
    v1: &mut [crate::extension_fields::Gf2p32Direct],
    v2: &mut [crate::extension_fields::Gf2p32Direct],
    lambda: crate::extension_fields::Gf2p32Direct,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        fft_mul_direct(v1, lambda);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        fft_mul_direct(v2, lambda);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    fft_mul_direct(v1, lambda);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    fft_mul_direct(v2, lambda);
}

/// Generic fallback for non-x86, non-aarch64 archs.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    target_arch = "aarch64",
)))]
#[inline]
fn fft_mul_direct(
    v: &mut [crate::extension_fields::Gf2p32Direct],
    lambda: crate::extension_fields::Gf2p32Direct,
) {
    let half = v.len() / 2;
    let mut i = 0usize;
    while i + 4 <= half {
        unsafe {
            let w0 = *v.get_unchecked(half + i);
            let w1 = *v.get_unchecked(half + i + 1);
            let w2 = *v.get_unchecked(half + i + 2);
            let w3 = *v.get_unchecked(half + i + 3);
            let p0 = lambda.mul_x4_x_1_lut(w0);
            let p1 = lambda.mul_x4_x_1_lut(w1);
            let p2 = lambda.mul_x4_x_1_lut(w2);
            let p3 = lambda.mul_x4_x_1_lut(w3);
            let u0 = *v.get_unchecked(i) + p0;
            let u1 = *v.get_unchecked(i + 1) + p1;
            let u2 = *v.get_unchecked(i + 2) + p2;
            let u3 = *v.get_unchecked(i + 3) + p3;
            *v.get_unchecked_mut(i) = u0;
            *v.get_unchecked_mut(i + 1) = u1;
            *v.get_unchecked_mut(i + 2) = u2;
            *v.get_unchecked_mut(i + 3) = u3;
            *v.get_unchecked_mut(half + i) = w0 + u0;
            *v.get_unchecked_mut(half + i + 1) = w1 + u1;
            *v.get_unchecked_mut(half + i + 2) = w2 + u2;
            *v.get_unchecked_mut(half + i + 3) = w3 + u3;
        }
        i += 4;
    }
    while i < half {
        let w_i = v[half + i];
        let u_new = v[i] + lambda.mul_x4_x_1_lut(w_i);
        v[i] = u_new;
        v[half + i] = w_i + u_new;
        i += 1;
    }
}

/// Specialized recursive FFT for Gf2p32Direct using `fft_mul_direct`.
fn fft_twiddles_direct(
    v: &mut [crate::extension_fields::Gf2p32Direct],
    twiddles: &[crate::extension_fields::Gf2p32Direct],
    idx: usize,
) {
    if v.len() == 1 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        fft_mul_direct(v, twiddles[idx - 1]);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    fft_mul_direct(v, twiddles[idx - 1]);
    let half = v.len() / 2;
    let (u, w) = v.split_at_mut(half);
    fft_twiddles_direct(u, twiddles, 2 * idx);
    fft_twiddles_direct(w, twiddles, 2 * idx + 1);
}

/// Public entry point for native Gf2p32Direct FFT (no isomorphism conversion).
pub fn fft_direct(
    v: &mut [crate::extension_fields::Gf2p32Direct],
    twiddles: &[crate::extension_fields::Gf2p32Direct],
) {
    let n = v.len();
    assert!(n.is_power_of_two(), "FFT size must be a power of 2");
    fft_twiddles_direct(v, twiddles, 1);
}

/// Paired recursive FFT for Gf2p32Direct: processes 2 independent FFTs with
/// interleaved butterflies. On aarch64 each butterfly call uses
/// `fft_mul_direct_pair`, which doubles outstanding LUT loads + memory ops
/// for the OoO engine.
fn fft_twiddles_direct_pair(
    v1: &mut [crate::extension_fields::Gf2p32Direct],
    v2: &mut [crate::extension_fields::Gf2p32Direct],
    twiddles: &[crate::extension_fields::Gf2p32Direct],
    idx: usize,
) {
    if v1.len() == 1 {
        return;
    }
    fft_mul_direct_pair(v1, v2, twiddles[idx - 1]);
    let half = v1.len() / 2;
    let (u1, w1) = v1.split_at_mut(half);
    let (u2, w2) = v2.split_at_mut(half);
    fft_twiddles_direct_pair(u1, u2, twiddles, 2 * idx);
    fft_twiddles_direct_pair(w1, w2, twiddles, 2 * idx + 1);
}

/// Public entry point for paired native Gf2p32Direct FFT: run 2 independent
/// FFTs concurrently. Benefits memory-latency-bound workloads (the typical
/// case for our LUT-based byte multiply path) by doubling outstanding loads.
pub fn fft_direct_pair(
    v1: &mut [crate::extension_fields::Gf2p32Direct],
    v2: &mut [crate::extension_fields::Gf2p32Direct],
    twiddles: &[crate::extension_fields::Gf2p32Direct],
) {
    let n = v1.len();
    assert_eq!(n, v2.len(), "paired FFT requires equal-length inputs");
    assert!(n.is_power_of_two(), "FFT size must be a power of 2");
    fft_twiddles_direct_pair(v1, v2, twiddles, 1);
}

/// Paired recursive FFT: processes 2 independent FFTs with interleaved butterflies.
/// Each butterfly on v1 is paired with the corresponding butterfly on v2, so
/// memory requests from both rows are in flight simultaneously.
fn fft_twiddles_bf32_pair(
    v1: &mut [crate::binary_fields::BinaryElem32],
    v2: &mut [crate::binary_fields::BinaryElem32],
    twiddles: &[crate::binary_fields::BinaryElem32],
    idx: usize,
) {
    if v1.len() == 1 {
        return;
    }
    fft_mul_bf32_pair(v1, v2, twiddles[idx - 1]);
    let half = v1.len() / 2;
    let (u1, w1) = v1.split_at_mut(half);
    let (u2, w2) = v2.split_at_mut(half);
    fft_twiddles_bf32_pair(u1, u2, twiddles, 2 * idx);
    fft_twiddles_bf32_pair(w1, w2, twiddles, 2 * idx + 1);
}

/// Public entry for paired FFT: run 2 independent BinaryElem32 FFTs concurrently.
/// Benefits memory-latency-bound workloads by doubling outstanding memory requests.
pub fn fft_bf32_pair(
    v1: &mut [crate::binary_fields::BinaryElem32],
    v2: &mut [crate::binary_fields::BinaryElem32],
    twiddles: &[crate::binary_fields::BinaryElem32],
) {
    let n = v1.len();
    assert_eq!(n, v2.len(), "paired FFT requires equal-length inputs");
    assert!(n.is_power_of_two(), "FFT size must be a power of 2");
    fft_twiddles_bf32_pair(v1, v2, twiddles, 1);
}

/// Parallel specialized FFT for BinaryElem32.
fn fft_twiddles_bf32_parallel(
    v: &mut [crate::binary_fields::BinaryElem32],
    twiddles: &[crate::binary_fields::BinaryElem32],
    idx: usize,
    thread_depth: usize,
) {
    if v.len() == 1 {
        return;
    }
    fft_mul_bf32(v, twiddles[idx - 1]);
    let half = v.len() / 2;
    if thread_depth > 0 {
        let (u, w) = v.split_at_mut(half);
        rayon::join(
            || fft_twiddles_bf32_parallel(u, twiddles, 2 * idx, thread_depth - 1),
            || fft_twiddles_bf32_parallel(w, twiddles, 2 * idx + 1, thread_depth - 1),
        );
    } else {
        let (u, w) = v.split_at_mut(half);
        fft_twiddles_bf32(u, twiddles, 2 * idx);
        fft_twiddles_bf32(w, twiddles, 2 * idx + 1);
    }
}

/// Recursive inverse FFT using pre-computed twiddle factors
fn ifft_twiddles<T: BinaryElem>(v: &mut [T], twiddles: &[T], idx: usize) {
    if v.len() == 1 {
        return;
    }

    let half = v.len() / 2;
    let (u, w) = v.split_at_mut(half);

    ifft_twiddles(u, twiddles, 2 * idx);
    ifft_twiddles(w, twiddles, 2 * idx + 1);

    ifft_mul(v, twiddles[idx - 1]);
}

/// Parallel FFT using pre-computed twiddle factors
fn fft_twiddles_parallel<T: BinaryElem + Send + Sync>(
    v: &mut [T],
    twiddles: &[T],
    idx: usize,
    thread_depth: usize,
) {
    if v.len() == 1 {
        return;
    }

    fft_mul(v, twiddles[idx - 1]);

    let half = v.len() / 2;

    if thread_depth > 0 {
        let (u, w) = v.split_at_mut(half);

        rayon::join(
            || fft_twiddles_parallel(u, twiddles, 2 * idx, thread_depth - 1),
            || fft_twiddles_parallel(w, twiddles, 2 * idx + 1, thread_depth - 1),
        );
    } else {
        let (u, w) = v.split_at_mut(half);
        fft_twiddles(u, twiddles, 2 * idx);
        fft_twiddles(w, twiddles, 2 * idx + 1);
    }
}

/// Parallel inverse FFT
fn ifft_twiddles_parallel<T: BinaryElem + Send + Sync>(
    v: &mut [T],
    twiddles: &[T],
    idx: usize,
    thread_depth: usize,
) {
    if v.len() == 1 {
        return;
    }

    let half = v.len() / 2;

    if thread_depth > 0 {
        let (u, w) = v.split_at_mut(half);

        rayon::join(
            || ifft_twiddles_parallel(u, twiddles, 2 * idx, thread_depth - 1),
            || ifft_twiddles_parallel(w, twiddles, 2 * idx + 1, thread_depth - 1),
        );
    } else {
        let (u, w) = v.split_at_mut(half);
        ifft_twiddles(u, twiddles, 2 * idx);
        ifft_twiddles(w, twiddles, 2 * idx + 1);
    }

    ifft_mul(v, twiddles[idx - 1]);
}

/// Perform in-place FFT
pub fn fft<T: BinaryElem + Send + Sync>(v: &mut [T], twiddles: &[T], parallel: bool) {
    let n = v.len();
    assert!(n.is_power_of_two(), "FFT size must be a power of 2");

    if parallel {
        let thread_depth = (rayon::current_num_threads() as f64).log2() as usize;
        fft_twiddles_parallel(v, twiddles, 1, thread_depth);
    } else {
        fft_twiddles(v, twiddles, 1);
    }
}

/// SIMD-optimized FFT for BinaryElem32.
pub fn fft_bf32(
    v: &mut [crate::binary_fields::BinaryElem32],
    twiddles: &[crate::binary_fields::BinaryElem32],
    parallel: bool,
) {
    let n = v.len();
    assert!(n.is_power_of_two(), "FFT size must be a power of 2");

    if parallel {
        let thread_depth = (rayon::current_num_threads() as f64).log2() as usize;
        fft_twiddles_bf32_parallel(v, twiddles, 1, thread_depth);
    } else {
        fft_twiddles_bf32(v, twiddles, 1);
    }
}

/// Perform in-place inverse FFT
pub fn ifft<T: BinaryElem + Send + Sync>(v: &mut [T], twiddles: &[T], parallel: bool) {
    let n = v.len();
    assert!(n.is_power_of_two(), "FFT size must be a power of 2");

    if parallel {
        let thread_depth = (rayon::current_num_threads() as f64).log2() as usize;
        ifft_twiddles_parallel(v, twiddles, 1, thread_depth);
    } else {
        ifft_twiddles(v, twiddles, 1);
    }
}

// ============================================================================
// Basis evaluation functions
// ============================================================================

/// Evaluate s_k(v_k) for all subspaces
pub fn eval_sk_at_vks<T: BinaryElem>(n: usize) -> Vec<T> {
    assert!(n.is_power_of_two(), "n must be a power of two");
    let num_subspaces = (n as f64).log2() as usize;

    let mut sks_vks = vec![T::zero(); num_subspaces + 1];
    sks_vks[0] = T::one();

    // layer = [T(2^i) for i in 1..=num_subspaces]
    let mut layer: Vec<T> = (1..=num_subspaces)
        .map(|i| T::from_u128(1u128 << i))
        .collect();
    let mut cur_len = num_subspaces;

    for i in 0..num_subspaces {
        for j in 0..cur_len {
            let sk_at_vk = layer[j] * layer[j] + sks_vks[i] * layer[j];
            if j == 0 {
                sks_vks[i + 1] = sk_at_vk;
            } else {
                layer[j - 1] = sk_at_vk;
            }
        }
        cur_len -= 1;
    }

    sks_vks
}

/// Expand the next subspace of the basis
fn basis_next_subspace<T: BinaryElem>(basis: &mut [T], k: usize, sk_at_x: T) {
    let current_len = 1 << k;
    for i in 0..current_len {
        basis[i + current_len] = sk_at_x * basis[i];
    }
}

/// Evaluate s_k(x) for all subspaces at point x
fn evaluate_sks_at_x<T: BinaryElem>(basis_len: usize, sks_vks: &[T], x: T) -> Vec<T> {
    let num_subspaces = (basis_len as f64).log2() as usize;

    let mut sks_at_x = vec![T::zero(); num_subspaces];
    sks_at_x[0] = x;

    for i in 1..num_subspaces {
        sks_at_x[i] = next_s(sks_at_x[i - 1], sks_vks[i - 1]);
    }

    sks_at_x
}

/// Evaluate basis polynomials at point x
pub fn evaluate_basis<T: BinaryElem>(basis_len: usize, sks_vks: &[T], x: T) -> Vec<T> {
    let num_subspaces = (basis_len as f64).log2() as usize;

    let sks_at_x = evaluate_sks_at_x(basis_len, sks_vks, x);

    let mut basis = vec![T::zero(); basis_len];
    basis[0] = T::one();

    for i in 0..num_subspaces {
        basis_next_subspace(&mut basis, i, sks_at_x[i]);
    }

    basis
}

/// Evaluate scaled basis polynomials in-place
pub fn evaluate_scaled_basis_inplace<T: BinaryElem>(
    sks_at_x: &mut [T],
    basis: &mut [T],
    sks_vks: &[T],
    x: T,
    alpha: T,
) {
    let num_subspaces = (basis.len() as f64).log2() as usize;

    sks_at_x[0] = x;
    for i in 1..num_subspaces {
        sks_at_x[i] = next_s(sks_at_x[i - 1], sks_vks[i - 1]);
    }

    basis[0] = alpha;
    for i in 0..num_subspaces {
        basis_next_subspace(basis, i, sks_at_x[i]);
    }
}

/// Expand p with scaling by sk_at_vk
fn expand_ps<T: BinaryElem>(p: &mut [T], k: usize, sk_at_vk: T) {
    let current_len = 1 << k;
    for i in 0..current_len {
        p[i + current_len] = sk_at_vk * p[i];
    }
}

/// Compute pi polynomials for non-systematic encoding
pub fn compute_pis<T: BinaryElem>(pis_len: usize, sks_vks: &[T]) -> Vec<T> {
    assert_eq!(pis_len, 1 << (sks_vks.len() - 1));

    let mut pis = vec![T::zero(); pis_len];
    pis[0] = T::one();

    for i in 1..sks_vks.len() {
        expand_ps(&mut pis, i - 1, sks_vks[i - 1]);
    }

    pis
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::{BinaryElem128, BinaryElem32};
    use rand::RngExt;

    #[test]
    fn test_fft_ifft_roundtrip() {
        let mut rng = rand::rng();
        let n = 10;

        // Test with BinaryElem32
        {
            let twiddles = compute_twiddles_default::<BinaryElem32>(n);
            let v: Vec<BinaryElem32> = (0..(1 << n)).map(|_| rng.random()).collect();
            let original = v.clone();
            let mut v_fft = v;

            fft(&mut v_fft, &twiddles, false);
            assert_ne!(v_fft, original);

            ifft(&mut v_fft, &twiddles, false);
            assert_eq!(v_fft, original);
        }

        // Test with BinaryElem128
        {
            let twiddles = compute_twiddles_default::<BinaryElem128>(n);
            let v: Vec<BinaryElem128> = (0..(1 << n)).map(|_| rng.random()).collect();
            let original = v.clone();
            let mut v_fft = v;

            fft(&mut v_fft, &twiddles, false);
            assert_ne!(v_fft, original);

            ifft(&mut v_fft, &twiddles, false);
            assert_eq!(v_fft, original);
        }
    }

    #[test]
    fn test_fft_parallel_matches_serial() {
        let mut rng = rand::rng();
        let n = 10;

        let twiddles = compute_twiddles_default::<BinaryElem32>(n);
        let v: Vec<BinaryElem32> = (0..(1 << n)).map(|_| rng.random()).collect();

        let mut v_serial = v.clone();
        let mut v_parallel = v;

        fft(&mut v_serial, &twiddles, false);
        fft(&mut v_parallel, &twiddles, true);

        assert_eq!(v_serial, v_parallel);
    }

    #[test]
    fn test_sage_comparison() {
        // Reference test vectors
        let twiddles: Vec<BinaryElem128> = vec![
            BinaryElem128::from_u128(261638842414339399087820898299661203057),
            BinaryElem128::from_u128(130069497421973758441410450219780457337),
            BinaryElem128::from_u128(130069497421973758441410450219780457327),
            BinaryElem128::from_u128(321833370528025984051659201621984161951),
            BinaryElem128::from_u128(321833370528025984051659201621984161945),
            BinaryElem128::from_u128(321833370528025984051659201621984161923),
            BinaryElem128::from_u128(321833370528025984051659201621984161925),
            BinaryElem128::from_u128(12427004391475801277045897380390817389),
            BinaryElem128::from_u128(12427004391475801277045897380390817391),
            BinaryElem128::from_u128(12427004391475801277045897380390817385),
            BinaryElem128::from_u128(12427004391475801277045897380390817387),
            BinaryElem128::from_u128(12427004391475801277045897380390817381),
            BinaryElem128::from_u128(12427004391475801277045897380390817383),
            BinaryElem128::from_u128(12427004391475801277045897380390817377),
            BinaryElem128::from_u128(12427004391475801277045897380390817379),
        ];

        let mut v: Vec<BinaryElem128> = vec![
            BinaryElem128::from_u128(48843935073701397021918627474152975110),
            BinaryElem128::from_u128(257371465678647658219914792930422930533),
            BinaryElem128::from_u128(197874898248752057839214693713406247745),
            BinaryElem128::from_u128(86301329031543269357031453671330949739),
            BinaryElem128::from_u128(245592208151890074913079678553060805151),
            BinaryElem128::from_u128(191477208903117015546989222243599496680),
            BinaryElem128::from_u128(92830719409229016308089219817617750833),
            BinaryElem128::from_u128(264528954340572454088312978462893134650),
            BinaryElem128::from_u128(158998607558664949362678439274836957424),
            BinaryElem128::from_u128(187448928532932960560649099299315170550),
            BinaryElem128::from_u128(177534835847791156274472818404289166039),
            BinaryElem128::from_u128(307322189246381679156077507151623179879),
            BinaryElem128::from_u128(117208864575585467966316847685913785498),
            BinaryElem128::from_u128(332422437295611968587046799211069213610),
            BinaryElem128::from_u128(109428368893056851194159753059340120844),
            BinaryElem128::from_u128(197947890894953343492199130314470631788),
        ];

        fft(&mut v, &twiddles, false);

        let expected: Vec<BinaryElem128> = vec![
            BinaryElem128::from_u128(158767388301301679479875672416174428978),
            BinaryElem128::from_u128(314045034570696402167150862131636536652),
            BinaryElem128::from_u128(284497668870731088162348333798389710619),
            BinaryElem128::from_u128(97193893883131285058688322382264085283),
            BinaryElem128::from_u128(205661608125885827099961349024782346648),
            BinaryElem128::from_u128(319854111638988388244315927516461386689),
            BinaryElem128::from_u128(98163024092465731168779447832503918216),
            BinaryElem128::from_u128(72461851808861674126157547294435083817),
            BinaryElem128::from_u128(284672699909608556571358413615868654015),
            BinaryElem128::from_u128(310357233410493697565822377542976784819),
            BinaryElem128::from_u128(194488171086938407232562634984109949841),
            BinaryElem128::from_u128(26083141281753905375688425869148524863),
            BinaryElem128::from_u128(144700278945341024867563900932218299937),
            BinaryElem128::from_u128(303726834571845133663217501483978191357),
            BinaryElem128::from_u128(228881976351733870473775839456225427817),
            BinaryElem128::from_u128(41896060989421038344777134899638496709),
        ];

        assert_eq!(v, expected);
    }

    #[test]
    fn test_fft_bf32_matches_generic() {
        // Verify fft_bf32 produces identical results to the generic fft.
        use crate::binary_fields::BinaryElem32;
        use rand::{RngExt, SeedableRng};

        for k in 1..=10 {
            let n = 1 << k;
            let twiddles = compute_twiddles(k, BinaryElem32::zero());

            let mut rng = rand::rngs::StdRng::seed_from_u64(42 + k as u64);
            let data: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

            let mut v_generic = data.clone();
            fft(&mut v_generic, &twiddles, false);

            let mut v_simd = data.clone();
            fft_bf32(&mut v_simd, &twiddles, false);

            assert_eq!(
                v_generic, v_simd,
                "fft_bf32 differs from generic fft at k={k} (n={n})"
            );
        }
    }

    #[test]
    fn test_fft_direct_matches_generic() {
        use crate::extension_fields::Gf2p32Direct;
        use rand::{RngExt, SeedableRng};

        for k in 1..=10 {
            let n = 1 << k;
            let twiddles = compute_twiddles::<Gf2p32Direct>(k, Gf2p32Direct::zero());

            let mut rng = rand::rngs::StdRng::seed_from_u64(777 + k as u64);
            let data: Vec<Gf2p32Direct> = (0..n).map(|_| rng.random()).collect();

            let mut v_generic = data.clone();
            fft(&mut v_generic, &twiddles, false);

            let mut v_spec = data.clone();
            fft_direct(&mut v_spec, &twiddles);

            assert_eq!(
                v_generic, v_spec,
                "fft_direct differs from generic fft at k={k}"
            );
        }
    }

    #[test]
    fn test_fft_direct_pair_matches_single() {
        // Verify paired direct FFT produces the same result as two
        // independent single-row direct FFTs on the same inputs.
        use crate::extension_fields::Gf2p32Direct;
        use rand::{RngExt, SeedableRng};

        for k in 1..=12 {
            let n = 1 << k;
            let twiddles = compute_twiddles::<Gf2p32Direct>(k, Gf2p32Direct::zero());

            let mut rng = rand::rngs::StdRng::seed_from_u64(8888 + k as u64);
            let data1: Vec<Gf2p32Direct> = (0..n).map(|_| rng.random()).collect();
            let data2: Vec<Gf2p32Direct> = (0..n).map(|_| rng.random()).collect();

            // Reference: two independent fft_direct calls
            let mut ref1 = data1.clone();
            let mut ref2 = data2.clone();
            fft_direct(&mut ref1, &twiddles);
            fft_direct(&mut ref2, &twiddles);

            // Paired version
            let mut v1 = data1.clone();
            let mut v2 = data2.clone();
            fft_direct_pair(&mut v1, &mut v2, &twiddles);

            assert_eq!(v1, ref1, "fft_direct_pair v1 differs from single at k={k}");
            assert_eq!(v2, ref2, "fft_direct_pair v2 differs from single at k={k}");
        }
    }

    #[test]
    fn test_fft_bf32_pair_matches_single() {
        // Verify paired FFT produces the same result as running two single FFTs.
        use crate::binary_fields::BinaryElem32;
        use rand::{RngExt, SeedableRng};

        for k in 1..=10 {
            let n = 1 << k;
            let twiddles = compute_twiddles(k, BinaryElem32::zero());

            let mut rng = rand::rngs::StdRng::seed_from_u64(42 + k as u64);
            let data1: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
            let data2: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

            // Reference: two independent FFTs
            let mut ref1 = data1.clone();
            let mut ref2 = data2.clone();
            fft_bf32(&mut ref1, &twiddles, false);
            fft_bf32(&mut ref2, &twiddles, false);

            // Paired FFT
            let mut pair1 = data1.clone();
            let mut pair2 = data2.clone();
            fft_bf32_pair(&mut pair1, &mut pair2, &twiddles);

            assert_eq!(ref1, pair1, "paired FFT row1 differs from single at k={k}");
            assert_eq!(ref2, pair2, "paired FFT row2 differs from single at k={k}");
        }
    }
}
