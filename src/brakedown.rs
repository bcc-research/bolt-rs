//! Brakedown linear-time encoding (Algorithm 1 from ePrint 2021/1043).
//!
//! Recursive structure:
//!   1. y = x · A        (expander compression: n → αn)
//!   2. z = Enc(y)        (recursive encode: αn → αrn)
//!   3. v = z · B         (expander check: αrn → (r−1−rα)n)
//!   4. w = (x, z, v)     (codeword of length rn)
//!
//! Base case: punctured Reed-Solomon code.

use crate::binary_fields::{BinaryElem, BinaryElem32};
use crate::expander::ExpanderMatrix;
use crate::matrix::ColMajorMatrix;
use crate::reed_solomon::ReedSolomonEncoding;
use rayon::prelude::*;

/// Parameters for the Brakedown code.
#[derive(Clone, Debug)]
pub struct BrakedownParams {
    pub alpha: f64,
    pub r: f64,
    pub c: usize,
    pub d: usize,
    pub n0: usize,
}

struct BrakedownLevel {
    a: ExpanderMatrix<BinaryElem32>,
    b: ExpanderMatrix<BinaryElem32>,
    msg_len: usize,
    alpha_n: usize,
    codeword_len: usize,
    recursive_cw_len: usize,
}

pub struct BrakedownEncoder {
    levels: Vec<BrakedownLevel>,
    base_msg_len: usize,
    base_parity_len: usize,
    base_rs: Option<ReedSolomonEncoding<BinaryElem32>>,
    base_rs_msg_pow2: usize,
    use_prefetch: bool,
}

impl BrakedownEncoder {
    pub fn new(params: BrakedownParams, msg_len: usize) -> Self {
        Self::new_with_rng(params, msg_len, &mut rand::rng())
    }

    pub fn new_with_rng<R: rand::RngExt>(
        params: BrakedownParams,
        msg_len: usize,
        rng: &mut R,
    ) -> Self {
        let mut levels = Vec::new();
        let mut n = msg_len;

        while n > params.n0 {
            let alpha_n = (params.alpha * n as f64).round() as usize;
            let codeword_len = (params.r * n as f64).round() as usize;
            let recursive_cw_len = (params.r * alpha_n as f64).round() as usize;

            let check_len = codeword_len - n - recursive_cw_len;
            // Brakedown: sizes come from floating-point alpha/r, so exact divisibility
            // isn't guaranteed. Use new_by_num_constraints which doesn't require it.
            let a = ExpanderMatrix::<BinaryElem32>::new_by_num_constraints_with_rng(
                alpha_n, n, params.c, rng,
            );
            let b = ExpanderMatrix::<BinaryElem32>::new_by_num_constraints_with_rng(
                check_len,
                recursive_cw_len,
                params.d,
                rng,
            );

            levels.push(BrakedownLevel {
                a,
                b,
                msg_len: n,
                alpha_n,
                codeword_len,
                recursive_cw_len,
            });
            n = alpha_n;
        }

        let base_cw_len = (params.r * n as f64).ceil() as usize;
        let base_parity_len = base_cw_len - n;
        let (base_rs, base_rs_msg_pow2) = if base_parity_len > 0 {
            let msg_pow2 = n.next_power_of_two().max(2);
            let blk_pow2 = (msg_pow2 * 2).max((n + base_parity_len).next_power_of_two());
            (
                Some(ReedSolomonEncoding::<BinaryElem32>::new(msg_pow2, blk_pow2)),
                msg_pow2,
            )
        } else {
            (None, 0)
        };

        Self {
            levels,
            base_msg_len: n,
            base_parity_len,
            base_rs,
            base_rs_msg_pow2,
            use_prefetch: false,
        }
    }

    /// Enable L1 prefetching of upcoming source columns.
    pub fn with_prefetch(mut self, enabled: bool) -> Self {
        self.use_prefetch = enabled;
        self
    }

    pub fn codeword_len(&self) -> usize {
        if self.levels.is_empty() {
            self.base_msg_len + self.base_parity_len
        } else {
            self.levels[0].codeword_len
        }
    }

    /// Message length (top-level).
    pub fn msg_len(&self) -> usize {
        if self.levels.is_empty() {
            self.base_msg_len
        } else {
            self.levels[0].msg_len
        }
    }

    /// Rate = msg_len / codeword_len.
    pub fn rate(&self) -> f64 {
        self.msg_len() as f64 / self.codeword_len() as f64
    }

    pub fn encode(&self, mat: &mut ColMajorMatrix<BinaryElem32>) {
        self.encode_recursive(mat, 0, self.msg_len(), 0);
    }

    /// Metal GPU encode: same structure as `encode`, but each level's expander
    /// runs on the GPU via `dispatch_expander_32_offset`. Base case falls back
    /// to the CPU RS path (small enough that transfer would dominate).
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    pub fn encode_metal(&self, mat: &mut ColMajorMatrix<BinaryElem32>) {
        let ctx = crate::metal_gpu::MetalContext::get();
        let mat_buf = ctx.matrix_as_shared_buffer(mat);
        let n_rows = mat.num_rows() as u32;

        // Precompute CSR for each level (both A and B expanders).
        let levels_csr: Vec<(
            crate::metal_gpu::CsrConstraints32,
            crate::metal_gpu::CsrConstraints32,
        )> = self
            .levels
            .iter()
            .map(|lev| {
                (
                    crate::metal_gpu::CsrConstraints32::from_expander(&lev.a),
                    crate::metal_gpu::CsrConstraints32::from_expander(&lev.b),
                )
            })
            .collect();

        // Recurse: for each level, run A (src → dst), recurse, run B (src → dst).
        fn go(
            ctx: &crate::metal_gpu::MetalContext,
            mat_buf: &metal::Buffer,
            n_rows: u32,
            levels: &[BrakedownLevel],
            csr: &[(
                crate::metal_gpu::CsrConstraints32,
                crate::metal_gpu::CsrConstraints32,
            )],
            base: usize,
            msg_len: usize,
            level: usize,
            encoder: &BrakedownEncoder,
            mat: &mut ColMajorMatrix<BinaryElem32>,
        ) {
            if level >= levels.len() {
                encoder.encode_base_case(mat, base, msg_len);
                return;
            }
            let lev = &levels[level];
            // A: src_base=base (msg_len cols), dst_base=base+msg_len (alpha_n cols)
            ctx.dispatch_expander_32_offset(
                mat_buf,
                &csr[level].0,
                n_rows,
                base as u32,
                (base + msg_len) as u32,
                4,
            );
            go(
                ctx,
                mat_buf,
                n_rows,
                levels,
                csr,
                base + msg_len,
                lev.alpha_n,
                level + 1,
                encoder,
                mat,
            );
            // B: src_base=base+msg_len (recursive_cw_len cols), dst_base=base+msg_len+recursive_cw_len
            ctx.dispatch_expander_32_offset(
                mat_buf,
                &csr[level].1,
                n_rows,
                (base + msg_len) as u32,
                (base + msg_len + lev.recursive_cw_len) as u32,
                4,
            );
        }

        go(
            ctx,
            &mat_buf,
            n_rows,
            &self.levels,
            &levels_csr,
            0,
            self.msg_len(),
            0,
            self,
            mat,
        );
        // Ensure all GPU work is flushed (dispatch_expander_32_offset already waits).
    }

    /// Encode with per-level timing printed to stderr.
    pub fn encode_verbose(&self, mat: &mut ColMajorMatrix<BinaryElem32>) {
        let t = std::time::Instant::now();
        self.encode_recursive_verbose(mat, 0, self.msg_len(), 0);
        eprintln!(
            "  total: {:.3?} (msg_len={} cw_len={} rate={:.4})",
            t.elapsed(),
            self.msg_len(),
            self.codeword_len(),
            self.rate()
        );
    }

    fn encode_recursive(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        base: usize,
        msg_len: usize,
        level: usize,
    ) {
        if level >= self.levels.len() {
            self.encode_base_case(mat, base, msg_len);
            return;
        }
        let lev = &self.levels[level];
        debug_assert_eq!(lev.msg_len, msg_len);
        expander_encode_offset_fast(&lev.a, mat, base, base + msg_len, self.use_prefetch);
        self.encode_recursive(mat, base + msg_len, lev.alpha_n, level + 1);
        expander_encode_offset_fast(
            &lev.b,
            mat,
            base + msg_len,
            base + msg_len + lev.recursive_cw_len,
            self.use_prefetch,
        );
    }

    fn encode_recursive_verbose(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        base: usize,
        msg_len: usize,
        level: usize,
    ) {
        if level >= self.levels.len() {
            let t = std::time::Instant::now();
            self.encode_base_case(mat, base, msg_len);
            eprintln!(
                "  level {} (base RS): msg_len={} parity_len={} {:.3?}",
                level,
                msg_len,
                self.base_parity_len,
                t.elapsed()
            );
            return;
        }
        let lev = &self.levels[level];
        debug_assert_eq!(lev.msg_len, msg_len);

        let t = std::time::Instant::now();
        expander_encode_offset_fast(&lev.a, mat, base, base + msg_len, self.use_prefetch);
        let t_a = t.elapsed();

        self.encode_recursive_verbose(mat, base + msg_len, lev.alpha_n, level + 1);

        let t = std::time::Instant::now();
        expander_encode_offset_fast(
            &lev.b,
            mat,
            base + msg_len,
            base + msg_len + lev.recursive_cw_len,
            self.use_prefetch,
        );
        let t_b = t.elapsed();

        eprintln!(
            "  level {}: msg_len={} A({}->{}, nnz~{})={:.3?} B({}->{}, nnz~{})={:.3?}",
            level,
            msg_len,
            msg_len,
            lev.alpha_n,
            lev.a.constraints.iter().map(|c| c.len()).sum::<usize>()
                / lev.a.constraints.len().max(1),
            t_a,
            lev.recursive_cw_len,
            lev.codeword_len - msg_len - lev.recursive_cw_len,
            lev.b.constraints.iter().map(|c| c.len()).sum::<usize>()
                / lev.b.constraints.len().max(1),
            t_b,
        );
    }

    fn encode_base_case(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        base: usize,
        msg_len: usize,
    ) {
        let rs = match &self.base_rs {
            Some(rs) => rs,
            None => return,
        };
        let parity_needed = self.base_parity_len;
        let msg_pow2 = self.base_rs_msg_pow2;
        let blk_pow2 = rs.block_length();
        let nrows = mat.num_rows();
        let mat_base = mat.as_mut_slice().as_mut_ptr() as usize;

        (0..nrows).into_par_iter().for_each(|row| {
            let p = mat_base as *mut BinaryElem32;
            let mut buf = vec![BinaryElem32::zero(); blk_pow2];
            for c in 0..msg_len {
                buf[c] = unsafe { *p.add((base + c) * nrows + row) };
            }
            rs.encode_in_place(&mut buf, false);
            for c in 0..parity_needed {
                unsafe {
                    *p.add((base + msg_len + c) * nrows + row) = buf[msg_pow2 + c];
                }
            }
        });
    }
}

// ── Optimized 32-bit expander multiply ──────────────────────────────────────
//
// Key optimizations vs the naive version:
// 1. Deferred CLMUL: accumulate 32×32 → u64 products, reduce once at end
// 2. Rayon parallelism: one task per constraint, no synchronization
// 3. Thread-local accumulator reuse: zero instead of re-allocate
// 4. Fused reduction: reduce in L1-sized blocks instead of separate pass
// 5. Base-pointer folding: pre-compute src/dst base offsets
// 6. Optional L1 prefetching of upcoming source columns

/// L1-block size for fused accumulate + reduce.
/// 2 × BLOCK_ROWS × 8 bytes (acc) + BLOCK_ROWS × 4 bytes (src) ≈ 20 KB fits in L1.
const BLOCK_ROWS: usize = 1024;

fn expander_encode_offset_fast(
    expander: &ExpanderMatrix<BinaryElem32>,
    mat: &mut ColMajorMatrix<BinaryElem32>,
    src_base: usize,
    dst_base: usize,
    use_prefetch: bool,
) {
    let nrows = mat.num_rows();
    let mat_ptr = mat.as_mut_slice().as_mut_ptr() as *mut u32 as usize;
    let src_byte_base = mat_ptr + src_base * nrows * 4;
    let dst_byte_base = mat_ptr + dst_base * nrows * 4;
    let col_stride = nrows * 4;

    // Compute prefetch config from runtime cache info.
    let pf = if use_prefetch {
        let cache = crate::cache_info::CacheInfo::get();
        // overhead: accumulator (nrows.min(BLOCK_ROWS) × 8 bytes)
        let overhead = nrows.min(BLOCK_ROWS) * 8;
        Some(cache.prefetch_config(col_stride, overhead))
    } else {
        None
    };

    let num_constraints = expander.constraints.len();
    let constraints = &expander.constraints;

    constraints
        .par_iter()
        .enumerate()
        .for_each(|(ci, constraint)| {
            let dst_ptr = (dst_byte_base + ci * col_stride) as *mut u32;

            if nrows <= BLOCK_ROWS {
                let mut acc = vec![0u64; nrows];

                if let Some(ref pf) = pf {
                    let next = if ci + 1 < num_constraints {
                        Some(constraints[ci + 1].as_slice())
                    } else {
                        None
                    };
                    accumulate_with_prefetch(
                        &mut acc,
                        constraint,
                        src_byte_base,
                        col_stride,
                        nrows,
                        next,
                        pf,
                    );
                } else {
                    for &(pos, coeff) in constraint.iter() {
                        let src_ptr = (src_byte_base + pos * col_stride) as *const u32;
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
                    reduce_acc_to_column(unsafe { dst_ptr.add(row_off) }, acc.as_ptr(), BLOCK_ROWS);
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

/// Accumulate with L1 + L2 prefetching (matches expander/optimized.rs pattern).
///
/// - L1: sliding window of upcoming source columns for the current constraint.
/// - L2: pipeline the NEXT constraint's columns from DRAM → L2, so when we
///   start the next constraint, data only needs L2 → L1 (~10ns) not DRAM → L1 (~100ns).
fn accumulate_with_prefetch(
    acc: &mut [u64],
    constraint: &[(usize, BinaryElem32)],
    src_byte_base: usize,
    col_stride: usize,
    nrows: usize,
    next_constraint: Option<&[(usize, BinaryElem32)]>,
    pf: &crate::cache_info::PrefetchConfig,
) {
    let d = constraint.len();

    // L1 prolog: warm up the first few source columns.
    let ramp = d.min(pf.l1_depth);
    for k in 0..ramp {
        let ptr = (src_byte_base + constraint[k].0 * col_stride) as *const u8;
        prefetch_column_l1(ptr, col_stride);
    }

    for (entry_idx, &(pos, coeff)) in constraint.iter().enumerate() {
        // L1 sliding window: prefetch upcoming column for THIS constraint.
        if entry_idx + pf.l1_depth < d {
            let ahead = constraint[entry_idx + pf.l1_depth].0;
            let ptr = (src_byte_base + ahead * col_stride) as *const u8;
            prefetch_column_l1(ptr, col_stride);
        }

        // L2 cross-constraint: prefetch the NEXT constraint's columns into L2.
        // When we finish this constraint and start the next, the data is already
        // in L2 and just needs L2→L1 promotion (~10ns vs ~100ns from DRAM).
        if let Some(next) = next_constraint {
            if pf.l2_depth > 0 && entry_idx < pf.l2_depth && entry_idx < next.len() {
                let next_col = next[entry_idx].0;
                let ptr = (src_byte_base + next_col * col_stride) as *const u8;
                prefetch_column_l2(ptr, col_stride);
            }
        }

        let src_ptr = (src_byte_base + pos * col_stride) as *const u32;
        clmul_accumulate_32(acc.as_mut_ptr(), src_ptr, coeff.to_u128() as u32, nrows);
    }
}

// ── Prefetch helpers (matching expander/optimized.rs) ────────────────────────

#[cfg(target_arch = "aarch64")]
const CACHE_LINE_SIZE: usize = 128;
#[cfg(not(target_arch = "aarch64"))]
const CACHE_LINE_SIZE: usize = 64;

#[inline(always)]
fn prefetch_column_l1(ptr: *const u8, byte_stride: usize) {
    let mut off = 0;
    while off < byte_stride {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch(
                ptr.add(off) as *const i8,
                std::arch::x86_64::_MM_HINT_T0,
            );
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) ptr.add(off), options(nostack, preserves_flags));
        }
        off += CACHE_LINE_SIZE;
    }
}

#[inline(always)]
fn prefetch_column_l2(ptr: *const u8, byte_stride: usize) {
    let mut off = 0;
    while off < byte_stride {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_prefetch(
                ptr.add(off) as *const i8,
                std::arch::x86_64::_MM_HINT_T1,
            );
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl2keep, [{ptr}]", ptr = in(reg) ptr.add(off), options(nostack, preserves_flags));
        }
        off += CACHE_LINE_SIZE;
    }
}

// ── CLMUL and reduction ─────────────────────────────────────────────────────

use crate::expander::optimized_32::{clmul_accumulate_32, reduce_acc_to_column};

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn test_brakedown_encode_runs() {
        let params = BrakedownParams {
            alpha: 0.2,
            r: 2.0,
            c: 8,
            d: 8,
            n0: 32,
        };
        let msg_len = 256;
        let nrows = 4;
        let encoder = BrakedownEncoder::new(params, msg_len);
        let cw_len = encoder.codeword_len();
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
        let mut rng = rand::rng();
        for col in 0..msg_len {
            for v in mat.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }
        encoder.encode(&mut mat);
        assert!((0..msg_len).any(|c| mat.get(0, c).to_u128() != 0));
        assert!((msg_len..cw_len).any(|c| mat.get(0, c).to_u128() != 0));
    }

    #[test]
    fn test_brakedown_deterministic() {
        let params = BrakedownParams {
            alpha: 0.2,
            r: 2.0,
            c: 8,
            d: 8,
            n0: 32,
        };
        let msg_len = 128;
        let nrows = 2;
        let encode_with_seed = |seed: u64| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let encoder = BrakedownEncoder::new_with_rng(params.clone(), msg_len, &mut rng);
            let cw_len = encoder.codeword_len();
            let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
            for col in 0..msg_len {
                for v in mat.column_mut(col).iter_mut() {
                    *v = rng.random();
                }
            }
            encoder.encode(&mut mat);
            mat.as_slice().to_vec()
        };
        assert_eq!(encode_with_seed(42), encode_with_seed(42));
        assert_ne!(encode_with_seed(42), encode_with_seed(99));
    }

    #[test]
    fn test_brakedown_prefetch_matches() {
        let params = BrakedownParams {
            alpha: 0.2,
            r: 2.0,
            c: 8,
            d: 8,
            n0: 32,
        };
        let msg_len = 256;
        let nrows = 128;

        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let encoder_no_pf = BrakedownEncoder::new_with_rng(params.clone(), msg_len, &mut rng);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let encoder_pf =
            BrakedownEncoder::new_with_rng(params.clone(), msg_len, &mut rng).with_prefetch(true);

        let cw_len = encoder_no_pf.codeword_len();
        let mut mat_no_pf = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
        let mut mat_pf = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
        let mut rng = rand::rngs::StdRng::seed_from_u64(123);
        for col in 0..msg_len {
            for r in 0..nrows {
                let v: BinaryElem32 = rng.random();
                mat_no_pf.set(r, col, v);
                mat_pf.set(r, col, v);
            }
        }

        encoder_no_pf.encode(&mut mat_no_pf);
        encoder_pf.encode(&mut mat_pf);
        assert_eq!(
            mat_no_pf.as_slice(),
            mat_pf.as_slice(),
            "prefetch must not change result"
        );
    }

    #[test]
    fn test_expander_offset_matches_naive() {
        let msg_len = 64;
        let num_constraints = 16;
        let degree = 4;
        let nrows = 32;

        let mut rng = rand::rngs::StdRng::seed_from_u64(123);
        let expander = ExpanderMatrix::<BinaryElem32>::new_by_num_constraints_with_rng(
            num_constraints,
            msg_len,
            degree,
            &mut rng,
        );
        let total_cols = msg_len + num_constraints;
        let mut mat_fast = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);
        let mut mat_naive = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);

        let mut rng2 = rand::rngs::StdRng::seed_from_u64(456);
        for col in 0..msg_len {
            for r in 0..nrows {
                let v: BinaryElem32 = rng2.random();
                mat_fast.set(r, col, v);
                mat_naive.set(r, col, v);
            }
        }

        expander_encode_offset_fast(&expander, &mut mat_fast, 0, msg_len, false);

        // Naive reference.
        let base = mat_naive.as_mut_slice().as_mut_ptr() as usize;
        for (i, constraint) in expander.constraints.iter().enumerate() {
            let out_col = msg_len + i;
            let p = base as *mut BinaryElem32;
            for r in 0..nrows {
                unsafe {
                    *p.add(out_col * nrows + r) = BinaryElem32::zero();
                }
            }
            for &(pos, coeff) in constraint.iter() {
                for r in 0..nrows {
                    unsafe {
                        let src_val = *p.add(pos * nrows + r);
                        let dst = p.add(out_col * nrows + r);
                        *dst = *dst + src_val * coeff;
                    }
                }
            }
        }
        assert_eq!(mat_fast.as_slice(), mat_naive.as_slice());
    }

    /// Verify Metal Brakedown encode matches CPU Brakedown encode.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_brakedown_matches_cpu() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        // Small-ish params so the test runs quickly but still exercises multiple levels.
        let params = BrakedownParams {
            alpha: 0.238,
            r: 1.0 / 0.581,
            c: 13,
            d: 14,
            n0: 64,
        };
        let msg_len = 1 << 16;
        let mut rng = StdRng::seed_from_u64(4242);
        let encoder = BrakedownEncoder::new_with_rng(params, msg_len, &mut rng);

        let nrows = 64usize;
        let cw_len = encoder.codeword_len();
        let mut mat_ref = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
        for col in 0..msg_len {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        let mut mat_cpu = mat_ref.clone();
        encoder.encode(&mut mat_cpu);

        let mut mat_metal = mat_ref.clone();
        encoder.encode_metal(&mut mat_metal);

        assert_eq!(
            mat_cpu.as_slice(),
            mat_metal.as_slice(),
            "Metal Brakedown output differs from CPU"
        );
    }
}
