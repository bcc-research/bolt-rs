//! Expander matrix codes
//!
//! This module implements random expander codes used in sketch codes.
//! An expander code is defined by a sparse bipartite graph.

pub mod naive;
pub mod optimized;
pub mod optimized_32;
pub mod optimized_ext;

use crate::binary_fields::BinaryElem;
use rand::distr::{Distribution, StandardUniform};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// An expander matrix represented in sparse format
pub struct ExpanderMatrix<T: BinaryElem> {
    /// Message length (number of input symbols)
    pub msg_len: usize,
    /// Constraints: for each parity check, a list of (position, coefficient)
    pub constraints: Vec<Vec<(usize, T)>>,
    /// Left degree c (number of constraints each input participates in)
    c: usize,
}

// Constructors that require Distribution<T> bound
impl<T: BinaryElem> ExpanderMatrix<T>
where
    StandardUniform: Distribution<T>,
{
    /// Create a new biregular expander matrix.
    ///
    /// # Arguments
    /// * `msg_len` - Number of input symbols
    /// * `c` - Left degree (each input connects to c constraints)
    /// * `d` - Right degree (each constraint has d entries)
    ///
    /// Number of constraints = msg_len * c / d.
    pub fn new(msg_len: usize, c: usize, d: usize) -> Self {
        let mut rng = StdRng::from_rng(&mut rand::rng());
        Self::new_with_rng(msg_len, c, d, &mut rng)
    }

    /// Create a new expander matrix with a seeded RNG
    pub fn new_with_seed(msg_len: usize, c: usize, d: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        Self::new_with_rng(msg_len, c, d, &mut rng)
    }

    /// Create a new expander matrix with a specific RNG.
    ///
    /// Uses the biregular construction from Capalbo et al. (arXiv:1010.2030):
    /// 1. Repeat each of the `msg_len` input symbols `c` times (left degree = c)
    /// 2. Apply a random permutation to the `msg_len * c` edges
    /// 3. Multiply each edge by a random nonzero scalar
    /// 4. Partition into groups of exactly `d` edges (right degree = d)
    ///
    /// This gives a biregular graph: every input has exactly `c` edges,
    /// every constraint has exactly `d` edges. num_constraints = msg_len * c / d.
    pub fn new_with_rng<R: RngExt>(msg_len: usize, c: usize, d: usize, rng: &mut R) -> Self {
        use rand::seq::SliceRandom;

        let total_edges = msg_len * c;
        let num_constraints = total_edges / d;
        assert_eq!(
            total_edges,
            d * num_constraints,
            "msg_len * c must be divisible by d (got {}*{} = {}, d = {})",
            msg_len,
            c,
            total_edges,
            d
        );

        // Step 1: repeat each input index c times.
        let mut edges: Vec<usize> = Vec::with_capacity(total_edges);
        for i in 0..msg_len {
            for _ in 0..c {
                edges.push(i);
            }
        }

        // Step 2: random permutation.
        edges.shuffle(rng);

        // Steps 3 & 4: assign random nonzero scalars and partition into constraints.
        let mut constraints: Vec<Vec<(usize, T)>> = Vec::with_capacity(num_constraints);
        for chunk in edges.chunks(d) {
            let mut constraint: Vec<(usize, T)> = chunk
                .iter()
                .map(|&pos| {
                    let mut val: T = rng.random();
                    // Ensure nonzero coefficient
                    while val.to_u128() == 0 {
                        val = rng.random();
                    }
                    (pos, val)
                })
                .collect();
            // Sort by position for cache efficiency
            constraint.sort_by_key(|&(pos, _)| pos);
            constraints.push(constraint);
        }

        Self {
            msg_len,
            constraints,
            c,
        }
    }

    /// Create an expander by specifying num_constraints directly (non-biregular).
    ///
    /// Each input connects to `c` random constraints. Right degree varies
    /// (averages `msg_len * c / num_constraints` but not exact).
    /// Use this when exact divisibility isn't guaranteed (e.g., Brakedown
    /// with floating-point-derived sizes).
    pub fn new_by_num_constraints_with_rng<R: RngExt>(
        num_constraints: usize,
        msg_len: usize,
        c: usize,
        rng: &mut R,
    ) -> Self {
        use rand::seq::SliceRandom;

        let total_edges = msg_len * c;
        let mut edges: Vec<usize> = Vec::with_capacity(total_edges);
        for i in 0..msg_len {
            for _ in 0..c {
                edges.push(i);
            }
        }
        edges.shuffle(rng);

        // Distribute edges round-robin into num_constraints buckets.
        let mut constraints: Vec<Vec<(usize, T)>> =
            (0..num_constraints).map(|_| Vec::new()).collect();
        for (idx, &pos) in edges.iter().enumerate() {
            let mut val: T = rng.random();
            while val.to_u128() == 0 {
                val = rng.random();
            }
            constraints[idx % num_constraints].push((pos, val));
        }

        for constraint in &mut constraints {
            constraint.sort_by_key(|&(pos, _)| pos);
        }

        Self {
            msg_len,
            constraints,
            c,
        }
    }
}

impl<T: BinaryElem> ExpanderMatrix<T> {
    /// Number of constraints
    pub fn num_constraints(&self) -> usize {
        self.constraints.len()
    }

    /// Average number of non-zeros per constraint row (row sparsity).
    pub fn avg_row_weight(&self) -> f64 {
        let total: usize = self.constraints.iter().map(|c| c.len()).sum();
        total as f64 / self.constraints.len() as f64
    }

    /// Average number of constraints each message column participates in (column sparsity).
    ///
    /// Counts occurrences of each column index across all constraints and averages.
    pub fn avg_col_weight(&self) -> f64 {
        let mut col_counts = vec![0usize; self.msg_len];
        for constraint in &self.constraints {
            for &(idx, _) in constraint {
                col_counts[idx] += 1;
            }
        }
        let total: usize = col_counts.iter().sum();
        total as f64 / self.msg_len as f64
    }

    /// Left degree c (number of constraints each input participates in).
    pub fn left_degree(&self) -> usize {
        self.c
    }

    /// Right degree d (number of entries per constraint).
    pub fn right_degree(&self) -> usize {
        if self.constraints.is_empty() {
            0
        } else {
            self.constraints[0].len()
        }
    }

    /// Create a new expander with coefficients mapped through `f`,
    /// preserving the graph structure.
    pub fn map_coeffs<C2: BinaryElem>(&self, f: impl Fn(T) -> C2) -> ExpanderMatrix<C2> {
        ExpanderMatrix {
            msg_len: self.msg_len,
            constraints: self
                .constraints
                .iter()
                .map(|c| c.iter().map(|&(idx, coeff)| (idx, f(coeff))).collect())
                .collect(),
            c: self.c,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;

    #[test]
    fn test_expander_basic() {
        let msg_len = 1024;
        let num_constraints = 128;
        let d = 8;

        let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
            msg_len,
            d,
            d * (msg_len / num_constraints),
            42,
        );

        assert_eq!(expander.msg_len, msg_len);
        assert_eq!(expander.num_constraints(), num_constraints);

        let expected_avg = (msg_len * d) as f64 / num_constraints as f64;
        let actual_avg = expander.avg_row_weight();
        assert!((actual_avg - expected_avg).abs() < expected_avg * 0.2);
    }

    #[test]
    fn test_expander_deterministic() {
        let msg_len = 64;
        let num_constraints = 16;
        let d = 4;
        let seed = 12345;

        let expander1 = ExpanderMatrix::<BinaryElem32>::new_with_seed(
            msg_len,
            d,
            d * (msg_len / num_constraints),
            seed,
        );
        let expander2 = ExpanderMatrix::<BinaryElem32>::new_with_seed(
            msg_len,
            d,
            d * (msg_len / num_constraints),
            seed,
        );

        assert_eq!(expander1.constraints.len(), expander2.constraints.len());
        for (c1, c2) in expander1
            .constraints
            .iter()
            .zip(expander2.constraints.iter())
        {
            assert_eq!(c1.len(), c2.len());
        }
    }

    /// Hash parity columns for fast comparison across encode methods.
    fn hash_parity_columns(
        mat: &crate::matrix::ColMajorMatrix<crate::binary_fields::BinaryElem32>,
        msg_len: usize,
        num_constraints: usize,
        n: usize,
    ) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        for ci in 0..num_constraints {
            for row in 0..n {
                mat.get(row, msg_len + ci).0 .0.hash(&mut hasher);
            }
        }
        hasher.finish()
    }

    /// E2E pipeline test: naive inner product + RS must match optimized 8-bit + RS.
    #[test]
    fn test_naive_vs_opt_e2e_ip8() {
        use crate::binary_fields::{BinaryElem32, BinaryElem8};
        use crate::reed_solomon::ReedSolomonEncoding;
        use crate::sketch_code::{
            encode_poly_matrix_rs_with_params, poly_to_col_major_mat_transposed,
        };
        use rand::RngExt;

        let m = 1024;
        let n = 16;
        let compression = 8;
        let degree = 8;
        let syndrome_len = m / compression;

        let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(
            m,
            degree,
            degree * (m / syndrome_len),
            42,
        );
        let rs = ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, syndrome_len * 2);

        let mut rng = StdRng::seed_from_u64(99);
        let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();

        // Naive path
        let mut mat_naive = poly_to_col_major_mat_transposed(&poly, m, n, compression);
        expander.encode_matrix_inner_product_naive::<BinaryElem32>(&mut mat_naive);
        encode_poly_matrix_rs_with_params(
            &mut mat_naive,
            expander.msg_len,
            expander.num_constraints(),
            &rs,
        );

        // Optimized path
        let mut mat_opt = poly_to_col_major_mat_transposed(&poly, m, n, compression);
        expander.encode_matrix_inner_product_deferred_opt_8(&mut mat_opt);
        encode_poly_matrix_rs_with_params(
            &mut mat_opt,
            expander.msg_len,
            expander.num_constraints(),
            &rs,
        );

        assert_eq!(
            mat_naive.as_slice(),
            mat_opt.as_slice(),
            "Naive vs optimized IP8 e2e mismatch"
        );
    }

    /// Unified correctness test: 8-bit encode methods must produce identical output.
    #[test]
    fn test_encode_8bit_all_methods() {
        use crate::binary_fields::{BinaryElem32, BinaryElem8};
        use rand::RngExt;

        let msg_len = 1024usize;
        let num_constraints = 128usize;
        let d = 8usize;
        let n = 128usize;
        let seed = 42u64;

        let base = ExpanderMatrix::<BinaryElem32>::new_with_seed(
            msg_len,
            d,
            d * (msg_len / num_constraints),
            seed,
        );
        let expander = base.map_coeffs(|c| BinaryElem8::from_u128(c.to_u128()));

        let mut rng = StdRng::seed_from_u64(seed + 1000);
        let mut mat_ref =
            crate::matrix::ColMajorMatrix::<BinaryElem32>::zeros(n, msg_len + num_constraints);
        for col in 0..msg_len {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        // Reference: naive inner product (no unsafe, no SIMD, no parallelism)
        expander.encode_matrix_inner_product_naive::<BinaryElem32>(&mut mat_ref);
        let ref_hash = hash_parity_columns(&mat_ref, msg_len, num_constraints, n);
        assert_ne!(
            ref_hash, 0,
            "Reference encoding output should be non-trivial"
        );

        let parity_start = msg_len * n;
        let parity_len = num_constraints * n;

        let verify = |name: &str, f: &dyn Fn(&mut crate::matrix::ColMajorMatrix<BinaryElem32>)| {
            let mut mat = mat_ref.clone();
            mat.as_mut_slice()[parity_start..parity_start + parity_len].fill(BinaryElem32::zero());
            f(&mut mat);
            let h = hash_parity_columns(&mat, msg_len, num_constraints, n);
            assert_eq!(
                h, ref_hash,
                "{} encoding output hash mismatch: got 0x{:016x} expected 0x{:016x}",
                name, h, ref_hash
            );
        };

        verify("deferred_opt_8", &|m| {
            expander.encode_matrix_inner_product_deferred_opt_8(m)
        });

        #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
        {
            let nibble_lut = crate::metal_gpu::build_nibble_lut_8();
            let csr = crate::metal_gpu::CsrConstraints8::from_expander(&expander);
            let ctx = crate::metal_gpu::MetalContext::get();
            let ws = ctx.prepare_workspace_8(&csr, &nibble_lut, n as u32, num_constraints, 4);

            verify("metal_ip_8", &|m| {
                expander.encode_matrix_inner_product_metal_8(m, &ws, 4)
            });
        }
    }

    /// Verify 32-bit and XOR Metal expander kernels match CPU reference.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_32_and_xor_match_cpu() {
        use crate::binary_fields::BinaryElem32;
        use rand::RngExt;

        let msg_len = 1024usize;
        let d = 8usize;
        let num_constraints = msg_len / d;
        let n = 128usize;
        let seed = 42u64;

        let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
            msg_len,
            d,
            msg_len * d / num_constraints,
            seed,
        );
        let mut rng = StdRng::seed_from_u64(seed + 1000);
        let mut mat_ref =
            crate::matrix::ColMajorMatrix::<BinaryElem32>::zeros(n, msg_len + num_constraints);
        for col in 0..msg_len {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        // CPU reference: deferred 32-bit
        let mut mat_cpu = mat_ref.clone();
        expander.encode_matrix_inner_product_deferred_32(&mut mat_cpu);

        // Metal 32-bit
        let csr = crate::metal_gpu::CsrConstraints32::from_expander(&expander);
        let ctx = crate::metal_gpu::MetalContext::get();
        let ws = ctx.prepare_workspace_32(&csr, n as u32, num_constraints, 4);
        let mut mat_metal = mat_ref.clone();
        expander.encode_matrix_inner_product_metal_32(&mut mat_metal, &ws, 4);

        assert_eq!(
            mat_cpu.as_slice(),
            mat_metal.as_slice(),
            "Metal 32-bit expander output differs from CPU"
        );

        // XOR path: use all-ones expander
        let expander_xor = expander.map_coeffs(|_| BinaryElem32::from_u128(1));
        let mut mat_xor_cpu = mat_ref.clone();
        expander_xor.encode_matrix_xor_only(&mut mat_xor_cpu);

        let csr_xor = crate::metal_gpu::CsrConstraints32::from_expander(&expander_xor);
        let ws_xor = ctx.prepare_workspace_xor(&csr_xor, n as u32, num_constraints, 4);
        let mut mat_xor_metal = mat_ref.clone();
        expander_xor.encode_matrix_inner_product_metal_xor(&mut mat_xor_metal, &ws_xor, 4);

        assert_eq!(
            mat_xor_cpu.as_slice(),
            mat_xor_metal.as_slice(),
            "Metal XOR expander output differs from CPU"
        );
    }

    /// Verify Metal Conway 8-bit expander kernel matches CPU reference.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_conway_8_matches_cpu() {
        use crate::extension_fields::{ConwayGf8, Gf2p32Direct};
        use rand::RngExt;

        let msg_len = 1024usize;
        let d = 8usize;
        let num_constraints = msg_len / d;
        let n = 128usize;
        let seed = 42u64;

        let expander = ExpanderMatrix::<ConwayGf8>::new_with_seed(
            msg_len,
            d,
            msg_len * d / num_constraints,
            seed,
        );
        let mut rng = StdRng::seed_from_u64(seed + 1000);
        let mut mat_ref =
            crate::matrix::ColMajorMatrix::<Gf2p32Direct>::zeros(n, msg_len + num_constraints);
        for col in 0..msg_len {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        // CPU reference
        let mut mat_cpu = mat_ref.clone();
        expander.encode_matrix_conway(&mut mat_cpu);

        // Metal Conway 8-bit
        let csr = crate::metal_gpu::CsrConstraintsConway8::from_expander(&expander);
        let ctx = crate::metal_gpu::MetalContext::get();
        let ws = ctx.prepare_workspace_conway_8(&csr, n as u32, num_constraints, 4);
        let mut mat_metal = mat_ref.clone();
        expander.encode_matrix_inner_product_metal_conway_8(&mut mat_metal, &ws, 4);

        assert_eq!(
            mat_cpu.as_slice(),
            mat_metal.as_slice(),
            "Metal Conway 8-bit expander output differs from CPU"
        );
    }

    /// Verify Metal FFT-based RS encode matches CPU FFT encode.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_fft_rs_matches_cpu() {
        use crate::binary_fields::BinaryElem32;
        use crate::reed_solomon::ReedSolomonEncoding;
        use rand::RngExt;

        let msg_len = 1024usize;
        let num_constraints = 128usize;
        let rs_block_len = num_constraints * 2;
        let n_rows = 128usize;
        let total_cols = msg_len + rs_block_len;

        let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
        let mut mat_ref = crate::matrix::ColMajorMatrix::<BinaryElem32>::zeros(n_rows, total_cols);
        let mut rng = StdRng::seed_from_u64(7777);
        // Fill parity columns with random data (simulating expander output)
        for col in msg_len..(msg_len + num_constraints) {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        // CPU reference: run full-row RS via encode_non_systematic
        let mut mat_cpu = mat_ref.clone();
        {
            let n = n_rows;
            let ptr = mat_cpu.as_mut_slice().as_mut_ptr();
            for row in 0..n_rows {
                let mut buf = vec![BinaryElem32::zero(); rs_block_len];
                for col in 0..num_constraints {
                    unsafe {
                        buf[col] = *ptr.add(row + (msg_len + col) * n);
                    }
                }
                rs.encode_non_systematic(&mut buf);
                for col in 0..rs_block_len {
                    unsafe {
                        *ptr.add(row + (msg_len + col) * n) = buf[col];
                    }
                }
            }
        }

        // Metal FFT
        let ctx = crate::metal_gpu::MetalContext::get();
        let mut mat_metal = mat_ref.clone();
        ctx.fft_rs_encode_matrix(
            &mut mat_metal,
            rs.twiddles(),
            rs.pis(),
            msg_len,
            num_constraints,
            rs_block_len,
        );

        assert_eq!(
            mat_cpu.as_slice(),
            mat_metal.as_slice(),
            "Metal FFT RS output differs from CPU"
        );
    }

    /// Verify full encode+merkle produces identical roots across three paths:
    ///   1. CPU encode + CPU merkle (ground truth)
    ///   2. Metal encode + CPU merkle on main thread (sequential)
    ///   3. Metal encode + CPU merkle on worker thread (pipelined handoff)
    ///
    /// Catches:
    /// - Metal encode correctness (vs CPU reference)
    /// - GPU not finished when CPU reads (missing wait_until_completed)
    /// - Data corruption in mpsc channel hand-off
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_pipelined_root_matches_sequential() {
        use crate::binary_fields::BinaryElem32;
        use crate::matrix::ColMajorMatrix;
        use crate::reed_solomon::ReedSolomonEncoding;
        use crate::sketch_code::encode_poly_matrix_merkle;
        use rand::RngExt;
        use std::sync::mpsc;

        let msg_len = 1024usize;
        let num_constraints = 128usize;
        let rs_block_len = num_constraints * 2;
        let n_rows = 128usize;
        let total_cols = msg_len + rs_block_len;

        let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

        // Random parity columns (simulating expander output).
        let mut mat_ref = ColMajorMatrix::<BinaryElem32>::zeros(n_rows, total_cols);
        let mut rng = StdRng::seed_from_u64(31415);
        for col in msg_len..(msg_len + num_constraints) {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        // Path 1: CPU reference. Gather → CPU RS → scatter, then CPU merkle.
        let mut mat_cpu = mat_ref.clone();
        {
            let n = n_rows;
            let ptr = mat_cpu.as_mut_slice().as_mut_ptr();
            for row in 0..n_rows {
                let mut buf = vec![BinaryElem32::zero(); rs_block_len];
                for col in 0..num_constraints {
                    unsafe {
                        buf[col] = *ptr.add(row + (msg_len + col) * n);
                    }
                }
                rs.encode_non_systematic(&mut buf);
                for col in 0..rs_block_len {
                    unsafe {
                        *ptr.add(row + (msg_len + col) * n) = buf[col];
                    }
                }
            }
        }
        let tree_cpu = encode_poly_matrix_merkle::<BinaryElem32>(&mat_cpu);
        let root_cpu = tree_cpu.root().expect("cpu tree has root");

        let ctx = crate::metal_gpu::MetalContext::get();

        // Path 2: Metal encode + main-thread merkle.
        let mut mat_seq = mat_ref.clone();
        ctx.fft_rs_encode_matrix(
            &mut mat_seq,
            rs.twiddles(),
            rs.pis(),
            msg_len,
            num_constraints,
            rs_block_len,
        );
        let tree_seq = encode_poly_matrix_merkle::<BinaryElem32>(&mat_seq);
        let root_seq = tree_seq.root().expect("sequential tree has root");

        // Path 3: Metal encode + worker-thread merkle (pipelined handoff).
        let mut mat_pipe = mat_ref.clone();
        ctx.fft_rs_encode_matrix(
            &mut mat_pipe,
            rs.twiddles(),
            rs.pis(),
            msg_len,
            num_constraints,
            rs_block_len,
        );

        let (tx, rx) = mpsc::channel::<ColMajorMatrix<BinaryElem32>>();
        let worker = std::thread::spawn(move || {
            let mat = rx.recv().unwrap();
            let tree = encode_poly_matrix_merkle::<BinaryElem32>(&mat);
            tree.root().expect("pipelined tree has root")
        });
        tx.send(mat_pipe).unwrap();
        drop(tx);
        let root_pipe = worker.join().unwrap();

        assert_eq!(
            root_cpu.root, root_seq.root,
            "Metal sequential root differs from CPU reference"
        );
        assert_eq!(
            root_seq.root, root_pipe.root,
            "Metal pipelined root differs from Metal sequential"
        );
    }

    /// Verify Metal iso kernel matches CPU Gf2MatLut::apply.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_iso_matches_cpu() {
        use crate::extension_fields::get_isomorphism;
        use rand::RngExt;

        let len = 4096usize;
        let mut rng = StdRng::seed_from_u64(12345);
        let input: Vec<u32> = (0..len).map(|_| rng.random()).collect();
        let iso = get_isomorphism();

        let mut cpu = input.clone();
        iso.inv_lut.apply_slice(&mut cpu);

        let ctx = crate::metal_gpu::MetalContext::get();
        let mut metal = input.clone();
        ctx.iso_apply_slice(&mut metal, &iso.inv_lut.tables);

        assert_eq!(cpu, metal, "Metal iso kernel output differs from CPU");
    }

    /// Verify Metal interleaved RS matches CPU interleaved RS.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_interleaved_rs_matches_cpu() {
        use crate::binary_fields::BinaryElem32;
        use crate::reed_solomon::ReedSolomonEncoding;
        use rand::RngExt;

        let msg_len = 512usize;
        let block_len = 1024usize;
        let n_rows = 128usize;

        let rs = ReedSolomonEncoding::<BinaryElem32>::new(msg_len, block_len);
        let mut mat_ref = crate::matrix::ColMajorMatrix::<BinaryElem32>::zeros(n_rows, block_len);
        let mut rng = StdRng::seed_from_u64(9999);
        for col in 0..msg_len {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        // CPU reference: per-row gather → FFT → scatter
        let mut mat_cpu = mat_ref.clone();
        {
            let n = n_rows;
            let ptr = mat_cpu.as_mut_slice().as_mut_ptr();
            for row in 0..n_rows {
                let mut buf = vec![BinaryElem32::zero(); block_len];
                for col in 0..msg_len {
                    unsafe {
                        buf[col] = *ptr.add(row + col * n);
                    }
                }
                rs.encode_non_systematic(&mut buf);
                for col in 0..block_len {
                    unsafe {
                        *ptr.add(row + col * n) = buf[col];
                    }
                }
            }
        }

        // Metal interleaved RS
        let ctx = crate::metal_gpu::MetalContext::get();
        let mut mat_metal = mat_ref.clone();
        ctx.fft_interleaved_rs_matrix(&mut mat_metal, rs.twiddles(), rs.pis(), msg_len, block_len);

        assert_eq!(
            mat_cpu.as_slice(),
            mat_metal.as_slice(),
            "Metal interleaved RS output differs from CPU"
        );
    }

    /// Test BinaryElem8 arithmetic (basic field ops)
    #[test]
    fn test_binary_elem8_arithmetic() {
        use crate::binary_fields::{BinaryElem, BinaryElem8, BinaryPoly8};
        use rand::RngExt;

        let mut rng = StdRng::seed_from_u64(42);

        assert_eq!(
            BinaryElem8::zero() + BinaryElem8::zero(),
            BinaryElem8::zero()
        );
        assert_eq!(BinaryElem8::one() * BinaryElem8::one(), BinaryElem8::one());

        for _ in 0..200 {
            let a: BinaryElem8 = rng.random();
            let b: BinaryElem8 = rng.random();

            assert_eq!(a + a, BinaryElem8::zero());
            assert_eq!(a * BinaryElem8::one(), a);
            assert_eq!(a * b, b * a);
            assert_eq!(a + b, b + a);

            if a != BinaryElem8::zero() {
                let inv = a.inv();
                assert_eq!(a * inv, BinaryElem8::one(), "a={:?} inv={:?}", a, inv);
            }
        }

        let x = BinaryElem8(BinaryPoly8(2));
        let x7 = BinaryElem8(BinaryPoly8(128));
        assert_eq!(x * x7, BinaryElem8(BinaryPoly8(0x1B)));
    }

    /// Test SIMD mod_irreducible_32_x4 matches scalar mod_irreducible_32
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn test_simd_mod_irreducible_32_x4() {
        use crate::binary_fields::{mod_irreducible_32, simd_mod_irreducible_32_x4, BinaryPoly64};
        use std::arch::x86_64::*;

        let mut rng = StdRng::seed_from_u64(42);

        for _ in 0..1000 {
            let vals: [u64; 4] = [rng.random(), rng.random(), rng.random(), rng.random()];

            let scalar_results: Vec<u32> = vals
                .iter()
                .map(|&v| mod_irreducible_32(BinaryPoly64(v)).0 .0)
                .collect();

            let simd_results = unsafe {
                let hi = _mm_set_epi32(
                    (vals[3] >> 32) as i32,
                    (vals[2] >> 32) as i32,
                    (vals[1] >> 32) as i32,
                    (vals[0] >> 32) as i32,
                );
                let lo = _mm_set_epi32(
                    vals[3] as i32,
                    vals[2] as i32,
                    vals[1] as i32,
                    vals[0] as i32,
                );

                let result = simd_mod_irreducible_32_x4(hi, lo);
                let mut out = [0u32; 4];
                _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, result);
                out
            };

            for k in 0..4 {
                assert_eq!(
                    scalar_results[k], simd_results[k],
                    "SIMD mod_irreducible mismatch for input 0x{:016x}: scalar=0x{:08x}, simd=0x{:08x}",
                    vals[k], scalar_results[k], simd_results[k]
                );
            }
        }
    }
}
