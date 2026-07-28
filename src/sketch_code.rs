//! Sketch codes combining expander and Reed-Solomon codes
//!
//! This module implements sketch codes which combine expander codes,
//! Reed-Solomon codes, and Merkle trees.

use crate::binary_fields::{BinaryElem, BinaryElem32, BinaryElem8};
use crate::expander::ExpanderMatrix;
use crate::matrix::ColMajorMatrix;
use crate::merkle_tree::{MerkleHasher, MerkleTree, Sha256Hasher};
use crate::reed_solomon::ReedSolomonEncoding;
#[cfg(test)]
use rand::distr::{Distribution, StandardUniform};

/// Encode a polynomial matrix end-to-end (SHA-256 Merkle tree):
/// 1. Apply expander inner product encoding to all variables simultaneously
/// 2. Apply Reed-Solomon encoding to each variable's parity section
/// 3. Build Merkle tree from columns
///
/// Use [`encode_poly_matrix_with_hasher`] for a custom Merkle hasher.
#[cfg(test)]
pub(crate) fn encode_poly_matrix<T: BinaryElem + Send + Sync + 'static>(
    poly_mat: &mut ColMajorMatrix<T>,
    expander: &ExpanderMatrix<T>,
    rs: &ReedSolomonEncoding<T>,
) -> MerkleTree<Sha256Hasher> {
    encode_poly_matrix_with_hasher::<T, Sha256Hasher>(poly_mat, expander, rs)
}

/// Like [`encode_poly_matrix`] but generic over the Merkle hasher.
#[cfg(test)]
fn encode_poly_matrix_with_hasher<T: BinaryElem + Send + Sync + 'static, H: MerkleHasher>(
    poly_mat: &mut ColMajorMatrix<T>,
    expander: &ExpanderMatrix<T>,
    rs: &ReedSolomonEncoding<T>,
) -> MerkleTree<H> {
    encode_poly_matrix_expander(poly_mat, expander);
    encode_poly_matrix_rs(poly_mat, expander, rs);
    encode_poly_matrix_merkle_with_hasher::<T, H>(poly_mat)
}

/// Step 1: Apply expander inner product encoding to all rows simultaneously.
#[cfg(test)]
fn encode_poly_matrix_expander<T: BinaryElem + Send + Sync>(
    poly_mat: &mut ColMajorMatrix<T>,
    expander: &ExpanderMatrix<T>,
) {
    expander.encode_matrix_inner_product_naive(poly_mat);
}

/// Step 2: Apply Reed-Solomon to each row's parity section.
#[cfg(test)]
fn encode_poly_matrix_rs<T: BinaryElem + Send + Sync + 'static>(
    poly_mat: &mut ColMajorMatrix<T>,
    expander: &ExpanderMatrix<T>,
    rs: &ReedSolomonEncoding<T>,
) {
    encode_poly_matrix_rs_with_params(poly_mat, expander.msg_len, expander.num_constraints(), rs);
}

/// Step 2 (structural variant): Apply Reed-Solomon using explicit params
/// instead of an `ExpanderMatrix` reference.
pub fn encode_poly_matrix_rs_with_params<T: BinaryElem + Send + Sync + 'static>(
    poly_mat: &mut ColMajorMatrix<T>,
    msg_len: usize,
    num_constraints: usize,
    rs: &ReedSolomonEncoding<T>,
) {
    use rayon::prelude::*;

    let n_rows = poly_mat.num_rows();
    let n = n_rows;
    let rs_block_len = rs.block_length();
    let data_addr = poly_mat.as_mut_slice().as_mut_ptr() as usize;

    // Group consecutive rows so they share cache lines during gather/scatter.
    // Column-major layout: rows 0..15 of column C share one 64-byte cache line
    // (on x86; 32 rows on aarch64 with 128-byte lines).
    const ROW_GROUP: usize = 16;
    let row_chunks: Vec<Vec<usize>> = (0..n_rows)
        .collect::<Vec<_>>()
        .chunks(ROW_GROUP)
        .map(|c| c.to_vec())
        .collect();

    row_chunks.into_par_iter().for_each(|rows| {
        let ptr = data_addr as *mut T;
        let mut bufs: Vec<Vec<T>> = rows.iter().map(|_| vec![T::zero(); rs_block_len]).collect();

        // Gather: columns first, rows second → cache-friendly
        for col in 0..num_constraints {
            let base = (msg_len + col) * n;
            for (i, &row) in rows.iter().enumerate() {
                bufs[i][col] = unsafe { *ptr.add(row + base) };
            }
        }

        // Encode rows in pairs using paired FFT (hides memory latency)
        let mut idx = 0;
        while idx + 2 <= bufs.len() {
            let (left, right) = bufs.split_at_mut(idx + 1);
            rs.encode_non_systematic_pair(&mut left[idx], &mut right[0]);
            idx += 2;
        }
        if idx < bufs.len() {
            rs.encode_non_systematic(&mut bufs[idx]);
        }

        // Scatter
        for col in 0..rs_block_len {
            let base = (msg_len + col) * n;
            for (i, &row) in rows.iter().enumerate() {
                unsafe {
                    *ptr.add(row + base) = bufs[i][col];
                }
            }
        }
    });
}

/// Step 3: Build Merkle tree from columns (SHA-256).
///
/// Use [`encode_poly_matrix_merkle_with_hasher`] for a custom hasher.
pub fn encode_poly_matrix_merkle<T: BinaryElem + Send + Sync>(
    poly_mat: &ColMajorMatrix<T>,
) -> MerkleTree<Sha256Hasher> {
    encode_poly_matrix_merkle_with_hasher::<T, Sha256Hasher>(poly_mat)
}

/// Step 3: Build Merkle tree from columns, generic over the hash function.
///
/// Uses zero-copy hashing: columns are hashed directly from matrix memory
/// without allocating intermediate `Vec<u8>` per column. This requires
/// `#[repr(transparent)]` on the element types so that the in-memory
/// representation matches the primitive type (e.g. `BinaryElem32` ↔ `u32`).
pub fn encode_poly_matrix_merkle_with_hasher<T: BinaryElem + Send + Sync, H: MerkleHasher>(
    poly_mat: &ColMajorMatrix<T>,
) -> MerkleTree<H> {
    let elem_bytes = std::mem::size_of::<T>();
    let col_byte_len = poly_mat.num_rows() * elem_bytes;
    let num_cols = poly_mat.num_cols();
    let base_ptr = poly_mat.as_slice().as_ptr() as *const u8;

    // Hash leaves directly from matrix memory — zero copy
    let leaf_hashes = MerkleTree::<H>::hash_columns(base_ptr, num_cols, col_byte_len);
    MerkleTree::<H>::build_odd_from_hashes(leaf_hashes, num_cols)
}

/// Create a sketch code with the given parameters (default degree D=8)
#[cfg(test)]
pub(crate) fn sketch_code<T: BinaryElem + Send + Sync + 'static>(
    m: usize,
    expander_compression: usize,
) -> (ExpanderMatrix<T>, ReedSolomonEncoding<T>)
where
    StandardUniform: Distribution<T>,
{
    sketch_code_with_degree(m, expander_compression, 8)
}

/// Create a sketch code with explicit degree parameter
#[cfg(test)]
fn sketch_code_with_degree<T: BinaryElem + Send + Sync + 'static>(
    m: usize,
    expander_compression: usize,
    d: usize,
) -> (ExpanderMatrix<T>, ReedSolomonEncoding<T>)
where
    StandardUniform: Distribution<T>,
{
    let inv_rs_rate = 2;
    let expander_syndrome_len = m / expander_compression;

    let expander = ExpanderMatrix::new(m, d, d * expander_compression);
    let rs = ReedSolomonEncoding::new(expander_syndrome_len, expander_syndrome_len * inv_rs_rate);

    (expander, rs)
}

/// Optimized 8-bit sketch code: CLMUL expander + RS + SHA-256 Merkle.
///
/// Uses `encode_matrix_inner_product_deferred_opt_8` for the expander step,
/// then Reed-Solomon, then Merkle tree.
pub fn encode_poly_matrix_opt_8(
    poly_mat: &mut ColMajorMatrix<BinaryElem32>,
    expander: &ExpanderMatrix<BinaryElem8>,
    rs: &ReedSolomonEncoding<BinaryElem32>,
) -> MerkleTree<Sha256Hasher> {
    expander.encode_matrix_inner_product_deferred_opt_8(poly_mat);
    encode_poly_matrix_rs_with_params(poly_mat, expander.msg_len, expander.num_constraints(), rs);
    encode_poly_matrix_merkle(poly_mat)
}

/// Create an optimized 8-bit sketch code (default degree D=8).
///
/// Returns `(ExpanderMatrix<BinaryElem8>, ReedSolomonEncoding<BinaryElem32>)`
/// ready for use with [`encode_poly_matrix_opt_8`].
pub fn sketch_code_opt_8(
    m: usize,
    expander_compression: usize,
) -> (
    ExpanderMatrix<BinaryElem8>,
    ReedSolomonEncoding<BinaryElem32>,
) {
    sketch_code_opt_8_with_degree(m, expander_compression, 8)
}

/// Create an optimized 8-bit sketch code with explicit degree.
pub fn sketch_code_opt_8_with_degree(
    m: usize,
    expander_compression: usize,
    d: usize,
) -> (
    ExpanderMatrix<BinaryElem8>,
    ReedSolomonEncoding<BinaryElem32>,
) {
    let inv_rs_rate = 2;
    let syndrome_len = m / expander_compression;

    let expander = ExpanderMatrix::<BinaryElem8>::new(m, d, d * expander_compression);
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, syndrome_len * inv_rs_rate);

    (expander, rs)
}

/// Sketch code parameters
pub struct SketchCodeParams {
    /// Message dimension
    pub m: usize,
    /// Number of columns
    pub n: usize,
    /// Expander compression ratio
    pub expander_compression: usize,
    /// Reed-Solomon rate (typically 1/2)
    pub rs_rate: f64,
    /// Expander degree
    pub expander_degree: usize,
}

impl Default for SketchCodeParams {
    fn default() -> Self {
        Self {
            m: 1 << 23,
            n: 1 << 7,
            expander_compression: 8,
            rs_rate: 0.5,
            expander_degree: 8,
        }
    }
}

impl SketchCodeParams {
    /// Create new parameters
    pub fn new(m: usize, n: usize, expander_compression: usize) -> Self {
        Self {
            m,
            n,
            expander_compression,
            ..Default::default()
        }
    }

    /// Total rows after encoding
    pub fn total_rows(&self) -> usize {
        self.m + (self.m as f64 / (self.expander_compression as f64 * self.rs_rate)) as usize
    }

    /// Expander syndrome length
    pub fn expander_syndrome_len(&self) -> usize {
        self.m / self.expander_compression
    }

    /// Reed-Solomon block length
    pub fn rs_block_length(&self) -> usize {
        (self.expander_syndrome_len() as f64 / self.rs_rate) as usize
    }
}

pub use crate::matrix::poly_to_col_major_mat;
pub use crate::matrix::poly_to_col_major_mat_transposed;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn test_sketch_code_params() {
        let params = SketchCodeParams::new(1024, 128, 8);

        assert_eq!(params.expander_syndrome_len(), 128);
        assert_eq!(params.rs_block_length(), 256);
    }

    #[test]
    fn test_poly_to_col_major_mat() {
        let m = 16;
        let n = 4;
        let expander_compression = 4;

        let poly: Vec<BinaryElem32> = (0..m * n).map(|i| BinaryElem32::from(i as u32)).collect();

        let mat = poly_to_col_major_mat(&poly, m, n, expander_compression);

        // Check dimensions
        let expected_rows = m + (m as f64 / (expander_compression as f64 * 0.5)) as usize;
        assert_eq!(mat.num_rows(), expected_rows);
        assert_eq!(mat.num_cols(), n);

        // Check that original data is preserved
        for j in 0..n {
            for i in 0..m {
                assert_eq!(mat.get(i, j), BinaryElem32::from((j * m + i) as u32));
            }
        }
    }

    #[test]
    fn test_encode_poly_matrix() {
        let m = 256;
        let n = 8;
        let expander_compression = 8;

        let (expander, rs) = sketch_code::<BinaryElem32>(m, expander_compression);

        let poly: Vec<BinaryElem32> = (0..(m * n) as u32).map(BinaryElem32::from).collect();

        let mut mat = poly_to_col_major_mat_transposed(&poly, m, n, expander_compression);

        // Verify dimensions: n rows, m_target cols
        assert_eq!(mat.num_rows(), n);
        let m_target = m + (m as f64 / (expander_compression as f64 * 0.5)) as usize;
        assert_eq!(mat.num_cols(), m_target);

        // Verify original data (transposed): mat[i][j] = poly[i*m + j]
        for i in 0..n {
            for j in 0..m {
                assert_eq!(mat.get(i, j), BinaryElem32::from((i * m + j) as u32));
            }
        }

        // Encode
        let _tree = encode_poly_matrix(&mut mat, &expander, &rs);

        // Verify that parity columns are non-trivial
        let mut has_nonzero_parity = false;
        for col in m..mat.num_cols() {
            for row in 0..n {
                if mat.get(row, col) != BinaryElem32::zero() {
                    has_nonzero_parity = true;
                }
            }
        }
        assert!(has_nonzero_parity, "parity columns should be non-trivial");
    }

    /// E2E cross-method test over multiple seeds: naive, CPU-optimized, and
    /// Metal (if available) pipelines must produce identical matrices and
    /// Merkle roots for the same seed, and different seeds must produce
    /// different slices and roots.
    #[test]
    #[ignore] // ~270s in release with 3 seeds at m=2^23
    fn test_e2e_all_methods_match() {
        use crate::merkle_tree::MerkleRoot;
        use rand::RngExt;

        let m = 1 << 23;
        let n = 1 << 7;
        let compression = 8;
        let degree = 8;
        let syndrome_len = m / compression;
        let inv_rs_rate = 2;

        let seeds: &[u64] = &[0xBEEF, 0xCAFE, 0xDEAD];
        let mut prev_roots: Vec<MerkleRoot> = Vec::new();
        let mut prev_fingerprints: Vec<Vec<BinaryElem32>> = Vec::new();

        for &seed in seeds {
            // Deterministic 8-bit expander + RS
            let expander8 =
                ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, degree * compression, seed);
            let rs =
                ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, syndrome_len * inv_rs_rate);

            // Deterministic polynomial data
            let mut rng = StdRng::seed_from_u64(seed + 1);
            let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();

            // --- Naive path ---
            let mut mat_naive = poly_to_col_major_mat_transposed(&poly, m, n, compression);
            expander8.encode_matrix_inner_product_naive::<BinaryElem32>(&mut mat_naive);
            encode_poly_matrix_rs_with_params(
                &mut mat_naive,
                expander8.msg_len,
                expander8.num_constraints(),
                &rs,
            );
            let tree_naive = encode_poly_matrix_merkle(&mat_naive);

            // --- CPU-optimized 8-bit path ---
            let mut mat_opt = poly_to_col_major_mat_transposed(&poly, m, n, compression);
            let tree_opt = encode_poly_matrix_opt_8(&mut mat_opt, &expander8, &rs);

            assert_eq!(
                mat_naive.as_slice(),
                mat_opt.as_slice(),
                "seed {:#X}: Naive vs CPU-opt-8 matrix mismatch",
                seed
            );
            assert_eq!(
                tree_naive.root(),
                tree_opt.root(),
                "seed {:#X}: Naive vs CPU-opt-8 Merkle root mismatch",
                seed
            );

            // --- Metal path (macOS only) ---
            #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
            {
                let nibble_lut = crate::metal_gpu::build_nibble_lut_8();
                let csr = crate::metal_gpu::CsrConstraints8::from_expander(&expander8);
                let ctx = crate::metal_gpu::MetalContext::get();
                let num_constraints = expander8.num_constraints();
                let ws = ctx.prepare_workspace_8(&csr, &nibble_lut, n as u32, num_constraints, 4);

                let mut mat_metal = poly_to_col_major_mat_transposed(&poly, m, n, compression);
                expander8.encode_matrix_inner_product_metal_8(&mut mat_metal, &ws, 4);
                encode_poly_matrix_rs_with_params(
                    &mut mat_metal,
                    expander8.msg_len,
                    num_constraints,
                    &rs,
                );
                let tree_metal = encode_poly_matrix_merkle(&mat_metal);

                assert_eq!(
                    mat_naive.as_slice(),
                    mat_metal.as_slice(),
                    "seed {:#X}: Naive vs Metal matrix mismatch",
                    seed
                );
                assert_eq!(
                    tree_naive.root(),
                    tree_metal.root(),
                    "seed {:#X}: Naive vs Metal Merkle root mismatch",
                    seed
                );
            }

            // Check this seed differs from all previous seeds
            let root = tree_naive.root().unwrap();
            // Sample a few elements as a fingerprint (slice is too large to keep around)
            let sl = mat_naive.as_slice();
            let fingerprint: Vec<BinaryElem32> = [0, sl.len() / 3, sl.len() / 2, sl.len() - 1]
                .iter()
                .map(|&i| sl[i])
                .collect();

            for (i, prev_root) in prev_roots.iter().enumerate() {
                assert_ne!(
                    &root, prev_root,
                    "seed {:#X} produced same Merkle root as seed #{}",
                    seed, i
                );
            }
            for (i, prev_fp) in prev_fingerprints.iter().enumerate() {
                assert_ne!(
                    &fingerprint, prev_fp,
                    "seed {:#X} produced same matrix fingerprint as seed #{}",
                    seed, i
                );
            }

            prev_roots.push(root);
            prev_fingerprints.push(fingerprint);
        }
    }
}
