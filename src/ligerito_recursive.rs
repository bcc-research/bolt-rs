//! Recursive Ligerito PCS — full protocol with FRI-like folding.
//!
//! Ports the recursive prover and verifier from Ligerito.jl, including
//! multi-level commit-fold-prove with `induce_sumcheck_poly_parallel`.
//!
//! The protocol:
//! 1. Commit: reshape polynomial → RS-encode columns → merkle tree
//! 2. Partial-eval with FS challenges → fold the polynomial
//! 3. Recursive: for each level, commit the folded poly, open rows of
//!    the previous commitment, build a basis poly, run sumcheck folds
//! 4. Final: send the remaining polynomial + last merkle opening

use crate::binary_fields::BinaryElem;
use crate::fft::{eval_sk_at_vks, evaluate_scaled_basis_inplace, next_s};
use crate::merkle_tree::{MerkleHasher, MerkleProof, MerkleRoot, MerkleTree};
use crate::multilinear_poly::MultiLinearPoly;
use crate::reed_solomon::ReedSolomonEncoding;
use crate::sumcheck::{SumcheckProverInstance, SumcheckVerifierInstance};
use crate::transcript::Transcript;
use rayon::prelude::*;

// =====================================================================
// Config
// =====================================================================

/// Prover configuration for one Ligerito instance.
///
/// Two type parameters following the Julia convention:
/// - `T`: the "small" data field (e.g. BinaryElem32) — used for the
///   initial polynomial and its RS encoding.
/// - `U`: the "large" challenge field (e.g. BinaryElem128) — used for
///   sumcheck challenges, partial evaluations, and recursive RS
///   encodings. Must be an extension of T (i.e. T embeds into U via
///   `From<T> for U`).
///
/// For testing, T = U = BinaryElem32 is fine. For production security,
/// U should be BinaryElem128 so random challenges have 128-bit entropy.
pub struct ProverConfig<T: BinaryElem, U: BinaryElem> {
    pub recursive_steps: usize,
    pub initial_dims: (usize, usize),
    pub dims: Vec<(usize, usize)>,
    pub initial_k: usize,
    pub ks: Vec<usize>,
    /// RS encoder for the initial commitment (T-typed — data field).
    pub initial_rs: ReedSolomonEncoding<T>,
    /// RS encoders for recursive steps (U-typed — challenge field).
    pub recursive_rs: Vec<ReedSolomonEncoding<U>>,
}

/// Verifier configuration (doesn't need the RS encoders).
pub struct VerifierConfig {
    pub recursive_steps: usize,
    pub initial_log_msg_cols: usize,
    pub log_dims: Vec<usize>,
    pub initial_k: usize,
    pub ks: Vec<usize>,
}

// =====================================================================
// Proof structures
// =====================================================================

pub struct LigeroWitness<T: BinaryElem, H: MerkleHasher> {
    /// Row-major flat matrix: `mat[row * num_cols + col]`.
    /// Dimensions: num_rows × num_cols (rows = codeword positions,
    /// cols = interleaved codewords).
    pub mat: Vec<T>,
    pub tree: MerkleTree<H>,
    pub num_rows: usize,
    pub num_cols: usize,
}

impl<T: BinaryElem, H: MerkleHasher> LigeroWitness<T, H> {
    /// Get a row as a slice.
    pub fn row(&self, r: usize) -> &[T] {
        let start = r * self.num_cols;
        &self.mat[start..start + self.num_cols]
    }
}

pub struct RecursiveProof<T: BinaryElem> {
    pub opened_rows: Vec<Vec<T>>,
    pub merkle_proof: MerkleProof,
}

pub struct FinalProof<T: BinaryElem> {
    pub yr: Vec<T>,
    pub opened_rows: Vec<Vec<T>>,
    pub merkle_proof: MerkleProof,
}

pub struct LigeritoProof<T: BinaryElem> {
    pub initial_root: MerkleRoot,
    /// Initial opened rows stored as raw bytes (T-typed leaf data).
    /// These are smaller than U-typed and match the Merkle tree leaves.
    pub initial_opened_rows: Vec<Vec<u8>>,
    pub initial_merkle_proof: MerkleProof,
    pub recursive_roots: Vec<MerkleRoot>,
    pub recursive_proofs: Vec<RecursiveProof<T>>,
    pub final_proof: FinalProof<T>,
    pub sumcheck_transcript: Vec<(T, T, T)>,
}

impl<T: BinaryElem> LigeritoProof<T> {
    pub fn size_bytes(&self) -> usize {
        let elem = std::mem::size_of::<T>();
        let mut total = 32; // initial root
        total += self
            .initial_opened_rows
            .iter()
            .map(|r| r.len())
            .sum::<usize>();
        total += self.initial_merkle_proof.size();
        for (_root, rp) in self
            .recursive_roots
            .iter()
            .zip(self.recursive_proofs.iter())
        {
            total += 32; // root
            total += rp.opened_rows.iter().map(|r| r.len() * elem).sum::<usize>();
            total += rp.merkle_proof.size();
        }
        total += self.final_proof.yr.len() * elem;
        total += self
            .final_proof
            .opened_rows
            .iter()
            .map(|r| r.len() * elem)
            .sum::<usize>();
        total += self.final_proof.merkle_proof.size();
        total += self.sumcheck_transcript.len() * 3 * elem;
        total
    }

    pub fn print_size_breakdown(&self) {
        let elem = std::mem::size_of::<T>();
        let q = self.initial_opened_rows.len();
        let init_leaf_bytes = if q > 0 {
            self.initial_opened_rows[0].len()
        } else {
            0
        };

        let init_opened: usize = self.initial_opened_rows.iter().map(|r| r.len()).sum();
        let init_merkle = self.initial_merkle_proof.size();

        eprintln!(
            "  [proof] Level 0: opened={} ({}q × {}B/row), merkle={}",
            fmt_kb(init_opened),
            q,
            init_leaf_bytes,
            fmt_kb(init_merkle)
        );

        let mut total_opened = init_opened;
        let mut total_merkle = init_merkle;

        for (i, rp) in self.recursive_proofs.iter().enumerate() {
            let rp_q = rp.opened_rows.len();
            let rp_cols = if rp_q > 0 { rp.opened_rows[0].len() } else { 0 };
            let rp_opened: usize = rp.opened_rows.iter().map(|r| r.len() * elem).sum();
            let rp_merkle = rp.merkle_proof.size();
            eprintln!(
                "  [proof] Level {}: opened={} ({}q × {}cols × {}B), merkle={}",
                i + 1,
                fmt_kb(rp_opened),
                rp_q,
                rp_cols,
                elem,
                fmt_kb(rp_merkle)
            );
            total_opened += rp_opened;
            total_merkle += rp_merkle;
        }

        let final_q = self.final_proof.opened_rows.len();
        let final_cols = if final_q > 0 {
            self.final_proof.opened_rows[0].len()
        } else {
            0
        };
        let final_opened: usize = self
            .final_proof
            .opened_rows
            .iter()
            .map(|r| r.len() * elem)
            .sum();
        let final_merkle = self.final_proof.merkle_proof.size();
        eprintln!(
            "  [proof] Level {} (final): opened={} ({}q × {}cols × {}B), merkle={}",
            self.recursive_proofs.len() + 1,
            fmt_kb(final_opened),
            final_q,
            final_cols,
            elem,
            fmt_kb(final_merkle)
        );
        total_opened += final_opened;
        total_merkle += final_merkle;

        let yr_bytes = self.final_proof.yr.len() * elem;
        let transcript_bytes = self.sumcheck_transcript.len() * 3 * elem;
        let roots_bytes = 32 * (1 + self.recursive_roots.len());

        eprintln!(
            "  [proof] yr={} ({}×{}B), transcript={} ({}×3×{}B), roots={} bytes",
            fmt_kb(yr_bytes),
            self.final_proof.yr.len(),
            elem,
            fmt_kb(transcript_bytes),
            self.sumcheck_transcript.len(),
            elem,
            roots_bytes
        );
        eprintln!(
            "  [proof] TOTAL: opened={}, merkle={}, other={}",
            fmt_kb(total_opened),
            fmt_kb(total_merkle),
            fmt_kb(yr_bytes + transcript_bytes + roots_bytes)
        );
    }
}

fn fmt_kb(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / 1024.0 / 1024.0)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

// =====================================================================
// Core operations
// =====================================================================

/// Controls whether merkle leaf hashing uses CPU or GPU.
#[derive(Clone, Copy, Debug)]
pub enum HashMethod {
    /// CPU hashing via the MerkleHasher trait (supports --hasher selection).
    Cpu,
    /// GPU hashing via MetalContext::hash_columns_gpu. Requires metal_gpu feature.
    #[cfg(feature = "metal_gpu")]
    Gpu(crate::metal_gpu::GpuHashKind),
}

/// Controls whether RS encoding uses CPU or Metal GPU FFT.
#[derive(Clone, Copy, Debug)]
pub enum EncodeMethod {
    Cpu,
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    Metal,
}

/// Reshape polynomial into a `block_len × num_interleaved` matrix,
/// RS-encode each column, and build a merkle tree over the **rows**.
///
/// Julia layout (from poly2mat + encode_cols!):
///   mat[codeword_pos, interleaved_idx]
///   Dimensions: block_len rows × num_interleaved columns.
///   Each COLUMN is one interleaved codeword (length block_len).
///   Tree leaves = rows (block_len leaves, each of num_interleaved elems).
///   Queries index codeword positions (rows) in [1, block_len].
fn ligero_commit<T, H>(
    poly: &[T],
    msg_cols: usize,
    num_interleaved: usize,
    rs: &ReedSolomonEncoding<T>,
    hash_method: HashMethod,
    encode_method: EncodeMethod,
) -> LigeroWitness<T, H>
where
    T: BinaryElem + Send + Sync + 'static,
    H: MerkleHasher,
{
    let timing = std::env::var("LIGERITO_TIMING").is_ok();
    let block_len = rs.block_length();
    let elem_sz = std::mem::size_of::<T>();
    let row_byte_len = num_interleaved * elem_sz;

    // Metal GPU FFT path: build a ColMajorMatrix (num_interleaved rows × block_len cols),
    // run Metal FFT, then transpose to row-major for hashing.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if matches!(encode_method, EncodeMethod::Metal) {
        use crate::binary_fields::BinaryElem32;
        use crate::matrix::ColMajorMatrix;
        use std::any::TypeId;
        assert!(
            TypeId::of::<T>() == TypeId::of::<BinaryElem32>(),
            "Metal encode only supports BinaryElem32"
        );

        let t0 = std::time::Instant::now();
        // Build ColMajorMatrix: num_interleaved rows × block_len columns.
        // Metal FFT treats rows as the batch dimension and columns as the FFT dimension.
        // Fill column j with poly[interleaved_idx * msg_cols + j] for j < msg_cols.
        let mut cm = ColMajorMatrix::<BinaryElem32>::zeros(num_interleaved, block_len);
        {
            let data = cm.as_mut_slice();
            let poly_b32: &[BinaryElem32] = unsafe {
                std::slice::from_raw_parts(poly.as_ptr() as *const BinaryElem32, poly.len())
            };
            // Parallel fill: each chunk of columns is filled independently.
            const TILE: usize = 256;
            data.par_chunks_mut(TILE * num_interleaved)
                .enumerate()
                .for_each(|(tile_idx, chunk)| {
                    let col_start = tile_idx * TILE;
                    if col_start >= msg_cols {
                        return;
                    } // parity region, already zero
                    let col_end = (col_start + TILE).min(msg_cols);
                    let cols_in_tile = col_end - col_start;
                    for row in 0..num_interleaved {
                        for c in 0..cols_in_tile {
                            chunk[c * num_interleaved + row] =
                                poly_b32[row * msg_cols + col_start + c];
                        }
                    }
                });
        }

        let ctx = crate::metal_gpu::MetalContext::get();
        let tw: &[BinaryElem32] = unsafe { std::mem::transmute(rs.twiddles()) };
        let pi: &[BinaryElem32] = unsafe { std::mem::transmute(rs.pis()) };
        ctx.fft_rs_encode_matrix(&mut cm, tw, pi, 0, msg_cols, block_len);
        if timing {
            eprintln!(
                "    [commit] Metal RS encode ({} cols × 2^{} msg, 2^{} block): {:.2?}",
                num_interleaved,
                (msg_cols as f64).log2() as usize,
                (block_len as f64).log2() as usize,
                t0.elapsed()
            );
        }

        // Transpose col-major (num_interleaved rows × block_len cols)
        // to row-major mat (block_len rows × num_interleaved cols).
        let t0 = std::time::Instant::now();
        let mut mat = vec![T::zero(); block_len * num_interleaved];
        {
            let cm_data = cm.as_slice();
            const TILE: usize = 256;
            mat.par_chunks_mut(TILE * num_interleaved)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let i_base = chunk_idx * TILE;
                    let i_end = (i_base + TILE).min(block_len);
                    for j in 0..num_interleaved {
                        for i in 0..(i_end - i_base) {
                            // cm_data[(i_base+i) * num_interleaved + j] is col-major (row=j, col=i_base+i)
                            chunk[i * num_interleaved + j] = unsafe {
                                *(&cm_data[(i_base + i) * num_interleaved + j]
                                    as *const BinaryElem32
                                    as *const T)
                            };
                        }
                    }
                });
        }
        drop(cm);
        if timing {
            eprintln!("    [commit] transpose: {:.2?}", t0.elapsed());
        }

        let t0 = std::time::Instant::now();
        let flat_hashes: Vec<u8> = match hash_method {
            HashMethod::Cpu => (0..block_len)
                .into_par_iter()
                .flat_map_iter(|i| {
                    let row_start = i * num_interleaved;
                    let row = &mat[row_start..row_start + num_interleaved];
                    let bytes = unsafe {
                        std::slice::from_raw_parts(row.as_ptr() as *const u8, row_byte_len)
                    };
                    H::hash_leaf(bytes).to_vec()
                })
                .collect(),
            #[cfg(feature = "metal_gpu")]
            HashMethod::Gpu(kind) => crate::metal_gpu::MetalContext::get().hash_columns_gpu(
                kind,
                mat.as_ptr() as *const u8,
                block_len,
                row_byte_len,
            ),
        };
        if timing {
            eprintln!("    [commit] leaf hashing: {:.2?}", t0.elapsed());
        }

        let t0 = std::time::Instant::now();
        let tree = MerkleTree::<H>::build_odd_from_hashes(flat_hashes, block_len);
        if timing {
            eprintln!("    [commit] merkle build: {:.2?}", t0.elapsed());
        }

        return LigeroWitness {
            mat,
            tree,
            num_rows: block_len,
            num_cols: num_interleaved,
        };
    }

    let _ = &encode_method;
    // CPU path: paired FFT per column.
    let t0 = std::time::Instant::now();
    let n_pairs = num_interleaved / 2;
    let remainder = num_interleaved % 2;
    let mut cols: Vec<Vec<T>> = Vec::with_capacity(num_interleaved);
    if n_pairs > 0 {
        let paired: Vec<(Vec<T>, Vec<T>)> = (0..n_pairs)
            .into_par_iter()
            .map(|p| {
                let j1 = p * 2;
                let j2 = p * 2 + 1;
                let mut col1 = vec![T::zero(); block_len];
                let mut col2 = vec![T::zero(); block_len];
                for i in 0..msg_cols {
                    col1[i] = poly[j1 * msg_cols + i];
                    col2[i] = poly[j2 * msg_cols + i];
                }
                rs.encode_non_systematic_pair(&mut col1, &mut col2);
                (col1, col2)
            })
            .collect();
        for (c1, c2) in paired {
            cols.push(c1);
            cols.push(c2);
        }
    }
    if remainder > 0 {
        let j = num_interleaved - 1;
        let mut col = vec![T::zero(); block_len];
        for i in 0..msg_cols {
            col[i] = poly[j * msg_cols + i];
        }
        rs.encode_non_systematic(&mut col);
        cols.push(col);
    }
    if timing {
        eprintln!(
            "    [commit] RS encode ({} cols × 2^{} msg, 2^{} block): {:.2?}",
            num_interleaved,
            (msg_cols as f64).log2() as usize,
            (block_len as f64).log2() as usize,
            t0.elapsed()
        );
    }

    let t0 = std::time::Instant::now();
    // Parallel transpose: cols (column-oriented) → mat (row-oriented).
    let mut mat = vec![T::zero(); block_len * num_interleaved];
    const TILE: usize = 256;
    mat.par_chunks_mut(TILE * num_interleaved)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let i_base = chunk_idx * TILE;
            let i_end = (i_base + TILE).min(block_len);
            for j in 0..num_interleaved {
                let col = &cols[j];
                for i in 0..(i_end - i_base) {
                    chunk[i * num_interleaved + j] = col[i_base + i];
                }
            }
        });
    drop(cols);
    if timing {
        eprintln!("    [commit] transpose: {:.2?}", t0.elapsed());
    }

    let t0 = std::time::Instant::now();
    let flat_hashes: Vec<u8> = match hash_method {
        HashMethod::Cpu => (0..block_len)
            .into_par_iter()
            .flat_map_iter(|i| {
                let row_start = i * num_interleaved;
                let row = &mat[row_start..row_start + num_interleaved];
                let bytes =
                    unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, row_byte_len) };
                H::hash_leaf(bytes).to_vec()
            })
            .collect(),
        #[cfg(feature = "metal_gpu")]
        HashMethod::Gpu(kind) => crate::metal_gpu::MetalContext::get().hash_columns_gpu(
            kind,
            mat.as_ptr() as *const u8,
            block_len,
            row_byte_len,
        ),
    };
    if timing {
        eprintln!("    [commit] leaf hashing: {:.2?}", t0.elapsed());
    }

    let t0 = std::time::Instant::now();
    let tree = MerkleTree::<H>::build_odd_from_hashes(flat_hashes, block_len);
    if timing {
        eprintln!("    [commit] merkle build: {:.2?}", t0.elapsed());
    }

    LigeroWitness {
        mat,
        tree,
        num_rows: block_len,
        num_cols: num_interleaved,
    }
}

/// Evaluate the Lagrange basis (eq polynomial in tensor form) at
/// the partial evaluation challenges. Returns a vector of 2^k elements.
fn evaluate_lagrange_basis<T: BinaryElem>(rs: &[T]) -> Vec<T> {
    if rs.is_empty() {
        return vec![T::one()];
    }
    let one = T::one();
    let mut layer = vec![one + rs[0], rs[0]];
    for i in 1..rs.len() {
        let ri = rs[i];
        let ri_p_one = one + ri;
        let len = layer.len();
        let mut next = vec![T::zero(); len * 2];
        for j in 0..len {
            next[2 * j] = layer[j] * ri_p_one;
            next[2 * j + 1] = layer[j] * ri;
        }
        layer = next;
    }
    layer
}

/// Build the sumcheck basis polynomial from opened rows. This is the
/// heart of Ligerito — it evaluates the RS basis at each queried
/// column position, scales by alpha powers, and accumulates.
///
/// Returns `(basis_poly, enforced_sum)`.
/// Mixed-type variant of induce_sumcheck_poly_parallel: opened rows are
/// T-typed (from the data-field commitment) but challenges and output
/// are U-typed (the extension field). Each T-element in the dot product
/// is embedded via `U::from(t)`.
fn induce_sumcheck_poly_parallel_mixed<T, U>(
    log_n: usize,
    sks_vks: &[T],
    opened_rows: &[Vec<T>],
    v_challenges: &[U],
    sorted_queries: &[usize],
    alpha: U,
) -> (Vec<U>, U)
where
    T: BinaryElem + Send + Sync,
    U: BinaryElem + Send + Sync + From<T>,
{
    let n = 1 << log_n;
    let gr = evaluate_lagrange_basis(v_challenges);
    let n_rows = opened_rows.len();

    let mut alpha_pows = vec![U::zero(); n_rows];
    if n_rows > 0 {
        alpha_pows[0] = U::one();
        for i in 1..n_rows {
            alpha_pows[i] = alpha_pows[i - 1] * alpha;
        }
    }

    // sks_vks is T-typed; we need U-typed for the basis evaluation.
    let sks_vks_u: Vec<U> = sks_vks.iter().map(|&t| U::from(t)).collect();

    // Compute enforced sum (dot products).
    let enforced_sum: U = (0..n_rows)
        .into_par_iter()
        .map(|i| {
            let dot: U = opened_rows[i]
                .iter()
                .zip(gr.iter())
                .map(|(&r, &g)| U::from(r) * g)
                .fold(U::zero(), |a, v| a + v);
            dot * alpha_pows[i]
        })
        .reduce(U::zero, |a, b| a + b);

    // Build the basis polynomial using Kronecker product decomposition
    // for cache-friendly access.
    //
    // The basis has tensor structure: basis[j] = alpha_i * prod_{k in bits(j)} sks_i[k].
    // Split j into (j_hi, j_lo) with B lower bits:
    //   basis[j_hi * 2^B + j_lo] = prefix_i[j_lo] * suffix_i[j_hi]
    // where prefix uses sks[0..B] and suffix uses sks[B..n].
    //
    // The prefix arrays (241 × 2^B entries) fit in L2 cache.
    // The suffix is expanded per block of 2^B elements.
    let log_n = (n as f64).log2() as usize;
    let b_split = log_n.min(12); // 2^12 = 4K entries per prefix (64 KB)
    let prefix_len = 1usize << b_split;
    let _n_blocks = n >> b_split; // 2^(n-B) blocks

    // Precompute sks_at_x for all queries.
    let all_sks: Vec<Vec<U>> = (0..n_rows)
        .map(|i| {
            let qf = U::from(T::from_u128((sorted_queries[i] - 1) as u128));
            let mut sks = vec![U::zero(); log_n];
            sks[0] = qf;
            for k in 1..log_n {
                sks[k] = next_s(sks[k - 1], sks_vks_u[k - 1]);
            }
            sks
        })
        .collect();

    // Build prefix arrays: prefix_i[j_lo] = alpha_i * prod_{k < B, bit k of j_lo set} sks_i[k]
    let prefixes: Vec<Vec<U>> = (0..n_rows)
        .map(|i| {
            let mut prefix = vec![U::zero(); prefix_len];
            prefix[0] = alpha_pows[i];
            for k in 0..b_split {
                let half = 1usize << k;
                let sk = all_sks[i][k];
                for j in 0..half {
                    prefix[j + half] = sk * prefix[j];
                }
            }
            prefix
        })
        .collect();

    // Precompute suffix arrays via doubling (same as prefix), avoiding
    // per-block bit-loop. suffix_i[j_hi] = prod_{k >= B, bit (k-B) of j_hi set} sks_i[k+B]
    let suffix_len = n >> b_split;
    let suffix_levels = log_n - b_split;
    let suffixes: Vec<Vec<U>> = (0..n_rows)
        .map(|i| {
            let mut suffix = vec![U::zero(); suffix_len];
            suffix[0] = U::one();
            for k in 0..suffix_levels {
                let half = 1usize << k;
                let sk = all_sks[i][k + b_split];
                for j in 0..half {
                    suffix[j + half] = sk * suffix[j];
                }
            }
            suffix
        })
        .collect();

    // Build basis_poly block by block. Each block of 2^B entries corresponds
    // to one value of j_hi. For each block, look up the precomputed suffix,
    // then accumulate prefix * suffix into the block.
    let mut basis_poly = vec![U::zero(); n];

    basis_poly
        .par_chunks_mut(prefix_len)
        .enumerate()
        .for_each(|(block_idx, block)| {
            for i in 0..n_rows {
                let suffix = suffixes[i][block_idx];
                let pref = &prefixes[i];
                for j in 0..prefix_len {
                    block[j] = block[j] + pref[j] * suffix;
                }
            }
        });

    (basis_poly, enforced_sum)
}

/// Public entry point for cross-verification tests (mixed-type induce).
pub fn induce_sumcheck_poly_parallel_mixed_pub<T, U>(
    log_n: usize,
    sks_vks: &[T],
    opened_rows: &[Vec<T>],
    v_challenges: &[U],
    sorted_queries: &[usize],
    alpha: U,
) -> (Vec<U>, U)
where
    T: BinaryElem + Send + Sync,
    U: BinaryElem + Send + Sync + From<T>,
{
    induce_sumcheck_poly_parallel_mixed(
        log_n,
        sks_vks,
        opened_rows,
        v_challenges,
        sorted_queries,
        alpha,
    )
}

/// Public entry point for cross-verification tests (ligero_commit).
pub fn ligero_commit_pub<T, H>(
    poly: &[T],
    msg_cols: usize,
    num_interleaved: usize,
    rs: &ReedSolomonEncoding<T>,
) -> LigeroWitness<T, H>
where
    T: BinaryElem + Send + Sync + 'static,
    H: MerkleHasher,
{
    ligero_commit(
        poly,
        msg_cols,
        num_interleaved,
        rs,
        HashMethod::Cpu,
        EncodeMethod::Cpu,
    )
}

/// Public entry point for cross-verification tests (induce_sumcheck_poly).
pub fn induce_sumcheck_poly_parallel_pub<T: BinaryElem + Send + Sync>(
    log_n: usize,
    sks_vks: &[T],
    opened_rows: &[Vec<T>],
    v_challenges: &[T],
    sorted_queries: &[usize],
    alpha: T,
) -> (Vec<T>, T) {
    induce_sumcheck_poly_parallel(
        log_n,
        sks_vks,
        opened_rows,
        v_challenges,
        sorted_queries,
        alpha,
    )
}

fn induce_sumcheck_poly_parallel<T: BinaryElem + Send + Sync>(
    log_n: usize,
    sks_vks: &[T],
    opened_rows: &[Vec<T>],
    v_challenges: &[T],
    sorted_queries: &[usize],
    alpha: T,
) -> (Vec<T>, T) {
    let n = 1 << log_n;
    let gr = evaluate_lagrange_basis(v_challenges);
    let n_rows = opened_rows.len();

    // Precompute alpha powers: [1, alpha, alpha^2, ...].
    let mut alpha_pows = vec![T::zero(); n_rows];
    if n_rows > 0 {
        alpha_pows[0] = T::one();
        for i in 1..n_rows {
            alpha_pows[i] = alpha_pows[i - 1] * alpha;
        }
    }

    // Parallel accumulation with per-thread pre-allocated buffers.
    // Matches Julia's pattern: each thread has its own local_basis and
    // local_sks_x, accumulating into a thread-local partial result,
    // then reducing across threads at the end.
    let n_threads = rayon::current_num_threads().max(1);
    let chunk_size = (n_rows + n_threads - 1) / n_threads;

    let partial_results: Vec<(Vec<T>, T)> = (0..n_threads)
        .into_par_iter()
        .map(|t| {
            let start = t * chunk_size;
            let end = (start + chunk_size).min(n_rows);
            // Per-thread accumulators (Julia: partial_basis[t], partial_sums[t]).
            let mut accum_basis = vec![T::zero(); n];
            // Scratch buffers reused across queries within this thread.
            let mut local_basis = vec![T::zero(); n];
            let mut local_sks_x = vec![T::zero(); sks_vks.len()];
            let mut local_sum = T::zero();

            for i in start..end {
                let row = &opened_rows[i];
                let query = sorted_queries[i];

                let dot: T = row
                    .iter()
                    .zip(gr.iter())
                    .map(|(&r, &g)| r * g)
                    .fold(T::zero(), |a, v| a + v);

                local_sum = local_sum + dot * alpha_pows[i];

                let qf = T::from_u128((query - 1) as u128);
                // evaluate_scaled_basis_inplace OVERWRITES local_basis.
                evaluate_scaled_basis_inplace(
                    &mut local_sks_x,
                    &mut local_basis,
                    sks_vks,
                    qf,
                    alpha_pows[i],
                );
                // Accumulate into thread-local accumulator (Julia: @. partial_basis[t] += local_basis).
                for (a, &l) in accum_basis.iter_mut().zip(local_basis.iter()) {
                    *a = *a + l;
                }
            }
            (accum_basis, local_sum)
        })
        .collect();

    // Reduce across threads.
    let mut basis_poly = vec![T::zero(); n];
    let mut enforced_sum = T::zero();
    for (local_basis, local_sum) in partial_results {
        for (b, l) in basis_poly.iter_mut().zip(local_basis.iter()) {
            *b = *b + *l;
        }
        enforced_sum = enforced_sum + local_sum;
    }

    (basis_poly, enforced_sum)
}

// =====================================================================
// Prover
// =====================================================================

/// Run the recursive Ligerito prover.
///
/// - `T`: data field (initial polynomial + initial RS)
/// - `U`: challenge field (sumcheck + recursive RS). Must satisfy
///   `From<T>` so data elements can be embedded into the challenge field.
pub fn recursive_prover<T, U, H>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    num_queries: usize,
    hash_method: HashMethod,
    encode_method: EncodeMethod,
) -> LigeritoProof<U>
where
    T: BinaryElem + Send + Sync + 'static,
    U: BinaryElem + Send + Sync + 'static + From<T>,
    H: MerkleHasher,
{
    let timing = std::env::var("LIGERITO_TIMING").is_ok();
    macro_rules! tlog {
        ($($arg:tt)*) => { if timing { eprintln!($($arg)*); } }
    }

    let mut fs = Transcript::from_u64(0x4C4947_4552_4954_4F); // "LIGERITO"
    let (init_msg_cols, init_num_rows) = config.initial_dims;

    let t_step = std::time::Instant::now();
    let wtns_0 = ligero_commit::<T, H>(
        poly,
        init_msg_cols,
        init_num_rows,
        &config.initial_rs,
        hash_method,
        encode_method,
    );
    tlog!("  [timing] initial commit (T): {:.2?}", t_step.elapsed());
    let root_0 = wtns_0.tree.root().expect("non-empty tree");
    fs.absorb_bytes(&root_0.root);

    // Step 2: Partial evaluation with U-typed challenges.
    // Fuse T→U promotion into the first fold step (like Julia) to avoid
    // allocating a full-size T→U copy. Only half-size U buffer needed.
    let partial_evals_0: Vec<U> = (0..config.initial_k).map(|_| fs.squeeze()).collect();

    let t_step = std::time::Instant::now();
    let f = crate::multilinear_poly::partial_eval_mixed::<T, U>(poly, &partial_evals_0);
    tlog!(
        "  [timing] partial_eval_mixed ({}→{}): {:.2?}",
        poly.len(),
        f.evals.len(),
        t_step.elapsed()
    );

    // Step 3: First recursive commit of the folded polynomial (now U-typed).
    let (dim1_msg, dim1_rows) = config.dims[0];
    let wtns_1 = ligero_commit::<U, H>(
        &f.evals,
        dim1_msg,
        dim1_rows,
        &config.recursive_rs[0],
        hash_method,
        EncodeMethod::Cpu,
    );
    let root_1 = wtns_1.tree.root().expect("non-empty tree");
    let mut recursive_roots = vec![root_1.clone()];
    fs.absorb_bytes(&root_1.root);

    // Step 4: Query the initial commitment.
    let init_block_len = config.initial_rs.block_length();
    let queries_0 = get_distinct_queries::<U>(&mut fs, init_block_len, num_queries);
    let alpha: U = fs.squeeze();

    // sks_vks in T (the data field) for the initial RS basis.
    // Julia: sks_vks = eval_sk_at_vks(2^f.n, T)
    let sks_vks_init = eval_sk_at_vks::<T>(1 << f.n);

    // Opened rows from wtns_0 are T-typed.
    let opened_rows_0_t: Vec<Vec<T>> = queries_0
        .iter()
        .map(|&q| wtns_0.row(q - 1).to_vec())
        .collect();
    let proof_0 = wtns_0.tree.prove(&queries_0);

    let initial_opened_rows: Vec<Vec<u8>> = rows_to_bytes_from_t(&opened_rows_0_t);
    let initial_merkle_proof = proof_0;

    // Step 5: Build U-typed basis polynomial from T-typed opened rows.
    // induce_sumcheck_poly_parallel handles the T→U embedding internally
    // via the dot product: row_T · gr_U requires embedding each T element.
    let t_step = std::time::Instant::now();
    let (basis_poly, enforced_sum) = induce_sumcheck_poly_parallel_mixed::<T, U>(
        f.n,
        &sks_vks_init,
        &opened_rows_0_t,
        &partial_evals_0,
        &queries_0,
        alpha,
    );
    tlog!(
        "  [timing] induce_sumcheck_poly (n={}): {:.2?}",
        f.n,
        t_step.elapsed()
    );
    let (mut sc_prover, s1) =
        SumcheckProverInstance::new(f.clone(), MultiLinearPoly::new(basis_poly), enforced_sum);
    fs.absorb_triple(s1.e0, s1.e1, s1.e2);

    // Step 6: Recursive steps.
    let mut wtns_prev = wtns_1;
    let mut recursive_proofs = Vec::new();

    for i in 0..config.recursive_steps {
        let t_step = std::time::Instant::now();
        // Sumcheck folds — all in U.
        let mut level_rs = Vec::with_capacity(config.ks[i]);
        for _ in 0..config.ks[i] {
            let ri: U = fs.squeeze();
            let si = sc_prover.fold(ri);
            fs.absorb_triple(si.e0, si.e1, si.e2);
            level_rs.push(ri);
        }
        tlog!(
            "  [timing] recursive step {} — sumcheck folds (k={}): {:.2?}",
            i,
            config.ks[i],
            t_step.elapsed()
        );

        if i == config.recursive_steps - 1 {
            // Final step: send yr (U-typed) + open last commitment (U-typed).
            let yr = sc_prover.f.evals.clone();
            for v in &yr {
                fs.absorb(*v);
            }

            let queries = get_distinct_queries::<U>(&mut fs, wtns_prev.num_rows, num_queries);
            let opened_rows: Vec<Vec<U>> = queries
                .iter()
                .map(|&q| wtns_prev.row(q - 1).to_vec())
                .collect();
            let mproof = wtns_prev.tree.prove(&queries);

            return LigeritoProof {
                initial_root: root_0,
                initial_opened_rows,
                initial_merkle_proof,
                recursive_roots,
                recursive_proofs,
                final_proof: FinalProof {
                    yr,
                    opened_rows,
                    merkle_proof: mproof,
                },
                sumcheck_transcript: sc_prover.transcript,
            };
        }

        // Non-final: commit next level (U-typed).
        let t_step = std::time::Instant::now();
        let (next_msg, next_rows) = config.dims[i + 1];
        let wtns_next = ligero_commit::<U, H>(
            &sc_prover.f.evals,
            next_msg,
            next_rows,
            &config.recursive_rs[i + 1],
            hash_method,
            EncodeMethod::Cpu,
        );
        let root_next = wtns_next.tree.root().expect("non-empty tree");
        recursive_roots.push(root_next.clone());
        fs.absorb_bytes(&root_next.root);
        tlog!(
            "  [timing] recursive step {} — commit (U): {:.2?}",
            i,
            t_step.elapsed()
        );

        // Open U-typed rows of the previous commitment.
        let queries = get_distinct_queries::<U>(&mut fs, wtns_prev.num_rows, num_queries);
        let alpha_i: U = fs.squeeze();

        // sks_vks in U for recursive levels (Julia: eval_sk_at_vks(2^n, U)).
        let sks_vks_i = eval_sk_at_vks::<U>(1 << sc_prover.f.n);
        let opened_rows: Vec<Vec<U>> = queries
            .iter()
            .map(|&q| wtns_prev.row(q - 1).to_vec())
            .collect();
        let mproof = wtns_prev.tree.prove(&queries);
        recursive_proofs.push(RecursiveProof {
            opened_rows: opened_rows.clone(),
            merkle_proof: mproof,
        });

        // Build U-typed basis polynomial (same-type, no mixed embedding).
        let t_step = std::time::Instant::now();
        let (new_basis, new_sum) = induce_sumcheck_poly_parallel(
            sc_prover.f.n,
            &sks_vks_i,
            &opened_rows,
            &level_rs,
            &queries,
            alpha_i,
        );
        tlog!(
            "  [timing] recursive step {} — induce_sumcheck (n={}): {:.2?}",
            i,
            sc_prover.f.n,
            t_step.elapsed()
        );

        let gl_i = sc_prover.introduce_new(MultiLinearPoly::new(new_basis), new_sum);
        fs.absorb_triple(gl_i.e0, gl_i.e1, gl_i.e2);

        let beta: U = fs.squeeze();
        sc_prover.glue(beta);

        wtns_prev = wtns_next;
    }

    unreachable!("loop should have returned in the final step");
}

/// Generate `count` distinct random queries in [1, n] from the transcript.
fn get_distinct_queries<T: BinaryElem>(fs: &mut Transcript, n: usize, count: usize) -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    let mut queries = Vec::with_capacity(count);
    while queries.len() < count {
        let v: T = fs.squeeze();
        let q = (v.to_u128() as usize % n) + 1;
        if seen.insert(q) {
            queries.push(q);
        }
    }
    queries.sort();
    queries
}

// =====================================================================
// Recursive verifier
// =====================================================================

/// Verify a Ligerito recursive proof.
///
/// Replays the Fiat-Shamir transcript, verifies all Merkle proofs,
/// checks the sumcheck transcript, and performs the final consistency
/// check between the oracle polynomial and the accumulated basis.
///
/// Returns `true` if the proof is valid.
fn rows_to_bytes_from_t<T: BinaryElem>(rows: &[Vec<T>]) -> Vec<Vec<u8>> {
    let elem_sz = std::mem::size_of::<T>();
    rows.iter()
        .map(|row| {
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * elem_sz)
            };
            bytes.to_vec()
        })
        .collect()
}

/// Serialize opened rows to byte vectors for Merkle verification.
fn rows_to_bytes<T: BinaryElem>(rows: &[Vec<T>]) -> Vec<Vec<u8>> {
    let elem_sz = std::mem::size_of::<T>();
    rows.iter()
        .map(|row| {
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * elem_sz)
            };
            bytes.to_vec()
        })
        .collect()
}

/// Verify a Ligerito recursive proof.
///
/// Replays the Fiat-Shamir transcript, verifies all Merkle proofs,
/// checks the sumcheck transcript, and performs the final consistency
/// check between the oracle polynomial and the accumulated basis.
///
/// Returns `true` if the proof is valid.
pub fn recursive_verifier<T, U, H>(
    config: &VerifierConfig,
    proof: &LigeritoProof<U>,
    num_queries: usize,
    inv_rate: usize,
) -> bool
where
    T: BinaryElem + Send + Sync + 'static,
    U: BinaryElem + Send + Sync + 'static + From<T>,
    H: MerkleHasher,
{
    let mut fs = Transcript::from_u64(0x4C4947_4552_4954_4F);

    // Step 1: Absorb initial commitment root.
    fs.absorb_bytes(&proof.initial_root.root);

    // Step 2: Squeeze partial evaluation challenges.
    let partial_evals_0: Vec<U> = (0..config.initial_k).map(|_| fs.squeeze()).collect();

    // Step 3: Absorb first recursive commitment root.
    assert!(
        !proof.recursive_roots.is_empty(),
        "need at least one recursive root"
    );
    fs.absorb_bytes(&proof.recursive_roots[0].root);

    // Step 4: Query the initial commitment and verify Merkle proof.
    let init_block_len = (1usize << config.initial_log_msg_cols) * inv_rate;
    let queries_0 = get_distinct_queries::<U>(&mut fs, init_block_len, num_queries);
    let alpha: U = fs.squeeze();

    let init_depth = (init_block_len as f64).log2().ceil() as usize;
    assert!(
        MerkleTree::<H>::verify(
            &proof.initial_root,
            &proof.initial_merkle_proof,
            init_depth,
            &proof.initial_opened_rows,
            &queries_0
        ),
        "initial Merkle proof verification failed"
    );

    // Step 5: Compute enforced sum from opened rows (verifier-side).
    // Parse T-typed bytes back to T elements, then embed to U for dot product.
    let sks_vks_init = eval_sk_at_vks::<T>(1 << config.initial_log_msg_cols);
    let sks_vks_init_u: Vec<U> = sks_vks_init.iter().map(|&t| U::from(t)).collect();
    let gr = evaluate_lagrange_basis(&partial_evals_0);
    let elem_t_sz = std::mem::size_of::<T>();

    let mut alpha_pows = vec![U::zero(); queries_0.len()];
    if !alpha_pows.is_empty() {
        alpha_pows[0] = U::one();
        for i in 1..alpha_pows.len() {
            alpha_pows[i] = alpha_pows[i - 1] * alpha;
        }
    }

    let mut enforced_sum = U::zero();
    for (i, row_bytes) in proof.initial_opened_rows.iter().enumerate() {
        let n_elems = row_bytes.len() / elem_t_sz;
        let row_t: &[T] =
            unsafe { std::slice::from_raw_parts(row_bytes.as_ptr() as *const T, n_elems) };
        let dot: U = row_t
            .iter()
            .zip(gr.iter())
            .map(|(&r, &g)| U::from(r) * g)
            .fold(U::zero(), |a, v| a + v);
        enforced_sum = enforced_sum + dot * alpha_pows[i];
    }

    // Step 6: Initialize sumcheck verifier with the transcript.
    // Use the existing SumcheckVerifierInstance with a lazily-evaluated basis.
    // Build the initial basis polynomial from sks_vks and queries.
    let initial_basis = induce_basis_poly_from_queries(
        config.initial_log_msg_cols,
        &sks_vks_init_u,
        &queries_0,
        alpha,
        |q| U::from(T::from_u128(q as u128)),
    );
    let (mut sc_verifier, g1) = SumcheckVerifierInstance::new(
        MultiLinearPoly::new(initial_basis),
        enforced_sum,
        proof.sumcheck_transcript.clone(),
    );
    fs.absorb_triple(g1.e0, g1.e1, g1.e2);

    // Step 7: Recursive steps.
    for i in 0..config.recursive_steps {
        let mut level_rs = Vec::with_capacity(config.ks[i]);
        for _ in 0..config.ks[i] {
            let ri: U = fs.squeeze();
            let si = sc_verifier.fold(ri);
            fs.absorb_triple(si.e0, si.e1, si.e2);
            level_rs.push(ri);
        }

        let root = &proof.recursive_roots[i];

        if i == config.recursive_steps - 1 {
            // Final step: verify yr + final Merkle proof.
            for v in &proof.final_proof.yr {
                fs.absorb(*v);
            }

            let block_len = (1usize << config.log_dims[i]) * inv_rate;
            let queries = get_distinct_queries::<U>(&mut fs, block_len, num_queries);

            let depth = (block_len as f64).log2().ceil() as usize;
            let final_leaves = rows_to_bytes(&proof.final_proof.opened_rows);
            assert!(
                MerkleTree::<H>::verify(
                    root,
                    &proof.final_proof.merkle_proof,
                    depth,
                    &final_leaves,
                    &queries
                ),
                "final Merkle proof verification failed"
            );

            // verify_ligero: check each opened row is consistent with yr.
            let yr = &proof.final_proof.yr;
            let n_yr = yr.len();
            let gr_final = evaluate_lagrange_basis(&level_rs);
            let sks_vks_final = eval_sk_at_vks::<U>(n_yr);
            let mut sks_x = vec![U::zero(); sks_vks_final.len()];
            let mut basis = vec![U::zero(); n_yr];
            for (j, row) in proof.final_proof.opened_rows.iter().enumerate() {
                let dot: U = row
                    .iter()
                    .zip(gr_final.iter())
                    .map(|(&r, &g)| r * g)
                    .fold(U::zero(), |a, v| a + v);
                let qf = U::from_u128((queries[j] - 1) as u128);
                evaluate_scaled_basis_inplace(&mut sks_x, &mut basis, &sks_vks_final, qf, U::one());
                let e: U = yr
                    .iter()
                    .zip(basis.iter())
                    .map(|(&y, &b)| y * b)
                    .fold(U::zero(), |a, v| a + v);
                assert_eq!(e, dot, "verify_ligero failed at query {}", j);
            }

            // Final sumcheck check.
            let final_r: U = fs.squeeze();
            let f = MultiLinearPoly::new(yr.clone());
            let f_eval = f.partial_eval(&[final_r]).evals;
            return sc_verifier.verify_partial(final_r, &f_eval);
        }

        // Non-final: verify recursive Merkle proof.
        fs.absorb_bytes(&proof.recursive_roots[i + 1].root);

        let block_len = (1usize << config.log_dims[i]) * inv_rate;
        let queries = get_distinct_queries::<U>(&mut fs, block_len, num_queries);
        let alpha_i: U = fs.squeeze();

        let rp = &proof.recursive_proofs[i];
        let depth = (block_len as f64).log2().ceil() as usize;
        let rp_leaves = rows_to_bytes(&rp.opened_rows);
        assert!(
            MerkleTree::<H>::verify(root, &rp.merkle_proof, depth, &rp_leaves, &queries),
            "recursive Merkle proof {} verification failed",
            i
        );

        // Compute enforced sum for this level.
        let sks_vks_i = eval_sk_at_vks::<U>(1 << config.log_dims[i]);
        let gr_i = evaluate_lagrange_basis(&level_rs);

        let mut alpha_pows_i = vec![U::zero(); queries.len()];
        if !alpha_pows_i.is_empty() {
            alpha_pows_i[0] = U::one();
            for j in 1..alpha_pows_i.len() {
                alpha_pows_i[j] = alpha_pows_i[j - 1] * alpha_i;
            }
        }

        let mut enforced_sum_i = U::zero();
        for (j, row) in rp.opened_rows.iter().enumerate() {
            let dot: U = row
                .iter()
                .zip(gr_i.iter())
                .map(|(&r, &g)| r * g)
                .fold(U::zero(), |a, v| a + v);
            enforced_sum_i = enforced_sum_i + dot * alpha_pows_i[j];
        }

        // Build basis poly for this level and introduce into sumcheck.
        let new_basis = induce_basis_poly_from_queries(
            config.log_dims[i],
            &sks_vks_i,
            &queries,
            alpha_i,
            |q| U::from_u128(q as u128),
        );
        let gl_i = sc_verifier.introduce_new(MultiLinearPoly::new(new_basis), enforced_sum_i);
        fs.absorb_triple(gl_i.e0, gl_i.e1, gl_i.e2);

        let beta: U = fs.squeeze();
        sc_verifier.glue(beta);
    }

    unreachable!("loop should have returned in the final step");
}

/// Build a basis polynomial from queries (verifier-side).
/// Same as the prover's `induce_sumcheck_poly_parallel` but only builds the
/// basis poly, not the enforced sum (which the verifier computes from opened rows).
fn induce_basis_poly_from_queries<U: BinaryElem>(
    log_n: usize,
    sks_vks: &[U],
    queries: &[usize],
    alpha: U,
    embed_query: impl Fn(usize) -> U,
) -> Vec<U> {
    let n = 1usize << log_n;
    let mut alpha_pows = vec![U::zero(); queries.len()];
    if !alpha_pows.is_empty() {
        alpha_pows[0] = U::one();
        for i in 1..alpha_pows.len() {
            alpha_pows[i] = alpha_pows[i - 1] * alpha;
        }
    }

    let mut basis = vec![U::zero(); n];
    let mut local_basis = vec![U::zero(); n];
    let mut local_sks_x = vec![U::zero(); sks_vks.len()];

    for (i, &query) in queries.iter().enumerate() {
        let qf = embed_query(query - 1);
        evaluate_scaled_basis_inplace(
            &mut local_sks_x,
            &mut local_basis,
            sks_vks,
            qf,
            alpha_pows[i],
        );
        for (b, &l) in basis.iter_mut().zip(local_basis.iter()) {
            *b = *b + l;
        }
    }

    basis
}

// =====================================================================
// Tests
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;
    use crate::merkle_tree::Sha256Hasher;
    use rand::{RngExt, SeedableRng};

    fn make_config_tiny() -> ProverConfig<BinaryElem32, BinaryElem32> {
        let inv_rate = 2;
        ProverConfig {
            recursive_steps: 1,
            initial_dims: (1 << 6, 1 << 2), // 64 msg_cols × 4 rows = 256 total
            dims: vec![(1 << 4, 1 << 2)],   // 16 msg_cols × 4 rows after 2 folds
            initial_k: 2,
            ks: vec![2],
            initial_rs: ReedSolomonEncoding::new(1 << 6, (1 << 6) * inv_rate),
            recursive_rs: vec![ReedSolomonEncoding::new(1 << 4, (1 << 4) * inv_rate)],
        }
    }

    #[test]
    fn test_recursive_prover_tiny() {
        let config = make_config_tiny();
        let n = 1 << 8; // 256 elements
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &config,
            &poly,
            4,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );

        println!("Recursive proof (tiny):");
        println!("  transcript entries: {}", proof.sumcheck_transcript.len());
        println!("  recursive commitments: {}", proof.recursive_roots.len());
        println!("  final yr length: {}", proof.final_proof.yr.len());
        println!("  proof size: {} bytes", proof.size_bytes());
        assert!(proof.sumcheck_transcript.len() > 0);
        assert_eq!(proof.recursive_roots.len(), 1);
    }

    fn make_config_20() -> ProverConfig<BinaryElem32, BinaryElem32> {
        let inv_rate = 2;
        ProverConfig {
            recursive_steps: 1,
            initial_dims: (1 << 16, 1 << 4),
            dims: vec![(1 << 12, 1 << 4)],
            initial_k: 4,
            ks: vec![4],
            initial_rs: ReedSolomonEncoding::new(1 << 16, (1 << 16) * inv_rate),
            recursive_rs: vec![ReedSolomonEncoding::new(1 << 12, (1 << 12) * inv_rate)],
        }
    }

    #[test]
    fn test_recursive_prover_config_20() {
        let config = make_config_20();
        let n = 1 << 20;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let t0 = std::time::Instant::now();
        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &config,
            &poly,
            148,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );
        let elapsed = t0.elapsed();

        println!("Recursive Ligerito proof (config_20, 2^20):");
        println!("  prover time: {:.2?}", elapsed);
        println!("  transcript entries: {}", proof.sumcheck_transcript.len());
        println!("  recursive commitments: {}", proof.recursive_roots.len());
        println!("  final yr length: {}", proof.final_proof.yr.len());
        println!(
            "  proof size: {} bytes ({:.2} KB)",
            proof.size_bytes(),
            proof.size_bytes() as f64 / 1024.0
        );
        assert!(proof.sumcheck_transcript.len() > 0);
    }

    fn make_config_23() -> ProverConfig<BinaryElem32, BinaryElem32> {
        let inv_rate = 2;
        ProverConfig {
            recursive_steps: 2,
            initial_dims: (1 << 19, 1 << 4),
            dims: vec![(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
            initial_k: 4,
            ks: vec![4, 4],
            initial_rs: ReedSolomonEncoding::new(1 << 19, (1 << 19) * inv_rate),
            recursive_rs: vec![
                ReedSolomonEncoding::new(1 << 15, (1 << 15) * inv_rate),
                ReedSolomonEncoding::new(1 << 11, (1 << 11) * inv_rate),
            ],
        }
    }

    #[test]
    fn test_recursive_prover_config_23() {
        let config = make_config_23();
        let n = 1 << 23;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let t0 = std::time::Instant::now();
        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &config,
            &poly,
            148,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );
        let elapsed = t0.elapsed();

        println!("Recursive Ligerito proof (config_23, 2^23):");
        println!("  prover time: {:.2?}", elapsed);
        println!("  transcript entries: {}", proof.sumcheck_transcript.len());
        println!("  recursive commitments: {}", proof.recursive_roots.len());
        println!("  recursive proofs: {}", proof.recursive_proofs.len());
        println!("  final yr length: {}", proof.final_proof.yr.len());
        println!(
            "  proof size: {} bytes ({:.2} KB)",
            proof.size_bytes(),
            proof.size_bytes() as f64 / 1024.0
        );
        assert!(proof.sumcheck_transcript.len() > 0);
        assert_eq!(proof.recursive_roots.len(), 2);
        assert_eq!(proof.recursive_proofs.len(), 1);
    }

    fn make_config_30() -> ProverConfig<BinaryElem32, BinaryElem32> {
        let inv_rate = 2;
        ProverConfig {
            recursive_steps: 3,
            initial_dims: (1 << 23, 1 << 7),
            dims: vec![(1 << 19, 1 << 4), (1 << 15, 1 << 4), (1 << 11, 1 << 4)],
            initial_k: 7,
            ks: vec![4, 4, 4],
            initial_rs: ReedSolomonEncoding::new(1 << 23, (1 << 23) * inv_rate),
            recursive_rs: vec![
                ReedSolomonEncoding::new(1 << 19, (1 << 19) * inv_rate),
                ReedSolomonEncoding::new(1 << 15, (1 << 15) * inv_rate),
                ReedSolomonEncoding::new(1 << 11, (1 << 11) * inv_rate),
            ],
        }
    }

    #[test]
    #[ignore] // ~30-60s + 12+ GB RAM
    fn test_recursive_prover_config_30() {
        let config = make_config_30();
        let n = 1 << 30;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let t0 = std::time::Instant::now();
        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &config,
            &poly,
            148,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );
        let elapsed = t0.elapsed();

        println!("Recursive Ligerito proof (config_30, 2^30):");
        println!("  prover time: {:.2?}", elapsed);
        println!("  transcript entries: {}", proof.sumcheck_transcript.len());
        println!("  recursive commitments: {}", proof.recursive_roots.len());
        println!("  recursive proofs: {}", proof.recursive_proofs.len());
        println!("  final yr length: {}", proof.final_proof.yr.len());
        println!(
            "  proof size: {} bytes ({:.2} KB)",
            proof.size_bytes(),
            proof.size_bytes() as f64 / 1024.0
        );
        assert!(proof.sumcheck_transcript.len() > 0);
        assert_eq!(proof.recursive_roots.len(), 3);
        assert_eq!(proof.recursive_proofs.len(), 2);
    }

    fn make_verifier_config_tiny() -> VerifierConfig {
        VerifierConfig {
            recursive_steps: 1,
            initial_log_msg_cols: 6,
            log_dims: vec![4],
            initial_k: 2,
            ks: vec![2],
        }
    }

    fn make_verifier_config_20() -> VerifierConfig {
        VerifierConfig {
            recursive_steps: 1,
            initial_log_msg_cols: 16,
            log_dims: vec![12],
            initial_k: 4,
            ks: vec![4],
        }
    }

    fn make_verifier_config_23() -> VerifierConfig {
        VerifierConfig {
            recursive_steps: 2,
            initial_log_msg_cols: 19,
            log_dims: vec![15, 11],
            initial_k: 4,
            ks: vec![4, 4],
        }
    }

    #[test]
    fn test_prove_verify_tiny() {
        let prover_config = make_config_tiny();
        let verifier_config = make_verifier_config_tiny();
        let n = 1 << 8;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &prover_config,
            &poly,
            4,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );

        let ok = recursive_verifier::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &verifier_config,
            &proof,
            4,
            2,
        );
        assert!(ok, "verification failed for tiny config");
    }

    #[test]
    fn test_prove_verify_config_20() {
        let prover_config = make_config_20();
        let verifier_config = make_verifier_config_20();
        let n = 1 << 20;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &prover_config,
            &poly,
            148,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );

        let ok = recursive_verifier::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &verifier_config,
            &proof,
            148,
            2,
        );
        assert!(ok, "verification failed for config_20");
    }

    #[test]
    fn test_prove_verify_config_23() {
        let prover_config = make_config_23();
        let verifier_config = make_verifier_config_23();
        let n = 1 << 23;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &prover_config,
            &poly,
            148,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );

        let ok = recursive_verifier::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &verifier_config,
            &proof,
            148,
            2,
        );
        assert!(ok, "verification failed for config_23");
    }

    // ================================================================
    // Mixed-field (T=BinaryElem32, U=BinaryElem128) prove+verify tests
    // ================================================================

    use crate::binary_fields::BinaryElem128;

    fn make_mixed_config_tiny() -> ProverConfig<BinaryElem32, BinaryElem128> {
        let inv_rate = 2;
        ProverConfig {
            recursive_steps: 1,
            initial_dims: (1 << 6, 1 << 2),
            dims: vec![(1 << 4, 1 << 2)],
            initial_k: 2,
            ks: vec![2],
            initial_rs: ReedSolomonEncoding::new(1 << 6, (1 << 6) * inv_rate),
            recursive_rs: vec![ReedSolomonEncoding::new(1 << 4, (1 << 4) * inv_rate)],
        }
    }

    fn make_mixed_config_20() -> ProverConfig<BinaryElem32, BinaryElem128> {
        let inv_rate = 2;
        ProverConfig {
            recursive_steps: 1,
            initial_dims: (1 << 16, 1 << 4),
            dims: vec![(1 << 12, 1 << 4)],
            initial_k: 4,
            ks: vec![4],
            initial_rs: ReedSolomonEncoding::new(1 << 16, (1 << 16) * inv_rate),
            recursive_rs: vec![ReedSolomonEncoding::new(1 << 12, (1 << 12) * inv_rate)],
        }
    }

    fn make_mixed_config_23() -> ProverConfig<BinaryElem32, BinaryElem128> {
        let inv_rate = 2;
        ProverConfig {
            recursive_steps: 2,
            initial_dims: (1 << 19, 1 << 4),
            dims: vec![(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
            initial_k: 4,
            ks: vec![4, 4],
            initial_rs: ReedSolomonEncoding::new(1 << 19, (1 << 19) * inv_rate),
            recursive_rs: vec![
                ReedSolomonEncoding::new(1 << 15, (1 << 15) * inv_rate),
                ReedSolomonEncoding::new(1 << 11, (1 << 11) * inv_rate),
            ],
        }
    }

    #[test]
    fn test_prove_verify_mixed_tiny() {
        let prover_config = make_mixed_config_tiny();
        let verifier_config = make_verifier_config_tiny();
        let n = 1 << 8;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem128, Sha256Hasher>(
            &prover_config,
            &poly,
            4,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );

        let ok = recursive_verifier::<BinaryElem32, BinaryElem128, Sha256Hasher>(
            &verifier_config,
            &proof,
            4,
            2,
        );
        assert!(ok, "mixed-field verification failed for tiny config");
    }

    #[test]
    fn test_prove_verify_mixed_config_20() {
        let prover_config = make_mixed_config_20();
        let verifier_config = make_verifier_config_20();
        let n = 1 << 20;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem128, Sha256Hasher>(
            &prover_config,
            &poly,
            148,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );

        let ok = recursive_verifier::<BinaryElem32, BinaryElem128, Sha256Hasher>(
            &verifier_config,
            &proof,
            148,
            2,
        );
        assert!(ok, "mixed-field verification failed for config_20");
    }

    #[test]
    fn test_prove_verify_mixed_config_23() {
        let prover_config = make_mixed_config_23();
        let verifier_config = make_verifier_config_23();
        let n = 1 << 23;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem128, Sha256Hasher>(
            &prover_config,
            &poly,
            148,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );

        let ok = recursive_verifier::<BinaryElem32, BinaryElem128, Sha256Hasher>(
            &verifier_config,
            &proof,
            148,
            2,
        );
        assert!(ok, "mixed-field verification failed for config_23");
    }
}
