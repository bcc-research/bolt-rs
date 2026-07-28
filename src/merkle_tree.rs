//! Merkle tree for cryptographic commitments
//!
//! This module implements a Merkle tree with batched proofs, generic over
//! the hash function via the `MerkleHasher` trait. SHA-256 and Blake3
//! implementations are provided.

use rayon::prelude::*;
use std::marker::PhantomData;

/// Trait abstracting the hash function used by [`MerkleTree`].
///
/// Implementations must be `Send + Sync` so that tree construction can be
/// parallelised with Rayon.
pub trait MerkleHasher: Send + Sync + 'static {
    /// Hash a single leaf (arbitrary bytes → 32-byte digest).
    fn hash_leaf(data: &[u8]) -> [u8; 32];
    /// Hash two sibling nodes (each 32 bytes) → 32-byte digest.
    fn hash_siblings(left: &[u8], right: &[u8]) -> [u8; 32];
}

/// SHA-256 hasher for Merkle trees (using ring/BoringSSL assembly).
pub struct Sha256Hasher;

impl MerkleHasher for Sha256Hasher {
    #[inline]
    fn hash_leaf(data: &[u8]) -> [u8; 32] {
        let digest = ring::digest::digest(&ring::digest::SHA256, data);
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_ref());
        out
    }

    #[inline]
    fn hash_siblings(left: &[u8], right: &[u8]) -> [u8; 32] {
        let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
        ctx.update(left);
        ctx.update(right);
        let digest = ctx.finish();
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_ref());
        out
    }
}

/// Blake3 hasher for Merkle trees.
pub struct Blake3Hasher;

impl MerkleHasher for Blake3Hasher {
    #[inline]
    fn hash_leaf(data: &[u8]) -> [u8; 32] {
        blake3::hash(data).into()
    }

    #[inline]
    fn hash_siblings(left: &[u8], right: &[u8]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(left);
        hasher.update(right);
        hasher.finalize().into()
    }
}

/// Blake2s hasher for Merkle trees (256-bit output via `blake2` crate).
pub struct Blake2sHasher;

impl MerkleHasher for Blake2sHasher {
    #[inline]
    fn hash_leaf(data: &[u8]) -> [u8; 32] {
        use blake2::{Blake2s256, Digest};
        let mut h = Blake2s256::new();
        h.update(data);
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        arr
    }

    #[inline]
    fn hash_siblings(left: &[u8], right: &[u8]) -> [u8; 32] {
        use blake2::{Blake2s256, Digest};
        let mut h = Blake2s256::new();
        h.update(left);
        h.update(right);
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        arr
    }
}

/// Blake2b hasher for Merkle trees. `Blake2b` produces a 512-bit digest;
/// we truncate to the first 32 bytes to keep Merkle nodes 32-byte.
pub struct Blake2bHasher;

impl MerkleHasher for Blake2bHasher {
    #[inline]
    fn hash_leaf(data: &[u8]) -> [u8; 32] {
        use blake2::{Blake2b512, Digest};
        let mut h = Blake2b512::new();
        h.update(data);
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out[..32]);
        arr
    }

    #[inline]
    fn hash_siblings(left: &[u8], right: &[u8]) -> [u8; 32] {
        use blake2::{Blake2b512, Digest};
        let mut h = Blake2b512::new();
        h.update(left);
        h.update(right);
        let out = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out[..32]);
        arr
    }
}

/// Keccak-256 hasher (Ethereum-style, i.e. the pre-standardisation Keccak
/// with padding `0x01`, *not* FIPS-202 SHA3-256 which uses `0x06`).
pub struct Keccak256Hasher;

impl MerkleHasher for Keccak256Hasher {
    #[inline]
    fn hash_leaf(data: &[u8]) -> [u8; 32] {
        use sha3::{Digest, Keccak256};
        let mut h = Keccak256::new();
        h.update(data);
        h.finalize().into()
    }

    #[inline]
    fn hash_siblings(left: &[u8], right: &[u8]) -> [u8; 32] {
        use sha3::{Digest, Keccak256};
        let mut h = Keccak256::new();
        h.update(left);
        h.update(right);
        h.finalize().into()
    }
}

/// A complete Merkle tree stored as layers, generic over the hash function.
pub struct MerkleTree<H: MerkleHasher = Sha256Hasher> {
    /// Each layer is stored as a flat byte array (32 bytes per hash)
    layers: Vec<Vec<u8>>,
    _phantom: PhantomData<H>,
}

/// A Merkle root hash
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleRoot {
    pub root: [u8; 32],
}

/// A batched Merkle proof for multiple leaves
#[derive(Clone, Debug)]
pub struct MerkleProof {
    pub proof: Vec<Vec<u8>>,
}

impl MerkleProof {
    /// Size of the proof in bytes
    pub fn size(&self) -> usize {
        self.proof.iter().map(|p| p.len()).sum()
    }
}

impl<H: MerkleHasher> MerkleTree<H> {
    /// Build a Merkle tree from leaves
    /// Each leaf is hashed with the chosen hasher
    pub fn build<T: AsRef<[u8]> + Sync>(leaves: &[T]) -> Self {
        if leaves.is_empty() {
            return Self {
                layers: vec![],
                _phantom: PhantomData,
            };
        }

        let n = leaves.len();
        assert!(n.is_power_of_two(), "Number of leaves must be a power of 2");

        // Hash all leaves in parallel
        let leaf_hashes = hash_array::<H, T>(leaves);
        let mut layers = vec![leaf_hashes];

        let mut current_layer = &layers[0];
        let mut current_n = n;

        while current_n > 1 {
            let next_n = (current_n + 1) / 2;
            let next_layer = build_next_layer::<H>(current_layer, current_n);
            layers.push(next_layer);
            current_layer = layers.last().unwrap();
            current_n = next_n;
        }

        Self {
            layers,
            _phantom: PhantomData,
        }
    }

    /// Build a Merkle tree that handles odd numbers of elements
    pub fn build_odd<T: AsRef<[u8]> + Sync>(leaves: &[T]) -> Self {
        if leaves.is_empty() {
            return Self {
                layers: vec![],
                _phantom: PhantomData,
            };
        }

        let n = leaves.len();

        // Hash all leaves in parallel
        let leaf_hashes = hash_array::<H, T>(leaves);
        let mut layers = vec![leaf_hashes];

        let mut current_layer = &layers[0];
        let mut current_n = n;

        // Dummy hash - zeros
        let dummy_hash = [0u8; 32];

        while current_n > 1 {
            let next_n = (current_n + 1) / 2;
            let is_odd = current_n % 2 == 1;
            let next_layer =
                build_next_layer_odd::<H>(current_layer, current_n, is_odd, &dummy_hash);
            layers.push(next_layer);
            current_layer = layers.last().unwrap();
            current_n = next_n;
        }

        Self {
            layers,
            _phantom: PhantomData,
        }
    }

    /// Hash contiguous fixed-stride columns directly from a raw pointer.
    ///
    /// Each column is `col_byte_len` bytes starting at `base + i * col_byte_len`.
    /// Returns a flat `Vec<u8>` with 32 bytes per column.
    ///
    /// # Safety
    /// The caller must ensure that `base` points to at least `num_cols * col_byte_len`
    /// readable bytes.
    pub fn hash_columns(base: *const u8, num_cols: usize, col_byte_len: usize) -> Vec<u8> {
        let mut result = vec![0u8; 32 * num_cols];
        let num_threads = rayon::current_num_threads();
        let chunk_size = (num_cols + num_threads - 1) / num_threads;

        let base_addr = base as usize;

        result
            .par_chunks_mut(32 * chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let start = chunk_idx * chunk_size;
                let end = std::cmp::min(start + chunk_size, num_cols);
                let base = base_addr as *const u8;
                for i in start..end {
                    let col_bytes = unsafe {
                        std::slice::from_raw_parts(base.add(i * col_byte_len), col_byte_len)
                    };
                    let hash = H::hash_leaf(col_bytes);
                    let local = i - start;
                    chunk[local * 32..(local + 1) * 32].copy_from_slice(&hash);
                }
            });
        result
    }

    /// Build a Merkle tree from pre-computed leaf hashes, handling odd sizes.
    ///
    /// `leaf_hashes` must be a flat byte array with 32 bytes per leaf.
    pub fn build_odd_from_hashes(leaf_hashes: Vec<u8>, n: usize) -> Self {
        if n == 0 {
            return Self {
                layers: vec![],
                _phantom: PhantomData,
            };
        }

        let mut layers = vec![leaf_hashes];
        let mut current_layer = &layers[0];
        let mut current_n = n;

        let dummy_hash = [0u8; 32];

        while current_n > 1 {
            let next_n = (current_n + 1) / 2;
            let is_odd = current_n % 2 == 1;
            let next_layer =
                build_next_layer_odd::<H>(current_layer, current_n, is_odd, &dummy_hash);
            layers.push(next_layer);
            current_layer = layers.last().unwrap();
            current_n = next_n;
        }

        Self {
            layers,
            _phantom: PhantomData,
        }
    }

    /// Get the root of the tree
    pub fn root(&self) -> Option<MerkleRoot> {
        self.layers.last().map(|layer| {
            let mut root = [0u8; 32];
            root.copy_from_slice(&layer[..32]);
            MerkleRoot { root }
        })
    }

    /// Get the depth of the tree
    pub fn depth(&self) -> usize {
        if self.layers.is_empty() {
            0
        } else {
            self.layers.len() - 1
        }
    }

    /// Generate a batched Merkle proof for multiple leaves
    pub fn prove(&self, queries: &[usize]) -> MerkleProof {
        let mut proof = Vec::new();
        let depth = self.depth();

        let mut queries_buf: Vec<usize> = queries.iter().map(|q| q - 1).collect();
        let mut queries_cnt = queries_buf.len();

        for i in 0..depth {
            let current_layer = FlatLayerView(&self.layers[i]);
            queries_cnt =
                ith_layer_prove(&current_layer, queries_cnt, &mut queries_buf, &mut proof);
        }

        MerkleProof { proof }
    }

    /// Verify a batched Merkle proof
    pub fn verify<T: AsRef<[u8]>>(
        root: &MerkleRoot,
        proof: &MerkleProof,
        depth: usize,
        leaves: &[T],
        leaf_indices: &[usize],
    ) -> bool {
        let proof_elements = proof.proof.clone();

        // Hash the leaves
        let mut layer: Vec<Vec<u8>> = leaves
            .iter()
            .map(|leaf| H::hash_leaf(leaf.as_ref()).to_vec())
            .collect();
        let mut queries: Vec<usize> = leaf_indices.iter().map(|&i| i - 1).collect();

        let mut curr_cnt = queries.len();
        let mut proof_cnt = 0;

        for _ in 0..depth {
            let result = verify_ith_layer::<H>(
                &mut layer,
                &mut queries,
                curr_cnt,
                &proof_elements,
                proof_cnt,
            );
            curr_cnt = result.0;
            proof_cnt = result.1;
        }

        layer[0] == root.root
    }
}

/// Hash an array of leaves in parallel
fn hash_array<H: MerkleHasher, T: AsRef<[u8]> + Sync>(leaves: &[T]) -> Vec<u8> {
    let n = leaves.len();
    let mut result = vec![0u8; 32 * n];

    // Split into chunks for parallel processing
    let num_threads = rayon::current_num_threads();
    let chunk_size = (n + num_threads - 1) / num_threads;

    result
        .par_chunks_mut(32 * chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let start_idx = chunk_idx * chunk_size;
            let end_idx = std::cmp::min(start_idx + chunk_size, n);

            for i in start_idx..end_idx {
                let local_idx = i - start_idx;
                let hash = H::hash_leaf(leaves[i].as_ref());
                chunk[local_idx * 32..(local_idx + 1) * 32].copy_from_slice(&hash);
            }
        });

    result
}

/// Build the next layer of the tree
fn build_next_layer<H: MerkleHasher>(current_layer: &[u8], current_n: usize) -> Vec<u8> {
    let next_n = (current_n + 1) / 2;
    let mut next_layer = vec![0u8; 32 * next_n];

    let num_threads = rayon::current_num_threads();
    let chunk_size = (next_n + num_threads - 1) / num_threads;

    next_layer
        .par_chunks_mut(32 * chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let start_idx = chunk_idx * chunk_size;
            let end_idx = std::cmp::min(start_idx + chunk_size, next_n);

            for i in start_idx..end_idx {
                let local_idx = i - start_idx;
                let left_idx = 2 * i * 32;
                let right_idx = (2 * i + 1) * 32;

                let left = &current_layer[left_idx..left_idx + 32];
                let right = &current_layer[right_idx..right_idx + 32];
                let hash = H::hash_siblings(left, right);

                chunk[local_idx * 32..(local_idx + 1) * 32].copy_from_slice(&hash);
            }
        });

    next_layer
}

/// Build the next layer of the tree (handling odd sizes)
fn build_next_layer_odd<H: MerkleHasher>(
    current_layer: &[u8],
    current_n: usize,
    is_odd: bool,
    dummy_hash: &[u8; 32],
) -> Vec<u8> {
    let next_n = (current_n + 1) / 2;
    let mut next_layer = vec![0u8; 32 * next_n];

    let num_threads = rayon::current_num_threads();
    let chunk_size = (next_n + num_threads - 1) / num_threads;

    next_layer
        .par_chunks_mut(32 * chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let start_idx = chunk_idx * chunk_size;
            let end_idx = std::cmp::min(start_idx + chunk_size, next_n);

            for i in start_idx..end_idx {
                let local_idx = i - start_idx;

                let (left, right) = if is_odd && i == next_n - 1 {
                    // Last node with odd layer - hash with dummy
                    let left_idx = 2 * i * 32;
                    let left = &current_layer[left_idx..left_idx + 32];
                    (left, &dummy_hash[..])
                } else {
                    let left_idx = 2 * i * 32;
                    let right_idx = (2 * i + 1) * 32;
                    let left = &current_layer[left_idx..left_idx + 32];
                    let right = &current_layer[right_idx..right_idx + 32];
                    (left, right)
                };

                let hash = H::hash_siblings(left, right);
                chunk[local_idx * 32..(local_idx + 1) * 32].copy_from_slice(&hash);
            }
        });

    next_layer
}

/// View into a flat layer array
struct FlatLayerView<'a>(&'a [u8]);

static DUMMY_HASH: [u8; 32] = [0u8; 32];

impl<'a> FlatLayerView<'a> {
    fn get(&self, idx: usize) -> &[u8] {
        let start = idx * 32;
        if start + 32 <= self.0.len() {
            &self.0[start..start + 32]
        } else {
            &DUMMY_HASH
        }
    }
}

/// Process one layer for proof generation
fn ith_layer_prove(
    current_layer: &FlatLayerView,
    queries_len: usize,
    queries: &mut [usize],
    proof: &mut Vec<Vec<u8>>,
) -> usize {
    let mut next_queries_len = 0;
    let mut i = 0;

    while i < queries_len {
        let query = queries[i];
        let sibling = query ^ 1;

        queries[next_queries_len] = query >> 1;
        next_queries_len += 1;

        if i == queries_len - 1 {
            proof.push(current_layer.get(sibling).to_vec());
            break;
        }

        if query % 2 != 0 {
            proof.push(current_layer.get(sibling).to_vec());
            i += 1;
        } else {
            if i + 1 < queries_len && queries[i + 1] != sibling {
                proof.push(current_layer.get(sibling).to_vec());
                i += 1;
            } else if i + 1 < queries_len && queries[i + 1] == sibling {
                i += 2;
            } else {
                proof.push(current_layer.get(sibling).to_vec());
                i += 1;
            }
        }
    }

    next_queries_len
}

/// Verify one layer
fn verify_ith_layer<H: MerkleHasher>(
    layer: &mut Vec<Vec<u8>>,
    queries: &mut [usize],
    curr_cnt: usize,
    proof: &[Vec<u8>],
    mut proof_cnt: usize,
) -> (usize, usize) {
    let mut next_cnt = 0;
    let mut i = 0;

    while i < curr_cnt {
        let query = queries[i];
        let sibling = query ^ 1;

        queries[next_cnt] = query >> 1;
        next_cnt += 1;

        if i == curr_cnt - 1 {
            let pp = &proof[proof_cnt];
            proof_cnt += 1;
            if query % 2 != 0 {
                layer[next_cnt - 1] = H::hash_siblings(pp, &layer[i]).to_vec();
            } else {
                layer[next_cnt - 1] = H::hash_siblings(&layer[i], pp).to_vec();
            }
            break;
        }

        if query % 2 != 0 {
            let pp = &proof[proof_cnt];
            proof_cnt += 1;
            layer[next_cnt - 1] = H::hash_siblings(pp, &layer[i]).to_vec();
            i += 1;
        } else {
            if i + 1 < curr_cnt && queries[i + 1] != sibling {
                let pp = &proof[proof_cnt];
                proof_cnt += 1;
                layer[next_cnt - 1] = H::hash_siblings(&layer[i], pp).to_vec();
                i += 1;
            } else if i + 1 < curr_cnt && queries[i + 1] == sibling {
                layer[next_cnt - 1] = H::hash_siblings(&layer[i], &layer[i + 1]).to_vec();
                i += 2;
            } else {
                let pp = &proof[proof_cnt];
                proof_cnt += 1;
                layer[next_cnt - 1] = H::hash_siblings(&layer[i], pp).to_vec();
                i += 1;
            }
        }
    }

    (next_cnt, proof_cnt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_leaves() -> Vec<[u8; 32]> {
        (0..16u64)
            .map(|i| {
                let mut arr = [0u8; 32];
                arr[..8].copy_from_slice(&i.to_le_bytes());
                arr
            })
            .collect()
    }

    // --- SHA-256 tests ---

    #[test]
    fn test_merkle_tree_basic() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Sha256Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        assert_eq!(tree.depth(), 4);
        assert_eq!(root.root.len(), 32);
    }

    #[test]
    fn test_merkle_proof_single() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Sha256Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        let proof = tree.prove(&[1]);
        let verified =
            MerkleTree::<Sha256Hasher>::verify(&root, &proof, tree.depth(), &[leaves[0]], &[1]);
        assert!(verified);
    }

    #[test]
    fn test_merkle_proof_batched() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Sha256Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        let indices = vec![1, 3, 7, 12];
        let queried_leaves: Vec<[u8; 32]> = indices.iter().map(|&i| leaves[i - 1]).collect();
        let proof = tree.prove(&indices);
        let verified = MerkleTree::<Sha256Hasher>::verify(
            &root,
            &proof,
            tree.depth(),
            &queried_leaves,
            &indices,
        );
        assert!(verified);
    }

    #[test]
    fn test_merkle_proof_invalid() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Sha256Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        let proof = tree.prove(&[1]);
        let wrong_leaf = [1u8; 32];
        let verified =
            MerkleTree::<Sha256Hasher>::verify(&root, &proof, tree.depth(), &[wrong_leaf], &[1]);
        assert!(!verified);
    }

    // --- Blake3 tests ---

    #[test]
    fn test_blake3_merkle_tree_basic() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Blake3Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        assert_eq!(tree.depth(), 4);
        assert_eq!(root.root.len(), 32);
    }

    #[test]
    fn test_blake3_merkle_proof_single() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Blake3Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        let proof = tree.prove(&[1]);
        let verified =
            MerkleTree::<Blake3Hasher>::verify(&root, &proof, tree.depth(), &[leaves[0]], &[1]);
        assert!(verified);
    }

    #[test]
    fn test_blake3_merkle_proof_batched() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Blake3Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        let indices = vec![1, 3, 7, 12];
        let queried_leaves: Vec<[u8; 32]> = indices.iter().map(|&i| leaves[i - 1]).collect();
        let proof = tree.prove(&indices);
        let verified = MerkleTree::<Blake3Hasher>::verify(
            &root,
            &proof,
            tree.depth(),
            &queried_leaves,
            &indices,
        );
        assert!(verified);
    }

    #[test]
    fn test_blake3_merkle_proof_invalid() {
        let leaves = make_leaves();
        let tree = MerkleTree::<Blake3Hasher>::build(&leaves);
        let root = tree.root().unwrap();

        let proof = tree.prove(&[1]);
        let wrong_leaf = [1u8; 32];
        let verified =
            MerkleTree::<Blake3Hasher>::verify(&root, &proof, tree.depth(), &[wrong_leaf], &[1]);
        assert!(!verified);
    }

    // --- Blake2s / Blake2b / Keccak256 smoke tests ---

    macro_rules! hash_family_tests {
        ($modname:ident, $hasher:ty) => {
            mod $modname {
                use super::*;

                #[test]
                fn basic() {
                    let leaves = make_leaves();
                    let tree = MerkleTree::<$hasher>::build(&leaves);
                    let root = tree.root().unwrap();
                    assert_eq!(tree.depth(), 4);
                    assert_eq!(root.root.len(), 32);
                }

                #[test]
                fn proof_batched_and_verify() {
                    let leaves = make_leaves();
                    let tree = MerkleTree::<$hasher>::build(&leaves);
                    let root = tree.root().unwrap();
                    let indices = vec![1, 3, 7, 12];
                    let queried: Vec<[u8; 32]> = indices.iter().map(|&i| leaves[i - 1]).collect();
                    let proof = tree.prove(&indices);
                    let ok = MerkleTree::<$hasher>::verify(
                        &root,
                        &proof,
                        tree.depth(),
                        &queried,
                        &indices,
                    );
                    assert!(ok);
                }

                #[test]
                fn proof_invalid_rejected() {
                    let leaves = make_leaves();
                    let tree = MerkleTree::<$hasher>::build(&leaves);
                    let root = tree.root().unwrap();
                    let proof = tree.prove(&[1]);
                    let wrong = [1u8; 32];
                    let ok =
                        MerkleTree::<$hasher>::verify(&root, &proof, tree.depth(), &[wrong], &[1]);
                    assert!(!ok);
                }
            }
        };
    }

    hash_family_tests!(blake2s_tests, Blake2sHasher);
    hash_family_tests!(blake2b_tests, Blake2bHasher);
    hash_family_tests!(keccak256_tests, Keccak256Hasher);

    // --- Cross-hasher: roots must all differ ---

    #[test]
    fn test_all_hashers_produce_distinct_roots() {
        let leaves = make_leaves();
        let roots = [
            MerkleTree::<Sha256Hasher>::build(&leaves)
                .root()
                .unwrap()
                .root,
            MerkleTree::<Blake3Hasher>::build(&leaves)
                .root()
                .unwrap()
                .root,
            MerkleTree::<Blake2sHasher>::build(&leaves)
                .root()
                .unwrap()
                .root,
            MerkleTree::<Blake2bHasher>::build(&leaves)
                .root()
                .unwrap()
                .root,
            MerkleTree::<Keccak256Hasher>::build(&leaves)
                .root()
                .unwrap()
                .root,
        ];
        for i in 0..roots.len() {
            for j in (i + 1)..roots.len() {
                assert_ne!(
                    roots[i], roots[j],
                    "hashers {} and {} produced the same root",
                    i, j
                );
            }
        }
    }
}
