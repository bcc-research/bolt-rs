//! Bolt-rs: A Rust implementation of sketch codes
//!
//! This library implements:
//! - Binary field arithmetic (BinaryFields)
//! - FFT over binary fields
//! - Reed-Solomon encoding
//! - Merkle tree commitments
//! - Expander codes
//! - Sketch codes
//! - Column-major matrix for cache-efficient operations

pub mod binary_fields;
pub mod fft;
pub mod reed_solomon;
pub mod merkle_tree;
pub mod cache_info;
pub mod expander;
pub mod sketch_code;
pub mod matrix;
pub mod raa;
pub mod brakedown;
pub mod extension_fields;
pub mod multilinear_poly;
pub mod sumcheck;
pub mod transcript;
pub mod ligerito_recursive;
pub mod tower128;

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
pub mod metal_gpu;

pub use binary_fields::{BinaryElem, BinaryElem8, BinaryElem32, BinaryElem128};
pub use fft::{fft, ifft, compute_twiddles};
pub use reed_solomon::ReedSolomonEncoding;
pub use merkle_tree::{
    MerkleTree, MerkleProof, MerkleHasher,
    Sha256Hasher, Blake3Hasher, Blake2sHasher, Blake2bHasher, Keccak256Hasher,
};
pub use matrix::ColMajorMatrix;
