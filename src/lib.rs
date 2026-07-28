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
pub mod brakedown;
pub mod cache_info;
pub mod expander;
pub mod extension_fields;
pub mod fft;
pub mod ligerito_recursive;
pub mod matrix;
pub mod merkle_tree;
pub mod multilinear_poly;
pub mod raa;
pub mod reed_solomon;
pub mod sketch_code;
pub mod sumcheck;
pub mod tower128;
pub mod transcript;

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
pub mod metal_gpu;

pub use binary_fields::{BinaryElem, BinaryElem128, BinaryElem32, BinaryElem8};
pub use fft::{compute_twiddles, fft, ifft};
pub use matrix::ColMajorMatrix;
pub use merkle_tree::{
    Blake2bHasher, Blake2sHasher, Blake3Hasher, Keccak256Hasher, MerkleHasher, MerkleProof,
    MerkleTree, Sha256Hasher,
};
pub use reed_solomon::ReedSolomonEncoding;
