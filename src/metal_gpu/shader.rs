//! Embedded Metal Shading Language sources.

/// MSL source for the expander inner product kernel + RS FFT helpers.
pub const EXPANDER_INNER_PRODUCT_MSL: &str = include_str!("shaders/expander_inner_product.metal");

/// MSL source for merkle-leaf hash kernels. One kernel per hash family:
/// `hash_leaves_sha256`, `hash_leaves_blake2s`, `hash_leaves_blake2b`,
/// `hash_leaves_blake3`, `hash_leaves_keccak256`. Each kernel takes a
/// flat `num_cols × col_byte_len` byte buffer and writes `num_cols × 32`
/// bytes of digests to the output buffer.
pub const HASH_KERNELS_MSL: &str = include_str!("shaders/hash_kernels.metal");
