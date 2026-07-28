//! Cross-verification tests with hardcoded test vectors.
//!
//! These tests pin the outputs of field arithmetic, FFT, Reed-Solomon,
//! expander encoding, and the full sketch code pipeline against known-good
//! values (originally verified against a Julia implementation).
//!
//! Each test includes both positive (correct value) and negative (wrong value
//! must not match) assertions.

use bolt_rs::binary_fields::{BinaryElem, BinaryElem128, BinaryElem32};
use bolt_rs::expander::ExpanderMatrix;
use bolt_rs::fft::{compute_twiddles, fft};
use bolt_rs::matrix::ColMajorMatrix;
use bolt_rs::merkle_tree::{Blake3Hasher, Sha256Hasher};
use bolt_rs::reed_solomon::reed_solomon;
use bolt_rs::sketch_code::{
    encode_poly_matrix_merkle_with_hasher, encode_poly_matrix_rs_with_params,
    poly_to_col_major_mat_transposed,
};

// ============================================================================
// Binary field operations (BinaryElem32)
// ============================================================================

#[test]
fn test_binary_field32_ops_known_vectors() {
    let a = BinaryElem32::from_u128(0xDEADBEEF);
    let b = BinaryElem32::from_u128(0xCAFEBABE);
    let c = BinaryElem32::from_u128(0x12345678);

    // Addition (XOR)
    assert_eq!(
        (a + b).to_u128(),
        340984913,
        "BinaryElem32 addition mismatch"
    );

    // Multiplication (carry-less multiply + mod reduce)
    assert_eq!(
        (a * b).to_u128(),
        2064229428,
        "BinaryElem32 multiplication mismatch"
    );

    // Inversion
    assert_eq!(
        c.inv().to_u128(),
        1130235962,
        "BinaryElem32 inversion mismatch"
    );

    // Verify inverse: c * c^{-1} == 1
    let c_inv = c.inv();
    assert_eq!((c * c_inv).to_u128(), 1, "c * inv(c) should be 1");
}

#[test]
fn test_binary_field32_ops_negative() {
    let a = BinaryElem32::from_u128(0xDEADBEEF);
    let b = BinaryElem32::from_u128(0xCAFEBABE);

    // Addition is NOT regular integer addition
    assert_ne!(
        (a + b).to_u128(),
        0xDEADBEEF_u128 + 0xCAFEBABE_u128,
        "GF(2^32) addition should not equal integer addition"
    );

    // Multiplication is NOT regular integer multiplication
    assert_ne!(
        (a * b).to_u128(),
        (0xDEADBEEF_u64 * 0xCAFEBABE_u64) as u128,
        "GF(2^32) multiplication should not equal integer multiplication"
    );

    // Wrong expected value must not match
    assert_ne!(
        (a * b).to_u128(),
        2064229429, // off by one
        "Should not match wrong multiplication value"
    );
}

// ============================================================================
// Binary field operations (BinaryElem128)
// ============================================================================

#[test]
fn test_binary_field128_ops_known_vectors() {
    let a = BinaryElem128::from_u128(0xDEADBEEFCAFEBABE_1234567890ABCDEF_u128);
    let b = BinaryElem128::from_u128(0xFEEDFACE_DEADBEEF_CAFEBABE_12345678_u128);

    assert_eq!(
        (a + b).to_u128(),
        42868984688736009624188422333956856727,
        "BinaryElem128 addition mismatch"
    );

    assert_eq!(
        (a * b).to_u128(),
        52658342761064931080396262012546418499,
        "BinaryElem128 multiplication mismatch"
    );
}

#[test]
fn test_binary_field128_ops_negative() {
    let a = BinaryElem128::from_u128(0xDEADBEEFCAFEBABE_1234567890ABCDEF_u128);
    let b = BinaryElem128::from_u128(0xFEEDFACE_DEADBEEF_CAFEBABE_12345678_u128);

    // Perturbing one input must change the output
    let a_perturbed = BinaryElem128::from_u128(a.to_u128() ^ 1);
    assert_ne!(
        (a_perturbed * b).to_u128(),
        (a * b).to_u128(),
        "Flipping one bit in input should change multiplication result"
    );

    // Wrong expected value must not match
    assert_ne!(
        (a * b).to_u128(),
        52658342761064931080396262012546418500, // off by one
        "Should not match wrong multiplication value"
    );
}

// ============================================================================
// FFT
// ============================================================================

#[test]
fn test_fft16_known_vectors() {
    let mut v: Vec<BinaryElem32> = (1..=16u32)
        .map(|x| BinaryElem32::from_u128(x as u128))
        .collect();

    let tw = compute_twiddles::<BinaryElem32>(4, BinaryElem32::zero());
    fft(&mut v, &tw, false);

    let output: Vec<u32> = v.iter().map(|x| x.to_u128() as u32).collect();
    let expected: Vec<u32> = vec![
        1, 3, 14, 8, 172, 128, 216, 248, 43224, 48192, 35872, 39264, 49680, 54048, 59968, 64176,
    ];

    assert_eq!(output, expected, "FFT n=16 output mismatch");
}

#[test]
fn test_fft16_negative() {
    let mut v: Vec<BinaryElem32> = (1..=16u32)
        .map(|x| BinaryElem32::from_u128(x as u128))
        .collect();

    let tw = compute_twiddles::<BinaryElem32>(4, BinaryElem32::zero());
    fft(&mut v, &tw, false);

    // FFT output should NOT be the identity (input unchanged)
    let input: Vec<u32> = (1..=16).collect();
    let output: Vec<u32> = v.iter().map(|x| x.to_u128() as u32).collect();
    assert_ne!(output, input, "FFT should transform the input");

    // Perturbing one input element should change the output
    let mut v2: Vec<BinaryElem32> = (1..=16u32)
        .map(|x| BinaryElem32::from_u128(x as u128))
        .collect();
    v2[0] = BinaryElem32::from_u128(999);
    fft(&mut v2, &tw, false);
    let output2: Vec<u32> = v2.iter().map(|x| x.to_u128() as u32).collect();
    assert_ne!(
        output, output2,
        "Changing one FFT input should change output"
    );
}

// ============================================================================
// Reed-Solomon
// ============================================================================

#[test]
fn test_reed_solomon_known_vectors() {
    let msg: Vec<BinaryElem32> = (1..=64u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0xABCD) as u128))
        .collect();

    let rs = reed_solomon::<BinaryElem32>(64, 128);
    let encoded = rs.encode(&msg);

    // First 4 elements (systematic: should be the message)
    let first4: Vec<u32> = encoded[..4].iter().map(|x| x.to_u128() as u32).collect();
    assert_eq!(
        first4,
        vec![43981, 87962, 131943, 175924],
        "RS first 4 mismatch"
    );

    // Last 4 elements (parity region)
    let last4: Vec<u32> = encoded[124..128]
        .iter()
        .map(|x| x.to_u128() as u32)
        .collect();
    assert_eq!(
        last4,
        vec![2677549249, 670441042, 3125502265, 267524332],
        "RS last 4 mismatch"
    );
}

#[test]
fn test_reed_solomon_negative() {
    let msg: Vec<BinaryElem32> = (1..=64u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0xABCD) as u128))
        .collect();

    let rs = reed_solomon::<BinaryElem32>(64, 128);
    let encoded = rs.encode(&msg);

    // Perturbing the message should change the encoding
    let mut msg2 = msg.clone();
    msg2[0] = BinaryElem32::from_u128(0);
    let encoded2 = rs.encode(&msg2);
    assert_ne!(
        encoded, encoded2,
        "Changing message should change RS encoding"
    );

    // Parity portion should not be all zeros
    let parity_nonzero = encoded[64..128].iter().any(|x| x.to_u128() != 0);
    assert!(parity_nonzero, "RS parity should be non-trivial");
}

// ============================================================================
// Full sketch code pipeline (expander + RS + Merkle)
//
// Uses seed=42 for the expander to make the test deterministic.
// ============================================================================

/// Helper: run the full sketch pipeline with deterministic parameters.
fn run_sketch_pipeline() -> (
    bolt_rs::matrix::ColMajorMatrix<BinaryElem32>,
    bolt_rs::merkle_tree::MerkleTree<Sha256Hasher>,
) {
    let m = 1024usize;
    let k = 4usize;
    let compression = 8usize;
    let degree = 4;
    let num_constraints = m / compression;

    let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        42,
    );
    let rs = reed_solomon::<BinaryElem32>(num_constraints, num_constraints * 2);

    let poly: Vec<BinaryElem32> = (1..=(k * m) as u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0x0A0B0C0D) as u128))
        .collect();

    let mut mat = poly_to_col_major_mat_transposed(&poly, m, k, compression);
    expander.encode_matrix_inner_product_naive(&mut mat);
    encode_poly_matrix_rs_with_params(&mut mat, expander.msg_len, expander.num_constraints(), &rs);
    let tree = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat);
    (mat, tree)
}

#[test]
fn test_sketch_pipeline_known_vectors() {
    let (mat, tree) = run_sketch_pipeline();

    // Verify specific matrix elements after full encode
    // Biregular expander construction
    assert_eq!(
        mat.get(0, 1024).to_u128(),
        747612508,
        "mat[0,1024] mismatch"
    );
    assert_eq!(
        mat.get(0, 1025).to_u128(),
        2921808587,
        "mat[0,1025] mismatch"
    );
    assert_eq!(
        mat.get(0, 1151).to_u128(),
        2312980407,
        "mat[0,1151] mismatch"
    );
    assert_eq!(
        mat.get(1, 1024).to_u128(),
        337770896,
        "mat[1,1024] mismatch"
    );
    assert_eq!(
        mat.get(3, 1279).to_u128(),
        2246794987,
        "mat[3,1279] mismatch"
    );

    let root = tree.root().expect("Merkle tree should have a root");
    let root_hex: String = root.root.iter().map(|b| format!("{:02x}", b)).collect();
    assert_eq!(
        root_hex, "4e7082a9f603c20d843255f479dc0a28905d82ab032fcb92945c4486b8fd2942",
        "Sketch code Merkle root (SHA-256) mismatch"
    );
}

#[test]
fn test_sketch_pipeline_deterministic() {
    // Running the same pipeline twice with the same seed must produce identical results
    let (mat1, tree1) = run_sketch_pipeline();
    let (mat2, tree2) = run_sketch_pipeline();

    let root1: String = tree1
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();
    let root2: String = tree2
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();
    assert_eq!(root1, root2, "Same seed should produce same Merkle root");

    // Check a few matrix values too
    assert_eq!(
        mat1.get(0, 1024),
        mat2.get(0, 1024),
        "Same seed should produce same matrix"
    );
    assert_eq!(
        mat1.get(3, 1279),
        mat2.get(3, 1279),
        "Same seed should produce same matrix"
    );
}

#[test]
fn test_sketch_pipeline_negative() {
    let (_, tree) = run_sketch_pipeline();
    let root_hex: String = tree
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();

    // Different seed must produce different results
    let m = 1024usize;
    let k = 4usize;
    let compression = 8usize;
    let num_constraints = m / compression;

    let expander2 =
        ExpanderMatrix::<BinaryElem32>::new_with_seed(m, 4, 4 * (m / num_constraints), 99); // different seed
    let rs2 = reed_solomon::<BinaryElem32>(num_constraints, num_constraints * 2);
    let poly: Vec<BinaryElem32> = (1..=(k * m) as u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0x0A0B0C0D) as u128))
        .collect();
    let mut mat2 = poly_to_col_major_mat_transposed(&poly, m, k, compression);
    expander2.encode_matrix_inner_product_naive(&mut mat2);
    encode_poly_matrix_rs_with_params(
        &mut mat2,
        expander2.msg_len,
        expander2.num_constraints(),
        &rs2,
    );
    let tree2 = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat2);
    let root_hex2: String = tree2
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();

    assert_ne!(
        root_hex, root_hex2,
        "Different expander seed should produce different Merkle root"
    );

    // Perturbing one polynomial coefficient should change the Merkle root
    let expander3 =
        ExpanderMatrix::<BinaryElem32>::new_with_seed(m, 4, 4 * (m / num_constraints), 42); // same seed as original
    let rs3 = reed_solomon::<BinaryElem32>(num_constraints, num_constraints * 2);
    let mut poly3: Vec<BinaryElem32> = (1..=(k * m) as u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0x0A0B0C0D) as u128))
        .collect();
    poly3[0] = BinaryElem32::from_u128(0xFFFFFFFF); // perturb
    let mut mat3 = poly_to_col_major_mat_transposed(&poly3, m, k, compression);
    expander3.encode_matrix_inner_product_naive(&mut mat3);
    encode_poly_matrix_rs_with_params(
        &mut mat3,
        expander3.msg_len,
        expander3.num_constraints(),
        &rs3,
    );
    let tree3 = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat3);
    let root_hex3: String = tree3
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();

    assert_ne!(
        root_hex, root_hex3,
        "Perturbing input polynomial should change Merkle root"
    );

    // Skipping expander step should change the Merkle root
    let expander4 =
        ExpanderMatrix::<BinaryElem32>::new_with_seed(m, 4, 4 * (m / num_constraints), 42);
    let rs4 = reed_solomon::<BinaryElem32>(num_constraints, num_constraints * 2);
    let poly4: Vec<BinaryElem32> = (1..=(k * m) as u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0x0A0B0C0D) as u128))
        .collect();
    let mut mat4 = poly_to_col_major_mat_transposed(&poly4, m, k, compression);
    // Skip expander, go straight to RS
    encode_poly_matrix_rs_with_params(
        &mut mat4,
        expander4.msg_len,
        expander4.num_constraints(),
        &rs4,
    );
    let tree4 = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat4);
    let root_hex4: String = tree4
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();

    assert_ne!(
        root_hex, root_hex4,
        "Skipping expander step should produce different Merkle root"
    );
}

// ============================================================================
// Expander-only tests (pinned parity output for future optimization validation)
//
// These tests pin the expander encode output (inner product)
// so that optimized implementations (SIMD, Metal GPU, LUT4, etc.) can be
// verified against these known-good values.
// ============================================================================

/// Build a deterministic test matrix: mat[row, col] = ((col*n + row + 1) * 0x0A0B0C0D) as GF(2^32)
fn build_test_matrix(n: usize, m: usize, m_total: usize) -> ColMajorMatrix<BinaryElem32> {
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, m_total);
    for col in 0..m {
        for row in 0..n {
            let val = ((col * n + row + 1) as u32).wrapping_mul(0x0A0B0C0D);
            mat.set(row, col, BinaryElem32::from_u128(val as u128));
        }
    }
    mat
}

/// Hash all parity values into a single u64 for compact comparison.
fn parity_hash(mat: &ColMajorMatrix<BinaryElem32>, m: usize, m_total: usize, n: usize) -> u64 {
    let mut h: u64 = 0;
    for col in m..m_total {
        for row in 0..n {
            let v = mat.get(row, col).to_u128() as u64;
            h = h.wrapping_mul(6364136223846793005).wrapping_add(1) ^ v;
        }
    }
    h
}

// --- m=256, n=8, compression=8, d=4, seed=42 ---

#[test]
fn test_expander_ip_m256_n8_d4() {
    let (m, n, compression, degree, seed) = (256, 8, 8, 4, 42u64);
    let num_constraints = m / compression;
    let m_total = m + num_constraints;

    let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        seed,
    );
    let mut mat = build_test_matrix(n, m, m_total);
    expander.encode_matrix_inner_product_naive(&mut mat);

    // Biregular construction: left-degree=4, right-degree=32
    assert_eq!(mat.get(0, 264).to_u128(), 3475766493, "ip mat[0,264]");
    assert_eq!(mat.get(4, 264).to_u128(), 2349594340, "ip mat[4,264]");
    assert_eq!(mat.get(0, 287).to_u128(), 1760849755, "ip mat[0,287]");
    assert_eq!(mat.get(7, 287).to_u128(), 3232602291, "ip mat[7,287]");
}

// --- m=1024, n=4, compression=8, d=4, seed=42 ---

#[test]
fn test_expander_ip_m1024_n4_d4() {
    let (m, n, compression, degree, seed) = (1024, 4, 8, 4, 42u64);
    let num_constraints = m / compression;
    let m_total = m + num_constraints;

    let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        seed,
    );
    let mut mat = build_test_matrix(n, m, m_total);
    expander.encode_matrix_inner_product_naive(&mut mat);

    assert_eq!(mat.get(0, 1032).to_u128(), 3057780765, "ip mat[0,1032]");
    assert_eq!(mat.get(2, 1032).to_u128(), 1079486425, "ip mat[2,1032]");
    assert_eq!(mat.get(0, 1151).to_u128(), 2724891252, "ip mat[0,1151]");
    assert_eq!(mat.get(3, 1151).to_u128(), 2775321854, "ip mat[3,1151]");
}

// --- m=1024, n=128, compression=8, d=8, seed=42 ---

#[test]
fn test_expander_ip_m1024_n128_d8() {
    let (m, n, compression, degree, seed) = (1024, 128, 8, 8, 42u64);
    let num_constraints = m / compression;
    let m_total = m + num_constraints;

    let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        seed,
    );
    let mut mat = build_test_matrix(n, m, m_total);
    expander.encode_matrix_inner_product_naive(&mut mat);

    // Biregular: left-degree=8, right-degree=64
    assert_eq!(mat.get(0, 1032).to_u128(), 52712179, "ip mat[0,1032]");
    assert_eq!(mat.get(64, 1032).to_u128(), 607926222, "ip mat[64,1032]");
    assert_eq!(mat.get(0, 1151).to_u128(), 3285305579, "ip mat[0,1151]");
    assert_eq!(mat.get(127, 1151).to_u128(), 2333191291, "ip mat[127,1151]");
}

// --- m=1024, n=128, compression=8, d=10, seed=42 ---

#[test]
fn test_expander_ip_m1024_n128_d10() {
    let (m, n, compression, degree, seed) = (1024, 128, 8, 10, 42u64);
    let num_constraints = m / compression;
    let m_total = m + num_constraints;

    let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        seed,
    );
    let mut mat = build_test_matrix(n, m, m_total);
    expander.encode_matrix_inner_product_naive(&mut mat);

    // Biregular: left-degree=10, right-degree=80
    assert_eq!(mat.get(0, 1032).to_u128(), 3648009609, "ip mat[0,1032]");
    assert_eq!(mat.get(64, 1032).to_u128(), 2052906387, "ip mat[64,1032]");
    assert_eq!(mat.get(0, 1151).to_u128(), 3680477061, "ip mat[0,1151]");
    assert_eq!(mat.get(127, 1151).to_u128(), 265593978, "ip mat[127,1151]");
}

// --- Expander negative tests ---

#[test]
fn test_expander_different_seed_differs() {
    let (m, n, compression, degree) = (1024, 128, 8, 8);
    let num_constraints = m / compression;
    let m_total = m + num_constraints;

    let expander1 = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        42,
    );
    let expander2 = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        99,
    );

    let mut mat1 = build_test_matrix(n, m, m_total);
    let mut mat2 = build_test_matrix(n, m, m_total);

    expander1.encode_matrix_inner_product_naive(&mut mat1);
    expander2.encode_matrix_inner_product_naive(&mut mat2);

    let hash1 = parity_hash(&mat1, m, m_total, n);
    let hash2 = parity_hash(&mat2, m, m_total, n);
    assert_ne!(
        hash1, hash2,
        "Different expander seeds should produce different parity"
    );
}

#[test]
fn test_expander_different_degree_differs() {
    let (m, n, compression, seed) = (1024, 128, 8, 42u64);
    let num_constraints = m / compression;
    let m_total = m + num_constraints;

    let expander_d8 =
        ExpanderMatrix::<BinaryElem32>::new_with_seed(m, 8, 8 * (m / num_constraints), seed);
    let expander_d10 =
        ExpanderMatrix::<BinaryElem32>::new_with_seed(m, 10, 10 * (m / num_constraints), seed);

    let mut mat1 = build_test_matrix(n, m, m_total);
    let mut mat2 = build_test_matrix(n, m, m_total);

    expander_d8.encode_matrix_inner_product_naive(&mut mat1);
    expander_d10.encode_matrix_inner_product_naive(&mut mat2);

    let hash1 = parity_hash(&mat1, m, m_total, n);
    let hash2 = parity_hash(&mat2, m, m_total, n);
    assert_ne!(
        hash1, hash2,
        "Different degrees should produce different parity"
    );
}

// ============================================================================
// Reed-Solomon pinned tests
//
// Pin RS encode outputs at multiple sizes so future optimizations can be
// validated.  Uses msg[i] = i * 0xABCD.
// ============================================================================

/// Hash all RS encoded elements into a single u64 for compact comparison.
fn rs_hash(encoded: &[BinaryElem32]) -> u64 {
    let mut h: u64 = 0;
    for v in encoded {
        let val = v.to_u128() as u64;
        h = h.wrapping_mul(6364136223846793005).wrapping_add(1) ^ val;
    }
    h
}

#[test]
fn test_rs_64_128_pinned() {
    let msg: Vec<BinaryElem32> = (1..=64u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0xABCD) as u128))
        .collect();
    let rs = reed_solomon::<BinaryElem32>(64, 128);
    let encoded = rs.encode(&msg);

    assert_eq!(rs_hash(&encoded), 894957624678786988, "RS(64,128) hash");
    assert_eq!(encoded[32].to_u128() as u32, 1451373, "RS(64,128) [32]");
    assert_eq!(encoded[63].to_u128() as u32, 2814784, "RS(64,128) [63]");
    assert_eq!(encoded[64].to_u128() as u32, 3555629062, "RS(64,128) [64]");
    assert_eq!(encoded[96].to_u128() as u32, 1697436849, "RS(64,128) [96]");
    assert_eq!(encoded[127].to_u128() as u32, 267524332, "RS(64,128) [127]");
}

#[test]
fn test_rs_128_256_pinned() {
    let msg: Vec<BinaryElem32> = (1..=128u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0xABCD) as u128))
        .collect();
    let rs = reed_solomon::<BinaryElem32>(128, 256);
    let encoded = rs.encode(&msg);

    assert_eq!(rs_hash(&encoded), 7727635547884770386, "RS(128,256) hash");
    assert_eq!(encoded[64].to_u128() as u32, 2858765, "RS(128,256) [64]");
    assert_eq!(encoded[127].to_u128() as u32, 5629568, "RS(128,256) [127]");
    assert_eq!(
        encoded[128].to_u128() as u32,
        1234788970,
        "RS(128,256) [128]"
    );
    assert_eq!(
        encoded[255].to_u128() as u32,
        3768491497,
        "RS(128,256) [255]"
    );
}

#[test]
fn test_rs_1024_2048_pinned() {
    let msg: Vec<BinaryElem32> = (1..=1024u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0xABCD) as u128))
        .collect();
    let rs = reed_solomon::<BinaryElem32>(1024, 2048);
    let encoded = rs.encode(&msg);

    assert_eq!(rs_hash(&encoded), 713932062261387722, "RS(1024,2048) hash");
    assert_eq!(
        encoded[512].to_u128() as u32,
        22562253,
        "RS(1024,2048) [512]"
    );
    assert_eq!(
        encoded[1023].to_u128() as u32,
        45036544,
        "RS(1024,2048) [1023]"
    );
    assert_eq!(
        encoded[1024].to_u128() as u32,
        788837677,
        "RS(1024,2048) [1024]"
    );
    assert_eq!(
        encoded[2047].to_u128() as u32,
        1291522926,
        "RS(1024,2048) [2047]"
    );
}

#[test]
fn test_rs_systematic_region() {
    // The systematic part of the encoded message should equal the original message
    let msg: Vec<BinaryElem32> = (1..=64u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0xABCD) as u128))
        .collect();
    let rs = reed_solomon::<BinaryElem32>(64, 128);
    let encoded = rs.encode(&msg);

    for i in 0..64 {
        assert_eq!(
            encoded[i].to_u128(),
            msg[i].to_u128(),
            "RS systematic region: encoded[{}] should equal msg[{}]",
            i,
            i
        );
    }
}

#[test]
fn test_rs_negative() {
    let msg: Vec<BinaryElem32> = (1..=64u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0xABCD) as u128))
        .collect();
    let rs = reed_solomon::<BinaryElem32>(64, 128);
    let encoded = rs.encode(&msg);

    // Wrong hash must not match
    assert_ne!(
        rs_hash(&encoded),
        894957624678786989,
        "RS hash should not match off-by-one"
    );

    // Perturbing message changes encoding
    let mut msg2 = msg.clone();
    msg2[0] = BinaryElem32::from_u128(0);
    let encoded2 = rs.encode(&msg2);
    assert_ne!(
        rs_hash(&encoded),
        rs_hash(&encoded2),
        "Different msg should produce different RS hash"
    );

    // Parity region is non-trivial
    let any_nonzero = encoded[64..128].iter().any(|x| x.to_u128() != 0);
    assert!(any_nonzero, "RS parity region should be non-trivial");
}

// ============================================================================
// Merkle tree pinned tests
//
// Pin Merkle root hashes for deterministic matrices with both SHA-256 and
// Blake3 hashers.
// ============================================================================

#[test]
fn test_merkle_small_matrix_sha256() {
    let (n, m) = (4, 8);
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, m);
    for col in 0..m {
        for row in 0..n {
            let val = ((col * n + row + 1) as u32).wrapping_mul(0x0A0B0C0D);
            mat.set(row, col, BinaryElem32::from_u128(val as u128));
        }
    }

    let tree = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat);
    let root = tree.root().expect("tree should have root");
    let hex: String = root.root.iter().map(|b| format!("{:02x}", b)).collect();
    assert_eq!(
        hex, "62d88c467157865967c67e11ddaef114dd477d583a7b7f82f4af2c004275e100",
        "Merkle SHA256 (4x8) root mismatch"
    );
}

#[test]
fn test_merkle_small_matrix_blake3() {
    let (n, m) = (4, 8);
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, m);
    for col in 0..m {
        for row in 0..n {
            let val = ((col * n + row + 1) as u32).wrapping_mul(0x0A0B0C0D);
            mat.set(row, col, BinaryElem32::from_u128(val as u128));
        }
    }

    let tree = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Blake3Hasher>(&mat);
    let root = tree.root().expect("tree should have root");
    let hex: String = root.root.iter().map(|b| format!("{:02x}", b)).collect();
    assert_eq!(
        hex, "8cb0bd353e0e8792b560417831d520ac60caf7a982079e2d7810cdd0bf6e8e10",
        "Merkle Blake3 (4x8) root mismatch"
    );
}

#[test]
fn test_merkle_large_matrix_sha256() {
    let (n, m) = (128, 128);
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, m);
    for col in 0..m {
        for row in 0..n {
            let val = ((col * n + row + 1) as u32).wrapping_mul(0x0A0B0C0D);
            mat.set(row, col, BinaryElem32::from_u128(val as u128));
        }
    }

    let tree = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat);
    let root = tree.root().expect("tree should have root");
    let hex: String = root.root.iter().map(|b| format!("{:02x}", b)).collect();
    assert_eq!(
        hex, "25e946e72ecec807a4f86cbdc3e1f665dadd584eebe251b337d7a11e13b57afb",
        "Merkle SHA256 (128x128) root mismatch"
    );
}

#[test]
fn test_merkle_large_matrix_blake3() {
    let (n, m) = (128, 128);
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, m);
    for col in 0..m {
        for row in 0..n {
            let val = ((col * n + row + 1) as u32).wrapping_mul(0x0A0B0C0D);
            mat.set(row, col, BinaryElem32::from_u128(val as u128));
        }
    }

    let tree = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Blake3Hasher>(&mat);
    let root = tree.root().expect("tree should have root");
    let hex: String = root.root.iter().map(|b| format!("{:02x}", b)).collect();
    assert_eq!(
        hex, "5cd30efa1c3d7c62f9dd61a368cc68481be3b221741746eee6ac8848839d80f2",
        "Merkle Blake3 (128x128) root mismatch"
    );
}

#[test]
fn test_merkle_pipeline_blake3() {
    // Same pipeline as test_sketch_pipeline_known_vectors but with Blake3
    let m = 1024usize;
    let k = 4usize;
    let compression = 8usize;
    let degree = 4;
    let num_constraints = m / compression;

    let expander = ExpanderMatrix::<BinaryElem32>::new_with_seed(
        m,
        degree,
        degree * (m / num_constraints),
        42,
    );
    let rs = reed_solomon::<BinaryElem32>(num_constraints, num_constraints * 2);

    let poly: Vec<BinaryElem32> = (1..=(k * m) as u32)
        .map(|i| BinaryElem32::from_u128(i.wrapping_mul(0x0A0B0C0D) as u128))
        .collect();

    let mut mat = poly_to_col_major_mat_transposed(&poly, m, k, compression);
    expander.encode_matrix_inner_product_naive(&mut mat);
    encode_poly_matrix_rs_with_params(&mut mat, expander.msg_len, expander.num_constraints(), &rs);
    let tree = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Blake3Hasher>(&mat);
    let root = tree.root().expect("tree should have root");
    let hex: String = root.root.iter().map(|b| format!("{:02x}", b)).collect();
    assert_eq!(
        hex, "e36fdcb5e298f1d5a52dc676baaeb1e23ef3445f2456a5b1ad14fc578e125e58",
        "Pipeline Blake3 Merkle root mismatch"
    );
}

#[test]
fn test_merkle_sha256_vs_blake3_differ() {
    let (n, m) = (4, 8);
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, m);
    for col in 0..m {
        for row in 0..n {
            let val = ((col * n + row + 1) as u32).wrapping_mul(0x0A0B0C0D);
            mat.set(row, col, BinaryElem32::from_u128(val as u128));
        }
    }

    let tree_sha = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat);
    let tree_b3 = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Blake3Hasher>(&mat);
    let hex_sha: String = tree_sha
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();
    let hex_b3: String = tree_b3
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();

    assert_ne!(
        hex_sha, hex_b3,
        "SHA-256 and Blake3 Merkle roots should differ"
    );
}

#[test]
fn test_merkle_data_change_changes_root() {
    let (n, m) = (4, 8);
    let mut mat1 = ColMajorMatrix::<BinaryElem32>::zeros(n, m);
    let mut mat2 = ColMajorMatrix::<BinaryElem32>::zeros(n, m);
    for col in 0..m {
        for row in 0..n {
            let val = ((col * n + row + 1) as u32).wrapping_mul(0x0A0B0C0D);
            mat1.set(row, col, BinaryElem32::from_u128(val as u128));
            mat2.set(row, col, BinaryElem32::from_u128(val as u128));
        }
    }
    // Perturb one element
    mat2.set(0, 0, BinaryElem32::from_u128(0xFFFFFFFF));

    let tree1 = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat1);
    let tree2 = encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat2);
    let hex1: String = tree1
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();
    let hex2: String = tree2
        .root()
        .unwrap()
        .root
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect();

    assert_ne!(
        hex1, hex2,
        "Changing one matrix element should change Merkle root"
    );
}

// ============================================================================
// RAA encoding cross-verification (against Julia implementation)
//
// Test vectors generated by Julia BinaryFields + RAA with deterministic
// inputs and permutations (JULIA_NUM_THREADS=1, ligerito-impl @ df97afe).
// ============================================================================

#[test]
fn test_raa_encode_cross_julia() {
    use bolt_rs::raa::raa_encode;

    let nrows = 4;
    let msg_len = 8;
    let q = 3;
    let ncols = msg_len * q; // 24

    // Deterministic data: mat[row, col] = col * nrows + row + 1 (matching Julia)
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
    for col in 0..msg_len {
        for row in 0..nrows {
            mat.set(row, col, BinaryElem32::from((col * nrows + row + 1) as u32));
        }
    }

    // Permutations (0-indexed): rotation by 7 and 13
    // Julia: pi1[j] = (j+7-1) % 24 + 1 → Rust: pi1[j] = (j+7) % 24
    let pi1: Vec<usize> = (0..ncols).map(|j| (j + 7) % ncols).collect();
    let pi2: Vec<usize> = (0..ncols).map(|j| (j + 13) % ncols).collect();

    let mut temp = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
    raa_encode(&mut mat, &mut temp, msg_len, q, &pi1, &pi2);

    // Verify against Julia output (1-indexed → 0-indexed: Julia mat[r,c] = Rust mat.get(r-1, c-1))
    assert_eq!(mat.get(0, 0).to_u128() as u32, 4, "mat[0,0]");
    assert_eq!(mat.get(1, 0).to_u128() as u32, 4, "mat[1,0]");
    assert_eq!(mat.get(2, 0).to_u128() as u32, 4, "mat[2,0]");
    assert_eq!(mat.get(3, 0).to_u128() as u32, 60, "mat[3,0]");
    assert_eq!(mat.get(0, 1).to_u128() as u32, 25, "mat[0,1]");
    assert_eq!(mat.get(1, 1).to_u128() as u32, 26, "mat[1,1]");
    assert_eq!(mat.get(2, 1).to_u128() as u32, 27, "mat[2,1]");
    assert_eq!(mat.get(3, 1).to_u128() as u32, 28, "mat[3,1]");
    assert_eq!(mat.get(0, 6).to_u128() as u32, 17, "mat[0,6]");
    assert_eq!(mat.get(1, 6).to_u128() as u32, 18, "mat[1,6]");
    assert_eq!(mat.get(2, 6).to_u128() as u32, 19, "mat[2,6]");
    assert_eq!(mat.get(3, 6).to_u128() as u32, 20, "mat[3,6]");
    assert_eq!(mat.get(0, 8).to_u128() as u32, 0, "mat[0,8]");
    assert_eq!(mat.get(3, 14).to_u128() as u32, 16, "mat[3,14]");
    assert_eq!(mat.get(0, 16).to_u128() as u32, 20, "mat[0,16]");
    assert_eq!(mat.get(3, 23).to_u128() as u32, 32, "mat[3,23]");

    // Verify entire columns against Julia
    let col0: Vec<u32> = (0..nrows).map(|r| mat.get(r, 0).to_u128() as u32).collect();
    assert_eq!(col0, vec![4, 4, 4, 60], "col 0");
    let col7: Vec<u32> = (0..nrows).map(|r| mat.get(r, 7).to_u128() as u32).collect();
    assert_eq!(col7, vec![12, 12, 12, 36], "col 7");
    let col23: Vec<u32> = (0..nrows)
        .map(|r| mat.get(r, 23).to_u128() as u32)
        .collect();
    assert_eq!(col23, vec![0, 0, 0, 32], "col 23");
}

#[test]
fn test_raa_encode_deterministic() {
    use bolt_rs::raa::{raa_encode, random_permutation};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let nrows = 16;
    let msg_len = 128;
    let q = 4;
    let ncols = msg_len * q;

    let encode_with_seed = |seed: u64| {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        for col in 0..msg_len {
            for row in 0..nrows {
                mat.set(row, col, rng.random());
            }
        }
        let pi1 = random_permutation(ncols, &mut rng);
        let pi2 = random_permutation(ncols, &mut rng);
        let mut temp = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        raa_encode(&mut mat, &mut temp, msg_len, q, &pi1, &pi2);
        mat
    };

    let mat1 = encode_with_seed(42);
    let mat2 = encode_with_seed(42);
    assert_eq!(
        mat1.as_slice(),
        mat2.as_slice(),
        "Same seed must produce same RAA encoding"
    );

    let mat3 = encode_with_seed(99);
    assert_ne!(
        mat1.as_slice(),
        mat3.as_slice(),
        "Different seed must produce different RAA encoding"
    );
}
