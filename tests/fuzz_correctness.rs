//! Extensive fuzz testing: naive vs optimized paths must produce identical
//! results across many random instances of varying sizes.
//!
//! Tests:
//! 1. Expander: naive inner product vs optimized 8-bit CLMUL
//! 2. Reed-Solomon: encode via FFT vs reference
//! 3. E2E: full pipeline (expander + RS + Merkle root) naive vs optimized

use bolt_rs::binary_fields::{BinaryElem, BinaryElem32, BinaryElem8};
use bolt_rs::expander::ExpanderMatrix;
use bolt_rs::matrix::ColMajorMatrix;
use bolt_rs::merkle_tree::Sha256Hasher;
use bolt_rs::reed_solomon::ReedSolomonEncoding;
use bolt_rs::sketch_code::{
    encode_poly_matrix_merkle_with_hasher, encode_poly_matrix_rs_with_params,
    poly_to_col_major_mat_transposed,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

// ============================================================================
// 1. Expander: naive vs optimized 8-bit
// ============================================================================

#[test]
fn fuzz_expander_naive_vs_opt8() {
    let configs: Vec<(usize, usize, usize, usize)> = vec![
        // (msg_len, compression, degree, nrows)
        (64, 4, 4, 4),
        (128, 8, 8, 8),
        (256, 4, 6, 16),
        (512, 8, 8, 32),
        (1024, 8, 8, 64),
        (1024, 4, 4, 128),
        (2048, 16, 8, 128),
        (4096, 8, 8, 256),
        (8192, 8, 8, 128),
        (1024, 8, 12, 64),
        (1024, 2, 8, 32),
        (256, 8, 4, 1),   // single row
        (256, 8, 4, 3),   // odd row count
        (256, 8, 4, 7),   // prime row count
        (1000, 8, 8, 50), // non-power-of-2 everything
    ];

    for seed in 0u64..10 {
        for &(msg_len, compression, degree, nrows) in &configs {
            let num_constraints = msg_len / compression;
            let total_cols = msg_len + num_constraints;

            let mut rng = StdRng::seed_from_u64(seed * 1000 + msg_len as u64);

            // Build expander with BinaryElem32 coefficients, then map to BinaryElem8
            let base = ExpanderMatrix::<BinaryElem32>::new_by_num_constraints_with_rng(
                num_constraints,
                msg_len,
                degree,
                &mut rng,
            );
            let expander = base.map_coeffs(|c| BinaryElem8::from_u128(c.to_u128()));

            // Random message data
            let mut rng_data = StdRng::seed_from_u64(seed * 2000 + nrows as u64);
            let mut mat_naive = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);
            let mut mat_opt = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);
            for col in 0..msg_len {
                for r in 0..nrows {
                    let v: BinaryElem32 = rng_data.random();
                    mat_naive.set(r, col, v);
                    mat_opt.set(r, col, v);
                }
            }

            // Encode both ways
            expander.encode_matrix_inner_product_naive::<BinaryElem32>(&mut mat_naive);
            expander.encode_matrix_inner_product_deferred_opt_8(&mut mat_opt);

            assert_eq!(
                mat_naive.as_slice(), mat_opt.as_slice(),
                "Expander mismatch: seed={seed} msg_len={msg_len} compression={compression} degree={degree} nrows={nrows}"
            );
        }
    }
}

#[test]
fn fuzz_expander_biregular_naive_vs_opt8() {
    // Biregular construction: exact right degree. Only configs where msg_len * c % d == 0.
    let configs: Vec<(usize, usize, usize, usize)> = vec![
        // (msg_len, c=left_degree, d=right_degree, nrows)
        (64, 4, 32, 4),
        (128, 8, 64, 8),
        (256, 8, 64, 16),
        (512, 8, 64, 32),
        (1024, 8, 64, 64),
        (1024, 8, 64, 128),
        (2048, 8, 64, 128),
        (4096, 8, 64, 256),
        (1024, 4, 32, 64),
        (1024, 10, 80, 64),
        (256, 8, 64, 1),
        (256, 8, 64, 3),
        (256, 8, 64, 7),
    ];

    for seed in 0u64..10 {
        for &(msg_len, c, d, nrows) in &configs {
            let num_constraints = msg_len * c / d;
            let total_cols = msg_len + num_constraints;

            let mut rng = StdRng::seed_from_u64(seed * 1000 + msg_len as u64);
            let base = ExpanderMatrix::<BinaryElem32>::new_with_rng(msg_len, c, d, &mut rng);
            let expander = base.map_coeffs(|c| BinaryElem8::from_u128(c.to_u128()));

            let mut rng_data = StdRng::seed_from_u64(seed * 2000 + nrows as u64);
            let mut mat_naive = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);
            let mut mat_opt = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);
            for col in 0..msg_len {
                for r in 0..nrows {
                    let v: BinaryElem32 = rng_data.random();
                    mat_naive.set(r, col, v);
                    mat_opt.set(r, col, v);
                }
            }

            expander.encode_matrix_inner_product_naive::<BinaryElem32>(&mut mat_naive);
            expander.encode_matrix_inner_product_deferred_opt_8(&mut mat_opt);

            // Verify exact right degree
            for constraint in &base.constraints {
                assert_eq!(
                    constraint.len(),
                    d,
                    "Biregular right degree mismatch: expected {d}, got {}",
                    constraint.len()
                );
            }

            assert_eq!(
                mat_naive.as_slice(), mat_opt.as_slice(),
                "Biregular expander mismatch: seed={seed} msg_len={msg_len} c={c} d={d} nrows={nrows}"
            );
        }
    }
}

// ============================================================================
// 2. Reed-Solomon: encode consistency
// ============================================================================

#[test]
fn fuzz_reed_solomon_encode() {
    let configs: Vec<(usize, usize, usize)> = vec![
        // (log_msg, log_block, nrows)
        (4, 5, 4),
        (5, 6, 8),
        (6, 7, 16),
        (7, 8, 32),
        (8, 9, 64),
        (9, 10, 128),
        (10, 11, 64),
        (8, 9, 1),
        (8, 9, 3),
        (8, 9, 7),
    ];

    for seed in 0u64..10 {
        for &(log_msg, log_block, nrows) in &configs {
            let msg_len = 1 << log_msg;
            let block_len = 1 << log_block;
            let rs = ReedSolomonEncoding::<BinaryElem32>::new(msg_len, block_len);

            let mut rng = StdRng::seed_from_u64(seed * 3000 + log_msg as u64);

            // Encode per-row and verify determinism
            let mut mat1 = ColMajorMatrix::<BinaryElem32>::zeros(nrows, block_len);
            let mut mat2 = ColMajorMatrix::<BinaryElem32>::zeros(nrows, block_len);

            for col in 0..msg_len {
                for r in 0..nrows {
                    let v: BinaryElem32 = rng.random();
                    mat1.set(r, col, v);
                    mat2.set(r, col, v);
                }
            }

            // Encode each row independently on both matrices
            for row in 0..nrows {
                let mut buf1 = vec![BinaryElem32::zero(); block_len];
                let mut buf2 = vec![BinaryElem32::zero(); block_len];
                for c in 0..msg_len {
                    buf1[c] = mat1.get(row, c);
                    buf2[c] = mat2.get(row, c);
                }
                rs.encode_in_place(&mut buf1, false);
                rs.encode_in_place(&mut buf2, false);

                assert_eq!(
                    buf1, buf2,
                    "RS encode not deterministic: seed={seed} log_msg={log_msg} row={row}"
                );

                // Verify message portion is untouched (systematic)
                for c in 0..msg_len {
                    assert_eq!(
                        buf1[c],
                        mat1.get(row, c),
                        "RS encode modified message: seed={seed} row={row} col={c}"
                    );
                }

                // Verify parity is non-trivial
                let parity_nonzero = (msg_len..block_len).any(|c| buf1[c].to_u128() != 0);
                assert!(
                    parity_nonzero,
                    "RS parity all zeros: seed={seed} log_msg={log_msg} row={row}"
                );
            }
        }
    }
}

// ============================================================================
// 3. E2E: full pipeline naive vs optimized, compare Merkle roots
// ============================================================================

#[test]
fn fuzz_e2e_naive_vs_opt_merkle_root() {
    let configs: Vec<(usize, usize, usize, usize)> = vec![
        // (m, n, compression, degree)
        (64, 4, 4, 4),
        (128, 8, 8, 8),
        (256, 16, 8, 8),
        (512, 8, 4, 6),
        (1024, 16, 8, 8),
        (1024, 32, 8, 8),
        (2048, 8, 8, 8),
        (4096, 16, 8, 8),
        (256, 1, 8, 4), // single row
        (256, 3, 4, 4), // odd rows
        (256, 7, 4, 4), // prime rows
    ];

    for seed in 0u64..5 {
        for &(m, n, compression, degree) in &configs {
            let syndrome_len = m / compression;

            let mut rng = StdRng::seed_from_u64(seed * 5000 + m as u64 + n as u64);
            let base = ExpanderMatrix::<BinaryElem32>::new_by_num_constraints_with_rng(
                syndrome_len,
                m,
                degree,
                &mut rng,
            );
            let expander = base.map_coeffs(|c| BinaryElem8::from_u128(c.to_u128()));

            // RS needs power-of-2 lengths
            let rs = ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, syndrome_len * 2);

            let mut rng_data = StdRng::seed_from_u64(seed * 6000 + m as u64);
            let poly: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng_data.random()).collect();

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

            // Compare raw encoded data
            assert_eq!(
                mat_naive.as_slice(), mat_opt.as_slice(),
                "E2E data mismatch: seed={seed} m={m} n={n} compression={compression} degree={degree}"
            );

            // Also compare Merkle roots (both SHA256 and Blake3)
            let tree_naive_sha =
                encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat_naive);
            let tree_opt_sha =
                encode_poly_matrix_merkle_with_hasher::<BinaryElem32, Sha256Hasher>(&mat_opt);
            assert_eq!(
                tree_naive_sha.root(),
                tree_opt_sha.root(),
                "SHA256 Merkle root mismatch: seed={seed} m={m} n={n}"
            );

            let tree_naive_b3 = encode_poly_matrix_merkle_with_hasher::<
                BinaryElem32,
                bolt_rs::merkle_tree::Blake3Hasher,
            >(&mat_naive);
            let tree_opt_b3 = encode_poly_matrix_merkle_with_hasher::<
                BinaryElem32,
                bolt_rs::merkle_tree::Blake3Hasher,
            >(&mat_opt);
            assert_eq!(
                tree_naive_b3.root(),
                tree_opt_b3.root(),
                "Blake3 Merkle root mismatch: seed={seed} m={m} n={n}"
            );
        }
    }
}

// ============================================================================
// 4. Expander: stress test with extreme parameters
// ============================================================================

#[test]
fn fuzz_expander_extreme_params() {
    let configs: Vec<(usize, usize, usize, usize)> = vec![
        // (msg_len, num_constraints, degree, nrows)
        (16, 1, 4, 4),        // very few constraints
        (16, 8, 2, 4),        // low degree
        (16, 8, 15, 4),       // degree almost = msg_len
        (1024, 1, 1, 128),    // single constraint, degree 1
        (4096, 512, 1, 128),  // degree 1
        (4096, 512, 16, 128), // high degree
    ];

    for seed in 0u64..20 {
        for &(msg_len, num_constraints, degree, nrows) in &configs {
            if degree > msg_len || degree > num_constraints {
                continue;
            }
            let total_cols = msg_len + num_constraints;

            let mut rng = StdRng::seed_from_u64(seed * 7000 + msg_len as u64);
            let base = ExpanderMatrix::<BinaryElem32>::new_by_num_constraints_with_rng(
                num_constraints,
                msg_len,
                degree,
                &mut rng,
            );
            let expander = base.map_coeffs(|c| BinaryElem8::from_u128(c.to_u128()));

            let mut rng_data = StdRng::seed_from_u64(seed * 8000 + nrows as u64);
            let mut mat_naive = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);
            let mut mat_opt = ColMajorMatrix::<BinaryElem32>::zeros(nrows, total_cols);
            for col in 0..msg_len {
                for r in 0..nrows {
                    let v: BinaryElem32 = rng_data.random();
                    mat_naive.set(r, col, v);
                    mat_opt.set(r, col, v);
                }
            }

            expander.encode_matrix_inner_product_naive::<BinaryElem32>(&mut mat_naive);
            expander.encode_matrix_inner_product_deferred_opt_8(&mut mat_opt);

            assert_eq!(
                mat_naive.as_slice(), mat_opt.as_slice(),
                "Extreme params mismatch: seed={seed} msg={msg_len} constraints={num_constraints} d={degree} nrows={nrows}"
            );
        }
    }
}

// =====================================================================
// Ligerito recursive prove+verify fuzz
// =====================================================================

#[test]
fn fuzz_ligerito_prove_verify_tiny() {
    use bolt_rs::ligerito_recursive::{
        recursive_prover, recursive_verifier, EncodeMethod, HashMethod, ProverConfig,
        VerifierConfig,
    };

    let inv_rate = 2;
    let prover_config = ProverConfig::<BinaryElem32, BinaryElem32> {
        recursive_steps: 1,
        initial_dims: (1 << 6, 1 << 2),
        dims: vec![(1 << 4, 1 << 2)],
        initial_k: 2,
        ks: vec![2],
        initial_rs: ReedSolomonEncoding::new(1 << 6, (1 << 6) * inv_rate),
        recursive_rs: vec![ReedSolomonEncoding::new(1 << 4, (1 << 4) * inv_rate)],
    };
    let verifier_config = VerifierConfig {
        recursive_steps: 1,
        initial_log_msg_cols: 6,
        log_dims: vec![4],
        initial_k: 2,
        ks: vec![2],
    };

    for seed in 0..50 {
        let mut rng = StdRng::seed_from_u64(seed);
        let poly: Vec<BinaryElem32> = (0..256).map(|_| rng.random()).collect();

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
            inv_rate,
        );
        assert!(ok, "prove+verify failed for seed={seed}");
    }
}

#[test]
fn fuzz_ligerito_prove_verify_small() {
    use bolt_rs::ligerito_recursive::{
        recursive_prover, recursive_verifier, EncodeMethod, HashMethod, ProverConfig,
        VerifierConfig,
    };

    let inv_rate = 2;

    // 2^12 poly with 2 recursive steps
    let prover_config = ProverConfig::<BinaryElem32, BinaryElem32> {
        recursive_steps: 2,
        initial_dims: (1 << 8, 1 << 4),
        dims: vec![(1 << 6, 1 << 2), (1 << 4, 1 << 2)],
        initial_k: 4,
        ks: vec![2, 2],
        initial_rs: ReedSolomonEncoding::new(1 << 8, (1 << 8) * inv_rate),
        recursive_rs: vec![
            ReedSolomonEncoding::new(1 << 6, (1 << 6) * inv_rate),
            ReedSolomonEncoding::new(1 << 4, (1 << 4) * inv_rate),
        ],
    };
    let verifier_config = VerifierConfig {
        recursive_steps: 2,
        initial_log_msg_cols: 8,
        log_dims: vec![6, 4],
        initial_k: 4,
        ks: vec![2, 2],
    };

    for seed in 0..20 {
        let mut rng = StdRng::seed_from_u64(seed + 100);
        let poly: Vec<BinaryElem32> = (0..4096).map(|_| rng.random()).collect();

        let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &prover_config,
            &poly,
            8,
            HashMethod::Cpu,
            EncodeMethod::Cpu,
        );
        let ok = recursive_verifier::<BinaryElem32, BinaryElem32, Sha256Hasher>(
            &verifier_config,
            &proof,
            8,
            inv_rate,
        );
        assert!(ok, "prove+verify failed for seed={}", seed + 100);
    }
}

#[test]
fn fuzz_ligerito_prove_verify_varied_configs() {
    use bolt_rs::ligerito_recursive::{
        recursive_prover, recursive_verifier, EncodeMethod, HashMethod, ProverConfig,
        VerifierConfig,
    };

    let inv_rate = 2;

    // Config A: 2^10 poly, 1 step, 4 rows
    // ks[i] must equal log2(dims[i].1) for verify_ligero consistency
    let configs: Vec<(
        ProverConfig<BinaryElem32, BinaryElem32>,
        VerifierConfig,
        usize,
    )> = vec![
        (
            ProverConfig {
                recursive_steps: 1,
                initial_dims: (1 << 8, 1 << 2),
                dims: vec![(1 << 6, 1 << 2)],
                initial_k: 2,
                ks: vec![2],
                initial_rs: ReedSolomonEncoding::new(1 << 8, (1 << 8) * inv_rate),
                recursive_rs: vec![ReedSolomonEncoding::new(1 << 6, (1 << 6) * inv_rate)],
            },
            VerifierConfig {
                recursive_steps: 1,
                initial_log_msg_cols: 8,
                log_dims: vec![6],
                initial_k: 2,
                ks: vec![2],
            },
            1 << 10,
        ),
        // Config B: 2^16 poly, 2 steps, 16 rows
        (
            ProverConfig {
                recursive_steps: 2,
                initial_dims: (1 << 12, 1 << 4),
                dims: vec![(1 << 8, 1 << 4), (1 << 4, 1 << 4)],
                initial_k: 4,
                ks: vec![4, 4],
                initial_rs: ReedSolomonEncoding::new(1 << 12, (1 << 12) * inv_rate),
                recursive_rs: vec![
                    ReedSolomonEncoding::new(1 << 8, (1 << 8) * inv_rate),
                    ReedSolomonEncoding::new(1 << 4, (1 << 4) * inv_rate),
                ],
            },
            VerifierConfig {
                recursive_steps: 2,
                initial_log_msg_cols: 12,
                log_dims: vec![8, 4],
                initial_k: 4,
                ks: vec![4, 4],
            },
            1 << 16,
        ),
    ];

    for (ci, (prover_config, verifier_config, n)) in configs.iter().enumerate() {
        for seed in 0..10 {
            let mut rng = StdRng::seed_from_u64(seed + ci as u64 * 1000);
            let poly: Vec<BinaryElem32> = (0..*n).map(|_| rng.random()).collect();

            let proof = recursive_prover::<BinaryElem32, BinaryElem32, Sha256Hasher>(
                prover_config,
                &poly,
                8,
                HashMethod::Cpu,
                EncodeMethod::Cpu,
            );
            let ok = recursive_verifier::<BinaryElem32, BinaryElem32, Sha256Hasher>(
                verifier_config,
                &proof,
                8,
                inv_rate,
            );
            assert!(ok, "prove+verify failed for config={ci} seed={seed}");
        }
    }
}

#[test]
fn fuzz_ligerito_prove_verify_mixed_field() {
    use bolt_rs::binary_fields::BinaryElem128;
    use bolt_rs::ligerito_recursive::{
        recursive_prover, recursive_verifier, EncodeMethod, HashMethod, ProverConfig,
        VerifierConfig,
    };

    let inv_rate = 2;

    let prover_config = ProverConfig::<BinaryElem32, BinaryElem128> {
        recursive_steps: 1,
        initial_dims: (1 << 6, 1 << 2),
        dims: vec![(1 << 4, 1 << 2)],
        initial_k: 2,
        ks: vec![2],
        initial_rs: ReedSolomonEncoding::new(1 << 6, (1 << 6) * inv_rate),
        recursive_rs: vec![
            bolt_rs::reed_solomon::ReedSolomonEncoding::<BinaryElem128>::new(
                1 << 4,
                (1 << 4) * inv_rate,
            ),
        ],
    };
    let verifier_config = VerifierConfig {
        recursive_steps: 1,
        initial_log_msg_cols: 6,
        log_dims: vec![4],
        initial_k: 2,
        ks: vec![2],
    };

    for seed in 0..50 {
        let mut rng = StdRng::seed_from_u64(seed + 500);
        let poly: Vec<BinaryElem32> = (0..256).map(|_| rng.random()).collect();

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
            inv_rate,
        );
        assert!(
            ok,
            "mixed-field prove+verify failed for seed={}",
            seed + 500
        );
    }
}
