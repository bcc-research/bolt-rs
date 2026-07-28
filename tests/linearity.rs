//! Test that the Bolt sketch code is a linear code:
//! encode(a * x + b * y) == a * encode(x) + b * encode(y)
//!
//! This tests the full pipeline: expander + RS encoding.

use bolt_rs::binary_fields::{BinaryElem, BinaryElem32, BinaryElem8};
use bolt_rs::expander::ExpanderMatrix;
use bolt_rs::matrix::ColMajorMatrix;
use bolt_rs::reed_solomon::ReedSolomonEncoding;
use bolt_rs::sketch_code::{encode_poly_matrix_rs_with_params, poly_to_col_major_mat_transposed};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Encode a matrix through the full Bolt pipeline (expander + RS), naive path.
fn bolt_encode_naive(
    mat: &mut ColMajorMatrix<BinaryElem32>,
    expander: &ExpanderMatrix<BinaryElem8>,
    rs: &ReedSolomonEncoding<BinaryElem32>,
) {
    expander.encode_matrix_inner_product_naive::<BinaryElem32>(mat);
    encode_poly_matrix_rs_with_params(mat, expander.msg_len, expander.num_constraints(), rs);
}

/// Encode via the optimized 8-bit CLMUL path.
fn bolt_encode_opt8(
    mat: &mut ColMajorMatrix<BinaryElem32>,
    expander: &ExpanderMatrix<BinaryElem8>,
    rs: &ReedSolomonEncoding<BinaryElem32>,
) {
    expander.encode_matrix_inner_product_deferred_opt_8(mat);
    encode_poly_matrix_rs_with_params(mat, expander.msg_len, expander.num_constraints(), rs);
}

/// Build a message matrix from a flat polynomial vector.
fn make_matrix(
    poly: &[BinaryElem32],
    m: usize,
    n: usize,
    compression: usize,
) -> ColMajorMatrix<BinaryElem32> {
    poly_to_col_major_mat_transposed(poly, m, n, compression)
}

#[test]
fn test_bolt_code_linearity() {
    let m = 64;
    let n = 4;
    let compression = 8;
    let degree = 8; // left degree c
    let right_degree = degree * compression; // d = 64
    let syndrome_len = m * degree / right_degree;
    let rs_block_len = syndrome_len * 2;

    let mut rng = StdRng::seed_from_u64(42);

    // Build expander (8-bit coefficients) and RS
    let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, 42);
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, rs_block_len);

    let total_cols = m + rs_block_len;

    // Generate two random message polynomials
    let x: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
    let y: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();

    // Random scalars
    let a = BinaryElem32::from_u128(rng.random::<u32>() as u128);
    let b = BinaryElem32::from_u128(rng.random::<u32>() as u128);

    // encode(x)
    let mut mat_x = make_matrix(&x, m, n, compression);
    bolt_encode_naive(&mut mat_x, &expander, &rs);

    // encode(y)
    let mut mat_y = make_matrix(&y, m, n, compression);
    bolt_encode_naive(&mut mat_y, &expander, &rs);

    // a * encode(x) + b * encode(y)
    let mut expected = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    for col in 0..total_cols {
        for row in 0..n {
            let val = a * mat_x.get(row, col) + b * mat_y.get(row, col);
            expected.set(row, col, val);
        }
    }

    // encode(a * x + b * y)
    let ax_by: Vec<BinaryElem32> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| a * xi + b * yi)
        .collect();
    let mut mat_combined = make_matrix(&ax_by, m, n, compression);
    bolt_encode_naive(&mut mat_combined, &expander, &rs);

    // Compare: encode(a*x + b*y) should equal a*encode(x) + b*encode(y)
    let mut mismatches = 0;
    for col in 0..total_cols {
        for row in 0..n {
            if mat_combined.get(row, col) != expected.get(row, col) {
                if mismatches < 5 {
                    eprintln!(
                        "LINEARITY FAIL at row={} col={}: encode(ax+by)={} vs a*enc(x)+b*enc(y)={}",
                        row,
                        col,
                        mat_combined.get(row, col).to_u128(),
                        expected.get(row, col).to_u128()
                    );
                }
                mismatches += 1;
            }
        }
    }

    assert_eq!(
        mismatches,
        0,
        "Code is NOT linear: {} mismatches out of {} elements",
        mismatches,
        n * total_cols
    );
}

/// GF(2^8) scalar multiplication on GF(2^32):
/// View the 32-bit element as 4 independent GF(2^8) coordinates (bytes),
/// multiply each byte by the scalar in GF(2^8).
fn scalar_mul_gf2_8(scalar: BinaryElem8, elem: BinaryElem32) -> BinaryElem32 {
    let val = elem.to_u128() as u32;
    let b0 = BinaryElem8::from_u128((val & 0xFF) as u128);
    let b1 = BinaryElem8::from_u128(((val >> 8) & 0xFF) as u128);
    let b2 = BinaryElem8::from_u128(((val >> 16) & 0xFF) as u128);
    let b3 = BinaryElem8::from_u128(((val >> 24) & 0xFF) as u128);

    let r0 = (scalar * b0).to_u128() as u32;
    let r1 = (scalar * b1).to_u128() as u32;
    let r2 = (scalar * b2).to_u128() as u32;
    let r3 = (scalar * b3).to_u128() as u32;

    BinaryElem32::from_u128((r0 | (r1 << 8) | (r2 << 16) | (r3 << 24)) as u128)
}

/// Helper: just expander encode (no RS).
fn bolt_encode_expander_only(
    mat: &mut ColMajorMatrix<BinaryElem32>,
    expander: &ExpanderMatrix<BinaryElem8>,
) {
    expander.encode_matrix_inner_product_naive::<BinaryElem32>(mat);
}

#[test]
fn test_old_gf32_expander_only_not_linear_over_gf2_8() {
    // This test shows the OLD BinaryElem32 expander is NOT linear over GF(2^8)
    // even without RS — the expander alone breaks linearity.
    let m = 64;
    let n = 4;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    let num_constraints = m * degree / right_degree;
    let total_cols = m + num_constraints;

    let mut rng = StdRng::seed_from_u64(42);
    let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, 42);

    let x: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
    let y: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
    let a = BinaryElem8::from_u128(rng.random::<u8>() as u128);
    let b = BinaryElem8::from_u128(rng.random::<u8>() as u128);

    let mut mat_x = make_matrix(&x, m, n, compression);
    bolt_encode_expander_only(&mut mat_x, &expander);

    let mut mat_y = make_matrix(&y, m, n, compression);
    bolt_encode_expander_only(&mut mat_y, &expander);

    // a *₈ encode(x) + b *₈ encode(y)
    let mut expected = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    for col in 0..total_cols {
        for row in 0..n {
            expected.set(
                row,
                col,
                scalar_mul_gf2_8(a, mat_x.get(row, col)) + scalar_mul_gf2_8(b, mat_y.get(row, col)),
            );
        }
    }

    // encode(a *₈ x + b *₈ y)
    let ax_by: Vec<BinaryElem32> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| scalar_mul_gf2_8(a, xi) + scalar_mul_gf2_8(b, yi))
        .collect();
    let mut mat_combined = make_matrix(&ax_by, m, n, compression);
    bolt_encode_expander_only(&mut mat_combined, &expander);

    let mismatches = (0..total_cols)
        .flat_map(|col| (0..n).map(move |row| (row, col)))
        .filter(|&(row, col)| mat_combined.get(row, col) != expected.get(row, col))
        .count();

    // We EXPECT this to fail — the old BinaryElem32 expander is not GF(2^8)-linear.
    assert!(
        mismatches > 0,
        "Expected GF(2^8) linearity to FAIL for old BinaryElem32 expander, but it passed!"
    );
    eprintln!(
        "Old BinaryElem32 expander: {mismatches} mismatches (expected, confirms non-linearity)"
    );
}

#[test]
fn test_old_gf32_expander_plus_rs_not_linear_over_gf2_8() {
    // Full pipeline (expander + RS) is also NOT linear over GF(2^8).
    let m = 64;
    let n = 4;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    let syndrome_len = m * degree / right_degree;
    let rs_block_len = syndrome_len * 2;
    let total_cols = m + rs_block_len;

    let mut rng = StdRng::seed_from_u64(42);
    let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, 42);
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, rs_block_len);

    let x: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
    let y: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
    let a = BinaryElem8::from_u128(rng.random::<u8>() as u128);
    let b = BinaryElem8::from_u128(rng.random::<u8>() as u128);

    let mut mat_x = make_matrix(&x, m, n, compression);
    bolt_encode_naive(&mut mat_x, &expander, &rs);

    let mut mat_y = make_matrix(&y, m, n, compression);
    bolt_encode_naive(&mut mat_y, &expander, &rs);

    let mut expected = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    for col in 0..total_cols {
        for row in 0..n {
            expected.set(
                row,
                col,
                scalar_mul_gf2_8(a, mat_x.get(row, col)) + scalar_mul_gf2_8(b, mat_y.get(row, col)),
            );
        }
    }

    let ax_by: Vec<BinaryElem32> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| scalar_mul_gf2_8(a, xi) + scalar_mul_gf2_8(b, yi))
        .collect();
    let mut mat_combined = make_matrix(&ax_by, m, n, compression);
    bolt_encode_naive(&mut mat_combined, &expander, &rs);

    let mismatches = (0..total_cols)
        .flat_map(|col| (0..n).map(move |row| (row, col)))
        .filter(|&(row, col)| mat_combined.get(row, col) != expected.get(row, col))
        .count();

    assert!(
        mismatches > 0,
        "Expected GF(2^8) linearity to FAIL for old BinaryElem32 pipeline, but it passed!"
    );
    eprintln!(
        "Old BinaryElem32 pipeline: {mismatches} mismatches (expected, confirms non-linearity)"
    );
}

#[test]
fn test_bolt_code_linearity_opt8() {
    let m = 64;
    let n = 4;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    let syndrome_len = m * degree / right_degree;
    let rs_block_len = syndrome_len * 2;
    let total_cols = m + rs_block_len;

    let mut rng = StdRng::seed_from_u64(42);
    let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, 42);
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, rs_block_len);

    let x: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
    let y: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
    let a = BinaryElem32::from_u128(rng.random::<u32>() as u128);
    let b = BinaryElem32::from_u128(rng.random::<u32>() as u128);

    let mut mat_x = make_matrix(&x, m, n, compression);
    bolt_encode_opt8(&mut mat_x, &expander, &rs);

    let mut mat_y = make_matrix(&y, m, n, compression);
    bolt_encode_opt8(&mut mat_y, &expander, &rs);

    let mut expected = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    for col in 0..total_cols {
        for row in 0..n {
            expected.set(row, col, a * mat_x.get(row, col) + b * mat_y.get(row, col));
        }
    }

    let ax_by: Vec<BinaryElem32> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| a * xi + b * yi)
        .collect();
    let mut mat_combined = make_matrix(&ax_by, m, n, compression);
    bolt_encode_opt8(&mut mat_combined, &expander, &rs);

    let mismatches = (0..total_cols)
        .flat_map(|col| (0..n).map(move |row| (row, col)))
        .filter(|&(row, col)| mat_combined.get(row, col) != expected.get(row, col))
        .count();

    assert_eq!(
        mismatches,
        0,
        "Opt8 code is NOT linear: {mismatches} mismatches out of {} elements",
        n * total_cols
    );
}

#[test]
fn test_bolt_code_linearity_multiple_seeds() {
    let m = 128;
    let n = 8;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    let syndrome_len = m * degree / right_degree;
    let rs_block_len = syndrome_len * 2;
    let total_cols = m + rs_block_len;

    for seed in 0u64..5 {
        let mut rng = StdRng::seed_from_u64(seed * 1000);

        let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, seed);
        let rs = ReedSolomonEncoding::<BinaryElem32>::new(syndrome_len, rs_block_len);

        let x: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
        let y: Vec<BinaryElem32> = (0..(m * n)).map(|_| rng.random()).collect();
        let a = BinaryElem32::from_u128(rng.random::<u32>() as u128);
        let b = BinaryElem32::from_u128(rng.random::<u32>() as u128);

        let mut mat_x = make_matrix(&x, m, n, compression);
        bolt_encode_naive(&mut mat_x, &expander, &rs);

        let mut mat_y = make_matrix(&y, m, n, compression);
        bolt_encode_naive(&mut mat_y, &expander, &rs);

        let mut expected = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        for col in 0..total_cols {
            for row in 0..n {
                expected.set(row, col, a * mat_x.get(row, col) + b * mat_y.get(row, col));
            }
        }

        let ax_by: Vec<BinaryElem32> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| a * xi + b * yi)
            .collect();
        let mut mat_combined = make_matrix(&ax_by, m, n, compression);
        bolt_encode_naive(&mut mat_combined, &expander, &rs);

        let mismatches = (0..total_cols)
            .flat_map(|col| (0..n).map(move |row| (row, col)))
            .filter(|&(row, col)| mat_combined.get(row, col) != expected.get(row, col))
            .count();

        assert_eq!(
            mismatches,
            0,
            "seed={seed}: Code is NOT linear: {mismatches} mismatches out of {} elements",
            n * total_cols
        );
    }
}

// ── Extension field linearity tests ─────────────────────────────────────────
//
// These test that encoding in the tower/direct GF(2^32) representations
// IS linear over GF(2^8), because the field multiplication respects the
// GF(2^8) subfield structure.

use bolt_rs::extension_fields::{
    ext_compute_pis, ext_compute_twiddles, ext_precompute_twiddle_luts,
    ext_rs_encode_non_systematic, find_irred_degree4_gf8, Gf2p16, Gf2p32Direct, Gf2p32Tower,
};

/// Manual expander encode using Gf2p32Direct field arithmetic.
/// For each constraint, computes the weighted sum of source columns
/// using GF(2^8)[α]/(α^4+α+1) multiplication.
fn expander_encode_direct(
    mat: &mut Vec<Gf2p32Direct>, // flat: nrows * ncols
    nrows: usize,
    msg_len: usize,
    expander: &ExpanderMatrix<BinaryElem8>,
    irred: [u8; 4],
) {
    for (ci, constraint) in expander.constraints.iter().enumerate() {
        let out_col = msg_len + ci;
        for row in 0..nrows {
            let mut acc = Gf2p32Direct::zero();
            for &(pos, coeff8) in constraint {
                let coeff = Gf2p32Direct::from_u32(coeff8.to_u128() as u32);
                let data = mat[row + pos * nrows];
                acc = acc.add(coeff.mul(data, irred));
            }
            mat[row + out_col * nrows] = acc;
        }
    }
}

/// Manual expander encode using Gf2p32Tower field arithmetic.
fn expander_encode_tower(
    mat: &mut Vec<Gf2p32Tower>,
    nrows: usize,
    msg_len: usize,
    expander: &ExpanderMatrix<BinaryElem8>,
    c16: u8,
    d32: Gf2p16,
) {
    for (ci, constraint) in expander.constraints.iter().enumerate() {
        let out_col = msg_len + ci;
        for row in 0..nrows {
            let mut acc = Gf2p32Tower::zero();
            for &(pos, coeff8) in constraint {
                let coeff = Gf2p32Tower::from_u32(coeff8.to_u128() as u32);
                let data = mat[row + pos * nrows];
                acc = acc.add(coeff.mul(data, c16, d32));
            }
            mat[row + out_col * nrows] = acc;
        }
    }
}

#[test]
fn test_linearity_gf2_8_direct_extension() {
    let m = 32;
    let n = 4;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    let num_constraints = m * degree / right_degree;
    let total_cols = m + num_constraints;

    let irred = find_irred_degree4_gf8();

    let mut rng = StdRng::seed_from_u64(42);
    let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, 42);

    // Random data as Gf2p32Direct elements
    let x: Vec<Gf2p32Direct> = (0..(m * n))
        .map(|_| Gf2p32Direct::from_u32(rng.random::<u32>()))
        .collect();
    let y: Vec<Gf2p32Direct> = (0..(m * n))
        .map(|_| Gf2p32Direct::from_u32(rng.random::<u32>()))
        .collect();

    let a: u8 = loop {
        let v: u8 = rng.random();
        if v != 0 {
            break v;
        }
    };
    let b: u8 = loop {
        let v: u8 = rng.random();
        if v != 0 {
            break v;
        }
    };

    // encode(x)
    let mut mat_x = vec![Gf2p32Direct::zero(); n * total_cols];
    for col in 0..m {
        for row in 0..n {
            mat_x[row + col * n] = x[row * m + col];
        }
    }
    expander_encode_direct(&mut mat_x, n, m, &expander, irred);

    // encode(y)
    let mut mat_y = vec![Gf2p32Direct::zero(); n * total_cols];
    for col in 0..m {
        for row in 0..n {
            mat_y[row + col * n] = y[row * m + col];
        }
    }
    expander_encode_direct(&mut mat_y, n, m, &expander, irred);

    // a *₈ encode(x) + b *₈ encode(y)
    let expected: Vec<Gf2p32Direct> = mat_x
        .iter()
        .zip(mat_y.iter())
        .map(|(&ex, &ey)| ex.scalar_mul_gf8(a).add(ey.scalar_mul_gf8(b)))
        .collect();

    // encode(a *₈ x + b *₈ y)
    let ax_by: Vec<Gf2p32Direct> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| xi.scalar_mul_gf8(a).add(yi.scalar_mul_gf8(b)))
        .collect();
    let mut mat_combined = vec![Gf2p32Direct::zero(); n * total_cols];
    for col in 0..m {
        for row in 0..n {
            mat_combined[row + col * n] = ax_by[row * m + col];
        }
    }
    expander_encode_direct(&mut mat_combined, n, m, &expander, irred);

    let mismatches = mat_combined
        .iter()
        .zip(expected.iter())
        .filter(|(&a, &b)| a != b)
        .count();

    assert_eq!(
        mismatches, 0,
        "Direct GF(2^32) code should be linear over GF(2^8): {mismatches} mismatches"
    );
}

#[test]
fn test_linearity_gf2_8_direct_full_pipeline() {
    // Full pipeline: expander + RS in the direct extension field.
    // Should be GF(2^8)-linear.
    let m = 32;
    let n = 4;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    let num_constraints = m * degree / right_degree;
    let rs_block_len = num_constraints * 2; // rate 1/2
    let total_cols = m + rs_block_len;

    let irred = find_irred_degree4_gf8();
    let twiddles = ext_compute_twiddles((rs_block_len as f64).log2() as usize, irred);
    let pis = ext_compute_pis(num_constraints, irred);

    let mut rng = StdRng::seed_from_u64(42);
    let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, 42);

    let x: Vec<Gf2p32Direct> = (0..(m * n))
        .map(|_| Gf2p32Direct::from_u32(rng.random::<u32>()))
        .collect();
    let y: Vec<Gf2p32Direct> = (0..(m * n))
        .map(|_| Gf2p32Direct::from_u32(rng.random::<u32>()))
        .collect();
    let a: u8 = loop {
        let v: u8 = rng.random();
        if v != 0 {
            break v;
        }
    };
    let b: u8 = loop {
        let v: u8 = rng.random();
        if v != 0 {
            break v;
        }
    };

    // Helper: encode = expander + RS
    let encode_direct = |data: &[Gf2p32Direct]| -> Vec<Gf2p32Direct> {
        let mut mat = vec![Gf2p32Direct::zero(); n * total_cols];
        for col in 0..m {
            for row in 0..n {
                mat[row + col * n] = data[row * m + col];
            }
        }
        // Expander
        expander_encode_direct(&mut mat, n, m, &expander, irred);
        let twiddle_luts = ext_precompute_twiddle_luts(&twiddles);
        for row in 0..n {
            let mut buf = vec![Gf2p32Direct::zero(); rs_block_len];
            for col in 0..num_constraints {
                buf[col] = mat[row + (m + col) * n];
            }
            ext_rs_encode_non_systematic(
                &mut buf,
                &twiddles,
                &twiddle_luts,
                &pis,
                num_constraints,
                irred,
            );
            for col in 0..rs_block_len {
                mat[row + (m + col) * n] = buf[col];
            }
        }
        mat
    };

    let enc_x = encode_direct(&x);
    let enc_y = encode_direct(&y);

    // a *₈ encode(x) + b *₈ encode(y)
    let expected: Vec<Gf2p32Direct> = enc_x
        .iter()
        .zip(enc_y.iter())
        .map(|(&ex, &ey)| ex.scalar_mul_gf8(a).add(ey.scalar_mul_gf8(b)))
        .collect();

    // encode(a *₈ x + b *₈ y)
    let ax_by: Vec<Gf2p32Direct> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| xi.scalar_mul_gf8(a).add(yi.scalar_mul_gf8(b)))
        .collect();
    let enc_combined = encode_direct(&ax_by);

    let mismatches = enc_combined
        .iter()
        .zip(expected.iter())
        .filter(|(&a, &b)| a != b)
        .count();

    assert_eq!(mismatches, 0,
        "Direct GF(2^32) full pipeline (expander+RS) should be GF(2^8)-linear: {mismatches} mismatches out of {}",
        n * total_cols);
}

#[test]
fn test_linearity_gf2_8_tower_extension() {
    let m = 32;
    let n = 4;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    let num_constraints = m * degree / right_degree;
    let total_cols = m + num_constraints;

    // Tower field params
    let c16 = bolt_rs::extension_fields::c16_pub();
    let d32 = bolt_rs::extension_fields::d32_pub(c16);

    let mut rng = StdRng::seed_from_u64(42);
    let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(m, degree, right_degree, 42);

    let x: Vec<Gf2p32Tower> = (0..(m * n))
        .map(|_| Gf2p32Tower::from_u32(rng.random::<u32>()))
        .collect();
    let y: Vec<Gf2p32Tower> = (0..(m * n))
        .map(|_| Gf2p32Tower::from_u32(rng.random::<u32>()))
        .collect();

    let a: u8 = loop {
        let v: u8 = rng.random();
        if v != 0 {
            break v;
        }
    };
    let b: u8 = loop {
        let v: u8 = rng.random();
        if v != 0 {
            break v;
        }
    };

    let mut mat_x = vec![Gf2p32Tower::zero(); n * total_cols];
    for col in 0..m {
        for row in 0..n {
            mat_x[row + col * n] = x[row * m + col];
        }
    }
    expander_encode_tower(&mut mat_x, n, m, &expander, c16, d32);

    let mut mat_y = vec![Gf2p32Tower::zero(); n * total_cols];
    for col in 0..m {
        for row in 0..n {
            mat_y[row + col * n] = y[row * m + col];
        }
    }
    expander_encode_tower(&mut mat_y, n, m, &expander, c16, d32);

    let expected: Vec<Gf2p32Tower> = mat_x
        .iter()
        .zip(mat_y.iter())
        .map(|(&ex, &ey)| ex.scalar_mul_gf8(a).add(ey.scalar_mul_gf8(b)))
        .collect();

    let ax_by: Vec<Gf2p32Tower> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| xi.scalar_mul_gf8(a).add(yi.scalar_mul_gf8(b)))
        .collect();
    let mut mat_combined = vec![Gf2p32Tower::zero(); n * total_cols];
    for col in 0..m {
        for row in 0..n {
            mat_combined[row + col * n] = ax_by[row * m + col];
        }
    }
    expander_encode_tower(&mut mat_combined, n, m, &expander, c16, d32);

    let mismatches = mat_combined
        .iter()
        .zip(expected.iter())
        .filter(|(&a, &b)| a != b)
        .count();

    assert_eq!(
        mismatches, 0,
        "Tower GF(2^32) code should be linear over GF(2^8): {mismatches} mismatches"
    );
}
