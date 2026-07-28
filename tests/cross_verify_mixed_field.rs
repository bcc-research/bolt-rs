#![cfg(feature = "cross-verify")]
//! Cross-verification of mixed-field Ligerito (T=BinaryElem32, U=BinaryElem128).
//!
//! Reads Julia-generated test vectors and replays the Rust prover with
//! identical challenges, asserting byte-identical transcript entries.

use bolt_rs::binary_fields::{BinaryElem, BinaryElem128, BinaryElem32};
use bolt_rs::fft::eval_sk_at_vks;
use bolt_rs::multilinear_poly::MultiLinearPoly;
use bolt_rs::sumcheck::SumcheckProverInstance;
use serde::Deserialize;

#[derive(Deserialize)]
struct MixedFieldVectors {
    field_t: String,
    field_u: String,
    #[serde(rename = "config")]
    _config: String,
    seed: u64,
    poly_len: Option<usize>,
    #[serde(default)]
    poly: Vec<u32>,
    #[serde(default)]
    poly_b64: Option<String>,
    #[serde(rename = "initial_dims")]
    _initial_dims: Vec<usize>,
    #[serde(rename = "dims_1")]
    _dims_1: Vec<usize>,
    #[serde(rename = "initial_k")]
    _initial_k: usize,
    #[serde(rename = "ks")]
    _ks: Vec<usize>,
    partial_evals_0: Vec<String>,
    queries_0: Vec<usize>,
    alpha: String,
    #[serde(default)]
    opened_rows_0: Vec<Vec<u32>>,
    enforced_sum: String,
    fold_challenges: Vec<String>,
    full_transcript: Vec<Vec<String>>,
    transcript_len: usize,
    #[serde(default)]
    final_yr: Vec<String>,
    #[serde(rename = "initial_root")]
    _initial_root: Vec<u32>,
    #[serde(rename = "recursive_root_1")]
    _recursive_root_1: Vec<u32>,
}

fn bf32(x: u32) -> BinaryElem32 {
    BinaryElem32::from_u128(x as u128)
}
fn bf128(s: &str) -> BinaryElem128 {
    BinaryElem128::from_u128(s.parse::<u128>().unwrap())
}

#[test]
fn cross_verify_mixed_field_transcript() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_vectors/ligerito_mixed_field_vectors.json"
    );
    let data = std::fs::read_to_string(path).unwrap_or_else(|_| {
        panic!(
            "Mixed-field vectors not found at {}.\nGenerate with:\n  \
             julia --project=/tmp/Ligerito.jl scripts/cross_verify_mixed_field.jl\n  \
             cp /tmp/ligerito_mixed_field_vectors.json test_vectors/",
            path
        )
    });
    let tv: MixedFieldVectors = serde_json::from_str(&data).expect("parse JSON");
    assert_eq!(tv.field_t, "BinaryElem32");
    assert_eq!(tv.field_u, "BinaryElem128");

    // Parse U-typed values from strings.
    let partial_evals: Vec<BinaryElem128> = tv.partial_evals_0.iter().map(|s| bf128(s)).collect();
    let alpha = bf128(&tv.alpha);
    let julia_enforced_sum = bf128(&tv.enforced_sum);

    // Embed T-typed polynomial into U.
    let poly_t: Vec<BinaryElem32> = if tv.poly.is_empty() {
        use rand::{RngExt, SeedableRng};
        let n = tv.poly_len.expect("need poly_len when poly is omitted");
        let mut rng = rand::rngs::StdRng::seed_from_u64(tv.seed);
        (0..n).map(|_| rng.random::<BinaryElem32>()).collect()
    } else {
        tv.poly.iter().map(|&x| bf32(x)).collect()
    };
    let poly_u: Vec<BinaryElem128> = poly_t.iter().map(|&t| BinaryElem128::from(t)).collect();

    // Partial eval with U-typed challenges.
    let f_full = MultiLinearPoly::new(poly_u);
    let f = f_full.partial_eval(&partial_evals);
    eprintln!("f after partial_eval: n={}, len={}", f.n, f.evals.len());

    // Build sks_vks in T, then embed to U (matching Rust prover's mixed path).
    let sks_vks_t = eval_sk_at_vks::<BinaryElem32>(1 << f.n);
    let _sks_vks_u: Vec<BinaryElem128> =
        sks_vks_t.iter().map(|&t| BinaryElem128::from(t)).collect();

    // Convert T-typed opened rows.
    let opened_rows_t: Vec<Vec<BinaryElem32>> = tv
        .opened_rows_0
        .iter()
        .map(|r| r.iter().map(|&x| bf32(x)).collect())
        .collect();

    // Build basis polynomial using the mixed-type function.
    let (basis_poly, enforced_sum) =
        bolt_rs::ligerito_recursive::induce_sumcheck_poly_parallel_mixed_pub::<
            BinaryElem32,
            BinaryElem128,
        >(
            f.n,
            &sks_vks_t,
            &opened_rows_t,
            &partial_evals,
            &tv.queries_0,
            alpha,
        );

    // Check enforced sum.
    assert_eq!(
        enforced_sum,
        julia_enforced_sum,
        "enforced_sum mismatch:\n  Rust:  {}\n  Julia: {}",
        enforced_sum.to_u128(),
        julia_enforced_sum.to_u128()
    );
    eprintln!("✅ enforced_sum matches: {}", enforced_sum.to_u128());

    // Start sumcheck prover.
    let (mut sc_prover, _s1) =
        SumcheckProverInstance::new(f.clone(), MultiLinearPoly::new(basis_poly), enforced_sum);

    // Fold with Julia's challenges.
    for s in &tv.fold_challenges {
        let ri = bf128(s);
        let _si = sc_prover.fold(ri);
    }

    // Compare transcript.
    assert_eq!(
        sc_prover.transcript.len(),
        tv.transcript_len,
        "transcript length mismatch"
    );

    for (i, ((rs0, rs1, rs2), julia_entry)) in sc_prover
        .transcript
        .iter()
        .zip(tv.full_transcript.iter())
        .enumerate()
    {
        let (js0, js1, js2) = (
            bf128(&julia_entry[0]),
            bf128(&julia_entry[1]),
            bf128(&julia_entry[2]),
        );
        assert_eq!(
            (*rs0, *rs1, *rs2),
            (js0, js1, js2),
            "transcript entry {} mismatch:\n  Rust:  ({}, {}, {})\n  Julia: ({}, {}, {})",
            i,
            rs0.to_u128(),
            rs1.to_u128(),
            rs2.to_u128(),
            js0.to_u128(),
            js1.to_u128(),
            js2.to_u128(),
        );
    }
    eprintln!(
        "✅ All {} transcript entries match byte-for-byte!",
        tv.transcript_len
    );

    // Check final yr.
    let rust_yr = &sc_prover.f.evals;
    let julia_yr: Vec<BinaryElem128> = tv.final_yr.iter().map(|s| bf128(s)).collect();
    assert_eq!(rust_yr.len(), julia_yr.len());
    for (i, (&r, &j)) in rust_yr.iter().zip(julia_yr.iter()).enumerate() {
        assert_eq!(r, j, "yr[{}] mismatch", i);
    }
    eprintln!("✅ Final yr ({} elements) matches!", rust_yr.len());

    // Note: merkle root comparison is skipped here because Ligerito.jl
    // uses a different MerkleTree package than ligerito-impl (different
    // leaf serialization). The sumcheck + yr match above is the core
    // algebraic correctness result for the mixed-field (T=32, U=128) path.

    eprintln!("\n=== MIXED-FIELD CROSS-VERIFICATION PASSED ===");
}
