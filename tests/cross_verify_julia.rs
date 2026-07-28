#![cfg(feature = "cross-verify")]
//! Cross-verification: replay Julia-generated Ligerito test vectors
//! through the Rust sumcheck prover and verifier.
//!
//! To run:
//!   1. Generate test vectors:
//!        julia --project=<ligerito-impl>/Sumcheck scripts/generate_test_vectors.jl
//!   2. Run this test:
//!        cargo test --release cross_verify_julia -- --ignored

use bolt_rs::binary_fields::{BinaryElem, BinaryElem32};
use bolt_rs::multilinear_poly::MultiLinearPoly;
use bolt_rs::sumcheck::{SumcheckProverInstance, SumcheckVerifierInstance};
use serde::Deserialize;

#[derive(Deserialize)]
struct TestVectors {
    field: String,
    k: usize,
    f_evals: Vec<u32>,
    b1_evals: Vec<u32>,
    h1: u32,
    challenges: Vec<u32>,
    full_transcript: Vec<Vec<u32>>,
    prover_transcript_len: usize,
    final_r: u32,
    f_eval_at_point: u32,
    julia_verify_ok: bool,
}

fn to_bf32(v: &[u32]) -> Vec<BinaryElem32> {
    v.iter()
        .map(|&x| BinaryElem32::from_u128(x as u128))
        .collect()
}

fn bf32(x: u32) -> BinaryElem32 {
    BinaryElem32::from_u128(x as u128)
}

#[test]
fn cross_verify_julia_prover_transcript() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_vectors/ligerito_test_vectors.json"
    );
    let data = std::fs::read_to_string(path).unwrap_or_else(|_| {
        panic!(
            "Test vector file not found at {}. Regenerate with:\n  \
             julia --project=<ligerito-impl>/Sumcheck scripts/generate_test_vectors.jl\n  \
             cp /tmp/ligerito_test_vectors.json test_vectors/",
            path
        )
    });
    let tv: TestVectors = serde_json::from_str(&data).expect("parse test vectors JSON");
    assert_eq!(tv.field, "BinaryElem32");
    assert!(
        tv.julia_verify_ok,
        "Julia verifier itself rejected — test vectors are bad"
    );

    let k = tv.k;
    let f = MultiLinearPoly::new(to_bf32(&tv.f_evals));
    let b1 = MultiLinearPoly::new(to_bf32(&tv.b1_evals));
    let h1 = bf32(tv.h1);

    // Sanity: Rust-computed h1 matches Julia's.
    let computed_h1: BinaryElem32 = f
        .evals
        .iter()
        .zip(b1.evals.iter())
        .map(|(&a, &b)| a * b)
        .fold(BinaryElem32::zero(), |a, v| a + v);
    assert_eq!(computed_h1, h1, "h1 mismatch");

    // ============================================================
    // Layer 1: Run the Rust PROVER with Julia's challenges and
    //          assert transcript entries match byte-for-byte.
    // ============================================================
    let (mut prover, _s1) = SumcheckProverInstance::new(f.clone(), b1.clone(), h1);

    for round in 0..(k - 1) {
        let ri = bf32(tv.challenges[round]);
        let _si = prover.fold(ri);
    }

    assert_eq!(
        prover.transcript.len(),
        tv.prover_transcript_len,
        "transcript length mismatch: Rust {} vs Julia {}",
        prover.transcript.len(),
        tv.prover_transcript_len,
    );

    for (i, ((rs0, rs1, rs2), julia_entry)) in prover
        .transcript
        .iter()
        .zip(tv.full_transcript.iter())
        .enumerate()
    {
        let js0 = bf32(julia_entry[0]);
        let js1 = bf32(julia_entry[1]);
        let js2 = bf32(julia_entry[2]);
        assert_eq!(
            (*rs0, *rs1, *rs2), (js0, js1, js2),
            "transcript entry {} mismatch:\n  Rust:  ({:#010x}, {:#010x}, {:#010x})\n  Julia: ({:#010x}, {:#010x}, {:#010x})",
            i, rs0.to_u128(), rs1.to_u128(), rs2.to_u128(),
            js0.to_u128(), js1.to_u128(), js2.to_u128(),
        );
    }
    eprintln!(
        "Layer 1 PASSED: {} transcript entries match byte-for-byte",
        prover.transcript.len()
    );

    // ============================================================
    // Layer 2: Run the Rust VERIFIER on the matched transcript
    //          and check it accepts.
    // ============================================================
    let (mut verifier, _g1) =
        SumcheckVerifierInstance::new(b1.clone(), h1, prover.transcript.clone());

    for round in 0..(k - 1) {
        let ri = bf32(tv.challenges[round]);
        let _gi = verifier.fold(ri);
    }

    let final_r = bf32(tv.final_r);
    let f_eval = bf32(tv.f_eval_at_point);

    // Cross-check: Rust partial_eval matches Julia's f_eval.
    let all_rs: Vec<BinaryElem32> = tv.challenges[..k].iter().map(|&x| bf32(x)).collect();
    let rust_f_eval = f.partial_eval(&all_rs).evals[0];
    assert_eq!(
        rust_f_eval,
        f_eval,
        "f evaluation mismatch: Rust {:#010x} vs Julia {:#010x}",
        rust_f_eval.to_u128(),
        f_eval.to_u128()
    );
    eprintln!("  f(point) matches: {:#010x}", f_eval.to_u128());

    assert!(
        verifier.verify(final_r, f_eval),
        "Rust verifier REJECTED the transcript that Julia accepted!"
    );
    eprintln!("Layer 2 PASSED: Rust verifier ACCEPTED the transcript");
    eprintln!("Full cross-verification OK.");
}
