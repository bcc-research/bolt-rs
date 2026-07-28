//! Microbenchmark to isolate costs inside partial_eval_mixed:
//! embedding (T→U), multiplication (U×U), and the combined fold.
//! Also benchmarks the tower field approach where embedding is free.

use bolt_rs::binary_fields::{embed_byte, BinaryElem, BinaryElem128, BinaryElem32};
use bolt_rs::tower128::{
    partial_eval_tower_rlc, partial_eval_tower_rlc_tiled, partial_eval_tower_rlc_tiled_lut,
    tower_to_mono_lut,
};
use rand::RngExt;
use std::time::Instant;

/// Old nibble-based embedding for comparison.
fn embed_nibble(x: BinaryElem32) -> BinaryElem128 {
    // Inline the nibble LUT approach: 8 lookups
    static LUT: std::sync::OnceLock<[[u128; 16]; 8]> = std::sync::OnceLock::new();
    let lut = LUT.get_or_init(|| {
        let byte_lut = bolt_rs::binary_fields::embed_byte_lut();
        // Reconstruct nibble LUT from byte LUT
        let mut nlut = [[0u128; 16]; 8];
        for ni in 0..8 {
            let byte_idx = ni / 2;
            let is_hi = ni % 2 == 1;
            for bits in 0u32..16 {
                let shifted = if is_hi { bits << 4 } else { bits };
                nlut[ni][bits as usize] = byte_lut[byte_idx][shifted as usize];
            }
        }
        nlut
    });
    let bits = x.to_u128() as u32;
    let mut result = 0u128;
    for nibble_idx in 0..8 {
        let nibble = ((bits >> (nibble_idx * 4)) & 0xF) as usize;
        result ^= lut[nibble_idx][nibble];
    }
    BinaryElem128::from_u128(result)
}

fn main() {
    let log_n = 30;
    let n = 1usize << log_n;
    let half = n / 2;

    eprintln!(
        "Generating random polynomial (2^{} = {} elements, T=BinaryElem32)...",
        log_n, n
    );
    let mut rng = rand::rng();
    let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();
    let r: BinaryElem128 = rng.random();

    // === 1a. Embedding: nibble LUT (8 lookups) ===
    eprintln!(
        "\n--- Embedding: nibble LUT (8 lookups, 2^{} elements) ---",
        log_n
    );
    let t0 = Instant::now();
    let mut sink = 0u128;
    for &x in &poly {
        sink ^= embed_nibble(x).to_u128();
    }
    let dt_nibble = t0.elapsed();
    eprintln!(
        "  Nibble LUT: {:.2?}  ({:.2} ns/elem)",
        dt_nibble,
        dt_nibble.as_nanos() as f64 / n as f64
    );
    if sink == 0xDEAD {
        eprintln!("{}", sink);
    }

    // === 1b. Embedding: byte LUT (4 lookups) ===
    eprintln!(
        "\n--- Embedding: byte LUT (4 lookups, 2^{} elements) ---",
        log_n
    );
    let t0 = Instant::now();
    let embedded: Vec<BinaryElem128> = poly.iter().map(|&x| embed_byte(x)).collect();
    let dt_byte = t0.elapsed();
    eprintln!(
        "  Byte LUT:   {:.2?}  ({:.2} ns/elem)",
        dt_byte,
        dt_byte.as_nanos() as f64 / n as f64
    );
    eprintln!(
        "  Speedup:    {:.2}x",
        dt_nibble.as_nanos() as f64 / dt_byte.as_nanos() as f64
    );

    // === 2. Multiply only: U × U for half elements ===
    eprintln!(
        "\n--- Multiply only (2^{} U multiplications) ---",
        log_n - 1
    );
    let t0 = Instant::now();
    let mut sink2 = BinaryElem128::zero();
    for i in 0..half {
        sink2 = sink2 + r * embedded[i];
    }
    let dt_mul = t0.elapsed();
    eprintln!(
        "  Multiply:   {:.2?}  ({:.2} ns/elem)",
        dt_mul,
        dt_mul.as_nanos() as f64 / half as f64
    );
    if sink2 == BinaryElem128::from_u128(0xDEAD) {
        eprintln!("{}", sink2.to_u128());
    }

    // === 3. First fold — sequential ===
    eprintln!("\n--- First fold seq (2^{} pairs) ---", log_n - 1);
    let t0 = Instant::now();
    let folded: Vec<BinaryElem128> = (0..half)
        .map(|i| {
            let a = BinaryElem128::from(poly[i]);
            let b = BinaryElem128::from(poly[i + half]);
            a + r * (a + b)
        })
        .collect();
    let dt_fold_seq = t0.elapsed();
    eprintln!(
        "  Fold (seq): {:.2?}  ({:.2} ns/pair)",
        dt_fold_seq,
        dt_fold_seq.as_nanos() as f64 / half as f64
    );

    // === 4. First fold — parallel ===
    eprintln!("\n--- First fold par (2^{} pairs) ---", log_n - 1);
    let t0 = Instant::now();
    let _folded_par: Vec<BinaryElem128> = {
        use rayon::prelude::*;
        (0..half)
            .into_par_iter()
            .map(|i| {
                let a = BinaryElem128::from(poly[i]);
                let b = BinaryElem128::from(poly[i + half]);
                a + r * (a + b)
            })
            .collect()
    };
    let dt_fold_par = t0.elapsed();
    eprintln!(
        "  Fold (par): {:.2?}  ({:.2} ns/pair)",
        dt_fold_par,
        dt_fold_par.as_nanos() as f64 / half as f64
    );

    // === 5. Full partial_eval_mixed (7 folds) ===
    // partial_eval_mixed dispatches to fast path for BE32→BE128, so to get
    // a true mono baseline use partial_eval_mixed_generic.
    eprintln!("\n--- partial_eval_mixed (k=7, 2^30 → 2^23) ---");
    let challenges: Vec<BinaryElem128> = (0..7).map(|_| rng.random()).collect();

    eprintln!("  Generic (forced fold-by-fold mono):");
    let t0 = Instant::now();
    let result = bolt_rs::multilinear_poly::partial_eval_mixed_generic::<BinaryElem32, BinaryElem128>(
        &poly,
        &challenges,
    );
    let dt_full = t0.elapsed();
    eprintln!("    {:.2?}", dt_full);

    eprintln!("  Dispatched (uses fast tower path):");
    let t0 = Instant::now();
    let result_dispatch = bolt_rs::multilinear_poly::partial_eval_mixed::<
        BinaryElem32,
        BinaryElem128,
    >(&poly, &challenges);
    let dt_full_dispatch = t0.elapsed();
    eprintln!(
        "    {:.2?}  (speedup: {:.2}x)",
        dt_full_dispatch,
        dt_full.as_nanos() as f64 / dt_full_dispatch.as_nanos() as f64
    );
    assert_eq!(result.evals, result_dispatch.evals, "dispatch mismatch!");

    // === 5b. Fused-LUT partial_eval_mixed (7 folds) ===
    eprintln!("\n--- Fused-LUT partial_eval_mixed (k=7) ---");
    let t0 = Instant::now();
    let result_fused = bolt_rs::multilinear_poly::partial_eval_mixed_fused(&poly, &challenges);
    let dt_full_fused = t0.elapsed();
    eprintln!("  Full fused: {:.2?}", dt_full_fused);
    assert_eq!(result.evals, result_fused.evals, "fused LUT mismatch!");
    eprintln!("  ✅ Matches baseline");

    // === 6. Remaining folds only (no embedding) ===
    eprintln!("\n--- Remaining 6 folds (2^29 → 2^23, pure U) ---");
    let mut buf = folded;
    let remaining_challenges: Vec<BinaryElem128> = (0..6).map(|_| rng.random()).collect();
    let t0 = Instant::now();
    let mut cur_n = half;
    for &rc in &remaining_challenges {
        let new_n = cur_n / 2;
        for i in 0..new_n {
            let sum = buf[i] + buf[i + new_n];
            buf[i] = buf[i] + rc * sum;
        }
        cur_n = new_n;
    }
    let dt_remaining = t0.elapsed();
    eprintln!("  Remaining:  {:.2?}", dt_remaining);

    // === Summary ===
    eprintln!("\n=== Summary: Monolithic GF(2^128) ===");
    eprintln!(
        "  Embed nibble (2^30):  {:.2?}  (8 lookups/elem)",
        dt_nibble
    );
    eprintln!("  Embed byte (2^30):    {:.2?}  (4 lookups/elem)", dt_byte);
    eprintln!("  Multiply (2^29):      {:.2?}", dt_mul);
    eprintln!("  First fold seq (2^29):{:.2?}", dt_fold_seq);
    eprintln!("  First fold par (2^29):{:.2?}", dt_fold_par);
    eprintln!("  Remaining 6 folds:    {:.2?}", dt_remaining);
    eprintln!("  Full partial_eval:    {:.2?}", dt_full);
    eprintln!(
        "  Full FUSED-LUT:       {:.2?}  (speedup: {:.2}x)",
        dt_full_fused,
        dt_full.as_nanos() as f64 / dt_full_fused.as_nanos() as f64
    );

    // === TOWER RLC APPROACH (no embedding, scalar tower mul) ===
    eprintln!("\n\n========== TOWER RLC (NO EMBEDDING) ==========");
    eprintln!("Strategy: directly compute partial_eval as one big RLC in tower form,");
    eprintln!("using TowerGf128 × BinaryElem32 scalar mul (4 base muls, no reduction).");
    eprintln!("Then iso the 2^23 result to mono.");

    eprintln!("\n--- partial_eval_tower_rlc (k=7, 2^30 → 2^23) ---");
    let t0 = Instant::now();
    let tower_rlc_result = partial_eval_tower_rlc(&poly, &challenges);
    let dt_tower_rlc = t0.elapsed();
    eprintln!("  Tower RLC (untiled): {:.2?}", dt_tower_rlc);
    eprintln!("  Output len:          {}", tower_rlc_result.len());

    eprintln!("\n--- partial_eval_tower_rlc_tiled (k=7) ---");
    let t0 = Instant::now();
    let tower_rlc_tiled = partial_eval_tower_rlc_tiled(&poly, &challenges);
    let dt_tower_rlc_tiled = t0.elapsed();
    eprintln!("  Tower RLC (tiled):   {:.2?}", dt_tower_rlc_tiled);
    assert_eq!(tower_rlc_result, tower_rlc_tiled, "tiled mismatch!");
    eprintln!("  ✅ Matches untiled");

    eprintln!("\n--- partial_eval_tower_rlc_tiled_lut (k=7, byte-LUT mul) ---");
    let t0 = Instant::now();
    let tower_rlc_tiled_lut = partial_eval_tower_rlc_tiled_lut(&poly, &challenges);
    let dt_tower_rlc_tiled_lut = t0.elapsed();
    eprintln!("  Tower RLC (LUT):     {:.2?}", dt_tower_rlc_tiled_lut);
    assert_eq!(tower_rlc_result, tower_rlc_tiled_lut, "tiled_lut mismatch!");
    eprintln!("  ✅ Matches untiled");

    eprintln!("\n--- Iso 2^23 results via byte LUT ---");
    let t0 = Instant::now();
    let mono_results: Vec<BinaryElem128> = {
        use rayon::prelude::*;
        tower_rlc_result
            .par_iter()
            .map(|&t| tower_to_mono_lut(t))
            .collect()
    };
    let dt_iso_lut = t0.elapsed();
    eprintln!("  Iso (LUT):    {:.2?}", dt_iso_lut);

    // Verify correctness against mono baseline
    assert_eq!(
        mono_results, result.evals,
        "Tower RLC + iso doesn't match mono partial_eval!"
    );
    eprintln!("  ✅ Output matches mono baseline byte-for-byte");

    let total_tower_rlc = dt_tower_rlc + dt_iso_lut;
    let total_tower_rlc_tiled = dt_tower_rlc_tiled + dt_iso_lut;
    let total_tower_rlc_tiled_lut = dt_tower_rlc_tiled_lut + dt_iso_lut;
    eprintln!("\n=== Tower RLC Summary ===");
    eprintln!("  Untiled compute:      {:.2?}", dt_tower_rlc);
    eprintln!("  Tiled compute:        {:.2?}", dt_tower_rlc_tiled);
    eprintln!("  Tiled-LUT compute:    {:.2?}", dt_tower_rlc_tiled_lut);
    eprintln!("  Iso (byte LUT):       {:.2?}", dt_iso_lut);
    eprintln!(
        "  TOTAL untiled:        {:.2?}  speedup: {:.2}x",
        total_tower_rlc,
        dt_full.as_nanos() as f64 / total_tower_rlc.as_nanos() as f64
    );
    eprintln!(
        "  TOTAL tiled:          {:.2?}  speedup: {:.2}x",
        total_tower_rlc_tiled,
        dt_full.as_nanos() as f64 / total_tower_rlc_tiled.as_nanos() as f64
    );
    eprintln!(
        "  TOTAL tiled-LUT:      {:.2?}  speedup: {:.2}x",
        total_tower_rlc_tiled_lut,
        dt_full.as_nanos() as f64 / total_tower_rlc_tiled_lut.as_nanos() as f64
    );
    eprintln!("  vs mono partial_eval: {:.2?}", dt_full);

    // === Compact comparison for sizes used by various commitment schemes ===
    eprintln!("\n\n========== partial_eval_mixed BE32→BE128 SCHEME-RELEVANT SIZES ==========");
    eprintln!("Format: (log_n → log_n-k):  generic vs dispatched (fast path)\n");

    // We already loaded a 2^30 random T-typed poly (`poly`).
    // Run partial_eval at sizes used by Ligerito (k=7), Brakedown δ=0.02 (k=9), δ=0.07 (k=10).
    let configs = [
        ("Ligerito 30 (k=7, 2^30 → 2^23)", 7),
        ("Brakedown δ=0.02 (k=9,  2^30 → 2^21)", 9),
        ("Brakedown δ=0.07 (k=10, 2^30 → 2^20)", 10),
    ];

    for (label, k) in configs.iter().copied() {
        let chal: Vec<BinaryElem128> = (0..k).map(|_| rng.random()).collect();

        let t0 = Instant::now();
        let g = bolt_rs::multilinear_poly::partial_eval_mixed_generic::<BinaryElem32, BinaryElem128>(
            &poly, &chal,
        );
        let dt_g = t0.elapsed();

        let t0 = Instant::now();
        let f = bolt_rs::multilinear_poly::partial_eval_mixed::<BinaryElem32, BinaryElem128>(
            &poly, &chal,
        );
        let dt_f = t0.elapsed();

        assert_eq!(g.evals, f.evals, "dispatch vs generic mismatch at k={}", k);

        eprintln!("  [{}]", label);
        eprintln!("    generic:    {:.2?}", dt_g);
        eprintln!(
            "    dispatched: {:.2?}  ({:.2}x speedup)",
            dt_f,
            dt_g.as_nanos() as f64 / dt_f.as_nanos() as f64
        );
    }
}
