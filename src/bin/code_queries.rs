//! Code-distance query calculator and merkle-batching proof-size simulator.
//!
//! Computes the number of queries needed to achieve a target soundness for
//! a linear code. Two code families are supported, each with a single
//! canonical per-query soundness formula:
//!
//!   * **Reed-Solomon**: per-query error ≈ ρ = 1 − δ (BCIKS '20 proximity
//!     gap, same numerical value as the conjectured capacity bound).
//!   * **General linear code**: per-query error = 1 − δ/3 (Ligero /
//!     Brakedown interleaved-code proximity-gap theorem).
//!
//! In piecewise (tensor) mode the two sides are asymmetric by design:
//! one layer is Reed-Solomon and the other is a general linear code
//! (this matches Bolt's sketch code: inner RS row code × outer expander).
//! You must supply both an RS side and a general side — the tool enforces
//! this to keep the piecewise analysis honest.
//!
//! Examples:
//!
//!   # Standalone Reed-Solomon code, rate 1/2, 100-bit security
//!   cargo run --release --bin code_queries -- --rs-rate 0.5 --security 100
//!
//!   # Standalone general code, δ = 0.25, 80-bit security
//!   cargo run --release --bin code_queries -- --general-distance 0.25 --security 80
//!
//!   # Bolt-style piecewise: inner RS rate 0.5, outer general δ = 0.5
//!   cargo run --release --bin code_queries -- \
//!       --rs-rate 0.5 --general-distance 0.5 --security 100
//!
//!   # Same as above + simulate batched merkle proof at 2^20 leaves of 1 KB
//!   cargo run --release --bin code_queries -- \
//!       --rs-rate 0.5 --general-distance 0.5 --security 100 \
//!       --log-leaves 20 --leaf-bytes 1024

use rand::{RngExt, SeedableRng};

#[derive(Default)]
struct Args {
    // Reed-Solomon side (standalone OR RS part of piecewise).
    rs_distance: Option<f64>,
    rs_rate: Option<f64>,
    // General-linear side (standalone OR general part of piecewise).
    general_distance: Option<f64>,
    general_rate: Option<f64>,
    // Piecewise length ratio = len(RS side) / len(general side).
    // Default 0.25 matches the Bolt concrete instantiation (α=1/8, ρ=1/2).
    ratio: Option<f64>,
    // Security target in bits.
    security: f64,
    // Merkle batching simulation.
    log_leaves: Option<usize>,
    leaves: Option<usize>,
    queries: Option<usize>,
    leaf_bytes: Option<usize>,
    // Full proof size mode.
    scheme: Option<String>,
    log_poly: Option<usize>,
}

fn parse_f64(flag: &str, v: &str) -> f64 {
    v.parse()
        .unwrap_or_else(|_| panic!("{} expects f64, got {:?}", flag, v))
}

fn parse_usize(flag: &str, v: &str) -> usize {
    v.parse()
        .unwrap_or_else(|_| panic!("{} expects usize, got {:?}", flag, v))
}

/// Format a byte count as "X.YY MB (Z bytes)" / "X.YY KB (Z bytes)" / "Z bytes".
fn fmt_bytes(b: usize) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let bf = b as f64;
    if bf >= GB {
        format!("{:.2} GB ({} bytes)", bf / GB, b)
    } else if bf >= MB {
        format!("{:.2} MB ({} bytes)", bf / MB, b)
    } else if bf >= KB {
        format!("{:.2} KB ({} bytes)", bf / KB, b)
    } else {
        format!("{} bytes", b)
    }
}

fn parse_args() -> Args {
    let mut a = Args {
        security: 100.0,
        ..Default::default()
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let s = &argv[i];
        let next = || {
            argv.get(i + 1)
                .unwrap_or_else(|| panic!("{} expects a value", s))
        };
        match s.as_str() {
            "--rs-distance" => {
                a.rs_distance = Some(parse_f64(s, next()));
                i += 2;
            }
            "--rs-rate" => {
                a.rs_rate = Some(parse_f64(s, next()));
                i += 2;
            }
            "--general-distance" => {
                a.general_distance = Some(parse_f64(s, next()));
                i += 2;
            }
            "--general-rate" => {
                a.general_rate = Some(parse_f64(s, next()));
                i += 2;
            }
            "--ratio" => {
                a.ratio = Some(parse_f64(s, next()));
                i += 2;
            }
            "--security" => {
                a.security = parse_f64(s, next());
                i += 2;
            }
            "--log-leaves" => {
                a.log_leaves = Some(parse_usize(s, next()));
                i += 2;
            }
            "--leaves" => {
                a.leaves = Some(parse_usize(s, next()));
                i += 2;
            }
            "--queries" => {
                a.queries = Some(parse_usize(s, next()));
                i += 2;
            }
            "--leaf-bytes" => {
                a.leaf_bytes = Some(parse_usize(s, next()));
                i += 2;
            }
            "--scheme" => {
                a.scheme = Some(next().to_string());
                i += 2;
            }
            "--log-poly" => {
                a.log_poly = Some(parse_usize(s, next()));
                i += 2;
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            _ => {
                eprintln!("unknown arg: {}", s);
                print_usage();
                std::process::exit(1);
            }
        }
    }
    a
}

fn print_usage() {
    eprintln!("Usage: code_queries [OPTIONS]");
    eprintln!();
    eprintln!("Code mode (choose ONE of the three):");
    eprintln!("  (A) Standalone Reed-Solomon:  --rs-rate R        | --rs-distance D");
    eprintln!("  (B) Standalone general:       --general-rate R   | --general-distance D");
    eprintln!("  (C) Piecewise (Bolt-style):   supply BOTH an RS side and a general side");
    eprintln!("                                 (a single column query is drawn uniformly over");
    eprintln!("                                  the whole codeword and hits each part with");
    eprintln!("                                  probability proportional to its length)");
    eprintln!();
    eprintln!("Piecewise:");
    eprintln!("  --ratio R          length(RS side) / length(general side)  (default: 0.25,");
    eprintln!("                     matches the Bolt concrete instantiation with α=1/8, ρ=1/2)");
    eprintln!();
    eprintln!("Soundness:");
    eprintln!("  --security S       Target security in bits (default: 100)");
    eprintln!();
    eprintln!("Merkle batching simulation (optional):");
    eprintln!("  --log-leaves L     2^L leaves (or use --leaves N for an explicit count)");
    eprintln!("  --leaves N         Explicit leaf count (need not be a power of 2)");
    eprintln!(
        "  --queries Q        Override query count (default: computed from distance + security)"
    );
    eprintln!("  --leaf-bytes B     Bytes per opened leaf (default: 32 — raw 32-byte hash)");
    eprintln!();
    eprintln!("Per-query formulas:");
    eprintln!("  Reed-Solomon (standalone):  error = ρ         (= 1 − δ, RS proximity gap)");
    eprintln!("  General code (standalone):  error = 1 − δ/3   (Ligero / Brakedown)");
    eprintln!("  Piecewise: the per-query formulas are diluted by the per-part hit probability,");
    eprintln!("    since a random column query lands in a given part only with probability");
    eprintln!("    proportional to that part's length. See output for the exact numbers.");
    eprintln!();
    eprintln!("Full proof size (--scheme + --log-poly):");
    eprintln!("  --scheme S         bolt | brakedown-002 | brakedown-007 | ligerito");
    eprintln!("  --log-poly N       log2 of polynomial length (e.g. 30 for 2^30 elements)");
    eprintln!();
    eprintln!("Examples:");
    eprintln!("  cargo run --release --bin code_queries -- --scheme bolt --log-poly 30");
    eprintln!("  cargo run --release --bin code_queries -- --scheme ligerito --log-poly 30");
    eprintln!("  cargo run --release --bin code_queries -- --scheme brakedown-002 --log-poly 30");
}

/// Compute queries for a per-query soundness error `e` and target `lambda`
/// bits. Returns ⌈λ / −log₂(e)⌉, or `usize::MAX` if `e ∉ (0, 1)`.
fn queries_for_error(e: f64, lambda: f64) -> usize {
    if !(0.0..1.0).contains(&e) || lambda <= 0.0 {
        return usize::MAX;
    }
    let bits_per_query = -e.log2();
    if bits_per_query <= 0.0 {
        return usize::MAX;
    }
    (lambda / bits_per_query).ceil() as usize
}

#[derive(Clone, Copy)]
enum CodeKind {
    Rs,
    General,
}

impl CodeKind {
    fn label(self) -> &'static str {
        match self {
            CodeKind::Rs => "Reed-Solomon",
            CodeKind::General => "General linear",
        }
    }
    fn formula_label(self) -> &'static str {
        match self {
            CodeKind::Rs => "RS proximity gap (≈ ρ)",
            CodeKind::General => "Ligero / Brakedown (1 − δ/3)",
        }
    }
    /// Per-query soundness error for the canonical formula of this code kind.
    fn per_query_error(self, delta: f64) -> f64 {
        match self {
            CodeKind::Rs => 1.0 - delta, // ρ
            CodeKind::General => 1.0 - delta / 3.0,
        }
    }
}

/// (delta, kind) pair describing one code.
#[derive(Clone, Copy)]
struct Code {
    delta: f64,
    kind: CodeKind,
}

impl Code {
    fn rate(&self) -> f64 {
        1.0 - self.delta
    }
    fn queries(&self, lambda: f64) -> usize {
        queries_for_error(self.kind.per_query_error(self.delta), lambda)
    }
}

fn print_single_code(c: Code, lambda: f64) {
    let e = c.kind.per_query_error(c.delta);
    let q = c.queries(lambda);
    println!();
    println!("=== Standalone {} code ===", c.kind.label());
    println!("  relative distance δ : {:.4}", c.delta);
    println!("  rate ρ              : {:.4}", c.rate());
    println!("  security target     : {} bits", lambda);
    println!();
    println!(
        "  {:<32}  {:>14}  {:>10}",
        "Formula", "per-query err", "queries"
    );
    println!("  {}", "-".repeat(62));
    println!("  {:<32}  {:>14.6}  {:>10}", c.kind.formula_label(), e, q);
}

/// Piecewise analysis: matches Bolt §7.3 (concrete instantiation). The
/// verifier makes two **independent** query pools against the interleaved
/// sketched code — `q_gen` row queries to the general-part matrix X and
/// `q_rs` row queries to the RS-part matrix Y:
///
///   q_gen = ⌈λ / −log₂(1 − γ/3)⌉    (Ligero / Brakedown with γ' = γ/3)
///   q_rs  = ⌈λ / −log₂(1 − δ/2)⌉    (RS unique decoding with δ' = δ/2)
///
/// The total is **additive**: `total = q_gen + q_rs`. See Lemma 5.1 and the
/// §7.3 line "λ · [1/−log(1−γ/3) + 1/−log(1−1/4)] queries to the rows of the
/// input matrix" for rate-1/2 Reed-Solomon (δ = 1/2 ⟹ δ/2 = 1/4).
fn print_piecewise(rs: Code, gen: Code, ratio: f64, lambda: f64) {
    assert!(matches!(rs.kind, CodeKind::Rs));
    assert!(matches!(gen.kind, CodeKind::General));

    // General part: Ligero/Brakedown at γ' = γ/3.
    let miss_gen = 1.0 - gen.delta / 3.0;
    // RS part: unique decoding at δ' = δ/2 (Bolt §7.3).
    let miss_rs = 1.0 - rs.delta / 2.0;

    let q_gen = queries_for_error(miss_gen, lambda);
    let q_rs = queries_for_error(miss_rs, lambda);
    let total = q_gen.saturating_add(q_rs);

    println!();
    println!("=== Piecewise analysis (Bolt §7.3) ===");
    println!(
        "  General part  : δ = {:.4}, ρ = {:.4}",
        gen.delta,
        gen.rate()
    );
    println!(
        "  RS part       : δ = {:.4}, ρ = {:.4}",
        rs.delta,
        rs.rate()
    );
    println!(
        "  length ratio  : {:.4}  (= len(RS) / len(general), informational)",
        ratio
    );
    println!("  security      : {} bits", lambda);
    println!();
    println!(
        "  {:<14}  {:<32}  {:>14}  {:>10}",
        "Query pool", "Per-query miss formula", "per-query err", "queries"
    );
    println!("  {}", "-".repeat(78));
    println!(
        "  {:<14}  {:<32}  {:>14.6}  {:>10}",
        "general rows", "1 − γ/3  (Ligero / Brakedown)", miss_gen, q_gen
    );
    println!(
        "  {:<14}  {:<32}  {:>14.6}  {:>10}",
        "RS rows", "1 − δ/2  (RS unique decoding)", miss_rs, q_rs
    );
    println!();
    println!(
        "  Total query budget           : {}  (= q_gen + q_rs, independent pools)",
        total
    );
    println!();
    println!("  Computation steps:");
    println!("    miss_gen  = 1 − γ/3");
    println!("              = 1 − {:.4}/3  =  {:.6}", gen.delta, miss_gen);
    println!("    miss_rs   = 1 − δ/2");
    println!("              = 1 − {:.4}/2  =  {:.6}", rs.delta, miss_rs);
    println!("    q_gen     = ⌈λ / −log₂(miss_gen)⌉");
    println!(
        "              = ⌈{} / {:.6}⌉  =  {}",
        lambda,
        -miss_gen.log2(),
        q_gen
    );
    println!("    q_rs      = ⌈λ / −log₂(miss_rs)⌉");
    println!(
        "              = ⌈{} / {:.6}⌉  =  {}",
        lambda,
        -miss_rs.log2(),
        q_rs
    );
    println!("    total     = q_gen + q_rs");
    println!("              = {} + {}  =  {}", q_gen, q_rs, total);
    println!();
    println!("  The general-row and RS-row queries are independent pools drawn against two");
    println!("  separate sub-matrices (rows of X and rows of Y respectively). The total query");
    println!("  count is the sum, matching Lemma 5.1 / §7.3 of the Bolt paper.");
}

/// Pure combinatorial simulator of `MerkleTree::prove`'s `ith_layer_prove`
/// dedup logic — replicates the production code exactly (merkle_tree.rs:378)
/// but tracks only sibling counts, never hashes. Lets us measure batching at
/// tree sizes that are too large to materialise (e.g. 2^30 leaves).
fn simulate_batched_sibling_count(n: usize, sorted_queries: &[usize]) -> (usize, usize) {
    let mut queries: Vec<usize> = sorted_queries.iter().map(|q| q - 1).collect();
    let mut qlen = queries.len();

    let depth = if n <= 1 {
        0
    } else {
        (n as f64).log2().ceil() as usize
    };

    let mut sibling_count = 0usize;

    for _ in 0..depth {
        let mut next_qlen = 0usize;
        let mut i = 0usize;
        while i < qlen {
            let query = queries[i];
            let sibling = query ^ 1;

            queries[next_qlen] = query >> 1;
            next_qlen += 1;

            if i == qlen - 1 {
                sibling_count += 1;
                break;
            }
            if query % 2 != 0 {
                sibling_count += 1;
                i += 1;
            } else if i + 1 < qlen && queries[i + 1] == sibling {
                i += 2;
            } else {
                sibling_count += 1;
                i += 1;
            }
        }
        qlen = next_qlen;
    }

    (sibling_count, depth)
}

fn measure_merkle_batching(n: usize, q: usize, leaf_bytes: usize, seed: u64) {
    println!();
    println!("=== Merkle batching (simulated) ===");
    println!(
        "  leaves              : {}  (≈ 2^{:.2})",
        n,
        (n as f64).log2()
    );
    println!("  leaf bytes          : {}", leaf_bytes);
    println!("  query count         : {}", q);

    if q > n {
        println!("  (queries > leaves; clamping to leaves)");
    }
    let q = q.min(n);

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

    use std::collections::HashSet;
    let mut chosen: HashSet<usize> = HashSet::with_capacity(q);
    while chosen.len() < q {
        let r = (rng.random::<u64>() as usize % n) + 1;
        chosen.insert(r);
    }
    let mut queries: Vec<usize> = chosen.into_iter().collect();
    queries.sort();

    let t0 = std::time::Instant::now();
    let (sibling_nodes, depth) = simulate_batched_sibling_count(n, &queries);
    let t_sim = t0.elapsed();

    let sibling_bytes = sibling_nodes * 32;
    let naive_nodes = q * depth;
    let saved = naive_nodes.saturating_sub(sibling_nodes);
    let savings_pct = if naive_nodes > 0 {
        100.0 * saved as f64 / naive_nodes as f64
    } else {
        0.0
    };

    let opened_leaf_bytes = q * leaf_bytes;
    let total_proof_bytes = sibling_bytes + opened_leaf_bytes;

    println!("  tree depth          : {}", depth);
    println!("  simulate time       : {:.2?}", t_sim);
    println!();
    println!("  {:<32}  {}", "naive sibling nodes (q×depth)", naive_nodes);
    println!("  {:<32}  {}", "batched sibling nodes", sibling_nodes);
    println!(
        "  {:<32}  {}  ({:.2}% fewer nodes)",
        "nodes saved by batching", saved, savings_pct
    );
    println!();
    println!(
        "  {:<32}  {}",
        "sibling bytes (32 × nodes)",
        fmt_bytes(sibling_bytes)
    );
    println!(
        "  {:<32}  {}",
        "opened leaf bytes (q × leaf)",
        fmt_bytes(opened_leaf_bytes)
    );
    println!(
        "  {:<32}  {}",
        "TOTAL proof size",
        fmt_bytes(total_proof_bytes)
    );
    println!();
    println!(
        "  Per-query average: naive siblings {:.2}, batched siblings {:.2}",
        naive_nodes as f64 / q as f64,
        sibling_nodes as f64 / q as f64
    );
    println!(
        "  Per-query total bytes: {:.1}",
        total_proof_bytes as f64 / q as f64
    );
    println!();
    println!("  Computation steps:");
    println!("    sibling_bytes     = batched_nodes × 32");
    println!(
        "                      = {} × 32  =  {}",
        sibling_nodes,
        fmt_bytes(sibling_bytes)
    );
    println!("    opened_leaf_bytes = q × leaf_bytes");
    println!(
        "                      = {} × {}  =  {}",
        q,
        leaf_bytes,
        fmt_bytes(opened_leaf_bytes)
    );
    println!("    TOTAL             = sibling_bytes + opened_leaf_bytes");
    println!("                      =  {}", fmt_bytes(total_proof_bytes));
}

/// Resolve a `(distance, rate)` flag pair into a distance in (0, 1).
/// Exactly zero or one of the two must be set.
fn resolve_delta(distance: Option<f64>, rate: Option<f64>, flag_pair: &str) -> Option<f64> {
    match (distance, rate) {
        (Some(d), None) => Some(d),
        (None, Some(r)) => Some(1.0 - r),
        (None, None) => None,
        (Some(_), Some(_)) => {
            eprintln!(
                "error: {} — supply only one of distance / rate, not both",
                flag_pair
            );
            std::process::exit(1);
        }
    }
}

fn validate_delta(delta: f64, flag: &str) {
    if !(0.0..1.0).contains(&delta) {
        eprintln!("error: {} must give δ ∈ (0, 1), got {}", flag, delta);
        std::process::exit(1);
    }
}

// =====================================================================
// Proof size computation for concrete schemes.
//
// NOTE: These compute only the *commitment opening* component of proof
// size (opened columns/rows + batched Merkle proofs). They do NOT
// include the full IOP proof which may have additional components:
//   - Bolt: this is the complete proof (no LC, no inner PCS)
//   - Brakedown: includes LC (random linear combination) but not
//     the inner IOP messages
//   - Ligerito: includes all recursive levels, yr, and sumcheck
//     transcript — this IS the complete proof
//
// For RAA/Blaze proof sizes, see Blaze paper (ePrint 2024/1609)
// Section 8.2, Figure 4. Blaze proofs are a composition of RAA
// column openings + an inner Basefold proof, so a simple formula
// doesn't capture the full size.
// =====================================================================

fn proof_size_bolt(log_poly: usize, security: f64) {
    let log_m = log_poly - 7; // msg cols
    let log_n = 7usize; // 128 rows
    let n_rows = 1usize << log_n;
    let msg_len = 1usize << log_m;
    let compression = 8;
    let num_constraints = msg_len / compression;
    let inv_rate = 2;
    let rs_block = num_constraints * inv_rate;
    let total_cols = msg_len + rs_block;
    let elem_t = 4usize;
    let leaf_bytes = n_rows * elem_t;

    let delta_gen = 0.095;
    let delta_rs = 0.5;
    let miss_gen = 1.0 - delta_gen / 3.0;
    let miss_rs = 1.0 - delta_rs / 2.0;
    let q_gen = queries_for_error(miss_gen, security);
    let q_rs = queries_for_error(miss_rs, security);
    let q = q_gen + q_rs;

    println!();
    println!(
        "=== Bolt proof size (2^{}, δ_gen={}, RS rate 1/{}) ===",
        log_poly, delta_gen, inv_rate
    );
    println!(
        "  Matrix: {} rows × {} cols (2^{:.1})",
        n_rows,
        total_cols,
        (total_cols as f64).log2()
    );
    println!(
        "  msg_len=2^{}, constraints=2^{}, RS block=2^{:.1}",
        log_m,
        (num_constraints as f64).log2() as usize,
        (rs_block as f64).log2()
    );
    println!(
        "  q_gen={} (1−δ/3={:.6}), q_rs={} (1−δ/2={:.6}), total q={}",
        q_gen, miss_gen, q_rs, miss_rs, q
    );
    println!("  leaf = {} rows × {}B = {}B", n_rows, elem_t, leaf_bytes);
    println!();

    let opened = q * leaf_bytes;
    let (sibling_nodes, _) =
        simulate_batched_sibling_count(total_cols, &random_queries(total_cols, q, 0xC0FFEE));
    let merkle = sibling_nodes * 32;

    println!(
        "  {:<32}  {}",
        "Opened columns (q × leaf)",
        fmt_bytes(opened)
    );
    println!("  {:<32}  {}", "Merkle proof (batched)", fmt_bytes(merkle));
    let total = opened + merkle;
    println!("  {:<32}  {}", "TOTAL", fmt_bytes(total));
}

fn proof_size_brakedown(
    log_poly: usize,
    security: f64,
    delta: f64,
    log_n: usize,
    log_m: usize,
    rate: f64,
) {
    let n_rows = 1usize << log_n;
    let msg_len = 1usize << log_m;
    let cw_len = (msg_len as f64 / rate).round() as usize;
    let elem_t = 4usize;
    let leaf_bytes = n_rows * elem_t;

    let miss = 1.0 - delta / 3.0;
    let q = queries_for_error(miss, security);

    println!();
    println!(
        "=== Brakedown proof size (2^{}, δ={}, rate={:.3}) ===",
        log_poly, delta, rate
    );
    println!(
        "  Matrix: {} rows × {} cols (2^{:.1})",
        n_rows,
        cw_len,
        (cw_len as f64).log2()
    );
    println!("  msg_len=2^{}, cw_len={}", log_m, cw_len);
    println!("  q={} (1−δ/3={:.6})", q, miss);
    println!("  leaf = {} rows × {}B = {}B", n_rows, elem_t, leaf_bytes);
    println!();

    let opened = q * leaf_bytes;
    let (sibling_nodes, _) =
        simulate_batched_sibling_count(cw_len, &random_queries(cw_len, q, 0xC0FFEE));
    let merkle = sibling_nodes * 32;
    let lc = msg_len * 16; // LC over 128-bit

    println!(
        "  {:<32}  {}",
        "Opened columns (q × leaf)",
        fmt_bytes(opened)
    );
    println!("  {:<32}  {}", "Merkle proof (batched)", fmt_bytes(merkle));
    println!(
        "  {:<32}  {}",
        "Linear combination (msg×128b)",
        fmt_bytes(lc)
    );
    let total = opened + merkle + lc;
    println!("  {:<32}  {}", "TOTAL", fmt_bytes(total));
}

fn proof_size_ligerito(log_poly: usize, security: f64) {
    // Ligerito config_30 parameters (T=32, U=128, rate 1/2).
    // For other sizes we'd need different configs; for now support 20/23/24/25/30.
    struct LigeritoConfig {
        initial_dims: (usize, usize), // (msg_cols, num_rows)
        dims: Vec<(usize, usize)>,
        ks: Vec<usize>,
    }
    let config = match log_poly {
        20 => LigeritoConfig {
            initial_dims: (1 << 14, 1 << 6),
            dims: vec![(1 << 10, 1 << 4)],
            ks: vec![4],
        },
        23 => LigeritoConfig {
            initial_dims: (1 << 19, 1 << 4),
            dims: vec![(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
            ks: vec![4, 4],
        },
        24 => LigeritoConfig {
            initial_dims: (1 << 18, 1 << 6),
            dims: vec![(1 << 14, 1 << 4), (1 << 10, 1 << 4)],
            ks: vec![4, 4],
        },
        25 => LigeritoConfig {
            initial_dims: (1 << 20, 1 << 5),
            dims: vec![(1 << 16, 1 << 4), (1 << 12, 1 << 4)],
            ks: vec![4, 4],
        },
        30 => LigeritoConfig {
            initial_dims: (1 << 23, 1 << 7),
            dims: vec![(1 << 19, 1 << 4), (1 << 15, 1 << 4), (1 << 11, 1 << 4)],
            ks: vec![4, 4, 4],
        },
        _ => {
            eprintln!("error: ligerito proof size only supports --log-poly 20|23|24|25|30");
            std::process::exit(1);
        }
    };

    let inv_rate = 2usize;
    let elem_t = 4usize;
    let elem_u = 16usize;
    let hash_size = 32usize;

    let delta_rs = 0.5;
    let miss_rs = 1.0 - delta_rs / 2.0;
    let q = queries_for_error(miss_rs, security);

    println!();
    println!(
        "=== Ligerito proof size (2^{}, T=32, U=128, rate 1/{}) ===",
        log_poly, inv_rate
    );
    println!("  q={} (unique decoding, 1−δ/2={:.6})", q, miss_rs);
    println!();

    let (init_msg, init_rows) = config.initial_dims;
    let init_block = init_msg * inv_rate;
    let init_log = (init_block as f64).log2() as usize;
    let init_leaf = init_rows * elem_t;

    // Level 0 (T=32-bit)
    let opened_0 = q * init_leaf;
    let queries_0 = random_queries(init_block, q, 0xC0FFEE);
    let (sib_0, _) = simulate_batched_sibling_count(init_block, &queries_0);
    let merkle_0 = sib_0 * hash_size;

    println!("  Level 0 (initial, T=32-bit):");
    println!(
        "    2^{} leaves, {} cols × {}B = {}B/row",
        init_log, init_rows, elem_t, init_leaf
    );
    println!("    {:<30}  {}", "Opened rows", fmt_bytes(opened_0));
    println!(
        "    {:<30}  {}",
        "Merkle proof (batched)",
        fmt_bytes(merkle_0)
    );

    let mut total_opened = opened_0;
    let mut total_merkle = merkle_0;

    // Recursive levels (U=128-bit)
    let n_levels = config.dims.len();
    for (i, &(msg_i, rows_i)) in config.dims.iter().enumerate() {
        let block_i = msg_i * inv_rate;
        let log_i = (block_i as f64).log2() as usize;
        let leaf_i = rows_i * elem_u;

        let opened_i = q * leaf_i;
        let queries_i = random_queries(block_i, q, 0xC0FFEE + i as u64 + 1);
        let (sib_i, _) = simulate_batched_sibling_count(block_i, &queries_i);
        let merkle_i = sib_i * hash_size;

        let label = if i == n_levels - 1 { "final" } else { "" };
        println!(
            "  Level {} (U=128-bit{}):",
            i + 1,
            if label.is_empty() {
                String::new()
            } else {
                format!(", {}", label)
            }
        );
        println!(
            "    2^{} leaves, {} cols × {}B = {}B/row",
            log_i, rows_i, elem_u, leaf_i
        );
        println!("    {:<30}  {}", "Opened rows", fmt_bytes(opened_i));
        println!(
            "    {:<30}  {}",
            "Merkle proof (batched)",
            fmt_bytes(merkle_i)
        );

        total_opened += opened_i;
        total_merkle += merkle_i;
    }

    // yr: remaining poly after all sumcheck folds
    let total_folds: usize = config.ks.iter().sum();
    let yr_len = init_msg >> total_folds;
    let yr_bytes = yr_len * elem_u;

    // Sumcheck transcript: initial_k + sum(ks) rounds, but with glue the count
    // differs. Use the formula: initial_k + sum(ks) - 1 + (recursive_steps - 1)
    // for introduce_new. Actually just compute: ks[0] folds + for each non-final
    // step: introduce_new (1) + ks[i+1] folds. Total transcript entries =
    // ks[0] + sum_{i>0}(1 + ks[i]).
    let transcript_entries = config.ks[0] + config.ks[1..].iter().map(|&k| 1 + k).sum::<usize>();
    let transcript_bytes = transcript_entries * 3 * elem_u;

    let roots = (1 + n_levels) * hash_size;

    println!("  Other:");
    println!(
        "    {:<30}  {} (2^{} × {}B)",
        "yr",
        fmt_bytes(yr_bytes),
        (yr_len as f64).log2() as usize,
        elem_u
    );
    println!(
        "    {:<30}  {} ({} entries × 3 × {}B)",
        "Sumcheck transcript",
        fmt_bytes(transcript_bytes),
        transcript_entries,
        elem_u
    );
    println!(
        "    {:<30}  {} ({} × {}B)",
        "Merkle roots",
        fmt_bytes(roots),
        1 + n_levels,
        hash_size
    );

    let total = total_opened + total_merkle + yr_bytes + transcript_bytes + roots;
    println!();
    println!(
        "  {:<32}  {}",
        "Opened rows (all levels)",
        fmt_bytes(total_opened)
    );
    println!(
        "  {:<32}  {}",
        "Merkle proofs (all levels)",
        fmt_bytes(total_merkle)
    );
    println!(
        "  {:<32}  {}",
        "yr + transcript + roots",
        fmt_bytes(yr_bytes + transcript_bytes + roots)
    );
    println!("  {:<32}  {}", "TOTAL", fmt_bytes(total));
}

fn random_queries(n: usize, q: usize, seed: u64) -> Vec<usize> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let q = q.min(n);
    let mut chosen = std::collections::HashSet::with_capacity(q);
    while chosen.len() < q {
        let r = (rng.random::<u64>() as usize % n) + 1;
        chosen.insert(r);
    }
    let mut v: Vec<usize> = chosen.into_iter().collect();
    v.sort();
    v
}

fn main() {
    let args = parse_args();

    // If --scheme is given, skip the code analysis and go straight to proof size.
    if let Some(scheme) = &args.scheme {
        let log_poly = args.log_poly.unwrap_or_else(|| {
            eprintln!("error: --scheme requires --log-poly");
            std::process::exit(1);
        });
        match scheme.as_str() {
            "bolt" => proof_size_bolt(log_poly, args.security),
            "brakedown-002" => proof_size_brakedown(log_poly, args.security, 0.02, 9, 21, 0.704),
            "brakedown-007" => proof_size_brakedown(log_poly, args.security, 0.07, 10, 20, 0.581),
            "ligerito" => proof_size_ligerito(log_poly, args.security),
            _ => {
                eprintln!("error: unknown scheme {:?} (expected bolt|brakedown-002|brakedown-007|ligerito)", scheme);
                std::process::exit(1);
            }
        }
        return;
    }

    let rs_delta = resolve_delta(args.rs_distance, args.rs_rate, "--rs-distance / --rs-rate");
    let gen_delta = resolve_delta(
        args.general_distance,
        args.general_rate,
        "--general-distance / --general-rate",
    );

    if let Some(d) = rs_delta {
        validate_delta(d, "--rs-*");
    }
    if let Some(d) = gen_delta {
        validate_delta(d, "--general-*");
    }

    // Dispatch: standalone RS | standalone general | piecewise.
    let mut piecewise_budget: Option<usize> = None;
    let reference_code: Code = match (rs_delta, gen_delta) {
        (Some(d), None) => {
            let c = Code {
                delta: d,
                kind: CodeKind::Rs,
            };
            print_single_code(c, args.security);
            c
        }
        (None, Some(d)) => {
            let c = Code {
                delta: d,
                kind: CodeKind::General,
            };
            print_single_code(c, args.security);
            c
        }
        (Some(rs_d), Some(gen_d)) => {
            let rs = Code {
                delta: rs_d,
                kind: CodeKind::Rs,
            };
            let gen = Code {
                delta: gen_d,
                kind: CodeKind::General,
            };
            let ratio = args.ratio.unwrap_or(0.25);
            if ratio <= 0.0 || !ratio.is_finite() {
                eprintln!("error: --ratio must be a positive finite float");
                std::process::exit(1);
            }
            print_piecewise(rs, gen, ratio, args.security);
            // Reference for merkle query count: Bolt §7.3 additive budget.
            let miss_gen = 1.0 - gen.delta / 3.0;
            let miss_rs = 1.0 - rs.delta / 2.0;
            let q_gen = queries_for_error(miss_gen, args.security);
            let q_rs = queries_for_error(miss_rs, args.security);
            let q = q_gen.saturating_add(q_rs);
            // Wrap in a synthetic Code purely so the merkle path can call
            // `.queries()`; delta/kind are ignored because we pass `q` via
            // --queries or via the closure below.
            piecewise_budget = Some(q);
            Code {
                delta: gen_d,
                kind: CodeKind::General,
            }
        }
        (None, None) => {
            eprintln!(
                "error: supply at least one of --rs-* or --general-* (or both for piecewise)"
            );
            print_usage();
            std::process::exit(1);
        }
    };

    // Merkle batching simulation — only runs if a leaf count was specified.
    let n_leaves: Option<usize> = args.leaves.or_else(|| args.log_leaves.map(|l| 1usize << l));
    if let Some(n) = n_leaves {
        let q = args.queries.unwrap_or_else(|| {
            piecewise_budget.unwrap_or_else(|| reference_code.queries(args.security))
        });
        let leaf_bytes = args.leaf_bytes.unwrap_or(32);
        measure_merkle_batching(n, q, leaf_bytes, 0xC0FFEE);
    }
}
