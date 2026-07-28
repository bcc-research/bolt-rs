//! Search for optimal Merkle commit dimensions (SHA256).
//!
//! For 2^N total field elements (GF(2^32), 4 bytes each), try all splits
//! (nrows, ncols) where nrows * ncols = 2^N and nrows = 2^0, 2^1, ..., 2^N.
//! Each column (nrows elements) is one Merkle leaf.
//!
//! Usage: cargo run --release --bin optimal_commit [-- 30]

use bolt_rs::binary_fields::BinaryElem32;
use bolt_rs::matrix::ColMajorMatrix;
use bolt_rs::sketch_code::encode_poly_matrix_merkle;
use std::time::Instant;

fn bench_commit(log_total: usize) {
    eprintln!(
        "\n=== 2^{} field elements ({:.1} GiB) ===",
        log_total,
        ((1u64 << log_total) * 4) as f64 / (1u64 << 30) as f64
    );
    eprintln!(
        "{:>8} {:>8} {:>12} {:>12} {:>10}",
        "nrows", "ncols", "leaf_bytes", "num_leaves", "time"
    );
    eprintln!("{}", "-".repeat(54));

    let mut best_time = std::time::Duration::MAX;
    let mut best_log_nrows = 0;

    for log_nrows in 0..=log_total {
        let log_ncols = log_total - log_nrows;
        let nrows: usize = 1 << log_nrows;
        let ncols: usize = 1 << log_ncols;

        // Skip if would exceed ~12 GiB
        let total_bytes = (nrows as u64) * (ncols as u64) * 4;
        if total_bytes > 12u64 << 30 {
            eprintln!(
                "{:>8} {:>8} {:>12} {:>12} {:>10}",
                format!("2^{}", log_nrows),
                format!("2^{}", log_ncols),
                format_bytes(nrows * 4),
                ncols,
                "SKIP(mem)"
            );
            continue;
        }

        // Merkle tree needs power-of-2 leaves
        // ncols is already a power of 2

        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        // Fill a subset to make non-trivial (full fill too slow for large ncols)
        let fill = ncols.min(1024);
        let mut rng = rand::rng();
        use rand::RngExt;
        for col in 0..fill {
            for v in mat.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }

        // Warmup
        let _ = encode_poly_matrix_merkle::<BinaryElem32>(&mat);

        // 3 runs, take best
        let mut best = std::time::Duration::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            let _ = encode_poly_matrix_merkle::<BinaryElem32>(&mat);
            let elapsed = t.elapsed();
            if elapsed < best {
                best = elapsed;
            }
        }

        let marker = if best < best_time { " <-- best" } else { "" };
        eprintln!(
            "{:>8} {:>8} {:>12} {:>12} {:>10.3?}{}",
            format!("2^{}", log_nrows),
            format!("2^{}", log_ncols),
            format_bytes(nrows * 4),
            ncols,
            best,
            marker
        );

        if best < best_time {
            best_time = best;
            best_log_nrows = log_nrows;
        }
    }

    let best_log_ncols = log_total - best_log_nrows;
    eprintln!("{}", "-".repeat(54));
    eprintln!(
        "BEST: nrows=2^{} ({}) x ncols=2^{} ({}) = {:.3?}",
        best_log_nrows,
        1usize << best_log_nrows,
        best_log_ncols,
        1usize << best_log_ncols,
        best_time
    );
}

fn format_bytes(b: usize) -> String {
    if b >= 1 << 20 {
        format!("{} MiB", b >> 20)
    } else if b >= 1 << 10 {
        format!("{} KiB", b >> 10)
    } else {
        format!("{} B", b)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let log_totals: Vec<usize> = if args.is_empty() {
        vec![30]
    } else {
        args.iter()
            .map(|s| s.parse().expect("expected integer"))
            .collect()
    };

    for &log_total in &log_totals {
        bench_commit(log_total);
    }
}
