//! Quick single-run benchmarks for all encoding schemes.
//! Bypasses criterion for fast results. Prints step-level timings to stderr
//! in the same format as criterion eprintln lines (parsed by run_benchmarks.sh).

use bolt_rs::binary_fields::{BinaryElem, BinaryElem32};
use bolt_rs::brakedown::{BrakedownEncoder, BrakedownParams};
use bolt_rs::expander::ExpanderMatrix;
use bolt_rs::extension_fields::get_isomorphism;
use bolt_rs::extension_fields::{ConwayGf8, Gf2p32Direct};
use bolt_rs::matrix::ColMajorMatrix;
use bolt_rs::raa::raa_encode_auto;
use bolt_rs::reed_solomon::ReedSolomonEncoding;
use bolt_rs::sketch_code::{
    encode_poly_matrix_merkle_with_hasher, encode_poly_matrix_rs_with_params,
    poly_to_col_major_mat_transposed, sketch_code_opt_8,
};
use bolt_rs::{Blake2bHasher, Blake2sHasher, Blake3Hasher, Keccak256Hasher, Sha256Hasher};
use rand::RngExt;
use std::sync::OnceLock;
use std::time::Instant;

/// Detect total system RAM in GB. Uses sysctl on macOS, /proc/meminfo on Linux.
fn sys_ram_gb() -> usize {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok());
        if let Some(bytes) = out {
            return (bytes / (1024 * 1024 * 1024)) as usize;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
            for line in s.lines() {
                if line.starts_with("MemTotal:") {
                    let kb: u64 = line
                        .split_whitespace()
                        .nth(1)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    return (kb / (1024 * 1024)) as usize;
                }
            }
        }
    }
    0 // unknown
}

// =====================================================================
// Hasher selection (global, set once at startup from --hasher flag).
// =====================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HasherChoice {
    Sha256,
    Blake3,
    Blake2s,
    Blake2b,
    Keccak256,
}

impl HasherChoice {
    fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "sha256" | "sha2" | "sha-256" | "sha-2" => Some(Self::Sha256),
            "blake3" => Some(Self::Blake3),
            "blake2s" => Some(Self::Blake2s),
            "blake2b" => Some(Self::Blake2b),
            "keccak" | "keccak256" => Some(Self::Keccak256),
            _ => None,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Blake3 => "blake3",
            Self::Blake2s => "blake2s",
            Self::Blake2b => "blake2b",
            Self::Keccak256 => "keccak256",
        }
    }
}

static HASHER_CHOICE: OnceLock<HasherChoice> = OnceLock::new();

#[inline]
fn selected_hasher() -> HasherChoice {
    *HASHER_CHOICE.get().unwrap_or(&HasherChoice::Sha256)
}

fn build_merkle_selected<T>(mat: &bolt_rs::matrix::ColMajorMatrix<T>)
where
    T: bolt_rs::binary_fields::BinaryElem + Send + Sync,
{
    match selected_hasher() {
        HasherChoice::Sha256 => {
            let _t = encode_poly_matrix_merkle_with_hasher::<T, Sha256Hasher>(mat);
        }
        HasherChoice::Blake3 => {
            let _t = encode_poly_matrix_merkle_with_hasher::<T, Blake3Hasher>(mat);
        }
        HasherChoice::Blake2s => {
            let _t = encode_poly_matrix_merkle_with_hasher::<T, Blake2sHasher>(mat);
        }
        HasherChoice::Blake2b => {
            let _t = encode_poly_matrix_merkle_with_hasher::<T, Blake2bHasher>(mat);
        }
        HasherChoice::Keccak256 => {
            let _t = encode_poly_matrix_merkle_with_hasher::<T, Keccak256Hasher>(mat);
        }
    }
}

#[cfg(feature = "metal_gpu")]
fn constraints_per_group() -> u32 {
    use std::sync::OnceLock;
    static CPG: OnceLock<u32> = OnceLock::new();
    *CPG.get_or_init(|| {
        std::env::var("BOLT_CONSTRAINTS_PER_GROUP")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v >= 1 && v <= 64)
            .unwrap_or(4)
    })
}

#[cfg(feature = "metal_gpu")]
fn gpu_hash_kind_for(choice: HasherChoice) -> bolt_rs::metal_gpu::GpuHashKind {
    use bolt_rs::metal_gpu::GpuHashKind as K;
    match choice {
        HasherChoice::Sha256 => K::Sha256,
        HasherChoice::Blake3 => K::Blake3,
        HasherChoice::Blake2s => K::Blake2s,
        HasherChoice::Blake2b => K::Blake2b,
        HasherChoice::Keccak256 => K::Keccak256,
    }
}

/// Fill `slice` with deterministic random values, parallelized across rayon
/// worker threads. Each thread gets its own `StdRng` derived from
/// `(seed + thread_index)` so the result is reproducible for a given seed
/// and thread count.
///
/// Replaces the sequential `for col in 0..N { for v in column { *v = rng.random(); } }`
/// patterns that used to dominate `make_mat` time for the wider benches
/// (brakedown's nrows=512 fill was ~3-5 s of single-threaded random gen).
fn fill_random_parallel<T>(slice: &mut [T], seed: u64)
where
    T: Send,
    rand::distr::StandardUniform: rand::distr::Distribution<T>,
{
    use rand::SeedableRng;
    use rayon::prelude::*;
    let nthreads = rayon::current_num_threads().max(1);
    let chunk_size = slice.len().div_ceil(nthreads);
    if chunk_size == 0 {
        return;
    }
    slice
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed.wrapping_add(chunk_idx as u64));
            for v in chunk.iter_mut() {
                *v = rng.random();
            }
        });
}

/// Same as `fill_random_parallel` but uses a thread-local OS-seeded RNG when
/// reproducibility isn't required. Just a convenience to avoid passing a seed
/// at every call site that doesn't care.
fn fill_random_parallel_unseeded<T>(slice: &mut [T])
where
    T: Send,
    rand::distr::StandardUniform: rand::distr::Distribution<T>,
{
    fill_random_parallel(slice, 0xC0FFEE_u64)
}

/// Force-fault every page of `slice` in parallel by writing one byte per
/// page. After lazy `alloc_zeroed`, the underlying memory is just a
/// promise — pages materialize on first touch, and that fault goes
/// through the kernel page-table lock. If the GPU touches these pages
/// during a Metal encode, the faults serialize through the kernel and
/// dominate the encode wall time. Pre-faulting in parallel CPU threads
/// distributes the fault cost and gets it out of the timed region.
fn touch_pages_parallel<T: Send>(slice: &mut [T]) {
    use rayon::prelude::*;
    // Apple Silicon uses 16 KB pages; Linux x86 uses 4 KB. Use the smaller
    // value as the stride so we don't accidentally skip a page on either.
    const PAGE: usize = 4096;
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 || slice.is_empty() {
        return;
    }
    let nthreads = rayon::current_num_threads().max(1);
    let chunk_size = slice.len().div_ceil(nthreads);
    slice.par_chunks_mut(chunk_size).for_each(|chunk| {
        let bytes = chunk.len() * elem_size;
        let base = chunk.as_mut_ptr() as *mut u8;
        let mut off = 0usize;
        while off < bytes {
            unsafe {
                // Read-modify-write keeps the existing value (zero) but
                // forces the page to materialize.
                let p = base.add(off);
                let v = std::ptr::read_volatile(p);
                std::ptr::write_volatile(p, v);
            }
            off += PAGE;
        }
    });
}

/// Allocate a zero-initialized `Vec<T>` via `alloc_zeroed` instead of
/// `vec![T::zero(); n]`. On macOS this goes through `mmap(MAP_ANON)` and
/// returns lazy zero pages — essentially free regardless of size, with
/// pages materialized only on first touch. Avoids the multi-second cost
/// of memset'ing 16 GB of zeros for the wide benches (raa-metal etc.).
///
/// # Safety
/// The all-zero bit pattern must be a valid representation of T. This is
/// true for primitives and for `#[repr(transparent)]` wrappers around
/// primitives — including `BinaryElem32` (transparent over `BinaryPoly32`
/// → `u32`) and `Gf2p32Direct` (`[u8; 4]`).
unsafe fn alloc_zero_vec<T>(n: usize) -> Vec<T> {
    use std::alloc::{alloc_zeroed, Layout};
    if n == 0 {
        return Vec::new();
    }
    let layout = Layout::array::<T>(n).expect("layout");
    let ptr = alloc_zeroed(layout) as *mut T;
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    Vec::from_raw_parts(ptr, n, n)
}

/// Parallel random permutation of `0..n`. Assigns each index a random u64
/// key in parallel, then `par_sort_unstable_by_key`s. Replaces the
/// sequential Fisher-Yates shuffle which was a real bottleneck for the
/// raa benches (n = 2^25 ≈ 33M, ~165 ms per call sequentially).
fn random_permutation_parallel(n: usize, seed: u64) -> Vec<usize> {
    use rand::SeedableRng;
    use rayon::prelude::*;
    let nthreads = rayon::current_num_threads().max(1);
    let chunk = n.div_ceil(nthreads);
    // Pair each i with a per-thread seeded rng key, then sort by key.
    let mut paired: Vec<(u64, usize)> = (0..n).map(|i| (0u64, i)).collect();
    paired
        .par_chunks_mut(chunk.max(1))
        .enumerate()
        .for_each(|(t, slice)| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed.wrapping_add(t as u64));
            for entry in slice.iter_mut() {
                entry.0 = rng.random();
            }
        });
    paired.par_sort_unstable_by_key(|(k, _)| *k);
    paired.into_par_iter().map(|(_, i)| i).collect()
}

fn bench_bolt_cpu() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;

    eprintln!("  [bolt cpu] allocating m=2^{log_m} n=2^{log_n}...");
    let (expander, rs) = sketch_code_opt_8(m, compression);
    let mut poly: Vec<BinaryElem32> = vec![BinaryElem32::zero(); m * n];
    fill_random_parallel_unseeded(&mut poly);
    let mut mat = poly_to_col_major_mat_transposed(&poly, m, n, compression);

    let t0 = Instant::now();

    expander.encode_matrix_inner_product_deferred_opt_8(&mut mat);
    let t_exp = t0.elapsed();

    encode_poly_matrix_rs_with_params(&mut mat, expander.msg_len, expander.num_constraints(), &rs);
    let t_exp_rs = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_cpu_ip_exp8 d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

/// CPU-encode + GPU-hash sync variant of the bolt bench. CPU runs the
/// expander + RS encode normally, then the GPU hashes every column to
/// 32-byte digests, then the CPU assembles the merkle tree from those
/// digests. This isolates the GPU hash-kernel throughput from any
/// pipelining.
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_gpuhash_sync() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;

    eprintln!("  [bolt gpuhash sync] m=2^{log_m} n=2^{log_n}");
    let (expander, rs) = sketch_code_opt_8(m, compression);
    let num_constraints = expander.num_constraints();
    let block_len = rs.block_length();
    let total_cols = expander.msg_len + block_len;
    let _ = degree;

    let make_mat = |seed: u64| {
        let mut poly: Vec<BinaryElem32> = vec![BinaryElem32::zero(); m * n];
        fill_random_parallel(&mut poly, seed);
        poly_to_col_major_mat_transposed(&poly, m, n, compression)
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_sync_bench(
        "bolt",
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_deferred_opt_8(mat);
            encode_poly_matrix_rs_with_params(mat, expander.msg_len, num_constraints, &rs);
        },
        total_cols,
    );
}

/// CPU-encode + GPU-hash pipelined variant of the bolt bench. The GPU
/// starts hashing the message columns the moment the matrix is
/// allocated (they're the input data, already valid); the CPU
/// concurrently runs the expander + RS encode, then waits for the
/// GPU, then GPU-hashes the parity columns, then assembles the tree.
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_gpuhash_pipelined() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;

    eprintln!("  [bolt gpuhash pipelined] m=2^{log_m} n=2^{log_n} (CPU encode ‖ GPU hash)");
    let (expander, rs) = sketch_code_opt_8(m, compression);
    let num_constraints = expander.num_constraints();
    let block_len = rs.block_length();
    let _ = degree;

    let make_mat = |seed: u64| {
        let mut poly: Vec<BinaryElem32> = vec![BinaryElem32::zero(); m * n];
        fill_random_parallel(&mut poly, seed);
        poly_to_col_major_mat_transposed(&poly, m, n, compression)
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "bolt",
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_deferred_opt_8(mat);
            encode_poly_matrix_rs_with_params(mat, expander.msg_len, num_constraints, &rs);
        },
        expander.msg_len,
        block_len,
    );
}

// =====================================================================
// CPU-encode + GPU-hash benches for the other schemes. Each comes in
// sync (encode → hash → build) and pipelined (CPU encode ‖ GPU hash
// msg cols → hash parity cols → build) flavours.
//
// Registered in ALL_BENCHES below as `*-gpuhash-sync` /
// `*-gpuhash-pipelined`; dispatched in main() behind `--gpu-hash` /
// `--gpu-hash-pipelined`.
// =====================================================================

// ---- bolt32 (with degree) ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_sync_with_degree(degree: usize) {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt32-gpuhash-sync d={degree}] m=2^{log_m} n=2^{log_n}");
    let expander = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} d={}", log_m, log_n, degree);
    run_cpu_encode_gpu_hash_sync_bench(
        &format!("bolt32_d{}", degree),
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_deferred_32(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        total_cols,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_pipelined_with_degree(degree: usize) {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt32-gpuhash-pipelined d={degree}] m=2^{log_m} n=2^{log_n}");
    let expander = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} d={}", log_m, log_n, degree);
    run_cpu_encode_gpu_hash_pipelined_bench(
        &format!("bolt32_d{}", degree),
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_deferred_32(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        m,
        rs_block_len,
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_sync() {
    bench_bolt32_gpuhash_sync_with_degree(16);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_sync_d8() {
    bench_bolt32_gpuhash_sync_with_degree(8);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_sync_d12() {
    bench_bolt32_gpuhash_sync_with_degree(12);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_pipelined() {
    bench_bolt32_gpuhash_pipelined_with_degree(16);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_pipelined_d8() {
    bench_bolt32_gpuhash_pipelined_with_degree(8);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_gpuhash_pipelined_d12() {
    bench_bolt32_gpuhash_pipelined_with_degree(12);
}

// ---- interleaved RS ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_interleaved_rs_gpuhash_sync() {
    let log_msg = 23;
    let log_block = 24;
    let n_rows = 128;
    let msg_len = 1 << log_msg;
    let block_len = 1 << log_block;
    eprintln!("  [rs-gpuhash-sync] msg=2^{log_msg} block=2^{log_block} rows={n_rows}");
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(msg_len, block_len);
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n_rows, block_len);
        fill_random_parallel(&mut mat.as_mut_slice()[..msg_len * n_rows], seed);
        mat
    };
    let shape = format!("msg=2^{} block=2^{} rows={}", log_msg, log_block, n_rows);
    run_cpu_encode_gpu_hash_sync_bench(
        "interleaved_rs",
        &shape,
        make_mat,
        |mat| {
            encode_poly_matrix_rs_with_params(mat, 0, msg_len, &rs);
        },
        block_len,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_interleaved_rs_gpuhash_pipelined() {
    let log_msg = 23;
    let log_block = 24;
    let n_rows = 128;
    let msg_len = 1 << log_msg;
    let block_len = 1 << log_block;
    eprintln!("  [rs-gpuhash-pipelined] msg=2^{log_msg} block=2^{log_block} rows={n_rows}");
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(msg_len, block_len);
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n_rows, block_len);
        fill_random_parallel(&mut mat.as_mut_slice()[..msg_len * n_rows], seed);
        mat
    };
    let shape = format!("msg=2^{} block=2^{} rows={}", log_msg, log_block, n_rows);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "interleaved_rs",
        &shape,
        make_mat,
        |mat| {
            encode_poly_matrix_rs_with_params(mat, 0, msg_len, &rs);
        },
        msg_len,
        block_len - msg_len,
    );
}

// ---- brakedown ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_brakedown_gpuhash_sync(
    log_n: usize,
    log_m: usize,
    params: &BrakedownParams,
    delta_label: &str,
) {
    let nrows: usize = 1 << log_n;
    let msg_len: usize = 1 << log_m;
    eprintln!("  [brakedown-gpuhash-sync {delta_label}] n=2^{log_n} m=2^{log_m}");
    let encoder = BrakedownEncoder::new(params.clone(), msg_len);
    let cw_len = encoder.codeword_len();
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
        fill_random_parallel(&mut mat.as_mut_slice()[..msg_len * nrows], seed);
        mat
    };
    let shape = format!("n=2^{} m=2^{} {}", log_n, log_m, delta_label);
    run_cpu_encode_gpu_hash_sync_bench(
        "brakedown",
        &shape,
        make_mat,
        |mat| {
            encoder.encode(mat);
        },
        cw_len,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_brakedown_gpuhash_pipelined(
    log_n: usize,
    log_m: usize,
    params: &BrakedownParams,
    delta_label: &str,
) {
    let nrows: usize = 1 << log_n;
    let msg_len: usize = 1 << log_m;
    eprintln!("  [brakedown-gpuhash-pipelined {delta_label}] n=2^{log_n} m=2^{log_m}");
    let encoder = BrakedownEncoder::new(params.clone(), msg_len);
    let cw_len = encoder.codeword_len();
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
        fill_random_parallel(&mut mat.as_mut_slice()[..msg_len * nrows], seed);
        mat
    };
    let shape = format!("n=2^{} m=2^{} {}", log_n, log_m, delta_label);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "brakedown",
        &shape,
        make_mat,
        |mat| {
            encoder.encode(mat);
        },
        msg_len,
        cw_len - msg_len,
    );
}

// ---- bolt-direct (Conway expander + Gf2p32Direct RS, no iso) ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_direct_gpuhash_sync() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt-direct-gpuhash-sync] m=2^{log_m} n=2^{log_n}");
    let expander = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<Gf2p32Direct>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let data: Vec<Gf2p32Direct> = unsafe { alloc_zero_vec(n * total_cols) };
        let mut mat = ColMajorMatrix::<Gf2p32Direct>::from_vec(data, n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_sync_bench(
        "bolt_direct",
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_conway(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        total_cols,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_direct_gpuhash_pipelined() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt-direct-gpuhash-pipelined] m=2^{log_m} n=2^{log_n}");
    let expander = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<Gf2p32Direct>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let data: Vec<Gf2p32Direct> = unsafe { alloc_zero_vec(n * total_cols) };
        let mut mat = ColMajorMatrix::<Gf2p32Direct>::from_vec(data, n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "bolt_direct",
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_conway(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        m,
        rs_block_len,
    );
}

// ---- bolt-preprocess (preprocessed GF(2^8) expander + BinaryElem32 RS) ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_preprocess_gpuhash_sync() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt-preprocess-gpuhash-sync] m=2^{log_m} n=2^{log_n}");
    let iso = get_isomorphism();
    let expander_conway = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let expander_bf32 =
        expander_conway.map_coeffs(|c| BinaryElem32::from_u128(iso.inverse(c.0 as u32) as u128));
    let num_constraints = expander_bf32.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_sync_bench(
        "bolt_preprocess",
        &shape,
        make_mat,
        |mat| {
            expander_bf32.encode_matrix_inner_product_deferred_32(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        total_cols,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_preprocess_gpuhash_pipelined() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt-preprocess-gpuhash-pipelined] m=2^{log_m} n=2^{log_n}");
    let iso = get_isomorphism();
    let expander_conway = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let expander_bf32 =
        expander_conway.map_coeffs(|c| BinaryElem32::from_u128(iso.inverse(c.0 as u32) as u128));
    let num_constraints = expander_bf32.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "bolt_preprocess",
        &shape,
        make_mat,
        |mat| {
            expander_bf32.encode_matrix_inner_product_deferred_32(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        m,
        rs_block_len,
    );
}

// ---- bolt-xor (GF(2) / XOR-only expander + BinaryElem32 RS) ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_xor_gpuhash_sync() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt-xor-gpuhash-sync] m=2^{log_m} n=2^{log_n}");
    let expander_base = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let expander_xor = expander_base.map_coeffs(|_| BinaryElem32::from_u128(1));
    let num_constraints = expander_xor.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_sync_bench(
        "bolt_xor",
        &shape,
        make_mat,
        |mat| {
            expander_xor.encode_matrix_xor_only(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        total_cols,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_xor_gpuhash_pipelined() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;
    eprintln!("  [bolt-xor-gpuhash-pipelined] m=2^{log_m} n=2^{log_n}");
    let expander_base = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let expander_xor = expander_base.map_coeffs(|_| BinaryElem32::from_u128(1));
    let num_constraints = expander_xor.num_constraints();
    let rs_block_len = num_constraints * 2;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let total_cols = m + rs_block_len;
    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{}", log_m, log_n);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "bolt_xor",
        &shape,
        make_mat,
        |mat| {
            expander_xor.encode_matrix_xor_only(mat);
            encode_poly_matrix_rs_with_params(mat, m, num_constraints, &rs);
        },
        m,
        rs_block_len,
    );
}

// ---- RAA big gpuhash (needs ~16-33 GiB) ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_raa_gpuhash_sync() {
    let log_m = 7;
    let m: usize = 1 << log_m;
    let log_n = 23;
    let msg_n: usize = 1 << log_n;
    let q = 4;
    eprintln!("  [raa-gpuhash-sync] m=2^{log_m} n=2^{log_n} q={q}");
    let n = msg_n * q;
    let total_cols = n;
    let pi1: Vec<usize> = (0..n).collect();
    let pi2: Vec<usize> = (0..n).collect();
    let make_mat = move |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(m, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * msg_n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} q={}", log_m, log_n, q);
    run_cpu_encode_gpu_hash_sync_bench(
        "raa",
        &shape,
        make_mat,
        |mat| {
            raa_encode_auto(mat, msg_n, q, &pi1, &pi2);
        },
        total_cols,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_raa_gpuhash_pipelined() {
    let log_m = 7;
    let m: usize = 1 << log_m;
    let log_n = 23;
    let msg_n: usize = 1 << log_n;
    let q = 4;
    eprintln!("  [raa-gpuhash-pipelined] m=2^{log_m} n=2^{log_n} q={q}");
    let n = msg_n * q;
    let total_cols = n;
    let pi1: Vec<usize> = (0..n).collect();
    let pi2: Vec<usize> = (0..n).collect();
    let make_mat = move |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(m, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * msg_n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} q={}", log_m, log_n, q);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "raa",
        &shape,
        make_mat,
        |mat| {
            raa_encode_auto(mat, msg_n, q, &pi1, &pi2);
        },
        msg_n,
        total_cols - msg_n,
    );
}

// ---- RAA small gpuhash ----
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_raa_small_gpuhash_sync() {
    let log_m = 7;
    let m: usize = 1 << log_m;
    let log_n = 22;
    let msg_n: usize = 1 << log_n;
    let q = 4;
    eprintln!("  [raa-small-gpuhash-sync] m=2^{log_m} n=2^{log_n} q={q}");
    let n = msg_n * q;
    let total_cols = n;
    let pi1: Vec<usize> = (0..n).collect();
    let pi2: Vec<usize> = (0..n).collect();
    let make_mat = move |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(m, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * msg_n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} q={}", log_m, log_n, q);
    run_cpu_encode_gpu_hash_sync_bench(
        "raa",
        &shape,
        make_mat,
        |mat| {
            raa_encode_auto(mat, msg_n, q, &pi1, &pi2);
        },
        total_cols,
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_raa_small_gpuhash_pipelined() {
    let log_m = 7;
    let m: usize = 1 << log_m;
    let log_n = 22;
    let msg_n: usize = 1 << log_n;
    let q = 4;
    eprintln!("  [raa-small-gpuhash-pipelined] m=2^{log_m} n=2^{log_n} q={q}");
    let n = msg_n * q;
    let total_cols = n;
    let pi1: Vec<usize> = (0..n).collect();
    let pi2: Vec<usize> = (0..n).collect();
    let make_mat = move |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(m, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * msg_n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} q={}", log_m, log_n, q);
    run_cpu_encode_gpu_hash_pipelined_bench(
        "raa",
        &shape,
        make_mat,
        |mat| {
            raa_encode_auto(mat, msg_n, q, &pi1, &pi2);
        },
        msg_n,
        total_cols - msg_n,
    );
}

/// Run a within-commit pipelined Metal RS bench: for a single commit,
/// overlap the GPU FFT-RS encode of the parity columns with CPU hashing
/// of the message columns. The CPU is otherwise idle for the duration
/// of `fft_rs_encode_matrix.wait_until_completed`, so the message-column
/// hashes come "for free" up to the size ratio.
///
/// Pipeline order:
///   1. expander (sync GPU)         — fills cols [msg_start..msg_start+num_constraints)
///   2. fft_rs_begin (async GPU)    — will write cols [msg_start..msg_start+block_len)
///   3. hash cols [0..msg_start)    — CPU, concurrent with (2)
///   4. fft_rs_wait                 — block until (2) done
///   5. hash cols [msg_start..)     — CPU
///   6. build merkle tree from concatenated leaf hashes
/// Generic within-commit pipelined bench. Hashes the input columns
/// [0..msg_cols) on a CPU worker thread concurrently with the GPU encode
/// (which only writes to cols [msg_cols..msg_cols+parity_cols)). After the
/// encode finishes, hashes the parity cols on the main thread and builds
/// the merkle tree.
///
/// Caller's responsibilities:
///   * `make_mat(seed)` produces a column-major matrix of shape
///     n_rows × (msg_cols + parity_cols), with random data in cols
///     [0..msg_cols) and zeros in the parity range
///   * `encode_all` runs the full GPU encode synchronously and writes only
///     to cols [msg_cols..msg_cols+parity_cols) (msg cols must be untouched)
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
/// Sync CPU-encode + GPU-hash variant. Pattern:
///   1. CPU encodes the interleaved matrix fully
///   2. Stop the clock on encode
///   3. GPU hashes every column to 32-byte digests
///   4. CPU assembles the merkle tree from those digests
///
/// Generic over the element type `T` so schemes using `Gf2p32Direct`
/// (bolt-iso / bolt-direct) work alongside the `BinaryElem32` ones.
#[cfg(feature = "metal_gpu")]
fn run_cpu_encode_gpu_hash_sync_bench<T, MakeMat, EncodeAll>(
    label: &str,
    shape: &str,
    make_mat: MakeMat,
    encode_all: EncodeAll,
    total_cols: usize,
) where
    T: bolt_rs::binary_fields::BinaryElem + Send + Sync,
    MakeMat: Fn(u64) -> ColMajorMatrix<T>,
    EncodeAll: Fn(&mut ColMajorMatrix<T>),
{
    use bolt_rs::metal_gpu::MetalContext;
    use bolt_rs::MerkleTree;

    const SEED: u64 = 0xC0FFEE_DEADBEEF;
    let mut mat = make_mat(SEED);
    let n_rows = mat.num_rows();
    let col_byte_len = n_rows * std::mem::size_of::<T>();

    let t0 = Instant::now();
    let t_a = Instant::now();
    encode_all(&mut mat);
    let t_encode = t_a.elapsed();

    // GPU hash all columns to 32-byte digests.
    let kind = gpu_hash_kind_for(selected_hasher());
    let t_a = Instant::now();
    let base = mat.as_slice().as_ptr() as *const u8;
    let leaf_hashes = MetalContext::get().hash_columns_gpu(kind, base, total_cols, col_byte_len);
    let t_gpu_hash = t_a.elapsed();

    // Build merkle tree from the pre-computed 32-byte digests. This is a
    // cheap CPU pass (top layers of the tree) — generic over the hasher
    // because the node-combine step still uses the CPU MerkleHasher.
    let t_a = Instant::now();
    match selected_hasher() {
        HasherChoice::Sha256 => {
            let _t = MerkleTree::<Sha256Hasher>::build_odd_from_hashes(leaf_hashes, total_cols);
        }
        HasherChoice::Blake3 => {
            let _t = MerkleTree::<Blake3Hasher>::build_odd_from_hashes(leaf_hashes, total_cols);
        }
        HasherChoice::Blake2s => {
            let _t = MerkleTree::<Blake2sHasher>::build_odd_from_hashes(leaf_hashes, total_cols);
        }
        HasherChoice::Blake2b => {
            let _t = MerkleTree::<Blake2bHasher>::build_odd_from_hashes(leaf_hashes, total_cols);
        }
        HasherChoice::Keccak256 => {
            let _t = MerkleTree::<Keccak256Hasher>::build_odd_from_hashes(leaf_hashes, total_cols);
        }
    }
    let t_build = t_a.elapsed();

    let t_total = t0.elapsed();
    eprintln!(
        "[{}_gpuhash_sync{}] encode: {:.2?}  gpu_hash: {:.2?}  build: {:.2?}  total: {:.2?}",
        label,
        if shape.is_empty() {
            String::new()
        } else {
            format!(" shape={}", shape)
        },
        t_encode,
        t_gpu_hash,
        t_build,
        t_total,
    );
}

/// Pipelined CPU-encode ‖ GPU-hash variant. While the CPU encodes cols
/// [msg_cols .. msg_cols+parity_cols) (parity), the GPU concurrently
/// hashes cols [0 .. msg_cols) (the already-available message part).
/// Then after encode is done, the GPU hashes the newly-written parity
/// columns.
///
/// Generic over the element type `T` so schemes using `Gf2p32Direct`
/// work alongside the `BinaryElem32` ones.
#[cfg(feature = "metal_gpu")]
fn run_cpu_encode_gpu_hash_pipelined_bench<T, MakeMat, EncodeAll>(
    label: &str,
    shape: &str,
    make_mat: MakeMat,
    encode_parity: EncodeAll,
    msg_cols: usize,
    parity_cols: usize,
) where
    T: bolt_rs::binary_fields::BinaryElem + Send + Sync,
    MakeMat: Fn(u64) -> ColMajorMatrix<T>,
    EncodeAll: Fn(&mut ColMajorMatrix<T>),
{
    use bolt_rs::metal_gpu::MetalContext;
    use bolt_rs::MerkleTree;

    const SEED: u64 = 0xC0FFEE_DEADBEEF;
    let mut mat = make_mat(SEED);
    let n_rows = mat.num_rows();
    let col_byte_len = n_rows * std::mem::size_of::<T>();
    let total_cols = msg_cols + parity_cols;
    let kind = gpu_hash_kind_for(selected_hasher());

    let t0 = Instant::now();

    // Pipelined part: spawn a thread that drives the GPU hash of the
    // msg-col slice (already valid input data) while the main thread
    // runs the CPU encode of parity cols.
    let msg_base_addr = mat.as_slice().as_ptr() as usize;
    let hash_thread = std::thread::spawn(move || {
        let base = msg_base_addr as *const u8;
        let t_a = Instant::now();
        let hashes = MetalContext::get().hash_columns_gpu(kind, base, msg_cols, col_byte_len);
        (hashes, t_a.elapsed())
    });

    let t_a = Instant::now();
    encode_parity(&mut mat);
    let t_encode = t_a.elapsed();

    let (leaf_hashes_msg, t_msg_hash) = hash_thread.join().expect("gpu hash thread");

    // Parity cols weren't ready during the parallel section — hash them now.
    let parity_base =
        unsafe { (mat.as_slice().as_ptr() as *const u8).add(msg_cols * col_byte_len) };
    let t_a = Instant::now();
    let leaf_hashes_parity =
        MetalContext::get().hash_columns_gpu(kind, parity_base, parity_cols, col_byte_len);
    let t_parity_hash = t_a.elapsed();

    let t_a = Instant::now();
    let mut all_hashes = leaf_hashes_msg;
    all_hashes.extend_from_slice(&leaf_hashes_parity);
    match selected_hasher() {
        HasherChoice::Sha256 => {
            let _t = MerkleTree::<Sha256Hasher>::build_odd_from_hashes(all_hashes, total_cols);
        }
        HasherChoice::Blake3 => {
            let _t = MerkleTree::<Blake3Hasher>::build_odd_from_hashes(all_hashes, total_cols);
        }
        HasherChoice::Blake2s => {
            let _t = MerkleTree::<Blake2sHasher>::build_odd_from_hashes(all_hashes, total_cols);
        }
        HasherChoice::Blake2b => {
            let _t = MerkleTree::<Blake2bHasher>::build_odd_from_hashes(all_hashes, total_cols);
        }
        HasherChoice::Keccak256 => {
            let _t = MerkleTree::<Keccak256Hasher>::build_odd_from_hashes(all_hashes, total_cols);
        }
    }
    let t_build = t_a.elapsed();

    let t_total = t0.elapsed();
    eprintln!(
        "[{}_gpuhash_pipelined{}] encode: {:.2?}  msg_hash: {:.2?}  parity_hash: {:.2?}  build: {:.2?}  total: {:.2?}",
        label,
        if shape.is_empty() { String::new() } else { format!(" shape={}", shape) },
        t_encode, t_msg_hash, t_parity_hash, t_build, t_total,
    );
}

/// Dispatch `run_within_commit_pipelined_bench` on the runtime `--hasher`
/// choice. Closures are borrowed so the match arms don't consume them.
#[cfg(feature = "metal_gpu")]
fn run_within_commit_pipelined_bench_selected<MakeMat, EncodeAll>(
    label: &str,
    shape: &str,
    make_mat: MakeMat,
    encode_all: EncodeAll,
    msg_cols: usize,
    parity_cols: usize,
) where
    MakeMat: Fn(u64) -> ColMajorMatrix<BinaryElem32>,
    EncodeAll: Fn(&mut ColMajorMatrix<BinaryElem32>),
{
    let mm = &make_mat;
    let ea = &encode_all;
    match selected_hasher() {
        HasherChoice::Sha256 => run_within_commit_pipelined_bench::<Sha256Hasher, _, _>(
            label,
            shape,
            mm,
            ea,
            msg_cols,
            parity_cols,
        ),
        HasherChoice::Blake3 => run_within_commit_pipelined_bench::<Blake3Hasher, _, _>(
            label,
            shape,
            mm,
            ea,
            msg_cols,
            parity_cols,
        ),
        HasherChoice::Blake2s => run_within_commit_pipelined_bench::<Blake2sHasher, _, _>(
            label,
            shape,
            mm,
            ea,
            msg_cols,
            parity_cols,
        ),
        HasherChoice::Blake2b => run_within_commit_pipelined_bench::<Blake2bHasher, _, _>(
            label,
            shape,
            mm,
            ea,
            msg_cols,
            parity_cols,
        ),
        HasherChoice::Keccak256 => run_within_commit_pipelined_bench::<Keccak256Hasher, _, _>(
            label,
            shape,
            mm,
            ea,
            msg_cols,
            parity_cols,
        ),
    }
}

#[cfg(feature = "metal_gpu")]
fn run_within_commit_pipelined_bench<H, MakeMat, EncodeAll>(
    label: &str,
    shape: &str,
    make_mat: MakeMat,
    encode_all: EncodeAll,
    msg_cols: usize,
    parity_cols: usize,
) where
    H: bolt_rs::MerkleHasher,
    MakeMat: Fn(u64) -> ColMajorMatrix<BinaryElem32>,
    EncodeAll: Fn(&mut ColMajorMatrix<BinaryElem32>),
{
    use bolt_rs::MerkleTree;

    // Both runs use the same seed so the input matrices are identical, and
    // any merkle-root mismatch is a real semantic bug (not a false positive
    // from different random inputs).
    const SEED: u64 = 0xC0FFEE_DEADBEEF;

    // Sequential reference: encode → merkle (full).
    let (t_seq, t_seq_encode, t_seq_msg_hash, t_seq_parity_hash, t_seq_build, root_seq) = {
        let mut mat = make_mat(SEED);
        let n_rows = mat.num_rows();
        let col_byte_len = n_rows * 4;
        let total_leaves = msg_cols + parity_cols;

        let t0 = Instant::now();

        let t_a = Instant::now();
        encode_all(&mut mat);
        let t_encode = t_a.elapsed();

        // Time the leaf hashing in two passes to make the breakdown
        // comparable with the pipelined run.
        let base = mat.as_slice().as_ptr() as *const u8;
        let t_a = Instant::now();
        let leaf_hashes_msg = MerkleTree::<H>::hash_columns(base, msg_cols, col_byte_len);
        let t_msg_hash = t_a.elapsed();

        let parity_base = unsafe { base.add(msg_cols * col_byte_len) };
        let t_a = Instant::now();
        let leaf_hashes_parity =
            MerkleTree::<H>::hash_columns(parity_base, parity_cols, col_byte_len);
        let t_parity_hash = t_a.elapsed();

        let t_a = Instant::now();
        let mut all_hashes = leaf_hashes_msg;
        all_hashes.extend_from_slice(&leaf_hashes_parity);
        let tree = MerkleTree::<H>::build_odd_from_hashes(all_hashes, total_leaves);
        let t_build = t_a.elapsed();

        let elapsed = t0.elapsed();
        (
            elapsed,
            t_encode,
            t_msg_hash,
            t_parity_hash,
            t_build,
            tree.root().expect("non-empty tree"),
        )
    };
    eprintln!(
        "  [{} sequential] encode: {:.2?}  msg_hash: {:.2?}  parity_hash: {:.2?}  build: {:.2?}  total: {:.2?}",
        label, t_seq_encode, t_seq_msg_hash, t_seq_parity_hash, t_seq_build, t_seq,
    );

    // Within-commit pipelined.
    //
    // Spawn a worker thread that hashes cols [0..msg_cols) using a raw
    // pointer, then run the entire GPU encode synchronously on the main
    // thread, then join the worker. The CPU and GPU accesses are
    // disjoint: the worker reads cols [0..msg_cols) (input data, never
    // touched), and the GPU only writes to cols [msg_cols..).
    let (t_pipe, t_pipe_encode, t_pipe_msg_hash, t_pipe_parity_hash, t_pipe_build, root_pipe) = {
        let mut mat = make_mat(SEED);
        let n_rows = mat.num_rows();
        let col_byte_len = n_rows * 4;
        let total_leaves = msg_cols + parity_cols;

        let t0 = Instant::now();

        // Spawn the msg-col hash thread BEFORE the GPU work starts.
        // Send-safe via usize.
        let msg_base_addr = mat.as_slice().as_ptr() as usize;
        let merkle_thread = std::thread::spawn(move || {
            let base = msg_base_addr as *const u8;
            let t_a = Instant::now();
            let hashes = MerkleTree::<H>::hash_columns(base, msg_cols, col_byte_len);
            (hashes, t_a.elapsed())
        });

        let t_a = Instant::now();
        encode_all(&mut mat);
        let t_encode = t_a.elapsed();

        let (leaf_hashes_msg, t_msg_hash) = merkle_thread.join().expect("merkle thread");

        let parity_base =
            unsafe { (mat.as_slice().as_ptr() as *const u8).add(msg_cols * col_byte_len) };
        let t_a = Instant::now();
        let leaf_hashes_parity =
            MerkleTree::<H>::hash_columns(parity_base, parity_cols, col_byte_len);
        let t_parity_hash = t_a.elapsed();

        let t_a = Instant::now();
        let mut all_hashes = leaf_hashes_msg;
        all_hashes.extend_from_slice(&leaf_hashes_parity);
        let tree = MerkleTree::<H>::build_odd_from_hashes(all_hashes, total_leaves);
        let t_build = t_a.elapsed();

        let elapsed = t0.elapsed();
        (
            elapsed,
            t_encode,
            t_msg_hash,
            t_parity_hash,
            t_build,
            tree.root().expect("non-empty tree"),
        )
    };
    eprintln!(
        "  [{} pipelined ] encode‖msg_hash: gpu={:.2?}, cpu={:.2?}  parity_hash: {:.2?}  build: {:.2?}  total: {:.2?}",
        label, t_pipe_encode, t_pipe_msg_hash, t_pipe_parity_hash, t_pipe_build, t_pipe,
    );

    // Roots must match — same leaves in the same order, just hashed in two
    // passes instead of one.
    assert_eq!(
        root_seq, root_pipe,
        "[{}] within-commit pipelined merkle root differs from sequential reference!",
        label
    );

    let speedup = t_seq.as_secs_f64() / t_pipe.as_secs_f64();
    // Format matches the parser regex in run_benchmarks.sh:
    //   r'\[(\S*_pipelined\S*) commits=(\d+)\] sequential: (.+?) \((.+?)/commit\)\s+
    //    pipelined: (.+?) \((.+?)/commit\)\s+speedup: (.+?)x'
    // For within-commit pipelining n_commits is fixed at 1, so per-commit
    // equals total.
    eprintln!(
        "[{} commits=1 shape={}] sequential: {:.2?} ({:.2?}/commit)  pipelined: {:.2?} ({:.2?}/commit)  speedup: {:.2}x  (within-commit, roots match ✓)",
        label, shape, t_seq, t_seq, t_pipe, t_pipe, speedup
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_metal_pipelined() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;

    eprintln!("  [bolt metal pipelined] m=2^{log_m} n=2^{log_n} (within-commit pipelining)");
    let (expander, rs) = sketch_code_opt_8(m, compression);
    let num_constraints = expander.num_constraints();
    let block_len = rs.block_length();
    let nibble_lut = bolt_rs::metal_gpu::build_nibble_lut_8();
    let csr = bolt_rs::metal_gpu::CsrConstraints8::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_8(
        &csr,
        &nibble_lut,
        n as u32,
        num_constraints,
        constraints_per_group(),
    );
    let _ = degree;

    let make_mat = |seed: u64| {
        let mut poly: Vec<BinaryElem32> = vec![BinaryElem32::zero(); m * n];
        fill_random_parallel(&mut poly, seed);
        poly_to_col_major_mat_transposed(&poly, m, n, compression)
    };

    let shape = format!("m=2^{} n=2^{} d={} c={}", log_m, log_n, degree, compression);
    run_within_commit_pipelined_bench_selected(
        "bolt_metal_pipelined",
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_metal_8(mat, &ws, constraints_per_group());
            ctx.fft_rs_encode_matrix(
                mat,
                rs.twiddles(),
                rs.pis(),
                expander.msg_len,
                num_constraints,
                block_len,
            );
        },
        expander.msg_len,
        block_len,
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal_pipelined_with_degree(degree: usize) {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let right_degree = degree * compression;

    eprintln!(
        "  [bolt32 metal pipelined d={degree}] m=2^{log_m} n=2^{log_n} (within-commit pipelining)"
    );
    let expander = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let csr = bolt_rs::metal_gpu::CsrConstraints32::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_32(&csr, n as u32, num_constraints, constraints_per_group());

    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let label = format!("bolt32_d{}_metal_pipelined", degree);
    let shape = format!("m=2^{} n=2^{} d={} c={}", log_m, log_n, degree, compression);
    run_within_commit_pipelined_bench_selected(
        &label,
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_metal_32(mat, &ws, constraints_per_group());
            ctx.fft_rs_encode_matrix(
                mat,
                rs.twiddles(),
                rs.pis(),
                m,
                num_constraints,
                rs_block_len,
            );
        },
        m,
        rs_block_len,
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal_pipelined() {
    bench_bolt32_metal_pipelined_with_degree(16);
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal_pipelined_d8() {
    bench_bolt32_metal_pipelined_with_degree(8);
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal_pipelined_d12() {
    bench_bolt32_metal_pipelined_with_degree(12);
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_xor_metal_pipelined() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!("  [bolt-xor metal pipelined] m=2^{log_m} n=2^{log_n} (within-commit pipelining)");
    let expander_base = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let expander = expander_base.map_coeffs(|_| BinaryElem32::from_u128(1));
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let csr = bolt_rs::metal_gpu::CsrConstraints32::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_xor(&csr, n as u32, num_constraints, 4);

    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} d={} c={}", log_m, log_n, degree, compression);
    run_within_commit_pipelined_bench_selected(
        "bolt_xor_metal_pipelined",
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_metal_xor(mat, &ws, constraints_per_group());
            ctx.fft_rs_encode_matrix(
                mat,
                rs.twiddles(),
                rs.pis(),
                m,
                num_constraints,
                rs_block_len,
            );
        },
        m,
        rs_block_len,
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_preprocess_metal_pipelined() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!(
        "  [bolt-preprocess metal pipelined] m=2^{log_m} n=2^{log_n} (within-commit pipelining)"
    );
    let iso = get_isomorphism();
    let expander_conway = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let expander =
        expander_conway.map_coeffs(|c| BinaryElem32::from_u128(iso.inverse(c.0 as u32) as u128));
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let csr = bolt_rs::metal_gpu::CsrConstraints32::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_32(&csr, n as u32, num_constraints, constraints_per_group());

    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        fill_random_parallel(&mut mat.as_mut_slice()[..m * n], seed);
        mat
    };
    let shape = format!("m=2^{} n=2^{} d={} c={}", log_m, log_n, degree, compression);
    run_within_commit_pipelined_bench_selected(
        "bolt_preprocess_metal_pipelined",
        &shape,
        make_mat,
        |mat| {
            expander.encode_matrix_inner_product_metal_32(mat, &ws, constraints_per_group());
            ctx.fft_rs_encode_matrix(
                mat,
                rs.twiddles(),
                rs.pis(),
                m,
                num_constraints,
                rs_block_len,
            );
        },
        m,
        rs_block_len,
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_brakedown_metal_pipelined(
    log_n: usize,
    log_m: usize,
    params: &BrakedownParams,
    delta_label: &str,
) {
    let nrows: usize = 1 << log_n;
    let msg_len: usize = 1 << log_m;

    eprintln!("  [brakedown-metal pipelined {delta_label}] n=2^{log_n} m=2^{log_m} (within-commit pipelining)");
    let encoder = BrakedownEncoder::new(params.clone(), msg_len);
    let cw_len = encoder.codeword_len();
    let parity_len = cw_len - msg_len;

    let make_mat = |seed: u64| {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
        fill_random_parallel(&mut mat.as_mut_slice()[..msg_len * nrows], seed);
        mat
    };
    let label = format!("brakedown_metal_pipelined_{}", delta_label);
    let shape = format!("n=2^{} m=2^{} {}", log_n, log_m, delta_label);
    run_within_commit_pipelined_bench_selected(
        &label,
        &shape,
        make_mat,
        |mat| {
            encoder.encode_metal(mat);
        },
        msg_len,
        parity_len,
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_metal() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;

    eprintln!("  [bolt metal] allocating m=2^{log_m} n=2^{log_n}...");
    let (expander, rs) = sketch_code_opt_8(m, compression);
    let mut poly: Vec<BinaryElem32> = vec![BinaryElem32::zero(); m * n];
    fill_random_parallel_unseeded(&mut poly);
    let mut mat = poly_to_col_major_mat_transposed(&poly, m, n, compression);

    let nibble_lut = bolt_rs::metal_gpu::build_nibble_lut_8();
    let csr = bolt_rs::metal_gpu::CsrConstraints8::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let num_constraints = expander.num_constraints();
    let ws = ctx.prepare_workspace_8(
        &csr,
        &nibble_lut,
        n as u32,
        num_constraints,
        constraints_per_group(),
    );

    let t0 = Instant::now();

    expander.encode_matrix_inner_product_metal_8(&mut mat, &ws, constraints_per_group());
    let t_exp = t0.elapsed();

    // Metal FFT: stays on GPU between expander and RS
    ctx.fft_rs_encode_matrix(
        &mut mat,
        rs.twiddles(),
        rs.pis(),
        expander.msg_len,
        expander.num_constraints(),
        rs.block_length(),
    );
    let t_exp_rs = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_metal_ip_exp8 d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal_with_degree(degree: usize) {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let right_degree = degree * compression;

    eprintln!("  [bolt32-metal d={degree}] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}...");
    let expander = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let csr = bolt_rs::metal_gpu::CsrConstraints32::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_32(&csr, n as u32, num_constraints, constraints_per_group());

    let t0 = Instant::now();
    expander.encode_matrix_inner_product_metal_32(&mut mat, &ws, constraints_per_group());
    let t_exp = t0.elapsed();
    ctx.fft_rs_encode_matrix(
        &mut mat,
        rs.twiddles(),
        rs.pis(),
        m,
        num_constraints,
        rs.block_length(),
    );
    let t_exp_rs = t0.elapsed();
    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt32_metal d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal() {
    bench_bolt32_metal_with_degree(16);
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal_d8() {
    bench_bolt32_metal_with_degree(8);
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt32_metal_d12() {
    bench_bolt32_metal_with_degree(12);
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_xor_metal() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!(
        "  [bolt-xor-metal] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}..."
    );
    let expander_base = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let expander = expander_base.map_coeffs(|_| BinaryElem32::from_u128(1));
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let csr = bolt_rs::metal_gpu::CsrConstraints32::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_xor(&csr, n as u32, num_constraints, 4);

    let t0 = Instant::now();
    expander.encode_matrix_inner_product_metal_xor(&mut mat, &ws, constraints_per_group());
    let t_exp = t0.elapsed();
    ctx.fft_rs_encode_matrix(
        &mut mat,
        rs.twiddles(),
        rs.pis(),
        m,
        num_constraints,
        rs.block_length(),
    );
    let t_exp_rs = t0.elapsed();
    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt_xor_metal d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_preprocess_metal() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!("  [bolt-preprocess-metal] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}...");
    let iso = get_isomorphism();
    let expander_conway = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let expander =
        expander_conway.map_coeffs(|c| BinaryElem32::from_u128(iso.inverse(c.0 as u32) as u128));
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let csr = bolt_rs::metal_gpu::CsrConstraints32::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_32(&csr, n as u32, num_constraints, constraints_per_group());

    let t0 = Instant::now();
    expander.encode_matrix_inner_product_metal_32(&mut mat, &ws, constraints_per_group());
    let t_exp = t0.elapsed();
    ctx.fft_rs_encode_matrix(
        &mut mat,
        rs.twiddles(),
        rs.pis(),
        m,
        num_constraints,
        rs.block_length(),
    );
    let t_exp_rs = t0.elapsed();
    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt_preprocess_metal d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_bolt_iso_metal() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!(
        "  [bolt-iso-metal] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}..."
    );
    let expander = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let iso = get_isomorphism();

    let mut mat = ColMajorMatrix::<Gf2p32Direct>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let csr = bolt_rs::metal_gpu::CsrConstraintsConway8::from_expander(&expander);
    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    let ws = ctx.prepare_workspace_conway_8(&csr, n as u32, num_constraints, 4);

    let t0 = Instant::now();
    expander.encode_matrix_inner_product_metal_conway_8(&mut mat, &ws, constraints_per_group());
    let t_exp = t0.elapsed();

    // Transmute to BinaryElem32 for RS
    let conway_data = mat.into_vec();
    let bf32_data: Vec<BinaryElem32> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(conway_data);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut BinaryElem32, v.len(), v.capacity())
    };
    let mut mat_bf32 = ColMajorMatrix::<BinaryElem32>::from_vec(bf32_data, n, total_cols);

    // Iso parity columns (GPU)
    {
        let slice = mat_bf32.as_mut_slice();
        let start = m * n;
        let end = (m + num_constraints) * n;
        let raw: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(slice[start..end].as_mut_ptr() as *mut u32, end - start)
        };
        ctx.iso_apply_slice(raw, &iso.inv_lut.tables);
    }
    let t_iso_fwd = t0.elapsed();

    ctx.fft_rs_encode_matrix(
        &mut mat_bf32,
        rs.twiddles(),
        rs.pis(),
        m,
        num_constraints,
        rs_block_len,
    );
    let t_iso_rs = t0.elapsed();

    // Iso back (GPU)
    {
        let slice = mat_bf32.as_mut_slice();
        let start = m * n;
        let end = (m + rs_block_len) * n;
        let raw: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(slice[start..end].as_mut_ptr() as *mut u32, end - start)
        };
        ctx.iso_apply_slice(raw, &iso.fwd_lut.tables);
    }
    let t_exp_rs = t0.elapsed();

    // Transmute back for merkle
    let bf32_data = mat_bf32.into_vec();
    let conway_data: Vec<Gf2p32Direct> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(bf32_data);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut Gf2p32Direct, v.len(), v.capacity())
    };
    let mat = ColMajorMatrix::<Gf2p32Direct>::from_vec(conway_data, n, total_cols);
    build_merkle_selected::<Gf2p32Direct>(&mat);
    let t_total = t0.elapsed();

    let t_iso1 = t_iso_fwd - t_exp;
    let t_rs = t_iso_rs - t_iso_fwd;
    let t_iso2 = t_exp_rs - t_iso_rs;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt_iso_metal d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  iso→: {:.2?}  rs: {:.2?}  iso←: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_iso1, t_rs, t_iso2, t_merkle, t_total
    );
}

fn bench_raa() {
    let log_m = 23;
    let msg_len: usize = 1 << log_m;
    let log_n = 7;
    let nrows: usize = 1 << log_n;
    let q = 4;
    let ncols = msg_len * q;

    eprintln!("  [raa] allocating m=2^{log_m} n=2^{log_n} q={q}...");
    let data: Vec<BinaryElem32> = unsafe { alloc_zero_vec(nrows * ncols) };
    let mut mat = ColMajorMatrix::<BinaryElem32>::from_vec(data, nrows, ncols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..msg_len * nrows]);
    touch_pages_parallel(&mut mat.as_mut_slice()[msg_len * nrows..]);
    let pi1 = random_permutation_parallel(ncols, 0xA1);
    let pi2 = random_permutation_parallel(ncols, 0xA2);

    let t0 = Instant::now();

    raa_encode_auto(&mut mat, msg_len, q, &pi1, &pi2);
    let t_enc = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();
    let t_merkle = t_total - t_enc;

    eprintln!(
        "[raa m=2^{} n=2^{} q={}] encode: {:.2?}  merkle: {:.2?}  total: {:.2?}",
        log_m, log_n, q, t_enc, t_merkle, t_total
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_raa_metal() {
    let log_m = 23;
    let msg_len: usize = 1 << log_m;
    let log_n = 7;
    let nrows: usize = 1 << log_n;
    let q = 4;
    let ncols = msg_len * q;

    eprintln!("  [raa-metal] allocating m=2^{log_m} n=2^{log_n} q={q}...");
    let t_setup0 = Instant::now();
    // Lazy zero alloc via mmap(MAP_ANON) — pages materialize on first
    // touch, so the alloc itself is essentially free even at 16 GB.
    let data: Vec<BinaryElem32> = unsafe { alloc_zero_vec(nrows * ncols) };
    let mut mat = ColMajorMatrix::<BinaryElem32>::from_vec(data, nrows, ncols);
    let t_alloc = t_setup0.elapsed();

    let t_a = Instant::now();
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..msg_len * nrows]);
    let t_fill = t_a.elapsed();

    // Pre-fault the parity range pages on the CPU. The GPU encode would
    // otherwise hit lazy zero pages on first write, and each page fault
    // serializes through the kernel page-table lock — adding multiple
    // seconds inside the timed encode region. Touching pages in parallel
    // CPU threads distributes the fault cost and gets it out of the
    // timed window.
    let t_a = Instant::now();
    touch_pages_parallel(&mut mat.as_mut_slice()[msg_len * nrows..]);
    let t_touch = t_a.elapsed();

    use rayon::prelude::*;
    let t_a = Instant::now();
    let pi1: Vec<u32> = random_permutation_parallel(ncols, 0xA1)
        .into_par_iter()
        .map(|x| x as u32)
        .collect();
    let pi2: Vec<u32> = random_permutation_parallel(ncols, 0xA2)
        .into_par_iter()
        .map(|x| x as u32)
        .collect();
    let t_perm = t_a.elapsed();

    let ctx = bolt_rs::metal_gpu::MetalContext::get();
    eprintln!(
        "  [raa-metal setup] alloc: {:.2?}  fill: {:.2?}  touch: {:.2?}  perms: {:.2?}  setup_total: {:.2?}",
        t_alloc, t_fill, t_touch, t_perm, t_setup0.elapsed(),
    );

    eprintln!("  [raa-metal] starting GPU encode...");
    let t0 = Instant::now();
    ctx.raa_encode(&mut mat, msg_len, q, &pi1, &pi2);
    let t_enc = t0.elapsed();
    eprintln!(
        "  [raa-metal] gpu encode done in {:.2?}, starting merkle...",
        t_enc
    );

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();
    let t_merkle = t_total - t_enc;
    eprintln!("  [raa-metal] merkle done in {:.2?}", t_merkle);

    eprintln!(
        "[raa_metal m=2^{} n=2^{} q={}] encode: {:.2?}  merkle: {:.2?}  total: {:.2?}",
        log_m, log_n, q, t_enc, t_merkle, t_total
    );
}

fn bench_raa_small() {
    let log_m = 22;
    let msg_len: usize = 1 << log_m;
    let log_n = 7;
    let nrows: usize = 1 << log_n;
    let q = 4;
    let ncols = msg_len * q;

    eprintln!("  [raa small] allocating m=2^{log_m} n=2^{log_n} q={q}...");
    let data: Vec<BinaryElem32> = unsafe { alloc_zero_vec(nrows * ncols) };
    let mut mat = ColMajorMatrix::<BinaryElem32>::from_vec(data, nrows, ncols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..msg_len * nrows]);
    touch_pages_parallel(&mut mat.as_mut_slice()[msg_len * nrows..]);
    let pi1 = random_permutation_parallel(ncols, 0xA1);
    let pi2 = random_permutation_parallel(ncols, 0xA2);

    let t0 = Instant::now();

    raa_encode_auto(&mut mat, msg_len, q, &pi1, &pi2);
    let t_enc = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();
    let t_merkle = t_total - t_enc;

    eprintln!(
        "[raa m=2^{} n=2^{} q={}] encode: {:.2?}  merkle: {:.2?}  total: {:.2?}",
        log_m, log_n, q, t_enc, t_merkle, t_total
    );
}

fn bench_interleaved_rs() {
    let log_msg = 23;
    let log_block = 24;
    let n_rows: usize = 1 << 7;
    let msg_len: usize = 1 << log_msg;
    let block_len: usize = 1 << log_block;

    eprintln!("  [interleaved rs] allocating msg=2^{log_msg} block=2^{log_block} rows={n_rows}...");
    let rs = bolt_rs::reed_solomon::reed_solomon::<BinaryElem32>(msg_len, block_len);
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n_rows, block_len);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..msg_len * n_rows]);

    let t0 = Instant::now();
    // Interleaved RS = call shared encode_poly_matrix_rs_with_params with
    // msg_start=0 (gather from [0..msg_len], scatter to [0..block_len]).
    encode_poly_matrix_rs_with_params(&mut mat, 0, msg_len, &rs);
    let t_rs = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();
    let t_merkle = t_total - t_rs;

    eprintln!(
        "[interleaved_rs msg=2^{} block=2^{} rows={}] rs: {:.2?}  merkle: {:.2?}  total: {:.2?}",
        log_msg, log_block, n_rows, t_rs, t_merkle, t_total
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_interleaved_rs_metal() {
    let log_msg = 23;
    let log_block = 24;
    let n_rows: usize = 1 << 7;
    let msg_len: usize = 1 << log_msg;
    let block_len: usize = 1 << log_block;

    eprintln!(
        "  [interleaved rs metal] allocating msg=2^{log_msg} block=2^{log_block} rows={n_rows}..."
    );
    let rs = bolt_rs::reed_solomon::reed_solomon::<BinaryElem32>(msg_len, block_len);
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n_rows, block_len);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..msg_len * n_rows]);

    let ctx = bolt_rs::metal_gpu::MetalContext::get();

    let t0 = Instant::now();
    ctx.fft_interleaved_rs_matrix(&mut mat, rs.twiddles(), rs.pis(), msg_len, block_len);
    let t_rs = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();
    let t_merkle = t_total - t_rs;

    eprintln!(
        "[interleaved_rs_metal msg=2^{} block=2^{} rows={}] rs: {:.2?}  merkle: {:.2?}  total: {:.2?}",
        log_msg, log_block, n_rows, t_rs, t_merkle, t_total
    );
}

/// Compare pure GF(2^8) FFT vs GF(2^32) FFT at the same size.
/// This measures the per-element arithmetic cost ratio — the headroom we'd
/// have if we could decompose a large GF(2^32) FFT into sub-FFTs that stay
/// inside GF(2^8).
fn bench_fft_field_compare() {
    use bolt_rs::binary_fields::BinaryElem8;
    use bolt_rs::fft::{compute_twiddles, fft};

    // Size-2^8 FFT: the biggest we can do purely in GF(2^8) (only 256 points).
    let log_n_small = 8usize;
    let n = 1 << log_n_small;
    let iters = 10_000; // many iterations so we measure arithmetic not setup

    // Prepare BinaryElem32 input + twiddles
    let twiddles_32 = compute_twiddles::<BinaryElem32>(log_n_small, BinaryElem32::zero());
    let data_32: Vec<BinaryElem32> = {
        let mut rng = rand::rng();
        (0..n).map(|_| rng.random()).collect()
    };

    // Prepare BinaryElem8 input + twiddles
    let twiddles_8 = compute_twiddles::<BinaryElem8>(log_n_small, BinaryElem8::zero());
    let data_8: Vec<BinaryElem8> = {
        let mut rng = rand::rng();
        (0..n).map(|_| rng.random()).collect()
    };

    // Measure BinaryElem32 FFT (generic, not the SIMD fast path)
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut v = data_32.clone();
        fft(&mut v, &twiddles_32, false);
        std::hint::black_box(&v);
    }
    let t_32 = t0.elapsed();

    // Measure BinaryElem8 FFT
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut v = data_8.clone();
        fft(&mut v, &twiddles_8, false);
        std::hint::black_box(&v);
    }
    let t_8 = t0.elapsed();

    let per_fft_32 = t_32.as_secs_f64() * 1e9 / iters as f64;
    let per_fft_8 = t_8.as_secs_f64() * 1e9 / iters as f64;
    let ratio = t_32.as_secs_f64() / t_8.as_secs_f64();

    eprintln!(
        "[fft field compare n=2^{} iters={}] GF(2^32): {:.0} ns/fft  GF(2^8): {:.0} ns/fft  (32/8 = {:.2}x)",
        log_n_small, iters, per_fft_32, per_fft_8, ratio,
    );

    // Also compare with the SIMD-optimized fft_bf32
    use bolt_rs::fft::fft_bf32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut v = data_32.clone();
        fft_bf32(&mut v, &twiddles_32, false);
        std::hint::black_box(&v);
    }
    let t_simd = t0.elapsed();
    let per_fft_simd = t_simd.as_secs_f64() * 1e9 / iters as f64;
    let ratio_simd = t_simd.as_secs_f64() / t_8.as_secs_f64();
    eprintln!(
        "  SIMD fft_bf32: {:.0} ns/fft  (simd/8 = {:.2}x)",
        per_fft_simd, ratio_simd,
    );
}

/// Compare CPU FFT on `BinaryElem32` (polynomial rep with SIMD CLMUL) vs
/// `Gf2p32Direct` (Conway 4-byte rep with SIMD Barrett). These are two different
/// representations of the same GF(2^32); via the isomorphism they give the same
/// Reed-Solomon codes. Goal: make the Gf2p32Direct FFT match the BinaryElem32
/// FFT performance so we can have a "bolt-direct" variant that runs on the
/// 8-bit (4-byte) representation natively.
fn bench_fft_direct_vs_bf32() {
    use bolt_rs::fft::{compute_twiddles, fft, fft_bf32, fft_direct};

    let log_n = 21usize;
    let n = 1 << log_n;
    let iters = 3;

    eprintln!("  [fft_direct_vs_bf32] n=2^{} iters={}", log_n, iters);

    // BinaryElem32 path (SIMD CLMUL)
    let tw_bf32 = compute_twiddles::<BinaryElem32>(log_n, BinaryElem32::zero());
    let data_bf32: Vec<BinaryElem32> = {
        let mut rng = rand::rng();
        (0..n).map(|_| rng.random()).collect()
    };
    // Warmup
    {
        let mut v = data_bf32.clone();
        fft_bf32(&mut v, &tw_bf32, false);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut v = data_bf32.clone();
        fft_bf32(&mut v, &tw_bf32, false);
        std::hint::black_box(&v);
    }
    let t_bf32 = t0.elapsed() / iters as u32;

    // Gf2p32Direct path — two variants: generic and specialized
    let tw_direct = compute_twiddles::<Gf2p32Direct>(log_n, Gf2p32Direct::zero());
    let data_direct: Vec<Gf2p32Direct> = {
        let mut rng = rand::rng();
        (0..n).map(|_| rng.random()).collect()
    };
    // Warmup
    {
        let mut v = data_direct.clone();
        fft(&mut v, &tw_direct, false);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut v = data_direct.clone();
        fft(&mut v, &tw_direct, false);
        std::hint::black_box(&v);
    }
    let t_direct_generic = t0.elapsed() / iters as u32;

    // Specialized fft_direct (unrolled 4-element butterfly)
    {
        let mut v = data_direct.clone();
        fft_direct(&mut v, &tw_direct);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut v = data_direct.clone();
        fft_direct(&mut v, &tw_direct);
        std::hint::black_box(&v);
    }
    let t_direct_spec = t0.elapsed() / iters as u32;

    let ratio_gen = t_direct_generic.as_secs_f64() / t_bf32.as_secs_f64();
    let ratio_spec = t_direct_spec.as_secs_f64() / t_bf32.as_secs_f64();
    eprintln!(
        "[fft_direct_vs_bf32 n=2^{}] bf32_simd: {:.2?}  direct_generic: {:.2?} ({:.2}x)  direct_spec: {:.2?} ({:.2}x)",
        log_n, t_bf32, t_direct_generic, ratio_gen, t_direct_spec, ratio_spec
    );
}

/// GPU version of `bench_fft_field_compare`: measure Metal GF(2^32) vs Metal
/// GF(2^8) FFT butterflies at size 2^8. Uses the same log_n levels of the
/// multi-row butterfly kernel for each field.
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_fft_field_compare_metal() {
    use bolt_rs::binary_fields::BinaryElem8;
    use bolt_rs::fft::compute_twiddles;

    let log_n = 8usize;
    let n: u32 = 1 << log_n;
    let n_rows: u32 = 128; // match the bolt shape
    let iters = 100;

    // GF(2^32) twiddles + random data
    let twiddles_32 = compute_twiddles::<BinaryElem32>(log_n, BinaryElem32::zero());
    let tw32_raw: Vec<u32> = twiddles_32.iter().map(|x| x.to_u128() as u32).collect();
    let data_32: Vec<u32> = {
        let mut rng = rand::rng();
        (0..(n_rows as usize * n as usize))
            .map(|_| rng.random())
            .collect()
    };

    // GF(2^8) twiddles + random data
    let twiddles_8 = compute_twiddles::<BinaryElem8>(log_n, BinaryElem8::zero());
    let tw8_raw: Vec<u8> = twiddles_8.iter().map(|x| x.to_u128() as u8).collect();
    let data_8: Vec<u8> = {
        let mut rng = rand::rng();
        (0..(n_rows as usize * n as usize))
            .map(|_| rng.random())
            .collect()
    };

    let ctx = bolt_rs::metal_gpu::MetalContext::get();

    // Warmup
    let _ = ctx.time_fft_butterfly_32(&data_32, &tw32_raw, n, n_rows, 5);
    let _ = ctx.time_fft_butterfly_8(&data_8, &tw8_raw, n, n_rows, 5);

    let t_32 = ctx.time_fft_butterfly_32(&data_32, &tw32_raw, n, n_rows, iters);
    let t_8 = ctx.time_fft_butterfly_8(&data_8, &tw8_raw, n, n_rows, iters);

    let per_32 = t_32.as_secs_f64() * 1e6 / iters as f64;
    let per_8 = t_8.as_secs_f64() * 1e6 / iters as f64;
    let ratio = t_32.as_secs_f64() / t_8.as_secs_f64();

    eprintln!(
        "[fft field compare metal n=2^{} n_rows={} iters={}] GF(2^32): {:.1} us/fft  GF(2^8): {:.1} us/fft  (32/8 = {:.2}x)",
        log_n, n_rows, iters, per_32, per_8, ratio,
    );
}

fn bench_brakedown(log_n: usize, log_m: usize, params: &BrakedownParams, delta_label: &str) {
    let nrows: usize = 1 << log_n;
    let msg_len: usize = 1 << log_m;

    eprintln!("  [brakedown {delta_label}] allocating n=2^{log_n} m=2^{log_m}...");
    let encoder = BrakedownEncoder::new(params.clone(), msg_len);
    let cw_len = encoder.codeword_len();
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..msg_len * nrows]);

    let t0 = Instant::now();

    encoder.encode(&mut mat);
    let t_enc = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();
    let t_merkle = t_total - t_enc;

    eprintln!(
        "[brakedown n=2^{} m=2^{} {} no_pf alpha={} rho={:.3} c={} d={} n0={}] encode: {:.2?}  merkle: {:.2?}  total: {:.2?}",
        log_n, log_m, delta_label,
        params.alpha, 1.0 / params.r, params.c, params.d, params.n0,
        t_enc, t_merkle, t_total
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_brakedown_metal(log_n: usize, log_m: usize, params: &BrakedownParams, delta_label: &str) {
    let nrows: usize = 1 << log_n;
    let msg_len: usize = 1 << log_m;

    eprintln!("  [brakedown-metal {delta_label}] allocating n=2^{log_n} m=2^{log_m}...");
    let encoder = BrakedownEncoder::new(params.clone(), msg_len);
    let cw_len = encoder.codeword_len();
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, cw_len);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..msg_len * nrows]);

    let t0 = Instant::now();
    encoder.encode_metal(&mut mat);
    let t_enc = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();
    let t_merkle = t_total - t_enc;

    eprintln!(
        "[brakedown_metal n=2^{} m=2^{} {} no_pf alpha={} rho={:.3} c={} d={} n0={}] encode: {:.2?}  merkle: {:.2?}  total: {:.2?}",
        log_n, log_m, delta_label,
        params.alpha, 1.0 / params.r, params.c, params.d, params.n0,
        t_enc, t_merkle, t_total
    );
}

fn bench_bolt32_with_degree(degree: usize) {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let right_degree = degree * compression;

    eprintln!(
        "  [bolt32 d={degree}] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}..."
    );
    let expander = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let t0 = Instant::now();

    expander.encode_matrix_inner_product_deferred_32(&mut mat);
    let t_exp = t0.elapsed();

    encode_poly_matrix_rs_with_params(&mut mat, m, num_constraints, &rs);
    let t_exp_rs = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt32 d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

fn bench_bolt32() {
    bench_bolt32_with_degree(16);
}
fn bench_bolt32_d8() {
    bench_bolt32_with_degree(8);
}
fn bench_bolt32_d12() {
    bench_bolt32_with_degree(12);
}

/// Bolt direct: native Gf2p32Direct pipeline (no isomorphism).
///
///   Conway expander → native Gf2p32Direct RS (via fft_direct) → Merkle
///
/// Unlike bolt-iso which converts Gf2p32Direct ↔ BinaryElem32 around the RS
/// step, this variant keeps everything in the 4-byte Conway representation.
/// The FFT is ~2.8x slower than the SIMD CLMUL fft_bf32, but we save the iso
/// conversion cost (~200ms on M1 Max).
fn bench_bolt_direct() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!("  [bolt-direct] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}...");
    let expander = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<Gf2p32Direct>::new(num_constraints, rs_block_len);

    let data: Vec<Gf2p32Direct> = unsafe { alloc_zero_vec(n * total_cols) };
    let mut mat = ColMajorMatrix::<Gf2p32Direct>::from_vec(data, n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let t0 = Instant::now();

    // Step 1: Conway expander — operates directly on Gf2p32Direct
    expander.encode_matrix_conway(&mut mat);
    let t_exp = t0.elapsed();

    // Step 2: RS encode via native Gf2p32Direct FFT (no iso).
    encode_poly_matrix_rs_with_params(&mut mat, m, num_constraints, &rs);
    let t_exp_rs = t0.elapsed();

    // Step 3: Merkle
    build_merkle_selected::<Gf2p32Direct>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt_direct d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

fn bench_bolt_iso() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!("  [bolt-iso] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}...");
    let expander = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let num_constraints = expander.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;

    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
    let iso = get_isomorphism();

    // Conway matrix
    let mut mat = ColMajorMatrix::<Gf2p32Direct>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let t0 = Instant::now();

    // Step 1: Conway expander
    expander.encode_matrix_conway(&mut mat);
    let t_exp = t0.elapsed();

    // Step 2+3: Transmute to BinaryElem32, iso parity columns, then RS.
    // Transmute first (zero-cost), then iso operates on BinaryElem32 directly.
    let conway_data = mat.into_vec();
    let bf32_data: Vec<BinaryElem32> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(conway_data);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut BinaryElem32, v.len(), v.capacity())
    };
    let mut mat_bf32 = ColMajorMatrix::<BinaryElem32>::from_vec(bf32_data, n, total_cols);

    // Iso parity columns: Conway → BinaryElem32
    {
        let slice = mat_bf32.as_mut_slice();
        let start = m * n;
        let end = (m + num_constraints) * n;
        let raw: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(slice[start..end].as_mut_ptr() as *mut u32, end - start)
        };
        iso.inv_lut.apply_slice_parallel(raw);
    }
    let t_iso_fwd = t0.elapsed();

    // RS in BinaryElem32
    encode_poly_matrix_rs_with_params(&mut mat_bf32, m, num_constraints, &rs);
    let t_iso_rs = t0.elapsed();

    // Step 4: Iso back → Conway (RS output columns)
    {
        let slice = mat_bf32.as_mut_slice();
        let start = m * n;
        let end = (m + rs_block_len) * n;
        let raw: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(slice[start..end].as_mut_ptr() as *mut u32, end - start)
        };
        iso.fwd_lut.apply_slice_parallel(raw);
    }
    let t_exp_rs = t0.elapsed();

    // Transmute back to Conway for Merkle
    let bf32_data = mat_bf32.into_vec();
    let conway_data: Vec<Gf2p32Direct> = unsafe {
        let mut v = std::mem::ManuallyDrop::new(bf32_data);
        Vec::from_raw_parts(v.as_mut_ptr() as *mut Gf2p32Direct, v.len(), v.capacity())
    };
    let mat = ColMajorMatrix::<Gf2p32Direct>::from_vec(conway_data, n, total_cols);

    build_merkle_selected::<Gf2p32Direct>(&mat);
    let t_total = t0.elapsed();

    let t_iso1 = t_iso_fwd - t_exp;
    let t_rs = t_iso_rs - t_iso_fwd;
    let t_iso2 = t_exp_rs - t_iso_rs;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt_iso d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  iso→: {:.2?}  rs: {:.2?}  iso←: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander.avg_row_weight(), expander.avg_col_weight(),
        t_exp, t_iso1, t_rs, t_iso2, t_merkle, t_total
    );
}

fn bench_bolt_preprocess() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!(
        "  [bolt-preprocess] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}..."
    );

    // Preprocessing: sample ConwayGf8 expander, map coefficients through iso
    let iso = get_isomorphism();
    let expander_conway = ExpanderMatrix::<ConwayGf8>::new(m, degree, right_degree);
    let expander_bf32 =
        expander_conway.map_coeffs(|c| BinaryElem32::from_u128(iso.inverse(c.0 as u32) as u128));
    let num_constraints = expander_bf32.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

    // Data matrix: random BinaryElem32 elements
    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let t0 = Instant::now();

    // All BinaryElem32: expander + RS + Merkle
    expander_bf32.encode_matrix_inner_product_deferred_32(&mut mat);
    let t_exp = t0.elapsed();

    encode_poly_matrix_rs_with_params(&mut mat, m, num_constraints, &rs);
    let t_exp_rs = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt_preprocess d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander_bf32.avg_row_weight(), expander_bf32.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );

    // Correctness check: reverse iso on preprocessed expander + data, compare with direct ConwayGf8 path
    eprintln!("  [bolt-preprocess] running correctness check...");
    verify_preprocess_correctness(&expander_conway, &iso, m, n, num_constraints, rs_block_len);
}

fn verify_preprocess_correctness(
    expander_conway: &ExpanderMatrix<ConwayGf8>,
    iso: &bolt_rs::extension_fields::Gf2Iso,
    m: usize,
    n: usize,
    num_constraints: usize,
    rs_block_len: usize,
) {
    use bolt_rs::extension_fields::Gf2p32Direct;

    let total_cols = m + rs_block_len;

    // Generate random BinaryElem32 data
    let mut mat_bf32 = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat_bf32.as_mut_slice()[..m * n]);

    // Path A: preprocessed (BinaryElem32 expander on BinaryElem32 data)
    let expander_bf32 =
        expander_conway.map_coeffs(|c| BinaryElem32::from_u128(iso.inverse(c.0 as u32) as u128));
    let mut mat_a = mat_bf32.clone();
    expander_bf32.encode_matrix_inner_product_deferred_32(&mut mat_a);

    // Path B: direct ConwayGf8 path
    // Convert data to Gf2p32Direct via iso(forward), run ConwayGf8 expander
    let mut mat_conway = ColMajorMatrix::<Gf2p32Direct>::zeros(n, total_cols);
    {
        let src = mat_bf32.as_slice();
        let dst = mat_conway.as_mut_slice();
        for i in 0..(m * n) {
            let val = src[i].to_u128() as u32;
            let mapped = iso.forward(val);
            dst[i] = Gf2p32Direct::from_u128(mapped as u128);
        }
    }
    expander_conway.encode_matrix_conway(&mut mat_conway);

    // Compare parity columns: iso(forward) of Path A should match Path B
    let a_slice = mat_a.as_slice();
    let b_slice = mat_conway.as_slice();
    for col in m..(m + num_constraints) {
        for row in 0..n {
            let idx = row + col * n;
            let a_val = a_slice[idx].to_u128() as u32;
            let a_mapped = iso.forward(a_val);
            let b_val = b_slice[idx].to_u128() as u32;
            assert_eq!(
                a_mapped, b_val,
                "Mismatch at col={col} row={row}: preprocessed iso(forward)={a_mapped:#x} vs conway={b_val:#x}"
            );
        }
    }
    eprintln!("  [bolt-preprocess] correctness check passed!");
}

fn bench_bolt_xor() {
    let log_m = 23;
    let m: usize = 1 << log_m;
    let log_n = 7;
    let n: usize = 1 << log_n;
    let compression = 8;
    let degree = 8;
    let right_degree = degree * compression;

    eprintln!("  [bolt-xor] allocating m=2^{log_m} n=2^{log_n} c={degree} d={right_degree}...");

    // GF(2) expander: sample structure from ConwayGf8, then set all coefficients to 1
    let expander_base = ExpanderMatrix::<BinaryElem32>::new(m, degree, right_degree);
    let expander_xor = expander_base.map_coeffs(|_| BinaryElem32::from_u128(1));
    let num_constraints = expander_xor.num_constraints();
    let rs_block_len = num_constraints * 2;
    let total_cols = m + rs_block_len;
    let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

    let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
    fill_random_parallel_unseeded(&mut mat.as_mut_slice()[..m * n]);

    let t0 = Instant::now();

    expander_xor.encode_matrix_xor_only(&mut mat);
    let t_exp = t0.elapsed();

    encode_poly_matrix_rs_with_params(&mut mat, m, num_constraints, &rs);
    let t_exp_rs = t0.elapsed();

    build_merkle_selected::<BinaryElem32>(&mat);
    let t_total = t0.elapsed();

    let t_rs = t_exp_rs - t_exp;
    let t_merkle = t_total - t_exp_rs;

    eprintln!(
        "[e2e_bolt_xor d={} m=2^{} n=2^{} row_nnz={:.1} col_nnz={:.1}] expander: {:.2?}  rs: {:.2?}  merkle: {:.2?}  e2e: {:.2?}",
        degree, log_m, log_n, expander_xor.avg_row_weight(), expander_xor.avg_col_weight(),
        t_exp, t_rs, t_merkle, t_total
    );
}

// =====================================================================
// Ligerito recursive PCS benchmarks (configs from Ligerito.jl).
// =====================================================================

/// Compute number of queries for λ-bit security under unique decoding.
/// per-query error = 1 - δ/2 where δ = 1 - 1/inv_rate.
/// queries = ⌈λ / -log₂(1 - δ/2)⌉
fn queries_unique_decoding(inv_rate: usize, security_bits: usize) -> usize {
    let rate = 1.0 / inv_rate as f64;
    let delta = 1.0 - rate;
    let per_query_error = 1.0 - delta / 2.0;
    let bits_per_query = -per_query_error.log2();
    (security_bits as f64 / bits_per_query).ceil() as usize
}

/// Production Ligerito: T=BinaryElem32 (data), U=BinaryElem128 (challenges).
/// Initial polynomial stays at 32-bit (4 bytes/elem), only sumcheck
/// challenges and recursive RS use 128-bit (16 bytes/elem). This is
/// the correct instantiation for 128-bit soundness with minimal memory.
fn bench_ligerito(
    label: &str,
    log_n: usize,
    msg_cols: usize,
    num_rows: usize,
    recursive_steps: usize,
    dims: &[(usize, usize)],
    ks: &[usize],
) {
    use bolt_rs::binary_fields::BinaryElem128;
    use bolt_rs::ligerito_recursive::{recursive_prover, EncodeMethod, HashMethod, ProverConfig};
    use bolt_rs::merkle_tree::Sha256Hasher;
    use rand::SeedableRng;

    let n: usize = 1 << log_n;
    let inv_rate = 2;
    let num_queries = queries_unique_decoding(inv_rate, 100);

    let log_msg = (msg_cols as f64).log2() as usize;
    eprintln!(
        "  [ligerito-{}] allocating 2^{} poly (T=32, U=128), msg=2^{}×{} rows...",
        label, log_n, log_msg, num_rows
    );

    let config: ProverConfig<BinaryElem32, BinaryElem128> = ProverConfig {
        recursive_steps,
        initial_dims: (msg_cols, num_rows),
        dims: dims.to_vec(),
        initial_k: (num_rows as f64).log2() as usize,
        ks: ks.to_vec(),
        initial_rs: ReedSolomonEncoding::new(msg_cols, msg_cols * inv_rate),
        recursive_rs: dims
            .iter()
            .map(|&(m, _)| {
                bolt_rs::reed_solomon::ReedSolomonEncoding::<BinaryElem128>::new(m, m * inv_rate)
            })
            .collect(),
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF);
    let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

    let t0 = Instant::now();
    let proof = recursive_prover::<BinaryElem32, BinaryElem128, Sha256Hasher>(
        &config,
        &poly,
        num_queries,
        HashMethod::Cpu,
        EncodeMethod::Cpu,
    );
    let t_total = t0.elapsed();

    let proof_kb = proof.size_bytes() as f64 / 1024.0;
    eprintln!(
        "[ligerito n=2^{} msg=2^{}×{} steps={} q={}] prover: {:.2?}  proof: {:.2} KB  transcript: {}",
        log_n, log_msg, num_rows, recursive_steps, num_queries,
        t_total, proof_kb, proof.sumcheck_transcript.len(),
    );
    if std::env::var("LIGERITO_TIMING").is_ok() {
        proof.print_size_breakdown();
    }
}

/// Ligerito with GPU hashing (T=32, U=128). Same as bench_ligerito but
/// passes HashMethod::Gpu to use Metal hash kernels for merkle leaves.
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_gpuhash(
    label: &str,
    log_n: usize,
    msg_cols: usize,
    num_rows: usize,
    recursive_steps: usize,
    dims: &[(usize, usize)],
    ks: &[usize],
) {
    use bolt_rs::binary_fields::BinaryElem128;
    use bolt_rs::ligerito_recursive::{recursive_prover, EncodeMethod, HashMethod, ProverConfig};
    use bolt_rs::merkle_tree::Sha256Hasher;
    use rand::SeedableRng;

    let n: usize = 1 << log_n;
    let inv_rate = 2;
    let num_queries = queries_unique_decoding(inv_rate, 100);
    let gpu_kind = gpu_hash_kind_for(selected_hasher());

    let log_msg = (msg_cols as f64).log2() as usize;
    eprintln!(
        "  [ligerito-gpuhash-{}] 2^{} poly (T=32, U=128, GPU hash={:?}), msg=2^{}×{} rows...",
        label,
        log_n,
        selected_hasher().label(),
        log_msg,
        num_rows
    );

    let config: ProverConfig<BinaryElem32, BinaryElem128> = ProverConfig {
        recursive_steps,
        initial_dims: (msg_cols, num_rows),
        dims: dims.to_vec(),
        initial_k: (num_rows as f64).log2() as usize,
        ks: ks.to_vec(),
        initial_rs: ReedSolomonEncoding::new(msg_cols, msg_cols * inv_rate),
        recursive_rs: dims
            .iter()
            .map(|&(m, _)| {
                bolt_rs::reed_solomon::ReedSolomonEncoding::<BinaryElem128>::new(m, m * inv_rate)
            })
            .collect(),
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF);
    let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

    let t0 = Instant::now();
    let proof = recursive_prover::<BinaryElem32, BinaryElem128, Sha256Hasher>(
        &config,
        &poly,
        num_queries,
        HashMethod::Gpu(gpu_kind),
        EncodeMethod::Cpu,
    );
    let t_total = t0.elapsed();

    let proof_kb = proof.size_bytes() as f64 / 1024.0;
    eprintln!(
        "[ligerito_gpuhash n=2^{} msg=2^{}×{} steps={} q={}] prover: {:.2?}  proof: {:.2} KB  transcript: {}",
        log_n, log_msg, num_rows, recursive_steps, num_queries,
        t_total, proof_kb, proof.sumcheck_transcript.len(),
    );
    if std::env::var("LIGERITO_TIMING").is_ok() {
        proof.print_size_breakdown();
    }
}

fn bench_ligerito_20() {
    bench_ligerito("20", 20, 1 << 16, 1 << 4, 1, &[(1 << 12, 1 << 4)], &[4]);
}

fn bench_ligerito_23() {
    bench_ligerito(
        "23",
        23,
        1 << 19,
        1 << 4,
        2,
        &[(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4],
    );
}

fn bench_ligerito_25() {
    bench_ligerito(
        "25",
        25,
        1 << 20,
        1 << 5,
        2,
        &[(1 << 16, 1 << 4), (1 << 12, 1 << 4)],
        &[4, 4],
    );
}

fn bench_ligerito_30() {
    bench_ligerito(
        "30",
        30,
        1 << 23,
        1 << 7,
        3,
        &[(1 << 19, 1 << 4), (1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4, 4],
    );
}

// GPU-hash variants (Metal leaf hashing, CPU encode).
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_gpuhash_20() {
    bench_ligerito_gpuhash("20", 20, 1 << 16, 1 << 4, 1, &[(1 << 12, 1 << 4)], &[4]);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_gpuhash_23() {
    bench_ligerito_gpuhash(
        "23",
        23,
        1 << 19,
        1 << 4,
        2,
        &[(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4],
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_gpuhash_25() {
    bench_ligerito_gpuhash(
        "25",
        25,
        1 << 20,
        1 << 5,
        2,
        &[(1 << 16, 1 << 4), (1 << 12, 1 << 4)],
        &[4, 4],
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_gpuhash_30() {
    bench_ligerito_gpuhash(
        "30",
        30,
        1 << 23,
        1 << 7,
        3,
        &[(1 << 19, 1 << 4), (1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4, 4],
    );
}

// =====================================================================
// Ligerito with Metal FFT encode (T=32, U=128, Metal initial commit).
// =====================================================================

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_metal(
    label: &str,
    log_n: usize,
    msg_cols: usize,
    num_rows: usize,
    recursive_steps: usize,
    dims: &[(usize, usize)],
    ks: &[usize],
) {
    use bolt_rs::binary_fields::BinaryElem128;
    use bolt_rs::ligerito_recursive::{recursive_prover, EncodeMethod, HashMethod, ProverConfig};
    use bolt_rs::merkle_tree::Sha256Hasher;
    use rand::SeedableRng;

    let n: usize = 1 << log_n;
    let inv_rate = 2;
    let num_queries = queries_unique_decoding(inv_rate, 100);

    let log_msg = (msg_cols as f64).log2() as usize;
    eprintln!(
        "  [ligerito-metal-{}] 2^{} poly (T=32, U=128, Metal encode), msg=2^{}×{} rows...",
        label, log_n, log_msg, num_rows
    );

    let config: ProverConfig<BinaryElem32, BinaryElem128> = ProverConfig {
        recursive_steps,
        initial_dims: (msg_cols, num_rows),
        dims: dims.to_vec(),
        initial_k: (num_rows as f64).log2() as usize,
        ks: ks.to_vec(),
        initial_rs: ReedSolomonEncoding::new(msg_cols, msg_cols * inv_rate),
        recursive_rs: dims
            .iter()
            .map(|&(m, _)| {
                bolt_rs::reed_solomon::ReedSolomonEncoding::<BinaryElem128>::new(m, m * inv_rate)
            })
            .collect(),
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF);
    let poly: Vec<BinaryElem32> = (0..n).map(|_| rng.random()).collect();

    let t0 = Instant::now();
    let proof = recursive_prover::<BinaryElem32, BinaryElem128, Sha256Hasher>(
        &config,
        &poly,
        num_queries,
        HashMethod::Cpu,
        EncodeMethod::Metal,
    );
    let t_total = t0.elapsed();

    let proof_kb = proof.size_bytes() as f64 / 1024.0;
    eprintln!(
        "[ligerito_metal n=2^{} msg=2^{}×{} steps={} q={}] prover: {:.2?}  proof: {:.2} KB  transcript: {}",
        log_n, log_msg, num_rows, recursive_steps, num_queries,
        t_total, proof_kb, proof.sumcheck_transcript.len(),
    );
    if std::env::var("LIGERITO_TIMING").is_ok() {
        proof.print_size_breakdown();
    }
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_metal_20() {
    bench_ligerito_metal("20", 20, 1 << 16, 1 << 4, 1, &[(1 << 12, 1 << 4)], &[4]);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_metal_23() {
    bench_ligerito_metal(
        "23",
        23,
        1 << 19,
        1 << 4,
        2,
        &[(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4],
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_metal_25() {
    bench_ligerito_metal(
        "25",
        25,
        1 << 20,
        1 << 5,
        2,
        &[(1 << 16, 1 << 4), (1 << 12, 1 << 4)],
        &[4, 4],
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_metal_30() {
    bench_ligerito_metal(
        "30",
        30,
        1 << 23,
        1 << 7,
        3,
        &[(1 << 19, 1 << 4), (1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4, 4],
    );
}

// =====================================================================
// Ligerito with BinaryElem128 (T=U=BinaryElem128 throughout).
// =====================================================================

fn bench_ligerito_128(
    label: &str,
    log_n: usize,
    msg_cols: usize,
    num_rows: usize,
    recursive_steps: usize,
    dims: &[(usize, usize)],
    ks: &[usize],
) {
    use bolt_rs::binary_fields::BinaryElem128;
    use bolt_rs::ligerito_recursive::{recursive_prover, EncodeMethod, HashMethod, ProverConfig};
    use bolt_rs::merkle_tree::Sha256Hasher;
    use rand::SeedableRng;

    let n: usize = 1 << log_n;
    let inv_rate = 2;
    let num_queries = queries_unique_decoding(inv_rate, 100);

    let log_msg = (msg_cols as f64).log2() as usize;
    eprintln!(
        "  [ligerito-128-{}] allocating 2^{} poly (BinaryElem128), msg=2^{}×{} rows...",
        label, log_n, log_msg, num_rows
    );

    let config: ProverConfig<BinaryElem128, BinaryElem128> = ProverConfig {
        recursive_steps,
        initial_dims: (msg_cols, num_rows),
        dims: dims.to_vec(),
        initial_k: (num_rows as f64).log2() as usize,
        ks: ks.to_vec(),
        initial_rs: bolt_rs::reed_solomon::ReedSolomonEncoding::new(msg_cols, msg_cols * inv_rate),
        recursive_rs: dims
            .iter()
            .map(|&(m, _)| bolt_rs::reed_solomon::ReedSolomonEncoding::new(m, m * inv_rate))
            .collect(),
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF);
    let poly: Vec<BinaryElem128> = (0..n).map(|_| rng.random()).collect();

    let t0 = Instant::now();
    let proof = recursive_prover::<BinaryElem128, BinaryElem128, Sha256Hasher>(
        &config,
        &poly,
        num_queries,
        HashMethod::Cpu,
        EncodeMethod::Cpu,
    );
    let t_total = t0.elapsed();

    let proof_kb = proof.size_bytes() as f64 / 1024.0;
    eprintln!(
        "[ligerito128 n=2^{} msg=2^{}×{} steps={} q={}] prover: {:.2?}  proof: {:.2} KB  transcript: {}",
        log_n, log_msg, num_rows, recursive_steps, num_queries,
        t_total, proof_kb, proof.sumcheck_transcript.len(),
    );
    if std::env::var("LIGERITO_TIMING").is_ok() {
        proof.print_size_breakdown();
    }
}

fn bench_ligerito_128_20() {
    bench_ligerito_128("20", 20, 1 << 16, 1 << 4, 1, &[(1 << 12, 1 << 4)], &[4]);
}
fn bench_ligerito_128_23() {
    bench_ligerito_128(
        "23",
        23,
        1 << 19,
        1 << 4,
        2,
        &[(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4],
    );
}
// config_24 from Ligerito.jl (closest to 2^25):
// initial_dims=(2^18, 2^6), dims=[(2^14, 2^4), (2^10, 2^4)], ks=[4,4]
fn bench_ligerito_128_24() {
    bench_ligerito_128(
        "24",
        24,
        1 << 18,
        1 << 6,
        2,
        &[(1 << 14, 1 << 4), (1 << 10, 1 << 4)],
        &[4, 4],
    );
}
fn bench_ligerito_128_25() {
    bench_ligerito_128(
        "25",
        25,
        1 << 20,
        1 << 5,
        2,
        &[(1 << 16, 1 << 4), (1 << 12, 1 << 4)],
        &[4, 4],
    );
}
fn bench_ligerito_128_30() {
    bench_ligerito_128(
        "30",
        30,
        1 << 23,
        1 << 7,
        3,
        &[(1 << 19, 1 << 4), (1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4, 4],
    );
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_128_gpuhash(
    label: &str,
    log_n: usize,
    msg_cols: usize,
    num_rows: usize,
    recursive_steps: usize,
    dims: &[(usize, usize)],
    ks: &[usize],
) {
    use bolt_rs::binary_fields::BinaryElem128;
    use bolt_rs::ligerito_recursive::{recursive_prover, EncodeMethod, HashMethod, ProverConfig};
    use bolt_rs::merkle_tree::Sha256Hasher;
    use rand::SeedableRng;

    let n: usize = 1 << log_n;
    let inv_rate = 2;
    let num_queries = queries_unique_decoding(inv_rate, 100);
    let gpu_kind = gpu_hash_kind_for(selected_hasher());

    let log_msg = (msg_cols as f64).log2() as usize;
    eprintln!(
        "  [ligerito-128-gpuhash-{}] 2^{} poly (BinaryElem128, GPU hash={:?}), msg=2^{}×{} rows...",
        label,
        log_n,
        selected_hasher().label(),
        log_msg,
        num_rows
    );

    let config: ProverConfig<BinaryElem128, BinaryElem128> = ProverConfig {
        recursive_steps,
        initial_dims: (msg_cols, num_rows),
        dims: dims.to_vec(),
        initial_k: (num_rows as f64).log2() as usize,
        ks: ks.to_vec(),
        initial_rs: bolt_rs::reed_solomon::ReedSolomonEncoding::new(msg_cols, msg_cols * inv_rate),
        recursive_rs: dims
            .iter()
            .map(|&(m, _)| bolt_rs::reed_solomon::ReedSolomonEncoding::new(m, m * inv_rate))
            .collect(),
    };

    let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF);
    let poly: Vec<BinaryElem128> = (0..n).map(|_| rng.random()).collect();

    let t0 = Instant::now();
    let proof = recursive_prover::<BinaryElem128, BinaryElem128, Sha256Hasher>(
        &config,
        &poly,
        num_queries,
        HashMethod::Gpu(gpu_kind),
        EncodeMethod::Cpu,
    );
    let t_total = t0.elapsed();

    let proof_kb = proof.size_bytes() as f64 / 1024.0;
    eprintln!(
        "[ligerito128_gpuhash n=2^{} msg=2^{}×{} steps={} q={}] prover: {:.2?}  proof: {:.2} KB  transcript: {}",
        log_n, log_msg, num_rows, recursive_steps, num_queries,
        t_total, proof_kb, proof.sumcheck_transcript.len(),
    );
    if std::env::var("LIGERITO_TIMING").is_ok() {
        proof.print_size_breakdown();
    }
}

#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_128_gpuhash_20() {
    bench_ligerito_128_gpuhash("20", 20, 1 << 16, 1 << 4, 1, &[(1 << 12, 1 << 4)], &[4]);
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_128_gpuhash_23() {
    bench_ligerito_128_gpuhash(
        "23",
        23,
        1 << 19,
        1 << 4,
        2,
        &[(1 << 15, 1 << 4), (1 << 11, 1 << 4)],
        &[4, 4],
    );
}
#[cfg(all(target_os = "macos", feature = "metal_gpu"))]
fn bench_ligerito_128_gpuhash_25() {
    bench_ligerito_128_gpuhash(
        "25",
        25,
        1 << 20,
        1 << 5,
        2,
        &[(1 << 16, 1 << 4), (1 << 12, 1 << 4)],
        &[4, 4],
    );
}

// =====================================================================
// Standalone sumcheck benchmarks
// =====================================================================

fn bench_sumcheck<T: BinaryElem + Send + Sync>(label: &str, log_n: usize)
where
    rand::distr::StandardUniform: rand::distr::Distribution<T>,
{
    use bolt_rs::multilinear_poly::MultiLinearPoly;
    use bolt_rs::sumcheck::SumcheckProverInstance;
    use rand::SeedableRng;

    let n = 1usize << log_n;
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF);
    let f_evals: Vec<T> = (0..n).map(|_| rand::RngExt::random(&mut rng)).collect();
    let b_evals: Vec<T> = (0..n).map(|_| rand::RngExt::random(&mut rng)).collect();

    let f = MultiLinearPoly::new(f_evals);
    let b = MultiLinearPoly::new(b_evals);
    let h: T = f
        .evals
        .iter()
        .zip(b.evals.iter())
        .map(|(&fi, &bi)| fi * bi)
        .fold(T::zero(), |a, v| a + v);

    let t0 = Instant::now();
    let (mut prover, _s1) = SumcheckProverInstance::new(f, b, h);
    for _ in 0..(log_n - 1) {
        let ri: T = rand::RngExt::random(&mut rng);
        prover.fold(ri);
    }
    let elapsed = t0.elapsed();

    eprintln!("[sumcheck {} n=2^{}] {:.2?}", label, log_n, elapsed);
}

fn bench_sumcheck_32_23() {
    bench_sumcheck::<BinaryElem32>("32", 23);
}
fn bench_sumcheck_32_24() {
    bench_sumcheck::<BinaryElem32>("32", 24);
}
fn bench_sumcheck_32_25() {
    bench_sumcheck::<BinaryElem32>("32", 25);
}

fn bench_sumcheck_128_23() {
    use bolt_rs::binary_fields::BinaryElem128;
    bench_sumcheck::<BinaryElem128>("128", 23);
}
fn bench_sumcheck_128_24() {
    use bolt_rs::binary_fields::BinaryElem128;
    bench_sumcheck::<BinaryElem128>("128", 24);
}
fn bench_sumcheck_128_25() {
    use bolt_rs::binary_fields::BinaryElem128;
    bench_sumcheck::<BinaryElem128>("128", 25);
}

fn bench_sumcheck_32_26() {
    bench_sumcheck::<BinaryElem32>("32", 26);
}
fn bench_sumcheck_128_26() {
    use bolt_rs::binary_fields::BinaryElem128;
    bench_sumcheck::<BinaryElem128>("128", 26);
}

fn bench_sumcheck_32_27() {
    bench_sumcheck::<BinaryElem32>("32", 27);
}
fn bench_sumcheck_128_27() {
    use bolt_rs::binary_fields::BinaryElem128;
    bench_sumcheck::<BinaryElem128>("128", 27);
}

fn print_usage() {
    eprintln!("Usage: quick_bench [OPTIONS] [SYSTEM...]");
    eprintln!();
    eprintln!("Systems: bolt, bolt32, bolt-iso, bolt-preprocess, bolt-xor, bolt-metal, bolt32-metal, bolt-iso-metal, bolt-preprocess-metal, bolt-xor-metal, raa, raa-small, rs, brakedown");
    eprintln!("  (no system args = run all benches matching the active flags, each in an isolated subprocess)");
    eprintln!();
    eprintln!("Options:");
    eprintln!("  --metal          Run only Metal GPU sync benchmarks");
    eprintln!("  --pipelined      Run only within-commit pipelined benchmarks");
    eprintln!("  --all            Run everything: CPU + Metal sync + Metal pipelined");
    eprintln!("  --no-isolation   Run all benches in one process (legacy mode; may OOM on macOS)");
    eprintln!();
    eprintln!("Default suite (no flags): CPU only.");
    eprintln!("--metal:               only MetalSync.");
    eprintln!("--pipelined:           only MetalPipelined.");
    eprintln!("--metal --pipelined:   MetalSync + MetalPipelined (no CPU).");
    eprintln!("--all:                 CPU + MetalSync + MetalPipelined.");
}

/// Benchmark category. Each bench belongs to exactly one of these.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchKind {
    /// CPU-only bench. Runs by default (no flags).
    Cpu,
    /// Synchronous Metal GPU bench. Runs when `--metal` is passed.
    MetalSync,
    /// Within-commit pipelined Metal bench. Runs when `--pipelined` is passed.
    MetalPipelined,
    /// CPU-encode + GPU-hash sync bench. Runs when `--gpu-hash` is passed.
    GpuHashSync,
    /// CPU-encode ‖ GPU-hash pipelined bench. Runs when `--gpu-hash-pipelined` is passed.
    GpuHashPipelined,
}

/// All available benchmark names with their category. Filter semantics:
///   no flags             → only `Cpu`
///   --metal              → only `MetalSync` (no CPU, no pipelined)
///   --pipelined          → only `MetalPipelined`
///   --metal --pipelined  → MetalSync + MetalPipelined (no CPU)
///   --all                → Cpu + MetalSync + MetalPipelined (everything)
///
/// To run a CPU bench together with metal benches without using --all,
/// name them explicitly: `quick_bench bolt bolt-metal`.
const ALL_BENCHES: &[(&str, BenchKind)] = &[
    // CPU
    ("bolt", BenchKind::Cpu),
    ("bolt32", BenchKind::Cpu),
    ("bolt32-d8", BenchKind::Cpu),
    ("bolt32-d12", BenchKind::Cpu),
    ("bolt-iso", BenchKind::Cpu),
    ("bolt-direct", BenchKind::Cpu),
    ("bolt-preprocess", BenchKind::Cpu),
    ("bolt-xor", BenchKind::Cpu),
    ("raa", BenchKind::Cpu),
    ("raa-small", BenchKind::Cpu),
    ("rs", BenchKind::Cpu),
    ("brakedown", BenchKind::Cpu),
    // Ligerito recursive PCS (configs from Ligerito.jl)
    ("ligerito-20", BenchKind::Cpu),
    ("ligerito-23", BenchKind::Cpu),
    ("ligerito-25", BenchKind::Cpu),
    ("ligerito-30", BenchKind::Cpu),
    ("ligerito-gpuhash-20", BenchKind::GpuHashSync),
    ("ligerito-gpuhash-23", BenchKind::GpuHashSync),
    ("ligerito-gpuhash-25", BenchKind::GpuHashSync),
    ("ligerito-gpuhash-30", BenchKind::GpuHashSync),
    ("ligerito-metal-20", BenchKind::MetalSync),
    ("ligerito-metal-23", BenchKind::MetalSync),
    ("ligerito-metal-25", BenchKind::MetalSync),
    ("ligerito-metal-30", BenchKind::MetalSync),
    ("ligerito-128-20", BenchKind::Cpu),
    ("ligerito-128-23", BenchKind::Cpu),
    ("ligerito-128-24", BenchKind::Cpu),
    ("ligerito-128-25", BenchKind::Cpu),
    ("ligerito-128-30", BenchKind::Cpu),
    ("ligerito-128-gpuhash-20", BenchKind::GpuHashSync),
    ("ligerito-128-gpuhash-23", BenchKind::GpuHashSync),
    ("ligerito-128-gpuhash-25", BenchKind::GpuHashSync),
    // Standalone sumcheck
    ("sumcheck-32-23", BenchKind::Cpu),
    ("sumcheck-32-24", BenchKind::Cpu),
    ("sumcheck-32-25", BenchKind::Cpu),
    ("sumcheck-128-23", BenchKind::Cpu),
    ("sumcheck-128-24", BenchKind::Cpu),
    ("sumcheck-128-25", BenchKind::Cpu),
    ("sumcheck-32-26", BenchKind::Cpu),
    ("sumcheck-128-26", BenchKind::Cpu),
    ("sumcheck-32-27", BenchKind::Cpu),
    ("sumcheck-128-27", BenchKind::Cpu),
    // Metal sync
    ("bolt-metal", BenchKind::MetalSync),
    ("bolt32-metal", BenchKind::MetalSync),
    ("bolt32-d8-metal", BenchKind::MetalSync),
    ("bolt32-d12-metal", BenchKind::MetalSync),
    ("bolt-iso-metal", BenchKind::MetalSync),
    ("bolt-preprocess-metal", BenchKind::MetalSync),
    ("bolt-xor-metal", BenchKind::MetalSync),
    ("raa-metal", BenchKind::MetalSync),
    ("rs-metal", BenchKind::MetalSync),
    ("brakedown-metal", BenchKind::MetalSync),
    // Metal pipelined (within-commit)
    ("bolt-metal-pipelined", BenchKind::MetalPipelined),
    ("bolt32-metal-pipelined", BenchKind::MetalPipelined),
    ("bolt32-d8-metal-pipelined", BenchKind::MetalPipelined),
    ("bolt32-d12-metal-pipelined", BenchKind::MetalPipelined),
    ("bolt-xor-metal-pipelined", BenchKind::MetalPipelined),
    ("bolt-preprocess-metal-pipelined", BenchKind::MetalPipelined),
    ("brakedown-metal-pipelined", BenchKind::MetalPipelined),
    // CPU-encode + GPU-hash (flipped pipeline).
    ("bolt-gpuhash-sync", BenchKind::GpuHashSync),
    ("bolt32-gpuhash-sync", BenchKind::GpuHashSync),
    ("bolt32-d8-gpuhash-sync", BenchKind::GpuHashSync),
    ("bolt32-d12-gpuhash-sync", BenchKind::GpuHashSync),
    ("bolt-direct-gpuhash-sync", BenchKind::GpuHashSync),
    ("bolt-preprocess-gpuhash-sync", BenchKind::GpuHashSync),
    ("bolt-xor-gpuhash-sync", BenchKind::GpuHashSync),
    ("rs-gpuhash-sync", BenchKind::GpuHashSync),
    ("brakedown-gpuhash-sync", BenchKind::GpuHashSync),
    ("raa-gpuhash-sync", BenchKind::GpuHashSync),
    ("raa-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("raa-small-gpuhash-sync", BenchKind::GpuHashSync),
    ("bolt-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("bolt32-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("bolt32-d8-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("bolt32-d12-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("bolt-direct-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    (
        "bolt-preprocess-gpuhash-pipelined",
        BenchKind::GpuHashPipelined,
    ),
    ("bolt-xor-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("rs-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("brakedown-gpuhash-pipelined", BenchKind::GpuHashPipelined),
    ("raa-small-gpuhash-pipelined", BenchKind::GpuHashPipelined),
];

/// Format a Duration as `Xm YYs` or `Y.Ys` for compact display.
fn fmt_dur(d: std::time::Duration) -> String {
    let s = d.as_secs();
    if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}.{:01}s", s, d.subsec_millis() / 100)
    }
}

/// Run a list of benchmarks each in its own subprocess. Memory is fully
/// released between benches (avoids macOS swap-thrashing / "stuck" state
/// from accumulated allocations across heavy benches), and a hung bench
/// can be Ctrl-C'd individually without losing the rest.
fn run_isolated(names: &[&str], extra_flags: &[String]) -> i32 {
    use std::process::Command;
    let exe = std::env::current_exe().expect("current_exe");
    let mut failed = 0;
    let total = names.len();
    let suite_start = Instant::now();
    for (idx, name) in names.iter().enumerate() {
        let elapsed = suite_start.elapsed();
        eprintln!();
        eprintln!("════════════════════════════════════════════════════════════════");
        eprintln!(
            "  [{}/{}] starting '{}'   (suite elapsed: {})",
            idx + 1,
            total,
            name,
            fmt_dur(elapsed)
        );
        eprintln!("════════════════════════════════════════════════════════════════");
        let bench_start = Instant::now();
        let status = Command::new(&exe)
            .arg(name)
            .args(extra_flags)
            .env("BOLT_QUICK_BENCH_ISOLATED", "1")
            .status();
        let bench_dur = bench_start.elapsed();
        match status {
            Ok(s) if s.success() => {
                eprintln!("  ✓ '{}' done in {}", name, fmt_dur(bench_dur));
            }
            Ok(s) => {
                failed += 1;
                eprintln!(
                    "  ✗ '{}' exited with {} after {}",
                    name,
                    s,
                    fmt_dur(bench_dur)
                );
            }
            Err(e) => {
                failed += 1;
                eprintln!("  ✗ '{}' failed to spawn: {}", name, e);
            }
        }
    }
    let total_elapsed = suite_start.elapsed();
    eprintln!();
    eprintln!("════════════════════════════════════════════════════════════════");
    eprintln!(
        "  Suite complete: {}/{} passed in {}",
        total - failed,
        total,
        fmt_dur(total_elapsed)
    );
    eprintln!("════════════════════════════════════════════════════════════════");
    if failed > 0 {
        1
    } else {
        0
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // Parse --hasher <name> (default sha256). Accepted names: sha256, blake3,
    // blake2s, blake2b, keccak256. Set ONCE and read everywhere via
    // `selected_hasher()`.
    let hasher_choice = {
        let mut choice = HasherChoice::Sha256;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--hasher" {
                if i + 1 >= args.len() {
                    eprintln!("error: --hasher requires a value (sha256|blake3|blake2s|blake2b|keccak256)");
                    std::process::exit(1);
                }
                match HasherChoice::parse(&args[i + 1]) {
                    Some(c) => choice = c,
                    None => {
                        eprintln!("error: unknown hasher {:?} (expected sha256|blake3|blake2s|blake2b|keccak256)", args[i + 1]);
                        std::process::exit(1);
                    }
                }
            }
            i += 1;
        }
        choice
    };
    let _ = HASHER_CHOICE.set(hasher_choice);

    let use_all = args.iter().any(|a| a == "--all");
    #[allow(unused)]
    let use_metal = use_all || args.iter().any(|a| a == "--metal");
    let use_pipelined = use_all || args.iter().any(|a| a == "--pipelined");
    let use_gpu_hash = use_all || args.iter().any(|a| a == "--gpu-hash");
    let use_gpu_hash_pipelined = use_all || args.iter().any(|a| a == "--gpu-hash-pipelined");
    let use_cpu =
        use_all || (!use_metal && !use_pipelined && !use_gpu_hash && !use_gpu_hash_pipelined);
    let no_isolation = args.iter().any(|a| a == "--no-isolation");

    // Collect positional system names, skipping flags AND the value that
    // follows `--hasher` (so `--hasher blake3 bolt` parses as bolt, not blake3).
    let systems: Vec<&str> = {
        let mut out = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str();
            if a == "--hasher" {
                i += 2;
                continue;
            }
            if a.starts_with("--") {
                i += 1;
                continue;
            }
            out.push(a);
            i += 1;
        }
        out
    };
    let run_all = systems.is_empty();
    // Heavy benches excluded from implicit "run everything" — must be named
    // explicitly. Currently: the big "raa" / "raa-metal" (2^7 × 2^23,
    // ~16–33 GiB, OOMs most machines). "raa-small" still runs under run_all.
    let has_enough_ram = {
        let gb = sys_ram_gb();
        eprintln!("  detected RAM: {} GB", gb);
        gb >= 40
    };
    let implicit_excluded = |name: &str| {
        match name {
            "raa" | "raa-metal" | "raa-gpuhash-sync" | "raa-gpuhash-pipelined" => !has_enough_ram,
            "ligerito-30" => !has_enough_ram,
            "ligerito-128-30" => true, // always explicit (128-bit poly, very slow)
            _ => false,
        }
    };
    let run = |name: &str| {
        if run_all {
            !implicit_excluded(name)
        } else {
            systems.iter().any(|&s| s == name)
        }
    };

    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return;
    }

    // Auto-isolate when:
    //   * running all benches (no specific names), OR
    //   * more than one bench was named (e.g. when run_benchmarks.sh forwards
    //     `bolt bolt-iso` as a single invocation)
    // and not already inside a subprocess. Disable with --no-isolation.
    let should_isolate = !no_isolation
        && std::env::var("BOLT_QUICK_BENCH_ISOLATED").is_err()
        && (run_all || systems.len() > 1);
    if should_isolate {
        // Forward flags AND the value after --hasher (a positional value, not
        // a flag itself) to the child subprocesses.
        let extra_flags: Vec<String> = {
            let mut out = Vec::new();
            let mut i = 0;
            while i < args.len() {
                let a = &args[i];
                if a == "--hasher" && i + 1 < args.len() {
                    out.push(a.clone());
                    out.push(args[i + 1].clone());
                    i += 2;
                    continue;
                }
                if a.starts_with("--") {
                    out.push(a.clone());
                }
                i += 1;
            }
            out
        };
        let names: Vec<&str> = if run_all {
            // Category filter. By default (no flags), only CPU runs.
            // --metal adds MetalSync. --pipelined adds MetalPipelined.
            // --all is shorthand for `--metal --pipelined` plus keeping CPU.
            //
            // Big "raa" / "raa-metal" (2^7 × 2^23, ~16–33 GiB) excluded from
            // implicit runs — OOM most machines. Run explicitly with
            // `quick_bench raa` / `./run_benchmarks.sh raa-metal`.
            ALL_BENCHES
                .iter()
                .filter(|(name, _)| !implicit_excluded(name))
                .filter(|(_, kind)| match kind {
                    BenchKind::Cpu => use_cpu,
                    BenchKind::MetalSync => use_metal,
                    BenchKind::MetalPipelined => use_pipelined,
                    BenchKind::GpuHashSync => use_gpu_hash,
                    BenchKind::GpuHashPipelined => use_gpu_hash_pipelined,
                })
                .map(|(n, _)| *n)
                .collect()
        } else {
            systems.clone()
        };
        let code = run_isolated(&names, &extra_flags);
        std::process::exit(code);
    }

    eprintln!(
        "=== Quick benchmarks (single run, 2^30 message elements, hasher={}) ===\n",
        selected_hasher().label()
    );

    let n0 = 64;
    let d002 = BrakedownParams {
        alpha: 0.11,
        r: 1.0 / 0.704,
        c: 8,
        d: 21,
        n0,
    };
    let d007 = BrakedownParams {
        alpha: 0.238,
        r: 1.0 / 0.581,
        c: 13,
        d: 14,
        n0,
    };

    if run("bolt") {
        eprintln!("[1/7] Bolt (sketch code: expander + RS + Merkle) — CPU");
        bench_bolt_cpu();
    }

    if run("bolt32") {
        eprintln!("\n[1b] Bolt32 (32-bit coeffs, degree 16, e2e)");
        bench_bolt32();
    }

    if run("bolt32-d8") {
        eprintln!("\n[1b-d8] Bolt32 (32-bit coeffs, degree 8, e2e)");
        bench_bolt32_d8();
    }

    if run("bolt32-d12") {
        eprintln!("\n[1b-d12] Bolt32 (32-bit coeffs, degree 12, e2e)");
        bench_bolt32_d12();
    }

    if run("bolt-iso") {
        eprintln!("\n[1c] Bolt iso (ext-field expander → BinaryElem32 RS → back)");
        bench_bolt_iso();
    }

    if run("bolt-direct") {
        eprintln!("\n[1c'] Bolt direct (native Gf2p32Direct pipeline, no iso)");
        bench_bolt_direct();
    }

    if run("bolt-preprocess") {
        eprintln!("\n[1d] Bolt preprocess (preprocessed GF(2^8) expander as BinaryElem32, all-32-bit pipeline)");
        bench_bolt_preprocess();
    }

    if run("bolt-xor") {
        eprintln!("\n[1e] Bolt XOR (GF(2) expander, XOR-only accumulation)");
        bench_bolt_xor();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-metal") || (run_all && use_metal) {
        eprintln!("\n[2/6] Bolt (sketch code: expander + RS + Merkle) — Metal GPU");
        bench_bolt_metal();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-metal-pipelined") || (run_all && (use_metal || use_pipelined)) {
        eprintln!("\n[2-pipe] Bolt Metal pipelined (GPU encode ‖ CPU merkle)");
        bench_bolt_metal_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-gpuhash-sync") {
        eprintln!("\n[2-ghs] Bolt CPU encode + GPU hash (sync)");
        bench_bolt_gpuhash_sync();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-gpuhash-pipelined") {
        eprintln!("\n[2-ghp] Bolt CPU encode ‖ GPU hash (pipelined)");
        bench_bolt_gpuhash_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-gpuhash-sync") {
        eprintln!("\n[2b-ghs] Bolt32 (d=16) CPU encode + GPU hash (sync)");
        bench_bolt32_gpuhash_sync();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d8-gpuhash-sync") {
        eprintln!("\n[2b-d8-ghs] Bolt32 d=8 CPU encode + GPU hash (sync)");
        bench_bolt32_gpuhash_sync_d8();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d12-gpuhash-sync") {
        eprintln!("\n[2b-d12-ghs] Bolt32 d=12 CPU encode + GPU hash (sync)");
        bench_bolt32_gpuhash_sync_d12();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-gpuhash-pipelined") {
        eprintln!("\n[2b-ghp] Bolt32 (d=16) CPU encode ‖ GPU hash (pipelined)");
        bench_bolt32_gpuhash_pipelined();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d8-gpuhash-pipelined") {
        eprintln!("\n[2b-d8-ghp] Bolt32 d=8 CPU encode ‖ GPU hash (pipelined)");
        bench_bolt32_gpuhash_pipelined_d8();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d12-gpuhash-pipelined") {
        eprintln!("\n[2b-d12-ghp] Bolt32 d=12 CPU encode ‖ GPU hash (pipelined)");
        bench_bolt32_gpuhash_pipelined_d12();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("rs-gpuhash-sync") {
        eprintln!("\n[4-ghs] Interleaved RS CPU encode + GPU hash (sync)");
        bench_interleaved_rs_gpuhash_sync();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("rs-gpuhash-pipelined") {
        eprintln!("\n[4-ghp] Interleaved RS CPU encode ‖ GPU hash (pipelined)");
        bench_interleaved_rs_gpuhash_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("brakedown-gpuhash-sync") {
        eprintln!("\n[6-ghs] Brakedown CPU encode + GPU hash (sync)");
        bench_brakedown_gpuhash_sync(9, 21, &d002, "delta=0.02");
        bench_brakedown_gpuhash_sync(10, 20, &d007, "delta=0.07");
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("brakedown-gpuhash-pipelined") {
        eprintln!("\n[6-ghp] Brakedown CPU encode ‖ GPU hash (pipelined)");
        bench_brakedown_gpuhash_pipelined(9, 21, &d002, "delta=0.02");
        bench_brakedown_gpuhash_pipelined(10, 20, &d007, "delta=0.07");
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("raa-gpuhash-sync") {
        eprintln!("\n[R-ghs] RAA CPU encode + GPU hash (sync)");
        bench_raa_gpuhash_sync();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("raa-gpuhash-pipelined") {
        eprintln!("\n[R-ghp] RAA CPU encode ‖ GPU hash (pipelined)");
        bench_raa_gpuhash_pipelined();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("raa-small-gpuhash-sync") {
        eprintln!("\n[3-ghs] RAA (small) CPU encode + GPU hash (sync)");
        bench_raa_small_gpuhash_sync();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("raa-small-gpuhash-pipelined") {
        eprintln!("\n[3-ghp] RAA (small) CPU encode ‖ GPU hash (pipelined)");
        bench_raa_small_gpuhash_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-direct-gpuhash-sync") {
        eprintln!("\n[2d-ghs] Bolt-direct CPU encode + GPU hash (sync)");
        bench_bolt_direct_gpuhash_sync();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-direct-gpuhash-pipelined") {
        eprintln!("\n[2d-ghp] Bolt-direct CPU encode ‖ GPU hash (pipelined)");
        bench_bolt_direct_gpuhash_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-preprocess-gpuhash-sync") {
        eprintln!("\n[2p-ghs] Bolt-preprocess CPU encode + GPU hash (sync)");
        bench_bolt_preprocess_gpuhash_sync();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-preprocess-gpuhash-pipelined") {
        eprintln!("\n[2p-ghp] Bolt-preprocess CPU encode ‖ GPU hash (pipelined)");
        bench_bolt_preprocess_gpuhash_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-xor-gpuhash-sync") {
        eprintln!("\n[2x-ghs] Bolt-xor CPU encode + GPU hash (sync)");
        bench_bolt_xor_gpuhash_sync();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-xor-gpuhash-pipelined") {
        eprintln!("\n[2x-ghp] Bolt-xor CPU encode ‖ GPU hash (pipelined)");
        bench_bolt_xor_gpuhash_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-metal-pipelined") || (run_all && (use_metal || use_pipelined)) {
        eprintln!("\n[2b-pipe] Bolt32 Metal pipelined");
        bench_bolt32_metal_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d8-metal-pipelined") || (run_all && (use_metal || use_pipelined)) {
        eprintln!("\n[2b-d8-pipe] Bolt32 d=8 Metal pipelined");
        bench_bolt32_metal_pipelined_d8();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d12-metal-pipelined") || (run_all && (use_metal || use_pipelined)) {
        eprintln!("\n[2b-d12-pipe] Bolt32 d=12 Metal pipelined");
        bench_bolt32_metal_pipelined_d12();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-xor-metal-pipelined") || (run_all && (use_metal || use_pipelined)) {
        eprintln!("\n[2e-pipe] Bolt xor Metal pipelined");
        bench_bolt_xor_metal_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-preprocess-metal-pipelined") || (run_all && (use_metal || use_pipelined)) {
        eprintln!("\n[2d-pipe] Bolt preprocess Metal pipelined");
        bench_bolt_preprocess_metal_pipelined();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-metal") || (run_all && use_metal) {
        eprintln!("\n[2b] Bolt32 — Metal GPU (32-bit CLMUL)");
        bench_bolt32_metal();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d8-metal") || (run_all && use_metal) {
        eprintln!("\n[2b-d8] Bolt32 d=8 — Metal GPU (32-bit CLMUL)");
        bench_bolt32_metal_d8();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt32-d12-metal") || (run_all && use_metal) {
        eprintln!("\n[2b-d12] Bolt32 d=12 — Metal GPU (32-bit CLMUL)");
        bench_bolt32_metal_d12();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-iso-metal") || (run_all && use_metal) {
        eprintln!("\n[2c] Bolt iso — Metal GPU (Conway 8-bit expander)");
        bench_bolt_iso_metal();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-preprocess-metal") || (run_all && use_metal) {
        eprintln!("\n[2d] Bolt preprocess — Metal GPU (preprocessed 32-bit CLMUL)");
        bench_bolt_preprocess_metal();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("bolt-xor-metal") || (run_all && use_metal) {
        eprintln!("\n[2e] Bolt xor — Metal GPU (XOR-only)");
        bench_bolt_xor_metal();
    }

    if run("raa") {
        eprintln!("\n[3/6] RAA (repeat-accumulate-accumulate + Merkle) — 2^30 elements");
        bench_raa();
    }

    if run("raa-small") {
        eprintln!("\n[3b/6] RAA — 2^29 elements");
        bench_raa_small();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("raa-metal") {
        eprintln!("\n[3c] RAA — Metal GPU");
        bench_raa_metal();
    }

    if run("rs") {
        eprintln!("\n[4/6] Interleaved Reed-Solomon + Merkle");
        bench_interleaved_rs();
    }

    if run("fft-field-compare") {
        eprintln!("\n[fft-field-compare] GF(2^32) vs GF(2^8) FFT at size 2^8");
        bench_fft_field_compare();
    }

    if run("fft-direct-vs-bf32") {
        eprintln!("\n[fft-direct-vs-bf32] BinaryElem32 SIMD vs Gf2p32Direct generic FFT");
        bench_fft_direct_vs_bf32();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("fft-field-compare-metal") || (run_all && use_metal) {
        eprintln!("\n[fft-field-compare-metal] Metal GF(2^32) vs Metal GF(2^8) FFT at size 2^8");
        bench_fft_field_compare_metal();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("rs-metal") || (run_all && use_metal) {
        eprintln!("\n[4b] Interleaved Reed-Solomon + Merkle — Metal GPU FFT");
        bench_interleaved_rs_metal();
    }

    if run("brakedown") {
        eprintln!("\n[5/6] Brakedown (linear-time encoding + Merkle) — optimal proof dimensions");
        bench_brakedown(9, 21, &d002, "delta=0.02");
        bench_brakedown(10, 20, &d007, "delta=0.07");
    }

    if run("ligerito-20") {
        eprintln!("\n[L20] Ligerito recursive PCS — config_20 (2^20)");
        bench_ligerito_20();
    }
    if run("ligerito-23") {
        eprintln!("\n[L23] Ligerito recursive PCS — config_23 (2^23)");
        bench_ligerito_23();
    }
    if run("ligerito-25") {
        eprintln!("\n[L25] Ligerito recursive PCS — config_25 (2^25)");
        bench_ligerito_25();
    }
    if run("ligerito-30") {
        eprintln!("\n[L30] Ligerito recursive PCS — config_30 (2^30)");
        bench_ligerito_30();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-gpuhash-20") {
        eprintln!("\n[LG20] Ligerito GPU-hash — config_20 (2^20)");
        bench_ligerito_gpuhash_20();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-gpuhash-23") {
        eprintln!("\n[LG23] Ligerito GPU-hash — config_23 (2^23)");
        bench_ligerito_gpuhash_23();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-gpuhash-25") {
        eprintln!("\n[LG25] Ligerito GPU-hash — config_25 (2^25)");
        bench_ligerito_gpuhash_25();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-gpuhash-30") {
        eprintln!("\n[LG30] Ligerito GPU-hash — config_30 (2^30)");
        bench_ligerito_gpuhash_30();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-metal-20") {
        eprintln!("\n[LM20] Ligerito Metal encode — config_20 (2^20)");
        bench_ligerito_metal_20();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-metal-23") {
        eprintln!("\n[LM23] Ligerito Metal encode — config_23 (2^23)");
        bench_ligerito_metal_23();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-metal-25") {
        eprintln!("\n[LM25] Ligerito Metal encode — config_25 (2^25)");
        bench_ligerito_metal_25();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-metal-30") {
        eprintln!("\n[LM30] Ligerito Metal encode — config_30 (2^30)");
        bench_ligerito_metal_30();
    }

    if run("ligerito-128-20") {
        eprintln!("\n[L128-20] Ligerito 128-bit — config_20 (2^20)");
        bench_ligerito_128_20();
    }
    if run("ligerito-128-23") {
        eprintln!("\n[L128-23] Ligerito 128-bit — config_23 (2^23)");
        bench_ligerito_128_23();
    }
    if run("ligerito-128-24") {
        eprintln!("\n[L128-24] Ligerito 128-bit — config_24 (2^24)");
        bench_ligerito_128_24();
    }
    if run("ligerito-128-25") {
        eprintln!("\n[L128-25] Ligerito 128-bit — config_25 (2^25)");
        bench_ligerito_128_25();
    }
    if run("ligerito-128-30") {
        eprintln!("\n[L128-30] Ligerito 128-bit — config_30 (2^30)");
        bench_ligerito_128_30();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-128-gpuhash-20") {
        eprintln!("\n[L128G20] Ligerito 128-bit GPU-hash — config_20 (2^20)");
        bench_ligerito_128_gpuhash_20();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-128-gpuhash-23") {
        eprintln!("\n[L128G23] Ligerito 128-bit GPU-hash — config_23 (2^23)");
        bench_ligerito_128_gpuhash_23();
    }
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("ligerito-128-gpuhash-25") {
        eprintln!("\n[L128G25] Ligerito 128-bit GPU-hash — config_25 (2^25)");
        bench_ligerito_128_gpuhash_25();
    }

    // Standalone sumcheck benchmarks
    if run("sumcheck-32-23") {
        eprintln!("\n[SC32-23] Sumcheck GF(2^32) 2^23");
        bench_sumcheck_32_23();
    }
    if run("sumcheck-32-24") {
        eprintln!("\n[SC32-24] Sumcheck GF(2^32) 2^24");
        bench_sumcheck_32_24();
    }
    if run("sumcheck-32-25") {
        eprintln!("\n[SC32-25] Sumcheck GF(2^32) 2^25");
        bench_sumcheck_32_25();
    }
    if run("sumcheck-128-23") {
        eprintln!("\n[SC128-23] Sumcheck GF(2^128) 2^23");
        bench_sumcheck_128_23();
    }
    if run("sumcheck-128-24") {
        eprintln!("\n[SC128-24] Sumcheck GF(2^128) 2^24");
        bench_sumcheck_128_24();
    }
    if run("sumcheck-128-25") {
        eprintln!("\n[SC128-25] Sumcheck GF(2^128) 2^25");
        bench_sumcheck_128_25();
    }
    if run("sumcheck-32-26") {
        eprintln!("\n[SC32-26] Sumcheck GF(2^32) 2^26");
        bench_sumcheck_32_26();
    }
    if run("sumcheck-128-26") {
        eprintln!("\n[SC128-26] Sumcheck GF(2^128) 2^26");
        bench_sumcheck_128_26();
    }
    if run("sumcheck-32-27") {
        eprintln!("\n[SC32-27] Sumcheck GF(2^32) 2^27");
        bench_sumcheck_32_27();
    }
    if run("sumcheck-128-27") {
        eprintln!("\n[SC128-27] Sumcheck GF(2^128) 2^27");
        bench_sumcheck_128_27();
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("brakedown-metal") || (run_all && use_metal) {
        eprintln!("\n[5b] Brakedown — Metal GPU");
        bench_brakedown_metal(9, 21, &d002, "delta=0.02");
        bench_brakedown_metal(10, 20, &d007, "delta=0.07");
    }

    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    if run("brakedown-metal-pipelined") || (run_all && (use_metal || use_pipelined)) {
        eprintln!("\n[5b-pipe] Brakedown Metal pipelined");
        bench_brakedown_metal_pipelined(9, 21, &d002, "delta=0.02");
        bench_brakedown_metal_pipelined(10, 20, &d007, "delta=0.07");
    }

    eprintln!("\n=== Done ===");
}
