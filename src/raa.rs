//! RAA (Repeat-Accumulate-Accumulate) encoding
//!
//! Encodes a matrix of messages via:
//! 1. Repeat each message column q times
//! 2. Permute columns by π₁
//! 3. Prefix-XOR across columns
//! 4. Permute columns by π₂
//! 5. Prefix-XOR across columns

use crate::binary_fields::BinaryElem;
use crate::matrix::ColMajorMatrix;
use rayon::prelude::*;

/// Repeat: copy each of the first `msg_len` message columns into `q-1` additional columns.
pub fn raa_repeat<T: BinaryElem + Send + Sync>(
    mat: &mut ColMajorMatrix<T>,
    msg_len: usize,
    q: usize,
) {
    let nrows = mat.num_rows();
    debug_assert_eq!(mat.num_cols(), msg_len * q);

    let base = mat.as_mut_slice().as_mut_ptr() as usize;

    (0..msg_len).into_par_iter().for_each(|i| {
        let ptr = base as *mut T;
        for rep in 0..(q - 1) {
            let dst_col = msg_len + i * (q - 1) + rep;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ptr.add(i * nrows) as *const T,
                    ptr.add(dst_col * nrows),
                    nrows,
                );
            }
        }
    });
}

/// Permute columns out-of-place: `result[:, j] = mat[:, perm[j]]` for all j.
///
/// Uses chunked parallelism with an explicit element loop (auto-vectorizes
/// to AVX2) instead of per-column rayon tasks with memcpy, matching Julia's
/// `@threads for j` + `@simd for row` pattern.
pub fn raa_permute_columns<T: BinaryElem + Send + Sync>(
    result: &mut ColMajorMatrix<T>,
    mat: &ColMajorMatrix<T>,
    perm: &[usize],
) {
    let nrows = mat.num_rows();
    let ncols = mat.num_cols();
    debug_assert_eq!(result.num_rows(), nrows);
    debug_assert_eq!(result.num_cols(), ncols);
    debug_assert_eq!(perm.len(), ncols);

    let src_base = mat.as_slice().as_ptr() as usize;
    let dst_base = result.as_mut_slice().as_mut_ptr() as usize;

    // Static partition with rayon's persistent thread pool — threads stay
    // alive between calls, preserving per-core TLB state.
    let nthreads = rayon::current_num_threads();
    let chunk = (ncols + nthreads - 1) / nthreads;

    // Use scalar (non-vectorized) copies. AVX2 vmovups 128-byte bursts
    // degrade ~2x after any large sequential write (memset, prefix_xor) due
    // to Intel memory controller scheduling. Scalar 4-byte accesses avoid
    // this, matching Julia's actual codegen (which also doesn't vectorize
    // matrix column copies due to stride calculations).
    (0..nthreads).into_par_iter().for_each(|tid| {
        let s = src_base as *const T;
        let d = dst_base as *mut T;
        let col_start = tid * chunk;
        let col_end = ((tid + 1) * chunk).min(ncols);
        for j in col_start..col_end {
            let src_col = perm[j];
            let src_off = src_col * nrows;
            let dst_off = j * nrows;
            for r in 0..nrows {
                unsafe {
                    let v = std::ptr::read_volatile(s.add(src_off + r) as *const u32);
                    std::ptr::write_volatile(d.add(dst_off + r) as *mut u32, v);
                }
            }
        }
    });
}

/// Permute columns in-place via cycle-following (like Julia's `Base.permute!!`).
///
/// After this call, column j holds what was originally at column `perm[j]`.
/// Only needs one temporary column (nrows elements) instead of a full matrix.
pub fn raa_permute_columns_inplace<T: BinaryElem + Send + Sync>(
    mat: &mut ColMajorMatrix<T>,
    perm: &[usize],
) {
    let nrows = mat.num_rows();
    let ncols = mat.num_cols();
    debug_assert_eq!(perm.len(), ncols);

    let mut visited = vec![false; ncols];
    let mut temp_col = vec![T::zero(); nrows];
    let base = mat.as_mut_slice().as_mut_ptr() as usize;

    for start in 0..ncols {
        if visited[start] || perm[start] == start {
            visited[start] = true;
            continue;
        }

        // Save column at 'start' to temp.
        let ptr = base as *mut T;
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.add(start * nrows) as *const T,
                temp_col.as_mut_ptr(),
                nrows,
            );
        }

        // Follow the cycle: move col[perm[j]] → col[j].
        let mut j = start;
        loop {
            visited[j] = true;
            let src = perm[j];
            if src == start {
                // Close the cycle: copy temp → col[j].
                unsafe {
                    std::ptr::copy_nonoverlapping(temp_col.as_ptr(), ptr.add(j * nrows), nrows);
                }
                break;
            }
            // Copy col[src] → col[j].
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ptr.add(src * nrows) as *const T,
                    ptr.add(j * nrows),
                    nrows,
                );
            }
            j = src;
        }
    }
}

/// Prefix-XOR across columns (cumulative sum in GF(2^k)).
///
/// Sequential scan: each column XORs with its predecessor. With nrows=128
/// (512B columns contiguous in memory), a single thread already saturates
/// DRAM bandwidth. The inner row loop auto-vectorizes to AVX2.
pub fn raa_prefix_xor<T: BinaryElem + Send + Sync>(mat: &mut ColMajorMatrix<T>) {
    let nrows = mat.num_rows();
    let ncols = mat.num_cols();

    if ncols <= 1 {
        return;
    }

    if std::mem::size_of::<T>() == 4 {
        let data = unsafe {
            std::slice::from_raw_parts_mut(
                mat.as_mut_slice().as_mut_ptr() as *mut u32,
                nrows * ncols,
            )
        };
        for col in 1..ncols {
            let prev_off = (col - 1) * nrows;
            let cur_off = col * nrows;
            for r in 0..nrows {
                data[cur_off + r] ^= data[prev_off + r];
            }
        }
        return;
    }

    let base = mat.as_mut_slice().as_mut_ptr() as usize;
    for col in 1..ncols {
        for row in 0..nrows {
            unsafe {
                let ptr = base as *mut T;
                let prev = *ptr.add(row + (col - 1) * nrows);
                let cur = ptr.add(row + col * nrows);
                *cur = *cur + prev;
            }
        }
    }
}

/// Full RAA encode: repeat → permute(π₁) → prefix-XOR → permute(π₂) → prefix-XOR.
///
/// `mat` must be `n_rows × (msg_len * q)` with first `msg_len` columns filled.
/// `temp` must have the same dimensions (used as scratch space for out-of-place
/// permutation).
/// `pi1`, `pi2` are permutations of `0..msg_len*q`.
///
/// The result is left in `mat`.
pub fn raa_encode<T: BinaryElem + Send + Sync>(
    mat: &mut ColMajorMatrix<T>,
    temp: &mut ColMajorMatrix<T>,
    msg_len: usize,
    q: usize,
    pi1: &[usize],
    pi2: &[usize],
) {
    raa_repeat(mat, msg_len, q);
    raa_permute_columns(temp, mat, pi1);
    raa_prefix_xor(temp);
    raa_permute_columns(mat, temp, pi2);
    raa_prefix_xor(mat);
}

/// Auto-selecting RAA encode: uses out-of-place parallel permutation if
/// enough RAM is available, otherwise falls back to in-place cycle-following.
pub fn raa_encode_auto<T: BinaryElem + Send + Sync>(
    mat: &mut ColMajorMatrix<T>,
    msg_len: usize,
    q: usize,
    pi1: &[usize],
    pi2: &[usize],
) {
    raa_repeat(mat, msg_len, q);

    let nrows = mat.num_rows();
    let ncols = mat.num_cols();
    let full_temp_bytes = nrows * ncols * std::mem::size_of::<T>();
    let available = available_ram_bytes();
    let headroom = 1usize << 30;

    if available > full_temp_bytes + headroom {
        let mut temp = ColMajorMatrix::<T>::zeros(nrows, ncols);
        raa_permute_columns(&mut temp, mat, pi1);
        raa_prefix_xor(&mut temp);
        raa_permute_columns(mat, &mut temp, pi2);
        raa_prefix_xor(mat);
    } else {
        eprintln!("[raa_encode_auto] available RAM ({:.1} GiB) < needed ({:.1} GiB), using in-place permute",
            available as f64 / (1u64 << 30) as f64,
            (full_temp_bytes + headroom) as f64 / (1u64 << 30) as f64);
        raa_permute_columns_inplace(mat, pi1);
        raa_prefix_xor(mat);
        raa_permute_columns_inplace(mat, pi2);
        raa_prefix_xor(mat);
    }
}

/// Best-effort detection of available RAM in bytes.
fn available_ram_bytes() -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Ok(contents) = std::fs::read_to_string("/proc/meminfo") {
            for line in contents.lines() {
                if line.starts_with("MemAvailable:") {
                    if let Some(kb_str) = line.split_whitespace().nth(1) {
                        if let Ok(kb) = kb_str.parse::<usize>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        // sysctl hw.memsize gives total RAM; vm_stat gives free pages
        // Approximate: use 70% of total as "available"
        use std::process::Command;
        if let Ok(output) = Command::new("sysctl").arg("-n").arg("hw.memsize").output() {
            if let Ok(s) = String::from_utf8(output.stdout) {
                if let Ok(total) = s.trim().parse::<usize>() {
                    return total * 7 / 10;
                }
            }
        }
    }
    // Fallback: assume 16 GiB
    16usize << 30
}

/// Generate a random permutation of `0..n` using the given RNG.
pub fn random_permutation<R: rand::Rng>(n: usize, rng: &mut R) -> Vec<usize> {
    use rand::seq::SliceRandom;
    let mut perm: Vec<usize> = (0..n).collect();
    perm.shuffle(rng);
    perm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn test_raa_repeat() {
        let nrows = 4;
        let msg_len = 3;
        let q = 3;
        let ncols = msg_len * q;

        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        for col in 0..msg_len {
            for row in 0..nrows {
                mat.set(row, col, BinaryElem32::from((col * nrows + row + 1) as u32));
            }
        }

        raa_repeat(&mut mat, msg_len, q);

        for i in 0..msg_len {
            let orig = mat.column(i).to_vec();
            for rep in 0..(q - 1) {
                let dst_col = msg_len + i * (q - 1) + rep;
                assert_eq!(
                    mat.column(dst_col),
                    orig.as_slice(),
                    "repeat mismatch at msg_col={}, rep={}",
                    i,
                    rep
                );
            }
        }
    }

    #[test]
    fn test_raa_prefix_xor() {
        let nrows = 2;
        let ncols = 4;
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);

        for j in 0..ncols {
            mat.set(0, j, BinaryElem32::from((j + 1) as u32));
            mat.set(1, j, BinaryElem32::from((j + 10) as u32));
        }

        raa_prefix_xor(&mut mat);

        assert_eq!(mat.get(0, 0).to_u128() as u32, 1);
        assert_eq!(mat.get(0, 1).to_u128() as u32, 1 ^ 2);
        assert_eq!(mat.get(0, 2).to_u128() as u32, 1 ^ 2 ^ 3);
        assert_eq!(mat.get(0, 3).to_u128() as u32, 1 ^ 2 ^ 3 ^ 4);
        assert_eq!(mat.get(1, 0).to_u128() as u32, 10);
        assert_eq!(mat.get(1, 1).to_u128() as u32, 10 ^ 11);
        assert_eq!(mat.get(1, 2).to_u128() as u32, 10 ^ 11 ^ 12);
        assert_eq!(mat.get(1, 3).to_u128() as u32, 10 ^ 11 ^ 12 ^ 13);
    }

    #[test]
    fn test_raa_permute_columns() {
        let nrows = 2;
        let ncols = 4;
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        let mut result = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);

        for j in 0..ncols {
            mat.set(0, j, BinaryElem32::from((j + 1) as u32));
            mat.set(1, j, BinaryElem32::from((j + 10) as u32));
        }

        let perm = vec![3, 2, 1, 0];
        raa_permute_columns(&mut result, &mat, &perm);

        for j in 0..ncols {
            assert_eq!(
                result.column(j),
                mat.column(perm[j]),
                "permute mismatch at col {}",
                j
            );
        }
    }

    #[test]
    fn test_raa_encode_deterministic() {
        let nrows = 8;
        let msg_len = 64;
        let q = 4;
        let ncols = msg_len * q;
        let seed = 42u64;

        let encode_with_seed = |s: u64| {
            let mut rng = StdRng::seed_from_u64(s);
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

        let mat1 = encode_with_seed(seed);
        let mat2 = encode_with_seed(seed);
        assert_eq!(
            mat1.as_slice(),
            mat2.as_slice(),
            "Same seed must produce same encoding"
        );

        let mat3 = encode_with_seed(seed + 1);
        assert_ne!(
            mat1.as_slice(),
            mat3.as_slice(),
            "Different seed must produce different encoding"
        );
    }

    /// Pin RAA encode output for a specific seed to catch regressions.
    #[test]
    fn test_raa_encode_pinned() {
        let nrows = 8;
        let msg_len = 64;
        let q = 4;
        let ncols = msg_len * q;

        let mut rng = StdRng::seed_from_u64(42);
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

        let mut h: u64 = 0;
        for v in mat.as_slice() {
            let val = v.to_u128() as u64;
            h = h.wrapping_mul(6364136223846793005).wrapping_add(1) ^ val;
        }

        assert_eq!(h, 5337226380758689080, "RAA encode hash mismatch");
        assert_eq!(mat.get(0, 0).to_u128(), 702635403, "mat[0,0]");
        assert_eq!(mat.get(0, 128).to_u128(), 1789186130, "mat[0,128]");
        assert_eq!(mat.get(7, 255).to_u128(), 4136420338, "mat[7,255]");

        let mut rng2 = StdRng::seed_from_u64(42);
        let mut mat2 = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        for col in 0..msg_len {
            for row in 0..nrows {
                mat2.set(row, col, rng2.random());
            }
        }
        let pi1b = random_permutation(ncols, &mut rng2);
        let pi2b = random_permutation(ncols, &mut rng2);
        let mut temp2 = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        raa_encode(&mut mat2, &mut temp2, msg_len, q, &pi1b, &pi2b);

        assert_eq!(
            mat.as_slice(),
            mat2.as_slice(),
            "Deterministic RAA encoding mismatch"
        );
    }

    /// Verify Metal RAA encode matches CPU RAA encode.
    #[cfg(all(target_os = "macos", feature = "metal_gpu"))]
    #[test]
    fn test_metal_raa_matches_cpu() {
        let nrows = 64usize;
        let msg_len = 32usize;
        let q = 4usize;
        let ncols = msg_len * q;

        let mut rng = StdRng::seed_from_u64(7777);
        let mut mat_ref = ColMajorMatrix::<BinaryElem32>::zeros(nrows, ncols);
        for col in 0..msg_len {
            for v in mat_ref.column_mut(col).iter_mut() {
                *v = rng.random();
            }
        }
        let pi1 = random_permutation(ncols, &mut rng);
        let pi2 = random_permutation(ncols, &mut rng);

        // CPU reference
        let mut mat_cpu = mat_ref.clone();
        raa_encode_auto(&mut mat_cpu, msg_len, q, &pi1, &pi2);

        // Metal
        let ctx = crate::metal_gpu::MetalContext::get();
        let mut mat_metal = mat_ref.clone();
        let pi1_u32: Vec<u32> = pi1.iter().map(|&x| x as u32).collect();
        let pi2_u32: Vec<u32> = pi2.iter().map(|&x| x as u32).collect();
        ctx.raa_encode(&mut mat_metal, msg_len, q, &pi1_u32, &pi2_u32);

        assert_eq!(
            mat_cpu.as_slice(),
            mat_metal.as_slice(),
            "Metal RAA output differs from CPU"
        );
    }
}
