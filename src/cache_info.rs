//! Runtime detection of CPU cache sizes for dynamic prefetch tuning.
//!
//! Detects L1d and L2 cache sizes once at startup, then computes optimal
//! prefetch depths based on actual hardware.
//!
//! Cache line size is intentionally *not* detected here — it is architecturally
//! fixed (128 B on aarch64, 64 B on x86_64) and kept as a compile-time constant
//! in `expander/optimized.rs` so the compiler can unroll prefetch loops.

use std::sync::OnceLock;

/// Detected cache hierarchy parameters.
#[derive(Debug, Clone, Copy)]
pub struct CacheInfo {
    /// L1 data cache size in bytes.
    pub l1d_size: usize,
    /// L2 cache size in bytes.
    pub l2_size: usize,
    /// Single-core sequential read bandwidth from DRAM (bytes/sec).
    /// 0.0 if measurement failed.
    pub stream_bw: f64,
}

/// Computed prefetch depths for a given column byte stride.
#[derive(Debug, Clone, Copy)]
pub struct PrefetchConfig {
    /// Number of columns to prefetch ahead into L1.
    pub l1_depth: usize,
    /// Maximum next-constraint columns to prefetch into L2.
    /// 0 means skip L2 prefetch entirely.
    pub l2_depth: usize,
}

static CACHE_INFO: OnceLock<CacheInfo> = OnceLock::new();

impl CacheInfo {
    /// Get the singleton `CacheInfo`, detecting on first call.
    pub fn get() -> &'static CacheInfo {
        CACHE_INFO.get_or_init(|| detect_cache_info())
    }

    /// Compute prefetch depths for columns of `byte_stride` bytes,
    /// reserving `overhead_bytes` of L1 for accumulators / parity buffers.
    pub fn prefetch_config(&self, byte_stride: usize, overhead_bytes: usize) -> PrefetchConfig {
        let l1_depth = if byte_stride == 0 {
            2
        } else {
            (self.l1d_size.saturating_sub(overhead_bytes) / byte_stride).clamp(2, 16)
        };

        let capacity_depth = if byte_stride == 0 {
            0
        } else {
            self.l2_size.saturating_sub(self.l1d_size) / byte_stride
        };

        // Bandwidth-aware scaling:
        // Reference: at ~12 GB/s per-core streaming, depth=16 works well.
        // Scale linearly with measured bandwidth.
        let bw_depth = if self.stream_bw > 0.0 {
            ((self.stream_bw / 12e9) * 16.0) as usize
        } else {
            16 // fallback if measurement failed
        };

        let l2_depth = capacity_depth.min(bw_depth);

        PrefetchConfig { l1_depth, l2_depth }
    }
}

/// Detect cache sizes from the OS, falling back to architecture defaults.
/// Measures streaming bandwidth after cache sizes are known.
fn detect_cache_info() -> CacheInfo {
    let mut info;

    #[cfg(target_os = "macos")]
    {
        info = if let Some(i) = detect_macos() {
            i
        } else {
            fallback_defaults()
        };
    }

    #[cfg(target_os = "linux")]
    {
        info = if let Some(i) = detect_linux() {
            i
        } else {
            fallback_defaults()
        };
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        info = fallback_defaults();
    }

    info.stream_bw = measure_streaming_bandwidth(info.l2_size);
    info
}

/// Measure single-core sequential read bandwidth from DRAM.
///
/// Reads a buffer larger than L2 to ensure we measure DRAM throughput,
/// not cache hits. Touches one byte per cache line to minimise ALU noise.
/// Cost: ~2 ms on typical hardware.
///
/// Uses `read_volatile` for the load — without it, LLVM's alias analysis
/// observes that `buf` is constant-zero and folds the entire loop away,
/// producing `elapsed ≈ 0` and a bogus 0.0 bandwidth. With volatile the
/// load is forced to happen and we get a real measurement.
fn measure_streaming_bandwidth(l2_size: usize) -> f64 {
    let size = (l2_size * 2).max(8 * 1024 * 1024).min(64 * 1024 * 1024);
    let mut buf = vec![0u8; size];
    // Touch each page to fault them in and prevent LLVM from inferring
    // "all zero" too cheaply. Write a non-zero pattern that depends on
    // the index so the compiler can't trivially constant-fold it.
    let cl = if cfg!(target_arch = "aarch64") {
        128
    } else {
        64
    };
    {
        let mut i = 0usize;
        while i < size {
            buf[i] = (i & 0xFF) as u8;
            i += cl;
        }
    }

    // Timed pass — touch one byte per cache line via volatile reads.
    let start = std::time::Instant::now();
    let mut sum = 0u64;
    let ptr = buf.as_ptr();
    let mut offset = 0;
    while offset < size {
        sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(ptr.add(offset)) } as u64);
        offset += cl;
    }
    std::hint::black_box(sum);
    let elapsed = start.elapsed().as_secs_f64();

    if elapsed > 0.0 {
        size as f64 / elapsed
    } else {
        0.0
    }
}

/// macOS: read cache sizes via sysctl.
#[cfg(target_os = "macos")]
fn detect_macos() -> Option<CacheInfo> {
    fn sysctl_usize(name: &str) -> Option<usize> {
        let output = std::process::Command::new("sysctl")
            .args(["-n", name])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let s = std::str::from_utf8(&output.stdout).ok()?.trim();
        s.parse().ok()
    }

    let l1d = sysctl_usize("hw.l1dcachesize")?;
    let l2 = sysctl_usize("hw.l2cachesize")?;

    Some(CacheInfo {
        l1d_size: l1d,
        l2_size: l2,
        stream_bw: 0.0, // filled in by detect_cache_info
    })
}

/// Linux: read cache sizes from sysfs.
#[cfg(target_os = "linux")]
fn detect_linux() -> Option<CacheInfo> {
    let base = "/sys/devices/system/cpu/cpu0/cache";

    let mut l1d_size: Option<usize> = None;
    let mut l2_size: Option<usize> = None;

    for idx in 0..4 {
        let dir = format!("{}/index{}", base, idx);
        let cache_type = match std::fs::read_to_string(format!("{}/type", dir)) {
            Ok(s) => s.trim().to_string(),
            Err(_) => continue,
        };
        let size = match read_cache_size(&format!("{}/size", dir)) {
            Some(s) => s,
            None => continue,
        };
        let level = std::fs::read_to_string(format!("{}/level", dir))
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);

        if level == 1 && cache_type == "Data" {
            l1d_size = Some(size);
        } else if level == 2 && (cache_type == "Unified" || cache_type == "Data") {
            l2_size = Some(size);
        }
    }

    Some(CacheInfo {
        l1d_size: l1d_size?,
        l2_size: l2_size?,
        stream_bw: 0.0, // filled in by detect_cache_info
    })
}

/// Parse a sysfs size string like "48K" or "1024K" into bytes.
#[cfg(target_os = "linux")]
fn read_cache_size(path: &str) -> Option<usize> {
    let s = std::fs::read_to_string(path).ok()?;
    let s = s.trim();
    if let Some(kb) = s.strip_suffix('K') {
        kb.parse::<usize>().ok().map(|v| v * 1024)
    } else if let Some(mb) = s.strip_suffix('M') {
        mb.parse::<usize>().ok().map(|v| v * 1024 * 1024)
    } else {
        s.parse().ok()
    }
}

fn fallback_defaults() -> CacheInfo {
    #[cfg(target_arch = "aarch64")]
    {
        CacheInfo {
            l1d_size: 64 * 1024,      // 64 KB
            l2_size: 4 * 1024 * 1024, // 4 MB
            stream_bw: 0.0,           // filled in by detect_cache_info
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        CacheInfo {
            l1d_size: 48 * 1024,  // 48 KB
            l2_size: 1024 * 1024, // 1 MB
            stream_bw: 0.0,       // filled in by detect_cache_info
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detected_values_are_sane() {
        let info = CacheInfo::get();
        assert!(
            info.l1d_size >= 8 * 1024,
            "L1d too small: {}",
            info.l1d_size
        );
        assert!(
            info.l1d_size <= 1024 * 1024,
            "L1d too large: {}",
            info.l1d_size
        );
        assert!(info.l2_size >= 64 * 1024, "L2 too small: {}", info.l2_size);
        assert!(
            info.l2_size <= 256 * 1024 * 1024,
            "L2 too large: {}",
            info.l2_size
        );
        assert!(info.l2_size > info.l1d_size, "L2 should be larger than L1d");
        // stream_bw is allowed to be 0.0 (treated as "measurement skipped"
        // sentinel by prefetch_config — falls back to depth=16). It just
        // can't be negative or NaN.
        assert!(
            info.stream_bw >= 0.0 && info.stream_bw.is_finite(),
            "stream_bw must be a non-negative finite f64: {}",
            info.stream_bw
        );
    }

    #[test]
    fn prefetch_config_known_inputs() {
        // stream_bw=0 → fallback bw_depth=16
        let info = CacheInfo {
            l1d_size: 64 * 1024,      // 64 KB
            l2_size: 4 * 1024 * 1024, // 4 MB
            stream_bw: 0.0,
        };

        // byte_stride = 512 (128 rows * 4 bytes), overhead = 1024
        let pf = info.prefetch_config(512, 1024);
        // (65536 - 1024) / 512 = 126, clamped to 16
        assert_eq!(pf.l1_depth, 16);
        // capacity_depth = (4194304 - 65536) / 512 = 8064
        // bw_depth = 16 (fallback), min(8064, 16, 64) = 16
        assert_eq!(pf.l2_depth, 16);

        // byte_stride = 32768 (8192 rows * 4 bytes), overhead = 65536
        let pf = info.prefetch_config(32768, 65536);
        // (65536 - 65536) / 32768 = 0, clamped to 2
        assert_eq!(pf.l1_depth, 2);
        // capacity_depth = (4194304 - 65536) / 32768 = 126
        // bw_depth = 16 (fallback), min(126, 16, 64) = 16
        assert_eq!(pf.l2_depth, 16);

        // byte_stride = 0 edge case
        let pf = info.prefetch_config(0, 0);
        assert_eq!(pf.l1_depth, 2);
        assert_eq!(pf.l2_depth, 0);
    }

    #[test]
    fn prefetch_config_bandwidth_scaled() {
        // ~8 GB/s (M3 Air-class): bw_depth = (8e9/12e9)*16 ≈ 10
        let info = CacheInfo {
            l1d_size: 64 * 1024,
            l2_size: 4 * 1024 * 1024,
            stream_bw: 8e9,
        };
        let pf = info.prefetch_config(512, 1024);
        assert_eq!(pf.l2_depth, 10);

        // ~18 GB/s (M3 Max-class): bw_depth = (18e9/12e9)*16 = 24
        let info = CacheInfo {
            l1d_size: 64 * 1024,
            l2_size: 4 * 1024 * 1024,
            stream_bw: 18e9,
        };
        let pf = info.prefetch_config(512, 1024);
        assert_eq!(pf.l2_depth, 24);

        // Very high BW: limited by capacity_depth (8064), not bandwidth
        let info = CacheInfo {
            l1d_size: 64 * 1024,
            l2_size: 4 * 1024 * 1024,
            stream_bw: 100e9,
        };
        let pf = info.prefetch_config(512, 1024);
        // bw_depth = (100/12)*16 = 133, capacity_depth = 8064 → min = 133
        assert_eq!(pf.l2_depth, 133);
    }

    #[test]
    fn prefetch_config_small_l2() {
        let info = CacheInfo {
            l1d_size: 48 * 1024,
            l2_size: 48 * 1024, // L2 == L1d (degenerate)
            stream_bw: 12e9,
        };
        let pf = info.prefetch_config(512, 1024);
        assert_eq!(pf.l2_depth, 0); // no L2 headroom → skip L2 prefetch
    }
}
