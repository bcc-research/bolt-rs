//! Metal GPU acceleration for expander encode.
//!
//! Provides a `MetalContext` that lazily initializes the Metal device,
//! command queue, and compiled compute pipelines.

pub mod csr;
pub mod shader;

pub use csr::{CsrConstraints32, CsrConstraints8, CsrConstraintsConway8};

use metal::*;
use std::sync::{Mutex, OnceLock};

use crate::binary_fields::BinaryElem32;
use crate::matrix::ColMajorMatrix;

/// Persistent scratch buffers for `hash_columns_gpu`. Reused across
/// calls so the pipelined gpuhash benches don't pay a
/// `new_buffer` cost per invocation. Each slot tracks its current
/// capacity in bytes; if the next call asks for more, we grow by
/// dropping and reallocating (rare — bench sizes are stable).
struct HashScratch {
    out_buf: Option<Buffer>,
    out_cap: usize,
    params_buf: Option<Buffer>,
}

impl HashScratch {
    const fn new() -> Self {
        Self {
            out_buf: None,
            out_cap: 0,
            params_buf: None,
        }
    }
}

/// When `BOLT_DISABLE_HASH_SCRATCH=1` is set at process start, the
/// `hash_columns_gpu` path skips the persistent scratch and allocates
/// fresh Metal buffers on every call. Useful for measuring the
/// cold-path cost of GPU hashing to compare against the warm-reuse
/// path that benches normally exercise.
fn hash_scratch_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("BOLT_DISABLE_HASH_SCRATCH")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false)
    })
}

/// Build a 16-entry lookup table for 4-bit carry-less multiply.
///
/// Given a coefficient, produces `lut[i] = clmul(coeff, i)` for `i` in `0..16`
/// by computing the 4 single-bit shifts and XOR-combining them.
///
/// The resulting table is uploaded to Metal as buffer(6) for the
/// `expander_inner_product_8` kernel.
fn lut4_build(coeff: u32) -> [u64; 16] {
    let a = coeff as u64;
    let s0 = a;
    let s1 = a << 1;
    let s2 = a << 2;
    let s3 = a << 3;
    [
        0,
        s0,
        s1,
        s0 ^ s1,
        s2,
        s0 ^ s2,
        s1 ^ s2,
        s0 ^ s1 ^ s2,
        s3,
        s0 ^ s3,
        s1 ^ s3,
        s0 ^ s1 ^ s3,
        s2 ^ s3,
        s0 ^ s2 ^ s3,
        s1 ^ s2 ^ s3,
        s0 ^ s1 ^ s2 ^ s3,
    ]
}

/// Build global nibble lookup table for 8-bit coefficients.
///
/// For each of the 256 possible 8-bit coefficient values and each of the 16
/// nibble values (0..15), precomputes `CLMUL(coeff, nibble)` as a u64.
/// Layout: `table[coeff][nibble_val]` = `CLMUL(coeff, nibble_val)`.
///
/// Total size: 256 × 16 × 8 = 32 KB.
///
/// Used by the Metal `expander_inner_product_8` kernel to replace the
/// 32-iteration CLMUL loop with 8 nibble lookups per multiply.
pub fn build_nibble_lut_8() -> Box<[[u64; 16]; 256]> {
    let mut table = Box::new([[0u64; 16]; 256]);
    for c in 0..256u32 {
        table[c as usize] = lut4_build(c);
    }
    table
}

/// Pre-allocated Metal buffers for 8-bit encode dispatch.
pub struct MetalWorkspace8 {
    row_offsets_buf: Buffer,
    col_indices_buf: Buffer,
    coefficients_buf: Buffer,
    parity_buf: Buffer,
    n_rows_buf: Buffer,
    nibble_lut_buf: Buffer,
    num_constraints_buf: Buffer,
    constraints_per_group_buf: Buffer,
    n_rows: u32,
    num_constraints: usize,
}

/// Workspace for 32-bit CLMUL kernel (bolt32, bolt-preprocess).
pub struct MetalWorkspace32 {
    row_offsets_buf: Buffer,
    col_indices_buf: Buffer,
    coefficients_buf: Buffer,
    parity_buf: Buffer,
    n_rows_buf: Buffer,
    num_constraints_buf: Buffer,
    constraints_per_group_buf: Buffer,
    n_rows: u32,
    num_constraints: usize,
}

/// Workspace for XOR-only kernel (bolt-xor).
pub struct MetalWorkspaceXor {
    row_offsets_buf: Buffer,
    col_indices_buf: Buffer,
    parity_buf: Buffer,
    n_rows_buf: Buffer,
    num_constraints_buf: Buffer,
    constraints_per_group_buf: Buffer,
    n_rows: u32,
    num_constraints: usize,
}

/// Workspace for Conway GF(2^8) kernel (bolt-iso).
pub struct MetalWorkspaceConway8 {
    row_offsets_buf: Buffer,
    col_indices_buf: Buffer,
    coefficients_buf: Buffer,
    parity_buf: Buffer,
    n_rows_buf: Buffer,
    num_constraints_buf: Buffer,
    constraints_per_group_buf: Buffer,
    n_rows: u32,
    num_constraints: usize,
}

/// Async handle for an in-flight `fft_rs_encode_matrix_begin` command buffer.
///
/// Holds the committed Metal `CommandBuffer` and a phantom borrow tying its
/// lifetime to the parity slice that the GPU is reading/writing. The
/// caller can do CPU work in parallel (e.g. hash other columns of the
/// matrix), then call `.wait()` to block until the GPU finishes.
///
/// If the handle is dropped without an explicit `wait()`, the destructor
/// blocks anyway as a safety net — guarantees the GPU is done before the
/// underlying memory becomes free for other uses.
pub struct FftRsEncodeHandle<'a> {
    command_buffer: CommandBuffer,
    waited: bool,
    _phantom: std::marker::PhantomData<&'a mut [BinaryElem32]>,
}

impl<'a> FftRsEncodeHandle<'a> {
    /// Block until the GPU command buffer completes.
    pub fn wait(mut self) {
        self.command_buffer.wait_until_completed();
        self.waited = true;
        // Drop runs but skips the wait because of the flag.
    }
}

impl<'a> Drop for FftRsEncodeHandle<'a> {
    fn drop(&mut self) {
        // Safety net: if the user forgot to call wait(), block here so the
        // borrowed parity memory isn't released while the GPU is still
        // writing to it. This handles panic-on-unwind cases too.
        if !self.waited {
            self.command_buffer.wait_until_completed();
        }
    }
}

/// Persistent Metal state: device, queue, and compiled pipelines.
pub struct MetalContext {
    device: Device,
    queue: CommandQueue,
    pipeline_inner_product_8: ComputePipelineState,
    pipeline_inner_product_32: ComputePipelineState,
    pipeline_inner_product_xor: ComputePipelineState,
    pipeline_inner_product_conway_8: ComputePipelineState,
    pipeline_fft_butterfly_level_multi: ComputePipelineState,
    pipeline_fft_butterfly_level_multi_bf8: ComputePipelineState,
    pipeline_fft_pis_scale_multi: ComputePipelineState,
    pipeline_fft_gather: ComputePipelineState,
    pipeline_fft_gather_msg: ComputePipelineState,
    pipeline_fft_scatter: ComputePipelineState,
    pipeline_iso_apply: ComputePipelineState,
    pipeline_raa_repeat: ComputePipelineState,
    pipeline_raa_permute: ComputePipelineState,
    pipeline_raa_prefix_xor_block_phase1: ComputePipelineState,
    pipeline_raa_prefix_xor_block_phase2: ComputePipelineState,
    pipeline_raa_prefix_xor_block_phase3: ComputePipelineState,
    pipeline_expander_ip_32_offset: ComputePipelineState,
    // Merkle-leaf hash kernels, one per hash family.
    pipeline_hash_sha256: ComputePipelineState,
    pipeline_hash_blake2s: ComputePipelineState,
    pipeline_hash_blake2b: ComputePipelineState,
    pipeline_hash_blake3: ComputePipelineState,
    pipeline_hash_keccak256: ComputePipelineState,
    /// Persistent scratch buffers for the hash kernels. Mutex-gated
    /// because worker threads may call `hash_columns_gpu` in parallel
    /// with CPU work; contention is minimal because within one
    /// pipelined bench there's at most one GPU hash in flight at a time.
    hash_scratch: Mutex<HashScratch>,
}

/// Which merkle leaf-hash kernel to dispatch in `hash_columns_gpu*`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuHashKind {
    Sha256,
    Blake2s,
    Blake2b,
    Blake3,
    Keccak256,
}

static METAL_CONTEXT: OnceLock<MetalContext> = OnceLock::new();

impl MetalContext {
    /// Get or initialize the global MetalContext singleton. First call
    /// compiles the shader libraries, creates all pipelines, and runs a
    /// one-time warmup dispatch through every hash kernel so the first
    /// real bench call doesn't pay driver-first-dispatch overhead.
    pub fn get() -> &'static MetalContext {
        let ctx = METAL_CONTEXT.get_or_init(|| {
            let device = Device::system_default().expect("No Metal device found");
            let queue = device.new_command_queue();

            let library = device
                .new_library_with_source(shader::EXPANDER_INNER_PRODUCT_MSL, &CompileOptions::new())
                .expect("Failed to compile Metal shader");

            let make_pipeline = |name: &str| {
                let kernel = library
                    .get_function(name, None)
                    .unwrap_or_else(|_| panic!("{} kernel not found", name));
                device
                    .new_compute_pipeline_state_with_function(&kernel)
                    .unwrap_or_else(|_| panic!("Failed to create {} pipeline", name))
            };

            let pipeline_inner_product_8 = make_pipeline("expander_inner_product_8");
            let pipeline_inner_product_32 = make_pipeline("expander_inner_product_32");
            let pipeline_inner_product_xor = make_pipeline("expander_inner_product_xor");
            let pipeline_inner_product_conway_8 = make_pipeline("expander_inner_product_conway_8");
            let pipeline_fft_butterfly_level_multi = make_pipeline("fft_butterfly_level_multi");
            let pipeline_fft_butterfly_level_multi_bf8 =
                make_pipeline("fft_butterfly_level_multi_bf8");
            let pipeline_fft_pis_scale_multi = make_pipeline("fft_pis_scale_multi");
            let pipeline_fft_gather = make_pipeline("fft_gather");
            let pipeline_fft_gather_msg = make_pipeline("fft_gather_msg");
            let pipeline_fft_scatter = make_pipeline("fft_scatter");
            let pipeline_iso_apply = make_pipeline("iso_apply");
            let pipeline_raa_repeat = make_pipeline("raa_repeat");
            let pipeline_raa_permute = make_pipeline("raa_permute");
            let pipeline_raa_prefix_xor_block_phase1 = make_pipeline("raa_prefix_xor_block_phase1");
            let pipeline_raa_prefix_xor_block_phase2 = make_pipeline("raa_prefix_xor_block_phase2");
            let pipeline_raa_prefix_xor_block_phase3 = make_pipeline("raa_prefix_xor_block_phase3");
            let pipeline_expander_ip_32_offset = make_pipeline("expander_inner_product_32_offset");

            // Compile hash kernels from their own source (separate library so
            // a compile error in one hash family doesn't break the expander
            // pipeline).
            let hash_library = device
                .new_library_with_source(shader::HASH_KERNELS_MSL, &CompileOptions::new())
                .expect("Failed to compile hash kernels Metal shader");
            let make_hash_pipeline = |name: &str| {
                let kernel = hash_library
                    .get_function(name, None)
                    .unwrap_or_else(|_| panic!("{} kernel not found", name));
                device
                    .new_compute_pipeline_state_with_function(&kernel)
                    .unwrap_or_else(|_| panic!("Failed to create {} pipeline", name))
            };
            let pipeline_hash_sha256 = make_hash_pipeline("hash_leaves_sha256");
            let pipeline_hash_blake2s = make_hash_pipeline("hash_leaves_blake2s");
            let pipeline_hash_blake2b = make_hash_pipeline("hash_leaves_blake2b");
            let pipeline_hash_blake3 = make_hash_pipeline("hash_leaves_blake3");
            let pipeline_hash_keccak256 = make_hash_pipeline("hash_leaves_keccak256");

            MetalContext {
                device,
                queue,
                pipeline_inner_product_8,
                pipeline_inner_product_32,
                pipeline_inner_product_xor,
                pipeline_inner_product_conway_8,
                pipeline_fft_butterfly_level_multi,
                pipeline_fft_butterfly_level_multi_bf8,
                pipeline_fft_pis_scale_multi,
                pipeline_fft_gather,
                pipeline_fft_gather_msg,
                pipeline_fft_scatter,
                pipeline_iso_apply,
                pipeline_raa_repeat,
                pipeline_raa_permute,
                pipeline_raa_prefix_xor_block_phase1,
                pipeline_raa_prefix_xor_block_phase2,
                pipeline_raa_prefix_xor_block_phase3,
                pipeline_expander_ip_32_offset,
                pipeline_hash_sha256,
                pipeline_hash_blake2s,
                pipeline_hash_blake2b,
                pipeline_hash_blake3,
                pipeline_hash_keccak256,
                hash_scratch: Mutex::new(HashScratch::new()),
            }
        });
        // Warm up every pipeline on first get() so the first real bench
        // call doesn't pay driver-first-dispatch overhead. Costs ~5-30 ms
        // on typical hardware; amortised across the whole suite.
        //
        // We call `warmup()` OUTSIDE the OnceLock closure — that way
        // construction finishes before we dispatch, avoiding re-entrance
        // on anything that calls `MetalContext::get()` from inside init.
        static WARMED: OnceLock<()> = OnceLock::new();
        WARMED.get_or_init(|| {
            ctx.warmup();
        });
        ctx
    }

    /// Run a minimal dispatch of every compute pipeline so the first
    /// real bench call doesn't pay first-dispatch overhead. Called
    /// automatically from `MetalContext::get()` on first initialization.
    ///
    /// Warms up the five hash kernels explicitly. The expander / RS FFT
    /// pipelines are exercised indirectly by the first bench that uses
    /// them; if you see first-bench-is-slow regressions there, extend
    /// this to dispatch tiny dummy inputs through those too.
    pub fn warmup(&self) {
        // Hash kernels: dispatch one-column, 32-byte tiny calls to each
        // kernel. Uses the real hash_columns_gpu path so the scratch
        // allocation, params-buffer write, and command-buffer submission
        // all get exercised at least once.
        let dummy = [0u8; 32];
        let kinds = [
            GpuHashKind::Sha256,
            GpuHashKind::Blake2s,
            GpuHashKind::Blake2b,
            GpuHashKind::Blake3,
            GpuHashKind::Keccak256,
        ];
        for k in kinds {
            // `hash_columns_gpu` handles its own lock + buffer setup.
            let _ = self.hash_columns_gpu(k, dummy.as_ptr(), 1, 32);
        }
    }

    /// Dispatch a GPU hash over `num_cols` columns of `col_byte_len` bytes
    /// each, starting at the raw pointer `base`. Returns a flat
    /// `Vec<u8>` of `num_cols * 32` bytes — digest `i` at offset `i*32`.
    ///
    /// Matches the CPU `MerkleTree::<H>::hash_columns` API byte-for-byte,
    /// so you can use either path interchangeably when building a merkle
    /// tree via `build_odd_from_hashes`.
    ///
    /// # Safety
    /// Caller must ensure `base` points to at least `num_cols * col_byte_len`
    /// readable bytes and that this range outlives the command-buffer
    /// execution (we block on completion before returning, so this is
    /// satisfied as long as `base` is valid at call time).
    pub fn hash_columns_gpu(
        &self,
        kind: GpuHashKind,
        base: *const u8,
        num_cols: usize,
        col_byte_len: usize,
    ) -> Vec<u8> {
        use metal::{MTLResourceOptions, MTLSize};

        // Pick the right pipeline.
        let pipeline = match kind {
            GpuHashKind::Sha256 => &self.pipeline_hash_sha256,
            GpuHashKind::Blake2s => &self.pipeline_hash_blake2s,
            GpuHashKind::Blake2b => &self.pipeline_hash_blake2b,
            GpuHashKind::Blake3 => &self.pipeline_hash_blake3,
            GpuHashKind::Keccak256 => &self.pipeline_hash_keccak256,
        };

        let in_bytes = num_cols
            .checked_mul(col_byte_len)
            .expect("num_cols*col_byte_len overflow");
        let out_bytes = num_cols * 32;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HashParams {
            num_cols: u32,
            col_byte_len: u32,
        }
        let params = HashParams {
            num_cols: u32::try_from(num_cols).expect("num_cols > u32::MAX"),
            col_byte_len: u32::try_from(col_byte_len).expect("col_byte_len > u32::MAX"),
        };

        // Cold path: fresh buffers each call. Used when
        // BOLT_DISABLE_HASH_SCRATCH=1 is set. Early-returns so the hot
        // path below stays free of conditional branching.
        if hash_scratch_disabled() {
            return self.hash_columns_gpu_cold(
                pipeline,
                base,
                num_cols,
                col_byte_len,
                in_bytes,
                out_bytes,
                params,
            );
        }

        // Hot path (default): reuse cached output+params buffers. The
        // MutexGuard is held across the whole dispatch+wait so the
        // borrows of `out_buf` / `params_buf` stay valid.
        let mut scratch_guard = self.hash_scratch.lock().expect("hash scratch poisoned");
        if scratch_guard.out_buf.is_none() || scratch_guard.out_cap < out_bytes {
            scratch_guard.out_buf = Some(
                self.device
                    .new_buffer(out_bytes as u64, MTLResourceOptions::StorageModeShared),
            );
            scratch_guard.out_cap = out_bytes;
        }
        if scratch_guard.params_buf.is_none() {
            scratch_guard.params_buf = Some(self.device.new_buffer(
                std::mem::size_of::<HashParams>() as u64,
                MTLResourceOptions::StorageModeShared,
            ));
        }
        // Write params in place.
        unsafe {
            let pbuf = scratch_guard.params_buf.as_ref().unwrap();
            std::ptr::copy_nonoverlapping(
                &params as *const _ as *const u8,
                pbuf.contents() as *mut u8,
                std::mem::size_of::<HashParams>(),
            );
        }
        let out_buf = scratch_guard.out_buf.as_ref().unwrap();
        let params_buf = scratch_guard.params_buf.as_ref().unwrap();

        // Input: still no-copy since the caller supplies the pointer.
        let in_buf = self.device.new_buffer_with_bytes_no_copy(
            base as *const std::ffi::c_void,
            in_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        // Dispatch.
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&in_buf), 0);
        encoder.set_buffer(1, Some(out_buf), 0);
        encoder.set_buffer(2, Some(params_buf), 0);

        // Use the pipeline's `threadExecutionWidth` as the threadgroup size
        // where possible — it's the SIMD width the scheduler is happiest
        // with. Fall back to `max_total_threads_per_threadgroup` clamped
        // to 256 if the execution width is unreasonably small.
        let exec_width = pipeline.thread_execution_width();
        let max_threads = pipeline.max_total_threads_per_threadgroup();
        let threads_per_threadgroup = if exec_width >= 32 {
            // Pick the largest multiple of `exec_width` that fits within
            // the pipeline's thread limit, capped at 256 to avoid
            // oversubscribing on tiny SIMD GPUs.
            let t = (max_threads / exec_width) * exec_width;
            t.min(256)
        } else {
            max_threads.min(256)
        } as u64;
        let num_threadgroups =
            (num_cols as u64 + threads_per_threadgroup - 1) / threads_per_threadgroup;
        encoder.dispatch_thread_groups(
            MTLSize::new(num_threadgroups, 1, 1),
            MTLSize::new(threads_per_threadgroup, 1, 1),
        );
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        // Copy digests out of the shared buffer.
        let mut out = vec![0u8; out_bytes];
        unsafe {
            std::ptr::copy_nonoverlapping(
                out_buf.contents() as *const u8,
                out.as_mut_ptr(),
                out_bytes,
            );
        }
        out
    }

    /// Cold-path fallback for `hash_columns_gpu` when
    /// `BOLT_DISABLE_HASH_SCRATCH=1` is set. Allocates fresh Metal
    /// buffers for output and params on every call so we can measure
    /// the pay-every-call cost (useful for diagnosing how much of the
    /// hot-path speed comes from buffer reuse vs raw kernel compute).
    #[allow(clippy::too_many_arguments)]
    fn hash_columns_gpu_cold(
        &self,
        pipeline: &ComputePipelineState,
        base: *const u8,
        num_cols: usize,
        col_byte_len: usize,
        in_bytes: usize,
        out_bytes: usize,
        params: impl Copy,
    ) -> Vec<u8> {
        use metal::{MTLResourceOptions, MTLSize};

        let params_sz = std::mem::size_of_val(&params);
        let params_buf = self
            .device
            .new_buffer(params_sz as u64, MTLResourceOptions::StorageModeShared);
        unsafe {
            std::ptr::copy_nonoverlapping(
                &params as *const _ as *const u8,
                params_buf.contents() as *mut u8,
                params_sz,
            );
        }
        let out_buf = self
            .device
            .new_buffer(out_bytes as u64, MTLResourceOptions::StorageModeShared);
        let in_buf = self.device.new_buffer_with_bytes_no_copy(
            base as *const std::ffi::c_void,
            in_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&in_buf), 0);
        encoder.set_buffer(1, Some(&out_buf), 0);
        encoder.set_buffer(2, Some(&params_buf), 0);

        let exec_width = pipeline.thread_execution_width();
        let max_threads = pipeline.max_total_threads_per_threadgroup();
        let threads_per_threadgroup = if exec_width >= 32 {
            let t = (max_threads / exec_width) * exec_width;
            t.min(256)
        } else {
            max_threads.min(256)
        } as u64;
        let num_threadgroups =
            (num_cols as u64 + threads_per_threadgroup - 1) / threads_per_threadgroup;
        encoder.dispatch_thread_groups(
            MTLSize::new(num_threadgroups, 1, 1),
            MTLSize::new(threads_per_threadgroup, 1, 1),
        );
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let mut out = vec![0u8; out_bytes];
        unsafe {
            std::ptr::copy_nonoverlapping(
                out_buf.contents() as *const u8,
                out.as_mut_ptr(),
                out_bytes,
            );
        }
        let _ = col_byte_len;
        out
    }

    /// Pre-allocate reusable Metal buffers for 8-bit encode dispatch.
    pub fn prepare_workspace_8(
        &self,
        csr: &CsrConstraints8,
        nibble_lut: &[[u64; 16]; 256],
        n_rows: u32,
        num_constraints: usize,
        constraints_per_group: u32,
    ) -> MetalWorkspace8 {
        let n_rows_usize = n_rows as usize;
        let parity_bytes = num_constraints * n_rows_usize * std::mem::size_of::<BinaryElem32>();

        let row_offsets_buf = self.device.new_buffer_with_data(
            csr.row_offsets.as_ptr() as *const std::ffi::c_void,
            (csr.row_offsets.len() * std::mem::size_of::<u32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let col_indices_buf = self.device.new_buffer_with_data(
            csr.col_indices.as_ptr() as *const std::ffi::c_void,
            (csr.col_indices.len() * std::mem::size_of::<u32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let coefficients_buf = self.device.new_buffer_with_data(
            csr.coefficients.as_ptr() as *const std::ffi::c_void,
            (csr.coefficients.len() * std::mem::size_of::<u8>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let parity_buf = self
            .device
            .new_buffer(parity_bytes as u64, MTLResourceOptions::StorageModeShared);
        let n_rows_buf = self.device.new_buffer_with_data(
            &n_rows as *const u32 as *const std::ffi::c_void,
            std::mem::size_of::<u32>() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let nibble_lut_buf = self.device.new_buffer_with_data(
            nibble_lut.as_ptr() as *const std::ffi::c_void,
            (256 * 16 * std::mem::size_of::<u64>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let num_constraints_u32 = num_constraints as u32;
        let num_constraints_buf = self.device.new_buffer_with_data(
            &num_constraints_u32 as *const u32 as *const std::ffi::c_void,
            std::mem::size_of::<u32>() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let constraints_per_group_buf = self.device.new_buffer_with_data(
            &constraints_per_group as *const u32 as *const std::ffi::c_void,
            std::mem::size_of::<u32>() as u64,
            MTLResourceOptions::StorageModeShared,
        );

        MetalWorkspace8 {
            row_offsets_buf,
            col_indices_buf,
            coefficients_buf,
            parity_buf,
            n_rows_buf,
            nibble_lut_buf,
            num_constraints_buf,
            constraints_per_group_buf,
            n_rows,
            num_constraints,
        }
    }

    /// Dispatch 8-bit global nibble LUT inner product (multi-constraint) with workspace buffers.
    pub fn dispatch_inner_product_8(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        ws: &MetalWorkspace8,
        msg_len: usize,
        constraints_per_group: u32,
    ) {
        let n_rows = ws.n_rows as usize;
        let byte_stride = n_rows * std::mem::size_of::<BinaryElem32>();
        let data_slice = mat.as_mut_slice();
        let matrix_data_bytes = msg_len * byte_stride;

        let matrix_buf = self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_data_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline_inner_product_8);
        encoder.set_buffer(0, Some(&matrix_buf), 0);
        encoder.set_buffer(1, Some(&ws.parity_buf), 0);
        encoder.set_buffer(2, Some(&ws.row_offsets_buf), 0);
        encoder.set_buffer(3, Some(&ws.col_indices_buf), 0);
        encoder.set_buffer(4, Some(&ws.coefficients_buf), 0);
        encoder.set_buffer(5, Some(&ws.n_rows_buf), 0);
        encoder.set_buffer(6, Some(&ws.nibble_lut_buf), 0);
        encoder.set_buffer(7, Some(&ws.num_constraints_buf), 0);
        encoder.set_buffer(8, Some(&ws.constraints_per_group_buf), 0);

        let threads_per_group = MTLSize::new(n_rows as u64, 1, 1);
        let num_tg = (ws.num_constraints as u64 + constraints_per_group as u64 - 1)
            / constraints_per_group as u64;
        let num_threadgroups = MTLSize::new(num_tg, 1, 1);
        encoder.dispatch_thread_groups(num_threadgroups, threads_per_group);

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let parity_ptr = ws.parity_buf.contents() as *const BinaryElem32;
        let parity_start = msg_len * n_rows;
        let parity_slice =
            &mut data_slice[parity_start..parity_start + ws.num_constraints * n_rows];
        unsafe {
            std::ptr::copy_nonoverlapping(
                parity_ptr,
                parity_slice.as_mut_ptr(),
                ws.num_constraints * n_rows,
            );
        }
    }

    // ── 32-bit CLMUL workspace / dispatch ───────────────────────────────────

    pub fn prepare_workspace_32(
        &self,
        csr: &CsrConstraints32,
        n_rows: u32,
        num_constraints: usize,
        constraints_per_group: u32,
    ) -> MetalWorkspace32 {
        let parity_bytes =
            num_constraints * (n_rows as usize) * std::mem::size_of::<BinaryElem32>();

        let row_offsets_buf = self.device.new_buffer_with_data(
            csr.row_offsets.as_ptr() as *const std::ffi::c_void,
            (csr.row_offsets.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let col_indices_buf = self.device.new_buffer_with_data(
            csr.col_indices.as_ptr() as *const std::ffi::c_void,
            (csr.col_indices.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let coefficients_buf = self.device.new_buffer_with_data(
            csr.coefficients.as_ptr() as *const std::ffi::c_void,
            (csr.coefficients.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let parity_buf = self
            .device
            .new_buffer(parity_bytes as u64, MTLResourceOptions::StorageModeShared);
        let n_rows_buf = self.device.new_buffer_with_data(
            &n_rows as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );
        let num_constraints_u32 = num_constraints as u32;
        let num_constraints_buf = self.device.new_buffer_with_data(
            &num_constraints_u32 as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );
        let constraints_per_group_buf = self.device.new_buffer_with_data(
            &constraints_per_group as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );

        MetalWorkspace32 {
            row_offsets_buf,
            col_indices_buf,
            coefficients_buf,
            parity_buf,
            n_rows_buf,
            num_constraints_buf,
            constraints_per_group_buf,
            n_rows,
            num_constraints,
        }
    }

    pub fn dispatch_inner_product_32(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        ws: &MetalWorkspace32,
        msg_len: usize,
        constraints_per_group: u32,
    ) {
        let n_rows = ws.n_rows as usize;
        let byte_stride = n_rows * std::mem::size_of::<BinaryElem32>();
        let data_slice = mat.as_mut_slice();
        let matrix_data_bytes = msg_len * byte_stride;

        let matrix_buf = self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_data_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline_inner_product_32);
        encoder.set_buffer(0, Some(&matrix_buf), 0);
        encoder.set_buffer(1, Some(&ws.parity_buf), 0);
        encoder.set_buffer(2, Some(&ws.row_offsets_buf), 0);
        encoder.set_buffer(3, Some(&ws.col_indices_buf), 0);
        encoder.set_buffer(4, Some(&ws.coefficients_buf), 0);
        encoder.set_buffer(5, Some(&ws.n_rows_buf), 0);
        encoder.set_buffer(6, Some(&ws.num_constraints_buf), 0);
        encoder.set_buffer(7, Some(&ws.constraints_per_group_buf), 0);

        let threads_per_group = MTLSize::new(n_rows as u64, 1, 1);
        let num_tg = (ws.num_constraints as u64 + constraints_per_group as u64 - 1)
            / constraints_per_group as u64;
        let num_threadgroups = MTLSize::new(num_tg, 1, 1);
        encoder.dispatch_thread_groups(num_threadgroups, threads_per_group);

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let parity_ptr = ws.parity_buf.contents() as *const BinaryElem32;
        let parity_start = msg_len * n_rows;
        let parity_slice =
            &mut data_slice[parity_start..parity_start + ws.num_constraints * n_rows];
        unsafe {
            std::ptr::copy_nonoverlapping(
                parity_ptr,
                parity_slice.as_mut_ptr(),
                ws.num_constraints * n_rows,
            );
        }
    }

    // ── XOR-only workspace / dispatch ───────────────────────────────────────

    pub fn prepare_workspace_xor(
        &self,
        csr: &CsrConstraints32,
        n_rows: u32,
        num_constraints: usize,
        constraints_per_group: u32,
    ) -> MetalWorkspaceXor {
        let parity_bytes =
            num_constraints * (n_rows as usize) * std::mem::size_of::<BinaryElem32>();

        let row_offsets_buf = self.device.new_buffer_with_data(
            csr.row_offsets.as_ptr() as *const std::ffi::c_void,
            (csr.row_offsets.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let col_indices_buf = self.device.new_buffer_with_data(
            csr.col_indices.as_ptr() as *const std::ffi::c_void,
            (csr.col_indices.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let parity_buf = self
            .device
            .new_buffer(parity_bytes as u64, MTLResourceOptions::StorageModeShared);
        let n_rows_buf = self.device.new_buffer_with_data(
            &n_rows as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );
        let num_constraints_u32 = num_constraints as u32;
        let num_constraints_buf = self.device.new_buffer_with_data(
            &num_constraints_u32 as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );
        let constraints_per_group_buf = self.device.new_buffer_with_data(
            &constraints_per_group as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );

        MetalWorkspaceXor {
            row_offsets_buf,
            col_indices_buf,
            parity_buf,
            n_rows_buf,
            num_constraints_buf,
            constraints_per_group_buf,
            n_rows,
            num_constraints,
        }
    }

    pub fn dispatch_inner_product_xor(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        ws: &MetalWorkspaceXor,
        msg_len: usize,
        constraints_per_group: u32,
    ) {
        let n_rows = ws.n_rows as usize;
        let byte_stride = n_rows * std::mem::size_of::<BinaryElem32>();
        let data_slice = mat.as_mut_slice();
        let matrix_data_bytes = msg_len * byte_stride;

        let matrix_buf = self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_data_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline_inner_product_xor);
        encoder.set_buffer(0, Some(&matrix_buf), 0);
        encoder.set_buffer(1, Some(&ws.parity_buf), 0);
        encoder.set_buffer(2, Some(&ws.row_offsets_buf), 0);
        encoder.set_buffer(3, Some(&ws.col_indices_buf), 0);
        encoder.set_buffer(4, Some(&ws.n_rows_buf), 0);
        encoder.set_buffer(5, Some(&ws.num_constraints_buf), 0);
        encoder.set_buffer(6, Some(&ws.constraints_per_group_buf), 0);

        let threads_per_group = MTLSize::new(n_rows as u64, 1, 1);
        let num_tg = (ws.num_constraints as u64 + constraints_per_group as u64 - 1)
            / constraints_per_group as u64;
        let num_threadgroups = MTLSize::new(num_tg, 1, 1);
        encoder.dispatch_thread_groups(num_threadgroups, threads_per_group);

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let parity_ptr = ws.parity_buf.contents() as *const BinaryElem32;
        let parity_start = msg_len * n_rows;
        let parity_slice =
            &mut data_slice[parity_start..parity_start + ws.num_constraints * n_rows];
        unsafe {
            std::ptr::copy_nonoverlapping(
                parity_ptr,
                parity_slice.as_mut_ptr(),
                ws.num_constraints * n_rows,
            );
        }
    }

    // ── Conway 8-bit workspace / dispatch ───────────────────────────────────

    pub fn prepare_workspace_conway_8(
        &self,
        csr: &CsrConstraintsConway8,
        n_rows: u32,
        num_constraints: usize,
        constraints_per_group: u32,
    ) -> MetalWorkspaceConway8 {
        let parity_bytes =
            num_constraints * (n_rows as usize) * std::mem::size_of::<BinaryElem32>();

        let row_offsets_buf = self.device.new_buffer_with_data(
            csr.row_offsets.as_ptr() as *const std::ffi::c_void,
            (csr.row_offsets.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let col_indices_buf = self.device.new_buffer_with_data(
            csr.col_indices.as_ptr() as *const std::ffi::c_void,
            (csr.col_indices.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let coefficients_buf = self.device.new_buffer_with_data(
            csr.coefficients.as_ptr() as *const std::ffi::c_void,
            csr.coefficients.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let parity_buf = self
            .device
            .new_buffer(parity_bytes as u64, MTLResourceOptions::StorageModeShared);
        let n_rows_buf = self.device.new_buffer_with_data(
            &n_rows as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );
        let num_constraints_u32 = num_constraints as u32;
        let num_constraints_buf = self.device.new_buffer_with_data(
            &num_constraints_u32 as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );
        let constraints_per_group_buf = self.device.new_buffer_with_data(
            &constraints_per_group as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );

        MetalWorkspaceConway8 {
            row_offsets_buf,
            col_indices_buf,
            coefficients_buf,
            parity_buf,
            n_rows_buf,
            num_constraints_buf,
            constraints_per_group_buf,
            n_rows,
            num_constraints,
        }
    }

    /// Benchmark: run log_n levels of the GF(2^32) multi-row butterfly on a
    /// given buffer. Returns total dispatch time.
    pub fn time_fft_butterfly_32(
        &self,
        fft_buf: &[u32],
        twiddles: &[u32],
        n: u32,
        n_rows: u32,
        iters: usize,
    ) -> std::time::Duration {
        let data_buf = self.device.new_buffer_with_data(
            fft_buf.as_ptr() as *const std::ffi::c_void,
            (fft_buf.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let tw_buf = self.device.new_buffer_with_data(
            twiddles.as_ptr() as *const std::ffi::c_void,
            (twiddles.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let mku = |v: u32| {
            self.device.new_buffer_with_data(
                &v as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let n_buf = mku(n);
        let nr_buf = mku(n_rows);
        let log_n = n.trailing_zeros() as usize;

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let cb = self.queue.new_command_buffer();
            for level_idx in 0..log_n {
                let lb = mku(level_idx as u32);
                let encoder = cb.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.pipeline_fft_butterfly_level_multi);
                encoder.set_buffer(0, Some(&data_buf), 0);
                encoder.set_buffer(1, Some(&tw_buf), 0);
                encoder.set_buffer(2, Some(&n_buf), 0);
                encoder.set_buffer(3, Some(&lb), 0);
                encoder.set_buffer(4, Some(&nr_buf), 0);
                let total = (n_rows * n / 2) as u64;
                let tg = 256u64.min(total.max(1));
                let num_tg = (total + tg - 1) / tg.max(1);
                encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
                encoder.end_encoding();
            }
            cb.commit();
            cb.wait_until_completed();
        }
        t0.elapsed()
    }

    /// Same as `time_fft_butterfly_32` but for GF(2^8).
    pub fn time_fft_butterfly_8(
        &self,
        fft_buf: &[u8],
        twiddles: &[u8],
        n: u32,
        n_rows: u32,
        iters: usize,
    ) -> std::time::Duration {
        let data_buf = self.device.new_buffer_with_data(
            fft_buf.as_ptr() as *const std::ffi::c_void,
            fft_buf.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let tw_buf = self.device.new_buffer_with_data(
            twiddles.as_ptr() as *const std::ffi::c_void,
            twiddles.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let mku = |v: u32| {
            self.device.new_buffer_with_data(
                &v as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let n_buf = mku(n);
        let nr_buf = mku(n_rows);
        let log_n = n.trailing_zeros() as usize;

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let cb = self.queue.new_command_buffer();
            for level_idx in 0..log_n {
                let lb = mku(level_idx as u32);
                let encoder = cb.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.pipeline_fft_butterfly_level_multi_bf8);
                encoder.set_buffer(0, Some(&data_buf), 0);
                encoder.set_buffer(1, Some(&tw_buf), 0);
                encoder.set_buffer(2, Some(&n_buf), 0);
                encoder.set_buffer(3, Some(&lb), 0);
                encoder.set_buffer(4, Some(&nr_buf), 0);
                let total = (n_rows * n / 2) as u64;
                let tg = 256u64.min(total.max(1));
                let num_tg = (total + tg - 1) / tg.max(1);
                encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
                encoder.end_encoding();
            }
            cb.commit();
            cb.wait_until_completed();
        }
        t0.elapsed()
    }

    /// Run non-systematic RS encode on the GPU for all rows of a col-major matrix.
    ///
    /// Gathers `num_constraints` columns starting at `msg_start` from the matrix
    /// into a row-major FFT buffer, applies pis scaling, runs multi-row FFT,
    /// then scatters back to the matrix at columns [msg_start..msg_start+block_len].
    ///
    /// The matrix must have enough column space (msg_start + block_len columns).
    pub fn fft_rs_encode_matrix(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        twiddles: &[BinaryElem32],
        pis: &[BinaryElem32],
        msg_start: usize,
        num_constraints: usize,
        block_len: usize,
    ) {
        assert!(block_len.is_power_of_two());
        let log_block = block_len.trailing_zeros() as usize;
        let n_rows = mat.num_rows();

        // Per-stage timing is emitted when BOLT_METAL_FFT_TIMING=1 is set.
        // Uses one command buffer per stage so each `wait_until_completed`
        // measures that stage in isolation. Off by default because the
        // extra fences add a few ms of overhead — only enable when
        // diagnosing the Metal encode path.
        let time_stages = std::env::var("BOLT_METAL_FFT_TIMING").is_ok();

        // Shared matrix buffer (no-copy from CPU)
        let data_slice = mat.as_mut_slice();
        let matrix_bytes = data_slice.len() * 4;
        let matrix_buf = self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        // GPU FFT working buffer: n_rows × block_len
        let fft_bytes = n_rows * block_len * 4;
        let fft_buf = self
            .device
            .new_buffer(fft_bytes as u64, MTLResourceOptions::StorageModeShared);

        // Twiddles and pis
        let tw_buf = self.device.new_buffer_with_data(
            twiddles.as_ptr() as *const std::ffi::c_void,
            (twiddles.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let pis_buf = self.device.new_buffer_with_data(
            pis.as_ptr() as *const std::ffi::c_void,
            (pis.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let n_rows_u32 = n_rows as u32;
        let block_len_u32 = block_len as u32;
        let num_constraints_u32 = num_constraints as u32;
        let msg_start_u32 = msg_start as u32;

        let make_u32_buf = |v: u32| {
            self.device.new_buffer_with_data(
                &v as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let n_rows_buf = make_u32_buf(n_rows_u32);
        let block_len_buf = make_u32_buf(block_len_u32);
        let num_constraints_buf = make_u32_buf(num_constraints_u32);
        let msg_start_buf = make_u32_buf(msg_start_u32);

        // One command buffer by default, but in timing mode we commit+
        // wait after each stage so we can print per-stage elapsed time.
        // Stage fences add overhead — don't enable for real runs.
        let mut command_buffer = self.queue.new_command_buffer();

        // Stage 1: gather parity columns from matrix → row-major FFT buffer
        let stage_start = std::time::Instant::now();
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_gather);
            encoder.set_buffer(0, Some(&matrix_buf), 0);
            encoder.set_buffer(1, Some(&fft_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&block_len_buf), 0);
            encoder.set_buffer(4, Some(&num_constraints_buf), 0);
            encoder.set_buffer(5, Some(&msg_start_buf), 0);
            let total = (n_rows * block_len) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        if time_stages {
            command_buffer.commit();
            command_buffer.wait_until_completed();
            eprintln!("  [metal fft] 1: gather: {:.2?}", stage_start.elapsed());
            command_buffer = self.queue.new_command_buffer();
        }

        // Stage 2: pis scaling on all rows
        let stage_start = std::time::Instant::now();
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_pis_scale_multi);
            encoder.set_buffer(0, Some(&fft_buf), 0);
            encoder.set_buffer(1, Some(&pis_buf), 0);
            encoder.set_buffer(2, Some(&block_len_buf), 0);
            encoder.set_buffer(3, Some(&num_constraints_buf), 0);
            encoder.set_buffer(4, Some(&n_rows_buf), 0);
            let total = (n_rows * num_constraints) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        if time_stages {
            command_buffer.commit();
            command_buffer.wait_until_completed();
            eprintln!("  [metal fft] 2: pis_scale: {:.2?}", stage_start.elapsed());
            command_buffer = self.queue.new_command_buffer();
        }

        // Stage 3: FFT butterfly levels, all rows in parallel.
        //
        // Uses `set_bytes` for the per-level index rather than
        // allocating a fresh Metal buffer each iteration. The u32 is
        // embedded directly in the command buffer and costs no host-
        // side allocation.
        //
        // Kept as one-encoder-per-level for now because Metal's
        // auto-hazard-tracking between sequential same-encoder
        // dispatches on auto-tracked shared buffers hasn't been
        // verified against the FFT kernel. If a correctness test
        // against the single-encoder batched form passes, this loop
        // can be collapsed into one encoder with explicit memory
        // barriers.
        let total = (n_rows * (block_len / 2)) as u64;
        let tg = 256u64;
        let num_tg = (total + tg - 1) / tg;
        let stage_start = std::time::Instant::now();
        for level_idx in 0..log_block {
            let lvl: u32 = level_idx as u32;
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_butterfly_level_multi);
            encoder.set_buffer(0, Some(&fft_buf), 0);
            encoder.set_buffer(1, Some(&tw_buf), 0);
            encoder.set_buffer(2, Some(&block_len_buf), 0);
            encoder.set_bytes(3, 4, &lvl as *const u32 as *const std::ffi::c_void);
            encoder.set_buffer(4, Some(&n_rows_buf), 0);
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        if time_stages {
            command_buffer.commit();
            command_buffer.wait_until_completed();
            eprintln!(
                "  [metal fft] 3: butterfly ({} levels): {:.2?}",
                log_block,
                stage_start.elapsed()
            );
            command_buffer = self.queue.new_command_buffer();
        }

        // Stage 4: scatter FFT results back to matrix
        let stage_start = std::time::Instant::now();
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_scatter);
            encoder.set_buffer(0, Some(&matrix_buf), 0);
            encoder.set_buffer(1, Some(&fft_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&block_len_buf), 0);
            encoder.set_buffer(4, Some(&msg_start_buf), 0);
            let total = (n_rows * block_len) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        if time_stages {
            command_buffer.commit();
            command_buffer.wait_until_completed();
            eprintln!("  [metal fft] 4: scatter: {:.2?}", stage_start.elapsed());
            return;
        }

        command_buffer.commit();
        command_buffer.wait_until_completed();
        // Matrix buffer is shared memory; no download needed.
    }

    /// Asynchronous variant of `fft_rs_encode_matrix`: kicks off the GPU
    /// command buffer and returns a handle without waiting. The caller can
    /// then do CPU work in parallel (e.g. hash columns that the GPU isn't
    /// touching) and call `.wait()` when done.
    ///
    /// Unlike `fft_rs_encode_matrix`, this takes the **parity slice** —
    /// i.e. only the columns the GPU will read/write, with `msg_start = 0`
    /// implied. The caller is expected to have split the matrix into
    /// (msg cols, parity cols) so the message columns can be hashed on the
    /// CPU concurrently with the GPU FFT.
    ///
    /// Layout: `parity_slice` is a column-major flat slice of length
    /// `n_rows * block_len`, with the first `num_constraints` columns
    /// holding the input message and the rest pre-allocated for parity.
    pub fn fft_rs_encode_matrix_begin<'a>(
        &self,
        parity_slice: &'a mut [BinaryElem32],
        n_rows: usize,
        twiddles: &[BinaryElem32],
        pis: &[BinaryElem32],
        num_constraints: usize,
        block_len: usize,
    ) -> FftRsEncodeHandle<'a> {
        assert!(block_len.is_power_of_two());
        assert_eq!(parity_slice.len(), n_rows * block_len);
        let log_block = block_len.trailing_zeros() as usize;

        let matrix_bytes = parity_slice.len() * 4;
        let matrix_buf = self.device.new_buffer_with_bytes_no_copy(
            parity_slice.as_ptr() as *const std::ffi::c_void,
            matrix_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let fft_bytes = n_rows * block_len * 4;
        let fft_buf = self
            .device
            .new_buffer(fft_bytes as u64, MTLResourceOptions::StorageModeShared);

        let tw_buf = self.device.new_buffer_with_data(
            twiddles.as_ptr() as *const std::ffi::c_void,
            (twiddles.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let pis_buf = self.device.new_buffer_with_data(
            pis.as_ptr() as *const std::ffi::c_void,
            (pis.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let make_u32_buf = |v: u32| {
            self.device.new_buffer_with_data(
                &v as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let n_rows_buf = make_u32_buf(n_rows as u32);
        let block_len_buf = make_u32_buf(block_len as u32);
        let num_constraints_buf = make_u32_buf(num_constraints as u32);
        // msg_start = 0 because parity_slice already starts at the parity region
        let msg_start_buf = make_u32_buf(0u32);

        let command_buffer = self.queue.new_command_buffer();

        // Stage 1: gather
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_gather);
            encoder.set_buffer(0, Some(&matrix_buf), 0);
            encoder.set_buffer(1, Some(&fft_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&block_len_buf), 0);
            encoder.set_buffer(4, Some(&num_constraints_buf), 0);
            encoder.set_buffer(5, Some(&msg_start_buf), 0);
            let total = (n_rows * block_len) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Stage 2: pis scaling
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_pis_scale_multi);
            encoder.set_buffer(0, Some(&fft_buf), 0);
            encoder.set_buffer(1, Some(&pis_buf), 0);
            encoder.set_buffer(2, Some(&block_len_buf), 0);
            encoder.set_buffer(3, Some(&num_constraints_buf), 0);
            encoder.set_buffer(4, Some(&n_rows_buf), 0);
            let total = (n_rows * num_constraints) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Stage 3: butterfly levels
        for level_idx in 0..log_block {
            let level_buf = make_u32_buf(level_idx as u32);
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_butterfly_level_multi);
            encoder.set_buffer(0, Some(&fft_buf), 0);
            encoder.set_buffer(1, Some(&tw_buf), 0);
            encoder.set_buffer(2, Some(&block_len_buf), 0);
            encoder.set_buffer(3, Some(&level_buf), 0);
            encoder.set_buffer(4, Some(&n_rows_buf), 0);
            let total = (n_rows * (block_len / 2)) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Stage 4: scatter
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_scatter);
            encoder.set_buffer(0, Some(&matrix_buf), 0);
            encoder.set_buffer(1, Some(&fft_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&block_len_buf), 0);
            encoder.set_buffer(4, Some(&msg_start_buf), 0);
            let total = (n_rows * block_len) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        command_buffer.commit();

        FftRsEncodeHandle {
            command_buffer: command_buffer.to_owned(),
            waited: false,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Interleaved RS on GPU: gathers message columns, runs FFT, scatters back.
    /// Unlike `fft_rs_encode_matrix` which works on parity columns after the
    /// expander, this variant operates on the message columns themselves
    /// (msg_start = 0, num_constraints = msg_len).
    pub fn fft_interleaved_rs_matrix(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        twiddles: &[BinaryElem32],
        pis: &[BinaryElem32],
        msg_len: usize,
        block_len: usize,
    ) {
        assert!(block_len.is_power_of_two());
        let log_block = block_len.trailing_zeros() as usize;
        let n_rows = mat.num_rows();

        let data_slice = mat.as_mut_slice();
        let matrix_bytes = data_slice.len() * 4;
        let matrix_buf = self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let fft_bytes = n_rows * block_len * 4;
        let fft_buf = self
            .device
            .new_buffer(fft_bytes as u64, MTLResourceOptions::StorageModeShared);

        let tw_buf = self.device.new_buffer_with_data(
            twiddles.as_ptr() as *const std::ffi::c_void,
            (twiddles.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let pis_buf = self.device.new_buffer_with_data(
            pis.as_ptr() as *const std::ffi::c_void,
            (pis.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let make_u32_buf = |v: u32| {
            self.device.new_buffer_with_data(
                &v as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let n_rows_buf = make_u32_buf(n_rows as u32);
        let block_len_buf = make_u32_buf(block_len as u32);
        let msg_len_buf = make_u32_buf(msg_len as u32);
        let msg_start_buf = make_u32_buf(0u32);

        let command_buffer = self.queue.new_command_buffer();

        // Gather message columns
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_gather_msg);
            encoder.set_buffer(0, Some(&matrix_buf), 0);
            encoder.set_buffer(1, Some(&fft_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&block_len_buf), 0);
            encoder.set_buffer(4, Some(&msg_len_buf), 0);
            let total = (n_rows * block_len) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // pis scaling
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_pis_scale_multi);
            encoder.set_buffer(0, Some(&fft_buf), 0);
            encoder.set_buffer(1, Some(&pis_buf), 0);
            encoder.set_buffer(2, Some(&block_len_buf), 0);
            encoder.set_buffer(3, Some(&msg_len_buf), 0);
            encoder.set_buffer(4, Some(&n_rows_buf), 0);
            let total = (n_rows * msg_len) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // FFT butterfly levels
        for level_idx in 0..log_block {
            let level_buf = make_u32_buf(level_idx as u32);
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_butterfly_level_multi);
            encoder.set_buffer(0, Some(&fft_buf), 0);
            encoder.set_buffer(1, Some(&tw_buf), 0);
            encoder.set_buffer(2, Some(&block_len_buf), 0);
            encoder.set_buffer(3, Some(&level_buf), 0);
            encoder.set_buffer(4, Some(&n_rows_buf), 0);
            let total = (n_rows * (block_len / 2)) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Scatter back
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_fft_scatter);
            encoder.set_buffer(0, Some(&matrix_buf), 0);
            encoder.set_buffer(1, Some(&fft_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&block_len_buf), 0);
            encoder.set_buffer(4, Some(&msg_start_buf), 0);
            let total = (n_rows * block_len) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        command_buffer.commit();
        command_buffer.wait_until_completed();
    }

    /// Full RAA encode on GPU: repeat → permute(pi1) → prefix_xor →
    /// permute(pi2) → prefix_xor. Operates in-place on the matrix.
    /// pi1, pi2 are permutations of length ncols = msg_len * q.
    pub fn raa_encode(
        &self,
        mat: &mut ColMajorMatrix<BinaryElem32>,
        msg_len: usize,
        q: usize,
        pi1: &[u32],
        pi2: &[u32],
    ) {
        let n_rows = mat.num_rows();
        let ncols = msg_len * q;
        assert_eq!(pi1.len(), ncols);
        assert_eq!(pi2.len(), ncols);

        // Block size for the prefix-XOR block-scan. 1024 is a sweet spot:
        // large enough that phase-2 (sequential scan of n_blocks block sums)
        // is small, but small enough that phase-1 has many threadgroups for
        // good GPU saturation.
        const BLOCK_SIZE: usize = 1024;
        let n_blocks = ncols.div_ceil(BLOCK_SIZE);

        let data_slice = mat.as_mut_slice();
        let matrix_bytes = data_slice.len() * 4;
        let mat_buf = self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );
        // Scratch buffer for out-of-place permutation.
        let temp_buf = self
            .device
            .new_buffer(matrix_bytes as u64, MTLResourceOptions::StorageModeShared);
        // Block carries for the prefix-XOR block-scan: one u32 per (row, block).
        let block_carries_bytes = (n_rows * n_blocks * 4) as u64;
        let block_carries_buf = self
            .device
            .new_buffer(block_carries_bytes, MTLResourceOptions::StorageModeShared);

        let pi1_buf = self.device.new_buffer_with_data(
            pi1.as_ptr() as *const std::ffi::c_void,
            (ncols * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let pi2_buf = self.device.new_buffer_with_data(
            pi2.as_ptr() as *const std::ffi::c_void,
            (ncols * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let make_u32_buf = |v: u32| {
            self.device.new_buffer_with_data(
                &v as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let n_rows_buf = make_u32_buf(n_rows as u32);
        let msg_len_buf = make_u32_buf(msg_len as u32);
        let q_buf = make_u32_buf(q as u32);
        let ncols_buf = make_u32_buf(ncols as u32);
        let block_size_buf = make_u32_buf(BLOCK_SIZE as u32);
        let n_blocks_buf = make_u32_buf(n_blocks as u32);

        // All 5 stages in one command buffer — single commit + wait, no
        // CPU/GPU sync points in the middle. The prefix-XOR stages use a
        // proper 3-phase block scan (phase1: per-block sequential scan,
        // phase2: scan block sums, phase3: apply carries) which saturates
        // the whole GPU instead of running on a single core.
        let command_buffer = self.queue.new_command_buffer();

        // Stage 1: repeat
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_repeat);
            encoder.set_buffer(0, Some(&mat_buf), 0);
            encoder.set_buffer(1, Some(&n_rows_buf), 0);
            encoder.set_buffer(2, Some(&msg_len_buf), 0);
            encoder.set_buffer(3, Some(&q_buf), 0);
            let total = (msg_len * (q - 1) * n_rows) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Stage 2: permute pi1 (mat → temp)
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_permute);
            encoder.set_buffer(0, Some(&mat_buf), 0);
            encoder.set_buffer(1, Some(&temp_buf), 0);
            encoder.set_buffer(2, Some(&pi1_buf), 0);
            encoder.set_buffer(3, Some(&n_rows_buf), 0);
            encoder.set_buffer(4, Some(&ncols_buf), 0);
            let total = (ncols * n_rows) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Stage 3: 3-phase block-scan prefix XOR on temp
        // Phase 1: per-(row, block) sequential scan, save block carries.
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_prefix_xor_block_phase1);
            encoder.set_buffer(0, Some(&temp_buf), 0);
            encoder.set_buffer(1, Some(&block_carries_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&ncols_buf), 0);
            encoder.set_buffer(4, Some(&block_size_buf), 0);
            let total = (n_rows * n_blocks) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        // Phase 2: scan block carries per row.
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_prefix_xor_block_phase2);
            encoder.set_buffer(0, Some(&block_carries_buf), 0);
            encoder.set_buffer(1, Some(&n_rows_buf), 0);
            encoder.set_buffer(2, Some(&n_blocks_buf), 0);
            let tg = 256u64.min(n_rows as u64);
            let num_tg = (n_rows as u64 + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        // Phase 3: apply (block-1) carry to every element.
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_prefix_xor_block_phase3);
            encoder.set_buffer(0, Some(&temp_buf), 0);
            encoder.set_buffer(1, Some(&block_carries_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&ncols_buf), 0);
            encoder.set_buffer(4, Some(&block_size_buf), 0);
            let total = (n_rows * ncols) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Stage 4: permute pi2 (temp → mat)
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_permute);
            encoder.set_buffer(0, Some(&temp_buf), 0);
            encoder.set_buffer(1, Some(&mat_buf), 0);
            encoder.set_buffer(2, Some(&pi2_buf), 0);
            encoder.set_buffer(3, Some(&n_rows_buf), 0);
            encoder.set_buffer(4, Some(&ncols_buf), 0);
            let total = (ncols * n_rows) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        // Stage 5: 3-phase block-scan prefix XOR on mat
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_prefix_xor_block_phase1);
            encoder.set_buffer(0, Some(&mat_buf), 0);
            encoder.set_buffer(1, Some(&block_carries_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&ncols_buf), 0);
            encoder.set_buffer(4, Some(&block_size_buf), 0);
            let total = (n_rows * n_blocks) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_prefix_xor_block_phase2);
            encoder.set_buffer(0, Some(&block_carries_buf), 0);
            encoder.set_buffer(1, Some(&n_rows_buf), 0);
            encoder.set_buffer(2, Some(&n_blocks_buf), 0);
            let tg = 256u64.min(n_rows as u64);
            let num_tg = (n_rows as u64 + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }
        {
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.pipeline_raa_prefix_xor_block_phase3);
            encoder.set_buffer(0, Some(&mat_buf), 0);
            encoder.set_buffer(1, Some(&block_carries_buf), 0);
            encoder.set_buffer(2, Some(&n_rows_buf), 0);
            encoder.set_buffer(3, Some(&ncols_buf), 0);
            encoder.set_buffer(4, Some(&block_size_buf), 0);
            let total = (n_rows * ncols) as u64;
            let tg = 256u64;
            let num_tg = (total + tg - 1) / tg;
            encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
            encoder.end_encoding();
        }

        command_buffer.commit();
        command_buffer.wait_until_completed();
    }

    /// Dispatch a 32-bit offset expander encode on the GPU. Used for Brakedown levels.
    pub fn dispatch_expander_32_offset(
        &self,
        mat_buf: &Buffer,
        csr: &CsrConstraints32,
        n_rows: u32,
        src_base: u32,
        dst_base: u32,
        constraints_per_group: u32,
    ) {
        let num_constraints = (csr.row_offsets.len() - 1) as u32;

        let row_offsets_buf = self.device.new_buffer_with_data(
            csr.row_offsets.as_ptr() as *const std::ffi::c_void,
            (csr.row_offsets.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let col_indices_buf = self.device.new_buffer_with_data(
            csr.col_indices.as_ptr() as *const std::ffi::c_void,
            (csr.col_indices.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let coefficients_buf = self.device.new_buffer_with_data(
            csr.coefficients.as_ptr() as *const std::ffi::c_void,
            (csr.coefficients.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let make_u32_buf = |v: u32| {
            self.device.new_buffer_with_data(
                &v as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let n_rows_buf = make_u32_buf(n_rows);
        let num_constraints_buf = make_u32_buf(num_constraints);
        let cpg_buf = make_u32_buf(constraints_per_group);
        let src_base_buf = make_u32_buf(src_base);
        let dst_base_buf = make_u32_buf(dst_base);

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.pipeline_expander_ip_32_offset);
        encoder.set_buffer(0, Some(mat_buf), 0);
        encoder.set_buffer(1, Some(&row_offsets_buf), 0);
        encoder.set_buffer(2, Some(&col_indices_buf), 0);
        encoder.set_buffer(3, Some(&coefficients_buf), 0);
        encoder.set_buffer(4, Some(&n_rows_buf), 0);
        encoder.set_buffer(5, Some(&num_constraints_buf), 0);
        encoder.set_buffer(6, Some(&cpg_buf), 0);
        encoder.set_buffer(7, Some(&src_base_buf), 0);
        encoder.set_buffer(8, Some(&dst_base_buf), 0);

        let threads_per_group = MTLSize::new(n_rows as u64, 1, 1);
        let num_tg = (num_constraints as u64 + constraints_per_group as u64 - 1)
            / constraints_per_group as u64;
        encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), threads_per_group);
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
    }

    /// Wrap a shared-memory ColMajorMatrix<BinaryElem32> as a Metal buffer (no copy).
    pub fn matrix_as_shared_buffer(&self, mat: &mut ColMajorMatrix<BinaryElem32>) -> Buffer {
        let data_slice = mat.as_mut_slice();
        let matrix_bytes = data_slice.len() * 4;
        self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        )
    }

    /// Apply a GF(2)-linear u32 isomorphism to a shared-memory slice on the GPU.
    /// `tables` is the 4×256 u32 byte-LUT from a Gf2MatLut.
    pub fn iso_apply_slice(&self, data: &mut [u32], tables: &[[u32; 256]; 4]) {
        let len = data.len();
        let data_buf = self.device.new_buffer_with_bytes_no_copy(
            data.as_ptr() as *const std::ffi::c_void,
            (len * 4) as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );
        // Flatten tables to u32 array of length 1024
        let flat: &[u32; 1024] = unsafe { &*(tables.as_ptr() as *const [u32; 1024]) };
        let tables_buf = self.device.new_buffer_with_data(
            flat.as_ptr() as *const std::ffi::c_void,
            (1024 * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let len_u32 = len as u32;
        let len_buf = self.device.new_buffer_with_data(
            &len_u32 as *const u32 as *const std::ffi::c_void,
            4,
            MTLResourceOptions::StorageModeShared,
        );

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.pipeline_iso_apply);
        encoder.set_buffer(0, Some(&data_buf), 0);
        encoder.set_buffer(1, Some(&tables_buf), 0);
        encoder.set_buffer(2, Some(&len_buf), 0);

        let tg = 256u64;
        let num_tg = (len as u64 + tg - 1) / tg;
        encoder.dispatch_thread_groups(MTLSize::new(num_tg, 1, 1), MTLSize::new(tg, 1, 1));
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
    }

    pub fn dispatch_inner_product_conway_8(
        &self,
        mat: &mut ColMajorMatrix<crate::extension_fields::Gf2p32Direct>,
        ws: &MetalWorkspaceConway8,
        msg_len: usize,
        constraints_per_group: u32,
    ) {
        let n_rows = ws.n_rows as usize;
        let byte_stride = n_rows * std::mem::size_of::<crate::extension_fields::Gf2p32Direct>();
        let data_slice = mat.as_mut_slice();
        let matrix_data_bytes = msg_len * byte_stride;

        let matrix_buf = self.device.new_buffer_with_bytes_no_copy(
            data_slice.as_ptr() as *const std::ffi::c_void,
            matrix_data_bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline_inner_product_conway_8);
        encoder.set_buffer(0, Some(&matrix_buf), 0);
        encoder.set_buffer(1, Some(&ws.parity_buf), 0);
        encoder.set_buffer(2, Some(&ws.row_offsets_buf), 0);
        encoder.set_buffer(3, Some(&ws.col_indices_buf), 0);
        encoder.set_buffer(4, Some(&ws.coefficients_buf), 0);
        encoder.set_buffer(5, Some(&ws.n_rows_buf), 0);
        encoder.set_buffer(6, Some(&ws.num_constraints_buf), 0);
        encoder.set_buffer(7, Some(&ws.constraints_per_group_buf), 0);

        let threads_per_group = MTLSize::new(n_rows as u64, 1, 1);
        let num_tg = (ws.num_constraints as u64 + constraints_per_group as u64 - 1)
            / constraints_per_group as u64;
        let num_threadgroups = MTLSize::new(num_tg, 1, 1);
        encoder.dispatch_thread_groups(num_threadgroups, threads_per_group);

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let parity_ptr = ws.parity_buf.contents() as *const crate::extension_fields::Gf2p32Direct;
        let parity_start = msg_len * n_rows;
        let parity_slice =
            &mut data_slice[parity_start..parity_start + ws.num_constraints * n_rows];
        unsafe {
            std::ptr::copy_nonoverlapping(
                parity_ptr,
                parity_slice.as_mut_ptr(),
                ws.num_constraints * n_rows,
            );
        }
    }
}

// =====================================================================
// GPU hash cross-check tests (only compile on macOS w/ metal_gpu).
// These are the *primary* validation that the Metal hash kernels
// produce byte-identical output to the CPU MerkleHasher impls — run
// `cargo test --features metal_gpu metal_gpu::tests::gpu_hash` on a
// Mac to verify after any change to the shaders or dispatch code.
// =====================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Blake2bHasher, Blake2sHasher, Blake3Hasher, Keccak256Hasher, MerkleHasher, Sha256Hasher,
    };

    fn random_cols(num_cols: usize, col_byte_len: usize, seed: u64) -> Vec<u8> {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut buf = vec![0u8; num_cols * col_byte_len];
        for b in buf.iter_mut() {
            *b = rng.random();
        }
        buf
    }

    /// Cross-check CPU vs GPU hashes for a given hasher and data shape.
    /// Panics on the first mismatch with a dump of the first 8 bytes of
    /// CPU vs GPU digests so we can eyeball byte-level differences.
    fn cross_check_one(
        kind: GpuHashKind,
        cpu_hash: fn(&[u8]) -> [u8; 32],
        name: &str,
        num_cols: usize,
        col_byte_len: usize,
    ) {
        let ctx = MetalContext::get();
        let data = random_cols(num_cols, col_byte_len, 0xBEEF);
        let gpu = ctx.hash_columns_gpu(kind, data.as_ptr(), num_cols, col_byte_len);
        for i in 0..num_cols {
            let col = &data[i * col_byte_len..(i + 1) * col_byte_len];
            let expected = cpu_hash(col);
            let got = &gpu[i * 32..(i + 1) * 32];
            assert_eq!(
                got,
                &expected[..],
                "{} mismatch col {} (num_cols={}, col_byte_len={})\n  cpu: {:02x?}\n  gpu: {:02x?}",
                name,
                i,
                num_cols,
                col_byte_len,
                &expected,
                got
            );
        }
    }

    const SIZES_EXACT: &[usize] = &[64, 128, 136, 1024];
    const SIZES_AWKWARD: &[usize] = &[1, 7, 63, 65, 127, 129, 135, 137, 1023, 1025];

    // Per-hasher tests so the failure output tells you exactly which
    // kernel is broken.  Tiny (col_byte_len=32) hits only the padding
    // path; exact/awkward/realistic hit the full-block loop.
    macro_rules! per_hasher_tests {
        ($modname:ident, $kind:expr, $hasher:ty, $label:expr) => {
            mod $modname {
                use super::*;
                #[test]
                fn tiny() {
                    cross_check_one($kind, <$hasher>::hash_leaf, $label, 16, 32);
                }
                #[test]
                fn exact_block() {
                    for &len in SIZES_EXACT {
                        cross_check_one($kind, <$hasher>::hash_leaf, $label, 8, len);
                    }
                }
                #[test]
                fn awkward() {
                    for &len in SIZES_AWKWARD {
                        cross_check_one($kind, <$hasher>::hash_leaf, $label, 8, len);
                    }
                }
                #[test]
                fn realistic() {
                    cross_check_one($kind, <$hasher>::hash_leaf, $label, 1024, 512);
                }
            }
        };
    }

    per_hasher_tests!(gpu_hash_sha256, GpuHashKind::Sha256, Sha256Hasher, "sha256");
    per_hasher_tests!(
        gpu_hash_blake2s,
        GpuHashKind::Blake2s,
        Blake2sHasher,
        "blake2s"
    );
    per_hasher_tests!(
        gpu_hash_blake2b,
        GpuHashKind::Blake2b,
        Blake2bHasher,
        "blake2b"
    );
    per_hasher_tests!(gpu_hash_blake3, GpuHashKind::Blake3, Blake3Hasher, "blake3");
    per_hasher_tests!(
        gpu_hash_keccak256,
        GpuHashKind::Keccak256,
        Keccak256Hasher,
        "keccak256"
    );

    // =================================================================
    // End-to-end root-equality: build a merkle tree over the same
    // column data three ways (CPU-only, GPU-hash sync, GPU-hash with
    // simulated msg/parity split) and assert all three roots match.
    //
    // This is the primary validation that the pipelined gpuhash
    // harness produces correct trees — a bug in the thread-spawn or
    // in the msg/parity concatenation order would be invisible to
    // `cross_check_one` which only tests the kernel directly.
    // =================================================================
    fn roots_match_one(kind: GpuHashKind, name: &str, num_cols: usize, col_byte_len: usize) {
        use crate::MerkleTree;
        let ctx = MetalContext::get();
        let data = random_cols(num_cols, col_byte_len, 0xCAFEF00D);

        // Split point for the "pipelined" path: half msg, half parity.
        let msg_cols = num_cols / 2;
        let parity_cols = num_cols - msg_cols;
        let split_byte = msg_cols * col_byte_len;

        macro_rules! build_root {
            ($hasher:ty) => {{
                let cpu_leaves =
                    MerkleTree::<$hasher>::hash_columns(data.as_ptr(), num_cols, col_byte_len);
                MerkleTree::<$hasher>::build_odd_from_hashes(cpu_leaves, num_cols)
                    .root()
                    .expect("root")
                    .root
            }};
        }

        let sync_gpu_leaves = ctx.hash_columns_gpu(kind, data.as_ptr(), num_cols, col_byte_len);
        let split_msg_leaves = ctx.hash_columns_gpu(kind, data.as_ptr(), msg_cols, col_byte_len);
        let split_parity_leaves = ctx.hash_columns_gpu(
            kind,
            unsafe { data.as_ptr().add(split_byte) },
            parity_cols,
            col_byte_len,
        );
        assert_eq!(
            &sync_gpu_leaves[..msg_cols * 32],
            &split_msg_leaves[..],
            "{} msg portion mismatch between full-dispatch and split-dispatch",
            name,
        );
        assert_eq!(
            &sync_gpu_leaves[msg_cols * 32..],
            &split_parity_leaves[..],
            "{} parity portion mismatch between full-dispatch and split-dispatch",
            name,
        );

        macro_rules! check_roots_equal {
            ($hasher:ty) => {{
                let cpu_root = build_root!($hasher);

                let gpu_sync_root =
                    MerkleTree::<$hasher>::build_odd_from_hashes(sync_gpu_leaves.clone(), num_cols)
                        .root()
                        .expect("gpu sync root")
                        .root;

                let mut split_leaves = split_msg_leaves.clone();
                split_leaves.extend_from_slice(&split_parity_leaves);
                let gpu_split_root =
                    MerkleTree::<$hasher>::build_odd_from_hashes(split_leaves, num_cols)
                        .root()
                        .expect("gpu split root")
                        .root;

                assert_eq!(
                    cpu_root, gpu_sync_root,
                    "{}: CPU root != GPU-sync root",
                    name
                );
                assert_eq!(
                    cpu_root, gpu_split_root,
                    "{}: CPU root != GPU-split (pipelined shape) root",
                    name
                );
            }};
        }
        match kind {
            GpuHashKind::Sha256 => check_roots_equal!(Sha256Hasher),
            GpuHashKind::Blake3 => check_roots_equal!(Blake3Hasher),
            GpuHashKind::Blake2s => check_roots_equal!(Blake2sHasher),
            GpuHashKind::Blake2b => check_roots_equal!(Blake2bHasher),
            GpuHashKind::Keccak256 => check_roots_equal!(Keccak256Hasher),
        }
    }

    #[test]
    fn root_equality_cpu_gpu_pipelined_all_hashers() {
        for &(kind, name) in &[
            (GpuHashKind::Sha256, "sha256"),
            (GpuHashKind::Blake3, "blake3"),
            (GpuHashKind::Blake2s, "blake2s"),
            (GpuHashKind::Blake2b, "blake2b"),
            (GpuHashKind::Keccak256, "keccak256"),
        ] {
            // Cover a few realistic sizes including the Bolt-ish
            // (128×4) leaf and an odd col count to exercise the odd-
            // tree-layer path.
            for &(num_cols, col_byte_len) in
                &[(64usize, 32usize), (256, 512), (1023, 512), (4096, 128)]
            {
                roots_match_one(kind, name, num_cols, col_byte_len);
            }
        }
    }
}
