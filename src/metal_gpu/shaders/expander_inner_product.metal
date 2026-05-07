#include <metal_stdlib>
using namespace metal;

/// Modular reduction from 64-bit carry-less product to GF(2^32).
/// Irreducible polynomial: x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1
/// SYNC: CPU mirror is mod_irreducible_32 in src/binary_fields.rs
static inline uint mod_reduce(ulong val) {
    uint hi = (uint)(val >> 32);
    uint lo = (uint)(val & 0xFFFFFFFFUL);

    // tmp = hi ^ (hi >> 17) ^ (hi >> 23) ^ (hi >> 25) ^ (hi >> 28) ^ (hi >> 29)
    uint tmp = hi;
    tmp ^= hi >> 17; // 32 - 15
    tmp ^= hi >> 23; // 32 - 9
    tmp ^= hi >> 25; // 32 - 7
    tmp ^= hi >> 28; // 32 - 4
    tmp ^= hi >> 29; // 32 - 3

    // res = lo ^ tmp ^ (tmp << 15) ^ (tmp << 9) ^ (tmp << 7) ^ (tmp << 4) ^ (tmp << 3)
    uint res = lo;
    res ^= tmp;
    res ^= tmp << 15;
    res ^= tmp << 9;
    res ^= tmp << 7;
    res ^= tmp << 4;
    res ^= tmp << 3;

    return res;
}

/// Carry-less multiply of two 32-bit values producing a 64-bit result.
/// The 32-iteration bit-test loop unrolls into register-resident code
/// that is actually faster on Apple GPUs than indexed nibble LUTs,
/// because indexed thread-private arrays spill to scratch memory.
static inline ulong clmul_32(uint a, uint b) {
    ulong result = 0;
    ulong a_ext = (ulong)a;
    for (uint i = 0; i < 32; i++) {
        if ((b >> i) & 1u) {
            result ^= a_ext << i;
        }
    }
    return result;
}


/// GF(2^8) carry-less multiply + reduction mod x^8 + x^4 + x^3 + x + 1 (0x11B).
/// Input: 8-bit operands a, b. Output: 8-bit product in GF(2^8).
static inline uint gf8_mul(uint a, uint b) {
    uint result = 0;
    uint a_ext = a;
    for (uint i = 0; i < 8; i++) {
        if ((b >> i) & 1u) {
            result ^= a_ext << i;
        }
    }
    // Barrett-like reduction for x^8 + x^4 + x^3 + x + 1
    for (int i = 14; i >= 8; i--) {
        if ((result >> i) & 1u) {
            result ^= 0x11Bu << (i - 8);
        }
    }
    return result & 0xFFu;
}

/// Multi-row GF(2^8) FFT butterfly: analogous to fft_butterfly_level_multi
/// but operating on 8-bit elements in GF(2^8). Data is packed 4-per-u32
/// (byte 0 = row_base element, byte 1 = next element, etc.), but we treat
/// each u8 independently — the fft_buf is conceptually a u8 array.
///
/// For benchmarking: we pass the buffer as u32 pointers with n measured in u32s
/// and process 4 u8 elements per dispatched "butterfly index". Here we do a
/// simpler version: buffer is u8-wide, n counts u8 elements.
kernel void fft_butterfly_level_multi_bf8(
    device uchar*          fft_buf   [[buffer(0)]],
    device const uchar*    twiddles  [[buffer(1)]],
    constant uint32_t&     n         [[buffer(2)]],
    constant uint32_t&     level_idx [[buffer(3)]],
    constant uint32_t&     n_rows    [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint threads_per_row = n / 2;
    uint row = tid / threads_per_row;
    if (row >= n_rows) return;
    uint within_row = tid % threads_per_row;

    uint butterfly_size = n >> level_idx;
    uint half_size = butterfly_size / 2;
    if (half_size == 0) return;

    uint sub_id = within_row / half_size;
    uint i = within_row % half_size;

    uint tw_idx = (1u << level_idx) + sub_id;
    uint lambda = (uint)twiddles[tw_idx - 1];

    uint row_base = row * n;
    uint base = row_base + sub_id * butterfly_size;
    uint u_idx = base + i;
    uint w_idx = base + half_size + i;

    uint u = (uint)fft_buf[u_idx];
    uint w = (uint)fft_buf[w_idx];

    uint prod = gf8_mul(lambda, w);
    uint u_new = u ^ prod;
    uint w_new = w ^ u_new;

    fft_buf[u_idx] = (uchar)u_new;
    fft_buf[w_idx] = (uchar)w_new;
}

/// Multi-row FFT butterfly: one level across all n_rows rows simultaneously.
///
/// Data layout: row-major n_rows × n (row i at fft_buf[i*n..(i+1)*n]).
/// All rows use the same twiddle tree.
///
/// Dispatch: n_rows × n/2 threads. Each thread handles one element pair of one row.
kernel void fft_butterfly_level_multi(
    device uint32_t*       fft_buf   [[buffer(0)]],
    device const uint32_t* twiddles  [[buffer(1)]],
    constant uint32_t&     n         [[buffer(2)]],
    constant uint32_t&     level_idx [[buffer(3)]],
    constant uint32_t&     n_rows    [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint threads_per_row = n / 2;
    uint row = tid / threads_per_row;
    if (row >= n_rows) return;
    uint within_row = tid % threads_per_row;

    uint butterfly_size = n >> level_idx;
    uint half_size = butterfly_size / 2;
    if (half_size == 0) return;

    uint sub_id = within_row / half_size;
    uint i = within_row % half_size;

    uint tw_idx = (1u << level_idx) + sub_id;  // 1-based heap index
    uint lambda = twiddles[tw_idx - 1];

    uint row_base = row * n;
    uint base = row_base + sub_id * butterfly_size;
    uint u_idx = base + i;
    uint w_idx = base + half_size + i;

    uint u = fft_buf[u_idx];
    uint w = fft_buf[w_idx];

    ulong prod = clmul_32(lambda, w);
    uint prod_reduced = mod_reduce(prod);
    uint u_new = u ^ prod_reduced;
    uint w_new = w ^ u_new;

    fft_buf[u_idx] = u_new;
    fft_buf[w_idx] = w_new;
}

/// Multi-row pis scaling: scale first msg_len entries of each row by pis.
kernel void fft_pis_scale_multi(
    device uint32_t*       fft_buf [[buffer(0)]],
    device const uint32_t* pis     [[buffer(1)]],
    constant uint32_t&     n       [[buffer(2)]],
    constant uint32_t&     msg_len [[buffer(3)]],
    constant uint32_t&     n_rows  [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint row = tid / msg_len;
    if (row >= n_rows) return;
    uint col = tid % msg_len;
    uint idx = row * n + col;
    ulong prod = clmul_32(fft_buf[idx], pis[col]);
    fft_buf[idx] = mod_reduce(prod);
}

/// Gather kernel: transpose from col-major matrix to row-major FFT buffer.
/// Each row of the FFT buffer has `block_len` elements:
///   - [0..num_constraints]: parity columns from the matrix
///   - [num_constraints..block_len]: zero
///
/// matrix layout: col-major, total_cols × n_rows
/// fft_buf layout: row-major, n_rows × block_len
kernel void fft_gather(
    device const uint32_t* matrix        [[buffer(0)]],
    device uint32_t*       fft_buf       [[buffer(1)]],
    constant uint32_t&     n_rows        [[buffer(2)]],
    constant uint32_t&     block_len     [[buffer(3)]],
    constant uint32_t&     num_constraints [[buffer(4)]],
    constant uint32_t&     msg_start     [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint row = tid / block_len;
    uint col = tid % block_len;
    if (row >= n_rows) return;

    uint out_idx = row * block_len + col;
    if (col < num_constraints) {
        fft_buf[out_idx] = matrix[(msg_start + col) * n_rows + row];
    } else {
        fft_buf[out_idx] = 0;
    }
}

/// Gather kernel for interleaved RS: transpose message columns (not parity).
/// Reads from columns [0..msg_len], pads rest with zero.
kernel void fft_gather_msg(
    device const uint32_t* matrix        [[buffer(0)]],
    device uint32_t*       fft_buf       [[buffer(1)]],
    constant uint32_t&     n_rows        [[buffer(2)]],
    constant uint32_t&     block_len     [[buffer(3)]],
    constant uint32_t&     msg_len       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint row = tid / block_len;
    uint col = tid % block_len;
    if (row >= n_rows) return;

    uint out_idx = row * block_len + col;
    if (col < msg_len) {
        fft_buf[out_idx] = matrix[col * n_rows + row];
    } else {
        fft_buf[out_idx] = 0;
    }
}

// ── RAA kernels ────────────────────────────────────────────────────────────

/// RAA repeat: for each of msg_len source columns, copy (q-1) more times to
/// positions [msg_len + i*(q-1) .. msg_len + (i+1)*(q-1)]. Matches CPU raa_repeat.
/// Source columns 0..msg_len remain in place.
///
/// Dispatch: one thread per (src_col, rep, row) where rep in 0..(q-1).
kernel void raa_repeat(
    device uint32_t*    data     [[buffer(0)]],
    constant uint32_t&  n_rows   [[buffer(1)]],
    constant uint32_t&  msg_len  [[buffer(2)]],
    constant uint32_t&  q        [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint qm1 = q - 1;
    uint total_per_src = n_rows * qm1;
    uint src_col = tid / total_per_src;
    if (src_col >= msg_len) return;
    uint rem = tid % total_per_src;
    uint rep = rem / n_rows;
    uint row = rem % n_rows;
    uint dst_col = msg_len + src_col * qm1 + rep;
    data[dst_col * n_rows + row] = data[src_col * n_rows + row];
}

/// RAA permute columns (out-of-place): dst[col] = src[perm[col]].
kernel void raa_permute(
    device const uint32_t* src    [[buffer(0)]],
    device uint32_t*       dst    [[buffer(1)]],
    device const uint32_t* perm   [[buffer(2)]],
    constant uint32_t&     n_rows [[buffer(3)]],
    constant uint32_t&     n_cols [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint col = tid / n_rows;
    if (col >= n_cols) return;
    uint row = tid % n_rows;
    uint src_col = perm[col];
    dst[col * n_rows + row] = src[src_col * n_rows + row];
}

/// RAA prefix XOR: col i+1 ^= col i, running left-to-right.
/// Must be sequential across columns but parallel across rows.
/// Dispatch: n_rows threads per column step.
/// Block-scan phase 1: each thread sequentially XOR-scans one (row, block)
/// strip of `block_size` columns, in place. Also writes the last element of
/// each strip to `block_carries[block * n_rows + row]`.
///
/// Dispatch: total threads = n_rows * n_blocks, where n_blocks = ceil(ncols/block_size).
/// Tid layout: tid = block * n_rows + row.
kernel void raa_prefix_xor_block_phase1(
    device uint32_t*       data           [[buffer(0)]],
    device uint32_t*       block_carries  [[buffer(1)]],
    constant uint32_t&     n_rows         [[buffer(2)]],
    constant uint32_t&     ncols          [[buffer(3)]],
    constant uint32_t&     block_size     [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint n_blocks = (ncols + block_size - 1) / block_size;
    uint total = n_rows * n_blocks;
    if (tid >= total) return;
    uint block = tid / n_rows;
    uint row = tid % n_rows;
    uint col_start = block * block_size;
    uint col_end = (block + 1) * block_size;
    if (col_end > ncols) col_end = ncols;

    // Sequential XOR-scan within the block.
    for (uint col = col_start + 1; col < col_end; col++) {
        data[col * n_rows + row] ^= data[(col - 1) * n_rows + row];
    }
    // Save the running XOR (last element of the block) as the block carry.
    block_carries[block * n_rows + row] = data[(col_end - 1) * n_rows + row];
}

/// Block-scan phase 2: scan the block_carries per row in place. After this,
/// `block_carries[block * n_rows + row]` holds the XOR of all blocks 0..=block
/// for the given row.
///
/// Dispatch: n_rows threads (one per row). Each thread sequentially scans
/// n_blocks block sums. n_blocks is small (~33K for raa-metal), so this
/// finishes in microseconds.
kernel void raa_prefix_xor_block_phase2(
    device uint32_t*    block_carries [[buffer(0)]],
    constant uint32_t&  n_rows        [[buffer(1)]],
    constant uint32_t&  n_blocks      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= n_rows) return;
    for (uint block = 1; block < n_blocks; block++) {
        block_carries[block * n_rows + tid] ^= block_carries[(block - 1) * n_rows + tid];
    }
}

/// Block-scan phase 3: apply the (block-1) carry to every element of block.
/// First block (block == 0) is unchanged.
///
/// Dispatch: total threads = n_rows * ncols (one per element).
/// Tid layout: tid = col * n_rows + row.
kernel void raa_prefix_xor_block_phase3(
    device uint32_t*       data           [[buffer(0)]],
    device const uint32_t* block_carries  [[buffer(1)]],
    constant uint32_t&     n_rows         [[buffer(2)]],
    constant uint32_t&     ncols          [[buffer(3)]],
    constant uint32_t&     block_size     [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = n_rows * ncols;
    if (tid >= total) return;
    uint col = tid / n_rows;
    uint row = tid % n_rows;
    uint block = col / block_size;
    if (block == 0) return;  // first block has no carry to apply
    data[col * n_rows + row] ^= block_carries[(block - 1) * n_rows + row];
}

/// Iso application: apply a 4-byte-LUT GF(2)-linear map to each u32 of a slice.
/// Used for the bolt-iso Conway ↔ BinaryElem32 isomorphism.
///
/// Tables is a [[u32; 256]; 4] laid out as a flat u32 array of length 1024:
///   tables[0..256]: lookup for byte 0 (low)
///   tables[256..512]: lookup for byte 1
///   tables[512..768]: lookup for byte 2
///   tables[768..1024]: lookup for byte 3 (high)
kernel void iso_apply(
    device uint32_t*       data   [[buffer(0)]],
    device const uint32_t* tables [[buffer(1)]],
    constant uint32_t&     len    [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= len) return;
    uint v = data[tid];
    uint r = tables[(v & 0xFFu)]
           ^ tables[256u + ((v >> 8) & 0xFFu)]
           ^ tables[512u + ((v >> 16) & 0xFFu)]
           ^ tables[768u + ((v >> 24) & 0xFFu)];
    data[tid] = r;
}

/// Scatter kernel: transpose from row-major FFT buffer back to col-major matrix.
kernel void fft_scatter(
    device uint32_t*       matrix    [[buffer(0)]],
    device const uint32_t* fft_buf   [[buffer(1)]],
    constant uint32_t&     n_rows    [[buffer(2)]],
    constant uint32_t&     block_len [[buffer(3)]],
    constant uint32_t&     msg_start [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint row = tid / block_len;
    uint col = tid % block_len;
    if (row >= n_rows) return;
    matrix[(msg_start + col) * n_rows + row] = fft_buf[row * block_len + col];
}

/// Reduce 16-bit carry-less product mod Conway GF(2^8) irreducible
/// x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
static inline uint mod_conway_8(uint x) {
    // x is up to 16 bits. Reduce the high byte into low byte.
    for (int i = 15; i >= 8; i--) {
        if ((x >> i) & 1u) {
            // x^i = x^(i-8) * x^8 ≡ x^(i-8) * (x^4+x^3+x^2+1)
            x ^= (uint)0x1Du << (i - 8);
            x &= ~((uint)1u << i);
        }
    }
    return x & 0xFFu;
}

/// Multi-constraint 8-bit inner product using Conway GF(2^8) arithmetic.
/// Coefficients are 8-bit ConwayGf8 elements, data is 32-bit BinaryElem32.
/// For each data element (u32), split into 4 bytes and multiply each by the
/// 8-bit coefficient in Conway GF(2^8), placing results in the corresponding
/// byte positions.
kernel void expander_inner_product_conway_8(
    device const uint32_t* matrix_data           [[buffer(0)]],
    device uint32_t*       parity_out            [[buffer(1)]],
    device const uint32_t* row_offsets           [[buffer(2)]],
    device const uint32_t* col_indices           [[buffer(3)]],
    device const uchar*    coefficients          [[buffer(4)]],
    constant uint32_t&     n_rows                [[buffer(5)]],
    constant uint32_t&     num_constraints       [[buffer(6)]],
    constant uint32_t&     constraints_per_group [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    uint row = tid;
    if (row >= n_rows) return;

    uint ci_base = tg_id * constraints_per_group;
    uint ci_end  = min(ci_base + constraints_per_group, num_constraints);

    for (uint ci = ci_base; ci < ci_end; ci++) {
        uint start = row_offsets[ci];
        uint end   = row_offsets[ci + 1];

        uint acc = 0;
        for (uint j = start; j < end; j++) {
            uint col   = col_indices[j];
            uint coeff = (uint)coefficients[j];
            uint src   = matrix_data[col * n_rows + row];

            // Carry-less multiply each byte of src by coeff, then Conway reduce.
            uint b0 = (src >>  0) & 0xFFu;
            uint b1 = (src >>  8) & 0xFFu;
            uint b2 = (src >> 16) & 0xFFu;
            uint b3 = (src >> 24) & 0xFFu;

            // CLMUL coefficient (8-bit) with each byte (8-bit) → up to 16 bits
            uint clmul_byte = 0;
            uint r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            for (uint k = 0; k < 8; k++) {
                if ((coeff >> k) & 1u) {
                    r0 ^= b0 << k;
                    r1 ^= b1 << k;
                    r2 ^= b2 << k;
                    r3 ^= b3 << k;
                }
            }
            // Reduce each 16-bit product mod Conway 0x11D
            uint m0 = mod_conway_8(r0);
            uint m1 = mod_conway_8(r1);
            uint m2 = mod_conway_8(r2);
            uint m3 = mod_conway_8(r3);

            acc ^= m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
        }
        parity_out[ci * n_rows + row] = acc;
    }
}

/// 32-bit inner product kernel.
///
/// For each constraint, accumulate CLMUL(coeff_32, src_32) into a u64 accumulator,
/// then reduce to u32 via the GF(2^32) irreducible polynomial.
///
/// Dispatch: threadgroups = ceil(num_constraints / constraints_per_group),
///           threads_per_group = n_rows.
kernel void expander_inner_product_32(
    device const uint32_t* matrix_data           [[buffer(0)]],
    device uint32_t*       parity_out            [[buffer(1)]],
    device const uint32_t* row_offsets           [[buffer(2)]],
    device const uint32_t* col_indices           [[buffer(3)]],
    device const uint32_t* coefficients          [[buffer(4)]],
    constant uint32_t&     n_rows                [[buffer(5)]],
    constant uint32_t&     num_constraints       [[buffer(6)]],
    constant uint32_t&     constraints_per_group [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    uint row = tid;
    if (row >= n_rows) return;

    uint ci_base = tg_id * constraints_per_group;
    uint ci_end  = min(ci_base + constraints_per_group, num_constraints);

    for (uint ci = ci_base; ci < ci_end; ci++) {
        uint start = row_offsets[ci];
        uint end   = row_offsets[ci + 1];

        ulong acc = 0;
        for (uint j = start; j < end; j++) {
            uint col   = col_indices[j];
            uint coeff = coefficients[j];
            uint src   = matrix_data[col * n_rows + row];
            acc ^= clmul_32(coeff, src);
        }
        parity_out[ci * n_rows + row] = mod_reduce(acc);
    }
}

/// Offset variant for Brakedown: reads sources from [src_base..] and writes
/// parity to [dst_base..] within the same shared matrix buffer.
kernel void expander_inner_product_32_offset(
    device uint32_t*       matrix_data           [[buffer(0)]],
    device const uint32_t* row_offsets           [[buffer(1)]],
    device const uint32_t* col_indices           [[buffer(2)]],
    device const uint32_t* coefficients          [[buffer(3)]],
    constant uint32_t&     n_rows                [[buffer(4)]],
    constant uint32_t&     num_constraints       [[buffer(5)]],
    constant uint32_t&     constraints_per_group [[buffer(6)]],
    constant uint32_t&     src_base              [[buffer(7)]],
    constant uint32_t&     dst_base              [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    uint row = tid;
    if (row >= n_rows) return;

    uint ci_base = tg_id * constraints_per_group;
    uint ci_end  = min(ci_base + constraints_per_group, num_constraints);

    for (uint ci = ci_base; ci < ci_end; ci++) {
        uint start = row_offsets[ci];
        uint end   = row_offsets[ci + 1];

        ulong acc = 0;
        for (uint j = start; j < end; j++) {
            uint col   = col_indices[j];
            uint coeff = coefficients[j];
            uint src   = matrix_data[(src_base + col) * n_rows + row];
            acc ^= clmul_32(coeff, src);
        }
        matrix_data[(dst_base + ci) * n_rows + row] = mod_reduce(acc);
    }
}

/// XOR-only inner product kernel for GF(2) expanders (all coefficients = 1).
/// Pure XOR accumulation — no multiply, no reduction.
kernel void expander_inner_product_xor(
    device const uint32_t* matrix_data           [[buffer(0)]],
    device uint32_t*       parity_out            [[buffer(1)]],
    device const uint32_t* row_offsets           [[buffer(2)]],
    device const uint32_t* col_indices           [[buffer(3)]],
    constant uint32_t&     n_rows                [[buffer(4)]],
    constant uint32_t&     num_constraints       [[buffer(5)]],
    constant uint32_t&     constraints_per_group [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    uint row = tid;
    if (row >= n_rows) return;

    uint ci_base = tg_id * constraints_per_group;
    uint ci_end  = min(ci_base + constraints_per_group, num_constraints);

    for (uint ci = ci_base; ci < ci_end; ci++) {
        uint start = row_offsets[ci];
        uint end   = row_offsets[ci + 1];

        uint acc = 0;
        for (uint j = start; j < end; j++) {
            uint col = col_indices[j];
            acc ^= matrix_data[col * n_rows + row];
        }
        parity_out[ci * n_rows + row] = acc;
    }
}

/// Multi-constraint 8-bit inner product using precomputed global nibble LUT.
///
/// Same nibble lookup approach but processes multiple constraints per threadgroup.
///
/// Dispatch: threadgroups = ceil(num_constraints / constraints_per_group),
///           threads_per_group = n_rows.
kernel void expander_inner_product_8(
    device const uint32_t* matrix_data           [[buffer(0)]],
    device uint32_t*       parity_out            [[buffer(1)]],
    device const uint32_t* row_offsets           [[buffer(2)]],
    device const uint32_t* col_indices           [[buffer(3)]],
    device const uchar*    coefficients          [[buffer(4)]],
    constant uint32_t&     n_rows                [[buffer(5)]],
    device const ulong*    nibble_lut            [[buffer(6)]],
    constant uint32_t&     num_constraints       [[buffer(7)]],
    constant uint32_t&     constraints_per_group [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    uint row = tid;
    if (row >= n_rows) return;

    uint ci_base = tg_id * constraints_per_group;
    uint ci_end  = min(ci_base + constraints_per_group, num_constraints);

    for (uint ci = ci_base; ci < ci_end; ci++) {
        uint start = row_offsets[ci];
        uint end   = row_offsets[ci + 1];

        ulong acc = 0;
        for (uint j = start; j < end; j++) {
            uint col  = col_indices[j];
            uint base = (uint)coefficients[j] * 16u;
            uint src  = matrix_data[col * n_rows + row];

            ulong prod = nibble_lut[base + (src & 0xFu)];
            prod ^= nibble_lut[base + ((src >> 4)  & 0xFu)] << 4;
            prod ^= nibble_lut[base + ((src >> 8)  & 0xFu)] << 8;
            prod ^= nibble_lut[base + ((src >> 12) & 0xFu)] << 12;
            prod ^= nibble_lut[base + ((src >> 16) & 0xFu)] << 16;
            prod ^= nibble_lut[base + ((src >> 20) & 0xFu)] << 20;
            prod ^= nibble_lut[base + ((src >> 24) & 0xFu)] << 24;
            prod ^= nibble_lut[base + ((src >> 28) & 0xFu)] << 28;

            acc ^= prod;
        }
        parity_out[ci * n_rows + row] = mod_reduce(acc);
    }
}
