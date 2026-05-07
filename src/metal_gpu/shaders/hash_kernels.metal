// =====================================================================
// hash_kernels.metal
//
// GPU hash kernels for the merkle-commitment stage, one per supported
// hash family. Each `hash_leaves_*` kernel takes a flat matrix of column
// data and writes a 32-byte digest per column.
//
// Layout:
//   * `data`         — flat bytes: `num_cols * col_byte_len` bytes.
//     Column `i` starts at `i * col_byte_len` and has `col_byte_len` bytes.
//   * `out`          — flat bytes: `num_cols * 32` bytes.
//     Digest for column `i` is written at `i * 32`.
//   * `params.num_cols`      — number of columns to hash.
//   * `params.col_byte_len`  — bytes per column (hash input length).
//
// Thread grid:
//   * Launch `num_cols` threads. Thread `gid` hashes column `gid`.
//
// Correctness: each kernel must produce exactly the same digest as the
// corresponding CPU `hash_leaf(&data[i*len .. (i+1)*len])` call in
// merkle_tree.rs. Tested cross-hash by cross_verification.rs.
//
// Notes:
//   * We implement the "narrow" (single-thread-per-leaf) strategy —
//     simple, maps cleanly onto Metal's thread grid, works for any
//     `col_byte_len`. For very large leaves a wide (cooperative)
//     strategy would scale better but is significantly more complex.
//   * Keccak-256 is the biggest register hog; if it fails to compile on
//     a device we fall back to CPU hashing (handled Rust-side).
// =====================================================================

#include <metal_stdlib>
using namespace metal;

struct HashParams {
    uint num_cols;
    uint col_byte_len;
};

// ---------------------------------------------------------------------
// Endian helpers — Metal is little-endian on Apple silicon but we
// write the spec-compliant big-endian representation for SHA-256 and
// Keccak follows a little-endian spec.
// ---------------------------------------------------------------------

static inline uint rotr32(uint x, uint n) { return (x >> n) | (x << (32u - n)); }
static inline uint rotl32(uint x, uint n) { return (x << n) | (x >> (32u - n)); }
static inline ulong rotr64(ulong x, uint n) { return (x >> n) | (x << (64u - n)); }

// =====================================================================
// SHA-256 (FIPS 180-4)
//
// One compression block = 64 bytes, 64 rounds, 8-word state. Output is
// the 8-word state interpreted as 32 big-endian bytes.
// =====================================================================

constant uint SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

constant uint SHA256_INIT[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

static inline void sha256_compress(thread uint* H, thread const uint* M) {
    uint W[64];
    for (uint i = 0; i < 16; ++i) W[i] = M[i];
    for (uint i = 16; i < 64; ++i) {
        uint s0 = rotr32(W[i-15], 7) ^ rotr32(W[i-15], 18) ^ (W[i-15] >> 3);
        uint s1 = rotr32(W[i-2], 17) ^ rotr32(W[i-2], 19) ^ (W[i-2] >> 10);
        W[i] = W[i-16] + s0 + W[i-7] + s1;
    }
    uint a = H[0], b = H[1], c = H[2], d = H[3];
    uint e = H[4], f = H[5], g = H[6], h = H[7];
    for (uint i = 0; i < 64; ++i) {
        uint S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint ch = (e & f) ^ ((~e) & g);
        uint t1 = h + S1 + ch + SHA256_K[i] + W[i];
        uint S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint mj = (a & b) ^ (a & c) ^ (b & c);
        uint t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d;
    H[4] += e; H[5] += f; H[6] += g; H[7] += h;
}

kernel void hash_leaves_sha256(
    device const uchar*        data   [[ buffer(0) ]],
    device uchar*              out    [[ buffer(1) ]],
    constant HashParams&       params [[ buffer(2) ]],
    uint                       gid    [[ thread_position_in_grid ]])
{
    if (gid >= params.num_cols) return;
    uint len = params.col_byte_len;
    device const uchar* msg = data + (uint)gid * len;

    uint H[8];
    for (uint i = 0; i < 8; ++i) H[i] = SHA256_INIT[i];

    uint M[16];
    uint off = 0;

    // Full 64-byte blocks.
    while (off + 64 <= len) {
        for (uint j = 0; j < 16; ++j) {
            uint b0 = msg[off + j*4 + 0];
            uint b1 = msg[off + j*4 + 1];
            uint b2 = msg[off + j*4 + 2];
            uint b3 = msg[off + j*4 + 3];
            M[j] = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
        }
        sha256_compress(H, M);
        off += 64;
    }

    // Final block(s) with padding: remaining bytes + 0x80 + zeros + 64-bit big-endian length.
    uchar buf[128];
    uint rem = len - off;
    for (uint i = 0; i < rem; ++i) buf[i] = msg[off + i];
    buf[rem] = 0x80;
    uint pad_end = (rem < 56) ? 56 : 120;
    for (uint i = rem + 1; i < pad_end; ++i) buf[i] = 0;
    ulong bitlen = (ulong)len * 8ul;
    for (uint i = 0; i < 8; ++i) buf[pad_end + i] = (uchar)(bitlen >> (56 - i*8));
    uint final_blocks = (rem < 56) ? 1 : 2;
    for (uint b = 0; b < final_blocks; ++b) {
        for (uint j = 0; j < 16; ++j) {
            M[j] = ((uint)buf[b*64 + j*4 + 0] << 24)
                 | ((uint)buf[b*64 + j*4 + 1] << 16)
                 | ((uint)buf[b*64 + j*4 + 2] << 8)
                 | ((uint)buf[b*64 + j*4 + 3]);
        }
        sha256_compress(H, M);
    }

    // Emit big-endian digest.
    device uchar* dst = out + (uint)gid * 32u;
    for (uint i = 0; i < 8; ++i) {
        dst[i*4 + 0] = (uchar)(H[i] >> 24);
        dst[i*4 + 1] = (uchar)(H[i] >> 16);
        dst[i*4 + 2] = (uchar)(H[i] >>  8);
        dst[i*4 + 3] = (uchar)(H[i]      );
    }
}

// =====================================================================
// Blake2s (RFC 7693) — 256-bit output, 32-bit words, 10 rounds.
//
// One compression block = 64 bytes. Rate = 64, output = 32.
// =====================================================================

constant uint BLAKE2S_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

constant uchar BLAKE2S_SIGMA[10][16] = {
    {  0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
    { 14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3 },
    { 11, 8,12, 0, 5, 2,15,13,10,14, 3, 6, 7, 1, 9, 4 },
    {  7, 9, 3, 1,13,12,11,14, 2, 6, 5,10, 4, 0,15, 8 },
    {  9, 0, 5, 7, 2, 4,10,15,14, 1,11,12, 6, 8, 3,13 },
    {  2,12, 6,10, 0,11, 8, 3, 4,13, 7, 5,15,14, 1, 9 },
    { 12, 5, 1,15,14,13, 4,10, 0, 7, 6, 3, 9, 2, 8,11 },
    { 13,11, 7,14,12, 1, 3, 9, 5, 0,15, 4, 8, 6, 2,10 },
    {  6,15,14, 9,11, 3, 0, 8,12, 2,13, 7, 1, 4,10, 5 },
    { 10, 2, 8, 4, 7, 6, 1, 5,15,11, 9,14, 3,12,13, 0 }
};

static inline void blake2s_g(thread uint* v, uint a, uint b, uint c, uint d, uint x, uint y) {
    v[a] = v[a] + v[b] + x;
    v[d] = rotr32(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + y;
    v[d] = rotr32(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 7);
}

static inline void blake2s_compress(thread uint* h, thread const uint* m, ulong t, bool last) {
    uint v[16];
    for (uint i = 0; i < 8; ++i) { v[i] = h[i]; v[i+8] = BLAKE2S_IV[i]; }
    v[12] ^= (uint)(t & 0xffffffffu);
    v[13] ^= (uint)(t >> 32);
    if (last) v[14] ^= 0xffffffffu;
    for (uint r = 0; r < 10; ++r) {
        constant uchar* s = BLAKE2S_SIGMA[r];
        blake2s_g(v, 0, 4,  8, 12, m[s[ 0]], m[s[ 1]]);
        blake2s_g(v, 1, 5,  9, 13, m[s[ 2]], m[s[ 3]]);
        blake2s_g(v, 2, 6, 10, 14, m[s[ 4]], m[s[ 5]]);
        blake2s_g(v, 3, 7, 11, 15, m[s[ 6]], m[s[ 7]]);
        blake2s_g(v, 0, 5, 10, 15, m[s[ 8]], m[s[ 9]]);
        blake2s_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2s_g(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
        blake2s_g(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
    }
    for (uint i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i+8];
}

kernel void hash_leaves_blake2s(
    device const uchar*        data   [[ buffer(0) ]],
    device uchar*              out    [[ buffer(1) ]],
    constant HashParams&       params [[ buffer(2) ]],
    uint                       gid    [[ thread_position_in_grid ]])
{
    if (gid >= params.num_cols) return;
    uint len = params.col_byte_len;
    device const uchar* msg = data + (uint)gid * len;

    uint h[8];
    for (uint i = 0; i < 8; ++i) h[i] = BLAKE2S_IV[i];
    // Parameter block: digest_length=32, key_length=0, fanout=1, depth=1.
    h[0] ^= 0x01010020u;

    uint m[16];
    ulong t = 0;

    uint off = 0;
    // Blake2s must compress with "last"=true for the FINAL block, so we
    // need to peek ahead: treat blocks as non-last until we're on the final one.
    while (true) {
        if (off + 64 < len) {
            // Full, non-final block.
            for (uint j = 0; j < 16; ++j) {
                m[j] = ((uint)msg[off + j*4 + 0]      )
                     | ((uint)msg[off + j*4 + 1] <<  8)
                     | ((uint)msg[off + j*4 + 2] << 16)
                     | ((uint)msg[off + j*4 + 3] << 24);
            }
            t += 64;
            blake2s_compress(h, m, t, false);
            off += 64;
        } else {
            // Final block: rem ∈ [0, 64]. If len==0 we still compress one empty block.
            uint rem = len - off;
            uchar buf[64];
            for (uint i = 0; i < rem; ++i) buf[i] = msg[off + i];
            for (uint i = rem; i < 64; ++i) buf[i] = 0;
            for (uint j = 0; j < 16; ++j) {
                m[j] = ((uint)buf[j*4 + 0]      )
                     | ((uint)buf[j*4 + 1] <<  8)
                     | ((uint)buf[j*4 + 2] << 16)
                     | ((uint)buf[j*4 + 3] << 24);
            }
            t += rem;
            blake2s_compress(h, m, t, true);
            break;
        }
    }

    device uchar* dst = out + (uint)gid * 32u;
    for (uint i = 0; i < 8; ++i) {
        dst[i*4 + 0] = (uchar)(h[i]      );
        dst[i*4 + 1] = (uchar)(h[i] >>  8);
        dst[i*4 + 2] = (uchar)(h[i] >> 16);
        dst[i*4 + 3] = (uchar)(h[i] >> 24);
    }
}

// =====================================================================
// Blake2b (RFC 7693) — 512-bit output truncated to 256, 64-bit words,
// 12 rounds. Block size = 128 bytes.
// =====================================================================

constant ulong BLAKE2B_IV[8] = {
    0x6a09e667f3bcc908ul, 0xbb67ae8584caa73bul, 0x3c6ef372fe94f82bul, 0xa54ff53a5f1d36f1ul,
    0x510e527fade682d1ul, 0x9b05688c2b3e6c1ful, 0x1f83d9abfb41bd6bul, 0x5be0cd19137e2179ul
};

constant uchar BLAKE2B_SIGMA[12][16] = {
    {  0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
    { 14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3 },
    { 11, 8,12, 0, 5, 2,15,13,10,14, 3, 6, 7, 1, 9, 4 },
    {  7, 9, 3, 1,13,12,11,14, 2, 6, 5,10, 4, 0,15, 8 },
    {  9, 0, 5, 7, 2, 4,10,15,14, 1,11,12, 6, 8, 3,13 },
    {  2,12, 6,10, 0,11, 8, 3, 4,13, 7, 5,15,14, 1, 9 },
    { 12, 5, 1,15,14,13, 4,10, 0, 7, 6, 3, 9, 2, 8,11 },
    { 13,11, 7,14,12, 1, 3, 9, 5, 0,15, 4, 8, 6, 2,10 },
    {  6,15,14, 9,11, 3, 0, 8,12, 2,13, 7, 1, 4,10, 5 },
    { 10, 2, 8, 4, 7, 6, 1, 5,15,11, 9,14, 3,12,13, 0 },
    {  0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
    { 14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3 }
};

static inline void blake2b_g(thread ulong* v, uint a, uint b, uint c, uint d, ulong x, ulong y) {
    v[a] = v[a] + v[b] + x;
    v[d] = rotr64(v[d] ^ v[a], 32);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 24);
    v[a] = v[a] + v[b] + y;
    v[d] = rotr64(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 63);
}

static inline void blake2b_compress(thread ulong* h, thread const ulong* m, ulong t_lo, ulong t_hi, bool last) {
    ulong v[16];
    for (uint i = 0; i < 8; ++i) { v[i] = h[i]; v[i+8] = BLAKE2B_IV[i]; }
    v[12] ^= t_lo;
    v[13] ^= t_hi;
    if (last) v[14] ^= 0xffffffffffffffffull;
    for (uint r = 0; r < 12; ++r) {
        constant uchar* s = BLAKE2B_SIGMA[r];
        blake2b_g(v, 0, 4,  8, 12, m[s[ 0]], m[s[ 1]]);
        blake2b_g(v, 1, 5,  9, 13, m[s[ 2]], m[s[ 3]]);
        blake2b_g(v, 2, 6, 10, 14, m[s[ 4]], m[s[ 5]]);
        blake2b_g(v, 3, 7, 11, 15, m[s[ 6]], m[s[ 7]]);
        blake2b_g(v, 0, 5, 10, 15, m[s[ 8]], m[s[ 9]]);
        blake2b_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
        blake2b_g(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
    }
    for (uint i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i+8];
}

// Hash with default params for 64-byte output, then truncate to 32
// bytes on emit — matches the `Blake2bHasher` CPU impl which uses
// `Blake2b512` and takes the first 32 bytes.
kernel void hash_leaves_blake2b(
    device const uchar*        data   [[ buffer(0) ]],
    device uchar*              out    [[ buffer(1) ]],
    constant HashParams&       params [[ buffer(2) ]],
    uint                       gid    [[ thread_position_in_grid ]])
{
    if (gid >= params.num_cols) return;
    uint len = params.col_byte_len;
    device const uchar* msg = data + (uint)gid * len;

    ulong h[8];
    for (uint i = 0; i < 8; ++i) h[i] = BLAKE2B_IV[i];
    // Parameter block: digest_length=64, key_length=0, fanout=1, depth=1.
    h[0] ^= 0x0000000001010040ul;

    ulong m[16];
    ulong t_lo = 0, t_hi = 0;

    uint off = 0;
    while (true) {
        if (off + 128 < len) {
            for (uint j = 0; j < 16; ++j) {
                ulong w = 0;
                for (uint k = 0; k < 8; ++k) {
                    w |= ((ulong)msg[off + j*8 + k]) << (k*8);
                }
                m[j] = w;
            }
            ulong nt_lo = t_lo + 128;
            if (nt_lo < t_lo) t_hi += 1;
            t_lo = nt_lo;
            blake2b_compress(h, m, t_lo, t_hi, false);
            off += 128;
        } else {
            uint rem = len - off;
            uchar buf[128];
            for (uint i = 0; i < rem; ++i) buf[i] = msg[off + i];
            for (uint i = rem; i < 128; ++i) buf[i] = 0;
            for (uint j = 0; j < 16; ++j) {
                ulong w = 0;
                for (uint k = 0; k < 8; ++k) {
                    w |= ((ulong)buf[j*8 + k]) << (k*8);
                }
                m[j] = w;
            }
            ulong nt_lo = t_lo + rem;
            if (nt_lo < t_lo) t_hi += 1;
            t_lo = nt_lo;
            blake2b_compress(h, m, t_lo, t_hi, true);
            break;
        }
    }

    // Emit FIRST 32 bytes (truncated 512-bit digest → 256-bit).
    device uchar* dst = out + (uint)gid * 32u;
    for (uint i = 0; i < 4; ++i) {
        ulong w = h[i];
        for (uint k = 0; k < 8; ++k) dst[i*8 + k] = (uchar)(w >> (k*8));
    }
}

// =====================================================================
// Blake3 (single-leaf path)
//
// Blake3 is a tree hash, but for inputs up to 1024 bytes (one chunk)
// it reduces to a single compression call chain. For longer inputs you
// chain compressions within a chunk (1024 bytes / 16 64-byte blocks).
// We implement the full single-chunk / multi-chunk path up to 64 chunks
// (64 KB) — this covers typical leaf sizes in Bolt (≤ 32 KB cols). For
// larger leaves the kernel would need the full binary-tree reduction
// which we defer as future work (CPU fallback handles it).
//
// This implementation is simplified: we assume len ≤ 65_536 bytes so at
// most 64 chunks — any larger and Rust falls back to CPU (checked
// dispatch-side).
// =====================================================================

constant uint BLAKE3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

constant uchar BLAKE3_SIGMA[7][16] = {
    {  0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
    {  2, 6, 3,10, 7, 0, 4,13, 1,11,12, 5, 9,14,15, 8 },
    {  3, 4,10,12,13, 2, 7,14, 6, 5, 9, 0,11,15, 8, 1 },
    { 10, 7,12, 9,14, 3,13,15, 4, 0,11, 2, 5, 8, 1, 6 },
    { 12,13, 9,11,15,10,14, 8, 7, 2, 5, 3, 0, 1, 6, 4 },
    {  9,14,11, 5, 8,12,15, 1,13, 3, 0,10, 2, 6, 4, 7 },
    { 11,15, 5, 0, 1, 9, 8, 6,14,10, 2,12, 3, 4, 7,13 }
};

#define BLAKE3_CHUNK_START       (1u << 0)
#define BLAKE3_CHUNK_END         (1u << 1)
#define BLAKE3_ROOT              (1u << 3)

static inline void blake3_g(thread uint* v, uint a, uint b, uint c, uint d, uint mx, uint my) {
    v[a] = v[a] + v[b] + mx;
    v[d] = rotr32(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + my;
    v[d] = rotr32(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 7);
}

// Compress one 64-byte block. `cv` is the input chaining value, output
// overwrites `cv` (partial update) or writes a 16-word output if root.
static inline void blake3_compress(
    thread uint* cv,
    thread const uint* block_words,
    ulong counter,
    uint block_len,
    uint flags,
    thread uint* out16 /* optional, length 16, can be null-equivalent */)
{
    uint v[16];
    for (uint i = 0; i < 8; ++i) v[i] = cv[i];
    for (uint i = 0; i < 4; ++i) v[8 + i] = BLAKE3_IV[i];
    v[12] = (uint)(counter & 0xffffffffu);
    v[13] = (uint)(counter >> 32);
    v[14] = block_len;
    v[15] = flags;

    uint m[16];
    for (uint i = 0; i < 16; ++i) m[i] = block_words[i];

    for (uint r = 0; r < 7; ++r) {
        constant uchar* s = BLAKE3_SIGMA[r];
        uint m2[16];
        for (uint i = 0; i < 16; ++i) m2[i] = m[s[i]];
        blake3_g(v, 0, 4,  8, 12, m2[ 0], m2[ 1]);
        blake3_g(v, 1, 5,  9, 13, m2[ 2], m2[ 3]);
        blake3_g(v, 2, 6, 10, 14, m2[ 4], m2[ 5]);
        blake3_g(v, 3, 7, 11, 15, m2[ 6], m2[ 7]);
        blake3_g(v, 0, 5, 10, 15, m2[ 8], m2[ 9]);
        blake3_g(v, 1, 6, 11, 12, m2[10], m2[11]);
        blake3_g(v, 2, 7,  8, 13, m2[12], m2[13]);
        blake3_g(v, 3, 4,  9, 14, m2[14], m2[15]);
    }

    if (out16 != nullptr) {
        for (uint i = 0; i < 8; ++i) {
            out16[i]     = v[i] ^ v[i+8];
            out16[i+8]   = v[i+8] ^ cv[i];
        }
    } else {
        for (uint i = 0; i < 8; ++i) cv[i] = v[i] ^ v[i+8];
    }
}

// Compress one 1024-byte chunk into an 8-word chaining value.
// `msg` points to the chunk bytes, `chunk_len` ≤ 1024 (only last chunk
// can be short). `chunk_counter` is the 0-based chunk index.
//
// `base_flags` (e.g. KEYED_HASH / DERIVE_KEY flags) is applied to every
// block. `is_root_chunk` is true only for single-chunk inputs where
// this IS the root compression — in that case ROOT is added to the
// flags of the LAST block only (Blake3 spec: ROOT is only set on the
// final compression that produces the output).
static inline void blake3_compress_chunk(
    device const uchar* msg,
    uint chunk_len,
    ulong chunk_counter,
    uint base_flags,
    bool is_root_chunk,
    thread uint* out_cv)
{
    uint cv[8];
    for (uint i = 0; i < 8; ++i) cv[i] = BLAKE3_IV[i];

    uint blk_words[16];
    uint off = 0;
    uint n_blocks_full = chunk_len / 64;
    uint rem = chunk_len - n_blocks_full * 64;
    // If chunk is empty (only happens for empty input), we still need to
    // emit one zero-length block with CHUNK_START|CHUNK_END flags.

    uint total_blocks = n_blocks_full + ((rem > 0 || n_blocks_full == 0) ? 1 : 0);

    for (uint b = 0; b < total_blocks; ++b) {
        bool is_last = (b == total_blocks - 1);
        uint blk_len;
        if (!is_last || rem == 0) {
            if (b < n_blocks_full) {
                blk_len = 64;
                for (uint j = 0; j < 16; ++j) {
                    blk_words[j] = ((uint)msg[off + j*4 + 0]      )
                                 | ((uint)msg[off + j*4 + 1] <<  8)
                                 | ((uint)msg[off + j*4 + 2] << 16)
                                 | ((uint)msg[off + j*4 + 3] << 24);
                }
                off += 64;
            } else {
                blk_len = 0;
                for (uint j = 0; j < 16; ++j) blk_words[j] = 0;
            }
        } else {
            blk_len = rem;
            uchar tmp[64];
            for (uint i = 0; i < rem; ++i) tmp[i] = msg[off + i];
            for (uint i = rem; i < 64; ++i) tmp[i] = 0;
            for (uint j = 0; j < 16; ++j) {
                blk_words[j] = ((uint)tmp[j*4 + 0]      )
                             | ((uint)tmp[j*4 + 1] <<  8)
                             | ((uint)tmp[j*4 + 2] << 16)
                             | ((uint)tmp[j*4 + 3] << 24);
            }
            off += rem;
        }

        uint flags = base_flags;
        if (b == 0)                     flags |= BLAKE3_CHUNK_START;
        if (is_last)                    flags |= BLAKE3_CHUNK_END;
        if (is_last && is_root_chunk)   flags |= BLAKE3_ROOT;

        blake3_compress(cv, blk_words, chunk_counter, blk_len, flags, nullptr);
    }

    for (uint i = 0; i < 8; ++i) out_cv[i] = cv[i];
}

kernel void hash_leaves_blake3(
    device const uchar*        data   [[ buffer(0) ]],
    device uchar*              out    [[ buffer(1) ]],
    constant HashParams&       params [[ buffer(2) ]],
    uint                       gid    [[ thread_position_in_grid ]])
{
    if (gid >= params.num_cols) return;
    uint len = params.col_byte_len;
    device const uchar* msg = data + (uint)gid * len;

    // Single-chunk short-path: typical Bolt leaf (< 1 KB) hits here.
    // is_root_chunk=true → ROOT is applied only to the LAST block of
    // the chunk, not every block.
    if (len <= 1024) {
        uint cv[8];
        blake3_compress_chunk(msg, len, 0, 0u, /*is_root_chunk=*/true, cv);
        device uchar* dst = out + (uint)gid * 32u;
        for (uint i = 0; i < 8; ++i) {
            dst[i*4 + 0] = (uchar)(cv[i]      );
            dst[i*4 + 1] = (uchar)(cv[i] >>  8);
            dst[i*4 + 2] = (uchar)(cv[i] >> 16);
            dst[i*4 + 3] = (uchar)(cv[i] >> 24);
        }
        return;
    }

    // Multi-chunk path: each chunk is a normal (non-root) chunk; the
    // root flag is set later on the final PARENT compression.
    uint n_chunks = (len + 1023) / 1024;
    uint cvs[64 * 8];
    uint off = 0;
    for (uint c = 0; c < n_chunks; ++c) {
        uint this_len = (c + 1 == n_chunks) ? (len - off) : 1024;
        uint cv[8];
        blake3_compress_chunk(msg + off, this_len, (ulong)c, 0u, /*is_root_chunk=*/false, cv);
        for (uint i = 0; i < 8; ++i) cvs[c*8 + i] = cv[i];
        off += this_len;
    }

    // Parent-compress pairs up the tree.
    uint n = n_chunks;
    while (n > 1) {
        uint m = 0;
        for (uint i = 0; i + 1 < n; i += 2) {
            uint blk[16];
            for (uint j = 0; j < 8; ++j) blk[j]   = cvs[i*8 + j];
            for (uint j = 0; j < 8; ++j) blk[j+8] = cvs[(i+1)*8 + j];
            uint cv[8];
            for (uint j = 0; j < 8; ++j) cv[j] = BLAKE3_IV[j];
            uint flags = (1u << 2); // PARENT
            if (n == 2) flags |= BLAKE3_ROOT;
            blake3_compress(cv, blk, 0, 64, flags, nullptr);
            for (uint j = 0; j < 8; ++j) cvs[m*8 + j] = cv[j];
            m += 1;
        }
        if (n % 2 == 1) {
            // Odd lifter: carry the last cv up without compression.
            for (uint j = 0; j < 8; ++j) cvs[m*8 + j] = cvs[(n-1)*8 + j];
            m += 1;
        }
        n = m;
    }

    device uchar* dst = out + (uint)gid * 32u;
    for (uint i = 0; i < 8; ++i) {
        dst[i*4 + 0] = (uchar)(cvs[i]      );
        dst[i*4 + 1] = (uchar)(cvs[i] >>  8);
        dst[i*4 + 2] = (uchar)(cvs[i] >> 16);
        dst[i*4 + 3] = (uchar)(cvs[i] >> 24);
    }
}

// =====================================================================
// Keccak-256 (Ethereum flavour: pad 0x01, NOT FIPS-202 SHA3)
//
// Sponge with rate r=1088 bits (136 bytes), capacity c=512 bits, 24
// rounds. Output = first 32 bytes of squeezed state.
// =====================================================================

constant ulong KECCAK_RC[24] = {
    0x0000000000000001ul, 0x0000000000008082ul, 0x800000000000808aul, 0x8000000080008000ul,
    0x000000000000808bul, 0x0000000080000001ul, 0x8000000080008081ul, 0x8000000000008009ul,
    0x000000000000008aul, 0x0000000000000088ul, 0x0000000080008009ul, 0x000000008000000aul,
    0x000000008000808bul, 0x800000000000008bul, 0x8000000000008089ul, 0x8000000000008003ul,
    0x8000000000008002ul, 0x8000000000000080ul, 0x000000000000800aul, 0x800000008000000aul,
    0x8000000080008081ul, 0x8000000000008080ul, 0x0000000080000001ul, 0x8000000080008008ul
};

constant uint KECCAK_R[25] = {
     0,  1, 62, 28, 27,
    36, 44,  6, 55, 20,
     3, 10, 43, 25, 39,
    41, 45, 15, 21,  8,
    18,  2, 61, 56, 14
};

static inline void keccak_f1600(thread ulong* s) {
    for (uint rnd = 0; rnd < 24; ++rnd) {
        ulong C[5];
        for (uint x = 0; x < 5; ++x) {
            C[x] = s[x] ^ s[x+5] ^ s[x+10] ^ s[x+15] ^ s[x+20];
        }
        ulong D[5];
        for (uint x = 0; x < 5; ++x) {
            D[x] = C[(x + 4) % 5] ^ ((C[(x + 1) % 5] << 1) | (C[(x + 1) % 5] >> 63));
        }
        for (uint i = 0; i < 25; ++i) s[i] ^= D[i % 5];

        ulong B[25];
        for (uint x = 0; x < 5; ++x) {
            for (uint y = 0; y < 5; ++y) {
                uint i = x + 5*y;
                // Rho-Pi: new position (y, 2x+3y) for original (x, y).
                uint nx = y;
                uint ny = (2u*x + 3u*y) % 5u;
                uint ni = nx + 5u*ny;
                uint r = KECCAK_R[i];
                B[ni] = (r == 0) ? s[i] : ((s[i] << r) | (s[i] >> (64 - r)));
            }
        }

        for (uint y = 0; y < 5; ++y) {
            for (uint x = 0; x < 5; ++x) {
                uint i = x + 5*y;
                s[i] = B[i] ^ ((~B[((x+1)%5) + 5*y]) & B[((x+2)%5) + 5*y]);
            }
        }
        s[0] ^= KECCAK_RC[rnd];
    }
}

kernel void hash_leaves_keccak256(
    device const uchar*        data   [[ buffer(0) ]],
    device uchar*              out    [[ buffer(1) ]],
    constant HashParams&       params [[ buffer(2) ]],
    uint                       gid    [[ thread_position_in_grid ]])
{
    if (gid >= params.num_cols) return;
    uint len = params.col_byte_len;
    device const uchar* msg = data + (uint)gid * len;

    ulong s[25];
    for (uint i = 0; i < 25; ++i) s[i] = 0;

    const uint rate = 136; // bytes, for Keccak-256 (c=512 → r=1088)

    // Absorb full rate-sized blocks.
    uint off = 0;
    while (off + rate <= len) {
        for (uint j = 0; j < rate / 8; ++j) {
            ulong lane = 0;
            for (uint k = 0; k < 8; ++k) {
                lane |= ((ulong)msg[off + j*8 + k]) << (k*8);
            }
            s[j] ^= lane;
        }
        keccak_f1600(s);
        off += rate;
    }

    // Final (possibly partial) block: pad with 0x01 ... 0x80.
    uchar buf[136];
    uint rem = len - off;
    for (uint i = 0; i < rem; ++i) buf[i] = msg[off + i];
    for (uint i = rem; i < rate; ++i) buf[i] = 0;
    buf[rem] |= 0x01;           // Ethereum / Keccak pad byte
    buf[rate - 1] |= 0x80;      // Final bit of multi-rate padding

    for (uint j = 0; j < rate / 8; ++j) {
        ulong lane = 0;
        for (uint k = 0; k < 8; ++k) {
            lane |= ((ulong)buf[j*8 + k]) << (k*8);
        }
        s[j] ^= lane;
    }
    keccak_f1600(s);

    // Squeeze 32 bytes (first 4 lanes little-endian).
    device uchar* dst = out + (uint)gid * 32u;
    for (uint i = 0; i < 4; ++i) {
        ulong lane = s[i];
        for (uint k = 0; k < 8; ++k) dst[i*8 + k] = (uchar)(lane >> (k*8));
    }
}
