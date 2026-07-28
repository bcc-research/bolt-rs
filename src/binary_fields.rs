//! Binary field arithmetic over GF(2^m)
//!
//! This module implements finite field arithmetic over binary extension fields.
//! Fields are represented as polynomials over GF(2) modulo an irreducible polynomial.

use rand::distr::{Distribution, StandardUniform};
use rand::{Rng, RngExt};
use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};

/// Trait for binary field elements
pub trait BinaryElem:
    Copy
    + Clone
    + Default
    + PartialEq
    + Eq
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + std::fmt::Debug
    + Send
    + Sync
    + std::iter::Sum
{
    /// Returns the zero element
    fn zero() -> Self;

    /// Returns the one element
    fn one() -> Self;

    /// Returns the multiplicative inverse (panics for zero)
    fn inv(&self) -> Self;

    /// Returns the underlying bits as u128
    fn to_u128(&self) -> u128;

    /// Creates from u128 (truncates if necessary)
    fn from_u128(v: u128) -> Self;

    /// Bit size of this field element type
    fn bit_size() -> usize;

    /// Multiply without reducing. Returns (hi, lo) as two u128 values
    /// representing the unreduced polynomial product. For deferred reduction:
    /// accumulate via XOR, then call `reduce_unreduced` once.
    #[inline(always)]
    fn mul_unreduced(a: Self, b: Self) -> (u128, u128) {
        let result = a * b;
        (0, result.to_u128())
    }

    /// Reduce an accumulated unreduced product (from `mul_unreduced` XOR sums).
    #[inline(always)]
    fn reduce_unreduced(lo: u128, _hi: u128) -> Self {
        Self::from_u128(lo)
    }

    /// Multiply by x (the polynomial generator). Default uses full multiply;
    /// overridden in the macro with shift+XOR for concrete types.
    #[inline(always)]
    fn mul_by_x(self) -> Self {
        self * Self::from_u128(2)
    }

    /// Multiply by (x + 1). Default uses mul_by_x + self.
    #[inline(always)]
    fn mul_by_x_plus_1(self) -> Self {
        self.mul_by_x() + self
    }

    /// Raises to a power
    fn pow(&self, n: u64) -> Self {
        if *self == Self::zero() {
            return Self::zero();
        }

        let mut result = Self::one();
        let mut base = *self;
        let mut exp = n;

        while exp > 0 {
            if exp & 1 == 1 {
                result = result * base;
            }
            base = base * base;
            exp >>= 1;
        }

        result
    }
}

// ============================================================================
// Binary Polynomial Types (Ring elements, before reduction)
// ============================================================================

/// Binary polynomial with 8 bits
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct BinaryPoly8(pub u8);

/// Binary polynomial with 16 bits
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct BinaryPoly16(pub u16);

/// Binary polynomial with 32 bits
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct BinaryPoly32(pub u32);

/// Binary polynomial with 64 bits
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct BinaryPoly64(pub u64);

/// Binary polynomial with 128 bits
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct BinaryPoly128(pub u128);

/// Binary polynomial with 256 bits (for intermediate multiplication results)
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
pub struct BinaryPoly256(pub u128, pub u128); // (hi, lo)

// Implement addition (XOR) for polynomial types
macro_rules! impl_poly_ops {
    ($t:ty, $inner:ty) => {
        impl Add for $t {
            type Output = Self;
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                Self(self.0 ^ other.0)
            }
        }

        impl AddAssign for $t {
            #[inline(always)]
            fn add_assign(&mut self, other: Self) {
                self.0 ^= other.0;
            }
        }

        impl $t {
            #[inline(always)]
            pub fn shl(self, n: u32) -> Self {
                Self(self.0.wrapping_shl(n))
            }

            #[inline(always)]
            pub fn shr(self, n: u32) -> Self {
                Self(self.0.wrapping_shr(n))
            }
        }
    };
}

impl_poly_ops!(BinaryPoly8, u8);
impl_poly_ops!(BinaryPoly16, u16);
impl_poly_ops!(BinaryPoly32, u32);
impl_poly_ops!(BinaryPoly64, u64);
impl_poly_ops!(BinaryPoly128, u128);

impl Add for BinaryPoly256 {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(self.0 ^ other.0, self.1 ^ other.1)
    }
}

// Split operations for polynomial types
impl BinaryPoly32 {
    #[inline(always)]
    pub fn split(self) -> (BinaryPoly16, BinaryPoly16) {
        let hi = BinaryPoly16((self.0 >> 16) as u16);
        let lo = BinaryPoly16(self.0 as u16);
        (hi, lo)
    }
}

impl BinaryPoly64 {
    #[inline(always)]
    pub fn split(self) -> (BinaryPoly32, BinaryPoly32) {
        let hi = BinaryPoly32((self.0 >> 32) as u32);
        let lo = BinaryPoly32(self.0 as u32);
        (hi, lo)
    }
}

impl BinaryPoly128 {
    #[inline(always)]
    pub fn split(self) -> (BinaryPoly64, BinaryPoly64) {
        let hi = BinaryPoly64((self.0 >> 64) as u64);
        let lo = BinaryPoly64(self.0 as u64);
        (hi, lo)
    }
}

impl BinaryPoly256 {
    #[inline(always)]
    pub fn split(self) -> (BinaryPoly128, BinaryPoly128) {
        (BinaryPoly128(self.0), BinaryPoly128(self.1))
    }
}

// Polynomial multiplication using carryless multiplication
// On x86_64, we use PCLMULQDQ instruction
// On aarch64, we use PMULL instruction

/// Hardware-accelerated carryless multiplication on x86_64 with PCLMULQDQ
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[inline(always)]
fn clmul64(a: u64, b: u64) -> u128 {
    use std::arch::x86_64::*;
    unsafe {
        let a_vec = _mm_set_epi64x(0, a as i64);
        let b_vec = _mm_set_epi64x(0, b as i64);
        let result = _mm_clmulepi64_si128(a_vec, b_vec, 0x00);
        let lo = _mm_extract_epi64(result, 0) as u64;
        let hi = _mm_extract_epi64(result, 1) as u64;
        ((hi as u128) << 64) | (lo as u128)
    }
}

/// Hardware-accelerated carryless multiplication on aarch64 with PMULL
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn clmul64(a: u64, b: u64) -> u128 {
    use std::arch::aarch64::*;
    unsafe {
        // PMULL instruction: vmull_p64 performs polynomial multiplication
        // of two 64-bit polynomials, producing a 128-bit result
        // The result is a poly128_t which we reinterpret as uint8x16_t then extract
        let result = vmull_p64(a, b);
        // reinterpret the poly128_t result as two u64 values
        let result_u8x16: uint8x16_t = vreinterpretq_u8_p128(result);
        let result_u64x2: uint64x2_t = vreinterpretq_u64_u8(result_u8x16);
        let lo = vgetq_lane_u64(result_u64x2, 0);
        let hi = vgetq_lane_u64(result_u64x2, 1);
        ((hi as u128) << 64) | (lo as u128)
    }
}

/// Software fallback for carryless multiplication
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    target_arch = "aarch64"
)))]
#[inline(always)]
fn clmul64(a: u64, b: u64) -> u128 {
    clmul64_software(a, b)
}

/// Software implementation of carryless multiplication
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    target_arch = "aarch64"
)))]
#[inline]
fn clmul64_software(a: u64, b: u64) -> u128 {
    let mut result: u128 = 0;
    let mut a_shifted = a as u128;
    let mut b_temp = b;

    while b_temp != 0 {
        if b_temp & 1 != 0 {
            result ^= a_shifted;
        }
        a_shifted <<= 1;
        b_temp >>= 1;
    }

    result
}

// Multiply BinaryPoly64 -> BinaryPoly128
impl Mul for BinaryPoly64 {
    type Output = BinaryPoly128;

    #[inline(always)]
    fn mul(self, other: Self) -> BinaryPoly128 {
        BinaryPoly128(clmul64(self.0, other.0))
    }
}

// Multiply BinaryPoly128 -> BinaryPoly256 using schoolbook (4 CLMUL).
// Schoolbook avoids the Karatsuba recombination overhead (128-bit shifts
// and XORs) at the cost of one extra CLMUL. On ARM, this is faster
// because PMULL is single-cycle but 128-bit shift/extract is multi-cycle.
impl Mul for BinaryPoly128 {
    type Output = BinaryPoly256;

    #[inline]
    fn mul(self, other: Self) -> BinaryPoly256 {
        let a_lo = self.0 as u64;
        let a_hi = (self.0 >> 64) as u64;
        let b_lo = other.0 as u64;
        let b_hi = (other.0 >> 64) as u64;

        // 4 CLMULs: schoolbook
        let t0 = clmul64(a_lo, b_lo); // lo * lo
        let t2 = clmul64(a_hi, b_hi); // hi * hi
        let t1a = clmul64(a_hi, b_lo); // cross term 1
        let t1b = clmul64(a_lo, b_hi); // cross term 2
        let t1 = t1a ^ t1b; // combined middle

        // Assemble 256-bit result: t2:t1:t0
        // lo 128 bits = t0 ^ (t1 << 64)
        // hi 128 bits = t2 ^ (t1 >> 64)
        let lo = t0 ^ ((t1 as u128) << 64);
        let hi = t2 ^ ((t1 >> 64) as u128);

        BinaryPoly256(hi, lo)
    }
}

// Smaller polynomial multiplications (saturate to 64-bit, multiply, truncate)
impl Mul for BinaryPoly8 {
    type Output = BinaryPoly16;

    #[inline(always)]
    fn mul(self, other: Self) -> BinaryPoly16 {
        let result = clmul64(self.0 as u64, other.0 as u64);
        BinaryPoly16(result as u16)
    }
}

impl Mul for BinaryPoly16 {
    type Output = BinaryPoly32;

    #[inline(always)]
    fn mul(self, other: Self) -> BinaryPoly32 {
        let result = clmul64(self.0 as u64, other.0 as u64);
        BinaryPoly32(result as u32)
    }
}

impl Mul for BinaryPoly32 {
    type Output = BinaryPoly64;

    #[inline(always)]
    fn mul(self, other: Self) -> BinaryPoly64 {
        let result = clmul64(self.0 as u64, other.0 as u64);
        BinaryPoly64(result as u64)
    }
}

// Division and extended GCD for polynomials

/// Division with remainder for BinaryPoly8
pub fn divrem8(mut a: BinaryPoly8, b: BinaryPoly8) -> (BinaryPoly8, BinaryPoly8) {
    assert!(b.0 != 0);

    let shift = b.0.leading_zeros();
    let mut q = BinaryPoly8(0);

    let mut bit_pos = BinaryPoly8(1 << 7);
    let mut bit_pos_div = BinaryPoly8(1u8.wrapping_shl(shift));
    let mut b_shifted = BinaryPoly8(b.0.wrapping_shl(shift));
    let mut shift_count = shift as i32;

    while shift_count >= 0 {
        if (a.0 & bit_pos.0) != 0 {
            q = q + bit_pos_div;
            a = a + b_shifted;
        }
        shift_count -= 1;
        b_shifted = b_shifted.shr(1);
        bit_pos = bit_pos.shr(1);
        bit_pos_div = bit_pos_div.shr(1);
    }

    (q, a)
}

/// Division with remainder for BinaryPoly32
pub fn divrem32(mut a: BinaryPoly32, b: BinaryPoly32) -> (BinaryPoly32, BinaryPoly32) {
    assert!(b.0 != 0);

    let shift = b.0.leading_zeros();
    let mut q = BinaryPoly32(0);

    let mut bit_pos = BinaryPoly32(1 << 31);
    let mut bit_pos_div = BinaryPoly32(1 << shift);
    let mut b_shifted = BinaryPoly32(b.0 << shift);
    let mut shift_count = shift as i32;

    while shift_count >= 0 {
        if (a.0 & bit_pos.0) != 0 {
            q = q + bit_pos_div;
            a = a + b_shifted;
        }
        shift_count -= 1;
        b_shifted = b_shifted.shr(1);
        bit_pos = bit_pos.shr(1);
        bit_pos_div = bit_pos_div.shr(1);
    }

    (q, a)
}

/// Division with remainder for BinaryPoly64
pub fn divrem64(mut a: BinaryPoly64, b: BinaryPoly64) -> (BinaryPoly64, BinaryPoly64) {
    assert!(b.0 != 0);

    let shift = b.0.leading_zeros();
    let mut q = BinaryPoly64(0);

    let mut bit_pos = BinaryPoly64(1 << 63);
    let mut bit_pos_div = BinaryPoly64(1 << shift);
    let mut b_shifted = BinaryPoly64(b.0 << shift);
    let mut shift_count = shift as i32;

    while shift_count >= 0 {
        if (a.0 & bit_pos.0) != 0 {
            q = q + bit_pos_div;
            a = a + b_shifted;
        }
        shift_count -= 1;
        b_shifted = b_shifted.shr(1);
        bit_pos = bit_pos.shr(1);
        bit_pos_div = bit_pos_div.shr(1);
    }

    (q, a)
}

/// Division with remainder for BinaryPoly128
pub fn divrem128(mut a: BinaryPoly128, b: BinaryPoly128) -> (BinaryPoly128, BinaryPoly128) {
    assert!(b.0 != 0);

    let shift = b.0.leading_zeros();
    let mut q = BinaryPoly128(0);

    let mut bit_pos = BinaryPoly128(1u128 << 127);
    let mut bit_pos_div = BinaryPoly128(1u128 << shift);
    let mut b_shifted = BinaryPoly128(b.0 << shift);
    let mut shift_count = shift as i32;

    while shift_count >= 0 {
        if (a.0 & bit_pos.0) != 0 {
            q = q + bit_pos_div;
            a = a + b_shifted;
        }
        shift_count -= 1;
        b_shifted = b_shifted.shr(1);
        bit_pos = bit_pos.shr(1);
        bit_pos_div = bit_pos_div.shr(1);
    }

    (q, a)
}

/// Extended GCD: returns (gcd, t, s) such that t*a + s*b = gcd
pub fn egcd8(r1: BinaryPoly8, r2: BinaryPoly8) -> (BinaryPoly8, BinaryPoly8, BinaryPoly8) {
    if r2.0 == 0 {
        assert!(r1.0 != 0);
        return (r1, BinaryPoly8(1), BinaryPoly8(0));
    }

    let (q, r3) = divrem8(r1, r2);
    let (g, t, s) = egcd8(r2, r3);
    let qs = (q * s).0 as u8;
    (g, s, BinaryPoly8(qs ^ t.0))
}

pub fn egcd32(r1: BinaryPoly32, r2: BinaryPoly32) -> (BinaryPoly32, BinaryPoly32, BinaryPoly32) {
    if r2.0 == 0 {
        assert!(r1.0 != 0);
        return (r1, BinaryPoly32(1), BinaryPoly32(0));
    }

    let (q, r3) = divrem32(r1, r2);
    let (g, t, s) = egcd32(r2, r3);
    let qs = (q * s).0 as u32;
    (g, s, BinaryPoly32(qs ^ t.0))
}

pub fn egcd64(r1: BinaryPoly64, r2: BinaryPoly64) -> (BinaryPoly64, BinaryPoly64, BinaryPoly64) {
    if r2.0 == 0 {
        assert!(r1.0 != 0);
        return (r1, BinaryPoly64(1), BinaryPoly64(0));
    }

    let (q, r3) = divrem64(r1, r2);
    let (g, t, s) = egcd64(r2, r3);
    let qs = (q * s).0 as u64;
    (g, s, BinaryPoly64(qs ^ t.0))
}

pub fn egcd128(
    r1: BinaryPoly128,
    r2: BinaryPoly128,
) -> (BinaryPoly128, BinaryPoly128, BinaryPoly128) {
    if r2.0 == 0 {
        assert!(r1.0 != 0);
        return (r1, BinaryPoly128(1), BinaryPoly128(0));
    }

    let (q, r3) = divrem128(r1, r2);
    let (g, t, s) = egcd128(r2, r3);
    // q * s gives BinaryPoly256, we need to extract the lower 128 bits
    let qs_full = q * s;
    let qs = qs_full.1 as u128; // lower 128 bits
    (g, s, BinaryPoly128(qs ^ t.0))
}

// ============================================================================
// Binary Field Element Types (Field elements after reduction)
// ============================================================================

/// Binary field element with 8 bits (GF(2^8))
/// Irreducible polynomial: x^8 + x^4 + x^3 + x + 1 (AES/Rijndael)
#[derive(Copy, Clone, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct BinaryElem8(pub BinaryPoly8);

/// Binary field element with 32 bits (GF(2^32))
/// Irreducible polynomial: x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1
/// = 1 | (1<<3) | (1<<4) | (1<<7) | (1<<9) | (1<<15) = 0x8399
#[derive(Copy, Clone, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct BinaryElem32(pub BinaryPoly32);

/// Binary field element with 128 bits (GF(2^128))
/// Irreducible polynomial: x^128 + x^7 + x^2 + x + 1 = 0x87 (AES polynomial)
#[derive(Copy, Clone, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct BinaryElem128(pub BinaryPoly128);

impl std::fmt::Debug for BinaryElem8 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BinaryElem8({})", self.0 .0)
    }
}

impl std::fmt::Debug for BinaryElem32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BinaryElem32({})", self.0 .0)
    }
}

impl std::fmt::Debug for BinaryElem128 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BinaryElem128({})", self.0 .0)
    }
}

// Irreducible polynomials
pub const IRREDUCIBLE_8: u8 = 0x1B; // x^8 + x^4 + x^3 + x + 1 (AES/Rijndael)
pub const IRREDUCIBLE_32: u32 = 0b11001 | (1 << 7) | (1 << 9) | (1 << 15); // x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1
pub const IRREDUCIBLE_128: u128 = 0b10000111; // x^128 + x^7 + x^2 + x + 1

/// Modular reduction for BinaryPoly16 -> BinaryElem8
///
/// Reduces a 16-bit carry-less product modulo x^8 + x^4 + x^3 + x + 1.
/// Uses Barrett-style single-pass folding: the overflow from hi * R_low
/// is pre-folded into tmp, so the correct result is in the low 8 bits.
#[inline]
pub fn mod_irreducible_8(a: BinaryPoly16) -> BinaryElem8 {
    // x^8 + x^4 + x^3 + x + 1, bits at {0, 1, 3, 4}
    let val = a.0;

    let hi = val >> 8;
    let lo = val & 0xFF;

    // tmp = hi with overflow bits pre-folded
    let mut tmp = hi;
    tmp ^= hi >> 4; // 8-4: bits that overflow through x^4 shift
    tmp ^= hi >> 5; // 8-3: bits that overflow through x^3 shift
    tmp ^= hi >> 7; // 8-1: bits that overflow through x^1 shift

    // res = lo + tmp * (x^4 + x^3 + x + 1); low 8 bits are the correct result
    let res = lo ^ tmp ^ (tmp << 4) ^ (tmp << 3) ^ (tmp << 1);

    BinaryElem8(BinaryPoly8(res as u8))
}

/// Modular reduction for BinaryPoly64 -> BinaryElem32
#[inline]
pub fn mod_irreducible_32(a: BinaryPoly64) -> BinaryElem32 {
    let (hi, lo) = a.split();

    // Irreducible: x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1
    // Bits set at: 0, 3, 4, 7, 9, 15
    let hi_val = hi.0;
    let lo_val = lo.0;

    // tmp = hi + (hi >> (32-15)) + (hi >> (32-9)) + (hi >> (32-7)) + (hi >> (32-4)) + (hi >> (32-3))
    let mut tmp = hi_val;
    tmp ^= hi_val >> 17; // 32-15
    tmp ^= hi_val >> 23; // 32-9
    tmp ^= hi_val >> 25; // 32-7
    tmp ^= hi_val >> 28; // 32-4
    tmp ^= hi_val >> 29; // 32-3

    // res = lo + tmp + (tmp << 15) + (tmp << 9) + (tmp << 7) + (tmp << 4) + (tmp << 3)
    let mut res = lo_val;
    res ^= tmp;
    res ^= tmp << 15;
    res ^= tmp << 9;
    res ^= tmp << 7;
    res ^= tmp << 4;
    res ^= tmp << 3;

    BinaryElem32(BinaryPoly32(res))
}

/// SIMD batched modular reduction for 4 BinaryPoly64 values -> 4 BinaryElem32 values (x86_64 SSE2)
///
/// Takes hi and lo halves of 4 products packed into __m128i registers and performs
/// the same reduction as `mod_irreducible_32` on all 4 lanes simultaneously.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
pub unsafe fn simd_mod_irreducible_32_x4(
    hi: std::arch::x86_64::__m128i,
    lo: std::arch::x86_64::__m128i,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;

    // Irreducible: x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1
    // tmp = hi ^ (hi >> 17) ^ (hi >> 23) ^ (hi >> 25) ^ (hi >> 28) ^ (hi >> 29)
    let mut tmp = hi;
    tmp = _mm_xor_si128(tmp, _mm_srli_epi32(hi, 17));
    tmp = _mm_xor_si128(tmp, _mm_srli_epi32(hi, 23));
    tmp = _mm_xor_si128(tmp, _mm_srli_epi32(hi, 25));
    tmp = _mm_xor_si128(tmp, _mm_srli_epi32(hi, 28));
    tmp = _mm_xor_si128(tmp, _mm_srli_epi32(hi, 29));

    // res = lo ^ tmp ^ (tmp << 15) ^ (tmp << 9) ^ (tmp << 7) ^ (tmp << 4) ^ (tmp << 3)
    let mut res = _mm_xor_si128(lo, tmp);
    res = _mm_xor_si128(res, _mm_slli_epi32(tmp, 15));
    res = _mm_xor_si128(res, _mm_slli_epi32(tmp, 9));
    res = _mm_xor_si128(res, _mm_slli_epi32(tmp, 7));
    res = _mm_xor_si128(res, _mm_slli_epi32(tmp, 4));
    res = _mm_xor_si128(res, _mm_slli_epi32(tmp, 3));

    res
}

/// SIMD batched modular reduction for 4 BinaryPoly64 values -> 4 BinaryElem32 values (aarch64 NEON)
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn simd_mod_irreducible_32_x4(
    hi: std::arch::aarch64::uint32x4_t,
    lo: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::*;

    // tmp = hi ^ (hi >> 17) ^ (hi >> 23) ^ (hi >> 25) ^ (hi >> 28) ^ (hi >> 29)
    let mut tmp = hi;
    tmp = veorq_u32(tmp, vshrq_n_u32(hi, 17));
    tmp = veorq_u32(tmp, vshrq_n_u32(hi, 23));
    tmp = veorq_u32(tmp, vshrq_n_u32(hi, 25));
    tmp = veorq_u32(tmp, vshrq_n_u32(hi, 28));
    tmp = veorq_u32(tmp, vshrq_n_u32(hi, 29));

    // res = lo ^ tmp ^ (tmp << 15) ^ (tmp << 9) ^ (tmp << 7) ^ (tmp << 4) ^ (tmp << 3)
    let mut res = veorq_u32(lo, tmp);
    res = veorq_u32(res, vshlq_n_u32(tmp, 15));
    res = veorq_u32(res, vshlq_n_u32(tmp, 9));
    res = veorq_u32(res, vshlq_n_u32(tmp, 7));
    res = veorq_u32(res, vshlq_n_u32(tmp, 4));
    res = veorq_u32(res, vshlq_n_u32(tmp, 3));

    res
}

/// Full GF(2^128) multiply staying in NEON registers on aarch64.
/// Avoids costly NEON↔GP register file crossings that occur when going through u128.
/// Schoolbook 4×PMULL + 2×PMULL reduction, all in NEON.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn mul_gf128_neon(a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
    use std::arch::aarch64::*;
    unsafe {
        let a_val = a.0 .0;
        let b_val = b.0 .0;

        // Load as NEON registers
        let a_reg: uint64x2_t = std::mem::transmute(a_val);
        let b_reg: uint64x2_t = std::mem::transmute(b_val);

        // Extract 64-bit halves (stays in NEON register file)
        let a_lo = vgetq_lane_u64(a_reg, 0);
        let a_hi = vgetq_lane_u64(a_reg, 1);
        let b_lo = vgetq_lane_u64(b_reg, 0);
        let b_hi = vgetq_lane_u64(b_reg, 1);

        // 4 PMULLs (schoolbook), results stay as poly128_t → reinterpret to uint64x2
        let t0: uint64x2_t = vreinterpretq_u64_p128(vmull_p64(a_lo, b_lo));
        let t2: uint64x2_t = vreinterpretq_u64_p128(vmull_p64(a_hi, b_hi));
        let t1a: uint64x2_t = vreinterpretq_u64_p128(vmull_p64(a_hi, b_lo));
        let t1b: uint64x2_t = vreinterpretq_u64_p128(vmull_p64(a_lo, b_hi));
        let t1 = veorq_u64(t1a, t1b);

        // Reduction step 1: fold t2 into t1
        // t1 ^= (t2_lo << 64) ^ pmull(t2_hi, poly)
        let t2_lo = vgetq_lane_u64(t2, 0);
        let t2_hi = vgetq_lane_u64(t2, 1);
        let t2_shifted: uint64x2_t = vsetq_lane_u64(t2_lo, vdupq_n_u64(0), 1);
        let t2_reduced: uint64x2_t = vreinterpretq_u64_p128(vmull_p64(t2_hi, 0x87));
        let t1 = veorq_u64(veorq_u64(t1, t2_shifted), t2_reduced);

        // Reduction step 2: fold t1 into t0
        let t1_lo = vgetq_lane_u64(t1, 0);
        let t1_hi = vgetq_lane_u64(t1, 1);
        let t1_shifted: uint64x2_t = vsetq_lane_u64(t1_lo, vdupq_n_u64(0), 1);
        let t1_reduced: uint64x2_t = vreinterpretq_u64_p128(vmull_p64(t1_hi, 0x87));
        let result = veorq_u64(veorq_u64(t0, t1_shifted), t1_reduced);

        BinaryElem128(BinaryPoly128(std::mem::transmute(result)))
    }
}

/// CLMUL-based modular reduction for BinaryPoly256 -> BinaryElem128.
/// Uses clmul64 with the polynomial 0x87 instead of 128-bit shifts.
#[inline]
pub fn mod_irreducible_128(a: BinaryPoly256) -> BinaryElem128 {
    // The 256-bit value from Karatsuba is (hi, lo) = (a.0, a.1).
    // hi contains bits [128..255], lo contains bits [0..127].
    // We fold hi into lo using two CLMUL-based reduction steps.
    let poly: u64 = 0x87;
    let hi = a.0;
    let lo = a.1;

    // Step 1: fold the upper 64 bits of hi (bits [192..255])
    let hi_hi = (hi >> 64) as u64;
    let hi_lo = hi as u64;
    // Reduce: mid = (hi_lo << 64) ^ clmul(hi_hi, poly)
    let mut mid = (hi_lo as u128) << 64;
    mid ^= clmul64(hi_hi, poly);

    // Step 2: fold mid (which now has bits in [0..135]) into lo
    // mid may have bits above 127 from the (hi_lo << 64), so reduce again
    let mid_hi = (mid >> 64) as u64;
    let mid_lo = mid as u64;
    let mut result = lo;
    result ^= (mid_lo as u128) << 64;
    result ^= clmul64(mid_hi, poly);

    BinaryElem128(BinaryPoly128(result))
}

/// Fast GF(2^128) multiply using the GHASH algorithm: schoolbook 4×CLMUL +
/// 2×CLMUL reduction. Avoids 128-bit shifts entirely.
///
/// Based on the GHASH reduction (binius/Intel/ARM): reduces using
/// clmul64 with the polynomial constant 0x87 instead of Barrett shifts.
#[inline]
pub fn mul_ghash_128(x: BinaryElem128, y: BinaryElem128) -> BinaryElem128 {
    let poly: u64 = 0x87;

    let x_val = x.0 .0;
    let y_val = y.0 .0;
    let x_lo = x_val as u64;
    let x_hi = (x_val >> 64) as u64;
    let y_lo = y_val as u64;
    let y_hi = (y_val >> 64) as u64;

    // Schoolbook: 4 CLMULs
    let t0 = clmul64(x_lo, y_lo); // x.lo * y.lo
    let t2 = clmul64(x_hi, y_hi); // x.hi * y.hi
    let t1a = clmul64(x_hi, y_lo); // x.hi * y.lo
    let t1b = clmul64(x_lo, y_hi); // x.lo * y.hi
    let mut t1 = t1a ^ t1b; // combined middle

    // Reduction step 1: fold t2 into t1
    // t1 ^= (t2 << 64) ^ clmul(t2_hi, poly)
    let t2_hi = (t2 >> 64) as u64;
    let t2_lo = t2 as u64;
    t1 ^= (t2_lo as u128) << 64;
    t1 ^= clmul64(t2_hi, poly);

    // Reduction step 2: fold t1 into t0
    // t0 ^= (t1 << 64) ^ clmul(t1_hi, poly)
    let t1_hi = (t1 >> 64) as u64;
    let t1_lo = t1 as u64;
    let mut result = t0;
    result ^= (t1_lo as u128) << 64;
    result ^= clmul64(t1_hi, poly);

    BinaryElem128(BinaryPoly128(result))
}

// Implement field operations for BinaryElem types

macro_rules! impl_binary_elem {
    ($elem:ty, $poly:ident, $prim:ty, $double_poly:ty, $mod_fn:ident, $divrem_fn:ident, $egcd_fn:ident, $irr:expr, $bits:expr) => {
        impl Add for $elem {
            type Output = Self;
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                Self(self.0 + other.0)
            }
        }

        impl AddAssign for $elem {
            #[inline(always)]
            fn add_assign(&mut self, other: Self) {
                self.0 += other.0;
            }
        }

        impl Sub for $elem {
            type Output = Self;
            #[inline(always)]
            fn sub(self, other: Self) -> Self {
                // In characteristic 2, subtraction is the same as addition
                self + other
            }
        }

        impl SubAssign for $elem {
            #[inline(always)]
            fn sub_assign(&mut self, other: Self) {
                *self += other;
            }
        }

        impl Mul for $elem {
            type Output = Self;
            #[inline]
            fn mul(self, other: Self) -> Self {
                // On aarch64, use the NEON-native multiply for BinaryElem128
                // to avoid costly NEON↔GP register file crossings.
                #[cfg(target_arch = "aarch64")]
                if $bits == 128 {
                    let result = mul_gf128_neon(
                        unsafe { *(&self as *const Self as *const BinaryElem128) },
                        unsafe { *(&other as *const Self as *const BinaryElem128) },
                    );
                    return unsafe { *(&result as *const BinaryElem128 as *const Self) };
                }
                let product: $double_poly = self.0 * other.0;
                $mod_fn(product)
            }
        }

        impl MulAssign for $elem {
            #[inline]
            fn mul_assign(&mut self, other: Self) {
                *self = *self * other;
            }
        }

        impl $elem {
            /// Divides the irreducible polynomial by a.
            /// Returns (quotient, remainder) of irreducible / a
            fn div_irreducible(a: Self) -> ($poly, $poly) {
                assert!(a.0 .0 != 0, "Cannot divide by zero");

                let shift = (a.0 .0.leading_zeros() + 1) as u32;
                let q0 = <$poly>::from(1).shl(shift);
                let r0 = <$poly>::from($irr) + a.0.shl(shift);

                let (q, r) = $divrem_fn(r0, a.0);
                (q0 + q, r)
            }
        }

        impl BinaryElem for $elem {
            fn zero() -> Self {
                Self(<$poly>::default())
            }

            fn one() -> Self {
                Self(<$poly>::from(1))
            }

            fn inv(&self) -> Self {
                assert!(self.0 .0 != 0, "Cannot invert zero");

                let (q, r) = Self::div_irreducible(*self);
                let (_, t, s) = $egcd_fn(self.0, r);

                // Result is (t - s*q) mod irreducible
                // But since we're in GF(2), subtraction is addition
                let sq = (s * q);
                // Need to extract lower bits
                let sq_reduced = $mod_fn(sq);
                Self(t) + sq_reduced
            }

            fn to_u128(&self) -> u128 {
                self.0 .0 as u128
            }

            fn from_u128(v: u128) -> Self {
                let mask: u128 = if $bits == 128 {
                    !0u128
                } else {
                    (1u128 << $bits) - 1
                };
                let truncated: $prim = (v & mask) as $prim;
                Self($poly(truncated))
            }

            fn bit_size() -> usize {
                $bits
            }

            #[inline(always)]
            fn mul_unreduced(a: Self, b: Self) -> (u128, u128) {
                let product = a.0 * b.0;
                // For 128-bit: product is BinaryPoly256(hi, lo)
                // For smaller: product fits in ≤128 bits, hi=0
                if $bits == 128 {
                    // Safety: BinaryPoly256 is (u128, u128) = (hi, lo)
                    let ptr = &product as *const _ as *const [u128; 2];
                    let [hi, lo] = unsafe { *ptr };
                    (hi, lo)
                } else {
                    (0u128, product.0 as u128)
                }
            }

            #[inline(always)]
            fn reduce_unreduced(lo: u128, hi: u128) -> Self {
                if $bits == 128 {
                    mod_irreducible_128(BinaryPoly256(hi, lo));
                    unsafe {
                        *(&mod_irreducible_128(BinaryPoly256(hi, lo)) as *const _ as *const Self)
                    }
                } else if $bits == 32 {
                    let result = mod_irreducible_32(BinaryPoly64(lo as u64));
                    unsafe { *(&result as *const _ as *const Self) }
                } else {
                    // BinaryElem8: 16-bit unreduced product
                    let result = mod_irreducible_8(BinaryPoly16(lo as u16));
                    unsafe { *(&result as *const _ as *const Self) }
                }
            }

            #[inline(always)]
            fn mul_by_x(self) -> Self {
                let v = self.0 .0;
                let top_bit = (v >> ($bits - 1)) & 1;
                let shifted = v << 1;
                let reduce = top_bit.wrapping_neg() & $irr;
                Self($poly(shifted ^ reduce))
            }
        }

        impl Distribution<$elem> for StandardUniform {
            fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> $elem {
                <$elem>::from_u128(rng.random())
            }
        }

        impl From<u64> for $elem {
            fn from(v: u64) -> Self {
                Self::from_u128(v as u128)
            }
        }

        impl From<u32> for $elem {
            fn from(v: u32) -> Self {
                Self::from_u128(v as u128)
            }
        }

        impl std::iter::Sum for $elem {
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::zero(), |acc, x| acc + x)
            }
        }
    };
}

// Implement From for polynomial types
impl From<u8> for BinaryPoly8 {
    fn from(v: u8) -> Self {
        Self(v)
    }
}
impl From<u16> for BinaryPoly16 {
    fn from(v: u16) -> Self {
        Self(v)
    }
}
impl From<u32> for BinaryPoly32 {
    fn from(v: u32) -> Self {
        Self(v)
    }
}
impl From<u64> for BinaryPoly64 {
    fn from(v: u64) -> Self {
        Self(v)
    }
}
impl From<u128> for BinaryPoly128 {
    fn from(v: u128) -> Self {
        Self(v)
    }
}

impl_binary_elem!(
    BinaryElem8,
    BinaryPoly8,
    u8,
    BinaryPoly16,
    mod_irreducible_8,
    divrem8,
    egcd8,
    IRREDUCIBLE_8,
    8
);
impl_binary_elem!(
    BinaryElem32,
    BinaryPoly32,
    u32,
    BinaryPoly64,
    mod_irreducible_32,
    divrem32,
    egcd32,
    IRREDUCIBLE_32,
    32
);
impl_binary_elem!(
    BinaryElem128,
    BinaryPoly128,
    u128,
    BinaryPoly256,
    mod_irreducible_128,
    divrem128,
    egcd128,
    IRREDUCIBLE_128,
    128
);

// ============================================================================
// Field extension embeddings (BinaryElem32 -> BinaryElem128)
// ============================================================================

/// Beta value for embedding BinaryElem32 into BinaryElem128
const BETA_32: u128 = 23246355947528323030879441634950214446u128;

/// Precomputed powers of beta for BinaryElem32 → BinaryElem128 embedding.
/// Cached in a OnceLock to avoid recomputing 32 multiplications per embed call.
fn beta_powers_32() -> &'static [BinaryElem128; 32] {
    use std::sync::OnceLock;
    static POWERS: OnceLock<[BinaryElem128; 32]> = OnceLock::new();
    POWERS.get_or_init(|| {
        let beta = BinaryElem128(BinaryPoly128(BETA_32));
        let mut powers = [BinaryElem128::zero(); 32];
        powers[0] = BinaryElem128::one();
        for i in 1..32 {
            powers[i] = powers[i - 1] * beta;
        }
        powers
    })
}

/// Byte LUT for embedding: for each of 4 bytes (8 bits), precompute
/// all 256 possible XOR combinations of the corresponding beta powers.
/// 4 lookups instead of 8 nibble lookups. Table size: 4 × 256 × 16 = 16 KB (fits L1).
pub fn embed_byte_lut() -> &'static [[u128; 256]; 4] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[[u128; 256]; 4]> = OnceLock::new();
    LUT.get_or_init(|| {
        let powers = beta_powers_32();
        let mut lut = [[0u128; 256]; 4];
        for byte_idx in 0..4 {
            for bits in 0u32..256 {
                let mut val = 0u128;
                for b in 0..8 {
                    if (bits >> b) & 1 == 1 {
                        val ^= (powers[byte_idx * 8 + b]).0 .0;
                    }
                }
                lut[byte_idx][bits as usize] = val;
            }
        }
        lut
    })
}

/// Embed BinaryElem32 → BinaryElem128 using byte LUT (4 lookups).
#[inline]
pub fn embed_byte(x: BinaryElem32) -> BinaryElem128 {
    let lut = embed_byte_lut();
    let bits = x.0 .0;
    let result = lut[0][(bits & 0xFF) as usize]
        ^ lut[1][((bits >> 8) & 0xFF) as usize]
        ^ lut[2][((bits >> 16) & 0xFF) as usize]
        ^ lut[3][((bits >> 24) & 0xFF) as usize];
    BinaryElem128(BinaryPoly128(result))
}

impl From<BinaryElem32> for BinaryElem128 {
    #[inline]
    fn from(x: BinaryElem32) -> Self {
        embed_byte(x)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    #[test]
    fn test_addition_identity() {
        let mut rng = rand::rng();

        for _ in 0..100 {
            let z: BinaryElem8 = rng.random();
            assert_eq!(z + z, BinaryElem8::zero());
            assert_eq!(z + BinaryElem8::zero(), z);

            let b: BinaryElem32 = rng.random();
            assert_eq!(b + b, BinaryElem32::zero());
            assert_eq!(b + BinaryElem32::zero(), b);

            let d: BinaryElem128 = rng.random();
            assert_eq!(d + d, BinaryElem128::zero());
            assert_eq!(d + BinaryElem128::zero(), d);
        }
    }

    #[test]
    fn test_multiplication_identity() {
        let mut rng = rand::rng();

        for _ in 0..100 {
            let z: BinaryElem8 = rng.random();
            assert_eq!(z * BinaryElem8::one(), z);
            assert_eq!(z * BinaryElem8::zero(), BinaryElem8::zero());

            let b: BinaryElem32 = rng.random();
            assert_eq!(b * BinaryElem32::one(), b);
            assert_eq!(b * BinaryElem32::zero(), BinaryElem32::zero());

            let d: BinaryElem128 = rng.random();
            assert_eq!(d * BinaryElem128::one(), d);
            assert_eq!(d * BinaryElem128::zero(), BinaryElem128::zero());
        }
    }

    #[test]
    fn test_inversion() {
        let mut rng = rand::rng();

        for _ in 0..100 {
            let z: BinaryElem8 = rng.random();
            if z != BinaryElem8::zero() {
                assert_eq!(z * z.inv(), BinaryElem8::one());
            }

            let b: BinaryElem32 = rng.random();
            if b != BinaryElem32::zero() {
                assert_eq!(b * b.inv(), BinaryElem32::one());
            }

            let d: BinaryElem128 = rng.random();
            if d != BinaryElem128::zero() {
                assert_eq!(d * d.inv(), BinaryElem128::one());
            }
        }
    }

    #[test]
    fn test_power() {
        let mut rng = rand::rng();

        for _ in 0..100 {
            let z: BinaryElem8 = rng.random();
            assert_eq!(z.pow(1), z);

            if z != BinaryElem8::zero() {
                assert_eq!(z.pow(0), BinaryElem8::one());
                // Fermat's little theorem: a^(2^8) = a in GF(2^8)
                assert_eq!(z.pow(1 << 8), z);
                assert_eq!(z.pow((1 << 8) - 2) * z, BinaryElem8::one());
            }
        }

        for _ in 0..100 {
            let b: BinaryElem32 = rng.random();
            assert_eq!(b.pow(0), BinaryElem32::one());
            assert_eq!(b.pow(1), b);

            if b != BinaryElem32::zero() {
                // a^(2^32 - 1) = 1
                assert_eq!(b.pow((1u64 << 32) - 1), BinaryElem32::one());
            }
        }
    }

    #[test]
    fn test_embedding() {
        let mut rng = rand::rng();

        for _ in 0..100 {
            let b: BinaryElem32 = rng.random();
            let b_128: BinaryElem128 = b.into();

            // Check that b_128^(2^32) = b_128
            assert_eq!(b_128.pow(1u64 << 32), b_128);
        }
    }

    #[test]
    fn test_embedding_preserves_operations() {
        let mut rng = rand::rng();

        for _ in 0..100 {
            let a: BinaryElem32 = rng.random();
            let b: BinaryElem32 = rng.random();

            let a_128: BinaryElem128 = a.into();
            let b_128: BinaryElem128 = b.into();
            let sum_128: BinaryElem128 = (a + b).into();
            let prod_128: BinaryElem128 = (a * b).into();

            assert_eq!(a_128 + b_128, sum_128);
            assert_eq!(a_128 * b_128, prod_128);
        }
    }
}
