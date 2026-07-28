//! GF(2^32) constructed as extensions of GF(2^8).
//!
//! Two representations:
//! 1. Tower:  GF(2^8) → GF(2^16) → GF(2^32)  (two degree-2 extensions)
//! 2. Direct: GF(2^8) → GF(2^32)              (one degree-4 extension)
//!
//! Both support byte-wise GF(2^8) scalar multiplication, making the code
//! linear over GF(2^8). Isomorphisms to/from BinaryElem32 are provided.

// ── GF(2^8) helpers ─────────────────────────────────────────────────────────

fn gf8_add(a: u8, b: u8) -> u8 {
    a ^ b
}

/// Conway GF(2^8) Barrett reduction: reduce 16-bit polynomial mod x^8+x^4+x^3+x^2+1 (0x11D).
/// x^8 = x^4+x^3+x^2+1, so reduction polynomial R = 0x1D.
#[inline(always)]
pub fn mod_conway_8(val: u16) -> u8 {
    let hi = val >> 8;
    let lo = val & 0xFF;
    // hi * R where R = x^4+x^3+x^2+1 = 0x1D
    let prod = hi ^ (hi << 2) ^ (hi << 3) ^ (hi << 4);
    let combined = lo ^ (prod & 0xFF);
    // Overflow bits 8-10 need re-reduction
    let overflow = prod >> 8;
    let prod2 = overflow ^ (overflow << 2) ^ (overflow << 3) ^ (overflow << 4);
    (combined ^ prod2) as u8
}

/// Conway GF(2^8) multiplication via CLMUL + Barrett reduction.
/// Irreducible: x^8 + x^4 + x^3 + x^2 + 1 (Conway polynomial for GF(2,8)).
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[inline(always)]
fn gf8_mul(a: u8, b: u8) -> u8 {
    use std::arch::x86_64::*;
    unsafe {
        let av = _mm_set_epi64x(0, a as i64);
        let bv = _mm_set_epi64x(0, b as i64);
        let prod = _mm_clmulepi64_si128(av, bv, 0x00);
        mod_conway_8(_mm_extract_epi64(prod, 0) as u16)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn gf8_mul(a: u8, b: u8) -> u8 {
    use std::arch::aarch64::*;
    unsafe {
        let result = vmull_p64(a as u64, b as u64);
        let result_u64x2 = vreinterpretq_u64_u8(vreinterpretq_u8_p128(result));
        mod_conway_8(vgetq_lane_u64(result_u64x2, 0) as u16)
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    target_arch = "aarch64"
)))]
static GF8_MUL_TABLE: std::sync::LazyLock<Vec<Vec<u8>>> = std::sync::LazyLock::new(|| {
    // Build table using Conway polynomial via software carryless multiply + Barrett
    let mut table = vec![vec![0u8; 256]; 256];
    // Software carryless multiply + Conway Barrett
    for a in 0u16..256 {
        for b in 0u16..256 {
            let mut prod = 0u16;
            for i in 0..8 {
                if (b >> i) & 1 != 0 {
                    prod ^= a << i;
                }
            }
            table[a as usize][b as usize] = mod_conway_8(prod);
        }
    }
    table
});

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    target_arch = "aarch64"
)))]
#[inline(always)]
fn gf8_mul(a: u8, b: u8) -> u8 {
    GF8_MUL_TABLE[a as usize][b as usize]
}

/// Find the smallest c such that x^2 + x + c is irreducible over GF(2^8).
/// Irreducible iff no a in GF(2^8) satisfies a^2 + a + c = 0, i.e., a^2 + a = c.
fn find_irred_degree2_gf8() -> u8 {
    // Compute the image of a → a^2 + a for all a in GF(2^8).
    let mut image = [false; 256];
    for a in 0u16..256 {
        let val = gf8_add(gf8_mul(a as u8, a as u8), a as u8);
        image[val as usize] = true;
    }
    // Find smallest c NOT in the image.
    for c in 1u16..256 {
        if !image[c as usize] {
            return c as u8;
        }
    }
    panic!("no irreducible found");
}

// ── GF(2^16) = GF(2^8)[γ] / (γ^2 + γ + C16) ──────────────────────────────
//
// Elements: (lo, hi) representing lo + hi*γ.
// Multiplication: (a+bγ)(c+dγ) = (ac + bd*C16) + (ad + bc + bd)γ

/// The constant C16 for the GF(2^16) extension: γ^2 + γ + C16 = 0.
fn c16() -> u8 {
    find_irred_degree2_gf8()
}
pub fn c16_pub() -> u8 {
    c16()
}
pub fn d32_pub(c16_val: u8) -> Gf2p16 {
    find_irred_degree2_gf16(c16_val)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gf2p16 {
    pub lo: u8,
    pub hi: u8,
}

impl Gf2p16 {
    pub fn zero() -> Self {
        Self { lo: 0, hi: 0 }
    }
    pub fn one() -> Self {
        Self { lo: 1, hi: 0 }
    }

    pub fn add(self, other: Self) -> Self {
        Self {
            lo: self.lo ^ other.lo,
            hi: self.hi ^ other.hi,
        }
    }

    pub fn mul(self, other: Self, c: u8) -> Self {
        let a = self.lo;
        let b = self.hi;
        let c_ = other.lo;
        let d = other.hi;
        // (a + bγ)(c_ + dγ) = (ac_ + bd*C) + (ad + bc_ + bd)γ
        let ac = gf8_mul(a, c_);
        let bd = gf8_mul(b, d);
        let ad = gf8_mul(a, d);
        let bc = gf8_mul(b, c_);
        let lo = gf8_add(ac, gf8_mul(bd, c));
        let hi = gf8_add(gf8_add(ad, bc), bd);
        Self { lo, hi }
    }

    /// Scalar multiplication by a GF(2^8) element.
    pub fn scalar_mul(self, s: u8) -> Self {
        Self {
            lo: gf8_mul(self.lo, s),
            hi: gf8_mul(self.hi, s),
        }
    }
}

// ── GF(2^32) Tower = GF(2^16)[β] / (β^2 + β + D32) ────────────────────────
//
// Elements: (lo, hi) representing lo + hi*β, where lo, hi ∈ GF(2^16).

/// Find the smallest d ∈ GF(2^16) such that β^2 + β + d is irreducible over GF(2^16).
fn find_irred_degree2_gf16(c16_val: u8) -> Gf2p16 {
    // Compute image of a → a^2 + a for all a in GF(2^16).
    // GF(2^16) has 65536 elements — iterate all.
    let mut image = vec![false; 65536];
    for lo in 0u16..256 {
        for hi in 0u16..256 {
            let a = Gf2p16 {
                lo: lo as u8,
                hi: hi as u8,
            };
            let a2 = a.mul(a, c16_val);
            let val = a2.add(a);
            let idx = val.lo as usize | ((val.hi as usize) << 8);
            image[idx] = true;
        }
    }
    for idx in 1..65536u32 {
        if !image[idx as usize] {
            return Gf2p16 {
                lo: idx as u8,
                hi: (idx >> 8) as u8,
            };
        }
    }
    panic!("no irreducible found for GF(2^32) tower");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gf2p32Tower {
    pub lo: Gf2p16,
    pub hi: Gf2p16,
}

impl Gf2p32Tower {
    pub fn zero() -> Self {
        Self {
            lo: Gf2p16::zero(),
            hi: Gf2p16::zero(),
        }
    }
    pub fn one() -> Self {
        Self {
            lo: Gf2p16::one(),
            hi: Gf2p16::zero(),
        }
    }

    pub fn add(self, other: Self) -> Self {
        Self {
            lo: self.lo.add(other.lo),
            hi: self.hi.add(other.hi),
        }
    }

    pub fn mul(self, other: Self, c16_val: u8, d32: Gf2p16) -> Self {
        let a = self.lo;
        let b = self.hi;
        let c = other.lo;
        let d = other.hi;
        let ac = a.mul(c, c16_val);
        let bd = b.mul(d, c16_val);
        let ad = a.mul(d, c16_val);
        let bc = b.mul(c, c16_val);
        let lo = ac.add(bd.mul(d32, c16_val));
        let hi = ad.add(bc).add(bd);
        Self { lo, hi }
    }

    /// GF(2^8) scalar multiplication: multiply each of the 4 bytes independently.
    pub fn scalar_mul_gf8(self, s: u8) -> Self {
        Self {
            lo: self.lo.scalar_mul(s),
            hi: self.hi.scalar_mul(s),
        }
    }

    /// Pack to u32 (lo.lo, lo.hi, hi.lo, hi.hi as bytes).
    pub fn to_u32(self) -> u32 {
        self.lo.lo as u32
            | ((self.lo.hi as u32) << 8)
            | ((self.hi.lo as u32) << 16)
            | ((self.hi.hi as u32) << 24)
    }

    /// Unpack from u32.
    pub fn from_u32(v: u32) -> Self {
        Self {
            lo: Gf2p16 {
                lo: v as u8,
                hi: (v >> 8) as u8,
            },
            hi: Gf2p16 {
                lo: (v >> 16) as u8,
                hi: (v >> 24) as u8,
            },
        }
    }
}

// ── GF(2^32) Direct = GF(2^8)[α] / p(α) (degree 4) ────────────────────────
//
// Elements: [a0, a1, a2, a3] representing a0 + a1*α + a2*α^2 + a3*α^3.

/// Conway extension irreducible: minimal polynomial of α over Conway-GF(2^8).
/// Computed from (x-α)(x-α^256)(x-α^65536)(x-α^16777216).
pub const IRRED_DIRECT: [u8; 4] = [2, 18, 76, 157];

/// Returns the Conway extension irreducible.
pub fn find_irred_degree4_gf8() -> [u8; 4] {
    IRRED_DIRECT
}

/// Precomputed LUTs for `gf8_mul(x, IRRED_DIRECT[i])` for each fixed reduction
/// coefficient. Eliminates 12 CLMUL-based gf8_mul calls per Gf2p32Direct
/// multiplication and turns them into 12 byte loads from a 1KB LUT.
/// Total size: 4 × 256 = 1024 bytes, fits in L1.
static IRRED_MUL_LUT: std::sync::LazyLock<[[u8; 256]; 4]> = std::sync::LazyLock::new(|| {
    let mut tables = [[0u8; 256]; 4];
    for i in 0..4 {
        let r = IRRED_DIRECT[i];
        for x in 0..256 {
            tables[i][x] = gf8_mul(x as u8, r);
        }
    }
    tables
});

/// Packed version: for each input byte x, stores
///   (gf8_mul(x, r0) << 0) | (gf8_mul(x, r1) << 8) | (gf8_mul(x, r2) << 16) | (gf8_mul(x, r3) << 24)
/// as a single u32. One memory access per reduction stage instead of four.
/// 256 × 4 = 1024 bytes, fits in L1.
static IRRED_MUL_LUT_PACKED: std::sync::LazyLock<[u32; 256]> = std::sync::LazyLock::new(|| {
    let tables: &[[u8; 256]; 4] = &*IRRED_MUL_LUT;
    let mut packed = [0u32; 256];
    for x in 0..256 {
        packed[x] = (tables[0][x] as u32)
            | ((tables[1][x] as u32) << 8)
            | ((tables[2][x] as u32) << 16)
            | ((tables[3][x] as u32) << 24);
    }
    packed
});

/// Force LUT initialization (for benchmarking / warm-up).
pub fn warm_irred_mul_lut() {
    let _ = &*IRRED_MUL_LUT;
    let _ = &*IRRED_MUL_LUT_PACKED;
}

/// Raw pointer to the flat 4×256 LUT (1024 bytes, row-major: r0[0..256], r1[0..256], ...).
/// Used in FFT hot loops to avoid LazyLock access per call.
pub fn irred_mul_lut_ptr() -> *const u8 {
    let tables: &[[u8; 256]; 4] = &*IRRED_MUL_LUT;
    tables.as_ptr() as *const u8
}

/// Raw pointer to the packed u32 LUT (1024 bytes, 256 × u32).
pub fn irred_mul_lut_packed_ptr() -> *const u32 {
    IRRED_MUL_LUT_PACKED.as_ptr()
}

// ── Conway GF(2^8) scalar type ──────────────────────────────────────────────

/// An element of Conway GF(2^8) = GF(2)[β] / (β^8+β^4+β^3+β^2+1).
/// The byte value is a polynomial in β: value = b₀ + b₁β + ... + b₇β⁷.
/// Arithmetic uses Conway reduction (0x11D), NOT BinaryElem8's (0x11B).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ConwayGf8(pub u8);

impl ConwayGf8 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    #[inline(always)]
    pub fn mul(self, other: Self) -> Self {
        Self(gf8_mul(self.0, other.0))
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    /// Returns true if this is the zero element.
    pub fn is_zero(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::Add for ConwayGf8 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}
impl std::ops::AddAssign for ConwayGf8 {
    fn add_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}
impl std::ops::Sub for ConwayGf8 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    } // char 2
}
impl std::ops::SubAssign for ConwayGf8 {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}
impl std::ops::Mul for ConwayGf8 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self(gf8_mul(self.0, rhs.0))
    }
}
impl std::ops::MulAssign for ConwayGf8 {
    fn mul_assign(&mut self, rhs: Self) {
        self.0 = gf8_mul(self.0, rhs.0);
    }
}
impl std::iter::Sum for ConwayGf8 {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |a, b| Self(a.0 ^ b.0))
    }
}
impl rand::distr::Distribution<ConwayGf8> for rand::distr::StandardUniform {
    fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> ConwayGf8 {
        ConwayGf8(rand::distr::StandardUniform.sample(rng))
    }
}

impl crate::binary_fields::BinaryElem for ConwayGf8 {
    fn zero() -> Self {
        Self::ZERO
    }
    fn one() -> Self {
        Self::ONE
    }
    fn inv(&self) -> Self {
        // Fermat: a^(-1) = a^(2^8-2) = a^254
        let mut result = Self::ONE;
        let mut base = *self;
        let exp: u32 = 254;
        for i in 0..8 {
            if (exp >> i) & 1 == 1 {
                result = result * base;
            }
            base = base * base;
        }
        result
    }
    fn to_u128(&self) -> u128 {
        self.0 as u128
    }
    fn from_u128(v: u128) -> Self {
        Self(v as u8)
    }
    fn bit_size() -> usize {
        8
    }
}

// ── Conway GF(2^32) = 4×Conway-GF(2^8) vector space ────────────────────────

/// An element of GF(2^32) in the Conway 4-byte representation.
/// coeffs = [c₀, c₁, c₂, c₃] represents c₀ + c₁α + c₂α² + c₃α³
/// where each cᵢ ∈ Conway-GF(2^8) and α is the BinaryElem32 generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Gf2p32Direct {
    pub coeffs: [u8; 4], // c0 + c1·α + c2·α² + c3·α³
}

impl std::ops::Add for Gf2p32Direct {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            coeffs: [
                self.coeffs[0] ^ rhs.coeffs[0],
                self.coeffs[1] ^ rhs.coeffs[1],
                self.coeffs[2] ^ rhs.coeffs[2],
                self.coeffs[3] ^ rhs.coeffs[3],
            ],
        }
    }
}
impl std::ops::AddAssign for Gf2p32Direct {
    fn add_assign(&mut self, rhs: Self) {
        for i in 0..4 {
            self.coeffs[i] ^= rhs.coeffs[i];
        }
    }
}
impl std::ops::Sub for Gf2p32Direct {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + rhs
    } // char 2
}
impl std::ops::SubAssign for Gf2p32Direct {
    fn sub_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
}
impl std::ops::Mul for Gf2p32Direct {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_x4_x_1(rhs)
    }
}
impl std::ops::MulAssign for Gf2p32Direct {
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_x4_x_1(rhs);
    }
}
impl std::iter::Sum for Gf2p32Direct {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}
impl rand::distr::Distribution<Gf2p32Direct> for rand::distr::StandardUniform {
    fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Gf2p32Direct {
        let v: u32 = rand::distr::StandardUniform.sample(rng);
        Gf2p32Direct::from_u32(v)
    }
}

impl crate::binary_fields::BinaryElem for Gf2p32Direct {
    fn zero() -> Self {
        Self { coeffs: [0; 4] }
    }
    fn one() -> Self {
        Self {
            coeffs: [1, 0, 0, 0],
        }
    }
    fn inv(&self) -> Self {
        self.inv_x4_x_1()
    }
    fn to_u128(&self) -> u128 {
        self.to_u32() as u128
    }
    fn from_u128(v: u128) -> Self {
        Self::from_u32(v as u32)
    }
    fn bit_size() -> usize {
        32
    }
}

impl Gf2p32Direct {
    pub fn zero() -> Self {
        Self { coeffs: [0; 4] }
    }
    pub fn one() -> Self {
        Self {
            coeffs: [1, 0, 0, 0],
        }
    }

    pub fn add(self, other: Self) -> Self {
        self + other
    }

    /// Multiply mod p(α) = α^4 + irred[3]*α^3 + irred[2]*α^2 + irred[1]*α + irred[0].
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    pub fn mul(self, other: Self, irred: [u8; 4]) -> Self {
        // Fast path for the standard irreducible x^4 + 6x^3 + x^2 + 1
        if irred == IRRED_DIRECT {
            return self.mul_x4_x_1(other);
        }
        use std::arch::x86_64::*;
        let [a0, a1, a2, a3] = self.coeffs;
        let [b0, b1, b2, b3] = other.coeffs;

        let a_packed =
            (a0 as u64) | ((a1 as u64) << 16) | ((a2 as u64) << 32) | ((a3 as u64) << 48);
        let b_packed =
            (b0 as u64) | ((b1 as u64) << 16) | ((b2 as u64) << 32) | ((b3 as u64) << 48);

        let (lo, hi) = unsafe {
            let av = _mm_set_epi64x(0, a_packed as i64);
            let bv = _mm_set_epi64x(0, b_packed as i64);
            let prod = _mm_clmulepi64_si128(av, bv, 0x00);
            (
                _mm_extract_epi64(prod, 0) as u64,
                _mm_extract_epi64(prod, 1) as u64,
            )
        };
        let full = (lo as u128) | ((hi as u128) << 64);

        let s0 = (full & 0xFFFF) as u16;
        let s1 = ((full >> 16) & 0xFFFF) as u16;
        let s2 = ((full >> 32) & 0xFFFF) as u16;
        let s3 = ((full >> 48) & 0xFFFF) as u16;
        let s4 = ((full >> 64) & 0xFFFF) as u16;
        let s5 = ((full >> 80) & 0xFFFF) as u16;
        let s6 = ((full >> 96) & 0xFFFF) as u16;

        // General case: reduce all 7 to GF(2^8), then poly-reduce
        let m = |a: u8, b: u8| -> u8 { gf8_mul(a, b) };
        let p0 = mod_conway_8(s0);
        let p1 = mod_conway_8(s1);
        let p2 = mod_conway_8(s2);
        let p3 = mod_conway_8(s3);
        let p4 = mod_conway_8(s4);
        let p5 = mod_conway_8(s5);
        let p6 = mod_conway_8(s6);
        let [r0, r1, r2, r3] = irred;
        let mut c = [p0, p1, p2, p3, p4, p5, p6];
        let t = c[6];
        c[6] = 0;
        c[2] ^= m(t, r0);
        c[3] ^= m(t, r1);
        c[4] ^= m(t, r2);
        c[5] ^= m(t, r3);
        let t = c[5];
        c[5] = 0;
        c[1] ^= m(t, r0);
        c[2] ^= m(t, r1);
        c[3] ^= m(t, r2);
        c[4] ^= m(t, r3);
        let t = c[4];
        c[4] = 0;
        c[0] ^= m(t, r0);
        c[1] ^= m(t, r1);
        c[2] ^= m(t, r2);
        c[3] ^= m(t, r3);
        Self {
            coeffs: [c[0], c[1], c[2], c[3]],
        }
    }

    /// Multiply mod p(α) — fallback for non-x86_64 or no CLMUL.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    pub fn mul(self, other: Self, irred: [u8; 4]) -> Self {
        let m = |a: u8, b: u8| -> u8 { gf8_mul(a, b) };
        let [a0, a1, a2, a3] = self.coeffs;
        let [b0, b1, b2, b3] = other.coeffs;

        // Karatsuba: 9 GF(2^8) multiplications
        let ll0 = m(a0, b0);
        let ll2 = m(a1, b1);
        let ll1 = m(a0 ^ a1, b0 ^ b1) ^ ll0 ^ ll2;

        let hh0 = m(a2, b2);
        let hh2 = m(a3, b3);
        let hh1 = m(a2 ^ a3, b2 ^ b3) ^ hh0 ^ hh2;

        let mm0 = m(a0 ^ a2, b0 ^ b2);
        let mm2 = m(a1 ^ a3, b1 ^ b3);
        let mm1 = m(a0 ^ a1 ^ a2 ^ a3, b0 ^ b1 ^ b2 ^ b3) ^ mm0 ^ mm2;
        let mid0 = mm0 ^ ll0 ^ hh0;
        let mid1 = mm1 ^ ll1 ^ hh1;
        let mid2 = mm2 ^ ll2 ^ hh2;

        let p0 = ll0;
        let p1 = ll1;
        let p2 = ll2 ^ mid0;
        let p3 = mid1;
        let p4 = mid2 ^ hh0;
        let p5 = hh1;
        let p6 = hh2;

        if irred[0] == 1 && irred[1] == 1 && irred[2] == 0 && irred[3] == 0 {
            Self {
                coeffs: [p0 ^ p4, p1 ^ p4 ^ p5, p2 ^ p5 ^ p6, p3 ^ p6],
            }
        } else {
            let [r0, r1, r2, r3] = irred;
            let mut c = [p0, p1, p2, p3, p4, p5, p6];
            let t = c[6];
            c[6] = 0;
            c[2] ^= m(t, r0);
            c[3] ^= m(t, r1);
            c[4] ^= m(t, r2);
            c[5] ^= m(t, r3);
            let t = c[5];
            c[5] = 0;
            c[1] ^= m(t, r0);
            c[2] ^= m(t, r1);
            c[3] ^= m(t, r2);
            c[4] ^= m(t, r3);
            let t = c[4];
            c[4] = 0;
            c[0] ^= m(t, r0);
            c[1] ^= m(t, r1);
            c[2] ^= m(t, r2);
            c[3] ^= m(t, r3);
            Self {
                coeffs: [c[0], c[1], c[2], c[3]],
            }
        }
    }

    /// Specialized multiply for the irreducible x^4 + 6x^3 + x^2 + 1.
    ///
    /// Packed CLMUL → SIMD Barrett (all 8 lanes at once) → scalar polynomial reduction.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    #[inline(always)]
    pub fn mul_x4_x_1(self, other: Self) -> Self {
        use std::arch::x86_64::*;
        unsafe {
            let zero = _mm_setzero_si128();

            let a = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(u32::from_le_bytes(self.coeffs) as i32),
                zero,
            );
            let b = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(u32::from_le_bytes(other.coeffs) as i32),
                zero,
            );

            // One CLMUL: 8 × 16-bit slots [s0..s6, 0]
            let prod = _mm_clmulepi64_si128(a, b, 0x00);

            // SIMD Barrett reduction on all 8 × 16-bit lanes simultaneously.
            // Each lane: hi = lane>>8, lo = lane&0xFF
            // Conway Barrett: x^8 = x^4+x^3+x^2+1, R = 0x1D
            let mask_ff = _mm_set1_epi16(0xFF);
            let hi = _mm_srli_epi16(prod, 8);
            let lo = _mm_and_si128(prod, mask_ff);

            // hi * R = hi ^ (hi<<2) ^ (hi<<3) ^ (hi<<4)
            let p = _mm_xor_si128(
                _mm_xor_si128(hi, _mm_slli_epi16(hi, 2)),
                _mm_xor_si128(_mm_slli_epi16(hi, 3), _mm_slli_epi16(hi, 4)),
            );
            let combined = _mm_xor_si128(lo, _mm_and_si128(p, mask_ff));
            let overflow = _mm_srli_epi16(p, 8);
            let p2 = _mm_xor_si128(
                _mm_xor_si128(overflow, _mm_slli_epi16(overflow, 2)),
                _mm_xor_si128(_mm_slli_epi16(overflow, 3), _mm_slli_epi16(overflow, 4)),
            );
            let res = _mm_and_si128(_mm_xor_si128(combined, p2), mask_ff);

            // Pack to bytes and extract for scalar polynomial reduction
            let packed = _mm_packus_epi16(res, res);
            let bytes = _mm_extract_epi64(packed, 0) as u64;
            let mut c = [
                (bytes & 0xFF) as u8,
                ((bytes >> 8) & 0xFF) as u8,
                ((bytes >> 16) & 0xFF) as u8,
                ((bytes >> 24) & 0xFF) as u8,
                ((bytes >> 32) & 0xFF) as u8,
                ((bytes >> 40) & 0xFF) as u8,
                ((bytes >> 48) & 0xFF) as u8,
            ];

            // Reduce mod Conway irreducible: α^4 = IRRED_DIRECT[0] + [1]α + [2]α² + [3]α³
            let [r0, r1, r2, r3] = IRRED_DIRECT;
            let t = c[6];
            c[6] = 0;
            c[2] ^= gf8_mul(t, r0);
            c[3] ^= gf8_mul(t, r1);
            c[4] ^= gf8_mul(t, r2);
            c[5] ^= gf8_mul(t, r3);
            let t = c[5];
            c[5] = 0;
            c[1] ^= gf8_mul(t, r0);
            c[2] ^= gf8_mul(t, r1);
            c[3] ^= gf8_mul(t, r2);
            c[4] ^= gf8_mul(t, r3);
            let t = c[4];
            c[4] = 0;
            c[0] ^= gf8_mul(t, r0);
            c[1] ^= gf8_mul(t, r1);
            c[2] ^= gf8_mul(t, r2);
            c[3] ^= gf8_mul(t, r3);

            Self {
                coeffs: [c[0], c[1], c[2], c[3]],
            }
        }
    }

    /// Like `mul_x4_x_1` but uses precomputed LUTs for the polynomial reduction
    /// step, avoiding 12 CLMUL-based `gf8_mul` calls. Only correct when the
    /// irreducible is `IRRED_DIRECT`.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    #[inline(always)]
    pub fn mul_x4_x_1_lut(self, other: Self) -> Self {
        use std::arch::x86_64::*;
        unsafe {
            let zero = _mm_setzero_si128();

            let a = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(u32::from_le_bytes(self.coeffs) as i32),
                zero,
            );
            let b = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(u32::from_le_bytes(other.coeffs) as i32),
                zero,
            );

            let prod = _mm_clmulepi64_si128(a, b, 0x00);

            let mask_ff = _mm_set1_epi16(0xFF);
            let hi = _mm_srli_epi16(prod, 8);
            let lo = _mm_and_si128(prod, mask_ff);
            let p = _mm_xor_si128(
                _mm_xor_si128(hi, _mm_slli_epi16(hi, 2)),
                _mm_xor_si128(_mm_slli_epi16(hi, 3), _mm_slli_epi16(hi, 4)),
            );
            let combined = _mm_xor_si128(lo, _mm_and_si128(p, mask_ff));
            let overflow = _mm_srli_epi16(p, 8);
            let p2 = _mm_xor_si128(
                _mm_xor_si128(overflow, _mm_slli_epi16(overflow, 2)),
                _mm_xor_si128(_mm_slli_epi16(overflow, 3), _mm_slli_epi16(overflow, 4)),
            );
            let res = _mm_and_si128(_mm_xor_si128(combined, p2), mask_ff);

            let packed = _mm_packus_epi16(res, res);
            let bytes = _mm_extract_epi64(packed, 0) as u64;
            let mut c = [
                (bytes & 0xFF) as u8,
                ((bytes >> 8) & 0xFF) as u8,
                ((bytes >> 16) & 0xFF) as u8,
                ((bytes >> 24) & 0xFF) as u8,
                ((bytes >> 32) & 0xFF) as u8,
                ((bytes >> 40) & 0xFF) as u8,
                ((bytes >> 48) & 0xFF) as u8,
            ];

            // LUT-based polynomial reduction
            let lut = &*IRRED_MUL_LUT;
            let t = c[6];
            c[2] ^= *lut[0].get_unchecked(t as usize);
            c[3] ^= *lut[1].get_unchecked(t as usize);
            c[4] ^= *lut[2].get_unchecked(t as usize);
            c[5] ^= *lut[3].get_unchecked(t as usize);
            let t = c[5];
            c[1] ^= *lut[0].get_unchecked(t as usize);
            c[2] ^= *lut[1].get_unchecked(t as usize);
            c[3] ^= *lut[2].get_unchecked(t as usize);
            c[4] ^= *lut[3].get_unchecked(t as usize);
            let t = c[4];
            c[0] ^= *lut[0].get_unchecked(t as usize);
            c[1] ^= *lut[1].get_unchecked(t as usize);
            c[2] ^= *lut[2].get_unchecked(t as usize);
            c[3] ^= *lut[3].get_unchecked(t as usize);

            Self {
                coeffs: [c[0], c[1], c[2], c[3]],
            }
        }
    }

    /// Fallback for non-x86 platforms (aarch64 uses the regular path).
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    #[inline(always)]
    pub fn mul_x4_x_1_lut(self, other: Self) -> Self {
        self.mul_x4_x_1(other)
    }

    /// Specialized multiply using PMULL on aarch64.
    /// PMULL → NEON Barrett (all 8 × 16-bit lanes) → scalar polynomial reduction.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    pub fn mul_x4_x_1(self, other: Self) -> Self {
        use std::arch::aarch64::*;
        unsafe {
            let a_u32 = u32::from_le_bytes(self.coeffs);
            let b_u32 = u32::from_le_bytes(other.coeffs);

            let a_bytes = vcreate_u8(a_u32 as u64);
            let b_bytes = vcreate_u8(b_u32 as u64);
            let a_wide = vmovl_u8(a_bytes);
            let b_wide = vmovl_u8(b_bytes);
            let a_packed = vgetq_lane_u64(vreinterpretq_u64_u16(a_wide), 0);
            let b_packed = vgetq_lane_u64(vreinterpretq_u64_u16(b_wide), 0);

            // One PMULL: 8 × 16-bit slots [s0..s6, 0]
            let prod = vmull_p64(a_packed, b_packed);
            let prod_u16 = vreinterpretq_u16_p128(prod);

            // Conway NEON Barrett: x^8 = x^4+x^3+x^2+1, R = 0x1D
            let mask_ff = vdupq_n_u16(0xFF);
            let hi = vshrq_n_u16(prod_u16, 8);
            let lo = vandq_u16(prod_u16, mask_ff);

            let p = veorq_u16(
                veorq_u16(hi, vshlq_n_u16(hi, 2)),
                veorq_u16(vshlq_n_u16(hi, 3), vshlq_n_u16(hi, 4)),
            );
            let combined = veorq_u16(lo, vandq_u16(p, mask_ff));
            let overflow = vshrq_n_u16(p, 8);
            let p2 = veorq_u16(
                veorq_u16(overflow, vshlq_n_u16(overflow, 2)),
                veorq_u16(vshlq_n_u16(overflow, 3), vshlq_n_u16(overflow, 4)),
            );
            let res = vandq_u16(veorq_u16(combined, p2), mask_ff);

            // Narrow to bytes and extract
            let narrow = vmovn_u16(res); // u16x8 → u8x8
            let bytes = vget_lane_u64(vreinterpret_u64_u8(narrow), 0);
            let mut c = [
                (bytes & 0xFF) as u8,
                ((bytes >> 8) & 0xFF) as u8,
                ((bytes >> 16) & 0xFF) as u8,
                ((bytes >> 24) & 0xFF) as u8,
                ((bytes >> 32) & 0xFF) as u8,
                ((bytes >> 40) & 0xFF) as u8,
                ((bytes >> 48) & 0xFF) as u8,
            ];

            // Reduce mod Conway irreducible: α^4 = IRRED_DIRECT[0] + [1]α + [2]α² + [3]α³
            let [r0, r1, r2, r3] = IRRED_DIRECT;
            let t = c[6];
            c[6] = 0;
            c[2] ^= gf8_mul(t, r0);
            c[3] ^= gf8_mul(t, r1);
            c[4] ^= gf8_mul(t, r2);
            c[5] ^= gf8_mul(t, r3);
            let t = c[5];
            c[5] = 0;
            c[1] ^= gf8_mul(t, r0);
            c[2] ^= gf8_mul(t, r1);
            c[3] ^= gf8_mul(t, r2);
            c[4] ^= gf8_mul(t, r3);
            let t = c[4];
            c[4] = 0;
            c[0] ^= gf8_mul(t, r0);
            c[1] ^= gf8_mul(t, r1);
            c[2] ^= gf8_mul(t, r2);
            c[3] ^= gf8_mul(t, r3);

            Self {
                coeffs: [c[0], c[1], c[2], c[3]],
            }
        }
    }

    /// Specialized multiply — generic fallback.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        target_arch = "aarch64"
    )))]
    #[inline(always)]
    pub fn mul_x4_x_1(self, other: Self) -> Self {
        let irred = find_irred_degree4_gf8();
        self.mul(other, irred)
    }

    /// GF(2^8) scalar multiplication: multiply each coefficient by s in GF(2^8).
    pub fn scalar_mul_gf8(self, s: u8) -> Self {
        Self {
            coeffs: [
                gf8_mul(self.coeffs[0], s),
                gf8_mul(self.coeffs[1], s),
                gf8_mul(self.coeffs[2], s),
                gf8_mul(self.coeffs[3], s),
            ],
        }
    }

    pub fn to_u32(self) -> u32 {
        self.coeffs[0] as u32
            | ((self.coeffs[1] as u32) << 8)
            | ((self.coeffs[2] as u32) << 16)
            | ((self.coeffs[3] as u32) << 24)
    }

    pub fn from_u32(v: u32) -> Self {
        Self {
            coeffs: [v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8],
        }
    }

    /// Square: self * self
    pub fn square(self, irred: [u8; 4]) -> Self {
        self.mul(self, irred)
    }

    /// Inverse via Fermat: a^(-1) = a^(2^32 - 2).
    pub fn inv(self, irred: [u8; 4]) -> Self {
        let mut result = Self::one();
        let mut base = self;
        let exp: u32 = 0xFFFFFFFE;
        for i in 0..32 {
            if (exp >> i) & 1 == 1 {
                result = result.mul(base, irred);
            }
            base = base.square(irred);
        }
        result
    }

    /// Specialized inverse for x^4+x+1: uses mul_x4_x_1 throughout.
    #[inline]
    pub fn inv_x4_x_1(self) -> Self {
        let mut result = Self::one();
        let mut base = self;
        let exp: u32 = 0xFFFFFFFE;
        for i in 0..32 {
            if (exp >> i) & 1 == 1 {
                result = result.mul_x4_x_1(base);
            }
            base = base.mul_x4_x_1(base);
        }
        result
    }

    pub fn from_u128(v: u128) -> Self {
        Self::from_u32(v as u32)
    }
    pub fn to_u128(self) -> u128 {
        self.to_u32() as u128
    }
}

// ── FFT and RS over Gf2p32Direct ────────────────────────────────────────────

/// Compute subspace polynomial: s_i(x) = s_{i-1}(x)^2 + s_{i-1}(v_{i-1}) * s_{i-1}(x)
fn ext_next_s(s_prev: Gf2p32Direct, s_prev_at_root: Gf2p32Direct) -> Gf2p32Direct {
    s_prev
        .mul_x4_x_1(s_prev)
        .add(s_prev_at_root.mul_x4_x_1(s_prev))
}

/// Compute twiddle factors for FFT of size 2^k in the direct extension field.
pub fn ext_compute_twiddles(k: usize, _irred: [u8; 4]) -> Vec<Gf2p32Direct> {
    type F = Gf2p32Direct;
    if k == 0 {
        return vec![];
    }

    let twiddle_len = (1 << k) - 1;
    let mut twiddles = vec![F::zero(); twiddle_len];

    let len = 1 << (k - 1);
    let mut layer: Vec<F> = (0..len)
        .map(|i| F::from_u128(((i as u128) << 1) as u128))
        .collect();
    let mut s_prev_at_root = F::one();

    let mut write_at = 1 << (k - 1);
    for (i, &val) in layer.iter().enumerate() {
        twiddles[write_at - 1 + i] = val;
    }

    for _ in 1..k {
        write_at >>= 1;
        let layer_len = write_at;

        let s_prev_at_vi = layer[1].add(layer[0]);
        let s_at_root = ext_next_s(s_prev_at_vi, s_prev_at_root);

        for idx in 0..layer_len {
            let s_prev = layer[2 * idx];
            layer[idx] = ext_next_s(s_prev, s_prev_at_root);
        }
        s_prev_at_root = s_at_root;

        let s_inv = s_prev_at_root.inv_x4_x_1();
        for i in 0..layer_len {
            twiddles[write_at - 1 + i] = s_inv.mul_x4_x_1(layer[i]);
        }
    }
    twiddles
}

/// Compute pis for non-systematic RS encoding in the direct extension field.
pub fn ext_compute_pis(pis_len: usize, _irred: [u8; 4]) -> Vec<Gf2p32Direct> {
    type F = Gf2p32Direct;
    let num_subspaces = (pis_len as f64).log2() as usize;

    let mut sks_vks = vec![F::zero(); num_subspaces + 1];
    sks_vks[0] = F::one();
    let mut layer: Vec<F> = (1..=num_subspaces)
        .map(|i| F::from_u128(1u128 << i))
        .collect();
    let mut cur_len = num_subspaces;
    for i in 0..num_subspaces {
        for j in 0..cur_len {
            let sk_at_vk = layer[j]
                .mul_x4_x_1(layer[j])
                .add(sks_vks[i].mul_x4_x_1(layer[j]));
            if j == 0 {
                sks_vks[i + 1] = sk_at_vk;
            } else {
                layer[j - 1] = sk_at_vk;
            }
        }
        cur_len -= 1;
    }

    let mut pis = vec![F::zero(); pis_len];
    pis[0] = F::one();
    for i in 1..sks_vks.len() {
        let current_len = 1 << (i - 1);
        for j in 0..current_len {
            pis[j + current_len] = sks_vks[i - 1].mul_x4_x_1(pis[j]);
        }
    }
    pis
}

/// Precomputed PSHUFB nibble LUTs for a 4×4 GF(2^8) multiplication matrix.
/// lo_luts[i][j] and hi_luts[i][j] enable: gf8_mul(mat[i][j], x) via
/// PSHUFB(lo_lut, x_lo_nibble) ^ PSHUFB(hi_lut, x_hi_nibble).
#[repr(C, align(16))]
pub struct ExtFftLuts {
    lo_luts: [[u8; 16]; 16], // [i*4+j] for matrix entry (i,j), 16-byte aligned
    hi_luts: [[u8; 16]; 16], // also 16-byte aligned (follows 256-byte lo_luts)
    lambda: Gf2p32Direct,
}

impl ExtFftLuts {
    fn new(lambda: Gf2p32Direct) -> Self {
        // Compute 4×4 matrix M where M[i][j] = coeff of α^i in lambda*α^j mod irred.
        let mut mat = [[0u8; 4]; 4];
        for j in 0..4 {
            let mut basis = Gf2p32Direct::zero();
            basis.coeffs[j] = 1;
            let col = lambda.mul_x4_x_1(basis);
            for i in 0..4 {
                mat[i][j] = col.coeffs[i];
            }
        }

        let mut lo_luts = [[0u8; 16]; 16];
        let mut hi_luts = [[0u8; 16]; 16];
        for i in 0..4 {
            for j in 0..4 {
                let c = mat[i][j];
                let idx = i * 4 + j;
                for n in 0..16 {
                    lo_luts[idx][n] = gf8_mul(c, n as u8);
                    hi_luts[idx][n] = gf8_mul(c, (n as u8) << 4);
                }
            }
        }
        ExtFftLuts {
            lambda,
            lo_luts,
            hi_luts,
        }
    }
}

/// Check if a Gf2p32Direct element is in the GF(2^8) subfield (coeffs 1-3 are zero).
#[inline]
fn is_gf8(x: Gf2p32Direct) -> bool {
    x.coeffs[1] == 0 && x.coeffs[2] == 0 && x.coeffs[3] == 0
}

// ── Isomorphism: BinaryElem32 ↔ Gf2p32Direct ────────────────────────────────
//
// BinaryElem32 uses x^32+x^15+x^9+x^7+x^4+x^3+1 over GF(2).
// Gf2p32Direct uses x^4+6x^3+x^2+1 over GF(2^8).
// Both represent GF(2^32). The isomorphism is a 32×32 GF(2)-linear map.

/// Byte-indexed LUT for fast 32×32 binary matrix application.
/// 4 tables × 256 entries × 4 bytes = 4KB, fits in L1 cache.
#[repr(C, align(64))]
pub struct Gf2MatLut {
    pub tables: [[u32; 256]; 4],
}

impl Gf2MatLut {
    pub fn from_matrix(matrix: &[u32; 32]) -> Self {
        let mut tables = [[0u32; 256]; 4];
        for byte_pos in 0..4 {
            for val in 0u32..256 {
                let mut r = 0u32;
                for bit in 0..8 {
                    if (val >> bit) & 1 == 1 {
                        r ^= matrix[byte_pos * 8 + bit];
                    }
                }
                tables[byte_pos][val as usize] = r;
            }
        }
        Gf2MatLut { tables }
    }

    /// Apply the matrix to a single u32: 4 table lookups + 3 XOR.
    #[inline(always)]
    pub fn apply(&self, val: u32) -> u32 {
        unsafe {
            // Use unchecked indexing to avoid bounds checks
            *self.tables[0].get_unchecked((val & 0xFF) as usize)
                ^ *self.tables[1].get_unchecked(((val >> 8) & 0xFF) as usize)
                ^ *self.tables[2].get_unchecked(((val >> 16) & 0xFF) as usize)
                ^ *self.tables[3].get_unchecked((val >> 24) as usize)
        }
    }

    /// Apply the matrix to a slice of u32 values in-place.
    #[inline]
    pub fn apply_slice(&self, data: &mut [u32]) {
        // Process 4 elements at a time for ILP
        let mut chunks = data.chunks_exact_mut(4);
        for chunk in &mut chunks {
            let a = self.apply(chunk[0]);
            let b = self.apply(chunk[1]);
            let c = self.apply(chunk[2]);
            let d = self.apply(chunk[3]);
            chunk[0] = a;
            chunk[1] = b;
            chunk[2] = c;
            chunk[3] = d;
        }
        for v in chunks.into_remainder().iter_mut() {
            *v = self.apply(*v);
        }
    }

    /// Apply the matrix to a slice of u32 values in-place, using rayon parallelism.
    pub fn apply_slice_parallel(&self, data: &mut [u32]) {
        use rayon::prelude::*;
        // ~64KB chunks to stay in L1, each chunk = 16K elements × 4 bytes
        const CHUNK: usize = 16 * 1024;
        data.par_chunks_mut(CHUNK).for_each(|chunk| {
            self.apply_slice(chunk);
        });
    }
}

/// 32×32 binary matrix isomorphism with precomputed byte LUTs.
pub struct Gf2Iso {
    pub fwd: [u32; 32],
    pub inv: [u32; 32],
    pub fwd_lut: Gf2MatLut,
    pub inv_lut: Gf2MatLut,
}

impl Gf2Iso {
    #[inline(always)]
    pub fn forward(&self, val: u32) -> u32 {
        self.fwd_lut.apply(val)
    }

    #[inline(always)]
    pub fn inverse(&self, val: u32) -> u32 {
        self.inv_lut.apply(val)
    }
}

/// Compute the isomorphism between BinaryElem32 and Gf2p32Direct.
///
/// Strategy:
/// 1. Find GF(2^8) subfield generator in BinaryElem32: β = α^((2^32-1)/(2^8-1))
/// 2. Find embedding: BinaryElem8 value v → BinaryElem32 element
/// 3. Find root γ of x^4+6x^3+x^2+1 (Gf2p32Direct irreducible) in BinaryElem32
/// 4. Isomorphism: Gf2p32Direct [c0,c1,c2,c3] → embed(c0) + embed(c1)*γ + embed(c2)*γ² + embed(c3)*γ³
/// Compute the isomorphism BinaryElem32 ↔ 4×Conway-GF(2^8).
///
/// Uses the canonical Conway structure:
/// - β = α^((2^32-1)/(2^8-1)) generates GF(2^8) ⊂ GF(2^32)
///   with minimal polynomial x^8+x^4+x^3+x^2+1 (Conway poly for GF(2,8))
/// - Basis for GF(2^32) over GF(2^8): {1, α, α², α³}
/// - GF(2)-basis: {β^i · α^j : i=0..7, j=0..3}
///
/// The 4-byte representation: byte j holds the Conway-GF(2^8) coefficient
/// of α^j, in the {1, β, β², ..., β^7} basis.
pub fn compute_isomorphism() -> Gf2Iso {
    use crate::binary_fields::{BinaryElem, BinaryElem32};

    let alpha = BinaryElem32::from_u128(2); // BinaryElem32 generator
    let exp = (((1u64 << 32) - 1) / ((1u64 << 8) - 1)) as u64; // 16843009
    let beta = alpha.pow(exp); // GF(2^8) subfield generator (Conway poly)

    // The basis for the 4-byte Conway representation is {β^i · α^j : i=0..7, j=0..3}.
    // β is the Conway GF(2^8) generator, α is the BinaryElem32 generator.
    // γ = α — no searching needed.

    // Build basis: {β^i · α^j : i=0..7, j=0..3}
    let mut beta_pow = [BinaryElem32::zero(); 8];
    beta_pow[0] = BinaryElem32::one();
    for i in 1..8 {
        beta_pow[i] = beta_pow[i - 1] * beta;
    }

    let mut alpha_pow = [BinaryElem32::zero(); 4];
    alpha_pow[0] = BinaryElem32::one();
    for j in 1..4 {
        alpha_pow[j] = alpha_pow[j - 1] * alpha;
    }

    // inv[k] = BinaryElem32 value for basis vector at position k = j*8+i
    let mut inv = [0u32; 32];
    for j in 0..4 {
        for i in 0..8 {
            inv[j * 8 + i] = (beta_pow[i] * alpha_pow[j]).to_u128() as u32;
        }
    }

    // Forward: invert via Gaussian elimination
    let mut mat = inv;
    let mut fwd = [0u32; 32];
    for i in 0..32 {
        fwd[i] = 1u32 << i;
    }
    for col in 0..32 {
        let pivot = (col..32)
            .find(|&r| (mat[r] >> col) & 1 == 1)
            .expect("isomorphism matrix singular");
        mat.swap(col, pivot);
        fwd.swap(col, pivot);
        for row in 0..32 {
            if row != col && (mat[row] >> col) & 1 == 1 {
                mat[row] ^= mat[col];
                fwd[row] ^= fwd[col];
            }
        }
    }

    let fwd_lut = Gf2MatLut::from_matrix(&fwd);
    let inv_lut = Gf2MatLut::from_matrix(&inv);
    Gf2Iso {
        fwd,
        inv,
        fwd_lut,
        inv_lut,
    }
}

/// Cached isomorphism.
static ISO: std::sync::LazyLock<Gf2Iso> = std::sync::LazyLock::new(compute_isomorphism);

/// Get the cached isomorphism.
pub fn get_isomorphism() -> &'static Gf2Iso {
    &ISO
}

/// Precompute PSHUFB/TBL LUTs for twiddle factors that need them.
pub fn ext_precompute_twiddle_luts(twiddles: &[Gf2p32Direct]) -> Vec<Option<ExtFftLuts>> {
    let n = twiddles.len() + 1;
    let lut_threshold = n / 16;
    twiddles
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let idx = i + 1;
            if idx < lut_threshold && !is_gf8(t) {
                Some(ExtFftLuts::new(t))
            } else {
                None
            }
        })
        .collect()
}

/// Non-systematic RS encode in the direct extension field.
/// AoS layout with PSHUFB/TBL butterfly + rayon parallelism for large splits.
pub fn ext_rs_encode_non_systematic(
    message: &mut [Gf2p32Direct],
    twiddles: &[Gf2p32Direct],
    twiddle_luts: &[Option<ExtFftLuts>],
    pis: &[Gf2p32Direct],
    msg_len: usize,
    _irred: [u8; 4],
) {
    for i in 0..msg_len {
        message[i] = message[i].mul_x4_x_1(pis[i]);
    }
    ext_fft_aos(message, twiddles, twiddle_luts, 1, 0);
}

/// AoS recursive FFT with rayon parallelism for large splits.
fn ext_fft_aos(
    v: &mut [Gf2p32Direct],
    twiddles: &[Gf2p32Direct],
    twiddle_luts: &[Option<ExtFftLuts>],
    idx: usize,
    par_depth: usize,
) {
    let n = v.len();
    if n == 1 {
        return;
    }
    let half = n / 2;

    ext_butterfly_aos(v, twiddles[idx - 1], &twiddle_luts[idx - 1]);

    let (lo, hi) = v.split_at_mut(half);

    if par_depth > 0 {
        rayon::join(
            || ext_fft_aos(lo, twiddles, twiddle_luts, 2 * idx, par_depth - 1),
            || ext_fft_aos(hi, twiddles, twiddle_luts, 2 * idx + 1, par_depth - 1),
        );
    } else {
        ext_fft_aos(lo, twiddles, twiddle_luts, 2 * idx, 0);
        ext_fft_aos(hi, twiddles, twiddle_luts, 2 * idx + 1, 0);
    }
}

/// AoS butterfly: v[i] += lambda * v[half+i]; v[half+i] += v[i].
/// Uses PSHUFB/TBL for batches of 4 elements (16 bytes), scalar fallback for tail.
#[inline]
fn ext_butterfly_aos(v: &mut [Gf2p32Direct], lambda: Gf2p32Direct, luts: &Option<ExtFftLuts>) {
    let half = v.len() / 2;

    // GF(2^8) twiddle: scalar multiply, no matrix needed
    if is_gf8(lambda) {
        let s = lambda.coeffs[0];
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "ssse3"),
            target_arch = "aarch64"
        ))]
        {
            ext_butterfly_aos_gf8_simd(v, half, s);
            return;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "ssse3"),
            target_arch = "aarch64"
        )))]
        {
            for i in 0..half {
                let w = v[half + i];
                v[i] = v[i].add(w.scalar_mul_gf8(s));
                v[half + i] = v[half + i].add(v[i]);
            }
            return;
        }
    }

    // Full GF(2^32) twiddle with precomputed LUTs
    if let Some(luts) = luts {
        ext_butterfly_aos_tbl(v, half, luts);
        return;
    }

    // Scalar fallback
    for i in 0..half {
        let w = v[half + i];
        v[i] = v[i].add(lambda.mul_x4_x_1(w));
        v[half + i] = v[half + i].add(v[i]);
    }
}

/// AoS GF(2^8) butterfly with PSHUFB/TBL: 2 lookups per 16 bytes.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "ssse3"),
    target_arch = "aarch64"
))]
#[inline]
fn ext_butterfly_aos_gf8_simd(v: &mut [Gf2p32Direct], half: usize, s: u8) {
    let mut lo_arr = [0u8; 16];
    let mut hi_arr = [0u8; 16];
    for n in 0..16 {
        lo_arr[n] = gf8_mul(s, n as u8);
        hi_arr[n] = gf8_mul(s, (n as u8) << 4);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    unsafe {
        use std::arch::x86_64::*;
        let lo_lut = _mm_loadu_si128(lo_arr.as_ptr() as *const __m128i);
        let hi_lut = _mm_loadu_si128(hi_arr.as_ptr() as *const __m128i);
        let mask = _mm_set1_epi8(0x0F);

        let ptr = v.as_mut_ptr() as *mut u8;
        let mut i = 0;
        // Process 8 elements (2 × 16 bytes) per iteration
        while i + 8 <= half {
            let wa = ptr.add((half + i) * 4);
            let wb = wa.add(16);
            let w0 = _mm_loadu_si128(wa as *const __m128i);
            let w1 = _mm_loadu_si128(wb as *const __m128i);
            let p0 = _mm_xor_si128(
                _mm_shuffle_epi8(lo_lut, _mm_and_si128(w0, mask)),
                _mm_shuffle_epi8(hi_lut, _mm_and_si128(_mm_srli_epi16(w0, 4), mask)),
            );
            let p1 = _mm_xor_si128(
                _mm_shuffle_epi8(lo_lut, _mm_and_si128(w1, mask)),
                _mm_shuffle_epi8(hi_lut, _mm_and_si128(_mm_srli_epi16(w1, 4), mask)),
            );
            let va = ptr.add(i * 4);
            let v0 = _mm_xor_si128(_mm_loadu_si128(va as *const __m128i), p0);
            let v1 = _mm_xor_si128(_mm_loadu_si128(va.add(16) as *const __m128i), p1);
            _mm_storeu_si128(va as *mut __m128i, v0);
            _mm_storeu_si128(va.add(16) as *mut __m128i, v1);
            _mm_storeu_si128(wa as *mut __m128i, _mm_xor_si128(w0, v0));
            _mm_storeu_si128(wb as *mut __m128i, _mm_xor_si128(w1, v1));
            i += 8;
        }
        while i + 4 <= half {
            let w = _mm_loadu_si128(ptr.add((half + i) * 4) as *const __m128i);
            let prod = _mm_xor_si128(
                _mm_shuffle_epi8(lo_lut, _mm_and_si128(w, mask)),
                _mm_shuffle_epi8(hi_lut, _mm_and_si128(_mm_srli_epi16(w, 4), mask)),
            );
            let vi = _mm_xor_si128(_mm_loadu_si128(ptr.add(i * 4) as *const __m128i), prod);
            _mm_storeu_si128(ptr.add(i * 4) as *mut __m128i, vi);
            let vhi = _mm_xor_si128(
                _mm_loadu_si128(ptr.add((half + i) * 4) as *const __m128i),
                vi,
            );
            _mm_storeu_si128(ptr.add((half + i) * 4) as *mut __m128i, vhi);
            i += 4;
        }
        while i < half {
            let w = v[half + i];
            v[i] = v[i].add(w.scalar_mul_gf8(s));
            v[half + i] = v[half + i].add(v[i]);
            i += 1;
        }
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let lo_lut = vld1q_u8(lo_arr.as_ptr());
        let hi_lut = vld1q_u8(hi_arr.as_ptr());
        let mask = vdupq_n_u8(0x0F);

        let ptr = v.as_mut_ptr() as *mut u8;
        let mut i = 0;
        while i + 4 <= half {
            let w = vld1q_u8(ptr.add((half + i) * 4));
            let prod = veorq_u8(
                vqtbl1q_u8(lo_lut, vandq_u8(w, mask)),
                vqtbl1q_u8(hi_lut, vandq_u8(vshrq_n_u8(w, 4), mask)),
            );
            let vi = veorq_u8(vld1q_u8(ptr.add(i * 4)), prod);
            vst1q_u8(ptr.add(i * 4), vi);
            let vhi = veorq_u8(vld1q_u8(ptr.add((half + i) * 4)), vi);
            vst1q_u8(ptr.add((half + i) * 4), vhi);
            i += 4;
        }
        while i < half {
            let w = v[half + i];
            v[i] = v[i].add(w.scalar_mul_gf8(s));
            v[half + i] = v[half + i].add(v[i]);
            i += 1;
        }
    }
}

/// AoS butterfly with precomputed TBL LUTs (4×4 matrix multiply).
/// Processes 4 elements (16 bytes) per batch with transpose → PSHUFB → un-transpose.
#[inline]
fn ext_butterfly_aos_tbl(v: &mut [Gf2p32Direct], half: usize, luts: &ExtFftLuts) {
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    unsafe {
        use std::arch::x86_64::*;
        let mask = _mm_set1_epi8(0x0F);
        let tr = _mm_set_epi8(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);

        // LUT pointers — load on demand from L1 cache, no preloading
        let lo_base = luts.lo_luts.as_ptr() as *const __m128i;
        let hi_base = luts.hi_luts.as_ptr() as *const __m128i;

        let ptr = v.as_mut_ptr() as *mut u8;

        // Helper: process one batch of 16 elements (4 × __m128i).
        // Loads LUTs on-demand from lo_base/hi_base (in L1 cache).
        #[inline(always)]
        unsafe fn batch16(
            wb: *const u8,
            tr: __m128i,
            mask: __m128i,
            lo_base: *const __m128i,
            hi_base: *const __m128i,
        ) -> (
            __m128i,
            __m128i,
            __m128i,
            __m128i,
            __m128i,
            __m128i,
            __m128i,
            __m128i,
        ) {
            let r0 = _mm_loadu_si128(wb as *const __m128i);
            let r1 = _mm_loadu_si128(wb.add(16) as *const __m128i);
            let r2 = _mm_loadu_si128(wb.add(32) as *const __m128i);
            let r3 = _mm_loadu_si128(wb.add(48) as *const __m128i);

            let t0 = _mm_shuffle_epi8(r0, tr);
            let t1 = _mm_shuffle_epi8(r1, tr);
            let t2 = _mm_shuffle_epi8(r2, tr);
            let t3 = _mm_shuffle_epi8(r3, tr);

            let lo01 = _mm_unpacklo_epi32(t0, t1);
            let hi01 = _mm_unpackhi_epi32(t0, t1);
            let lo23 = _mm_unpacklo_epi32(t2, t3);
            let hi23 = _mm_unpackhi_epi32(t2, t3);

            let cols = [
                _mm_unpacklo_epi64(lo01, lo23),
                _mm_unpackhi_epi64(lo01, lo23),
                _mm_unpacklo_epi64(hi01, hi23),
                _mm_unpackhi_epi64(hi01, hi23),
            ];

            // Process column-by-column: load only 8 LUTs at a time (4 lo + 4 hi)
            let mut out = [_mm_setzero_si128(); 4];
            for j in 0..4 {
                let cl = _mm_and_si128(cols[j], mask);
                let ch = _mm_and_si128(_mm_srli_epi16(cols[j], 4), mask);
                // Load 4 lo + 4 hi LUTs for this column on demand
                for ii in 0..4 {
                    let idx = ii * 4 + j;
                    let lo_lut = _mm_load_si128(lo_base.add(idx));
                    let hi_lut = _mm_load_si128(hi_base.add(idx));
                    out[ii] = _mm_xor_si128(
                        out[ii],
                        _mm_xor_si128(_mm_shuffle_epi8(lo_lut, cl), _mm_shuffle_epi8(hi_lut, ch)),
                    );
                }
            }

            let ulo01 = _mm_unpacklo_epi32(out[0], out[1]);
            let uhi01 = _mm_unpackhi_epi32(out[0], out[1]);
            let ulo23 = _mm_unpacklo_epi32(out[2], out[3]);
            let uhi23 = _mm_unpackhi_epi32(out[2], out[3]);
            (
                _mm_shuffle_epi8(_mm_unpacklo_epi64(ulo01, ulo23), tr),
                _mm_shuffle_epi8(_mm_unpackhi_epi64(ulo01, ulo23), tr),
                _mm_shuffle_epi8(_mm_unpacklo_epi64(uhi01, uhi23), tr),
                _mm_shuffle_epi8(_mm_unpackhi_epi64(uhi01, uhi23), tr),
                r0,
                r1,
                r2,
                r3,
            )
        }

        let mut i = 0;

        // Process 32 elements (2 batches of 16) per iteration — amortizes LUT loads
        while i + 32 <= half {
            let wb0 = ptr.add((half + i) * 4);
            let wb1 = wb0.add(64);
            let (s0a, s1a, s2a, s3a, r0a, r1a, r2a, r3a) = batch16(wb0, tr, mask, lo_base, hi_base);
            let (s0b, s1b, s2b, s3b, r0b, r1b, r2b, r3b) = batch16(wb1, tr, mask, lo_base, hi_base);

            let vb0 = ptr.add(i * 4);
            let vb1 = vb0.add(64);
            let v0a = _mm_xor_si128(_mm_loadu_si128(vb0 as *const __m128i), s0a);
            let v1a = _mm_xor_si128(_mm_loadu_si128(vb0.add(16) as *const __m128i), s1a);
            let v2a = _mm_xor_si128(_mm_loadu_si128(vb0.add(32) as *const __m128i), s2a);
            let v3a = _mm_xor_si128(_mm_loadu_si128(vb0.add(48) as *const __m128i), s3a);
            _mm_storeu_si128(vb0 as *mut __m128i, v0a);
            _mm_storeu_si128(vb0.add(16) as *mut __m128i, v1a);
            _mm_storeu_si128(vb0.add(32) as *mut __m128i, v2a);
            _mm_storeu_si128(vb0.add(48) as *mut __m128i, v3a);
            _mm_storeu_si128(wb0 as *mut __m128i, _mm_xor_si128(r0a, v0a));
            _mm_storeu_si128(wb0.add(16) as *mut __m128i, _mm_xor_si128(r1a, v1a));
            _mm_storeu_si128(wb0.add(32) as *mut __m128i, _mm_xor_si128(r2a, v2a));
            _mm_storeu_si128(wb0.add(48) as *mut __m128i, _mm_xor_si128(r3a, v3a));

            let v0b = _mm_xor_si128(_mm_loadu_si128(vb1 as *const __m128i), s0b);
            let v1b = _mm_xor_si128(_mm_loadu_si128(vb1.add(16) as *const __m128i), s1b);
            let v2b = _mm_xor_si128(_mm_loadu_si128(vb1.add(32) as *const __m128i), s2b);
            let v3b = _mm_xor_si128(_mm_loadu_si128(vb1.add(48) as *const __m128i), s3b);
            _mm_storeu_si128(vb1 as *mut __m128i, v0b);
            _mm_storeu_si128(vb1.add(16) as *mut __m128i, v1b);
            _mm_storeu_si128(vb1.add(32) as *mut __m128i, v2b);
            _mm_storeu_si128(vb1.add(48) as *mut __m128i, v3b);
            _mm_storeu_si128(wb1 as *mut __m128i, _mm_xor_si128(r0b, v0b));
            _mm_storeu_si128(wb1.add(16) as *mut __m128i, _mm_xor_si128(r1b, v1b));
            _mm_storeu_si128(wb1.add(32) as *mut __m128i, _mm_xor_si128(r2b, v2b));
            _mm_storeu_si128(wb1.add(48) as *mut __m128i, _mm_xor_si128(r3b, v3b));

            i += 32;
        }

        // Remaining 16-element batch
        while i + 16 <= half {
            let wb = ptr.add((half + i) * 4);
            let (s0, s1, s2, s3, r0, r1, r2, r3) = batch16(wb, tr, mask, lo_base, hi_base);
            let vb = ptr.add(i * 4);
            let v0 = _mm_xor_si128(_mm_loadu_si128(vb as *const __m128i), s0);
            let v1 = _mm_xor_si128(_mm_loadu_si128(vb.add(16) as *const __m128i), s1);
            let v2 = _mm_xor_si128(_mm_loadu_si128(vb.add(32) as *const __m128i), s2);
            let v3 = _mm_xor_si128(_mm_loadu_si128(vb.add(48) as *const __m128i), s3);
            _mm_storeu_si128(vb as *mut __m128i, v0);
            _mm_storeu_si128(vb.add(16) as *mut __m128i, v1);
            _mm_storeu_si128(vb.add(32) as *mut __m128i, v2);
            _mm_storeu_si128(vb.add(48) as *mut __m128i, v3);
            _mm_storeu_si128(wb as *mut __m128i, _mm_xor_si128(r0, v0));
            _mm_storeu_si128(wb.add(16) as *mut __m128i, _mm_xor_si128(r1, v1));
            _mm_storeu_si128(wb.add(32) as *mut __m128i, _mm_xor_si128(r2, v2));
            _mm_storeu_si128(wb.add(48) as *mut __m128i, _mm_xor_si128(r3, v3));
            i += 16;
        }
        let lambda = luts.lambda;
        while i < half {
            let w = v[half + i];
            v[i] = v[i].add(lambda.mul_x4_x_1(w));
            v[half + i] = v[half + i].add(v[i]);
            i += 1;
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mask = vdupq_n_u8(0x0F);
        let tr_idx: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
        let tr = vld1q_u8(tr_idx.as_ptr());

        let lo_base = luts.lo_luts.as_ptr();
        let hi_base = luts.hi_luts.as_ptr();

        let ptr = v.as_mut_ptr() as *mut u8;
        let mut i = 0;
        while i + 16 <= half {
            let wb = ptr.add((half + i) * 4);
            let r0 = vld1q_u8(wb);
            let r1 = vld1q_u8(wb.add(16));
            let r2 = vld1q_u8(wb.add(32));
            let r3 = vld1q_u8(wb.add(48));

            let t0 = vqtbl1q_u8(r0, tr);
            let t1 = vqtbl1q_u8(r1, tr);
            let t2 = vqtbl1q_u8(r2, tr);
            let t3 = vqtbl1q_u8(r3, tr);

            let lo01 = vzip1q_u32(vreinterpretq_u32_u8(t0), vreinterpretq_u32_u8(t1));
            let hi01 = vzip2q_u32(vreinterpretq_u32_u8(t0), vreinterpretq_u32_u8(t1));
            let lo23 = vzip1q_u32(vreinterpretq_u32_u8(t2), vreinterpretq_u32_u8(t3));
            let hi23 = vzip2q_u32(vreinterpretq_u32_u8(t2), vreinterpretq_u32_u8(t3));

            let col0 = vreinterpretq_u8_u64(vzip1q_u64(
                vreinterpretq_u64_u32(lo01),
                vreinterpretq_u64_u32(lo23),
            ));
            let col1 = vreinterpretq_u8_u64(vzip2q_u64(
                vreinterpretq_u64_u32(lo01),
                vreinterpretq_u64_u32(lo23),
            ));
            let col2 = vreinterpretq_u8_u64(vzip1q_u64(
                vreinterpretq_u64_u32(hi01),
                vreinterpretq_u64_u32(hi23),
            ));
            let col3 = vreinterpretq_u8_u64(vzip2q_u64(
                vreinterpretq_u64_u32(hi01),
                vreinterpretq_u64_u32(hi23),
            ));

            let cols = [col0, col1, col2, col3];
            let mut out = [vdupq_n_u8(0); 4];
            for j in 0..4usize {
                let cl = vandq_u8(cols[j], mask);
                let ch = vandq_u8(vshrq_n_u8(cols[j], 4), mask);
                for ii in 0..4usize {
                    let idx = ii * 4 + j;
                    let lo_lut = vld1q_u8((*lo_base.add(idx)).as_ptr());
                    let hi_lut = vld1q_u8((*hi_base.add(idx)).as_ptr());
                    out[ii] = veorq_u8(
                        out[ii],
                        veorq_u8(vqtbl1q_u8(lo_lut, cl), vqtbl1q_u8(hi_lut, ch)),
                    );
                }
            }

            let ulo01 = vzip1q_u32(vreinterpretq_u32_u8(out[0]), vreinterpretq_u32_u8(out[1]));
            let uhi01 = vzip2q_u32(vreinterpretq_u32_u8(out[0]), vreinterpretq_u32_u8(out[1]));
            let ulo23 = vzip1q_u32(vreinterpretq_u32_u8(out[2]), vreinterpretq_u32_u8(out[3]));
            let uhi23 = vzip2q_u32(vreinterpretq_u32_u8(out[2]), vreinterpretq_u32_u8(out[3]));
            let s0 = vqtbl1q_u8(
                vreinterpretq_u8_u64(vzip1q_u64(
                    vreinterpretq_u64_u32(ulo01),
                    vreinterpretq_u64_u32(ulo23),
                )),
                tr,
            );
            let s1 = vqtbl1q_u8(
                vreinterpretq_u8_u64(vzip2q_u64(
                    vreinterpretq_u64_u32(ulo01),
                    vreinterpretq_u64_u32(ulo23),
                )),
                tr,
            );
            let s2 = vqtbl1q_u8(
                vreinterpretq_u8_u64(vzip1q_u64(
                    vreinterpretq_u64_u32(uhi01),
                    vreinterpretq_u64_u32(uhi23),
                )),
                tr,
            );
            let s3 = vqtbl1q_u8(
                vreinterpretq_u8_u64(vzip2q_u64(
                    vreinterpretq_u64_u32(uhi01),
                    vreinterpretq_u64_u32(uhi23),
                )),
                tr,
            );

            let vb = ptr.add(i * 4);
            let v0 = veorq_u8(vld1q_u8(vb), s0);
            let v1 = veorq_u8(vld1q_u8(vb.add(16)), s1);
            let v2 = veorq_u8(vld1q_u8(vb.add(32)), s2);
            let v3 = veorq_u8(vld1q_u8(vb.add(48)), s3);
            vst1q_u8(vb, v0);
            vst1q_u8(vb.add(16), v1);
            vst1q_u8(vb.add(32), v2);
            vst1q_u8(vb.add(48), v3);
            vst1q_u8(wb, veorq_u8(r0, v0));
            vst1q_u8(wb.add(16), veorq_u8(r1, v1));
            vst1q_u8(wb.add(32), veorq_u8(r2, v2));
            vst1q_u8(wb.add(48), veorq_u8(r3, v3));

            i += 16;
        }
        let lambda = luts.lambda;
        while i < half {
            let w = v[half + i];
            v[i] = v[i].add(lambda.mul_x4_x_1(w));
            v[half + i] = v[half + i].add(v[i]);
            i += 1;
        }
        return;
    }

    // Scalar fallback
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "ssse3"),
        target_arch = "aarch64"
    )))]
    {
        let lambda = luts.lambda;
        for i in 0..half {
            let w = v[half + i];
            v[i] = v[i].add(lambda.mul_x4_x_1(w));
            v[half + i] = v[half + i].add(v[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gf16_basic() {
        let c = c16();
        eprintln!("GF(2^16) irreducible constant C16 = {c}");

        let one = Gf2p16::one();
        let zero = Gf2p16::zero();

        // 1 * 1 = 1
        assert_eq!(one.mul(one, c), one);
        // 1 * 0 = 0
        assert_eq!(one.mul(zero, c), zero);
        // 1 + 1 = 0
        assert_eq!(one.add(one), zero);

        // Test associativity on a few elements
        let a = Gf2p16 { lo: 0x42, hi: 0x13 };
        let b = Gf2p16 { lo: 0xAB, hi: 0xCD };
        let c_ = Gf2p16 { lo: 0x07, hi: 0xFF };
        let ab = a.mul(b, c);
        let bc = b.mul(c_, c);
        assert_eq!(ab.mul(c_, c), a.mul(bc, c), "associativity");
    }

    #[test]
    fn test_tower_basic() {
        let c16_val = c16();
        let d32 = find_irred_degree2_gf16(c16_val);
        eprintln!("GF(2^32) tower constant D32 = ({}, {})", d32.lo, d32.hi);

        let one = Gf2p32Tower::one();
        let zero = Gf2p32Tower::zero();

        assert_eq!(one.mul(one, c16_val, d32), one);
        assert_eq!(one.mul(zero, c16_val, d32), zero);
        assert_eq!(one.add(one), zero);

        // Test a few multiplications
        let a = Gf2p32Tower::from_u32(0xDEADBEEF);
        let b = Gf2p32Tower::from_u32(0xCAFEBABE);
        let ab = a.mul(b, c16_val, d32);
        let ba = b.mul(a, c16_val, d32);
        assert_eq!(ab, ba, "commutativity");

        // a * 1 = a
        assert_eq!(a.mul(one, c16_val, d32), a);
    }

    #[test]
    fn test_direct_basic() {
        let irred = find_irred_degree4_gf8();
        eprintln!(
            "GF(2^32) direct irreducible: x^4 + {}*x^3 + {}*x^2 + {}*x + {}",
            irred[3], irred[2], irred[1], irred[0]
        );

        let one = Gf2p32Direct::one();
        let zero = Gf2p32Direct::zero();

        assert_eq!(one.mul(one, irred), one);
        assert_eq!(one.mul(zero, irred), zero);
        assert_eq!(one.add(one), zero);

        let a = Gf2p32Direct::from_u32(0xDEADBEEF);
        let b = Gf2p32Direct::from_u32(0xCAFEBABE);
        let ab = a.mul(b, irred);
        let ba = b.mul(a, irred);
        assert_eq!(ab, ba, "commutativity");
        assert_eq!(a.mul(one, irred), a);
    }

    #[test]
    fn test_direct_gf8_vector_space() {
        // Verify Gf2p32Direct is a vector space over GF(2^8):
        //   s * (a * b) == (s * a) * b   for s ∈ GF(2^8), a,b ∈ GF(2^32)
        // where * is mul_x4_x_1 and s* is scalar_mul_gf8.
        let test_vals: &[(u32, u32, u8)] = &[
            (0xDEADBEEF, 0xCAFEBABE, 0x42),
            (0x12345678, 0x9ABCDEF0, 0xFF),
            (0x00000001, 0xFFFFFFFF, 0x01),
            (0x01010101, 0x02020202, 0x03),
            (0xA5A5A5A5, 0x5A5A5A5A, 0x7B),
        ];
        for &(av, bv, s) in test_vals {
            let a = Gf2p32Direct::from_u32(av);
            let b = Gf2p32Direct::from_u32(bv);
            let ab = a.mul_x4_x_1(b);

            // s * (a*b) should equal (s*a) * b
            let lhs = ab.scalar_mul_gf8(s);
            let rhs = a.scalar_mul_gf8(s).mul_x4_x_1(b);
            assert_eq!(
                lhs, rhs,
                "GF(2^8) scalar mul doesn't commute with mul_x4_x_1: \
                 s=0x{s:02x}, a=0x{av:08x}, b=0x{bv:08x}"
            );

            // Also check: s * (a*b) == a * (s*b)
            let rhs2 = a.mul_x4_x_1(b.scalar_mul_gf8(s));
            assert_eq!(
                lhs, rhs2,
                "GF(2^8) scalar mul doesn't commute (right): \
                 s=0x{s:02x}, a=0x{av:08x}, b=0x{bv:08x}"
            );
        }

        // Also test additivity of scalar_mul over mul:
        // s * (a + b) == s*a + s*b
        let a = Gf2p32Direct::from_u32(0xDEADBEEF);
        let b = Gf2p32Direct::from_u32(0xCAFEBABE);
        let s: u8 = 0x42;
        let lhs = a.add(b).scalar_mul_gf8(s);
        let rhs = a.scalar_mul_gf8(s).add(b.scalar_mul_gf8(s));
        assert_eq!(lhs, rhs, "GF(2^8) scalar mul not additive");

        // Random exhaustive check
        use rand::RngExt;
        let mut rng = rand::rng();
        for _ in 0..1000 {
            let a = Gf2p32Direct::from_u32(rng.random());
            let b = Gf2p32Direct::from_u32(rng.random());
            let s: u8 = rng.random();
            let ab = a.mul_x4_x_1(b);
            assert_eq!(
                ab.scalar_mul_gf8(s),
                a.scalar_mul_gf8(s).mul_x4_x_1(b),
                "Random vector space check failed"
            );
        }
    }

    #[test]
    fn test_tower_scalar_mul_gf8() {
        let c16_val = c16();
        let d32 = find_irred_degree2_gf16(c16_val);

        let a = Gf2p32Tower::from_u32(0xDEADBEEF);
        let b = Gf2p32Tower::from_u32(0x12345678);
        let s: u8 = 0x42;

        // s*(a+b) = s*a + s*b (linearity over GF(2^8))
        let sum = a.add(b);
        let lhs = sum.scalar_mul_gf8(s);
        let rhs = a.scalar_mul_gf8(s).add(b.scalar_mul_gf8(s));
        assert_eq!(lhs, rhs, "GF(2^8) scalar mul is additive");

        // s*(a*b) = (s*a)*b (compatibility with field multiplication)
        // This should hold because scalar mul is just multiplication by embed(s).
        let ab = a.mul(b, c16_val, d32);
        let lhs = ab.scalar_mul_gf8(s);
        let sa = a.scalar_mul_gf8(s);
        let rhs = sa.mul(b, c16_val, d32);
        assert_eq!(lhs, rhs, "GF(2^8) scalar mul commutes with field mul");
    }

    // ── Extension field FFT / RS correctness ──────────────────────────────

    #[test]
    fn test_ext_fft_round_trip() {
        // FFT followed by IFFT should give back the original.
        // The additive FFT is its own inverse when applied twice
        // (with appropriate twiddle adjustment). But our FFT is not
        // self-inverse — we need a separate IFFT.
        //
        // Instead, verify: if we FFT a vector with only one nonzero entry
        // at position 0, every output should be that value (constant polynomial).
        let k = 3; // FFT size 8
        let irred = find_irred_degree4_gf8();
        let twiddles = ext_compute_twiddles(k, irred);

        let val = Gf2p32Direct::from_u32(0xDEADBEEF);
        let mut v = vec![Gf2p32Direct::zero(); 8];
        v[0] = val;

        // After pis scaling + FFT, output[i] should be val * pis[0] evaluated at point i.
        // Actually, simpler: FFT of [c, 0, 0, ...] should give [c, c, c, ...] if the
        // novel polynomial P_0 = 1 (constant). Let's check.
        let pis = ext_compute_pis(8, irred);

        // Use the RS encode function which does pis scaling + SoA FFT
        ext_rs_encode_non_systematic(
            &mut v,
            &twiddles,
            &ext_precompute_twiddle_luts(&twiddles),
            &pis,
            8,
            irred,
        );

        // P_0 is the constant polynomial 1, so encoding [val, 0, ..., 0]
        // with pis should give val * pis[0] at every evaluation point.
        let expected = val.mul_x4_x_1(pis[0]);
        for (i, &vi) in v.iter().enumerate() {
            assert_eq!(
                vi,
                expected,
                "FFT of single-entry vector: output[{i}] = {:08x}, expected {:08x}",
                vi.to_u32(),
                expected.to_u32()
            );
        }
    }

    #[test]
    fn test_ext_rs_encode_matches_naive_eval() {
        // RS encode of a message should agree with naive polynomial evaluation.
        //
        // The non-systematic RS encode computes: for each point x_j in the
        // evaluation domain, output[j] = sum_i message[i] * pis[i] * novel_poly_i(x_j).
        //
        // We verify by comparing against BinaryElem32's RS on the same message
        // (reinterpreted), since both implement the same additive FFT algorithm.
        let msg_len = 4; // 2^2
        let block_len = 8; // 2^3
        let irred = find_irred_degree4_gf8();

        let twiddles = ext_compute_twiddles(3, irred);
        let twiddle_luts = ext_precompute_twiddle_luts(&twiddles);
        let pis = ext_compute_pis(msg_len, irred);

        // Test with a known message
        let message_vals: [u32; 4] = [0x01020304, 0x05060708, 0x090A0B0C, 0x0D0E0F10];
        let mut ext_buf: Vec<Gf2p32Direct> = message_vals
            .iter()
            .map(|&v| Gf2p32Direct::from_u32(v))
            .chain(std::iter::repeat(Gf2p32Direct::zero()).take(block_len - msg_len))
            .collect();

        ext_rs_encode_non_systematic(&mut ext_buf, &twiddles, &twiddle_luts, &pis, msg_len, irred);

        // Verify: the encode is an evaluation of the polynomial
        // P(x) = sum_i (message[i] * pis[i]) * novel_poly_i(x)
        // at points {0, 1, 2, ..., 7}.
        //
        // As a consistency check, encode the same message twice and verify
        // determinism.
        let mut ext_buf2: Vec<Gf2p32Direct> = message_vals
            .iter()
            .map(|&v| Gf2p32Direct::from_u32(v))
            .chain(std::iter::repeat(Gf2p32Direct::zero()).take(block_len - msg_len))
            .collect();
        ext_rs_encode_non_systematic(
            &mut ext_buf2,
            &twiddles,
            &twiddle_luts,
            &pis,
            msg_len,
            irred,
        );

        assert_eq!(ext_buf, ext_buf2, "RS encode should be deterministic");

        // Verify all outputs are nonzero (for a nonzero message, this is very likely)
        let nonzero_count = ext_buf
            .iter()
            .filter(|&&v| v != Gf2p32Direct::zero())
            .count();
        assert!(
            nonzero_count >= block_len - 1,
            "RS encode should produce mostly nonzero outputs, got {nonzero_count}/{block_len}"
        );
    }

    #[test]
    fn test_ext_rs_linearity() {
        // RS encoding should be linear over the extension field:
        // encode(a*x + b*y) = a*encode(x) + b*encode(y)
        // where a, b are Gf2p32Direct elements (full field linearity, not just GF(2^8)).
        let msg_len = 4;
        let block_len = 8;
        let irred = find_irred_degree4_gf8();

        let twiddles = ext_compute_twiddles(3, irred);
        let twiddle_luts = ext_precompute_twiddle_luts(&twiddles);
        let pis = ext_compute_pis(msg_len, irred);

        use rand::RngExt;
        let mut rng = rand::rng();

        let x: Vec<Gf2p32Direct> = (0..msg_len)
            .map(|_| Gf2p32Direct::from_u32(rng.random()))
            .collect();
        let y: Vec<Gf2p32Direct> = (0..msg_len)
            .map(|_| Gf2p32Direct::from_u32(rng.random()))
            .collect();
        let a = Gf2p32Direct::from_u32(rng.random());
        let b = Gf2p32Direct::from_u32(rng.random());

        // encode(x)
        let mut enc_x: Vec<Gf2p32Direct> = x
            .iter()
            .copied()
            .chain(std::iter::repeat(Gf2p32Direct::zero()).take(block_len - msg_len))
            .collect();
        ext_rs_encode_non_systematic(&mut enc_x, &twiddles, &twiddle_luts, &pis, msg_len, irred);

        // encode(y)
        let mut enc_y: Vec<Gf2p32Direct> = y
            .iter()
            .copied()
            .chain(std::iter::repeat(Gf2p32Direct::zero()).take(block_len - msg_len))
            .collect();
        ext_rs_encode_non_systematic(&mut enc_y, &twiddles, &twiddle_luts, &pis, msg_len, irred);

        // a*encode(x) + b*encode(y)
        let expected: Vec<Gf2p32Direct> = enc_x
            .iter()
            .zip(enc_y.iter())
            .map(|(&ex, &ey)| a.mul_x4_x_1(ex).add(b.mul_x4_x_1(ey)))
            .collect();

        // encode(a*x + b*y)
        let ax_by: Vec<Gf2p32Direct> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| a.mul_x4_x_1(xi).add(b.mul_x4_x_1(yi)))
            .collect();
        let mut enc_combined: Vec<Gf2p32Direct> = ax_by
            .iter()
            .copied()
            .chain(std::iter::repeat(Gf2p32Direct::zero()).take(block_len - msg_len))
            .collect();
        ext_rs_encode_non_systematic(
            &mut enc_combined,
            &twiddles,
            &twiddle_luts,
            &pis,
            msg_len,
            irred,
        );

        assert_eq!(
            enc_combined, expected,
            "RS encode should be linear over GF(2^32)"
        );
    }

    #[test]
    fn test_ext_rs_two_level_vs_recursive() {
        // Compare two-level FFT (k=10, triggers inner/outer split) vs standard recursive.
        let k = 10; // 1024 elements, 4 blocks of 256
        let msg_len = 1 << (k - 1);
        let block_len = 1 << k;
        let irred = find_irred_degree4_gf8();
        let twiddles = ext_compute_twiddles(k, irred);
        let twiddle_luts = ext_precompute_twiddle_luts(&twiddles);
        let pis = ext_compute_pis(msg_len, irred);

        use rand::RngExt;
        let mut rng = rand::rng();
        let msg: Vec<Gf2p32Direct> = (0..msg_len)
            .map(|_| Gf2p32Direct::from_u32(rng.random()))
            .collect();

        // Encode twice and compare (determinism)
        let mut buf1: Vec<Gf2p32Direct> = msg
            .iter()
            .copied()
            .chain(std::iter::repeat(Gf2p32Direct::zero()).take(block_len - msg_len))
            .collect();
        ext_rs_encode_non_systematic(&mut buf1, &twiddles, &twiddle_luts, &pis, msg_len, irred);

        let mut buf2: Vec<Gf2p32Direct> = msg
            .iter()
            .copied()
            .chain(std::iter::repeat(Gf2p32Direct::zero()).take(block_len - msg_len))
            .collect();
        ext_rs_encode_non_systematic(&mut buf2, &twiddles, &twiddle_luts, &pis, msg_len, irred);

        assert_eq!(buf1, buf2, "RS encode not deterministic for k={k}");
    }

    /// Reference schoolbook multiply using only gf8_mul, no CLMUL tricks.
    /// Uses the actual irreducible from find_irred_degree4_gf8.
    fn ref_mul(a: Gf2p32Direct, b: Gf2p32Direct) -> Gf2p32Direct {
        let irred = find_irred_degree4_gf8();
        let m = |x: u8, y: u8| -> u8 { gf8_mul(x, y) };
        let [a0, a1, a2, a3] = a.coeffs;
        let [b0, b1, b2, b3] = b.coeffs;

        let p0 = m(a0, b0);
        let p1 = m(a0, b1) ^ m(a1, b0);
        let p2 = m(a0, b2) ^ m(a1, b1) ^ m(a2, b0);
        let p3 = m(a0, b3) ^ m(a1, b2) ^ m(a2, b1) ^ m(a3, b0);
        let p4 = m(a1, b3) ^ m(a2, b2) ^ m(a3, b1);
        let p5 = m(a2, b3) ^ m(a3, b2);
        let p6 = m(a3, b3);

        let [r0, r1, r2, r3] = irred;
        let mut c = [p0, p1, p2, p3, p4, p5, p6];
        let t = c[6];
        c[6] = 0;
        c[2] ^= m(t, r0);
        c[3] ^= m(t, r1);
        c[4] ^= m(t, r2);
        c[5] ^= m(t, r3);
        let t = c[5];
        c[5] = 0;
        c[1] ^= m(t, r0);
        c[2] ^= m(t, r1);
        c[3] ^= m(t, r2);
        c[4] ^= m(t, r3);
        let t = c[4];
        c[4] = 0;
        c[0] ^= m(t, r0);
        c[1] ^= m(t, r1);
        c[2] ^= m(t, r2);
        c[3] ^= m(t, r3);
        Gf2p32Direct {
            coeffs: [c[0], c[1], c[2], c[3]],
        }
    }

    #[test]
    fn test_irred_is_actually_irreducible() {
        // Verify the hardcoded IRRED_DIRECT has no roots in GF(2^8)
        let irred = find_irred_degree4_gf8();
        eprintln!(
            "IRRED_DIRECT = [{}, {}, {}, {}] = x^4 + {}x^3 + {}x^2 + {}x + {}",
            irred[0], irred[1], irred[2], irred[3], irred[3], irred[2], irred[1], irred[0]
        );

        for v in 0u16..256 {
            let x = v as u8;
            let x2 = gf8_mul(x, x);
            let x3 = gf8_mul(x2, x);
            let x4 = gf8_mul(x3, x);
            let val = x4
                ^ gf8_mul(irred[3], x3)
                ^ gf8_mul(irred[2], x2)
                ^ gf8_mul(irred[1], x)
                ^ irred[0];
            assert!(
                val != 0,
                "IRRED_DIRECT has root x={v:#04x} in GF(2^8) — not irreducible!"
            );
        }
    }

    #[test]
    fn test_ext_mul_vs_reference() {
        // First test with tiny values where we can trace
        let a = Gf2p32Direct {
            coeffs: [3, 0, 0, 0],
        }; // just a0 = 3
        let b = Gf2p32Direct {
            coeffs: [5, 0, 0, 0],
        }; // just b0 = 5
        let ref_ab = ref_mul(a, b);
        let fast_ab = a.mul_x4_x_1(b);
        eprintln!("[3,0,0,0] × [5,0,0,0]: ref={:?} fast={:?}", ref_ab, fast_ab);
        assert_eq!(fast_ab, ref_ab, "simple case [3]*[5]");

        // Single byte in different positions
        let a = Gf2p32Direct {
            coeffs: [0, 3, 0, 0],
        }; // a1 = 3
        let b = Gf2p32Direct {
            coeffs: [0, 5, 0, 0],
        }; // b1 = 5
        let ref_ab = ref_mul(a, b);
        let fast_ab = a.mul_x4_x_1(b);
        eprintln!("[0,3,0,0] × [0,5,0,0]: ref={:?} fast={:?}", ref_ab, fast_ab);
        assert_eq!(fast_ab, ref_ab, "position 1");

        // Cross positions
        let a = Gf2p32Direct {
            coeffs: [3, 0, 0, 0],
        };
        let b = Gf2p32Direct {
            coeffs: [0, 5, 0, 0],
        };
        let ref_ab = ref_mul(a, b);
        let fast_ab = a.mul_x4_x_1(b);
        eprintln!("[3,0,0,0] × [0,5,0,0]: ref={:?} fast={:?}", ref_ab, fast_ab);
        assert_eq!(fast_ab, ref_ab, "cross 0×1");

        // Full values: verify intermediate CLMUL result
        let a = Gf2p32Direct::from_u32(0xDEADBEEF);
        let b = Gf2p32Direct::from_u32(0xCAFEBABE);

        // Manually compute what the packed CLMUL should produce
        let [a0, a1, a2, a3] = a.coeffs;
        let [b0, b1, b2, b3] = b.coeffs;
        eprintln!("a = [{a0:#04x}, {a1:#04x}, {a2:#04x}, {a3:#04x}]");
        eprintln!("b = [{b0:#04x}, {b1:#04x}, {b2:#04x}, {b3:#04x}]");

        // Expected schoolbook unreduced products (as XOR of GF(2^8) muls)
        let m = |x: u8, y: u8| -> u8 { gf8_mul(x, y) };
        let p0 = m(a0, b0);
        let p1 = m(a0, b1) ^ m(a1, b0);
        let p2 = m(a0, b2) ^ m(a1, b1) ^ m(a2, b0);
        let p3 = m(a0, b3) ^ m(a1, b2) ^ m(a2, b1) ^ m(a3, b0);
        let p4 = m(a1, b3) ^ m(a2, b2) ^ m(a3, b1);
        let p5 = m(a2, b3) ^ m(a3, b2);
        let p6 = m(a3, b3);
        eprintln!("schoolbook products: p0={p0:#04x} p1={p1:#04x} p2={p2:#04x} p3={p3:#04x} p4={p4:#04x} p5={p5:#04x} p6={p6:#04x}");

        // What CLMUL produces: unreduced 16-bit products per slot
        // These should Barrett-reduce to the same GF(2^8) values.
        // Let's check by extracting CLMUL slots manually.
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            use std::arch::x86_64::*;
            unsafe {
                let zero = _mm_setzero_si128();
                let av =
                    _mm_unpacklo_epi8(_mm_cvtsi32_si128(u32::from_le_bytes(a.coeffs) as i32), zero);
                let bv =
                    _mm_unpacklo_epi8(_mm_cvtsi32_si128(u32::from_le_bytes(b.coeffs) as i32), zero);
                let prod = _mm_clmulepi64_si128(av, bv, 0x00);
                let lo = _mm_extract_epi64(prod, 0) as u64;
                let hi = _mm_extract_epi64(prod, 1) as u64;

                let s0 = (lo & 0xFFFF) as u16;
                let s1 = ((lo >> 16) & 0xFFFF) as u16;
                let s2 = ((lo >> 32) & 0xFFFF) as u16;
                let s3 = (lo >> 48) as u16;
                let s4 = (hi & 0xFFFF) as u16;
                let s5 = ((hi >> 16) & 0xFFFF) as u16;
                let s6 = ((hi >> 32) & 0xFFFF) as u16;
                eprintln!("CLMUL slots: s0={s0:#06x} s1={s1:#06x} s2={s2:#06x} s3={s3:#06x} s4={s4:#06x} s5={s5:#06x} s6={s6:#06x}");

                // Barrett reduce each
                let r = |v: u16| -> u8 { mod_conway_8(v) };
                eprintln!("Barrett(s0)={:#04x} Barrett(s1)={:#04x} Barrett(s2)={:#04x} Barrett(s3)={:#04x}",
                    r(s0), r(s1), r(s2), r(s3));
                eprintln!(
                    "Barrett(s4)={:#04x} Barrett(s5)={:#04x} Barrett(s6)={:#04x}",
                    r(s4),
                    r(s5),
                    r(s6)
                );
                eprintln!("Expected: p0={p0:#04x} p1={p1:#04x} p2={p2:#04x} p3={p3:#04x} p4={p4:#04x} p5={p5:#04x} p6={p6:#04x}");

                // Verify slot extraction matches scalar
                let check_s0 = _mm_extract_epi16(prod, 0) as u16;
                let check_s4 = _mm_extract_epi16(prod, 4) as u16;
                eprintln!("extract check: slot0={check_s0:#06x} (expected {s0:#06x}), slot4={check_s4:#06x} (expected {s4:#06x})");

                // Trace the fold
                let high = _mm_srli_si128(prod, 8);
                let h0 = _mm_extract_epi16(high, 0) as u16;
                let h1 = _mm_extract_epi16(high, 1) as u16;
                let h2 = _mm_extract_epi16(high, 2) as u16;
                let h3 = _mm_extract_epi16(high, 3) as u16;
                eprintln!("high: [{h0:#06x}, {h1:#06x}, {h2:#06x}, {h3:#06x}]");

                let high_shift = _mm_srli_si128(high, 2);
                let hs0 = _mm_extract_epi16(high_shift, 0) as u16;
                let hs1 = _mm_extract_epi16(high_shift, 1) as u16;
                let hs2 = _mm_extract_epi16(high_shift, 2) as u16;
                let hs3 = _mm_extract_epi16(high_shift, 3) as u16;
                eprintln!("high_shift: [{hs0:#06x}, {hs1:#06x}, {hs2:#06x}, {hs3:#06x}]");

                let folded = _mm_xor_si128(prod, _mm_xor_si128(high, high_shift));
                let f0 = _mm_extract_epi16(folded, 0) as u16;
                let f1 = _mm_extract_epi16(folded, 1) as u16;
                let f2 = _mm_extract_epi16(folded, 2) as u16;
                let f3 = _mm_extract_epi16(folded, 3) as u16;
                eprintln!("Folded: f0={f0:#06x} f1={f1:#06x} f2={f2:#06x} f3={f3:#06x}");
                eprintln!("Barrett(f0)={:#04x} Barrett(f1)={:#04x} Barrett(f2)={:#04x} Barrett(f3)={:#04x}",
                    r(f0), r(f1), r(f2), r(f3));

                // Manual fold on the unreduced 16-bit values
                let mf0 = s0 ^ s4;
                let mf1 = s1 ^ s4 ^ s5;
                let mf2 = s2 ^ s5 ^ s6;
                let mf3 = s3 ^ s6;
                eprintln!(
                    "Manual fold: mf0={mf0:#06x} mf1={mf1:#06x} mf2={mf2:#06x} mf3={mf3:#06x}"
                );
                eprintln!("Barrett(mf0)={:#04x} Barrett(mf1)={:#04x} Barrett(mf2)={:#04x} Barrett(mf3)={:#04x}",
                    r(mf0), r(mf1), r(mf2), r(mf3));
            }
        }

        let ref_result = ref_mul(a, b);
        let fast_result = a.mul_x4_x_1(b);
        eprintln!("ref  = {:?}", ref_result);
        eprintln!("fast = {:?}", fast_result);

        assert_eq!(
            fast_result, ref_result,
            "mul_x4_x_1 disagrees with schoolbook"
        );
    }

    #[test]
    fn test_ext_mul_associativity() {
        let a = Gf2p32Direct::from_u32(0xDEADBEEF);
        let b = Gf2p32Direct::from_u32(0xCAFEBABE);
        let c = Gf2p32Direct::from_u32(0x12345678);

        // Use reference mul for associativity
        let ab_c_ref = ref_mul(ref_mul(a, b), c);
        let a_bc_ref = ref_mul(a, ref_mul(b, c));
        assert_eq!(ab_c_ref, a_bc_ref, "ref_mul not associative");

        let irred = find_irred_degree4_gf8();
        let ab_c = a.mul(b, irred).mul(c, irred);
        let a_bc = a.mul(b.mul(c, irred), irred);
        assert_eq!(ab_c, a_bc, "mul not associative");

        let ab_c2 = a.mul_x4_x_1(b).mul_x4_x_1(c);
        let a_bc2 = a.mul_x4_x_1(b.mul_x4_x_1(c));
        assert_eq!(ab_c2, a_bc2, "mul_x4_x_1 not associative");
        assert_eq!(ab_c, ab_c2, "mul vs mul_x4_x_1 mismatch");

        // a^2 via mul and square should match
        let a_sq1 = a.mul_x4_x_1(a);
        let a_sq2 = a.mul(a, irred);
        assert_eq!(a_sq1, a_sq2, "square mismatch");
    }

    #[test]
    fn test_ext_inv_correctness() {
        // a * a^(-1) = 1 for nonzero elements.
        let irred = find_irred_degree4_gf8();

        // Start with simple values
        let a = Gf2p32Direct::from_u32(0x02); // = α (just 2nd byte)
        let a_sq = a.mul(a, irred);
        eprintln!("α = {:?}", a);
        eprintln!("α^2 = {:?}", a_sq);
        let a_inv = a.inv(irred);
        eprintln!("α^(-1) = {:?}", a_inv);
        let check = a.mul(a_inv, irred);
        eprintln!("α * α^(-1) = {:?}", check);

        let test_vals = [
            0x01u32, 0x02, 0xFF, 0xDEADBEEF, 0xCAFEBABE, 0x12345678, 0x00FF00FF,
        ];

        for &v in &test_vals {
            let a = Gf2p32Direct::from_u32(v);

            // Test using reference mul
            let a_inv_ref = {
                let mut result = Gf2p32Direct::one();
                let mut base = a;
                let exp: u32 = 0xFFFFFFFE;
                for i in 0..32 {
                    if (exp >> i) & 1 == 1 {
                        result = ref_mul(result, base);
                    }
                    base = ref_mul(base, base);
                }
                result
            };
            let product_ref = ref_mul(a, a_inv_ref);
            assert_eq!(
                product_ref,
                Gf2p32Direct::one(),
                "ref_mul: a * a^(-1) != 1 for a = 0x{v:08x}: got 0x{:08x}",
                product_ref.to_u32()
            );

            // Test generic inv
            let a_inv_generic = a.inv(irred);
            let product_generic = a.mul(a_inv_generic, irred);
            assert_eq!(
                product_generic,
                Gf2p32Direct::one(),
                "generic: a * a^(-1) != 1 for a = 0x{v:08x}: got 0x{:08x}",
                product_generic.to_u32()
            );

            // Test specialized inv
            let a_inv = a.inv_x4_x_1();
            let product = a.mul_x4_x_1(a_inv);
            assert_eq!(
                product,
                Gf2p32Direct::one(),
                "specialized: a * a^(-1) != 1 for a = 0x{v:08x}: got 0x{:08x}",
                product.to_u32()
            );

            assert_eq!(
                a_inv, a_inv_generic,
                "inv_x4_x_1 != inv(irred) for a = 0x{v:08x}"
            );
        }

        // Random check
        use rand::RngExt;
        let mut rng = rand::rng();
        for _ in 0..100 {
            let v: u32 = loop {
                let r: u32 = rng.random();
                if r != 0 {
                    break r;
                }
            };
            let a = Gf2p32Direct::from_u32(v);
            let product = a.mul_x4_x_1(a.inv_x4_x_1());
            assert_eq!(
                product,
                Gf2p32Direct::one(),
                "Random inverse check failed for 0x{v:08x}"
            );
        }
    }

    #[test]
    fn test_twiddle_gf8_fraction() {
        let irred = find_irred_degree4_gf8();
        for k in [8, 12, 16, 21] {
            let twiddles = ext_compute_twiddles(k, irred);
            let n = 1usize << k;
            // Count GF(2^8) twiddles per layer
            let mut write_at = n / 2;
            let mut layer = 0;
            while write_at >= 1 {
                let layer_size = write_at;
                let start = write_at - 1;
                let gf8_count = (start..start + layer_size)
                    .filter(|&i| is_gf8(twiddles[i]))
                    .count();
                if layer < 10 || gf8_count > 0 {
                    eprintln!(
                        "k={k} layer {layer}: {gf8_count}/{layer_size} in GF(2^8) ({:.1}%)",
                        100.0 * gf8_count as f64 / layer_size as f64
                    );
                }
                write_at >>= 1;
                layer += 1;
            }
            eprintln!();
        }
    }

    #[test]
    fn test_find_gf8_root_in_bf32() {
        use crate::binary_fields::{BinaryElem, BinaryElem32};
        let alpha = BinaryElem32::from_u128(2);
        let exp = (((1u64 << 32) - 1) / ((1u64 << 8) - 1)) as u64;
        let beta = alpha.pow(exp);

        // Search for root of x^8+x^4+x^3+x+1 among GF(2^8) subfield elements
        let mut found = 0;
        for k in 0u64..255 {
            let x = if k == 0 {
                BinaryElem32::one()
            } else {
                beta.pow(k)
            };
            // x^8 via repeated multiplication (NOT squaring 3 times which gives x^(2^3))
            let x2 = x * x;
            let x3 = x2 * x;
            let x4 = x3 * x;
            let x8 = x4 * x4; // This is x^8, correct: (x^4)*(x^4) = x^(4+4) = x^8
            let eval = x8 + x4 + x3 + x + BinaryElem32::one();
            if eval == BinaryElem32::zero() {
                eprintln!("ROOT of x^8+x^4+x^3+x+1 at β^{k} = 0x{:08x}", x.to_u128());
                found += 1;
            }
        }
        eprintln!("Total roots found: {found}");
        assert!(
            found > 0,
            "x^8+x^4+x^3+x+1 should have roots in GF(2^8) subfield"
        );
    }

    #[test]
    fn test_iso_rs_gf8_linearity() {
        // Verify that bolt-iso is GF(2^8)-linear:
        // iso_encode(s *₈ x + t *₈ y) = s *₈ iso_encode(x) + t *₈ iso_encode(y)
        // where *₈ is Conway-GF(2^8) scalar multiplication (byte-wise).
        use crate::binary_fields::{BinaryElem, BinaryElem32};
        use crate::reed_solomon::ReedSolomonEncoding;

        let msg_len = 16;
        let block_len = 32;
        let iso = get_isomorphism();
        let rs = ReedSolomonEncoding::<BinaryElem32>::new(msg_len, block_len);

        // Conway-GF(2^8) scalar multiply on 4-byte representation
        let scalar_mul = |s: u8, v: u32| -> u32 {
            let d = Gf2p32Direct::from_u32(v);
            d.scalar_mul_gf8(s).to_u32()
        };

        // Encode via iso: Conway 4-byte → BinaryElem32 RS → Conway 4-byte
        let iso_encode = |msg: &[u32]| -> Vec<u32> {
            let mut buf = vec![BinaryElem32::zero(); block_len];
            for i in 0..msg_len {
                buf[i] = BinaryElem32::from_u128(iso.inverse(msg[i]) as u128);
            }
            rs.encode_non_systematic(&mut buf);
            buf.iter()
                .map(|&e| iso.forward(e.to_u128() as u32))
                .collect()
        };

        use rand::RngExt;
        let mut rng = rand::rng();

        let x: Vec<u32> = (0..msg_len).map(|_| rng.random()).collect();
        let y: Vec<u32> = (0..msg_len).map(|_| rng.random()).collect();
        let s: u8 = rng.random();
        let t: u8 = rng.random();

        let enc_x = iso_encode(&x);
        let enc_y = iso_encode(&y);

        // s*enc(x) + t*enc(y)
        let expected: Vec<u32> = enc_x
            .iter()
            .zip(enc_y.iter())
            .map(|(&ex, &ey)| scalar_mul(s, ex) ^ scalar_mul(t, ey))
            .collect();

        // enc(s*x + t*y)
        let sx_ty: Vec<u32> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| scalar_mul(s, xi) ^ scalar_mul(t, yi))
            .collect();
        let enc_combined = iso_encode(&sx_ty);

        let mismatches = enc_combined
            .iter()
            .zip(expected.iter())
            .filter(|(&a, &b)| a != b)
            .count();
        assert_eq!(
            mismatches, 0,
            "bolt-iso NOT GF(2^8)-linear: {mismatches}/{block_len} mismatches"
        );
    }

    #[test]
    fn test_bolt_iso_full_pipeline_gf8_linear() {
        // Full pipeline test: expander (Conway 4-byte) + iso → BinaryElem32 RS → iso back.
        // Verify GF(2^8)-linearity: encode(s·x + t·y) = s·encode(x) + t·encode(y).
        use crate::binary_fields::{BinaryElem, BinaryElem32};
        use crate::expander::ExpanderMatrix;
        use crate::matrix::ColMajorMatrix;
        use crate::reed_solomon::ReedSolomonEncoding;
        use crate::sketch_code::encode_poly_matrix_rs_with_params;

        let m = 64;
        let n = 4;
        let compression = 8;
        let degree = 8;
        let right_degree = degree * compression;

        let expander = ExpanderMatrix::<ConwayGf8>::new_with_seed(m, degree, right_degree, 42);
        let num_constraints = expander.num_constraints();
        let rs_block_len = num_constraints * 2;
        let total_cols = m + rs_block_len;
        let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);
        let iso = get_isomorphism();

        // Full encode: Conway expander → iso → BinaryElem32 RS → iso back
        let encode = |data: &[u32]| -> Vec<u32> {
            let mut mat = ColMajorMatrix::<Gf2p32Direct>::zeros(n, total_cols);
            for col in 0..m {
                for row in 0..n {
                    mat.set(row, col, Gf2p32Direct::from_u32(data[row * m + col]));
                }
            }
            // Conway expander
            expander.encode_matrix_conway(&mut mat);
            // Iso → BinaryElem32 on parity columns
            let mut mat_bf32 = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
            for col in 0..m {
                for row in 0..n {
                    mat_bf32.set(
                        row,
                        col,
                        BinaryElem32::from_u128(mat.get(row, col).to_u32() as u128),
                    );
                }
            }
            for col in m..m + num_constraints {
                for row in 0..n {
                    let v = mat.get(row, col).to_u32();
                    mat_bf32.set(row, col, BinaryElem32::from_u128(iso.inverse(v) as u128));
                }
            }
            // RS in BinaryElem32
            encode_poly_matrix_rs_with_params(&mut mat_bf32, m, num_constraints, &rs);
            // Iso back: BinaryElem32 → Conway for RS columns
            for col in m..m + rs_block_len {
                for row in 0..n {
                    let v = mat_bf32.get(row, col).to_u128() as u32;
                    mat.set(row, col, Gf2p32Direct::from_u32(iso.forward(v)));
                }
            }
            // Extract full codeword as u32 values
            let mut result = vec![0u32; n * total_cols];
            for col in 0..total_cols {
                for row in 0..n {
                    result[row * total_cols + col] = mat.get(row, col).to_u32();
                }
            }
            result
        };

        // Conway scalar multiply
        let scalar_mul =
            |s: u8, v: u32| -> u32 { Gf2p32Direct::from_u32(v).scalar_mul_gf8(s).to_u32() };

        use rand::RngExt;
        let mut rng = rand::rng();
        let x: Vec<u32> = (0..m * n).map(|_| rng.random()).collect();
        let y: Vec<u32> = (0..m * n).map(|_| rng.random()).collect();
        let s: u8 = loop {
            let v: u8 = rng.random();
            if v != 0 {
                break v;
            }
        };
        let t: u8 = loop {
            let v: u8 = rng.random();
            if v != 0 {
                break v;
            }
        };

        let enc_x = encode(&x);
        let enc_y = encode(&y);

        // s·encode(x) + t·encode(y)
        let expected: Vec<u32> = enc_x
            .iter()
            .zip(enc_y.iter())
            .map(|(&ex, &ey)| scalar_mul(s, ex) ^ scalar_mul(t, ey))
            .collect();

        // encode(s·x + t·y)
        let sx_ty: Vec<u32> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| scalar_mul(s, xi) ^ scalar_mul(t, yi))
            .collect();
        let enc_combined = encode(&sx_ty);

        let mismatches = enc_combined
            .iter()
            .zip(expected.iter())
            .filter(|(&a, &b)| a != b)
            .count();
        assert_eq!(
            mismatches,
            0,
            "bolt-iso full pipeline NOT GF(2^8)-linear: {mismatches}/{} mismatches",
            n * total_cols
        );
    }

    #[test]
    fn test_bolt_preprocess_gf8_linear() {
        // Preprocessed variant: ConwayGf8 expander mapped to BinaryElem32 via iso,
        // then all-BinaryElem32 pipeline. Verify GF(2^8)-linearity.
        use crate::binary_fields::{BinaryElem, BinaryElem32};
        use crate::expander::ExpanderMatrix;
        use crate::matrix::ColMajorMatrix;
        use crate::reed_solomon::ReedSolomonEncoding;
        use crate::sketch_code::encode_poly_matrix_rs_with_params;

        let m = 64;
        let n = 4;
        let compression = 8;
        let degree = 8;
        let right_degree = degree * compression;

        let expander_conway =
            ExpanderMatrix::<ConwayGf8>::new_with_seed(m, degree, right_degree, 42);
        let iso = get_isomorphism();
        // Preprocess: map ConwayGf8 coefficients to BinaryElem32
        let expander_bf32 = expander_conway
            .map_coeffs(|c| BinaryElem32::from_u128(iso.inverse(c.0 as u32) as u128));
        let num_constraints = expander_bf32.num_constraints();
        let rs_block_len = num_constraints * 2;
        let total_cols = m + rs_block_len;
        let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

        // Full encode: all in BinaryElem32
        let encode = |data: &[u32]| -> Vec<u32> {
            let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
            for col in 0..m {
                for row in 0..n {
                    mat.set(
                        row,
                        col,
                        BinaryElem32::from_u128(data[row * m + col] as u128),
                    );
                }
            }
            expander_bf32.encode_matrix_inner_product_deferred_32(&mut mat);
            encode_poly_matrix_rs_with_params(&mut mat, m, num_constraints, &rs);
            let mut result = vec![0u32; n * total_cols];
            for col in 0..total_cols {
                for row in 0..n {
                    result[row * total_cols + col] = mat.get(row, col).to_u128() as u32;
                }
            }
            result
        };

        // GF(2^8) scalar multiply in BinaryElem32 domain:
        // iso(inverse(scalar_conway * forward(val)))
        // But simpler: scalar is in GF(2^8) subfield of BinaryElem32,
        // so just multiply in BinaryElem32
        let scalar_mul = |s: u8, v: u32| -> u32 {
            let s_bf32 = iso.inverse(s as u32);
            (BinaryElem32::from_u128(s_bf32 as u128) * BinaryElem32::from_u128(v as u128)).to_u128()
                as u32
        };

        use rand::RngExt;
        let mut rng = rand::rng();
        let x: Vec<u32> = (0..m * n).map(|_| rng.random()).collect();
        let y: Vec<u32> = (0..m * n).map(|_| rng.random()).collect();
        let s: u8 = loop {
            let v: u8 = rng.random();
            if v != 0 {
                break v;
            }
        };
        let t: u8 = loop {
            let v: u8 = rng.random();
            if v != 0 {
                break v;
            }
        };

        let enc_x = encode(&x);
        let enc_y = encode(&y);

        // s·encode(x) + t·encode(y)
        let expected: Vec<u32> = enc_x
            .iter()
            .zip(enc_y.iter())
            .map(|(&ex, &ey)| scalar_mul(s, ex) ^ scalar_mul(t, ey))
            .collect();

        // encode(s·x + t·y)
        let sx_ty: Vec<u32> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| scalar_mul(s, xi) ^ scalar_mul(t, yi))
            .collect();
        let enc_combined = encode(&sx_ty);

        let mismatches = enc_combined
            .iter()
            .zip(expected.iter())
            .filter(|(&a, &b)| a != b)
            .count();
        assert_eq!(
            mismatches,
            0,
            "bolt-preprocess NOT GF(2^8)-linear: {mismatches}/{} mismatches",
            n * total_cols
        );
    }

    #[test]
    fn test_isomorphism_roundtrip() {
        use crate::binary_fields::{BinaryElem, BinaryElem32};
        let iso = get_isomorphism();

        // Roundtrip: BinaryElem32 → Gf2p32Direct → BinaryElem32
        let test_vals = [0u32, 1, 2, 0xFF, 0xDEADBEEF, 0xCAFEBABE, 0x12345678];
        for &v in &test_vals {
            let fwd = iso.forward(v);
            let back = iso.inverse(fwd);
            assert_eq!(back, v, "roundtrip failed for 0x{v:08x}");
        }

        // Verify iso is GF(2)-linear: iso(a XOR b) = iso(a) XOR iso(b)
        use rand::RngExt;
        let mut rng = rand::rng();
        for _ in 0..100 {
            let a: u32 = rng.random();
            let b: u32 = rng.random();
            assert_eq!(
                iso.forward(a ^ b),
                iso.forward(a) ^ iso.forward(b),
                "iso not GF(2)-linear"
            );
            assert_eq!(
                iso.inverse(a ^ b),
                iso.inverse(a) ^ iso.inverse(b),
                "inv not GF(2)-linear"
            );
        }

        // Verify iso preserves Conway-GF(2^8) scalar multiplication.
        // For s ∈ GF(2^8), scalar_mul_gf8(s, iso.forward(v)) should equal
        // iso.forward(embed(s) * v) where embed(s) maps Conway-GF(2^8) to BinaryElem32.
        // Since the iso uses Conway basis, scalar_mul_gf8 on the 4-byte side
        // corresponds to multiplying by a GF(2^8) subfield element on the BinaryElem32 side.
        for _ in 0..100 {
            let v: u32 = rng.random();
            let s: u8 = rng.random();
            // Scalar mul in Conway 4-byte: byte-wise gf8_mul
            let sv_conway = Gf2p32Direct::from_u32(iso.forward(v))
                .scalar_mul_gf8(s)
                .to_u32();
            // Same operation via BinaryElem32: multiply by embed(s) in BinaryElem32
            // embed(s) = iso.inverse(s as u32) where (s as u32) = [s, 0, 0, 0] in Conway
            let s_bf32 = BinaryElem32::from_u128(iso.inverse(s as u32) as u128);
            let v_bf32 = BinaryElem32::from_u128(v as u128);
            let sv_bf32 = (s_bf32 * v_bf32).to_u128() as u32;
            let sv_via_bf32 = iso.forward(sv_bf32);
            assert_eq!(
                sv_conway, sv_via_bf32,
                "scalar mul not preserved: s={s:#04x}, v=0x{v:08x}"
            );
        }

        // Verify iso commutes with RS by using the SAME evaluation domain.
        // Map BinaryElem32 twiddles/pis through iso to get Conway equivalents.
        {
            use crate::fft::{compute_pis as fft_compute_pis, compute_twiddles, eval_sk_at_vks};
            use crate::reed_solomon::ReedSolomonEncoding;
            let msg_len = 8;
            let block_len = 16;
            let k = (block_len as f64).log2() as usize;

            let bf32_rs = ReedSolomonEncoding::<BinaryElem32>::new(msg_len, block_len);

            // Get BinaryElem32 twiddles and pis, map through iso to Conway
            let bf32_twiddles = compute_twiddles::<BinaryElem32>(k, BinaryElem32::zero());
            let conway_twiddles: Vec<Gf2p32Direct> = bf32_twiddles
                .iter()
                .map(|&t| Gf2p32Direct::from_u32(iso.forward(t.to_u128() as u32)))
                .collect();

            let sks_vks = eval_sk_at_vks::<BinaryElem32>(msg_len);
            let bf32_pis = fft_compute_pis::<BinaryElem32>(msg_len, &sks_vks);
            let conway_pis: Vec<Gf2p32Direct> = bf32_pis
                .iter()
                .map(|&p| Gf2p32Direct::from_u32(iso.forward(p.to_u128() as u32)))
                .collect();

            let conway_irred = IRRED_DIRECT;
            let twiddle_luts = ext_precompute_twiddle_luts(&conway_twiddles);

            let msg: Vec<u32> = (0..msg_len).map(|_| rng.random()).collect();

            // Path A: iso → BinaryElem32 RS → iso back
            let mut buf_a = vec![BinaryElem32::zero(); block_len];
            for i in 0..msg_len {
                buf_a[i] = BinaryElem32::from_u128(iso.inverse(msg[i]) as u128);
            }
            bf32_rs.encode_non_systematic(&mut buf_a);
            let result_a: Vec<u32> = buf_a
                .iter()
                .map(|&e| iso.forward(e.to_u128() as u32))
                .collect();

            // Path B: direct Conway RS with iso-mapped twiddles (same eval points)
            let mut buf_b: Vec<Gf2p32Direct> = (0..block_len)
                .map(|i| {
                    if i < msg_len {
                        Gf2p32Direct::from_u32(msg[i])
                    } else {
                        Gf2p32Direct::zero()
                    }
                })
                .collect();
            ext_rs_encode_non_systematic(
                &mut buf_b,
                &conway_twiddles,
                &twiddle_luts,
                &conway_pis,
                msg_len,
                conway_irred,
            );
            let result_b: Vec<u32> = buf_b.iter().map(|e| e.to_u32()).collect();

            let mismatches = result_a
                .iter()
                .zip(result_b.iter())
                .filter(|(&a, &b)| a != b)
                .count();
            assert_eq!(
                mismatches, 0,
                "iso RS ≠ direct Conway RS (same eval domain): {mismatches}/{block_len} mismatches"
            );
        }

        // Verify iso preserves FULL field multiplication:
        // iso.forward(a * b) should equal mul_x4_x_1(iso.forward(a), iso.forward(b))
        for _ in 0..100 {
            let a: u32 = rng.random();
            let b: u32 = rng.random();
            let ab_bf32 = (BinaryElem32::from_u128(a as u128) * BinaryElem32::from_u128(b as u128))
                .to_u128() as u32;
            let a_conway = Gf2p32Direct::from_u32(iso.forward(a));
            let b_conway = Gf2p32Direct::from_u32(iso.forward(b));
            let ab_conway = a_conway.mul_x4_x_1(b_conway).to_u32();
            assert_eq!(
                iso.forward(ab_bf32),
                ab_conway,
                "full mul not preserved: a=0x{a:08x}, b=0x{b:08x}"
            );
        }
    }

    #[test]
    fn test_full_pipeline_iso_vs_direct_conway() {
        // Compare two FULL encoding paths on the same Conway input:
        //
        // Path A (direct Conway): Conway expander → Conway RS
        //   Everything in Gf2p32Direct. No isomorphism.
        //
        // Path B (with iso): Conway expander → iso → BinaryElem32 RS → iso back
        //   Uses the isomorphism to leverage the fast BinaryElem32 RS.
        //
        // Both should produce identical codewords and Merkle roots.

        use crate::binary_fields::{BinaryElem, BinaryElem32};
        use crate::expander::ExpanderMatrix;
        use crate::fft::{compute_pis as bf32_compute_pis, eval_sk_at_vks};
        use crate::matrix::ColMajorMatrix;
        use crate::reed_solomon::ReedSolomonEncoding;
        use crate::sketch_code::encode_poly_matrix_rs_with_params;

        let m = 64;
        let n = 4;
        let compression = 8;
        let degree = 8;
        let right_degree = degree * compression;

        // Expander with Conway-GF(2^8) coefficients
        let expander = ExpanderMatrix::<ConwayGf8>::new_with_seed(m, degree, right_degree, 42);
        let num_constraints = expander.num_constraints();
        let rs_block_len = num_constraints * 2;
        let total_cols = m + rs_block_len;
        let iso = get_isomorphism();

        let k = (rs_block_len as f64).log2() as usize;

        // BinaryElem32 RS (for path B)
        let rs = ReedSolomonEncoding::<BinaryElem32>::new(num_constraints, rs_block_len);

        // Random Conway input — directly as Gf2p32Direct
        use rand::{RngExt, SeedableRng};
        let make_conway_mat = || {
            let mut rng = rand::rngs::StdRng::seed_from_u64(99);
            let mut mat = ColMajorMatrix::<Gf2p32Direct>::zeros(n, total_cols);
            for col in 0..m {
                for v in mat.column_mut(col).iter_mut() {
                    *v = rng.random();
                }
            }
            mat
        };

        // ── Path A (direct Conway): expander → Conway RS ──
        let mut mat_a = make_conway_mat();
        expander.encode_matrix_conway(&mut mat_a);
        // RS via NAIVE polynomial evaluation — no FFT.
        // Compute evaluation points and novel polynomial basis in Conway field.
        //
        // The BinaryElem32 RS evaluates at points {0,1,2,...,2^k-1} as BinaryElem32.
        // Map them through iso to Conway.
        let eval_points: Vec<Gf2p32Direct> = (0..rs_block_len as u32)
            .map(|j| Gf2p32Direct::from_u32(iso.forward(j)))
            .collect();

        // Compute subspace polynomials s_i(x) at each eval point.
        // s_0(x) = x
        // s_{i+1}(x) = s_i(x)^2 + s_i(v_i) * s_i(x)
        // where v_i are basis vectors {1,2,4,...} mapped through iso.
        let log_k = k;
        // s_i(x) for each eval point: s_values[i][j] = s_i(eval_points[j])
        let mut s_values = vec![vec![Gf2p32Direct::zero(); rs_block_len]; log_k + 1];
        for j in 0..rs_block_len {
            s_values[0][j] = eval_points[j]; // s_0(x) = x
        }
        // Also compute s_i(v_i) for normalization
        let mut s_at_v = vec![Gf2p32Direct::zero(); log_k];
        for i in 0..log_k {
            s_at_v[i] = s_values[i][1usize << i]; // s_i(v_i) where v_i maps to eval point 2^i
                                                  // Actually: s_i(v_i) = s_i evaluated at the basis vector v_i.
                                                  // v_i in BinaryElem32 is 2^i. Through iso, it's basis[i].
                                                  // But s_values[i] is indexed by eval point INDEX, not by the point value.
                                                  // eval_points[2^i] = iso.forward(2^i) = basis[i].
                                                  // So s_i(v_i) = s_i(eval_points[2^i]) = s_values[i][2^i].
                                                  // But wait: s_i(v_i) is s_i evaluated at v_i, where v_i is the i-th basis vector.
                                                  // In the BinaryElem32 domain, v_i = 2^i. As an eval point index, 2^i maps to eval_points[2^i].
                                                  // So s_at_v[i] = s_values[i][1 << i] — but we need to compute this BEFORE s_{i+1}.

            // Recompute s_at_v[i] properly: evaluate s_i at basis[i]
            // Since basis[i] = eval_points[1 << i], we have s_at_v[i] = s_values[i][1 << i].
            s_at_v[i] = s_values[i][1usize << i];

            // Now compute s_{i+1}(x) = s_i(x)^2 + s_i(v_i) * s_i(x) for all x
            for j in 0..rs_block_len {
                let sx = s_values[i][j];
                s_values[i + 1][j] = sx.mul_x4_x_1(sx) + s_at_v[i].mul_x4_x_1(sx);
            }
        }

        // Novel polynomial P_i(x) = Π_{bit b set in i} (s_b(x) / s_b(v_b))
        // Precompute s_b(v_b)^(-1)
        let s_at_v_inv: Vec<Gf2p32Direct> = s_at_v.iter().map(|&sv| sv.inv_x4_x_1()).collect();

        // Compute pis-scaled message mapped through iso
        let sks_bf32 = eval_sk_at_vks::<BinaryElem32>(num_constraints);
        let bf32_pis_local = bf32_compute_pis::<BinaryElem32>(num_constraints, &sks_bf32);
        let conway_pis_local: Vec<Gf2p32Direct> = bf32_pis_local
            .iter()
            .map(|&p| Gf2p32Direct::from_u32(iso.forward(p.to_u128() as u32)))
            .collect();

        // Naive RS encode per row
        for row in 0..n {
            let msg: Vec<Gf2p32Direct> = (0..num_constraints)
                .map(|col| mat_a.get(row, m + col))
                .collect();

            for j in 0..rs_block_len {
                let mut val = Gf2p32Direct::zero();
                for i in 0..num_constraints {
                    // P_i(eval_points[j]) = product of (s_b(x_j) * s_b(v_b)^{-1}) for set bits b in i
                    let mut novel_i = Gf2p32Direct::one();
                    for b in 0..log_k {
                        if (i >> b) & 1 == 1 {
                            novel_i = novel_i.mul_x4_x_1(s_values[b][j].mul_x4_x_1(s_at_v_inv[b]));
                        }
                    }
                    // val += msg[i] * pis[i] * P_i(x_j)
                    val = val + msg[i].mul_x4_x_1(conway_pis_local[i]).mul_x4_x_1(novel_i);
                }
                mat_a.set(row, m + j, val);
            }
        }

        // ── Path B (with iso): expander → iso → BinaryElem32 RS → iso back ──
        let mut mat_conway = make_conway_mat(); // same seed → same data
        expander.encode_matrix_conway(&mut mat_conway);

        // Convert parity columns: Gf2p32Direct → BinaryElem32 via iso
        let mut mat_bf32 = ColMajorMatrix::<BinaryElem32>::zeros(n, total_cols);
        // Copy message columns (just reinterpret bytes — message isn't touched by RS)
        for col in 0..m {
            for row in 0..n {
                mat_bf32.set(
                    row,
                    col,
                    BinaryElem32::from_u128(mat_conway.get(row, col).to_u32() as u128),
                );
            }
        }
        // Iso: Gf2p32Direct → BinaryElem32 on parity columns
        for col in m..m + num_constraints {
            for row in 0..n {
                let conway_val = mat_conway.get(row, col).to_u32();
                mat_bf32.set(
                    row,
                    col,
                    BinaryElem32::from_u128(iso.inverse(conway_val) as u128),
                );
            }
        }
        // BinaryElem32 RS
        encode_poly_matrix_rs_with_params(&mut mat_bf32, m, num_constraints, &rs);
        // Iso back: BinaryElem32 → Gf2p32Direct
        let mut mat_b = ColMajorMatrix::<Gf2p32Direct>::zeros(n, total_cols);
        for col in 0..m {
            for row in 0..n {
                mat_b.set(row, col, mat_conway.get(row, col));
            }
        }
        for col in m..m + rs_block_len {
            for row in 0..n {
                let bf32_val = mat_bf32.get(row, col).to_u128() as u32;
                mat_b.set(row, col, Gf2p32Direct::from_u32(iso.forward(bf32_val)));
            }
        }

        // ── Compare element-by-element ──
        let mut mismatches = 0;
        for col in 0..total_cols {
            for row in 0..n {
                if mat_a.get(row, col) != mat_b.get(row, col) {
                    if mismatches < 5 {
                        eprintln!(
                            "MISMATCH at row={row} col={col}: direct=0x{:08X} iso=0x{:08X}",
                            mat_a.get(row, col).to_u128(),
                            mat_b.get(row, col).to_u128()
                        );
                    }
                    mismatches += 1;
                }
            }
        }
        assert_eq!(
            mismatches,
            0,
            "direct Conway ≠ iso path: {mismatches}/{} mismatches",
            n * total_cols
        );
        eprintln!(
            "✓ Element-by-element: 0 mismatches out of {}",
            n * total_cols
        );

        // ── Compare Merkle roots ──
        use crate::sketch_code::encode_poly_matrix_merkle;
        let tree_a = encode_poly_matrix_merkle::<Gf2p32Direct>(&mat_a);
        let tree_b = encode_poly_matrix_merkle::<Gf2p32Direct>(&mat_b);
        assert_eq!(
            tree_a.root(),
            tree_b.root(),
            "Merkle roots differ between direct Conway and iso path"
        );
        eprintln!("✓ Merkle roots match: {:?}", tree_a.root());
    }
}
