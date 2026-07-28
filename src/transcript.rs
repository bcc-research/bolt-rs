//! Fiat-Shamir transcript for non-interactive proofs.
//!
//! Wraps a SHA-256 sponge: absorb field elements or byte slices,
//! squeeze deterministic field elements. The squeeze output is the
//! first `size_of::<T>()` bytes of the SHA-256 digest of the
//! running state, interpreted as a little-endian field element.
//!
//! This is a clean Rust-native FS implementation. It intentionally
//! does NOT attempt to match Julia's MersenneTwister-based FS from
//! ligerito_emulator.jl — cross-language verification uses the
//! test-vector approach instead (pre-generated challenges).

use crate::binary_fields::BinaryElem;

pub struct Transcript {
    state: ring::digest::Context,
    counter: u32,
}

impl Transcript {
    pub fn new(seed: &[u8]) -> Self {
        let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
        ctx.update(seed);
        Self {
            state: ctx,
            counter: 0,
        }
    }

    pub fn from_u64(seed: u64) -> Self {
        Self::new(&seed.to_le_bytes())
    }

    /// Absorb raw bytes into the transcript state.
    pub fn absorb_bytes(&mut self, data: &[u8]) {
        self.state.update(data);
    }

    /// Absorb a single field element (little-endian bytes of its u128
    /// representation, truncated to `size_of::<T>()`).
    pub fn absorb<T: BinaryElem>(&mut self, v: T) {
        let val = v.to_u128();
        let bytes = val.to_le_bytes();
        self.state.update(&bytes[..std::mem::size_of::<T>()]);
    }

    /// Absorb three field elements (a QuadraticEvals triple).
    pub fn absorb_triple<T: BinaryElem>(&mut self, e0: T, e1: T, e2: T) {
        self.absorb(e0);
        self.absorb(e1);
        self.absorb(e2);
    }

    /// Squeeze a deterministic field element from the current state.
    ///
    /// Appends a 4-byte little-endian counter to the running hash,
    /// computes a SHA-256 digest of the state *without* consuming it,
    /// increments the counter, and interprets the first `size_of::<T>()`
    /// bytes of the digest as a little-endian field element.
    pub fn squeeze<T: BinaryElem>(&mut self) -> T {
        let mut fork = self.state.clone();
        fork.update(&self.counter.to_le_bytes());
        self.counter += 1;
        let digest = fork.finish();
        let bytes = digest.as_ref();
        let sz = std::mem::size_of::<T>();
        let mut buf = [0u8; 16];
        buf[..sz].copy_from_slice(&bytes[..sz]);
        T::from_u128(u128::from_le_bytes(buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;

    #[test]
    fn deterministic_squeeze() {
        let mut t1 = Transcript::from_u64(42);
        let mut t2 = Transcript::from_u64(42);
        let a: BinaryElem32 = t1.squeeze();
        let b: BinaryElem32 = t2.squeeze();
        assert_eq!(a, b);
        let c: BinaryElem32 = t1.squeeze();
        let d: BinaryElem32 = t2.squeeze();
        assert_eq!(c, d);
        assert_ne!(a, c);
    }

    #[test]
    fn absorb_changes_squeeze() {
        let mut t1 = Transcript::from_u64(42);
        let mut t2 = Transcript::from_u64(42);
        t1.absorb(BinaryElem32::from_u128(99));
        let a: BinaryElem32 = t1.squeeze();
        let b: BinaryElem32 = t2.squeeze();
        assert_ne!(a, b);
    }
}
