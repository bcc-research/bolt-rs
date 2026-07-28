//! Reed-Solomon encoding over binary fields
//!
//! This module implements systematic and non-systematic Reed-Solomon encoding
//! using the FFT-based approach.

use crate::binary_fields::BinaryElem;
use crate::fft::{
    compute_pis, compute_twiddles, eval_sk_at_vks, fft, fft_bf32, fft_bf32_pair, fft_direct,
    fft_direct_pair, ifft,
};

/// Reed-Solomon encoding structure
pub struct ReedSolomonEncoding<T: BinaryElem> {
    /// Log of message length (message has 2^log_message_length symbols)
    pub log_message_length: usize,
    /// Log of block length (codeword has 2^log_block_length symbols)
    pub log_block_length: usize,
    /// Pre-computed FFT twiddle factors for block length
    twiddles: Vec<T>,
    /// Pre-computed pi polynomials for non-systematic encoding
    pis: Vec<T>,
}

impl<T: BinaryElem + Send + Sync + 'static> ReedSolomonEncoding<T> {
    /// Create a new Reed-Solomon encoding with the given message and block lengths
    pub fn new(message_length: usize, block_length: usize) -> Self {
        assert!(
            message_length.is_power_of_two(),
            "Message length must be a power of 2"
        );
        assert!(
            block_length.is_power_of_two(),
            "Block length must be a power of 2"
        );
        assert!(
            message_length < block_length,
            "Message length must be less than block length"
        );

        let log_message_length = (message_length as f64).log2() as usize;
        let log_block_length = (block_length as f64).log2() as usize;

        // Compute twiddle factors
        let twiddles = compute_twiddles(log_block_length, T::zero());

        // Compute pi polynomials
        let sks_vks = eval_sk_at_vks::<T>(message_length);
        let pis = compute_pis(message_length, &sks_vks);

        Self {
            log_message_length,
            log_block_length,
            twiddles,
            pis,
        }
    }

    /// Message length (2^log_message_length)
    #[inline]
    pub fn message_length(&self) -> usize {
        1 << self.log_message_length
    }

    /// Block length (2^log_block_length)
    #[inline]
    pub fn block_length(&self) -> usize {
        1 << self.log_block_length
    }

    /// Get the twiddle factors
    pub fn twiddles(&self) -> &[T] {
        &self.twiddles
    }

    /// Get the pi polynomials
    pub fn pis(&self) -> &[T] {
        &self.pis
    }

    /// Convert long twiddles to short twiddles for message length FFT
    pub fn short_from_long_twiddles(&self) -> Vec<T> {
        short_from_long_tw(
            &self.twiddles,
            self.log_block_length,
            self.log_message_length,
        )
    }

    /// Encode a message using systematic encoding (message appears in first positions)
    pub fn encode(&self, message: &[T]) -> Vec<T> {
        assert_eq!(
            message.len(),
            self.message_length(),
            "Message length mismatch"
        );

        let mut message_coeffs = vec![T::zero(); self.block_length()];
        message_coeffs[..self.message_length()].copy_from_slice(message);

        self.encode_in_place(&mut message_coeffs, false);
        message_coeffs
    }

    /// Encode in-place (v should have block_length, with message in first positions)
    pub fn encode_in_place(&self, v: &mut [T], fill_zeros: bool) {
        assert_eq!(v.len(), self.block_length());

        if fill_zeros {
            for i in self.message_length()..self.block_length() {
                v[i] = T::zero();
            }
        }

        let short_twiddles = self.short_from_long_twiddles();

        // IFFT on message portion
        let message_portion = &mut v[..self.message_length()];
        ifft(message_portion, &short_twiddles, false);

        // FFT on full block
        fft(v, &self.twiddles, false);
    }

    /// Non-systematic encoding (message does not appear directly in output).
    /// Automatically uses SIMD-optimized FFT for BinaryElem32.
    pub fn encode_non_systematic(&self, message: &mut [T]) {
        assert_eq!(message.len(), self.block_length());

        // Scale first message_length entries by pis
        let msg_portion = &mut message[..self.message_length()];
        for (i, m) in msg_portion.iter_mut().enumerate() {
            *m = *m * self.pis[i];
        }

        // Use SIMD-optimized FFT for BinaryElem32 specifically (not any size-4
        // BinaryElem — Gf2p32Direct is also 4 bytes but a different field).
        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<crate::binary_fields::BinaryElem32>() {
            let msg: &mut [crate::binary_fields::BinaryElem32] =
                unsafe { std::mem::transmute(message) };
            let tw: &[crate::binary_fields::BinaryElem32] =
                unsafe { std::mem::transmute(&*self.twiddles) };
            fft_bf32(msg, tw, false);
        } else if TypeId::of::<T>() == TypeId::of::<crate::extension_fields::Gf2p32Direct>() {
            let msg: &mut [crate::extension_fields::Gf2p32Direct] =
                unsafe { std::mem::transmute(message) };
            let tw: &[crate::extension_fields::Gf2p32Direct] =
                unsafe { std::mem::transmute(&*self.twiddles) };
            fft_direct(msg, tw);
        } else {
            fft(message, &self.twiddles, false);
        }
    }

    /// Paired non-systematic encoding: encodes 2 messages with interleaved FFTs.
    /// Uses TypeId-based dispatch to pick the right paired FFT for the
    /// element type — both `BinaryElem32` and `Gf2p32Direct` are 4 bytes
    /// but represent different fields, so we MUST distinguish them by
    /// type identity (size_of alone is not enough).
    pub fn encode_non_systematic_pair(&self, message1: &mut [T], message2: &mut [T]) {
        assert_eq!(message1.len(), self.block_length());
        assert_eq!(message2.len(), self.block_length());

        // pis scaling for both messages
        let msg_len = self.message_length();
        for i in 0..msg_len {
            message1[i] = message1[i] * self.pis[i];
            message2[i] = message2[i] * self.pis[i];
        }

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<crate::binary_fields::BinaryElem32>() {
            let m1: &mut [crate::binary_fields::BinaryElem32] =
                unsafe { std::mem::transmute(message1) };
            let m2: &mut [crate::binary_fields::BinaryElem32] =
                unsafe { std::mem::transmute(message2) };
            let tw: &[crate::binary_fields::BinaryElem32] =
                unsafe { std::mem::transmute(&*self.twiddles) };
            fft_bf32_pair(m1, m2, tw);
        } else if TypeId::of::<T>() == TypeId::of::<crate::extension_fields::Gf2p32Direct>() {
            let m1: &mut [crate::extension_fields::Gf2p32Direct] =
                unsafe { std::mem::transmute(message1) };
            let m2: &mut [crate::extension_fields::Gf2p32Direct] =
                unsafe { std::mem::transmute(message2) };
            let tw: &[crate::extension_fields::Gf2p32Direct] =
                unsafe { std::mem::transmute(&*self.twiddles) };
            fft_direct_pair(m1, m2, tw);
        } else {
            // Fallback: two independent FFTs
            fft(message1, &self.twiddles, false);
            fft(message2, &self.twiddles, false);
        }
    }
}

/// Convert long twiddles to short twiddles
fn short_from_long_tw<T: BinaryElem>(long_tw: &[T], n: usize, k: usize) -> Vec<T> {
    let short_len = (1 << k) - 1;
    let mut short_tw = vec![T::zero(); short_len];

    let jump = 1 << (n - k);
    short_tw[0] = long_tw[jump - 1];

    let mut idx = 1;
    for i in 1..k {
        let new_jump = jump << i;
        let take = 1 << i;

        for j in 0..take {
            short_tw[idx + j] = long_tw[new_jump - 1 + j];
        }
        idx += take;
    }

    short_tw
}

/// Create a Reed-Solomon encoding
pub fn reed_solomon<T: BinaryElem + Send + Sync + 'static>(
    message_length: usize,
    block_length: usize,
) -> ReedSolomonEncoding<T> {
    ReedSolomonEncoding::new(message_length, block_length)
}

/// Specialized non-systematic encode for `Gf2p32Direct` — uses `fft_direct`
/// which operates natively on the 4-byte Conway representation. Callers that
/// hold data as `Gf2p32Direct` should use this method instead of the generic
/// `encode_non_systematic`, because the generic version's size-4 dispatch
/// would erroneously transmute to `BinaryElem32` and run `fft_bf32` on the
/// wrong field representation.
impl ReedSolomonEncoding<crate::extension_fields::Gf2p32Direct> {
    pub fn encode_non_systematic_direct(
        &self,
        message: &mut [crate::extension_fields::Gf2p32Direct],
    ) {
        assert_eq!(message.len(), self.block_length());
        // Scale first message_length entries by pis
        let msg_len = self.message_length();
        for i in 0..msg_len {
            message[i] = message[i] * self.pis[i];
        }
        // Native Gf2p32Direct FFT
        fft_direct(message, &self.twiddles);
    }

    /// Paired non-systematic encode: encodes 2 messages with interleaved
    /// FFTs via `fft_direct_pair`. On aarch64 each butterfly processes 16
    /// elements (8 per row) with shared lambda → shared LUT precompute,
    /// doubling outstanding LUT loads + memory ops to hide latency.
    pub fn encode_non_systematic_direct_pair(
        &self,
        message1: &mut [crate::extension_fields::Gf2p32Direct],
        message2: &mut [crate::extension_fields::Gf2p32Direct],
    ) {
        assert_eq!(message1.len(), self.block_length());
        assert_eq!(message2.len(), self.block_length());
        let msg_len = self.message_length();
        for i in 0..msg_len {
            message1[i] = message1[i] * self.pis[i];
            message2[i] = message2[i] * self.pis[i];
        }
        fft_direct_pair(message1, message2, &self.twiddles);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::{BinaryElem128, BinaryElem32};
    use crate::fft::evaluate_basis;
    use rand::RngExt;

    #[test]
    fn test_systematic_encoding() {
        let mut rng = rand::rng();
        let n = 10; // message length = 2^10 = 1024
        let m = 12; // block length = 2^12 = 4096

        // Test with BinaryElem32
        {
            let rs = reed_solomon::<BinaryElem32>(1 << n, 1 << m);
            let v: Vec<BinaryElem32> = (0..(1 << n)).map(|_| rng.random()).collect();

            let output = rs.encode(&v);

            // In systematic encoding, message appears in first positions
            assert_eq!(&v[..], &output[..v.len()]);
        }

        // Test with BinaryElem128
        {
            let rs = reed_solomon::<BinaryElem128>(1 << n, 1 << m);
            let v: Vec<BinaryElem128> = (0..(1 << n)).map(|_| rng.random()).collect();

            let output = rs.encode(&v);

            assert_eq!(&v[..], &output[..v.len()]);
        }
    }

    #[test]
    fn test_non_systematic_encoding() {
        let mut rng = rand::rng();
        let n = 10;
        let m = 12;

        let rs = reed_solomon::<BinaryElem32>(1 << n, 1 << m);
        let sks_vks = eval_sk_at_vks::<BinaryElem32>(1 << n);

        let a_cfs: Vec<BinaryElem32> = (0..(1 << n)).map(|_| rng.random()).collect();
        let b_cfs: Vec<BinaryElem32> = (0..(1 << n)).map(|_| rng.random()).collect();

        let l: BinaryElem32 = rng.random();

        // c_cfs = a_cfs + l * b_cfs
        let c_cfs: Vec<BinaryElem32> = a_cfs
            .iter()
            .zip(b_cfs.iter())
            .map(|(&a, &b)| a + l * b)
            .collect();

        // Random row query
        let x: usize = rng.random_range(0..(1 << m));
        let xf = BinaryElem32::from_u128(x as u128);

        // Compute c(x) using basis evaluation
        let basis = evaluate_basis(1 << n, &sks_vks, xf);
        let c_at_x: BinaryElem32 = c_cfs.iter().zip(basis.iter()).map(|(&c, &b)| c * b).sum();

        // Encode a and b using non-systematic encoding
        let mut a_encoded = vec![BinaryElem32::zero(); 1 << m];
        a_encoded[..(1 << n)].copy_from_slice(&a_cfs);
        rs.encode_non_systematic(&mut a_encoded);

        let mut b_encoded = vec![BinaryElem32::zero(); 1 << m];
        b_encoded[..(1 << n)].copy_from_slice(&b_cfs);
        rs.encode_non_systematic(&mut b_encoded);

        let a_row_opening = a_encoded[x];
        let b_row_opening = b_encoded[x];

        let res = a_row_opening + l * b_row_opening;
        assert_eq!(res, c_at_x);
    }
}
