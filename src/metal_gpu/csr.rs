//! CSR (Compressed Sparse Row) conversion for GPU dispatch.
//!
//! Flattens the nested `Vec<Vec<(usize, T)>>` constraint representation
//! into flat arrays suitable for Metal buffer binding.

use crate::binary_fields::{BinaryElem, BinaryElem32, BinaryElem8};
use crate::expander::ExpanderMatrix;
use crate::extension_fields::ConwayGf8;

/// CSR representation of expander constraints for GPU dispatch (8-bit coefficients).
pub struct CsrConstraints8 {
    /// CSR row pointers: length num_constraints + 1.
    pub row_offsets: Vec<u32>,
    /// Column index per non-zero entry.
    pub col_indices: Vec<u32>,
    /// Raw u8 coefficient per non-zero entry.
    pub coefficients: Vec<u8>,
}

impl CsrConstraints8 {
    /// Build CSR arrays from an `ExpanderMatrix<BinaryElem8>`.
    pub fn from_expander(expander: &ExpanderMatrix<BinaryElem8>) -> Self {
        let num_constraints = expander.constraints.len();
        let total_nnz: usize = expander.constraints.iter().map(|c| c.len()).sum();

        let mut row_offsets = Vec::with_capacity(num_constraints + 1);
        let mut col_indices = Vec::with_capacity(total_nnz);
        let mut coefficients = Vec::with_capacity(total_nnz);

        let mut offset: u32 = 0;
        for constraint in &expander.constraints {
            row_offsets.push(offset);
            for &(idx, coeff) in constraint {
                col_indices.push(idx as u32);
                coefficients.push(coeff.0 .0); // BinaryElem8 -> BinaryPoly8 -> u8
            }
            offset += constraint.len() as u32;
        }
        row_offsets.push(offset);

        CsrConstraints8 {
            row_offsets,
            col_indices,
            coefficients,
        }
    }
}

/// CSR representation of expander constraints for GPU dispatch (32-bit coefficients).
/// Used for bolt32, bolt-preprocess (iso'd subfield elements), and bolt-xor (all ones).
pub struct CsrConstraints32 {
    pub row_offsets: Vec<u32>,
    pub col_indices: Vec<u32>,
    pub coefficients: Vec<u32>,
}

impl CsrConstraints32 {
    pub fn from_expander(expander: &ExpanderMatrix<BinaryElem32>) -> Self {
        let num_constraints = expander.constraints.len();
        let total_nnz: usize = expander.constraints.iter().map(|c| c.len()).sum();

        let mut row_offsets = Vec::with_capacity(num_constraints + 1);
        let mut col_indices = Vec::with_capacity(total_nnz);
        let mut coefficients = Vec::with_capacity(total_nnz);

        let mut offset: u32 = 0;
        for constraint in &expander.constraints {
            row_offsets.push(offset);
            for &(idx, coeff) in constraint {
                col_indices.push(idx as u32);
                coefficients.push(coeff.to_u128() as u32);
            }
            offset += constraint.len() as u32;
        }
        row_offsets.push(offset);

        CsrConstraints32 {
            row_offsets,
            col_indices,
            coefficients,
        }
    }
}

/// CSR representation for Conway GF(2^8) expanders (bolt-iso variant).
pub struct CsrConstraintsConway8 {
    pub row_offsets: Vec<u32>,
    pub col_indices: Vec<u32>,
    pub coefficients: Vec<u8>,
}

impl CsrConstraintsConway8 {
    pub fn from_expander(expander: &ExpanderMatrix<ConwayGf8>) -> Self {
        let num_constraints = expander.constraints.len();
        let total_nnz: usize = expander.constraints.iter().map(|c| c.len()).sum();

        let mut row_offsets = Vec::with_capacity(num_constraints + 1);
        let mut col_indices = Vec::with_capacity(total_nnz);
        let mut coefficients = Vec::with_capacity(total_nnz);

        let mut offset: u32 = 0;
        for constraint in &expander.constraints {
            row_offsets.push(offset);
            for &(idx, coeff) in constraint {
                col_indices.push(idx as u32);
                coefficients.push(coeff.0);
            }
            offset += constraint.len() as u32;
        }
        row_offsets.push(offset);

        CsrConstraintsConway8 {
            row_offsets,
            col_indices,
            coefficients,
        }
    }
}
