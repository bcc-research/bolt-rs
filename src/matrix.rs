//! Column-major matrix for cache-efficient column operations
//!
//! This module provides a column-major matrix optimized for operations
//! that process columns (like sketch encoding).

use crate::binary_fields::BinaryElem;
use rayon::prelude::*;

/// A column-major matrix stored as a flat array
///
/// Data is stored column-by-column: element (i, j) is at index `i + j * num_rows`
/// Provides contiguous column access.
#[derive(Clone, Debug)]
pub struct ColMajorMatrix<T> {
    /// Flat storage in column-major order
    data: Vec<T>,
    /// Number of rows
    num_rows: usize,
    /// Number of columns
    num_cols: usize,
}

impl<T: BinaryElem> ColMajorMatrix<T> {
    /// Consume the matrix and return its underlying Vec.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Create a new matrix filled with zeros
    pub fn zeros(num_rows: usize, num_cols: usize) -> Self {
        Self {
            data: vec![T::zero(); num_rows * num_cols],
            num_rows,
            num_cols,
        }
    }

    /// Create from a flat vector (assumed to be in column-major order)
    pub fn from_vec(data: Vec<T>, num_rows: usize, num_cols: usize) -> Self {
        assert_eq!(data.len(), num_rows * num_cols);
        Self {
            data,
            num_rows,
            num_cols,
        }
    }

    /// Number of rows
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of columns
    #[inline]
    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Get element at (row, col)
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> T {
        debug_assert!(row < self.num_rows && col < self.num_cols);
        self.data[row + col * self.num_rows]
    }

    /// Set element at (row, col)
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, val: T) {
        debug_assert!(row < self.num_rows && col < self.num_cols);
        self.data[row + col * self.num_rows] = val;
    }

    /// Get a contiguous slice for column `col` (this is O(1) and cache-friendly)
    #[inline]
    pub fn column(&self, col: usize) -> &[T] {
        debug_assert!(col < self.num_cols);
        let start = col * self.num_rows;
        &self.data[start..start + self.num_rows]
    }

    /// Get a mutable contiguous slice for column `col`
    #[inline]
    pub fn column_mut(&mut self, col: usize) -> &mut [T] {
        debug_assert!(col < self.num_cols);
        let start = col * self.num_rows;
        &mut self.data[start..start + self.num_rows]
    }

    /// Copy a row into a provided buffer (non-contiguous access)
    pub fn copy_row_to(&self, row: usize, buf: &mut [T]) {
        debug_assert!(row < self.num_rows);
        debug_assert!(buf.len() >= self.num_cols);
        for col in 0..self.num_cols {
            buf[col] = self.data[row + col * self.num_rows];
        }
    }

    /// Get row as a new Vec (allocates)
    pub fn row_to_vec(&self, row: usize) -> Vec<T> {
        debug_assert!(row < self.num_rows);
        let mut result = vec![T::zero(); self.num_cols];
        self.copy_row_to(row, &mut result);
        result
    }

    /// Iterate over columns (each column is a contiguous slice)
    pub fn columns(&self) -> impl Iterator<Item = &[T]> {
        (0..self.num_cols).map(move |col| self.column(col))
    }

    /// Iterate over columns mutably
    pub fn columns_mut(&mut self) -> impl Iterator<Item = &mut [T]> {
        let num_rows = self.num_rows;
        self.data.chunks_mut(num_rows)
    }

    /// Get raw data slice
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Get raw mutable data slice
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
}

impl<T: BinaryElem + Send + Sync> ColMajorMatrix<T> {
    /// Process each column in parallel with a closure
    pub fn par_columns_mut(&mut self) -> impl ParallelIterator<Item = &mut [T]> {
        let num_rows = self.num_rows;
        self.data.par_chunks_mut(num_rows)
    }

    /// Apply a function to each column in parallel
    pub fn par_for_each_column<F>(&mut self, f: F)
    where
        F: Fn(&mut [T]) + Sync + Send,
    {
        let num_rows = self.num_rows;
        self.data.par_chunks_mut(num_rows).for_each(f);
    }

    /// Serialize all rows for Merkle tree building
    /// Returns a Vec of byte vectors, one per row
    pub fn rows_to_bytes(&self) -> Vec<Vec<u8>> {
        let num_rows = self.num_rows;
        let num_cols = self.num_cols;

        (0..num_rows)
            .into_par_iter()
            .map(|row| {
                let mut bytes = Vec::with_capacity(num_cols * 16); // Assuming up to 128 bits
                for col in 0..num_cols {
                    let elem = self.data[row + col * num_rows];
                    bytes.extend_from_slice(&elem.to_u128().to_le_bytes());
                }
                bytes
            })
            .collect()
    }
}

/// Convert a polynomial to a column-major matrix
///
/// The polynomial coefficients are arranged so that:
/// - Coefficients 0..m go in column 0
/// - Coefficients m..2m go in column 1
/// - etc.
pub fn poly_to_col_major_mat<T: BinaryElem + Send + Sync>(
    poly: &[T],
    m: usize,
    n: usize,
    expander_compression: usize,
) -> ColMajorMatrix<T> {
    let reed_solomon_rate = 0.5;
    let m_target = m + (m as f64 / (expander_compression as f64 * reed_solomon_rate)) as usize;

    let mut mat = ColMajorMatrix::zeros(m_target, n);

    // Fill columns in parallel (each column is contiguous)
    mat.data
        .par_chunks_mut(m_target)
        .enumerate()
        .for_each(|(col, column_data)| {
            let poly_offset = col * m;
            for row in 0..m {
                let poly_idx = poly_offset + row;
                if poly_idx < poly.len() {
                    column_data[row] = poly[poly_idx];
                }
            }
        });

    mat
}

/// Convert a polynomial to a transposed column-major matrix.
///
/// Layout: (n rows, m_target cols) where each row is a variable and each column is a position.
/// This is the transpose of `poly_to_col_major_mat`.
///
/// With ColMajorMatrix, columns are contiguous, making this layout optimal for
/// expander encoding which processes entire columns simultaneously.
pub fn poly_to_col_major_mat_transposed<T: BinaryElem + Send + Sync>(
    poly: &[T],
    m: usize,
    n: usize,
    expander_compression: usize,
) -> ColMajorMatrix<T> {
    let reed_solomon_rate = 0.5;
    let m_target = m + (m as f64 / (expander_compression as f64 * reed_solomon_rate)) as usize;

    // n rows (variables), m_target columns (positions)
    let mut mat = ColMajorMatrix::zeros(n, m_target);

    // Fill: mat[i][j] = poly[(i)*m + j] for i in 0..n, j in 0..m
    // In column-major: column j holds values for all n variables at position j
    mat.data
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(col, column_data)| {
            if col < m {
                for row in 0..n {
                    let poly_idx = row * m + col;
                    if poly_idx < poly.len() {
                        column_data[row] = poly[poly_idx];
                    }
                }
            }
        });

    mat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_fields::BinaryElem32;

    #[test]
    fn test_column_access() {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(4, 3);

        // Set some values
        mat.set(0, 0, BinaryElem32::from(1u32));
        mat.set(1, 0, BinaryElem32::from(2u32));
        mat.set(2, 0, BinaryElem32::from(3u32));
        mat.set(3, 0, BinaryElem32::from(4u32));

        mat.set(0, 1, BinaryElem32::from(5u32));
        mat.set(1, 1, BinaryElem32::from(6u32));

        // Check column access is contiguous
        let col0 = mat.column(0);
        assert_eq!(col0[0], BinaryElem32::from(1u32));
        assert_eq!(col0[1], BinaryElem32::from(2u32));
        assert_eq!(col0[2], BinaryElem32::from(3u32));
        assert_eq!(col0[3], BinaryElem32::from(4u32));

        let col1 = mat.column(1);
        assert_eq!(col1[0], BinaryElem32::from(5u32));
        assert_eq!(col1[1], BinaryElem32::from(6u32));
    }

    #[test]
    fn test_row_access() {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(3, 4);

        // Fill with column-major indices for easy verification
        for col in 0..4 {
            for row in 0..3 {
                mat.set(row, col, BinaryElem32::from((col * 10 + row) as u32));
            }
        }

        // Check row extraction
        let row0 = mat.row_to_vec(0);
        assert_eq!(
            row0,
            vec![
                BinaryElem32::from(0u32),  // col 0
                BinaryElem32::from(10u32), // col 1
                BinaryElem32::from(20u32), // col 2
                BinaryElem32::from(30u32), // col 3
            ]
        );

        let row1 = mat.row_to_vec(1);
        assert_eq!(
            row1,
            vec![
                BinaryElem32::from(1u32),
                BinaryElem32::from(11u32),
                BinaryElem32::from(21u32),
                BinaryElem32::from(31u32),
            ]
        );
    }

    #[test]
    fn test_poly_to_mat() {
        let m = 4;
        let n = 3;
        let expander_compression = 2;

        // Create polynomial: 0, 1, 2, ..., m*n - 1
        let poly: Vec<BinaryElem32> = (0..(m * n) as u32).map(BinaryElem32::from).collect();

        let mat = poly_to_col_major_mat(&poly, m, n, expander_compression);

        // Column 0 should have poly[0..m]
        let col0 = mat.column(0);
        assert_eq!(col0[0], BinaryElem32::from(0u32));
        assert_eq!(col0[1], BinaryElem32::from(1u32));
        assert_eq!(col0[2], BinaryElem32::from(2u32));
        assert_eq!(col0[3], BinaryElem32::from(3u32));

        // Column 1 should have poly[m..2m]
        let col1 = mat.column(1);
        assert_eq!(col1[0], BinaryElem32::from(4u32));
        assert_eq!(col1[1], BinaryElem32::from(5u32));
        assert_eq!(col1[2], BinaryElem32::from(6u32));
        assert_eq!(col1[3], BinaryElem32::from(7u32));

        // Column 2 should have poly[2m..3m]
        let col2 = mat.column(2);
        assert_eq!(col2[0], BinaryElem32::from(8u32));
        assert_eq!(col2[1], BinaryElem32::from(9u32));
        assert_eq!(col2[2], BinaryElem32::from(10u32));
        assert_eq!(col2[3], BinaryElem32::from(11u32));
    }

    #[test]
    fn test_parallel_column_processing() {
        let mut mat = ColMajorMatrix::<BinaryElem32>::zeros(1000, 10);

        // Fill with ones
        for col in 0..10 {
            for row in 0..1000 {
                mat.set(row, col, BinaryElem32::one());
            }
        }

        // Double all values in parallel
        mat.par_for_each_column(|col| {
            for val in col.iter_mut() {
                *val = *val + *val; // In GF(2), this is zero
            }
        });

        // Check all values are now zero (a + a = 0 in GF(2))
        for col in 0..10 {
            for row in 0..1000 {
                assert_eq!(mat.get(row, col), BinaryElem32::zero());
            }
        }
    }
}
