use crate::binary_fields::BinaryElem;
use super::ExpanderMatrix;

impl<T: BinaryElem> ExpanderMatrix<T> {
    pub fn encode_matrix_inner_product_naive<D: BinaryElem>(
        &self,
        mat: &mut crate::matrix::ColMajorMatrix<D>,
    ) {
        let n_rows = mat.num_rows();
        for (ci, constraint) in self.constraints.iter().enumerate() {
            let parity_col = self.msg_len + ci;
            for &(src_col, coeff) in constraint {
                let coeff_d = D::from_u128(coeff.to_u128());
                for row in 0..n_rows {
                    let old = mat.get(row, parity_col);
                    mat.set(row, parity_col, old + coeff_d * mat.get(row, src_col));
                }
            }
        }
    }
}
