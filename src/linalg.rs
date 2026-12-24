use std::ops::DivAssign;

use ndarray::linalg::general_mat_vec_mul;
use ndarray::{
    Array1, Array2, ArrayView2, ArrayViewMut1, Axis, ErrorKind, ScalarOperand, ShapeError, Zip,
    concatenate, s,
};
use num_traits::Float;

use crate::Convergence;
use crate::checks::{check_damping, check_tolerance};
use crate::error::Error;

/// Calculates the principal eigenvector of a matrix by power iteration of `matrix @ scores`.
///
/// An item is strong if it wins against strong items, so `matrix[[i, j]]` must be the wins of `i` over `j`.
///
/// # Arguments
///
/// * `matrix` - A 2D array representing the matrix.
/// * `tolerance` - The tolerance for checking convergence.
/// * `limit` - The maximum number of iterations.
///
/// # Returns
///
/// A tuple containing:
/// * A 1D array of scores for each item.
/// * How the iterations stopped.
///
/// # Errors
///
/// Returns an error if the tolerance is invalid or the matrix is not square.
pub fn eigen<A: Float + ScalarOperand + DivAssign>(
    matrix: &ArrayView2<A>,
    tolerance: A,
    limit: usize,
) -> Result<(Array1<A>, Convergence), Error> {
    // Bonacich (1987): the scores are the leading eigenvector of the matrix of wins.
    // Meyer (2000), Section 8.3: A + I is primitive when A is irreducible, so the power method converges.
    power_method(matrix, tolerance, limit, true)
}

fn power_method<A: Float + ScalarOperand + DivAssign>(
    matrix: &ArrayView2<A>,
    tolerance: A,
    limit: usize,
    shift: bool,
) -> Result<(Array1<A>, Convergence), Error> {
    check_tolerance(tolerance)?;

    if !matrix.is_square() {
        return Err(ShapeError::from_kind(ErrorKind::IncompatibleShape).into());
    }

    let n = matrix.shape()[0];

    if n == 0 {
        return Ok((
            Array1::zeros(0),
            Convergence {
                iterations: 0,
                converged: true,
            },
        ));
    }

    let n_as_a = A::from(n).ok_or(Error::ScoreRange)?;

    let mut scores = Array1::from_elem(n, A::one() / n_as_a);
    let mut scores_new = Array1::zeros(n);
    let mut diff = Array1::zeros(n);

    let mut converged = false;
    let mut iterations = 0;

    while !converged && iterations < limit {
        iterations += 1;

        general_mat_vec_mul(A::one(), matrix, &scores, A::zero(), &mut scores_new);

        if shift {
            Zip::from(&mut scores_new)
                .and(&scores)
                .for_each(|new, &old| *new = *new + old);
        }

        let norm = scores_new.dot(&scores_new).sqrt();

        if !norm.is_zero() {
            scores_new /= norm;
        }

        Zip::from(&mut diff)
            .and(&mut scores_new)
            .and(&scores)
            .for_each(|d, &mut new, &old| *d = new - old);
        converged = diff.dot(&diff).sqrt() < tolerance;

        std::mem::swap(&mut scores, &mut scores_new);
    }

    Ok((
        scores,
        Convergence {
            iterations,
            converged,
        },
    ))
}

/// The shares of the losses of every column element that go to each row element.
pub(crate) fn pagerank_shares(matrix: &ArrayView2<f64>) -> Array2<f64> {
    let p = 1.0 / matrix.shape()[0] as f64;

    // Brin and Page (1998), Section 2.1.1; dangling elements spread evenly, Langville and Meyer (2006), Section 4.5.
    let sums = matrix.sum_axis(Axis(0));
    let mut matrix = matrix.to_owned();

    let uniform = p / (0..matrix.shape()[0]).fold(0.0, |sum, _| sum + p);

    Zip::from(&mut matrix)
        .and_broadcast(&sums)
        .for_each(|x, &sum| *x = if sum == 0.0 { uniform } else { *x / sum });

    matrix
}

fn pagerank_matrix(matrix: &ArrayView2<f64>, damping: f64) -> Array2<f64> {
    if matrix.shape()[0] == 0 {
        return Array2::<f64>::zeros((0, 0));
    }

    let p = 1.0 / matrix.shape()[0] as f64;
    let mut matrix = pagerank_shares(matrix);

    matrix *= damping;
    matrix += (1.0 - damping) * p;
    matrix
}

/// Implements the `PageRank` algorithm.
///
/// `PageRank` is an algorithm used by `Google Search` to rank web pages in search results.
///
/// # Arguments
///
/// * `matrix` - A 2D array representing the pairwise comparison matrix.
/// * `damping` - The damping factor.
/// * `tolerance` - The tolerance for checking convergence.
/// * `limit` - The maximum number of iterations.
///
/// # Returns
///
/// A tuple containing:
/// * A 1D array of scores for each item.
/// * How the iterations stopped.
///
/// # Errors
///
/// Returns an error if the damping factor or the tolerance is invalid, or the input matrix is not square.
pub fn pagerank(
    matrix: &ArrayView2<f64>,
    damping: f64,
    tolerance: f64,
    limit: usize,
) -> Result<(Array1<f64>, Convergence), Error> {
    check_damping(damping)?;
    check_tolerance(tolerance)?;

    if !matrix.is_square() {
        return Err(ShapeError::from_kind(ErrorKind::IncompatibleShape).into());
    }

    let pagerank_matrix = pagerank_matrix(matrix, damping);

    // Langville and Meyer (2006), Section 4.5: the Google matrix is primitive when damping < 1.
    let result = power_method(&pagerank_matrix.view(), tolerance, limit, false);

    result.map(|(mut scores, convergence)| {
        scores /= scores.sum();
        (scores, convergence)
    })
}

/// Inverts a square matrix by Gauss–Jordan elimination with partial pivoting, as LAPACK's `getrf` and `getri` do.
///
/// Golub, G.H., Van Loan, C.F.: Matrix Computations. 4th edn. Johns Hopkins University Press (2013), Section 3.4.
///
/// # Errors
///
/// Returns an error if the matrix is not square, or [`Error::ScoreRange`] if it is singular,
/// which happens when the scores are so far apart that the comparisons carry no information.
#[allow(clippy::suboptimal_flops)]
pub fn inverse(matrix: &ArrayView2<f64>) -> Result<Array2<f64>, Error> {
    let n = matrix.nrows();

    if matrix.ncols() != n {
        return Err(Error::LengthMismatch);
    }

    let mut augmented = concatenate![Axis(1), *matrix, Array2::eye(n)];

    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| {
                augmented[[a, column]]
                    .abs()
                    .total_cmp(&augmented[[b, column]].abs())
            })
            .unwrap_or(column);
        let divisor = augmented[[pivot, column]];

        if divisor == 0.0 || !divisor.is_finite() {
            return Err(Error::ScoreRange);
        }

        if pivot != column {
            let (x, y) = augmented.multi_slice_mut((s![pivot, ..], s![column, ..]));
            Zip::from(x).and(y).for_each(std::mem::swap);
        }

        let row = augmented.row(column).mapv(|value| value / divisor);
        augmented.row_mut(column).assign(&row);

        for other in (0..n).filter(|&other| other != column) {
            let factor = augmented[[other, column]];

            if factor != 0.0 {
                augmented.row_mut(other).scaled_add(-factor, &row);
            }
        }
    }

    Ok(augmented.slice_move(s![.., n..]))
}

/// Applies the plane rotation by the cosine `c` and the sine `s` to the pair of vectors `x` and `y`.
#[allow(clippy::suboptimal_flops)]
fn rotate(x: ArrayViewMut1<f64>, y: ArrayViewMut1<f64>, c: f64, s: f64) {
    Zip::from(x)
        .and(y)
        .for_each(|x, y| (*x, *y) = (c * *x - s * *y, s * *x + c * *y));
}

/// The eigenvalues and eigenvectors (columns) of a symmetric matrix by the cyclic Jacobi method.
///
/// Golub, G.H., Van Loan, C.F.: Matrix Computations. 4th edn. Johns Hopkins University Press (2013), Section 8.5.
/// The rotation is skipped once the off-diagonal entry vanishes next to the diagonal, as in
/// Press, W.H., Teukolsky, S.A., Vetterling, W.T., Flannery, B.P.: Numerical Recipes. 3rd edn.
/// Cambridge University Press (2007), Section 11.1.
///
/// # Errors
///
/// Returns an error if the matrix is not square.
#[allow(clippy::float_cmp, clippy::many_single_char_names)]
pub fn symmetric_eigen(matrix: &ArrayView2<f64>) -> Result<(Array1<f64>, Array2<f64>), Error> {
    const SWEEPS: usize = 100;

    let n = matrix.nrows();

    if matrix.ncols() != n {
        return Err(Error::LengthMismatch);
    }

    let scale = matrix
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));

    if scale == 0.0 {
        return Ok((Array1::zeros(n), Array2::eye(n)));
    }

    let mut a = matrix.mapv(|value| value / scale);
    let mut vectors = Array2::eye(n);

    for _ in 0..SWEEPS {
        let mut rotated = false;

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[[p, q]];
                let small = 100.0 * apq.abs();

                if a[[p, p]].abs() + small == a[[p, p]].abs()
                    && a[[q, q]].abs() + small == a[[q, q]].abs()
                {
                    a[[p, q]] = 0.0;
                    a[[q, p]] = 0.0;
                    continue;
                }

                rotated = true;
                let theta = (a[[q, q]] - a[[p, p]]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                let (x, y) = a.multi_slice_mut((s![.., p], s![.., q]));
                rotate(x, y, c, s);
                let (x, y) = a.multi_slice_mut((s![p, ..], s![q, ..]));
                rotate(x, y, c, s);
                let (x, y) = vectors.multi_slice_mut((s![.., p], s![.., q]));
                rotate(x, y, c, s);
            }
        }

        if !rotated {
            break;
        }
    }

    Ok((a.diag().mapv(|value| value * scale), vectors))
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use ndarray::{ArrayView1, array};

    use crate::utils;
    use crate::utils::{matrices, weighted_matrix};

    use super::*;

    #[test]
    fn test_symmetric_eigen() {
        let matrix = array![[4.0, 1.0, 0.5], [1.0, 3.0, -0.25], [0.5, -0.25, 2.0]];
        let (values, vectors) = symmetric_eigen(&matrix.view()).unwrap();
        let rebuilt = vectors.dot(&Array2::from_diag(&values)).dot(&vectors.t());

        for (expected, actual) in matrix.iter().zip(rebuilt.iter()) {
            assert_relative_eq!(*expected, *actual, epsilon = 1e-12);
        }

        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        assert_relative_eq!(sorted.iter().sum::<f64>(), 9.0, epsilon = 1e-12);

        let huge = array![[1e300, -1e300], [-1e300, 1e300]];
        let (values, _) = symmetric_eigen(&huge.view()).unwrap();
        assert!(values.iter().all(|value| value.is_finite()));

        let (values, vectors) = symmetric_eigen(&Array2::<f64>::zeros((2, 2)).view()).unwrap();
        assert_eq!(values, array![0.0, 0.0]);
        assert_eq!(vectors, Array2::<f64>::eye(2));
        assert!(symmetric_eigen(&Array2::<f64>::zeros((2, 3)).view()).is_err());
    }

    #[test]
    fn test_inverse() {
        let matrix = array![[4.0, 7.0, 2.0], [3.0, 6.0, 1.0], [2.0, 5.0, 3.0]];
        let product = matrix.dot(&inverse(&matrix.view()).unwrap());

        for ((i, j), &value) in product.indexed_iter() {
            assert_relative_eq!(value, if i == j { 1.0 } else { 0.0 }, epsilon = 1e-12);
        }

        assert_eq!(
            inverse(&array![[1.0, 2.0], [2.0, 4.0]].view()).unwrap_err(),
            Error::ScoreRange
        );
        assert_eq!(
            inverse(&array![[1.0, 2.0]].view()).unwrap_err(),
            Error::LengthMismatch
        );
    }

    #[test]
    fn test_eigen() {
        let tolerance = 1e-8;

        let xs = ArrayView1::from(&utils::fixtures::XS);
        let ys = ArrayView1::from(&utils::fixtures::YS);
        let winners = ArrayView1::from(&utils::fixtures::WINNERS);
        let weights = ArrayView1::from(&utils::fixtures::WEIGHTS);

        let (win_matrix, tie_matrix) =
            matrices(&xs, &ys, &winners, &weights, utils::fixtures::TOTAL).unwrap();

        let matrix = weighted_matrix(&win_matrix.view(), &tie_matrix.view(), 1.0, 0.5);

        let expected = array![
            0.22660407004949282,
            0.3454753633031655,
            0.3460059349519019,
            0.5935980672506849,
            0.5976776692514637,
        ];

        let (actual, convergence) = eigen(&matrix.view(), tolerance, 100).unwrap();

        assert_eq!(actual.len(), matrix.shape()[0]);
        assert!(convergence.converged);
        assert!(convergence.iterations > 0);

        for (left, right) in actual.iter().zip(expected.iter()) {
            assert_relative_eq!(left, right, epsilon = tolerance);
        }
    }

    #[test]
    fn test_pagerank() {
        let tolerance = 1e-8;

        let xs = ArrayView1::from(&utils::fixtures::XS);
        let ys = ArrayView1::from(&utils::fixtures::YS);
        let winners = ArrayView1::from(&utils::fixtures::WINNERS);
        let weights = ArrayView1::from(&utils::fixtures::WEIGHTS);

        let (win_matrix, tie_matrix) =
            matrices(&xs, &ys, &winners, &weights, utils::fixtures::TOTAL).unwrap();

        let matrix = weighted_matrix(&win_matrix.view(), &tie_matrix.view(), 1.0, 0.5);

        let expected = array![
            0.13280040999661397,
            0.15405089709854697,
            0.16240277665024724,
            0.2779483968089382,
            0.2727975194456537,
        ];

        let (actual, convergence) = pagerank(&matrix.view(), 0.85, tolerance, 100).unwrap();

        assert!(convergence.converged);
        assert!(convergence.iterations > 0);

        for (left, right) in actual.iter().zip(expected.iter()) {
            assert_relative_eq!(left, right, epsilon = tolerance);
        }
    }
}
