use std::ops::{AddAssign, DivAssign};

use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2, ArrayView2, Axis, ScalarOperand, Zip, concatenate, s};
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
pub fn eigen<A: Float + ScalarOperand + AddAssign + DivAssign>(
    matrix: &ArrayView2<A>,
    tolerance: A,
    limit: usize,
) -> Result<(Array1<A>, Convergence), Error> {
    // Bonacich (1987): the scores are the leading eigenvector of the matrix of wins.
    // Meyer (2000), Section 8.3: A + I is primitive when A is irreducible, so the power method converges.
    power_method(matrix, tolerance, limit, true)
}

fn power_method<A: Float + ScalarOperand + AddAssign + DivAssign>(
    matrix: &ArrayView2<A>,
    tolerance: A,
    limit: usize,
    shift: bool,
) -> Result<(Array1<A>, Convergence), Error> {
    check_tolerance(tolerance)?;

    if !matrix.is_square() {
        return Err(Error::LengthMismatch);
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
            scores_new += &scores;
        }

        let norm = scores_new.dot(&scores_new).sqrt();

        if !norm.is_zero() {
            scores_new /= norm;
        }

        Zip::from(&mut diff)
            .and(&scores_new)
            .and(&scores)
            .for_each(|d, &new, &old| *d = new - old);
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

    Zip::from(&mut matrix)
        .and_broadcast(&sums)
        .for_each(|x, &sum| *x = if sum == 0.0 { p } else { *x / sum });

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
        return Err(Error::LengthMismatch);
    }

    let pagerank_matrix = pagerank_matrix(matrix, damping);

    // Langville and Meyer (2006), Section 4.5: the Google matrix is primitive when damping < 1.
    let (mut scores, convergence) = power_method(&pagerank_matrix.view(), tolerance, limit, false)?;
    scores /= scores.sum();

    Ok((scores, convergence))
}

/// Inverts a square matrix by Gauss–Jordan elimination with partial pivoting, as LAPACK's `getrf` and `getri` do.
///
/// Golub, G.H., Van Loan, C.F.: Matrix Computations. 4th edn. Johns Hopkins University Press (2013), Section 3.4.
///
/// # Errors
///
/// Returns an error if the matrix is not square, or [`Error::ScoreRange`] if it is singular,
/// which happens when the scores are so far apart that the comparisons carry no information.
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

/// Whether a symmetric matrix is positive definite, which is when it has a Cholesky factorization.
///
/// Golub, G.H., Van Loan, C.F.: Matrix Computations. 4th edn. Johns Hopkins University Press (2013), Section 4.2.
pub(crate) fn is_positive_definite(matrix: &ArrayView2<f64>) -> bool {
    let mut factor = matrix.to_owned();

    for i in 0..factor.nrows() {
        for j in 0..=i {
            let known = factor.slice(s![i, ..j]).dot(&factor.slice(s![j, ..j]));
            let rest = factor[[i, j]] - known;

            if i != j {
                factor[[i, j]] = rest / factor[[j, j]];
            } else if rest > 0.0 {
                factor[[i, i]] = rest.sqrt();
            } else {
                return false;
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use ndarray::{ArrayView1, array};

    use crate::utils;
    use crate::utils::{matrices, weighted_matrix};

    use super::*;

    #[test]
    fn test_is_positive_definite() {
        let definite = array![[4.0, 1.0, 0.5], [1.0, 3.0, -0.25], [0.5, -0.25, 2.0]];
        assert!(is_positive_definite(&definite.view()));

        // The eigenvalues are 1 plus and minus the correlation.
        for (correlation, expected) in [(0.999, true), (1.001, false), (-1.001, false)] {
            let matrix = array![[1.0, correlation], [correlation, 1.0]];
            assert_eq!(is_positive_definite(&matrix.view()), expected);
        }

        assert!(!is_positive_definite(&Array2::zeros((2, 2)).view()));
        assert!(is_positive_definite(&Array2::zeros((0, 0)).view()));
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
