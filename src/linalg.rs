use std::ops::DivAssign;

use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2, ArrayView2, Axis, ErrorKind, ScalarOperand, ShapeError, Zip};
use num_traits::Float;

use crate::Convergence;
use crate::error::Error;
use crate::support::{check_damping, check_tolerance};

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

fn pagerank_matrix(matrix: &ArrayView2<f64>, damping: f64) -> Array2<f64> {
    if matrix.shape()[0] == 0 {
        return Array2::<f64>::zeros((0, 0));
    }

    let p = 1.0 / matrix.shape()[0] as f64;

    // Brin and Page (1998), Section 2.1.1; dangling elements spread evenly, Langville and Meyer (2006), Section 4.5.
    let sums = matrix.sum_axis(Axis(0));
    let mut matrix = matrix.to_owned();

    let uniform = p / (0..matrix.shape()[0]).fold(0.0, |sum, _| sum + p);

    Zip::from(&mut matrix)
        .and_broadcast(&sums)
        .for_each(|x, &sum| *x = if sum == 0.0 { uniform } else { *x / sum });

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

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use ndarray::{ArrayView1, array};

    use crate::utils;
    use crate::utils::{matrices, weighted_matrix};

    use super::*;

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
