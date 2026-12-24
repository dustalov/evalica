use std::ops::AddAssign;

use ndarray::{Array1, ArrayView2, ScalarOperand, Zip};

use crate::Convergence;
use crate::checks::{check_non_negative, check_tolerance};
use crate::error::Error;
use num_traits::{Float, FromPrimitive};

/// Implements the Bradley–Terry model for pairwise comparisons.
///
/// The Bradley–Terry model is a probabilistic model that predicts the outcome of a pairwise comparison.
/// It assigns a score to each item, and the probability of item `i` winning against item `j` is
/// proportional to the ratio of their scores.
///
/// # Arguments
///
/// * `matrix` - A 2D array representing the pairwise comparison matrix. `matrix[i][j]` is the number of times item `i` won against item `j`.
/// * `smoothing` - The pseudo-count added to the wins and the comparisons of every item.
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
/// Returns an error if the smoothing or the tolerance is invalid, the matrix is not square,
/// or the scores do not fit in floating-point numbers.
pub fn bradley_terry<A: Float + FromPrimitive + ScalarOperand + AddAssign>(
    matrix: &ArrayView2<A>,
    smoothing: A,
    tolerance: A,
    limit: usize,
) -> Result<(Array1<A>, Convergence), Error> {
    check_tolerance(tolerance)?;
    check_non_negative("smoothing", smoothing)?;

    if !matrix.is_square() {
        return Err(Error::LengthMismatch);
    }

    let n = matrix.nrows();
    let n_as_a = A::from(n).ok_or(Error::ScoreRange)?;
    let mut scores = Array1::ones(n);

    let mut converged = false;
    let mut iterations = 0;

    if matrix.is_empty() {
        return Ok((
            scores,
            Convergence {
                iterations,
                converged: true,
            },
        ));
    }

    let matrix_t = matrix.t();
    let matrix_t = matrix_t.as_standard_layout();
    let mut scores_new = Array1::zeros(n);
    let mut logs = Array1::zeros(n);

    while !converged && iterations < limit {
        iterations += 1;

        scores_new.assign(&scores);

        // Newman (2023), Eq. (12), one score at a time; smoothing as alpha in choix's mm_pairwise.
        for i in 0..n {
            let mut numerator = A::zero();
            let mut denominator = A::zero();
            let score_i = scores_new[i];

            for j in 0..n {
                let sum_scores = score_i + scores_new[j];
                numerator += matrix[[i, j]] * scores_new[j] / sum_scores;
                denominator += matrix_t[[i, j]] / sum_scores;
            }

            scores_new[i] = (numerator + smoothing) / (denominator + smoothing);
        }

        if !scores_new.iter().all(|&x| x.is_finite() && x > A::zero()) {
            return Err(Error::ScoreRange);
        }

        let mean = if smoothing > A::zero() {
            scores_new.sum() / n_as_a
        } else {
            geometric_mean(&scores_new, &mut logs, n_as_a)
        };

        scores_new.mapv_inplace(|x| x / mean);
        // The intervals and the ranks come from the log-scores, so a small score must settle as well as a large one.
        converged = largest_change(&scores_new, &scores) < tolerance;

        std::mem::swap(&mut scores, &mut scores_new);
    }

    if smoothing > A::zero() {
        let mean = geometric_mean(&scores, &mut logs, n_as_a);
        scores.mapv_inplace(|x| x / mean);
    }

    Ok((
        scores,
        Convergence {
            iterations,
            converged,
        },
    ))
}

/// The largest change of a log-score.
fn largest_change<A: Float>(new: &Array1<A>, old: &Array1<A>) -> A {
    Zip::from(new)
        .and(old)
        .fold(A::zero(), |max, &new, &old| max.max((new / old).ln().abs()))
}

fn geometric_mean<A: Float>(scores: &Array1<A>, logs: &mut Array1<A>, n: A) -> A {
    Zip::from(&mut *logs)
        .and(scores)
        .for_each(|l, &x| *l = x.ln());
    (logs.sum() / n).exp()
}

/// Implements the Newman model for pairwise comparisons.
///
/// The Newman model is an extension of the Bradley–Terry model that accounts for ties.
/// It introduces a parameter `v` that represents the probability of a draw.
///
/// # Arguments
///
/// * `win_matrix` - A 2D array representing the pairwise win matrix. `win_matrix[i][j]` is the number of times item `i` won against item `j`.
/// * `tie_matrix` - A 2D array representing the pairwise tie matrix. `tie_matrix[i][j]` is the number of times item `i` tied with item `j`.
/// * `v_init` - The initial value for the `v` parameter.
/// * `tolerance` - The tolerance for checking convergence.
/// * `limit` - The maximum number of iterations.
///
/// # Returns
///
/// A tuple containing:
/// * A 1D array of scores for each item.
/// * The final value of the `v` parameter.
/// * How the iterations stopped.
///
/// # Errors
///
/// Returns an error if the initial `v` or the tolerance is invalid, the matrices have different shapes,
/// are not square, or the scores do not fit in floating-point numbers.
pub fn newman(
    win_matrix: &ArrayView2<f64>,
    tie_matrix: &ArrayView2<f64>,
    v_init: f64,
    tolerance: f64,
    limit: usize,
) -> Result<(Array1<f64>, f64, Convergence), Error> {
    check_tolerance(tolerance)?;
    check_non_negative("v_init", v_init)?;

    if win_matrix.shape() != tie_matrix.shape() || !win_matrix.is_square() {
        return Err(Error::LengthMismatch);
    }

    let n = win_matrix.nrows();
    let mut scores = Array1::<f64>::ones(n);
    let mut v = v_init;

    let mut converged = false;
    let mut iterations = 0;

    if win_matrix.is_empty() && tie_matrix.is_empty() {
        return Ok((
            scores,
            v,
            Convergence {
                iterations,
                converged: true,
            },
        ));
    }

    let win_tie_half = win_matrix + &(tie_matrix / 2.0);
    let win_tie_half_t = win_tie_half.t().as_standard_layout().into_owned();

    let mut scores_old = Array1::<f64>::zeros(n);
    let mut sqrt_scores = scores.mapv(f64::sqrt);

    let mut numerator_terms = Array1::<f64>::zeros(n);
    let mut denominator_terms = Array1::<f64>::zeros(n);

    while !converged && iterations < limit {
        iterations += 1;

        scores_old.assign(&scores);
        let v_old = v;

        let loss_share = 1.0 / (1.0 + v);
        let tie_share = 1.0 - loss_share;

        // Newman (2023), Eq. (38), updating each score in turn as Section 6 recommends.
        for i in 0..n {
            let score_i = scores[i];
            let sqrt_score_i = sqrt_scores[i];

            Zip::from(&mut numerator_terms)
                .and(&mut denominator_terms)
                .and(win_tie_half.row(i))
                .and(win_tie_half_t.row(i))
                .and(&scores)
                .and(&sqrt_scores)
                .for_each(
                    |numerator, denominator, &wins, &losses, &score_j, &sqrt_score_j| {
                        let sqrt_scores_outer = sqrt_score_j * sqrt_score_i;
                        let sum_scores = score_j + score_i;
                        let common_denominator =
                            loss_share * sum_scores + 2.0 * tie_share * sqrt_scores_outer;

                        *numerator = wins * (loss_share * score_j + tie_share * sqrt_scores_outer)
                            / common_denominator;
                        *denominator = losses
                            * (loss_share + tie_share * (sqrt_score_j / sqrt_score_i))
                            / common_denominator;
                    },
                );

            scores[i] = numerator_terms.sum() / denominator_terms.sum();

            if !(scores[i].is_finite() && scores[i] > 0.0) {
                return Err(Error::ScoreRange);
            }

            sqrt_scores[i] = scores[i].sqrt();
        }

        // Newman (2023), Section 2: the geometric mean of the scores is 1.
        let geometric_mean = (scores.mapv(f64::ln).sum() / n as f64).exp();
        scores /= geometric_mean;
        sqrt_scores = scores.mapv(f64::sqrt);

        // Newman (2023), Eq. (40), applied once per cycle on the updated scores.
        let mut v_numerator = 0.0;
        let mut v_denominator = 0.0;

        for i in 0..n {
            let score_i = scores[i];
            let sqrt_score_i = sqrt_scores[i];

            Zip::from(&mut numerator_terms)
                .and(&mut denominator_terms)
                .and(tie_matrix.row(i))
                .and(win_matrix.row(i))
                .and(&scores)
                .and(&sqrt_scores)
                .for_each(
                    |numerator, denominator, &ties, &wins, &score_j, &sqrt_score_j| {
                        let sqrt_scores_outer = sqrt_score_i * sqrt_score_j;
                        let sum_scores = score_i + score_j;
                        let common_denominator =
                            loss_share * sum_scores + 2.0 * tie_share * sqrt_scores_outer;

                        *numerator = ties * sum_scores / common_denominator;
                        *denominator = wins * sqrt_scores_outer / common_denominator;
                    },
                );

            v_numerator += numerator_terms.sum();
            v_denominator += denominator_terms.sum();
        }

        v = (v_numerator / 2.0) / (v_denominator * 2.0);

        // The intervals and the ranks come from the log-scores, so a small score must settle as well as a large one.
        converged =
            largest_change(&scores, &scores_old) < tolerance && (v - v_old).abs() <= tolerance * v;
    }

    Ok((
        scores,
        v,
        Convergence {
            iterations,
            converged,
        },
    ))
}

#[cfg(test)]
mod tests {
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use ndarray::{ArrayView1, array};

    use crate::utils;
    use crate::utils::{matrices, weighted_matrix};

    use super::{bradley_terry, newman};

    #[test]
    fn test_bradley_terry() {
        let tolerance = 1e-8;

        let xs = ArrayView1::from(&utils::fixtures::XS);
        let ys = ArrayView1::from(&utils::fixtures::YS);
        let winners = ArrayView1::from(&utils::fixtures::WINNERS);
        let weights = ArrayView1::from(&utils::fixtures::WEIGHTS);

        let (win_matrix, tie_matrix) =
            matrices(&xs, &ys, &winners, &weights, utils::fixtures::TOTAL).unwrap();

        let matrix = weighted_matrix(&win_matrix.view(), &tie_matrix.view(), 1.0, 0.5);

        let expected = array![
            0.050799672530389396,
            0.1311506914535368,
            0.13168568070110523,
            0.33688868041573855,
            0.34947527489923,
        ];

        let (actual, convergence) = bradley_terry(&matrix.view(), 0.0, tolerance, 100).unwrap();

        assert_eq!(actual.len(), matrix.shape()[0]);
        assert!(convergence.converged);
        assert_ne!(convergence.iterations, 0);

        let actual_normalized = actual.clone() / actual.sum();

        for (left, right) in actual_normalized.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(left, right, epsilon = tolerance * 1e1);
        }
    }

    #[test]
    fn test_newman() {
        let tolerance = 1e-8;

        let xs = ArrayView1::from(&utils::fixtures::XS);
        let ys = ArrayView1::from(&utils::fixtures::YS);
        let winners = ArrayView1::from(&utils::fixtures::WINNERS);
        let weights = ArrayView1::from(&utils::fixtures::WEIGHTS);

        let (win_matrix, tie_matrix) =
            matrices(&xs, &ys, &winners, &weights, utils::fixtures::TOTAL).unwrap();

        let expected_v = 3.460999114061236;
        let v_init = 0.5;

        let expected = array![
            0.019337335059137654,
            0.5166781281626425,
            0.5179465950111889,
            13.777405175124848,
            14.025904810659737,
        ];

        let (actual, v, convergence) = newman(
            &win_matrix.view(),
            &tie_matrix.view(),
            v_init,
            tolerance,
            1000,
        )
        .unwrap();

        assert_eq!(actual.len(), win_matrix.shape()[0]);
        assert_eq!(actual.len(), tie_matrix.shape()[0]);
        assert!(convergence.converged);
        assert_ne!(convergence.iterations, 0);

        for (left, right) in actual.iter().zip(expected.iter()) {
            assert_relative_eq!(left, right, max_relative = tolerance * 1e1);
        }

        assert!((v - v_init).abs() > tolerance);
        assert!(v.is_normal());
        assert_abs_diff_eq!(v, expected_v, epsilon = tolerance * 1e3);
    }
}
