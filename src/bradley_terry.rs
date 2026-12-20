use std::collections::HashMap;
use std::ops::AddAssign;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ErrorKind, ScalarOperand, ShapeError, Zip};

use crate::checks::{check_non_negative, check_tolerance};
use crate::error::Error;
use crate::linalg::inverse;
use crate::method::{Comparisons, Fit, Method};
use crate::{Convergence, Winner};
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
        return Err(ShapeError::from_kind(ErrorKind::IncompatibleShape).into());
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
    let mut diff = Array1::zeros(n);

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

        Zip::from(&mut diff)
            .and(&mut scores_new)
            .and(&scores)
            .for_each(|d, new, &old| {
                *new = *new / mean;
                *d = *new - old;
            });
        converged = diff.dot(&diff).sqrt() < tolerance;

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
#[allow(clippy::suboptimal_flops)]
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
        return Err(ShapeError::from_kind(ErrorKind::IncompatibleShape).into());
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

    let mut scores_old = Array1::<f64>::zeros(n);
    let mut sqrt_scores = scores.mapv(f64::sqrt);

    let mut numerator_terms = vec![0.0; n];
    let mut denominator_terms = vec![0.0; n];
    let mut v_numerator_terms = vec![0.0; n];
    let mut v_denominator_terms = vec![0.0; n];

    while !converged && iterations < limit {
        iterations += 1;

        scores_old.assign(&scores);

        let loss_share = 1.0 / (1.0 + v);
        let tie_share = 1.0 - loss_share;

        // Newman (2023), Eq. (38), updating each score in turn as Section 6 recommends.
        for i in 0..n {
            let score_i = scores[i];
            let sqrt_score_i = sqrt_scores[i];

            for j in 0..n {
                let score_j = scores[j];
                let sqrt_scores_outer = sqrt_scores[j] * sqrt_score_i;
                let sum_scores = score_j + score_i;
                let common_denominator =
                    loss_share * sum_scores + 2.0 * tie_share * sqrt_scores_outer;

                numerator_terms[j] = win_tie_half[[i, j]]
                    * (loss_share * score_j + tie_share * sqrt_scores_outer)
                    / common_denominator;
                denominator_terms[j] = win_tie_half[[j, i]]
                    * (loss_share + tie_share * (sqrt_scores[j] / sqrt_score_i))
                    / common_denominator;
            }

            scores[i] = ArrayView1::from(&numerator_terms).sum()
                / ArrayView1::from(&denominator_terms).sum();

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
            for j in 0..n {
                let sqrt_scores_outer = sqrt_scores[i] * sqrt_scores[j];
                let sum_scores = scores[i] + scores[j];
                let common_denominator =
                    loss_share * sum_scores + 2.0 * tie_share * sqrt_scores_outer;

                v_numerator_terms[j] = tie_matrix[[i, j]] * sum_scores / common_denominator;
                v_denominator_terms[j] =
                    win_matrix[[i, j]] * sqrt_scores_outer / common_denominator;
            }

            v_numerator += ArrayView1::from(&v_numerator_terms).sum();
            v_denominator += ArrayView1::from(&v_denominator_terms).sum();
        }

        v = (v_numerator / 2.0) / (v_denominator * 2.0);

        let max_difference = Zip::from(&scores)
            .and(&scores_old)
            .fold(0.0_f64, |max, &new, &old| max.max((new - old).abs()));
        converged = max_difference < tolerance;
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

/// The Bradley–Terry fit with the covariance of its log-scores.
#[derive(Clone, Debug, PartialEq)]
pub struct Covariance {
    /// The Bradley–Terry fit on all the comparisons.
    pub fit: Fit,
    /// The covariance of the logarithms of the scores of the present elements, in their order in the index.
    pub cov: Array2<f64>,
}

fn expit(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// Estimates the covariance of the Bradley–Terry log-scores, as `evalica.bradley_terry_covariance` in Python.
///
/// The covariance is the sandwich H⁻¹JH⁻¹, where J sums the score contributions within each group,
/// corrected by G/(G−1) for G groups. Without smoothing, H is singular, as the scores are defined
/// up to a scale, so its inverse is the Moore–Penrose one, and the log-scores are centred to sum to zero.
/// With smoothing, H includes the curvature of the penalty. `groups` maps every comparison to its group.
///
/// The Moore–Penrose inverse follows Gutman and Xiao (2004), <https://doi.org/10.2298/BMAT0429015G>.
///
/// # Errors
///
/// Returns an error if the input or an option is invalid, the scores do not exist,
/// or the comparisons come from fewer than two groups.
#[allow(clippy::similar_names, clippy::suboptimal_flops)]
pub fn bradley_terry_covariance(
    comparisons: &Comparisons,
    weights: &ArrayView1<f64>,
    groups: &ArrayView1<usize>,
    tolerance: f64,
    limit: usize,
    smoothing: f64,
) -> Result<Covariance, Error> {
    let method = Method::BradleyTerry {
        tolerance,
        limit,
        smoothing,
    };
    let fit = method.fit(comparisons, weights)?;

    if groups.len() != comparisons.xs.len() {
        return Err(Error::LengthMismatch);
    }

    let mut position = vec![usize::MAX; comparisons.total];
    let mut labels = 0;

    for (element, &present) in fit.present.iter().enumerate() {
        if present {
            position[element] = labels;
            labels += 1;
        }
    }

    let log_scores: Vec<f64> = fit.scores.iter().map(|score| score.ln()).collect();

    let mut kept = Vec::new();

    for i in 0..comparisons.xs.len() {
        let (x, y) = (comparisons.xs[i], comparisons.ys[i]);
        let (win, loss) = match comparisons.winners[i] {
            Winner::Draw => (comparisons.tie_weight, comparisons.tie_weight),
            Winner::X => (comparisons.win_weight, 0.0),
            Winner::Y => (0.0, comparisons.win_weight),
        };
        let (win, loss) = (weights[i] * win, weights[i] * loss);

        if x != y && win + loss > 0.0 {
            kept.push((position[x], position[y], win, loss, groups[i]));
        }
    }

    let scale = kept
        .iter()
        .map(|&(_, _, win, loss, _)| win + loss)
        .fold(0.0, f64::max);
    let scale = if scale > 0.0 { scale } else { 1.0 };

    let mut sorted: Vec<usize> = kept.iter().map(|&(.., group)| group).collect();
    sorted.sort_unstable();
    sorted.dedup();
    let code: HashMap<usize, usize> = sorted.iter().enumerate().map(|(c, &g)| (g, c)).collect();
    let n_clusters = sorted.len();

    if labels > 0 && n_clusters < 2 {
        return Err(Error::Value(
            "the comparisons must come from at least two clusters".to_owned(),
        ));
    }

    let mut information = Array2::<f64>::zeros((labels, labels));
    let mut contributions = Array2::<f64>::zeros((n_clusters, labels));

    for &(x, y, win, loss, group) in &kept {
        let (win, loss) = (win / scale, loss / scale);
        let share = expit(log_scores[x] - log_scores[y]);
        let residual = win - (win + loss) * share;
        let curvature = (win + loss) * share * (1.0 - share);

        information[[x, x]] += curvature;
        information[[y, y]] += curvature;
        information[[x, y]] -= curvature;
        information[[y, x]] -= curvature;

        contributions[[code[&group], x]] += residual;
        contributions[[code[&group], y]] -= residual;
    }

    let bread = if smoothing > 0.0 {
        let scores: Vec<f64> = log_scores.iter().map(|log_score| log_score.exp()).collect();
        let mean = scores.iter().sum::<f64>() / labels as f64;

        for (i, &score) in scores.iter().enumerate() {
            information[[i, i]] += smoothing / scale * score / mean;
        }

        inverse(&information.view())?
    } else {
        let mean = 1.0 / labels.max(1) as f64;
        inverse(&(information + mean).view())? - mean
    };

    let correction = n_clusters as f64 / n_clusters.saturating_sub(1).max(1) as f64;
    let meat = (contributions.t().to_owned() * correction).dot(&contributions);
    let centre = Array2::<f64>::eye(labels) - 1.0 / labels.max(1) as f64;
    let cov = centre.dot(&bread).dot(&meat).dot(&bread).dot(&centre);
    let cov = (&cov + &cov.t()) / 2.0;

    Ok(Covariance { fit, cov })
}

#[cfg(test)]
mod tests {
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use ndarray::{ArrayView1, array};

    use crate::Winner;
    use crate::error::Error;
    use crate::method::Comparisons;
    use crate::utils;
    use crate::utils::{matrices, weighted_matrix};

    use super::{bradley_terry, bradley_terry_covariance, newman};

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
            assert_abs_diff_eq!(left, right, epsilon = tolerance * 1e1);
        }

        assert!((v - v_init).abs() > tolerance);
        assert!(v.is_normal());
        assert_abs_diff_eq!(v, expected_v, epsilon = tolerance * 1e3);
    }

    #[test]
    fn test_bradley_terry_covariance() {
        let xs = array![0, 1, 2, 0, 1, 2];
        let ys = array![1, 2, 0, 1, 2, 0];
        let winners = array![
            Winner::X,
            Winner::X,
            Winner::X,
            Winner::Y,
            Winner::Draw,
            Winner::X
        ];
        let weights = array![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let comparisons = Comparisons {
            xs: xs.view(),
            ys: ys.view(),
            winners: winners.view(),
            total: 3,
            win_weight: 1.0,
            tie_weight: 0.5,
        };
        let groups = array![0, 1, 2, 3, 4, 5];
        let result = bradley_terry_covariance(
            &comparisons,
            &weights.view(),
            &groups.view(),
            1e-12,
            1000,
            0.0,
        )
        .unwrap();

        assert_eq!(result.cov.dim(), (3, 3));

        for row in result.cov.rows() {
            assert_relative_eq!(row.sum(), 0.0, epsilon = 1e-12);
        }

        assert!(result.cov.diag().iter().all(|&variance| variance > 0.0));

        let one = array![0, 0, 0, 0, 0, 0];
        assert_eq!(
            bradley_terry_covariance(&comparisons, &weights.view(), &one.view(), 1e-12, 1000, 0.0)
                .unwrap_err(),
            Error::Value("the comparisons must come from at least two clusters".to_owned())
        );

        let short = array![0, 1];
        assert_eq!(
            bradley_terry_covariance(
                &comparisons,
                &weights.view(),
                &short.view(),
                1e-12,
                1000,
                0.0
            )
            .unwrap_err(),
            Error::LengthMismatch
        );
    }
}
