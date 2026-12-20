use std::collections::HashMap;

use ndarray::{Array2, ArrayView1};

use crate::Winner;
use crate::error::Error;
use crate::linalg::inverse;
use crate::method::{Comparisons, Fit, Method};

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
    use approx::assert_relative_eq;
    use ndarray::array;

    use super::*;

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
