use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::Winner;
use crate::error::Error;
use crate::linalg::inverse;
use crate::method::{Comparisons, Fit, Method};

/// The fit of a pairwise method with the covariance of its log-scores.
#[derive(Clone, Debug, PartialEq)]
pub struct Covariance {
    /// The fit on all the comparisons.
    pub fit: Fit,
    /// The logarithms of the scores of the present elements, which sum to zero.
    pub scores: Array1<f64>,
    /// The covariance of the log-scores, in the order of the present elements in the index.
    pub cov: Array2<f64>,
    /// The number of groups that have comparisons.
    pub n_clusters: usize,
}

/// The number of clusters whose contributions are held in memory at once.
const CLUSTERS_AT_ONCE: usize = 4096;

/// One comparison between two scored elements.
struct Comparison {
    x: usize,
    y: usize,
    win: f64,
    loss: f64,
    tie: f64,
    group: usize,
}

fn expit(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// The comparisons of the scored elements, as the method counts them, with the groups coded from 0.
fn counted(
    method: &Method,
    comparisons: &Comparisons,
    weights: &ArrayView1<f64>,
    groups: &ArrayView1<usize>,
    present: &[bool],
) -> (Vec<Comparison>, usize) {
    let mut position = vec![usize::MAX; comparisons.total];

    for (label, element) in (0..comparisons.total).filter(|&i| present[i]).enumerate() {
        position[element] = label;
    }

    let halved = matches!(method, Method::BradleyTerry { .. });
    let mut kept = Vec::new();

    for i in 0..comparisons.xs.len() {
        let (x, y) = (comparisons.xs[i], comparisons.ys[i]);
        let won = weights[i] * comparisons.win_weight;
        let tied = weights[i] * comparisons.tie_weight;
        let (win, loss, tie) = match comparisons.winners[i] {
            Winner::Draw if halved => (tied, tied, 0.0),
            Winner::Draw => (0.0, 0.0, tied),
            Winner::X => (won, 0.0, 0.0),
            Winner::Y => (0.0, won, 0.0),
        };

        if x != y && win + loss + tie > 0.0 {
            kept.push(Comparison {
                x: position[x],
                y: position[y],
                win,
                loss,
                tie,
                group: groups[i],
            });
        }
    }

    let mut sorted: Vec<usize> = kept.iter().map(|comparison| comparison.group).collect();
    sorted.sort_unstable();
    sorted.dedup();

    for comparison in &mut kept {
        comparison.group = sorted.partition_point(|&group| group < comparison.group);
    }

    (kept, sorted.len())
}

/// Adds the product of the transposed matrix and the matrix itself, whose entries are mostly zeros.
fn add_sparse_product(product: &mut Array2<f64>, matrix: &ArrayView2<f64>) {
    for row in matrix.rows() {
        for (i, &value) in row.iter().enumerate() {
            if value != 0.0 {
                product.row_mut(i).scaled_add(value, &row);
            }
        }
    }
}

/// The sum over the clusters of the outer products of their contributions to the score.
///
/// `residuals` has the contribution of every comparison to its first element, and to the tie parameter,
/// which moves the contributions by `slope`.
fn outer_products(
    kept: &[Comparison],
    residuals: &[(f64, f64)],
    n_clusters: usize,
    slope: Option<&Array1<f64>>,
    n: usize,
) -> Array2<f64> {
    let mut order: Vec<usize> = (0..kept.len()).collect();
    order.sort_by_key(|&i| kept[i].group);

    let mut product = Array2::zeros((n, n));
    let mut comparisons = order.into_iter().peekable();

    for start in (0..n_clusters).step_by(CLUSTERS_AT_ONCE) {
        let end = n_clusters.min(start + CLUSTERS_AT_ONCE);
        let mut contributions = Array2::<f64>::zeros((end - start, n));
        let mut tie_contributions = Array1::<f64>::zeros(end - start);

        while let Some(i) = comparisons.next_if(|&i| kept[i].group < end) {
            let (group, (residual, tie_residual)) = (kept[i].group - start, residuals[i]);
            contributions[[group, kept[i].x]] += residual;
            contributions[[group, kept[i].y]] -= residual;
            tie_contributions[group] += tie_residual;
        }

        if let Some(slope) = slope {
            for (mut row, &tie) in contributions.rows_mut().into_iter().zip(&tie_contributions) {
                row.scaled_add(-tie, slope);
            }

            product += &contributions.t().dot(&contributions);
        } else {
            add_sparse_product(&mut product, &contributions.view());
        }
    }

    product
}

/// Estimates the covariance of the log-scores of Bradley–Terry or Newman, as `evalica.covariance` in Python.
///
/// The covariance is the sandwich H⁻¹JH⁻¹, where J sums the score contributions within each group,
/// corrected by G/(G−1) for G groups. Without smoothing, H is singular, as the scores are defined
/// up to a scale, so its inverse is the Moore–Penrose one, and the log-scores are centred to sum to zero.
/// With the smoothing of Bradley–Terry, H includes the curvature of the penalty. For Newman, the model of
/// Davidson (1970), <https://doi.org/10.1080/01621459.1970.10481082>, the covariance includes the uncertainty
/// of the tie parameter. `groups` maps every comparison to its group.
///
/// The Moore–Penrose inverse follows Gutman and Xiao (2004), <https://doi.org/10.2298/BMAT0429015G>.
///
/// # Errors
///
/// Returns an error if the method is another one, the input or an option is invalid, the scores do not exist,
/// or the comparisons come from fewer than two groups.
#[allow(clippy::suboptimal_flops, clippy::too_many_lines)]
pub fn covariance(
    method: &Method,
    comparisons: &Comparisons,
    weights: &ArrayView1<f64>,
    groups: &ArrayView1<usize>,
) -> Result<Covariance, Error> {
    let smoothing = match *method {
        Method::BradleyTerry { smoothing, .. } => smoothing,
        Method::Newman { .. } => 0.0,
        _ => {
            return Err(Error::Value(format!(
                "covariance needs bradley_terry or newman, not {}; use bootstrap",
                method.name()
            )));
        }
    };

    if groups.len() != comparisons.xs.len() {
        return Err(Error::LengthMismatch);
    }

    let fit = method.fit(comparisons, weights)?;
    let scores = fit.scores.mapv(f64::ln);
    let n = scores.len();
    let v = fit.v.unwrap_or(0.0);
    let (kept, n_clusters) = counted(method, comparisons, weights, groups, &fit.present);

    if n > 0 && n_clusters < 2 {
        return Err(Error::Value(
            "the comparisons must come from at least two clusters".to_owned(),
        ));
    }

    let scale = kept
        .iter()
        .map(|comparison| comparison.win + comparison.loss + comparison.tie)
        .fold(0.0, f64::max);
    let scale = if scale > 0.0 { scale } else { 1.0 };

    let mut information = Array2::<f64>::zeros((n, n));
    let mut residuals = Vec::with_capacity(kept.len());
    let mut cross = Array1::<f64>::zeros(n);
    let mut tie_information = 0.0;

    for &Comparison {
        x,
        y,
        win,
        loss,
        tie,
        ..
    } in &kept
    {
        let (win, loss, tie) = (win / scale, loss / scale, tie / scale);
        let total = win + loss + tie;

        // Davidson (1970): a tie has the odds 2v against the geometric mean of the scores; without ties,
        // this is the model of Bradley and Terry (1952).
        let difference = scores[x] - scores[y];
        let win_share = expit(difference);
        let tie_share = if v > 0.0 {
            let log_sum = difference.abs() / 2.0 + (-difference.abs()).exp().ln_1p();
            expit(std::f64::consts::LN_2 + v.ln() - log_sum)
        } else {
            0.0
        };
        let share = (1.0 - tie_share) * win_share + tie_share / 2.0;
        let tie_curvature = total * tie_share * (1.0 - tie_share);

        let residual = win + tie / 2.0 - total * share;
        let curvature = total * (1.0 - tie_share) * win_share * (1.0 - win_share)
            + tie_curvature * (win_share - 0.5).powi(2);

        information[[x, x]] += curvature;
        information[[y, y]] += curvature;
        information[[x, y]] -= curvature;
        information[[y, x]] -= curvature;

        residuals.push((residual, tie - total * tie_share));

        cross[x] += tie_curvature * (0.5 - win_share);
        cross[y] -= tie_curvature * (0.5 - win_share);
        tie_information += tie_curvature;
    }

    // Boyd and Vandenberghe (2004), Appendix A.5.5: the Schur complement eliminates log v.
    let slope = (tie_information > 0.0).then(|| &cross / tie_information);

    if let Some(slope) = &slope {
        for (i, mut row) in information.rows_mut().into_iter().enumerate() {
            row.scaled_add(-cross[i], slope);
        }
    }

    let bread = if smoothing > 0.0 {
        let mean = fit.scores.sum() / n as f64;

        for (i, &score) in fit.scores.iter().enumerate() {
            information[[i, i]] += smoothing / scale * score / mean;
        }

        inverse(&information.view())?
    } else {
        let mean = 1.0 / n.max(1) as f64;
        inverse(&(information + mean).view())? - mean
    };

    let correction = n_clusters as f64 / n_clusters.saturating_sub(1).max(1) as f64;
    let meat = outer_products(&kept, &residuals, n_clusters, slope.as_ref(), n) * correction;
    let centre = Array2::<f64>::eye(n) - 1.0 / n.max(1) as f64;
    let cov = centre.dot(&bread).dot(&meat).dot(&bread).dot(&centre);
    let cov = (&cov + &cov.t()) / 2.0;

    Ok(Covariance {
        fit,
        scores,
        cov,
        n_clusters,
    })
}

#[cfg(test)]
mod tests {
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use ndarray::{Array1, ArrayView1, array};

    use super::{CLUSTERS_AT_ONCE, Covariance, covariance};
    use crate::Winner;
    use crate::error::Error;
    use crate::method::{Comparisons, Method};

    const BRADLEY_TERRY: Method = Method::BradleyTerry {
        tolerance: 1e-12,
        limit: 1000,
        smoothing: 0.0,
    };
    const NEWMAN: Method = Method::Newman {
        v_init: 0.5,
        tolerance: 1e-12,
        limit: 1000,
    };

    fn covariance_of(
        method: &Method,
        winners: &Array1<Winner>,
        tie_weight: f64,
        groups: &[usize],
    ) -> Result<Covariance, Error> {
        let (xs, ys) = (array![0, 1, 2, 0, 1, 2], array![1, 2, 0, 1, 2, 0]);
        let comparisons = Comparisons {
            xs: xs.view(),
            ys: ys.view(),
            winners: winners.view(),
            total: 3,
            win_weight: 1.0,
            tie_weight,
        };
        covariance(
            method,
            &comparisons,
            &Array1::ones(6).view(),
            &groups.into(),
        )
    }

    #[test]
    fn test_covariance() {
        use Winner::{Draw, X, Y};

        let winners = array![X, X, X, Y, Draw, X];
        let groups = [0, 1, 2, 3, 4, 5];

        for (method, tie_weight) in [(BRADLEY_TERRY, 0.5), (NEWMAN, 1.0)] {
            let result = covariance_of(&method, &winners, tie_weight, &groups).unwrap();
            assert_eq!(result.cov.dim(), (3, 3));
            assert_eq!(result.n_clusters, 6);
            assert_abs_diff_eq!(result.scores.sum(), 0.0, epsilon = 1e-9);

            for row in result.cov.rows() {
                assert_relative_eq!(row.sum(), 0.0, epsilon = 1e-12);
            }

            assert!(result.cov.diag().iter().all(|&variance| variance > 0.0));
        }

        let decided = array![X, X, X, Y, Y, X];
        let without_ties = covariance_of(&NEWMAN, &decided, 1.0, &groups).unwrap();
        let expected = covariance_of(&BRADLEY_TERRY, &decided, 0.5, &groups).unwrap();

        for (actual, expected) in without_ties.cov.iter().zip(&expected.cov) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_covariance_of_many_clusters() {
        use Winner::{Draw, X, Y};

        let once = [X, X, Y, Y, Draw, Y, X];
        let copies = 2 * CLUSTERS_AT_ONCE / once.len() + 1;
        let (xs, ys) = ([0, 1, 2, 0, 1, 2, 0], [1, 2, 0, 2, 0, 1, 1]);

        for (method, tie_weight) in [(BRADLEY_TERRY, 0.5), (NEWMAN, 1.0)] {
            let [single, many] = [1, copies].map(|times| {
                let comparisons = Comparisons {
                    xs: ArrayView1::from(&xs),
                    ys: ArrayView1::from(&ys),
                    winners: ArrayView1::from(&once),
                    total: 3,
                    win_weight: 1.0,
                    tie_weight,
                };
                let repeated = |values: &[usize]| values.repeat(times);
                let (xs, ys, winners) = (repeated(&xs), repeated(&ys), once.repeat(times));
                let groups: Vec<usize> = (0..xs.len()).rev().collect();
                covariance(
                    &method,
                    &Comparisons {
                        xs: ArrayView1::from(&xs),
                        ys: ArrayView1::from(&ys),
                        winners: ArrayView1::from(&winners),
                        ..comparisons
                    },
                    &Array1::ones(xs.len()).view(),
                    &ArrayView1::from(&groups),
                )
                .unwrap()
            });

            let shrunk = |n: usize| (n - 1) as f64;
            let expected = single.cov * shrunk(single.n_clusters) / shrunk(many.n_clusters);

            for (actual, expected) in many.cov.iter().zip(&expected) {
                assert_relative_eq!(actual, expected, max_relative = 1e-6);
            }
        }
    }

    #[test]
    fn test_covariance_errors() {
        use Winner::X;

        let winners = Array1::from_elem(6, X);
        assert_eq!(
            covariance_of(&BRADLEY_TERRY, &winners, 0.5, &[0; 6]).unwrap_err(),
            Error::Value("the comparisons must come from at least two clusters".to_owned())
        );
        assert_eq!(
            covariance_of(&BRADLEY_TERRY, &winners, 0.5, &[0, 1]).unwrap_err(),
            Error::LengthMismatch
        );
        assert_eq!(
            covariance_of(&Method::Counting, &winners, 0.5, &[0; 6]).unwrap_err(),
            Error::Value(
                "covariance needs bradley_terry or newman, not counting; use bootstrap".to_owned()
            )
        );
    }
}
