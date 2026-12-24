use std::collections::HashMap;

use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut1, Axis, s};

use crate::Winner;
use crate::checks::FEW_COMPARISONS;
use crate::counting::win_rate;
use crate::error::Error;
use crate::leaderboard::ROUNDING;
use crate::linalg::{inverse, pagerank_shares};
use crate::method::{Comparisons, Fit, Method, PageRank};

/// The fit of a pairwise method with the covariance of its scores.
#[derive(Clone, Debug, PartialEq)]
pub struct Covariance {
    /// The fit on all the comparisons.
    pub fit: Fit,
    /// The scores of the present elements; for Bradley–Terry and Newman, their logarithms, which sum to zero.
    pub scores: Array1<f64>,
    /// The covariance of these scores, in the order of the present elements in the index.
    pub cov: Array2<f64>,
    /// The number of groups that have comparisons.
    pub n_clusters: usize,
    /// The effective number of groups of every present element, for [`crate::leaderboard::rank_covariance`];
    /// see [`effective_clusters`].
    pub effective_clusters: Vec<usize>,
}

/// The number of clusters whose contributions are held in memory at once.
const CLUSTERS_AT_ONCE: usize = 4096;

/// One comparison between two different elements.
struct Comparison {
    x: usize,
    y: usize,
    win: f64,
    loss: f64,
    tie: f64,
    weight: f64,
    group: usize,
}

impl Comparison {
    /// The winner, the loser and the points of the comparison; a tie is a win for each side.
    fn wins(&self) -> impl Iterator<Item = (usize, usize, f64)> + use<> {
        [(self.x, self.y, self.win), (self.y, self.x, self.loss)]
            .into_iter()
            .filter(|&(_, _, points)| points > 0.0)
    }
}

fn expit(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// The comparisons that the method counts, with the groups coded from 0.
///
/// A comparison without points still counts in a sum, as the empty clusters in `svyrecvar` of the R package survey.
fn counted(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
    present: &[bool],
) -> (Vec<Comparison>, usize) {
    let weights = comparisons.weights();
    let tie_weight = comparisons
        .tie_weight
        .unwrap_or_else(|| method.tie_weight());
    let mut position = vec![usize::MAX; comparisons.total];

    for (label, element) in (0..comparisons.total).filter(|&i| present[i]).enumerate() {
        position[element] = label;
    }

    let halved = !matches!(method, Method::Newman(_));
    let summed = matches!(method, Method::Counting);
    let mut kept = Vec::new();

    for i in 0..comparisons.xs.len() {
        let (x, y) = (comparisons.xs[i], comparisons.ys[i]);
        let won = weights[i] * comparisons.win_weight;
        let tied = weights[i] * tie_weight;
        let (win, loss, tie) = match comparisons.winners[i] {
            Winner::Draw if halved => (tied, tied, 0.0),
            Winner::Draw => (0.0, 0.0, tied),
            Winner::X => (won, 0.0, 0.0),
            Winner::Y => (0.0, won, 0.0),
        };

        if x != y && (win + loss + tie > 0.0 || (summed && weights[i] > 0.0)) {
            kept.push(Comparison {
                x: position[x],
                y: position[y],
                win,
                loss,
                tie,
                weight: weights[i],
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

/// The sum over the clusters of the outer products of their contributions, of `n` elements each.
///
/// `contribute` adds a comparison to the contributions of its cluster. From these contributions, `shift` subtracts
/// a multiple of one vector, with one factor per cluster.
fn outer_products(
    kept: &[Comparison],
    n_clusters: usize,
    n: usize,
    contribute: impl Fn(usize, ArrayViewMut1<f64>),
    shift: Option<(&Array1<f64>, &Array1<f64>)>,
) -> Array2<f64> {
    let mut order: Vec<usize> = (0..kept.len()).collect();
    order.sort_by_key(|&i| kept[i].group);

    let mut product = Array2::zeros((n, n));
    let mut comparisons = order.into_iter().peekable();

    for start in (0..n_clusters).step_by(CLUSTERS_AT_ONCE) {
        let end = n_clusters.min(start + CLUSTERS_AT_ONCE);
        let mut contributions = Array2::<f64>::zeros((end - start, n));

        while let Some(i) = comparisons.next_if(|&i| kept[i].group < end) {
            contribute(i, contributions.row_mut(kept[i].group - start));
        }

        if let Some((factors, vector)) = shift {
            let factors = factors.slice(s![start..end]);

            for (mut row, &factor) in contributions.rows_mut().into_iter().zip(factors) {
                row.scaled_add(-factor, vector);
            }

            product += &contributions.t().dot(&contributions);
        } else {
            add_sparse_product(&mut product, &contributions.view());
        }
    }

    product
}

/// The harmonic mean of the numbers of comparisons of every element with each of its opponents,
/// infinite for an element without opponents.
///
/// The variance of an average win rate grows with the mean of 1/n over the opponents, so it can be too small
/// when this number is below [`FEW_COMPARISONS`].
#[must_use]
pub fn comparisons_per_opponent(method: &Method, comparisons: &Comparisons) -> Vec<f64> {
    let groups = vec![0; comparisons.xs.len()];
    let present = vec![true; comparisons.total];
    let mut counts = HashMap::new();

    for Comparison { x, y, .. } in counted(method, comparisons, &groups, &present).0 {
        *counts.entry([x.min(y), x.max(y)]).or_insert(0_usize) += 1;
    }

    // The common factor keeps the sums exact when every pair has this number of comparisons.
    let few = FEW_COMPARISONS as f64;
    let (mut opponents, mut sums) = (vec![0.0; comparisons.total], vec![0.0; comparisons.total]);

    for (&pair, &count) in &counts {
        for element in pair {
            opponents[element] += 1.0;
            sums[element] += few / count as f64;
        }
    }

    opponents
        .iter()
        .zip(&sums)
        .map(|(&count, &sum)| {
            if sum > 0.0 {
                few * count / sum
            } else {
                f64::INFINITY
            }
        })
        .collect()
}

/// The number of equal clusters worth as much as those of the comparisons of every element, but at least 2.
///
/// A few large clusters decide the variance alone, so the t-tests with one degree of freedom less than all
/// the clusters claim too much. With a common correlation inside the clusters, clusters of n comparisons each,
/// counted by their weights, are worth (Σn)² / Σn² equal ones.
///
/// Carter, A.V., Schnepel, K.T., Steigerwald, D.G.: Asymptotic Behavior of a t-Test Robust to Cluster
/// Heterogeneity. The Review of Economics and Statistics 99(4), 698--709 (2017).
/// <https://doi.org/10.1162/REST_a_00639>
///
/// `groups` maps every comparison to its group.
///
/// # Errors
///
/// Returns an error if the numbers of comparisons and groups differ.
pub fn effective_clusters(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
) -> Result<Vec<usize>, Error> {
    if groups.len() != comparisons.xs.len() {
        return Err(Error::LengthMismatch);
    }

    let present = vec![true; comparisons.total];
    let (kept, _) = counted(method, comparisons, groups, &present);
    Ok(effective(&kept, comparisons.total))
}

/// The effective number of clusters of `n` elements from the comparisons that the method counts.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn effective(kept: &[Comparison], n: usize) -> Vec<usize> {
    let mut largest = vec![0.0_f64; n];

    for &Comparison { x, y, weight, .. } in kept {
        largest[x] = largest[x].max(weight);
        largest[y] = largest[y].max(weight);
    }

    let mut order: Vec<&Comparison> = kept.iter().collect();
    order.sort_by_key(|comparison| comparison.group);

    let (mut totals, mut squares) = (vec![0.0; n], vec![0.0; n]);
    let mut sums = vec![0.0; n];

    for cluster in order.chunk_by(|a, b| a.group == b.group) {
        for &&Comparison { x, y, weight, .. } in cluster {
            // A common factor of the weights of an element changes nothing but keeps their squares in range.
            sums[x] += weight / largest[x];
            sums[y] += weight / largest[y];
        }

        for element in cluster
            .iter()
            .flat_map(|comparison| [comparison.x, comparison.y])
        {
            let sum = std::mem::take(&mut sums[element]);
            totals[element] += sum;
            squares[element] += sum * sum;
        }
    }

    totals
        .iter()
        .zip(&squares)
        .map(|(total, square)| {
            // Rounded down, but not for a rounding error.
            let effective = if *square > 0.0 {
                total * total / square
            } else {
                0.0
            };
            ((effective * (1.0 + 1e-9)) as usize).max(2)
        })
        .collect()
}

/// Estimates the covariance of the scores of a method, as `evalica.covariance` in Python.
///
/// For Bradley–Terry and Newman, the scores are the logarithms, centred to sum to zero, and the covariance is
/// the sandwich H⁻¹JH⁻¹, where J sums the score contributions within each group, corrected by G/(G−1)
/// for G groups. Without smoothing, H is singular, as the scores are defined up to a scale, so its inverse is
/// the Moore–Penrose one. With the smoothing of Bradley–Terry, H includes the curvature of the penalty.
/// For Newman, the model of Davidson (1970), <https://doi.org/10.1080/01621459.1970.10481082>, the covariance
/// includes the uncertainty of the tie parameter. The Moore–Penrose inverse follows Gutman and Xiao (2004),
/// <https://doi.org/10.2298/BMAT0429015G>.
///
/// For counting, the average win rate, the eigenvector method and `PageRank`, the covariance is the infinitesimal
/// jackknife of Efron (1981), <https://doi.org/10.1093/biomet/68.3.589>, also known as the delta method:
/// the first-order effects of the comparisons on the scores are summed within each group, with the same correction.
///
/// `groups` maps every comparison to its group.
///
/// # Errors
///
/// Returns an error if the method is Elo, the input or an option is invalid, the scores do not exist,
/// or the comparisons come from fewer than two groups.
pub fn covariance(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
) -> Result<Covariance, Error> {
    if matches!(method, Method::Elo(_)) {
        return Err(Error::Value(format!(
            "covariance has no closed form for {}; use bootstrap",
            method.name()
        )));
    }

    if groups.len() != comparisons.xs.len() {
        return Err(Error::LengthMismatch);
    }

    let fit = method.fit(comparisons)?;
    let (kept, n_clusters) = counted(method, comparisons, groups, &fit.present);

    if !fit.scores.is_empty() && n_clusters < 2 {
        return Err(Error::Value(
            "the comparisons must come from at least two clusters".to_owned(),
        ));
    }

    let (scores, cov) = if method.compares_ratios() {
        let smoothing = match method {
            Method::BradleyTerry(options) => options.smoothing,
            _ => 0.0,
        };

        sandwich(&fit, &kept, n_clusters, smoothing)?
    } else {
        let cov = linearized(method, &fit.scores, &kept, n_clusters)?;
        (fit.scores.clone(), cov)
    };

    let effective_clusters = effective(&kept, scores.len());

    Ok(Covariance {
        fit,
        scores,
        cov,
        n_clusters,
        effective_clusters,
    })
}

/// The correction G/(G−1) of the clustered covariance for G clusters.
fn correction(n_clusters: usize) -> f64 {
    n_clusters as f64 / n_clusters.saturating_sub(1).max(1) as f64
}

/// The log-scores of Bradley–Terry or Newman with their sandwich covariance.
fn sandwich(
    fit: &Fit,
    kept: &[Comparison],
    n_clusters: usize,
    smoothing: f64,
) -> Result<(Array1<f64>, Array2<f64>), Error> {
    let scores = fit.scores.mapv(f64::ln);
    let n = scores.len();
    let v = fit.v.unwrap_or(0.0);

    let scale = kept
        .iter()
        .map(|comparison| comparison.win + comparison.loss + comparison.tie)
        .fold(0.0, f64::max);
    let scale = if scale > 0.0 { scale } else { 1.0 };

    let mut information = Array2::<f64>::zeros((n, n));
    let mut residuals = Vec::with_capacity(kept.len());
    let mut tie_residuals = Array1::<f64>::zeros(n_clusters);
    let mut cross = Array1::<f64>::zeros(n);
    let mut tie_information = 0.0;

    for &Comparison {
        x,
        y,
        win,
        loss,
        tie,
        group,
        ..
    } in kept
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

        residuals.push(residual);
        tie_residuals[group] += tie - total * tie_share;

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

    let contribute = |i: usize, mut row: ArrayViewMut1<f64>| {
        row[kept[i].x] += residuals[i];
        row[kept[i].y] -= residuals[i];
    };
    let shift = slope.as_ref().map(|slope| (&tie_residuals, slope));
    let meat = outer_products(kept, n_clusters, n, contribute, shift) * correction(n_clusters);
    let centre = Array2::<f64>::eye(n) - 1.0 / n.max(1) as f64;
    let cov = centre.dot(&bread).dot(&meat).dot(&bread).dot(&centre);
    let cov = (&cov + &cov.t()) / 2.0;

    Ok((scores, cov))
}

/// The covariance of the scores of the other methods: Efron (1981), the infinitesimal jackknife,
/// with clusters as in `svyrecvar` of the R package survey, after Binder (1983), <https://doi.org/10.2307/1402588>.
///
/// The effect of a comparison is its weight times the derivative of the scores with respect to this weight.
fn linearized(
    method: &Method,
    scores: &Array1<f64>,
    kept: &[Comparison],
    n_clusters: usize,
) -> Result<Array2<f64>, Error> {
    let n = scores.len();

    if n == 0 {
        return Ok(Array2::zeros((0, 0)));
    }

    if matches!(method, Method::Counting) {
        check_squares(kept)?;
    }

    let mut matrix = Array2::<f64>::zeros((n, n));

    for (winner, loser, points) in kept.iter().flat_map(Comparison::wins) {
        matrix[[winner, loser]] += points;
    }

    let contribute: Box<dyn Fn(usize, ArrayViewMut1<f64>)> = match *method {
        Method::AverageWinRate => {
            let rate = |(i, j)| win_rate(matrix[[i, j]], matrix[[j, i]]).unwrap_or(0.0);
            let rates = Array2::from_shape_fn((n, n), rate);
            let opponents = (&rates + &rates.t()).map_axis(Axis(1), |row| {
                row.iter().filter(|&&share| share > 0.0).count() as f64
            });

            // The derivative of the win rate W / (W + L) with respect to W is L / (W + L)².
            Box::new(move |i, mut row| {
                for (winner, loser, points) in kept[i].wins() {
                    let share = points / matrix[[winner, loser]];
                    let effect = share * rates[[winner, loser]] * rates[[loser, winner]];
                    row[winner] += effect / opponents[winner];
                    row[loser] -= effect / opponents[loser];
                }
            })
        }
        Method::PageRank(PageRank { damping, .. }) => {
            // Langville and Meyer (2004), Eq. (5.2), <https://doi.org/10.1080/15427951.2004.10129091>:
            // the scores solve (I - damping * P) scores = (1 - damping) / n, so their derivative
            // is damping * (I - damping * P)⁻¹ dP scores.
            let totals = matrix.sum_axis(Axis(0));
            let shares = pagerank_shares(&matrix.view());
            let gains = inverse(&(Array2::eye(n) - &shares * damping).t())? * damping;
            let losses = shares.t().dot(&gains);

            Box::new(move |i, mut row| {
                for (winner, loser, points) in kept[i].wins() {
                    let effect = points / totals[loser] * scores[loser];
                    row.scaled_add(effect, &gains.row(winner));
                    row.scaled_add(-effect, &losses.row(loser));
                }
            })
        }
        Method::Eigen(_) => {
            // Fercoq (2014), Proposition 6, <https://doi.org/10.1016/j.apnum.2012.12.006>, after Nelson (1976):
            // the bordered matrix is invertible because the leading eigenvalue is simple,
            // and the scores keep the norm of 1.
            let scale = matrix.iter().copied().fold(0.0, f64::max);
            matrix /= scale;
            let eigenvalue = scores.dot(&matrix.dot(scores));
            let mut bordered = Array2::<f64>::zeros((n + 1, n + 1));
            let shifted = Array2::eye(n) * eigenvalue - matrix.t();
            bordered.slice_mut(s![..n, ..n]).assign(&shifted);
            bordered.slice_mut(s![..n, n]).assign(scores);
            bordered.slice_mut(s![n, ..n]).assign(scores);
            let gains = inverse(&bordered.view())?.slice_move(s![..n, ..n]);

            Box::new(move |i, mut row| {
                for (winner, loser, points) in kept[i].wins() {
                    row.scaled_add(points / scale * scores[loser], &gains.row(winner));
                }
            })
        }
        _ => Box::new(|i, mut row| {
            for (winner, _, points) in kept[i].wins() {
                row[winner] += points;
            }
        }),
    };

    // The effects on a sum add up to the sum itself; those on the other scores add up to zero.
    let ones = Array1::ones(n_clusters);
    let mean = match method {
        Method::Counting => scores / n_clusters as f64,
        _ => Array1::zeros(n),
    };
    let shift = Some((&ones, &mean));
    let mut cov = outer_products(kept, n_clusters, n, contribute, shift) * correction(n_clusters);

    for i in 0..n {
        if cov[[i, i]].sqrt() <= ROUNDING * scores[i].abs() {
            cov.row_mut(i).fill(0.0);
            cov.column_mut(i).fill(0.0);
        }
    }

    Ok((&cov + &cov.t()) / 2.0)
}

/// Checks that the variance of a sum of the points fits in floating-point numbers.
fn check_squares(kept: &[Comparison]) -> Result<(), Error> {
    let points = || {
        kept.iter()
            .flat_map(Comparison::wins)
            .map(|(.., points)| points)
    };
    let (total, largest) = (points().sum::<f64>(), points().fold(0.0, f64::max));

    // The variance of a difference of two sums is at most 8 times the square of the total.
    if (8.0 * total * total).is_finite() && largest * largest >= f64::MIN_POSITIVE {
        Ok(())
    } else {
        Err(Error::WeightRange)
    }
}

#[cfg(test)]
mod tests {
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    use super::{
        CLUSTERS_AT_ONCE, Covariance, comparisons_per_opponent, covariance, effective_clusters,
    };
    use crate::Winner;
    use crate::error::Error;
    use crate::method::{BradleyTerry, Comparisons, Eigen, Elo, Method, Newman, PageRank};

    const BRADLEY_TERRY: Method = Method::BradleyTerry(BradleyTerry {
        tolerance: 1e-12,
        limit: 1000,
        smoothing: 0.0,
    });
    const NEWMAN: Method = Method::Newman(Newman {
        v_init: 0.5,
        tolerance: 1e-12,
        limit: 1000,
    });

    const EIGEN: Method = Method::Eigen(Eigen {
        tolerance: 1e-12,
        limit: 1000,
    });
    const PAGERANK: Method = Method::PageRank(PageRank {
        damping: 0.85,
        tolerance: 1e-12,
        limit: 1000,
    });

    fn covariance_of(
        method: &Method,
        winners: &[Winner],
        groups: &[usize],
    ) -> Result<Covariance, Error> {
        let comparisons = Comparisons::new(&[0, 1, 2, 0, 1, 2], &[1, 2, 0, 1, 2, 0], winners, 3);
        covariance(method, &comparisons, groups)
    }

    #[test]
    fn test_covariance() {
        use Winner::{Draw, X, Y};

        let winners = [X, X, X, Y, Draw, X];
        let groups = [0, 1, 2, 3, 4, 5];

        for method in [BRADLEY_TERRY, NEWMAN] {
            let result = covariance_of(&method, &winners, &groups).unwrap();
            assert_eq!(result.cov.dim(), (3, 3));
            assert_eq!(result.n_clusters, 6);
            assert_abs_diff_eq!(result.scores.sum(), 0.0, epsilon = 1e-9);

            for row in result.cov.rows() {
                assert_relative_eq!(row.sum(), 0.0, epsilon = 1e-12);
            }

            assert!(result.cov.diag().iter().all(|&variance| variance > 0.0));
        }

        let decided = [X, X, X, Y, Y, X];
        let without_ties = covariance_of(&NEWMAN, &decided, &groups).unwrap();
        let expected = covariance_of(&BRADLEY_TERRY, &decided, &groups).unwrap();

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

        for method in [
            BRADLEY_TERRY,
            NEWMAN,
            Method::AverageWinRate,
            EIGEN,
            PAGERANK,
        ] {
            let [single, many] = [1, copies].map(|times| {
                let (xs, ys, winners) = (xs.repeat(times), ys.repeat(times), once.repeat(times));
                let groups: Vec<usize> = (0..xs.len()).rev().collect();
                covariance(&method, &Comparisons::new(&xs, &ys, &winners, 3), &groups).unwrap()
            });

            let shrunk = |n: usize| (n - 1) as f64;
            let expected = single.cov * shrunk(single.n_clusters) / shrunk(many.n_clusters);

            for (actual, expected) in many.cov.iter().zip(&expected) {
                assert_relative_eq!(actual, expected, max_relative = 1e-6, epsilon = 1e-15);
            }
        }
    }

    #[test]
    fn test_covariance_of_counting() {
        use Winner::{Draw, X, Y};

        // The variance of the sum of three clusters is three times the variance of their points.
        let winners = [X, X, Y, X, Draw, Y];
        let comparisons = Comparisons::new(&[0, 1, 0, 0, 0, 1], &[1, 2, 2, 1, 1, 0], &winners, 3);
        let result = covariance(&Method::Counting, &comparisons, &[0, 0, 2, 1, 1, 2]);
        let points = [[1.0, 1.0, 0.0], [1.5, 0.5, 0.0], [1.0, 0.0, 1.0]];
        let mean = [3.5 / 3.0, 0.5, 1.0 / 3.0];
        let result = result.unwrap();

        assert_eq!(result.scores, result.fit.scores);

        for ((i, j), &actual) in result.cov.indexed_iter() {
            let products = points
                .iter()
                .map(|row| (row[i] - mean[i]) * (row[j] - mean[j]));
            assert_abs_diff_eq!(actual, products.sum::<f64>() * 1.5, epsilon = 1e-12);
        }

        for weight in [1e200, 1e-200] {
            let weights = [weight; 6];
            let comparisons = Comparisons {
                weights: Some((&weights).into()),
                ..comparisons
            };
            let error = covariance(&Method::Counting, &comparisons, &[0, 1, 2, 3, 4, 5]);
            assert_eq!(error.unwrap_err(), Error::WeightRange);
        }
    }

    #[test]
    fn test_comparisons_per_opponent() {
        let (xs, ys) = ([0, 1, 1, 2, 2], [1, 0, 2, 1, 2]);
        let averages = |n: usize| {
            let comparisons = Comparisons::new(&xs[..n], &ys[..n], &[Winner::X; 5][..n], 4);
            comparisons_per_opponent(&Method::AverageWinRate, &comparisons)
        };

        assert_eq!(averages(5), [2.0, 2.0, 2.0, f64::INFINITY]);
        assert_relative_eq!(averages(3)[1], 4.0 / 3.0);
    }

    #[test]
    fn test_effective_clusters() {
        use Winner::{X, Y};

        let xs = [0; 12];
        let ys = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2];
        let winners = [X, Y].repeat(6);
        let groups = [0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3, 3];
        let comparisons = Comparisons::new(&xs, &ys, &winners, 4);
        let effective = |comparisons: &Comparisons, groups: &[usize]| {
            effective_clusters(&BRADLEY_TERRY, comparisons, groups).unwrap()
        };

        // evalica.covariance(...).effective_clusters; an element without comparisons has the smallest number too.
        assert_eq!(effective(&comparisons, &groups), [2, 2, 2, 2]);

        let alone: Vec<usize> = (0..12).collect();
        assert_eq!(effective(&comparisons, &alone), [12, 6, 6, 2]);

        for factor in [1.0, 1e-300, 1e300] {
            let weights = [4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
            let weights = weights.map(|weight| weight * factor);
            let weighted = Comparisons {
                weights: Some((&weights).into()),
                ..comparisons
            };
            assert_eq!(effective(&weighted, &alone), [4, 4, 6, 2]);
        }

        let result = covariance(&BRADLEY_TERRY, &comparisons, &alone).unwrap();
        assert_eq!(result.effective_clusters, [12, 6, 6]);
        assert_eq!(
            effective_clusters(&BRADLEY_TERRY, &comparisons, &[0]).unwrap_err(),
            Error::LengthMismatch
        );
    }

    #[test]
    fn test_covariance_errors() {
        use Winner::X;

        let winners = [X; 6];
        assert_eq!(
            covariance_of(&BRADLEY_TERRY, &winners, &[0; 6]).unwrap_err(),
            Error::Value("the comparisons must come from at least two clusters".to_owned())
        );
        assert_eq!(
            covariance_of(&BRADLEY_TERRY, &winners, &[0, 1]).unwrap_err(),
            Error::LengthMismatch
        );
        assert_eq!(
            covariance_of(&Elo::default().into(), &winners, &[0; 6]).unwrap_err(),
            Error::Value("covariance has no closed form for elo; use bootstrap".to_owned())
        );
    }
}
