use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut1, Axis, s};

use crate::Winner;
use crate::checks::{FEW_CLUSTERS, check_elements, check_lengths};
use crate::clusters::{Entry, count_clusters, count_linking_clusters};
use crate::counting::win_rate;
use crate::error::Error;
use crate::leaderboard::ROUNDING;
use crate::linalg::{inverse, pagerank_shares};
use crate::method::{Comparisons, Fit, Method, PageRank};
use crate::warning::Warning;

/// The fit of a pairwise method with the covariance of its scores.
#[derive(Clone, Debug, PartialEq)]
pub struct Covariance {
    /// The fit on all the comparisons.
    pub fit: Fit,
    /// The scores of the present elements; for Bradley–Terry and Newman, their logarithms, which sum to zero.
    pub scores: Array1<f64>,
    /// The covariance of these scores, in the order of the present elements in the index.
    pub cov: Array2<f64>,
    /// The number of groups with comparisons of each present element.
    pub n_clusters: Vec<usize>,
}

/// The number of clusters whose contributions are held in memory at once.
const CLUSTERS_AT_ONCE: usize = 4096;

/// The largest entry of the inverse of a matrix with a diagonal of about one; its square times the machine
/// epsilon bounds the relative rounding error of the covariance, here by 2%.
const LARGEST_INVERSE: f64 = 1e7;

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
/// A comparison without points still counts in a sum, as the empty clusters in `svyrecvar` of the R package survey,
/// and in Elo, where it takes the expected score away.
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
    let summed = matches!(method, Method::Counting | Method::Elo(_));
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

/// The number of groups with comparisons of each of `n` elements.
fn n_groups(kept: &[Comparison], n: usize) -> Vec<usize> {
    let mut groups: Vec<(usize, usize)> = kept
        .iter()
        .flat_map(|&Comparison { x, y, group, .. }| [(x, group), (y, group)])
        .collect();
    groups.sort_unstable();
    groups.dedup();

    let mut counts = vec![0; n];

    for (element, _) in groups {
        counts[element] += 1;
    }

    counts
}

/// The number of groups with the comparisons of each element of the index that the method counts.
pub(crate) fn n_clusters(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
) -> Vec<usize> {
    let present = vec![true; comparisons.total];
    n_groups(
        &counted(method, comparisons, groups, &present).0,
        comparisons.total,
    )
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
    contribute: &impl Fn(usize, ArrayViewMut1<f64>),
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

/// The number of clusters of the comparisons of each of `n` elements, and the effective one, from the shares that they won.
fn own_clusters(kept: &[Comparison], n: usize) -> Vec<(usize, usize)> {
    let mut entries = vec![Vec::new(); n];

    for &Comparison {
        x,
        y,
        win,
        loss,
        weight,
        group,
        ..
    } in kept
    {
        let won = win_rate(win, loss).unwrap_or(0.5);
        for (element, share) in [(x, won), (y, 1.0 - won)] {
            entries[element].push(Entry {
                cluster: group,
                size: weight,
                amount: weight * share,
            });
        }
    }

    entries.into_iter().map(count_clusters).collect()
}

/// Warns when the comparisons of some elements have fewer than [`FEW_CLUSTERS`] effective groups.
///
/// The number comes from the shares that the elements won, not from a fit, so that it is the same for every method.
/// Groups that add the variances v to such a share are worth (Σv)² / Σv² equal ones (Carter et al., 2017), where
/// the comparisons of a group share one correlation (Imbens and Kolesár, 2016). MacKinnon et al. (2023, Section 7) find
/// this number a useful warning.
///
/// Without clusters, every comparison is its own group.
///
/// Carter, A.V., Schnepel, K.T., Steigerwald, D.G.: Asymptotic Behavior of a t-Test Robust to Cluster
/// Heterogeneity. The Review of Economics and Statistics 99(4), 698--709 (2017).
/// <https://doi.org/10.1162/REST_a_00639>
///
/// Imbens, G.W., Kolesár, M.: Robust Standard Errors in Small Samples: Some Practical Advice.
/// The Review of Economics and Statistics 98(4), 701--712 (2016). <https://doi.org/10.1162/REST_a_00552>
///
/// MacKinnon, J.G., Nielsen, M.Ø., Webb, M.D.: Cluster-Robust Inference: A Guide to Empirical Practice.
/// Journal of Econometrics 232(2), 272--299 (2023). <https://doi.org/10.1016/j.jeconom.2022.04.001>
///
/// # Errors
///
/// Returns an error if the inputs have mismatching lengths or an element is out of range.
#[expect(clippy::doc_markdown, reason = "MacKinnon is a name")]
pub fn few_clusters(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
    clustered: bool,
) -> Result<Option<Warning>, Error> {
    let Comparisons {
        xs,
        ys,
        winners,
        total,
        ..
    } = comparisons;
    let n_weights = comparisons.weights().len();
    check_lengths([xs.len(), ys.len(), winners.len(), n_weights, groups.len()])?;
    check_elements(xs, *total)?;
    check_elements(ys, *total)?;

    let (mut kept, _) = counted(method, comparisons, groups, &vec![true; comparisons.total]);
    kept.retain(|comparison| comparison.win + comparison.loss + comparison.tie > 0.0);
    let clusters = own_clusters(&kept, comparisons.total);
    let few: Vec<(usize, usize, usize)> = clusters
        .into_iter()
        .enumerate()
        .map(|(element, (n, effective))| (element, n, effective))
        .filter(|&(_, n, effective)| n > 0 && effective < FEW_CLUSTERS)
        .collect();
    let uneven = few.iter().any(|&(_, n, effective)| effective < n);

    Ok(few
        .iter()
        .map(|&(.., effective)| effective)
        .min()
        .map(|count| Warning::SmallSample {
            count,
            threshold: FEW_CLUSTERS,
            unit: match (clustered, uneven) {
                (true, true) => "effective clusters",
                (true, false) => "clusters",
                (false, true) => "effective comparisons",
                (false, false) => "comparisons",
            },
            elements: few.iter().map(|&(element, ..)| element).collect(),
        }))
}

/// Warns when a few groups decide the differences of elements that have enough groups themselves.
///
/// `few` is the warning of [`few_clusters`] about the same comparisons. It concerns the methods that place every element
/// relative to the others, also through those between them, so there is no warning for the others. The number is that of
/// Carter et al. (2017) for the difference of two least-squares scores, before any fit.
///
/// # Errors
///
/// Returns an error if the inputs have mismatching lengths or an element is out of range.
pub fn few_links(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
    few: Option<&Warning>,
    clustered: bool,
) -> Result<Option<Warning>, Error> {
    let Comparisons {
        xs,
        ys,
        winners,
        total,
        ..
    } = comparisons;
    let n_weights = comparisons.weights().len();
    check_lengths([xs.len(), ys.len(), winners.len(), n_weights, groups.len()])?;
    check_elements(xs, *total)?;
    check_elements(ys, *total)?;

    if !method.compares_ratios() {
        return Ok(None);
    }

    let (kept, _) = counted(method, comparisons, groups, &vec![true; *total]);
    let links: Vec<(usize, usize, usize)> = kept
        .iter()
        .map(|&Comparison { x, y, group, .. }| (x, y, group))
        .collect();
    let known: &[usize] = match few {
        Some(Warning::SmallSample { elements, .. }) => elements,
        _ => &[],
    };
    let effective = count_linking_clusters(&links, *total, FEW_CLUSTERS)?;
    let mut fewest = f64::INFINITY;
    let mut elements = Vec::new();

    for i in (0..*total).filter(|i| !known.contains(i)) {
        // The number is rounded down; 1e-6 is for rounding errors.
        let least = (0..*total)
            .filter(|j| !known.contains(j))
            .map(|j| effective[[i, j]])
            .fold(f64::INFINITY, f64::min)
            * (1.0 + 1e-6);

        if least < FEW_CLUSTERS as f64 {
            elements.push(i);
            fewest = fewest.min(least);
        }
    }

    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok((!elements.is_empty()).then_some(Warning::SmallSample {
        count: fewest as usize,
        threshold: FEW_CLUSTERS,
        unit: if clustered {
            "effective clusters behind some differences"
        } else {
            "effective comparisons behind some differences"
        },
        elements,
    }))
}

/// Whether the first-order effects of the comparisons describe how the scores vary: not for Elo, which depends on
/// their order, nor for the average win rate, where losing the last comparison of a pair is no small change.
const fn is_smooth(method: &Method) -> bool {
    !matches!(method, Method::AverageWinRate | Method::Elo(_))
}

/// Estimates the covariance of the scores of a method, as `evalica.covariance` in Python.
///
/// For Bradley–Terry and Newman, the scores are the logarithms, centred to sum to zero, and the covariance is
/// the sandwich H⁻¹JH⁻¹, where J sums the score contributions within each group, corrected by G/(G−1)
/// for G groups. The scores are defined up to a scale, so H is that of their differences.
/// With the smoothing of Bradley–Terry, H includes the curvature of the penalty.
/// For Newman, the model of Davidson (1970), <https://doi.org/10.1080/01621459.1970.10481082>, the covariance
/// includes the uncertainty of the tie parameter.
///
/// For counting, the eigenvector method and `PageRank`, the covariance is the infinitesimal
/// jackknife of Efron (1981), <https://doi.org/10.1093/biomet/68.3.589>, also known as the delta method:
/// the first-order effects of the comparisons on the scores are summed within each group, with the same correction.
/// It takes neither Elo, which depends on the order of the comparisons, nor the average win rate, where a pair with one
/// comparison would seem certain.
///
/// `groups` maps every comparison to its group.
///
/// # Errors
///
/// Returns an error if the method is Elo or the average win rate, the input or an option is invalid, the scores do not exist,
/// or the comparisons come from fewer than two groups.
pub fn covariance(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
) -> Result<Covariance, Error> {
    if !is_smooth(method) {
        return Err(Error::Value(format!(
            "covariance does not take {}; use bootstrap",
            method.name()
        )));
    }

    if groups.len() != comparisons.xs.len() {
        return Err(Error::LengthMismatch);
    }

    let fit = method.fit(comparisons)?;
    let (kept, n_clusters) = counted(method, comparisons, groups, &fit.present);

    if !fit.scores.is_empty() && n_clusters < 2 {
        return Err(Error::InsufficientData(
            "the comparisons must come from at least two clusters".into(),
        ));
    }

    let (scores, cov) = if method.compares_ratios() {
        let smoothing = match method {
            Method::BradleyTerry(options) => options.smoothing,
            _ => 0.0,
        };

        sandwich(&fit, &kept, n_clusters, smoothing)?
    } else {
        (
            fit.scores.clone(),
            linearized(method, &fit.scores, &kept, n_clusters)?,
        )
    };

    Ok(Covariance {
        n_clusters: n_groups(&kept, scores.len()),
        fit,
        scores,
        cov,
    })
}

/// The correction G/(G−1) of the clustered covariance for G clusters.
fn correction(n_clusters: usize) -> f64 {
    n_clusters as f64 / n_clusters.saturating_sub(1).max(1) as f64
}

/// Fills the diagonal of a weighted Laplacian, given its other entries, makes it a unit diagonal
/// after fixing one element, and returns the factors of the rows and columns.
fn rescaled(laplacian: &mut Array2<f64>) -> Result<Array1<f64>, Error> {
    let n = laplacian.nrows();
    let diagonal = -laplacian.sum_axis(Axis(1));

    if !diagonal.iter().all(|&value| value > 0.0) {
        return Err(Error::ScoreRange);
    }

    // Only the differences of the log-scores are identified, so that of the element with the most information is 0;
    // Higham (2002), Section 7.3, doi:10.1137/1.9780898718027: a unit diagonal makes the inverse accurate.
    let mut rescale = diagonal.mapv(|value| 1.0 / value.sqrt());

    if let Some(most) = (0..n).reduce(|best, i| {
        if diagonal[i] > diagonal[best] {
            i
        } else {
            best
        }
    }) {
        rescale[most] = 0.0;
    }

    for (mut row, &factor) in laplacian.rows_mut().into_iter().zip(&rescale) {
        row *= factor;
        row *= &rescale;
    }

    laplacian.diag_mut().fill(1.0);

    Ok(rescale)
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
    let mut tie_residuals = Vec::with_capacity(kept.len());
    let mut cross = Array1::<f64>::zeros(n);
    let mut tie_information = 0.0;

    for &Comparison {
        x,
        y,
        win,
        loss,
        tie,
        ..
    } in kept
    {
        let (win, loss, tie) = (win / scale, loss / scale, tie / scale);
        let total = win + loss + tie;

        // Davidson (1970): a tie has the odds 2v against the geometric mean of the scores; without ties,
        // this is the model of Bradley and Terry (1952).
        let difference = scores[x] - scores[y];
        let (x_share, y_share) = (expit(difference), expit(-difference));
        let tie_odds = if v > 0.0 {
            (2.0 * v).ln() - difference.abs() / 2.0 - (-difference.abs()).exp().ln_1p()
        } else {
            f64::NEG_INFINITY
        };
        let (tied, decided) = (expit(tie_odds), expit(-tie_odds));
        let lead = (x_share - y_share) / 2.0;
        let tie_curvature = total * tied * decided;

        residuals.push(
            win * (decided * y_share + tied / 2.0)
                - loss * (decided * x_share + tied / 2.0)
                - tie * decided * lead,
        );

        let curvature = total * decided * x_share * y_share + tie_curvature * lead.powi(2);
        information[[x, y]] -= curvature;
        information[[y, x]] -= curvature;

        cross[x] -= tie_curvature * lead;
        cross[y] += tie_curvature * lead;
        tie_information += tie_curvature;
        tie_residuals.push(tie * decided - (win + loss) * tied);
    }

    if smoothing > 0.0 {
        // The smoothing adds a diagonal; Boyd and Vandenberghe (2004), Appendix A.5.5: the Schur complement
        // eliminates the common scale of the scores.
        let mean = fit.scores.sum() / n as f64;
        let anchors = &fit.scores * (smoothing / scale) / mean;
        let slope = &anchors / anchors.sum();

        for (mut row, &anchor) in information.rows_mut().into_iter().zip(&anchors) {
            row.scaled_add(-anchor, &slope);
        }

        information.diag_mut().fill(0.0);
    }

    let rescale = rescaled(&mut information)?;

    // Boyd and Vandenberghe (2004), Appendix A.5.5: the Schur complement eliminates log v.
    cross *= &rescale;
    let slope = (tie_information > 0.0).then(|| &cross / tie_information);

    if let Some(slope) = &slope {
        for (mut row, &factor) in information.rows_mut().into_iter().zip(&cross) {
            row.scaled_add(-factor, slope);
        }
    }

    let mut bread = inverse(&information.view())?;

    if !bread.iter().all(|value| value.abs() < LARGEST_INVERSE) {
        return Err(Error::ScoreRange);
    }

    let contribute = |i: usize, mut row: ArrayViewMut1<f64>| {
        let Comparison { x, y, .. } = kept[i];
        row[x] += residuals[i] * rescale[x];
        row[y] -= residuals[i] * rescale[y];
    };
    let mut factors = Array1::<f64>::zeros(n_clusters);

    for (comparison, residual) in kept.iter().zip(&tie_residuals) {
        factors[comparison.group] += residual;
    }

    let shift = slope.as_ref().map(|slope| (&factors, slope));
    let meat = outer_products(kept, n_clusters, n, &contribute, shift) * correction(n_clusters);

    for (mut row, &factor) in bread.rows_mut().into_iter().zip(&rescale) {
        row *= factor;
    }

    if let Some(mean) = bread.mean_axis(Axis(0)) {
        bread -= &mean;
    }

    let cov = bread.dot(&meat).dot(&bread.t());
    let cov = (&cov + &cov.t()) / 2.0;

    Ok((scores, cov))
}

/// The covariance of the scores of the other methods: Efron (1981), the infinitesimal jackknife, with clusters as in `svyrecvar` of the R package survey, after Binder (1983), <https://doi.org/10.2307/1402588>.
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
        Method::PageRank(PageRank { damping, .. }) => {
            // Langville and Meyer (2004), Eq. (5.2), <https://doi.org/10.1080/15427951.2004.10129091>:
            // the scores solve (I - damping * P) scores = (1 - damping) / n, so their derivative
            // is damping * (I - damping * P)⁻¹ dP scores. The columns of dP sum to zero, so adding 1/n to every entry
            // does not change the solution, and it exists with damping = 1, too, as in Golub and Meyer (1986),
            // <https://doi.org/10.1137/0607031>, for an irreducible chain; one that splits has no unique scores.
            let totals = matrix.sum_axis(Axis(0));
            let shares = pagerank_shares(&matrix.view());
            let chain = Array2::eye(n) - &shares * damping + 1.0 / n as f64;
            let gains = inverse(&chain.t())
                .ok()
                .filter(|gains| gains.iter().all(|value| value.abs() < LARGEST_INVERSE))
                .ok_or_else(|| {
                    Error::Value(
                        "the comparisons do not determine the scores of pagerank with this damping; use a smaller one"
                            .to_owned(),
                    )
                })?
                * damping;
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

    let ones = Array1::ones(n_clusters);
    let mean = scores / n_clusters as f64;
    let shift = matches!(method, Method::Counting).then_some((&ones, &mean));
    let effects = outer_products(kept, n_clusters, n, &contribute, shift);
    let mut cov = effects * correction(n_clusters);

    for i in 0..n {
        if cov[[i, i]].sqrt() <= ROUNDING * scores[i].abs() {
            cov.row_mut(i).fill(0.0);
            cov.column_mut(i).fill(0.0);
        }
    }

    Ok((&cov + &cov.t()) / 2.0)
}

/// Checks that the variance of a sum of the points fits in floating-point numbers.
///
/// The variance of a difference of two sums is at most 8 times the square of the total.
fn check_squares(kept: &[Comparison]) -> Result<(), Error> {
    let points = || {
        kept.iter()
            .flat_map(Comparison::wins)
            .map(|(.., points)| points)
    };
    let (total, largest) = (points().sum::<f64>(), points().fold(0.0, f64::max));

    if (8.0 * total * total).is_finite() && largest * largest >= f64::MIN_POSITIVE {
        Ok(())
    } else {
        Err(Error::WeightRange)
    }
}

#[cfg(test)]
mod tests {
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use ndarray::ArrayView1;

    use super::{CLUSTERS_AT_ONCE, Comparison, Covariance, covariance, few_clusters, sandwich};
    use crate::Winner;
    use crate::error::Error;
    use crate::method::{BradleyTerry, Comparisons, Eigen, Elo, Fit, Method, Newman, PageRank};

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
            assert_eq!(result.n_clusters, [4, 4, 4]);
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

        for method in [BRADLEY_TERRY, NEWMAN, EIGEN, PAGERANK] {
            let [single, many] = [1, copies].map(|times| {
                let (xs, ys, winners) = (xs.repeat(times), ys.repeat(times), once.repeat(times));
                let groups: Vec<usize> = (0..xs.len()).rev().collect();
                covariance(&method, &Comparisons::new(&xs, &ys, &winners, 3), &groups).unwrap()
            });

            let shrunk = |n: usize| (n - 1) as f64;
            assert_eq!(single.n_clusters, [5, 5, 4]);
            let expected = single.cov * shrunk(once.len()) / shrunk(copies * once.len());

            for (actual, expected) in many.cov.iter().zip(&expected) {
                assert_relative_eq!(actual, expected, max_relative = 1e-6, epsilon = 1e-15);
            }
        }
    }

    #[test]
    fn test_covariance_of_pagerank_without_damping() {
        use Winner::{Draw, X};

        let undamped = |damping| {
            Method::PageRank(PageRank {
                damping,
                tolerance: 1e-15,
                limit: 1000,
            })
        };
        let comparisons = Comparisons::new(
            &[0, 0, 1, 1, 2, 0],
            &[1, 2, 2, 0, 0, 1],
            &[X, X, X, X, X, Draw],
            3,
        );
        let [close, exact] = [1.0 - 1e-9, 1.0].map(|damping| {
            covariance(&undamped(damping), &comparisons, &[0, 1, 2, 3, 4, 5]).unwrap()
        });

        for (&actual, &expected) in exact.cov.iter().zip(&close.cov) {
            assert_relative_eq!(actual, expected, max_relative = 1e-6);
        }

        let split = Comparisons::new(&[0, 1, 2, 3], &[1, 0, 3, 2], &[X; 4], 4);
        let error = covariance(&undamped(1.0), &split, &[0, 1, 2, 3]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("do not determine the scores of pagerank")
        );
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
    fn test_few_clusters() {
        let (xs, ys) = ([0, 1].repeat(45), [1, 0].repeat(45));
        let winners = [Winner::X, Winner::X, Winner::X, Winner::X, Winner::Draw].repeat(18);
        let comparisons = Comparisons::new(&xs, &ys, &winners, 3);
        let few = |comparisons: &Comparisons, groups: Vec<usize>, clustered| {
            few_clusters(&BRADLEY_TERRY, comparisons, &groups, clustered)
                .unwrap()
                .map(|warning| warning.to_string())
        };

        assert_eq!(
            few(&comparisons, (0..90).map(|i| i % 5).collect(), true).unwrap(),
            "only 5 clusters for [0, 1]; with fewer than 30, the intervals can be too narrow"
        );
        let uneven = few(&comparisons, (0..90).map(|i| i.max(45)).collect(), true).unwrap();
        assert!(uneven.contains("effective clusters for [0, 1]"));
        assert_eq!(few(&comparisons, (0..90).collect(), false), None);

        let few_votes = Comparisons::new(&xs[..20], &ys[..20], &winners[..20], 3);
        assert_eq!(
            few(&few_votes, (0..20).collect(), false).unwrap(),
            "only 20 comparisons for [0, 1]; with fewer than 30, the intervals can be too narrow"
        );
        assert_eq!(
            few_clusters(&BRADLEY_TERRY, &few_votes, &[0], true),
            Err(Error::LengthMismatch)
        );
    }

    #[test]
    fn test_covariance_with_tiny_weights() {
        let winners = [Winner::X; 7];
        let variances = |tiny: f64| {
            let weights = [1.0, 1.0, 1.0, 1.0, tiny, tiny, tiny];
            let comparisons = Comparisons {
                weights: Some(ArrayView1::from(&weights)),
                ..Comparisons::new(&[0, 1, 2, 0, 0, 3, 3], &[1, 2, 0, 1, 3, 0, 1], &winners, 4)
            };
            let groups = [0, 1, 2, 3, 4, 5, 6];
            let result = covariance(&BRADLEY_TERRY, &comparisons, &groups).unwrap();
            result.cov.into_diag()
        };

        for (&tiny, &small) in variances(1e-100).iter().zip(&variances(1e-14)) {
            assert_relative_eq!(tiny, small, max_relative = 1e-9);
        }
    }

    #[test]
    fn test_covariance_needs_information() {
        for scores in [
            [1.0, 1.0, 1e10, 1e10],
            [1.0, 1.0, 1e200, 1e200],
            [1e-200, 1e200, 1e200, 1e200],
        ] {
            let kept: Vec<Comparison> = [(0, 1), (2, 3), (1, 2), (3, 0)]
                .into_iter()
                .enumerate()
                .map(|(group, (x, y))| Comparison {
                    x,
                    y,
                    win: 1.0,
                    loss: 1.0,
                    tie: 0.0,
                    weight: 1.0,
                    group,
                })
                .collect();
            let fit = Fit {
                scores: scores.into_iter().collect(),
                present: vec![true; 4],
                convergence: None,
                v: None,
            };

            assert_eq!(
                sandwich(&fit, &kept, 4, 0.0).unwrap_err(),
                Error::ScoreRange
            );
        }
    }

    #[test]
    fn test_covariance_errors() {
        use Winner::X;

        let winners = [X; 6];
        assert_eq!(
            covariance_of(&BRADLEY_TERRY, &winners, &[0; 6]).unwrap_err(),
            Error::InsufficientData("the comparisons must come from at least two clusters".into())
        );
        assert_eq!(
            covariance_of(&BRADLEY_TERRY, &winners, &[0, 1]).unwrap_err(),
            Error::LengthMismatch
        );

        for method in [Elo::default().into(), Method::AverageWinRate] {
            assert_eq!(
                covariance_of(&method, &winners, &[0; 6]).unwrap_err(),
                Error::Value(format!(
                    "covariance does not take {}; use bootstrap",
                    method.name()
                ))
            );
        }
    }
}
