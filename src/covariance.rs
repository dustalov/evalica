use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut1, Axis, s};

use crate::Winner;
use crate::checks::{FEW_CLUSTERS, check_elements, check_lengths};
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
    /// The number of groups that have comparisons.
    pub n_clusters: usize,
    /// The number of equal groups worth as much as those that decide the difference of two scores, at least 2;
    /// on the diagonal, one score. It is the `n_clusters` of [`crate::leaderboard::rank_covariance`].
    ///
    /// A few large groups, or the few that link two parts of the comparisons, decide the variance of a difference
    /// alone, so t-tests with one degree of freedom less than all the groups claim too much. Groups that add
    /// the variances v to the difference are worth (Σv)² / Σv² equal ones (Carter et al., 2017), where the comparisons
    /// of a group share one correlation, estimated from their effects on the difference (Imbens and Kolesár, 2016).
    /// MacKinnon and Webb (2017) test this choice, and find it more often accurate than counting all the groups.
    ///
    /// Carter, A.V., Schnepel, K.T., Steigerwald, D.G.: Asymptotic Behavior of a t-Test Robust to Cluster
    /// Heterogeneity. The Review of Economics and Statistics 99(4), 698--709 (2017).
    /// <https://doi.org/10.1162/REST_a_00639>
    ///
    /// Imbens, G.W., Kolesár, M.: Robust Standard Errors in Small Samples: Some Practical Advice.
    /// The Review of Economics and Statistics 98(4), 701--712 (2016). <https://doi.org/10.1162/REST_a_00552>
    ///
    /// MacKinnon, J.G., Webb, M.D.: Wild Bootstrap Inference for Wildly Different Cluster Sizes.
    /// Journal of Applied Econometrics 32(2), 233--254 (2017). <https://doi.org/10.1002/jae.2508>
    #[expect(clippy::doc_markdown, reason = "MacKinnon is a name")]
    pub effective_clusters: Array2<usize>,
}

/// The number of clusters whose contributions are held in memory at once.
const CLUSTERS_AT_ONCE: usize = 4096;

/// The largest entry of the inverse of an information matrix with a unit diagonal; its square times the machine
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

    /// The elements and the outcome: comparisons with the same ones have effects proportional to their weights.
    fn kind(&self) -> (usize, usize, bool, bool, bool) {
        let Self { win, loss, tie, .. } = *self;
        (self.x, self.y, win > 0.0, loss > 0.0, tie > 0.0)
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

/// The effective number of groups of every difference of two scores of a method, for the `n_clusters`
/// of [`crate::leaderboard::rank_draws`], in the order of the present elements in the index.
///
/// It is that of [`Covariance`]. For Elo, which has no closed form, it is the smaller number of the two elements,
/// from the shares that each won; where the covariance has none with these weights, it is 2.
///
/// `groups` maps every comparison to its group.
///
/// # Errors
///
/// Returns an error if the numbers of comparisons and groups differ or the method cannot be fitted.
pub fn effective_clusters(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
) -> Result<Array2<usize>, Error> {
    if groups.len() != comparisons.xs.len() {
        return Err(Error::LengthMismatch);
    }

    let present = method.fit(comparisons)?.present;
    let (kept, n_clusters) = counted(method, comparisons, groups, &present);
    let n = present.iter().filter(|&&present| present).count();

    if matches!(method, Method::Elo(_)) {
        let own: Vec<usize> = own_clusters(&kept, n)
            .into_iter()
            .map(|(_, effective)| effective)
            .collect();
        return Ok(Array2::from_shape_fn((n, n), |(i, j)| own[i].min(own[j])));
    }

    if n_clusters < 2 {
        return Ok(Array2::from_elem((n, n), 2));
    }

    match covariance(method, comparisons, groups) {
        Ok(result) => Ok(result.effective_clusters),
        Err(Error::ScoreRange | Error::WeightRange) => Ok(Array2::from_elem((n, n), 2)),
        Err(error) => Err(error),
    }
}

/// Sums over the clusters of the variance that a cluster would add to a score or a difference if its comparisons
/// were independent, if they were perfectly correlated, and as observed.
#[derive(Clone, Copy, Default)]
pub(crate) struct Variance {
    apart: f64,
    together: f64,
    observed: f64,
    /// The sum of the squares of the first.
    apart_apart: f64,
    /// The sum of the products of the first two.
    apart_together: f64,
    /// The sum of the squares of the second.
    together_together: f64,
}

impl Variance {
    /// Adds a cluster.
    pub(crate) fn add(&mut self, apart: f64, together: f64, observed: f64) {
        self.apart += apart;
        self.together += together;
        self.observed += observed;
        self.apart_apart += apart * apart;
        self.apart_together += apart * together;
        self.together_together += together * together;
    }

    /// Adds clusters with one effect, whose sums of such variances and of their squares are in `sums`.
    fn add_scaled(&mut self, effect: f64, sums: &Self) {
        let square = effect * effect;
        let fourth = square * square;
        self.apart += square * sums.apart;
        self.together += square * sums.together;
        self.observed += square * sums.observed;
        self.apart_apart += fourth * sums.apart_apart;
        self.apart_together += fourth * sums.apart_together;
        self.together_together += fourth * sums.together_together;
    }

    /// The number of equal clusters worth as much as these, rounded down, but at least 2.
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub(crate) fn effective_number(&self) -> usize {
        // Imbens and Kolesár (2016), <https://doi.org/10.1162/REST_a_00552>, Section 4: the entries of a cluster
        // share one correlation, estimated from the products of their residuals.
        let excess = self.together - self.apart;
        let correlation = if excess > 0.0 {
            ((self.observed - self.apart) / excess).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let total = self.apart + correlation * excess;
        let squares = (1.0 - correlation).powi(2) * self.apart_apart
            + 2.0 * correlation * (1.0 - correlation) * self.apart_together
            + correlation.powi(2) * self.together_together;

        // Carter, Schnepel, and Steigerwald (2017), <https://doi.org/10.1162/REST_a_00639>: clusters that add
        // the variances v are worth (Σv)² / Σv² equal ones; 1e-6 is for rounding errors.
        if squares > 0.0 {
            ((total * total / squares * (1.0 + 1e-6)) as usize).max(2)
        } else {
            2
        }
    }
}

/// The number of clusters of the comparisons of each of `n` elements, and the effective one, from the shares that they won.
fn own_clusters(kept: &[Comparison], n: usize) -> Vec<(usize, usize)> {
    let mut largest = vec![0.0_f64; n];

    for &Comparison { x, y, weight, .. } in kept {
        largest[x] = largest[x].max(weight);
        largest[y] = largest[y].max(weight);
    }

    let mut order: Vec<&Comparison> = kept.iter().collect();
    order.sort_by_key(|comparison| comparison.group);

    // A common factor of the weights of an element changes nothing but keeps their squares in range.
    let entries = |&&Comparison {
                       x,
                       y,
                       win,
                       loss,
                       weight,
                       ..
                   }: &&Comparison| {
        let won = win_rate(win, loss).unwrap_or(0.5);
        [
            (x, weight / largest[x], won),
            (y, weight / largest[y], 1.0 - won),
        ]
    };
    let (mut sizes, mut wins) = (vec![0.0; n], vec![0.0; n]);

    for (element, size, won) in order.iter().flat_map(entries) {
        sizes[element] += size;
        wins[element] += size * won;
    }

    let residual = |element: usize, size: f64, won: f64| {
        let residual = size * won - wins[element] / sizes[element] * size;
        if residual.abs() <= ROUNDING {
            0.0
        } else {
            residual
        }
    };
    let (mut spreads, mut squares) = (vec![0.0; n], vec![0.0; n]);

    for (element, size, won) in order.iter().flat_map(entries) {
        spreads[element] += residual(element, size, won).powi(2);
        squares[element] += size.powi(2);
    }

    let mut variances = vec![Variance::default(); n];
    let mut n_clusters = vec![0; n];
    let mut cluster_sums = vec![(0.0_f64, 0.0_f64, 0.0_f64); n];

    for cluster in order.chunk_by(|a, b| a.group == b.group) {
        for (element, size, won) in cluster.iter().flat_map(entries) {
            let sums = &mut cluster_sums[element];
            sums.0 += size.powi(2);
            sums.1 += size;
            sums.2 += residual(element, size, won);
        }

        for (element, ..) in cluster.iter().flat_map(entries) {
            let (apart, size, change) = std::mem::take(&mut cluster_sums[element]);

            if apart > 0.0 {
                // Residuals that do not vary say nothing about the correlation, so it is taken as perfect.
                let observed = if spreads[element] > 0.0 {
                    squares[element] / spreads[element] * change.powi(2)
                } else {
                    size.powi(2)
                };
                variances[element].add(apart, size.powi(2), observed);
                n_clusters[element] += 1;
            }
        }
    }

    let effective = variances.iter().map(Variance::effective_number);
    n_clusters.into_iter().zip(effective).collect()
}

/// Warns when the comparisons of some elements have fewer than [`FEW_CLUSTERS`] effective groups.
///
/// The number comes from the shares that the elements won, not from a fit, so that it is the same for every method;
/// the t-tests of [`crate::leaderboard`] count the groups behind every difference of two scores themselves.
/// Without clusters, every comparison is its own group.
///
/// # Errors
///
/// Returns an error if the inputs have mismatching lengths or an element is out of range.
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
        .map(|(element, (n, effective))| (element, n, effective.min(n)))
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

/// The comparisons of one cluster between the same elements with the same outcome, whose effects are proportional.
struct Repeated {
    /// The comparison with the largest weight.
    comparison: usize,
    /// The sum of their weights, relative to that comparison.
    times: f64,
    /// The sum of the squares of these weights.
    squares: f64,
}

/// What the comparisons of one cluster add to the differences of the scores, and to the scores on the diagonal,
/// in the rows of a lower triangle.
struct Sums {
    /// The sums of the squared effects.
    apart: Vec<f64>,
    /// The sums of the absolute effects.
    together: Vec<f64>,
    /// The sums of the effects on the scores.
    change: Array1<f64>,
}

impl Sums {
    /// Creates empty sums for `n` scores.
    fn new(n: usize) -> Self {
        let size = n * (n + 1) / 2;
        Self {
            apart: vec![0.0; size],
            together: vec![0.0; size],
            change: Array1::zeros(n),
        }
    }

    /// Adds repeated comparisons with the effect of one of them.
    fn add(&mut self, effect: &[f64], entry: &Repeated) {
        let (mut apart, mut together) = (&mut self.apart[..], &mut self.together[..]);

        for (i, (&own, change)) in effect.iter().zip(&mut self.change).enumerate() {
            let (apart_row, apart_rest) = apart.split_at_mut(i + 1);
            let (together_row, together_rest) = together.split_at_mut(i + 1);

            for ((apart, together), other) in apart_row
                .iter_mut()
                .zip(&mut *together_row)
                .zip(&effect[..i])
            {
                let difference = own - other;
                *apart += difference * difference * entry.squares;
                *together += difference.abs() * entry.times;
            }

            apart_row[i] += own * own * entry.squares;
            together_row[i] += own.abs() * entry.times;
            *change += own * entry.times;
            (apart, together) = (apart_rest, together_rest);
        }
    }

    /// Moves the sums to the variances of the differences.
    fn finish(&mut self, variances: &mut [Variance]) {
        let differences = self.change.iter().enumerate().flat_map(|(i, own)| {
            let others = self.change.iter().take(i);
            others.map(move |other| own - other).chain([*own])
        });

        for (((variance, apart), together), observed) in variances
            .iter_mut()
            .zip(&mut self.apart)
            .zip(&mut self.together)
            .zip(differences)
        {
            variance.add(
                std::mem::take(apart),
                std::mem::take(together).powi(2),
                observed.powi(2),
            );
        }

        self.change.fill(0.0);
    }
}

/// The comparisons of every cluster, with the repeated ones together.
fn repeated(kept: &[Comparison]) -> Vec<Repeated> {
    let mut order: Vec<usize> = (0..kept.len()).collect();
    order.sort_by_key(|&i| (kept[i].group, kept[i].kind()));

    order
        .chunk_by(|&i, &j| kept[i].group == kept[j].group && kept[i].kind() == kept[j].kind())
        .filter_map(|chunk| {
            let comparison = *chunk
                .iter()
                .max_by(|&&i, &&j| kept[i].weight.total_cmp(&kept[j].weight))?;
            let weights = chunk
                .iter()
                .map(|&i| kept[i].weight / kept[comparison].weight);
            Some(Repeated {
                comparison,
                times: weights.clone().sum(),
                squares: weights.map(|weight| weight * weight).sum(),
            })
        })
        .collect()
}

/// The effective number of clusters of every difference of two scores, and of the scores on the diagonal.
///
/// `contribute` adds the effect of a comparison on the scores of `n` elements, which is proportional to its weight.
fn difference_clusters(
    kept: &[Comparison],
    n: usize,
    contribute: impl Fn(usize, ArrayViewMut1<f64>),
) -> Array2<usize> {
    let repeated = repeated(kept);
    let mut effect = vec![0.0; n];
    let set_effect = |effect: &mut Vec<f64>, comparison: usize, scale: f64| {
        effect.fill(0.0);
        contribute(comparison, effect.as_mut_slice().into());
        for change in effect.iter_mut() {
            *change /= scale;
        }
    };
    let mut largest = 0.0_f64;

    for entry in &repeated {
        set_effect(&mut effect, entry.comparison, 1.0);
        largest = effect
            .iter()
            .fold(largest, |max, change| max.max(change.abs()));
    }

    let scale = if largest > 0.0 { largest } else { 1.0 };
    let mut variances = vec![Variance::default(); n * (n + 1) / 2];
    let mut sums = Sums::new(n);
    let mut alone: Vec<&Repeated> = Vec::new();

    for cluster in repeated.chunk_by(|a, b| kept[a.comparison].group == kept[b.comparison].group) {
        if let [entry] = cluster {
            // Clusters with proportional effects are added together below.
            alone.push(entry);
            continue;
        }

        for entry in cluster {
            set_effect(&mut effect, entry.comparison, scale);
            sums.add(&effect, entry);
        }

        sums.finish(&mut variances);
    }

    alone.sort_by_key(|entry| kept[entry.comparison].kind());

    for chunk in alone.chunk_by(|a, b| kept[a.comparison].kind() == kept[b.comparison].kind()) {
        let heaviest = chunk.iter().fold(chunk[0].comparison, |best, entry| {
            if kept[entry.comparison].weight > kept[best].weight {
                entry.comparison
            } else {
                best
            }
        });
        let mut total = Variance::default();

        for entry in chunk {
            let weight = kept[entry.comparison].weight / kept[heaviest].weight;
            let together = (weight * entry.times).powi(2);
            total.add(weight * weight * entry.squares, together, together);
        }

        set_effect(&mut effect, heaviest, scale);
        let differences = effect.iter().enumerate().flat_map(|(i, own)| {
            let others = effect[..i].iter();
            others.map(move |other| own - other).chain([*own])
        });

        for (variance, difference) in variances.iter_mut().zip(differences) {
            variance.add_scaled(difference, &total);
        }
    }

    Array2::from_shape_fn((n, n), |(i, j)| {
        let at = |i: usize, j: usize| &variances[i * (i + 1) / 2 + j];
        let variance = at(i.max(j), i.min(j));
        // What rounding leaves of two equal effects is not an effect.
        let rounding = ROUNDING.powi(2) * (at(i, i).apart + at(j, j).apart);

        if variance.apart > rounding {
            variance.effective_number()
        } else {
            2
        }
    })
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
/// For counting, the average win rate, the eigenvector method and `PageRank`, the covariance is the infinitesimal
/// jackknife of Efron (1981), <https://doi.org/10.1093/biomet/68.3.589>, also known as the delta method:
/// the first-order effects of the comparisons on the scores are summed within each group, with the same correction.
/// For the average win rate, two wins and two losses are added to every pair, as Agresti and Coull (1998),
/// <https://doi.org/10.1080/00031305.1998.10480550>, because a pair with few comparisons often has a win rate
/// of 0 or 1, whose estimated variance would be zero. They change the covariance, not the scores.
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
        return Err(Error::InsufficientData(
            "the comparisons must come from at least two clusters",
        ));
    }

    let (scores, cov, effective_clusters) = if method.compares_ratios() {
        let smoothing = match method {
            Method::BradleyTerry(options) => options.smoothing,
            _ => 0.0,
        };

        sandwich(&fit, &kept, n_clusters, smoothing)?
    } else {
        let (cov, effective_clusters) = linearized(method, &fit.scores, &kept, n_clusters)?;
        (fit.scores.clone(), cov, effective_clusters)
    };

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

/// The log-scores of Bradley–Terry or Newman with their sandwich covariance and effective clusters.
fn sandwich(
    fit: &Fit,
    kept: &[Comparison],
    n_clusters: usize,
    smoothing: f64,
) -> Result<(Array1<f64>, Array2<f64>, Array2<usize>), Error> {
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

    let tie_effect = slope.map(|slope| bread.dot(&slope));
    let effective_clusters = difference_clusters(kept, n, |i, mut row| {
        let Comparison { x, y, .. } = kept[i];
        row.scaled_add(residuals[i] * rescale[x], &bread.column(x));
        row.scaled_add(-residuals[i] * rescale[y], &bread.column(y));

        if let Some(effect) = &tie_effect {
            row.scaled_add(-tie_residuals[i], effect);
        }
    });

    Ok((scores, cov, effective_clusters))
}

/// What [`linearized`] needs for the average win rate.
struct WinRateEffects {
    /// The effect on the win rate of all the wins of the row element over the column one together.
    gains: Array2<f64>,
    /// The number of opponents of every element.
    opponents: Array1<f64>,
    /// The covariance of the added comparisons.
    added: Array2<f64>,
}

/// The effects of the comparisons on the average win rates.
///
/// The variance of a win rate p after n independent comparisons is p(1 − p) / n. It vanishes when p is 0 or 1,
/// which is common after few comparisons, so this p counts two more wins and two more losses.
fn win_rate_effects(kept: &[Comparison], matrix: &Array2<f64>) -> WinRateEffects {
    let n = matrix.nrows();
    let rates = Array2::from_shape_fn((n, n), |(i, j)| {
        win_rate(matrix[[i, j]], matrix[[j, i]]).unwrap_or(0.0)
    });
    let met = |(i, j): (usize, usize)| rates[[i, j]] + rates[[j, i]] > 0.0;
    let opponents = Array1::from_shape_fn(n, |i| (0..n).filter(|&j| met((i, j))).count() as f64);

    // Cameron and Miller (2015), Section II, <https://doi.org/10.3368/jhr.50.2.317>: the variance of a mean of clusters
    // that are perfectly correlated inside is that of one comparison times the sum of the squared shares of the clusters.
    let mut shares: Vec<([usize; 3], f64)> = Vec::with_capacity(kept.len());

    for comparison in kept {
        for (winner, loser, points) in comparison.wins() {
            let share = points / matrix[[winner, loser]] * rates[[winner, loser]];
            let cell = [winner.min(loser), winner.max(loser), comparison.group];
            shares.push((cell, share));
        }
    }

    let mut concentration = Array2::<f64>::zeros((n, n));

    shares.sort_by_key(|&(cell, _)| cell);

    for cell in shares.chunk_by(|(left, _), (right, _)| left == right) {
        let ([x, y, _], _) = cell[0];
        let square = cell.iter().map(|(_, share)| share).sum::<f64>().powi(2);
        concentration[[x, y]] += square;
        concentration[[y, x]] += square;
    }

    // Agresti and Coull (1998), <https://doi.org/10.1080/00031305.1998.10480550>: add two successes and two failures.
    let more = &concentration * 4.0 + 1.0;
    let adjusted = Array2::from_shape_fn((n, n), |at| {
        if met(at) {
            (rates[at] + 2.0 * concentration[at]) / more[at]
        } else {
            0.0
        }
    });
    let gains = Array2::from_shape_fn((n, n), |(i, j)| {
        rates[[i, j]] * adjusted[[j, i]] / more[[i, j]].sqrt()
    });
    let mut added = Array2::<f64>::zeros((n, n));

    for ((i, j), &factor) in more.indexed_iter().filter(|&(at, _)| met(at)) {
        let rates = adjusted[[i, j]].powi(2) + adjusted[[j, i]].powi(2);
        let variance = 2.0 * concentration[[i, j]].powi(2) * rates / factor;
        added[[i, i]] += variance / opponents[i].powi(2);
        added[[i, j]] -= variance / (opponents[i] * opponents[j]);
    }

    WinRateEffects {
        gains,
        opponents,
        added,
    }
}

/// The covariance of the scores of the other methods, with their effective clusters: Efron (1981), the infinitesimal jackknife,
/// with clusters as in `svyrecvar` of the R package survey, after Binder (1983), <https://doi.org/10.2307/1402588>.
///
/// The effect of a comparison is its weight times the derivative of the scores with respect to this weight.
fn linearized(
    method: &Method,
    scores: &Array1<f64>,
    kept: &[Comparison],
    n_clusters: usize,
) -> Result<(Array2<f64>, Array2<usize>), Error> {
    let n = scores.len();

    if n == 0 {
        return Ok((Array2::zeros((0, 0)), Array2::zeros((0, 0))));
    }

    if matches!(method, Method::Counting) {
        check_squares(kept)?;
    }

    let mut matrix = Array2::<f64>::zeros((n, n));

    for (winner, loser, points) in kept.iter().flat_map(Comparison::wins) {
        matrix[[winner, loser]] += points;
    }

    let mut added = Array2::<f64>::zeros((n, n));
    let contribute: Box<dyn Fn(usize, ArrayViewMut1<f64>)> = match *method {
        Method::AverageWinRate => {
            let WinRateEffects {
                gains,
                opponents,
                added: more,
            } = win_rate_effects(kept, &matrix);
            added += &more;

            Box::new(move |i, mut row| {
                for (winner, loser, points) in kept[i].wins() {
                    let effect = points / matrix[[winner, loser]] * gains[[winner, loser]];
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

    // The effects of the clusters on a sum add up to the sum itself, not to zero.
    let ones = Array1::ones(n_clusters);
    let mean = scores / n_clusters as f64;
    let shift = matches!(method, Method::Counting).then_some((&ones, &mean));
    let effects = outer_products(kept, n_clusters, n, &contribute, shift);
    let mut cov = (effects + added) * correction(n_clusters);

    for i in 0..n {
        if cov[[i, i]].sqrt() <= ROUNDING * scores[i].abs() {
            cov.row_mut(i).fill(0.0);
            cov.column_mut(i).fill(0.0);
        }
    }

    let effective_clusters = difference_clusters(kept, n, contribute);

    Ok(((&cov + &cov.t()) / 2.0, effective_clusters))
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
    use ndarray::{ArrayView1, array};

    use super::{
        CLUSTERS_AT_ONCE, Comparison, Covariance, covariance, effective_clusters, few_clusters,
        sandwich,
    };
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

        for method in [BRADLEY_TERRY, NEWMAN, EIGEN, PAGERANK] {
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
    fn test_covariance_of_one_win() {
        // One win counts as three of five, so its variance is 0.6 · 0.4, times G/(G−1) = 2 for two clusters.
        let comparisons = Comparisons::new(&[0, 2], &[1, 3], &[Winner::X; 2], 4);
        let result = covariance(&Method::AverageWinRate, &comparisons, &[0, 1]).unwrap();
        let expected = array![
            [0.48, -0.48, 0.0, 0.0],
            [-0.48, 0.48, 0.0, 0.0],
            [0.0, 0.0, 0.48, -0.48],
            [0.0, 0.0, -0.48, 0.48],
        ];

        for (&actual, &expected) in result.cov.iter().zip(&expected) {
            assert_relative_eq!(actual, expected, epsilon = 1e-12);
        }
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

        // evalica.covariance(..., solver="naive").effective_clusters
        assert_eq!(
            effective(&comparisons, &groups),
            array![[2; 3], [2; 3], [2; 3]]
        );

        let alone: Vec<usize> = (0..12).collect();
        let expected = array![[12, 6, 6], [6, 8, 12], [6, 12, 8]];
        assert_eq!(effective(&comparisons, &alone), expected);

        for factor in [1.0, 1e-300, 1e300] {
            let weights = [4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
            let weights = weights.map(|weight| weight * factor);
            let weighted = Comparisons {
                weights: Some((&weights).into()),
                ..comparisons
            };
            assert_eq!(
                effective(&weighted, &alone),
                array![[5, 2, 6], [2, 3, 5], [6, 5, 8]]
            );
        }

        let result = covariance(&BRADLEY_TERRY, &comparisons, &alone).unwrap();
        assert_eq!(result.effective_clusters, expected);
        assert_eq!(
            effective_clusters(&BRADLEY_TERRY, &comparisons, &[0]).unwrap_err(),
            Error::LengthMismatch
        );
    }

    #[test]
    fn test_effective_clusters_of_elo() {
        use Winner::{Draw, X, Y};

        let winners = [X, X, Y, Y, Y, Draw, X, X, X, Y, Y, Y];
        let ys = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2];
        let groups = [0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5];
        let comparisons = Comparisons::new(&[0; 12], &ys, &winners, 4);
        let effective = |comparisons: &Comparisons| {
            effective_clusters(&Method::Elo(Elo::default()), comparisons, &groups).unwrap()
        };

        // evalica.bootstrap(evalica.elo, ...).effective_clusters
        assert_eq!(
            effective(&comparisons),
            array![[5, 2, 3], [2, 2, 2], [3, 2, 3]]
        );

        for factor in [1.0, 1e-300, 1e300] {
            let weights = [4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
            let weights = weights.map(|weight| weight * factor);
            let weighted = Comparisons {
                weights: Some((&weights).into()),
                ..comparisons
            };
            assert_eq!(
                effective(&weighted),
                array![[2, 2, 2], [2, 2, 2], [2, 2, 3]]
            );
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
            Error::InsufficientData("the comparisons must come from at least two clusters")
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
