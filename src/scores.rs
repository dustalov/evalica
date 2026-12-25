//! Ranks models by their scores on the items of a benchmark.

use std::collections::{BTreeMap, HashMap};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Zip};

use crate::checks::check_confidence_level;
use crate::clusters::{Entry, count_clusters};
use crate::error::Error;
use crate::leaderboard::{CovarianceRanks, ROUNDING, Ranks, rank_checked_covariance};
use crate::utils::ndtri;

/// The scores of models on the items of a benchmark, as `evalica.leaderboard` in Python takes in a table.
///
/// Average the repeated runs of a model on an item first.
#[derive(Clone, Copy, Debug)]
pub struct ItemScores<'a> {
    /// The scores, models × items, or the numerators of a ratio of sums; NaN is a missing score.
    pub scores: ArrayView2<'a, f64>,
    /// The denominators of a ratio of sums, models × items, such as the numbers of words for the word error rate.
    pub denominators: Option<ArrayView2<'a, f64>>,
    /// The human scores of a random subset of the items, models × items with NaN for the rest, which correct
    /// the `scores` of a judge.
    pub human: Option<ArrayView2<'a, f64>>,
    /// The cluster of every item, such as the passage that several questions share; by default, every item is its own.
    pub clusters: Option<ArrayView1<'a, usize>>,
}

impl<'a> ItemScores<'a> {
    /// The scores of independent items, models × items, with NaN for a missing score.
    pub fn new(scores: impl Into<ArrayView2<'a, f64>>) -> Self {
        Self {
            scores: scores.into(),
            denominators: None,
            human: None,
            clusters: None,
        }
    }
}

/// The models with their intervals and ranks, in the order of the scores.
#[derive(Clone, Debug, PartialEq)]
pub struct Leaderboard {
    /// The mean score of every model, or its ratio of sums.
    pub scores: Array1<f64>,
    /// The standard errors of the scores; 0 when the scores of a model do not vary, which does not mean certainty.
    pub stderr: Array1<f64>,
    /// The lower bounds of the pointwise intervals of the scores, for reading them, not for comparing the models.
    pub low: Array1<f64>,
    /// The upper bounds of the intervals of the scores.
    pub high: Array1<f64>,
    /// Which model is clearly better than which.
    pub ranks: Ranks,
    /// The share of the items without a score for every model.
    pub missing: Array1<f64>,
    /// The number of clusters of every model, or of items without clusters; with human scores, of those that have them.
    pub n_clusters: Vec<usize>,
    /// The number of equal clusters worth as much as these.
    pub effective_clusters: Vec<usize>,
}

/// The numerator and the denominator of an item for every model.
type Item = (Array1<f64>, Array1<f64>);

/// The ratio of two sums over the items for every model; a mean has the denominators 1.
struct Ratio {
    /// The numerators, models × items, 0 where the model has no score.
    numerators: Array2<f64>,
    /// The denominators, models × items, 0 where the model has no score.
    denominators: Array2<f64>,
    /// The item in the data that lowers the ratio of each model the most.
    lowest: Item,
    /// The item that raises it the most.
    highest: Item,
}

impl Ratio {
    /// The number of clusters of every model, and their effective number for the sizes in the denominators.
    fn count_clusters(&self, clusters: &[usize]) -> (Vec<usize>, Vec<usize>) {
        Zip::from(self.numerators.rows())
            .and(self.denominators.rows())
            .map_collect(|numerators, denominators| {
                let entries = numerators.iter().zip(denominators).zip(clusters);
                count_clusters(
                    entries
                        .filter(|((_, size), _)| **size != 0.0)
                        .map(|((&amount, &size), &cluster)| Entry {
                            cluster,
                            size,
                            amount,
                        })
                        .collect(),
                )
            })
            .into_iter()
            .unzip()
    }
}

/// The checked scores with all that a leaderboard needs of them.
pub(crate) struct Checked {
    /// The ratios whose sum is the score.
    ratios: Vec<Ratio>,
    /// The code of the cluster of every item, from 0.
    clusters: Vec<usize>,
    /// The clusters of every model.
    pub(crate) n_clusters: Vec<usize>,
    /// The effective clusters of every model.
    pub(crate) effective_clusters: Vec<usize>,
    /// The share of the items without a score of every model.
    missing: Array1<f64>,
}

/// Codes the clusters from 0 in the order of their appearance.
fn codes_of(clusters: Option<ArrayView1<usize>>, n_items: usize) -> Vec<usize> {
    clusters.map_or_else(
        || (0..n_items).collect(),
        |clusters| {
            let mut codes = HashMap::new();
            clusters
                .iter()
                .map(|cluster| {
                    let next = codes.len();
                    *codes.entry(*cluster).or_insert(next)
                })
                .collect()
        },
    )
}

/// The models with fewer than two items among the present ones.
fn fewer_than_two(present: &Array2<bool>) -> Vec<usize> {
    let counts = present.map_axis(Axis(1), |row| {
        row.iter().filter(|&&present| present).count()
    });
    (0..counts.len())
        .filter(|&model| counts[model] < 2)
        .collect()
}

/// Checks the scores and returns which of them are present.
fn check_scores(
    scores: &ArrayView2<f64>,
    denominators: Option<&ArrayView2<f64>>,
    clusters: &[usize],
) -> Result<Array2<bool>, Error> {
    let mut present = scores.mapv(|score| !score.is_nan());

    if let Some(denominators) = denominators {
        present.zip_mut_with(denominators, |present, size| *present &= !size.is_nan());
    }

    let finite = |values: &ArrayView2<f64>| {
        Zip::from(values)
            .and(&present)
            .all(|value, &present| !present || value.is_finite())
    };

    if !finite(scores) || !denominators.is_none_or(finite) {
        return Err(Error::Value(
            "scores must be finite; leave out the rows without a score".to_owned(),
        ));
    }

    let non_negative = |values: &ArrayView2<f64>| {
        Zip::from(values)
            .and(&present)
            .all(|&value, &present| !present || value >= 0.0)
    };

    if !denominators.is_none_or(non_negative) {
        return Err(Error::Value("denominators must be non-negative".to_owned()));
    }

    let mut used = present
        .columns()
        .into_iter()
        .zip(clusters)
        .filter(|(column, _)| column.iter().any(|&present| present))
        .map(|(_, cluster)| cluster);
    let first = used.next();

    if first.is_none() || used.all(|cluster| Some(cluster) == first) {
        return Err(Error::InsufficientData(
            "scores need at least two items, or two clusters".into(),
        ));
    }

    Ok(present)
}

/// The value less the fitted one, or 0 when only a rounding error, which is not data, is left.
fn residual(value: f64, fitted: f64) -> f64 {
    let residual = value - fitted;

    if residual.abs() <= ROUNDING * value.abs().max(fitted.abs()) {
        0.0
    } else {
        residual
    }
}

/// The position of the smallest value, the first one of equal values.
fn smallest(values: impl Iterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);

    for (position, value) in values.enumerate() {
        if value < best.1 {
            best = (position, value);
        }
    }

    best.0
}

/// The ratio of the scores of every model after checking that each has enough of them.
fn ratio(
    scores: &ArrayView2<f64>,
    denominators: Option<&ArrayView2<f64>>,
    present: &Array2<bool>,
) -> Result<Ratio, Error> {
    let few = fewer_than_two(present);

    if !few.is_empty() {
        return Err(Error::InsufficientData(
            format!("every model needs scores on at least two items: {few:?}").into(),
        ));
    }

    let kept = |values: &ArrayView2<f64>| {
        Zip::from(values)
            .and(present)
            .map_collect(|&value, &present| if present { value } else { 0.0 })
    };
    let numerators = kept(scores);
    let denominators = denominators.map_or_else(
        || present.mapv(|present| f64::from(u8::from(present))),
        kept,
    );
    let totals = denominators.sum_axis(Axis(1));

    if !totals.iter().all(|&total| total > 0.0) {
        return Err(Error::Value(
            "every model needs a positive sum of denominators".to_owned(),
        ));
    }

    // Of the items with the same denominator, only the smallest and the largest numerators can be the extremes.
    let mut extremes: BTreeMap<u64, (f64, f64)> = BTreeMap::new();

    Zip::from(&numerators)
        .and(&denominators)
        .and(present)
        .for_each(|&amount, &size, &present| {
            if present {
                // The bits of non-negative numbers have their order; adding 0 turns -0 into 0.
                let (low, high) = extremes
                    .entry((size + 0.0).to_bits())
                    .or_insert((amount, amount));
                *low = low.min(amount);
                *high = high.max(amount);
            }
        });

    let items: Vec<(f64, f64, f64)> = extremes
        .into_iter()
        .map(|(size, (low, high))| (f64::from_bits(size), low, high))
        .collect();
    let point = numerators.sum_axis(Axis(1)) / totals;
    // An item moves the ratio R by the residual y - R x (Cochran, 1977, Chapter 6).
    let lowest = point.mapv(|ratio| {
        let (size, low, _) = items[smallest(items.iter().map(|(size, low, _)| low - ratio * size))];
        (low, size)
    });
    let highest = point.mapv(|ratio| {
        let (size, _, high) =
            items[smallest(items.iter().map(|(size, _, high)| ratio * size - high))];
        (high, size)
    });
    let unzipped = |items: Array1<(f64, f64)>| {
        (
            items.mapv(|(amount, _)| amount),
            items.mapv(|(_, size)| size),
        )
    };

    Ok(Ratio {
        numerators,
        denominators,
        lowest: unzipped(lowest),
        highest: unzipped(highest),
    })
}

/// The mean of the values and the sum of their squared deviations from it.
fn deviations(values: &[f64]) -> (f64, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (
        mean,
        values.iter().map(|value| (value - mean).powi(2)).sum(),
    )
}

/// The PPI++ weight of the judge in [0, 1] that minimises the variance; 0 ignores the judge.
///
/// The pairs are the human and the judge score of every item that has both.
fn judge_weight(labelled: &[(f64, f64)], unlabelled: &[f64]) -> f64 {
    let judged: Vec<f64> = labelled
        .iter()
        .map(|&(_, judge)| judge)
        .chain(unlabelled.iter().copied())
        .collect();
    let largest = judged
        .iter()
        .fold(0.0_f64, |max, score| max.max(score.abs()));
    let variance = deviations(&judged).1 / (judged.len() - 1) as f64;

    if unlabelled.is_empty() || variance.sqrt() <= ROUNDING * largest {
        return 0.0;
    }

    // Angelopoulos et al. (2023), arXiv:2311.01453, Example 6.1, clipped to [0, 1] as in Section 6.2.
    let n = labelled.len() as f64;
    let human = labelled.iter().map(|(human, _)| human).sum::<f64>() / n;
    let judge = labelled.iter().map(|(_, judge)| judge).sum::<f64>() / n;
    let covariance = labelled
        .iter()
        .map(|(y, f)| (y - human) * (f - judge))
        .sum::<f64>()
        / n;
    let share = n / unlabelled.len() as f64;
    (covariance / ((1.0 + share) * variance)).clamp(0.0, 1.0)
}

/// The two means of PPI++ for every model: of the human scores less the judge's, and of the judge scores.
fn corrected(
    judge: &ArrayView2<f64>,
    human: &ArrayView2<f64>,
    judged: &Array2<bool>,
    labelled: &Array2<bool>,
) -> Result<Vec<Ratio>, Error> {
    if Zip::from(judged)
        .and(labelled)
        .any(|&judged, &labelled| labelled && !judged)
    {
        return Err(Error::Value(
            "every human score needs a judge score on the same model and item".to_owned(),
        ));
    }

    let few = fewer_than_two(labelled);

    if !few.is_empty() {
        return Err(Error::InsufficientData(
            format!("every model needs human scores on at least two items: {few:?}").into(),
        ));
    }

    let unlabelled = Zip::from(judged)
        .and(labelled)
        .map_collect(|&judged, &labelled| judged && !labelled);
    let weights: Array1<f64> = Zip::from(judge.rows())
        .and(human.rows())
        .and(labelled.rows())
        .and(unlabelled.rows())
        .map_collect(|judge, human, labelled, unlabelled| {
            let pairs: Vec<(f64, f64)> = human
                .iter()
                .zip(judge)
                .zip(labelled)
                .filter(|&(_, &labelled)| labelled)
                .map(|((&human, &judge), _)| (human, judge))
                .collect();
            let rest: Vec<f64> = judge
                .iter()
                .zip(unlabelled)
                .filter(|&(_, &unlabelled)| unlabelled)
                .map(|(&judge, _)| judge)
                .collect();
            judge_weight(&pairs, &rest)
        });
    let scores = || judge.iter().chain(human).filter(|score| !score.is_nan());
    let lowest = scores().copied().fold(f64::INFINITY, f64::min);
    let highest = scores().copied().fold(f64::NEG_INFINITY, f64::max);

    // Angelopoulos et al. (2023), arXiv:2311.01453, Example 6.1: the mean estimate for a given weight.
    let weighted = judge.mapv(|score| if score.is_nan() { 0.0 } else { score })
        * weights.view().insert_axis(Axis(1));
    let differences =
        Zip::from(human)
            .and(&weighted)
            .and(labelled)
            .map_collect(|&human, &judge, &labelled| {
                if labelled {
                    residual(human, judge)
                } else {
                    0.0
                }
            });
    let alone = Zip::from(&weighted)
        .and(&unlabelled)
        .map_collect(|&judge, &unlabelled| if unlabelled { judge } else { 0.0 });
    let ones = || Array1::ones(weights.len());
    let sizes = |present: &Array2<bool>| present.mapv(|present| f64::from(u8::from(present)));

    Ok(vec![
        // The judge disagrees with the humans the most in the two extreme items.
        Ratio {
            numerators: differences,
            denominators: sizes(labelled),
            lowest: (weights.mapv(|weight| lowest - weight * highest), ones()),
            highest: (weights.mapv(|weight| highest - weight * lowest), ones()),
        },
        Ratio {
            numerators: alone,
            denominators: sizes(&unlabelled),
            lowest: (weights.mapv(|weight| weight * lowest), ones()),
            highest: (weights.mapv(|weight| weight * highest), ones()),
        },
    ])
}

impl Checked {
    /// Checks the scores.
    pub(crate) fn new(scores: &ItemScores) -> Result<Self, Error> {
        let (n_models, n_items) = scores.scores.dim();
        let shaped = |matrix: &ArrayView2<f64>| matrix.dim() == (n_models, n_items);

        if !scores.denominators.as_ref().is_none_or(shaped)
            || !scores.human.as_ref().is_none_or(shaped)
            || scores
                .clusters
                .is_some_and(|clusters| clusters.len() != n_items)
        {
            return Err(Error::LengthMismatch);
        }

        let clusters = codes_of(scores.clusters, n_items);
        let present = check_scores(&scores.scores, scores.denominators.as_ref(), &clusters)?;
        let ratios = match (&scores.human, &scores.denominators) {
            (None, denominators) => {
                vec![ratio(&scores.scores, denominators.as_ref(), &present)?]
            }
            (Some(_), Some(_)) => {
                return Err(Error::Value(
                    "judge-corrected scores need the score column, not numerator and denominator"
                        .to_owned(),
                ));
            }
            (Some(human), None) => {
                let labelled = check_scores(human, None, &clusters)?;
                corrected(&scores.scores, human, &present, &labelled)?
            }
        };

        // Angelopoulos et al. (2023), arXiv:2311.01453, Section 2.2: a judge of weight 0 gives the classical estimate
        // from the human scores, so their clusters, not those of the judge, correct the variance.
        let (n_clusters, effective_clusters) = ratios[0].count_clusters(&clusters);
        let single: Vec<usize> = (0..n_models).filter(|&i| n_clusters[i] < 2).collect();

        if !single.is_empty() {
            let kind = if scores.human.is_none() {
                "scores"
            } else {
                "human scores"
            };
            return Err(Error::InsufficientData(
                format!("every model needs {kind} in at least two clusters: {single:?}").into(),
            ));
        }

        let missing = present.map_axis(Axis(1), |row| {
            1.0 - row.iter().filter(|&&present| present).count() as f64 / n_items as f64
        });

        Ok(Self {
            ratios,
            clusters,
            n_clusters,
            effective_clusters,
            missing,
        })
    }

    /// The scores of the models with their clustered covariance.
    ///
    /// With `extra`, every ratio also has that many clusters of copies of its lowest and of its highest item, each
    /// with as many items as its average cluster. Agresti and Coull (1998) add successes and failures to one
    /// proportion, and Agresti and Caffo (2000) one of each to both of two; for other scores, this is our extension,
    /// which the documentation tests by simulation.
    pub(crate) fn estimated(&self, extra: f64) -> (Array1<f64>, Array2<f64>) {
        let n_models = self.n_clusters.len();
        let n_clusters = self.clusters.iter().max().map_or(0, |&code| code + 1);
        let mut point = Array1::<f64>::zeros(n_models);
        let mut variance = Array1::<f64>::zeros(n_models);
        let mut sums = Array2::<f64>::zeros((n_models, n_clusters));

        for ratio in &self.ratios {
            let (own, _) = ratio.count_clusters(&self.clusters);

            for model in 0..n_models {
                let numerators = ratio.numerators.row(model);
                let denominators = ratio.denominators.row(model);
                let n_items = denominators.iter().filter(|&&size| size != 0.0).count();

                // A ratio without items, such as the judge scores when humans scored every item, adds nothing.
                if n_items == 0 {
                    continue;
                }

                let average = n_items as f64 / own[model].max(1) as f64;
                let copies = extra * average;
                let (low, low_size) = (ratio.lowest.0[model], ratio.lowest.1[model]);
                let (high, high_size) = (ratio.highest.0[model], ratio.highest.1[model]);
                let total = denominators.sum() + copies * (low_size + high_size);
                let part = (numerators.sum() + copies * (low + high)) / total;

                // Cochran (1977), Chapter 6: the linearised variance of a ratio comes from the residuals y - R x.
                for ((amount, size), &cluster) in
                    numerators.iter().zip(denominators).zip(&self.clusters)
                {
                    sums[[model, cluster]] += residual(*amount, part * size) / total;
                }

                variance[model] += extra
                    * (average / total).powi(2)
                    * (residual(low, part * low_size).powi(2)
                        + residual(high, part * high_size).powi(2));
                point[model] += part;
            }
        }

        // Cameron and Miller (2015), Section II: the influences are summed within clusters, corrected by C / (C - 1).
        let correction: Array1<f64> = self
            .n_clusters
            .iter()
            .map(|&count| {
                let count = count as f64 + 2.0 * extra;
                (count / (count - 1.0)).sqrt()
            })
            .collect();
        let mut covariance = sums.dot(&sums.t()) + Array2::from_diag(&variance);

        for ((i, j), value) in covariance.indexed_iter_mut() {
            *value *= correction[i] * correction[j];
        }

        (point, covariance)
    }
}

/// The standard errors of the scores, 0 when only rounding errors are left of them.
pub(crate) fn stderr_of(scores: &ArrayView1<f64>, covariance: &ArrayView2<f64>) -> Array1<f64> {
    Zip::from(scores)
        .and(covariance.diag())
        .map_collect(|score, variance| {
            let stderr = variance.sqrt();
            if stderr <= ROUNDING * score.abs() {
                0.0
            } else {
                stderr
            }
        })
}

/// Ranks the models by their mean score on the items, with rank intervals, as `evalica.leaderboard` in Python.
///
/// The models may be scored on different items; each is averaged over its own. For a ratio of sums, such as the corpus
/// word error rate, give the `denominators`: the score is the sum of the numerators over that of the denominators, and
/// its uncertainty comes from the delta method. The covariance of the scores is clustered (Cameron and Miller, 2015),
/// and Student's t has one degree of freedom less than the effective number of clusters (Carter et al., 2017).
/// The intervals and the tests behind the ranks, but not the scores, count every model with more items that have
/// the lowest and the highest score in the data, or with clusters of the average size, which allows for a model that
/// solves all of a few items: half of the squared normal quantile of each for the intervals, or two at 95%, as Agresti
/// and Coull (1998) do for one proportion, and one of each for the tests, as Agresti and Caffo (2000) do for two.
/// The intervals are pointwise: they do not allow for the choice of the best of several models, whose score is too high
/// on average (Andrews et al., 2024).
///
/// The `human` scores correct those of a judge with PPI++ (Angelopoulos et al., 2023). Their items must be a random
/// sample of all, which no code can check.
///
/// Agresti, A., Coull, B.A.: Approximate Is Better than "Exact" for Interval Estimation of Binomial Proportions.
/// The American Statistician 52(2), 119--126 (1998). <https://doi.org/10.1080/00031305.1998.10480550>
///
/// Agresti, A., Caffo, B.: Simple and Effective Confidence Intervals for Proportions and Differences of Proportions
/// Result from Adding Two Successes and Two Failures. The American Statistician 54(4), 280--288 (2000).
/// <https://doi.org/10.1080/00031305.2000.10474560>
///
/// Andrews, I., Kitagawa, T., `McCloskey`, A.: Inference on Winners.
/// The Quarterly Journal of Economics 139(1), 305--358 (2024). <https://doi.org/10.1093/qje/qjad043>
///
/// Angelopoulos, A.N., Duchi, J.C., Zrnic, T.: PPI++: Efficient Prediction-Powered Inference (2023).
/// <https://arxiv.org/abs/2311.01453>
///
/// Cameron, A.C., Miller, D.L.: A Practitioner's Guide to Cluster-Robust Inference.
/// Journal of Human Resources 50(2), 317--372 (2015). <https://doi.org/10.3368/jhr.50.2.317>
///
/// Carter, A.V., Schnepel, K.T., Steigerwald, D.G.: Asymptotic Behavior of a t-Test Robust to Cluster Heterogeneity.
/// The Review of Economics and Statistics 99(4), 698--709 (2017). <https://doi.org/10.1162/REST_a_00639>
///
/// # Errors
///
/// Returns an error if the shapes differ, the confidence level is outside (0, 1), a score is infinite, a denominator
/// is negative, a human score has no judge score, there are both `human` and `denominators`, or a model has
/// fewer than two items or clusters, or no positive denominator.
pub fn leaderboard(
    scores: &ItemScores,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<Leaderboard, Error> {
    check_confidence_level(confidence_level)?;

    let checked = Checked::new(scores)?;
    let estimated = |extra: f64| {
        let (point, covariance) = checked.estimated(extra);

        if !point.iter().all(|score| score.is_finite()) {
            return Err(Error::Value("scores must be finite".to_owned()));
        }

        if !covariance.iter().all(|value| value.is_finite()) {
            return Err(Error::Value("cov must be finite".to_owned()));
        }

        Ok((point, covariance))
    };
    let ranked = |extra: f64| {
        let (point, covariance) = estimated(extra)?;

        rank_checked_covariance(
            &point.view(),
            &covariance.view(),
            Some(&checked.effective_clusters),
            confidence_level,
            simultaneous,
        )
    };

    // Agresti and Coull (1998), doi:10.1080/00031305.1998.10480550: half of the squared quantile, or two at 95%.
    let extra = ndtri((1.0 - confidence_level) / 2.0).powi(2) / 2.0;
    let CovarianceRanks { low, high, .. } = ranked(extra)?;
    let CovarianceRanks { ranks, .. } = ranked(1.0)?;
    let (scores, covariance) = estimated(0.0)?;
    let stderr = stderr_of(&scores.view(), &covariance.view());
    // The copies move the centre away from the score; an interval that also contains the score covers no less.
    let low = Zip::from(&low)
        .and(&scores)
        .map_collect(|low, score| low.min(*score));
    let high = Zip::from(&high)
        .and(&scores)
        .map_collect(|high, score| high.max(*score));

    Ok(Leaderboard {
        scores,
        stderr,
        low,
        high,
        ranks,
        missing: checked.missing,
        n_clusters: checked.n_clusters,
        effective_clusters: checked.effective_clusters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checks::{constant_scores, few_items};
    use crate::warning::Warning;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    const N: f64 = f64::NAN;

    fn judge() -> Array2<f64> {
        array![
            [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, N, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, N]
        ]
    }

    #[test]
    fn test_leaderboard_matches_the_reference() {
        let scores = judge();
        let clusters = array![9, 9, 1, 1, 2, 2, 3, 3];
        let sizes = Array2::from_shape_fn((3, 8), |(_, item)| {
            [4.0, 2.0, 3.0, 5.0, 1.0, 2.0, 4.0, 3.0][item]
        });
        let human = array![
            [1.0, 1.0, 0.0, 0.0, N, N, N, N],
            [0.0, 1.0, 1.0, 1.0, N, N, N, N],
            [0.0, 0.0, 0.0, 1.0, N, N, N, N]
        ];
        let plain = ItemScores::new(&scores);
        // evalica.leaderboard(..., solver="naive")
        let cases = [
            (
                plain,
                [0.75, 0.428_571_428_571_428_55, 0.142_857_142_857_142_85],
                [
                    0.330_927_377_169_787_1,
                    0.065_548_719_275_720_15,
                    -0.076_638_509_872_467_29,
                ],
                [8, 7, 7],
            ),
            (
                ItemScores {
                    clusters: Some(clusters.view()),
                    ..plain
                },
                [0.75, 0.428_571_428_571_428_55, 0.142_857_142_857_142_85],
                [
                    0.125_904_938_015_405_6,
                    -0.135_750_485_640_675_38,
                    -0.384_180_007_976_625_94,
                ],
                [4, 4, 4],
            ),
            (
                ItemScores {
                    denominators: Some(sizes.view()),
                    ..plain
                },
                [0.25, 0.130_434_782_608_695_65, 0.047_619_047_619_047_616],
                [
                    0.020_535_525_548_796_535,
                    -0.030_930_875_537_829_666,
                    -0.099_669_368_436_742_61,
                ],
                [8, 7, 7],
            ),
            (
                ItemScores {
                    human: Some(human.view()),
                    ..plain
                },
                [0.5, 0.718_75, 0.25],
                [
                    -0.192_578_593_632_067_36,
                    -0.023_527_393_891_001_003,
                    -0.215_761_481_708_298_18,
                ],
                [4, 4, 4],
            ),
        ];

        for (scores, expected, low, n_clusters) in cases {
            let result = leaderboard(&scores, 0.95, false).unwrap();

            for model in 0..3 {
                assert_abs_diff_eq!(result.scores[model], expected[model], epsilon = 1e-12);
                assert_abs_diff_eq!(result.low[model], low[model], epsilon = 1e-9);
            }

            assert_eq!(result.missing, array![0.0, 0.125, 0.125]);
            assert_eq!(result.ranks.n_better, array![0, 0, 0]);
            assert_eq!(result.n_clusters, n_clusters);
        }
    }

    #[test]
    fn test_equal_scores_give_no_claims() {
        // The mean of 0.1 over some numbers of items is not 0.1, but by a rounding error.
        for n_items in 3..40 {
            let scores = Array2::from_shape_fn((3, n_items), |(model, item)| {
                if item > 1 && (item + model) % 4 == 0 {
                    N
                } else {
                    0.1
                }
            });

            for simultaneous in [true, false] {
                let result = leaderboard(&ItemScores::new(&scores), 0.95, simultaneous).unwrap();
                assert!(!result.ranks.better.iter().any(|&better| better));
                assert_eq!(result.stderr, array![0.0, 0.0, 0.0]);
                assert_eq!(
                    constant_scores(&result.low.view(), &result.high.view()),
                    Some(Warning::ZeroWidth {
                        reason: "the scores do not vary",
                        elements: vec![0, 1, 2],
                    })
                );
            }
        }
    }

    #[test]
    fn test_few_items() {
        let message = |n: &[usize], effective: &[usize], clustered, human| {
            few_items(n, effective, clustered, human).map(|warning| warning.to_string())
        };

        assert_eq!(message(&[300, 400], &[300, 400], false, false), None);
        assert_eq!(message(&[30, 40], &[30, 40], true, false), None);
        assert_eq!(
            message(&[100, 400], &[80, 400], false, true).unwrap(),
            "only 80 effective items with human scores for [0]; with fewer than 300, the intervals can be too narrow"
        );
        assert_eq!(
            message(&[20, 40], &[20, 10], true, false).unwrap(),
            "only 10 effective clusters for [0, 1]; with fewer than 30, the intervals can be too narrow"
        );
    }

    #[test]
    fn test_checks() {
        let good = judge();
        let error = |scores: &ItemScores| leaderboard(scores, 0.95, true).unwrap_err();
        let changed = |at: [usize; 2], value: f64| {
            let mut scores = judge();
            scores[at] = value;
            scores
        };
        let value = |message: &str| Error::Value(message.to_owned());
        let insufficient = |message: &str| Error::InsufficientData(message.to_owned().into());

        let narrow = Array2::ones((3, 7));
        let one_cluster = array![1, 1, 1, 1, 1, 1, 1, 1];
        let uneven = array![1, 1, 1, 1, 0, 1, 1, 1];
        let without_labels = Array2::from_elem((3, 8), N);

        for scores in [
            ItemScores {
                denominators: Some(narrow.view()),
                ..ItemScores::new(&good)
            },
            ItemScores {
                human: Some(narrow.view()),
                ..ItemScores::new(&good)
            },
            ItemScores {
                clusters: Some(array![1].view()),
                ..ItemScores::new(&good)
            },
        ] {
            assert_eq!(error(&scores), Error::LengthMismatch);
        }

        assert_eq!(
            error(&ItemScores::new(&changed([0, 0], f64::INFINITY))),
            value("scores must be finite; leave out the rows without a score")
        );
        assert_eq!(
            error(&ItemScores {
                denominators: Some(changed([0, 0], -1.0).view()),
                ..ItemScores::new(&good)
            }),
            value("denominators must be non-negative")
        );
        assert_eq!(
            error(&ItemScores {
                denominators: Some(Array2::zeros((3, 8)).view()),
                ..ItemScores::new(&good)
            }),
            value("every model needs a positive sum of denominators")
        );
        assert_eq!(
            error(&ItemScores {
                clusters: Some(one_cluster.view()),
                ..ItemScores::new(&good)
            }),
            insufficient("scores need at least two items, or two clusters")
        );
        assert_eq!(
            error(&ItemScores {
                clusters: Some(uneven.view()),
                ..ItemScores::new(&good)
            }),
            insufficient("every model needs scores in at least two clusters: [1]")
        );
        assert_eq!(
            error(&ItemScores::new(&array![[1.0, 0.0], [1.0, N]])),
            insufficient("every model needs scores on at least two items: [1]")
        );
        assert_eq!(
            error(&ItemScores {
                human: Some(good.view()),
                denominators: Some(good.view()),
                ..ItemScores::new(&good)
            }),
            value("judge-corrected scores need the score column, not numerator and denominator")
        );
        assert_eq!(
            error(&ItemScores {
                human: Some(without_labels.view()),
                ..ItemScores::new(&good)
            }),
            insufficient("scores need at least two items, or two clusters")
        );
        assert_eq!(
            error(&ItemScores {
                human: Some(changed([1, 4], 1.0).view()),
                ..ItemScores::new(&good)
            }),
            value("every human score needs a judge score on the same model and item")
        );
        assert_eq!(
            leaderboard(&ItemScores::new(&good), 1.0, true).unwrap_err(),
            value("confidence_level must be between 0 and 1")
        );
    }
}
