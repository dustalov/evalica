use ndarray::{ArrayView1, ArrayView2};
use num_traits::Float;

use crate::alpha::n_disagreeing;
use crate::counting::one_sided_pairs;
use crate::error::Error;
use crate::leaderboard::ROUNDING;
use crate::method::{Comparisons, TIE_WEIGHT};
use crate::utils::{Compared, compared};
use crate::warning::Warning;

/// With fewer effective clusters, the intervals can be too narrow (Cameron and Miller, 2015, Section VI).
///
/// They give no exact limit: few means fewer than 20 to 50 clusters, and 30 lies in this range.
/// Without clusters, every comparison is its own.
pub const FEW_CLUSTERS: usize = 30;

/// With fewer items, the intervals of a leaderboard can be too narrow.
///
/// Bowyer et al. (2025), <https://arxiv.org/abs/2503.01747>: no normal intervals in the evaluation of language models
/// with fewer than a few hundred items.
pub const FEW_ITEMS: usize = 300;

/// Disagreeing units below which the interval of alpha is unreliable.
///
/// Textbooks ask for five or ten cases before they take a proportion as normal, which is no guarantee
/// (Brown et al., 2001, <https://doi.org/10.1214/ss/1009213286>).
pub const FEW_DISAGREEMENTS: usize = 10;

/// With fewer draws, the intervals can be too narrow.
///
/// A standard error very seldom needs more than 200 draws (Efron and Tibshirani, 1993, p. 52). A percentile
/// interval from B perfect draws covers (B - 1) / (B + 1) of its level on average, so with ten draws beyond
/// the level, it misses at most a fifth more often than it should.
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn few_draws(confidence_level: f64) -> usize {
    let beyond = (10.0 / (1.0 - confidence_level) * 1e6).round() / 1e6;
    (beyond.ceil() as usize).max(200)
}

/// Warns when elements are compared with themselves, which every method leaves out.
#[must_use]
pub fn self_comparisons(comparisons: &Comparisons) -> Option<Warning> {
    let weights = comparisons.weights();
    let counted = || {
        comparisons
            .xs
            .iter()
            .zip(&comparisons.ys)
            .zip(&weights)
            .filter(|&(_, &weight)| weight > 0.0)
    };
    let count = counted().filter(|&((x, y), _)| x == y).count();

    (count > 0).then(|| Warning::SelfComparison {
        count,
        total: counted().count(),
    })
}

/// Warns when one element won every comparison of a pair, so that its win rate seems to have no variance.
///
/// # Errors
///
/// Returns an error if the inputs have mismatching lengths, an element is out of range, or a weight is invalid.
pub fn one_sided(comparisons: &Comparisons) -> Result<Option<Warning>, Error> {
    let Compared {
        wins,
        ties,
        present,
    } = compared(
        &comparisons.xs,
        &comparisons.ys,
        &comparisons.winners,
        &comparisons.weights().view(),
        comparisons.total,
        comparisons.win_weight,
        comparisons.tie_weight.unwrap_or(TIE_WEIGHT),
    )?;
    let elements: Vec<usize> = (0..comparisons.total).filter(|&i| present[i]).collect();
    let pairs: Vec<(usize, usize)> = one_sided_pairs(&(&wins + &ties).view())
        .into_iter()
        .map(|(better, worse)| (elements[better], elements[worse]))
        .collect();

    Ok((!pairs.is_empty()).then_some(Warning::OneSidedPairs { pairs }))
}

/// Warns when some models have fewer than [`FEW_ITEMS`] items, or [`FEW_CLUSTERS`] effective clusters of them.
///
/// The numbers are the `n_clusters` and the `effective_clusters` of a [`crate::scores::Leaderboard`]; `clustered` and
/// `human` say whether its scores had clusters and human scores.
#[must_use]
pub fn few_items(
    n_clusters: &[usize],
    effective: &[usize],
    clustered: bool,
    human: bool,
) -> Option<Warning> {
    let threshold = if clustered { FEW_CLUSTERS } else { FEW_ITEMS };
    let few: Vec<usize> = (0..effective.len())
        .filter(|&model| effective[model] < threshold)
        .collect();
    let uneven = few
        .iter()
        .any(|&model| effective[model] < n_clusters[model]);
    let count = few.iter().map(|&model| effective[model]).min()?;

    Some(Warning::SmallSample {
        count,
        threshold,
        unit: match (clustered, uneven, human) {
            (true, true, true) => "effective clusters with human scores",
            (true, true, false) => "effective clusters",
            (true, false, true) => "clusters with human scores",
            (true, false, false) => "clusters",
            (false, true, true) => "effective items with human scores",
            (false, true, false) => "effective items",
            (false, false, true) => "items with human scores",
            (false, false, false) => "items",
        },
        elements: few,
    })
}

/// Warns when the scores of some models do not vary, so that their intervals have no width; `low` and `high`
/// are those of a [`crate::scores::Leaderboard`].
#[must_use]
pub fn constant_scores(low: &ArrayView1<f64>, high: &ArrayView1<f64>) -> Option<Warning> {
    let elements: Vec<usize> = (0..low.len())
        .filter(|&model| {
            high[model] - low[model] <= ROUNDING * low[model].abs().max(high[model].abs())
        })
        .collect();

    (!elements.is_empty()).then_some(Warning::ZeroWidth {
        reason: "the scores do not vary",
        elements,
    })
}

/// Warns when there are fewer than [`FEW_CLUSTERS`] units with two or more ratings, or effective clusters of them;
/// see [`crate::alpha::effective_clusters`].
#[must_use]
pub fn few_units(n_units: usize, effective: usize, clustered: bool) -> Option<Warning> {
    (effective < FEW_CLUSTERS).then(|| Warning::SmallSample {
        count: effective,
        threshold: FEW_CLUSTERS,
        unit: match (clustered, effective < n_units) {
            (true, true) => "effective clusters",
            (true, false) => "clusters",
            (false, _) => "units with two or more ratings",
        },
        elements: Vec::new(),
    })
}

/// Warns when the raters disagree, but in fewer than [`FEW_DISAGREEMENTS`] units, or clusters of them.
#[must_use]
pub fn few_disagreements(
    matrix_indices: &ArrayView2<i64>,
    groups: &[usize],
    clustered: bool,
) -> Option<Warning> {
    let count = n_disagreeing(matrix_indices, groups);

    (1..FEW_DISAGREEMENTS)
        .contains(&count)
        .then_some(Warning::FewDisagreements {
            count,
            threshold: FEW_DISAGREEMENTS,
            unit: if clustered { "clusters" } else { "units" },
        })
}

/// Checks that all the inputs have the same length.
pub(crate) fn check_lengths<const N: usize>(lengths: [usize; N]) -> Result<(), Error> {
    if lengths.iter().all(|&length| length == lengths[0]) {
        Ok(())
    } else {
        Err(Error::LengthMismatch)
    }
}

/// Checks that every element is below their total number.
pub(crate) fn check_elements(elements: &ArrayView1<usize>, total: usize) -> Result<(), Error> {
    if elements.iter().all(|&element| element < total) {
        Ok(())
    } else {
        Err(Error::IndexOutOfRange)
    }
}

/// Whether a value is finite and non-negative, as every weight must be.
pub fn is_non_negative<A: Float>(value: A) -> bool {
    value.is_finite() && value >= A::zero()
}

/// Checks that every weight is finite and non-negative.
pub(crate) fn check_weights<A: Float>(weights: &ArrayView1<A>) -> Result<(), Error> {
    if weights.iter().all(|&weight| is_non_negative(weight)) {
        Ok(())
    } else {
        Err(Error::InvalidWeight)
    }
}

/// Checks that an option is finite and non-negative.
///
/// # Errors
///
/// Returns an error naming the option if it is negative or not finite.
pub fn check_non_negative<A: Float>(name: &str, value: A) -> Result<(), Error> {
    if is_non_negative(value) {
        Ok(())
    } else {
        Err(Error::Value(format!(
            "{name} must be finite and non-negative"
        )))
    }
}

/// Checks that the convergence tolerance is finite and positive.
///
/// # Errors
///
/// Returns an error if the tolerance is not positive or not finite.
pub fn check_tolerance<A: Float>(tolerance: A) -> Result<(), Error> {
    if tolerance.is_finite() && tolerance > A::zero() {
        Ok(())
    } else {
        Err(Error::Value(
            "tolerance must be finite and positive".to_owned(),
        ))
    }
}

/// Checks that the damping factor is between 0 and 1.
///
/// # Errors
///
/// Returns an error if the damping factor is outside [0, 1] or not a number.
pub fn check_damping(damping: f64) -> Result<(), Error> {
    if (0.0..=1.0).contains(&damping) {
        Ok(())
    } else {
        Err(Error::Value("damping must be between 0 and 1".to_owned()))
    }
}

/// Checks that the confidence level is strictly between 0 and 1.
///
/// # Errors
///
/// Returns an error if the confidence level is outside (0, 1) or not a number.
pub fn check_confidence_level(confidence_level: f64) -> Result<(), Error> {
    if confidence_level > 0.0 && confidence_level < 1.0 {
        Ok(())
    } else {
        Err(Error::Value(
            "confidence_level must be between 0 and 1".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use crate::Winner;
    use crate::method::Comparisons;
    use crate::warning::Warning;

    use super::self_comparisons;

    #[test]
    fn test_self_comparisons() {
        let (xs, ys) = ([0, 1, 0, 1, 1], [1, 0, 0, 1, 1]);
        let comparisons = Comparisons {
            weights: Some((&[1.0, 1.0, 2.0, 1.0, 0.0]).into()),
            ..Comparisons::new(&xs, &ys, &[Winner::X; 5], 2)
        };

        assert_eq!(
            self_comparisons(&comparisons),
            Some(Warning::SelfComparison { count: 2, total: 4 })
        );
        assert_eq!(
            self_comparisons(&Comparisons::new(&xs[..2], &ys[..2], &[Winner::X; 2], 2)),
            None
        );
    }
}
