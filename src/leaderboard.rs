use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::checks::check_confidence_level;
use crate::error::Error;
use crate::utils::{fsum, quantile};

/// Which element is clearly better than which.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ranks {
    /// Whether element `i` is clearly better than element `j` at `[[i, j]]`.
    pub better: Array2<bool>,
    /// The number of elements clearly better than each element; its best rank is one more.
    pub n_better: Array1<usize>,
    /// The number of elements clearly worse than each element; its worst rank is the total minus this.
    pub n_worse: Array1<usize>,
}

/// The rank intervals from bootstrap draws.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawRanks {
    /// Which element is clearly better than which.
    pub ranks: Ranks,
    /// The lower bounds of the per-element percentile intervals.
    pub low: Array1<f64>,
    /// The upper bounds of the per-element percentile intervals.
    pub high: Array1<f64>,
    /// The share of the draws without a score for each element.
    pub missing: Array1<f64>,
}

fn check_scores(scores: &ArrayView1<f64>) -> Result<(), Error> {
    if scores.is_empty() {
        return Err(Error::Value("scores must not be empty".to_owned()));
    }

    if !scores.iter().all(|score| score.is_finite()) {
        return Err(Error::Value("scores must be finite".to_owned()));
    }

    Ok(())
}

/// Checks bootstrap draws (resamples × elements) against the scores.
///
/// # Errors
///
/// Returns an error if the shape does not match, a draw is infinite, or an element has fewer than two draws.
pub fn check_draws(scores: &ArrayView1<f64>, draws: &ArrayView2<f64>) -> Result<(), Error> {
    if draws.ncols() != scores.len() {
        return Err(Error::Value(format!(
            "draws must be resamples x {} elements, not ({}, {})",
            scores.len(),
            draws.nrows(),
            draws.ncols()
        )));
    }

    if draws.iter().any(|draw| draw.is_infinite()) {
        return Err(Error::Value(
            "draws must be finite or NaN for missing".to_owned(),
        ));
    }

    let few: Vec<usize> = draws
        .axis_iter(Axis(1))
        .enumerate()
        .filter(|(_, column)| column.iter().filter(|draw| !draw.is_nan()).count() < 2)
        .map(|(element, _)| element)
        .collect();

    if !few.is_empty() {
        return Err(Error::Value(format!(
            "every element needs at least two draws: {few:?}"
        )));
    }

    Ok(())
}

/// Finds the rank intervals from bootstrap draws (resamples × elements), with NaN for a missing draw.
///
/// A pair is compared only on the draws where both elements are present.
///
/// # Errors
///
/// Returns an error if the scores are empty or not finite, the confidence level is outside (0, 1),
/// or the draws fail [`check_draws`].
pub fn rank_draws(
    scores: &ArrayView1<f64>,
    draws: &ArrayView2<f64>,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<DrawRanks, Error> {
    check_scores(scores)?;
    check_confidence_level(confidence_level)?;
    check_draws(scores, draws)?;

    let deviations = draws - scores;
    let ranks = clearly_better(
        scores,
        &deviations.view(),
        None,
        confidence_level,
        simultaneous,
    )?;
    let tail = (1.0 - confidence_level) / 2.0;
    let mut low = Array1::zeros(scores.len());
    let mut high = Array1::zeros(scores.len());
    let mut missing = Array1::zeros(scores.len());

    for (element, column) in draws.axis_iter(Axis(1)).enumerate() {
        let mut present: Vec<f64> = column
            .iter()
            .copied()
            .filter(|draw| !draw.is_nan())
            .collect();
        present.sort_by(f64::total_cmp);
        low[element] = quantile(&present, tail);
        high[element] = quantile(&present, 1.0 - tail);
        missing[element] = (column.len() - present.len()) as f64 / column.len() as f64;
    }

    Ok(DrawRanks {
        ranks,
        low,
        high,
        missing,
    })
}

/// Decides which element is clearly better than which.
///
/// Element `i` is clearly better than `j` when `scores[i] - scores[j]` stays positive in simultaneous
/// confidence intervals for all the differences, refined step by step. The deviations of the scores
/// (draws × elements, NaN for missing) give the joint distribution of the differences; `pair_variance`,
/// when given, gives their variances, and otherwise they come from the deviations.
/// With `simultaneous`, the ranks hold for all the elements at once; otherwise each element is tested
/// alone, and a pair counts as better only when the tests of both elements agree.
///
/// Mogstad, M., Romano, J.P., Shaikh, A.M., Wilhelm, D.: Inference for Ranks with Applications
/// to Mobility across Neighbourhoods and Academic Achievement across Countries.
/// The Review of Economic Studies 91(1), 476--518 (2024). <https://doi.org/10.1093/restud/rdad006>
///
/// # Errors
///
/// Returns an error if the scores are empty or not finite, the shapes do not match,
/// or the confidence level is outside (0, 1).
pub fn clearly_better(
    scores: &ArrayView1<f64>,
    deviations: &ArrayView2<f64>,
    pair_variance: Option<&ArrayView2<f64>>,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<Ranks, Error> {
    check_scores(scores)?;
    check_confidence_level(confidence_level)?;

    let n = scores.len();

    if deviations.ncols() != n || pair_variance.is_some_and(|matrix| matrix.dim() != (n, n)) {
        return Err(Error::LengthMismatch);
    }

    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
        .collect();
    let delta: Vec<f64> = pairs.iter().map(|&(i, j)| scores[i] - scores[j]).collect();
    let se = pair_variance.map_or_else(
        || pair_stderr(deviations, &pairs),
        |matrix| {
            pairs
                .iter()
                .map(|&(i, j)| matrix[(i, j)].max(0.0).sqrt())
                .collect()
        },
    );

    let mut better = Array2::from_elem((n, n), false);

    if simultaneous {
        let all: Vec<usize> = (0..pairs.len()).collect();

        for p in stepdown(deviations, &pairs, &all, &delta, &se, confidence_level) {
            better[pairs[p]] = true;
        }

        let n_better = better.map_axis(Axis(0), |column| column.iter().filter(|&&b| b).count());
        let n_worse = better.map_axis(Axis(1), |row| row.iter().filter(|&&b| b).count());

        return Ok(Ranks {
            better,
            n_better,
            n_worse,
        });
    }

    let mut votes = Array2::<u8>::zeros((n, n));
    let mut n_better = Array1::zeros(n);
    let mut n_worse = Array1::zeros(n);

    for k in 0..n {
        let mine: Vec<usize> = (0..pairs.len())
            .filter(|&p| pairs[p].0 == k || pairs[p].1 == k)
            .collect();

        for p in stepdown(deviations, &pairs, &mine, &delta, &se, confidence_level) {
            let (winner, loser) = pairs[p];
            votes[[winner, loser]] += 1;
            n_better[k] += usize::from(loser == k);
            n_worse[k] += usize::from(winner == k);
        }
    }

    better.zip_mut_with(&votes, |b, &v| *b = v == 2);

    Ok(Ranks {
        better,
        n_better,
        n_worse,
    })
}

/// The standard deviation of every pairwise difference over the draws where both elements are present.
///
/// The sums are exactly rounded, as in the Python reference, so that both decide alike;
/// a difference that never varies has the standard deviation 0 exactly, whatever the rounding of its mean.
#[allow(clippy::float_cmp)]
fn pair_stderr(deviations: &ArrayView2<f64>, pairs: &[(usize, usize)]) -> Vec<f64> {
    pairs
        .iter()
        .map(|&(i, j)| {
            let difference: Vec<f64> = deviations
                .rows()
                .into_iter()
                .map(|draw| draw[i] - draw[j])
                .filter(|difference| !difference.is_nan())
                .collect();

            if difference.len() < 2 {
                return f64::NAN;
            }

            let lowest = difference.iter().copied().fold(f64::INFINITY, f64::min);
            let highest = difference.iter().copied().fold(f64::NEG_INFINITY, f64::max);

            if lowest == highest {
                return 0.0;
            }

            let count = difference.len() as f64;
            let mean = fsum(difference.iter().copied()) / count;
            (fsum(difference.iter().map(|value| (value - mean).powi(2))) / (count - 1.0)).sqrt()
        })
        .collect()
}

/// The ordered pairs among `candidates` (row better than column) that are clearly apart.
///
/// A rejected pair leaves the next critical value, but its reverse stays, as it is a hypothesis of its own.
fn stepdown(
    deviations: &ArrayView2<f64>,
    pairs: &[(usize, usize)],
    candidates: &[usize],
    delta: &[f64],
    se: &[f64],
    confidence_level: f64,
) -> Vec<usize> {
    let mut rejected: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&p| se[p] == 0.0 && delta[p] > 0.0)
        .collect();
    let mut active: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&p| se[p] > 0.0)
        .collect();

    while !active.is_empty() {
        let critical = critical_value(deviations, pairs, &active, se, confidence_level);
        let (new, rest): (Vec<usize>, Vec<usize>) =
            active.iter().partition(|&&p| delta[p] > critical * se[p]);

        if new.is_empty() {
            break;
        }

        rejected.extend(new);
        active = rest;
    }

    rejected.sort_unstable();
    rejected
}

/// The quantile of the largest standardised deviation of the active differences across the draws.
fn critical_value(
    deviations: &ArrayView2<f64>,
    pairs: &[(usize, usize)],
    active: &[usize],
    se: &[f64],
    confidence_level: f64,
) -> f64 {
    let mut largest: Vec<f64> = deviations
        .rows()
        .into_iter()
        .map(|draw| {
            active
                .iter()
                .map(|&p| (draw[pairs[p].0] - draw[pairs[p].1]) / se[p])
                .filter(|standardised| !standardised.is_nan())
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .filter(|maximum| maximum.is_finite())
        .collect();

    if largest.is_empty() {
        return f64::NAN;
    }

    largest.sort_by(f64::total_cmp);
    quantile(&largest, confidence_level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_far_apart_scores_are_ordered() {
        let scores = array![3.0, 0.0, -3.0];
        let deviations = array![
            [0.1, -0.1, 0.0],
            [-0.1, 0.1, 0.1],
            [0.0, 0.0, -0.1],
            [0.05, -0.05, 0.05]
        ];

        for simultaneous in [true, false] {
            let ranks =
                clearly_better(&scores.view(), &deviations.view(), None, 0.95, simultaneous)
                    .unwrap();

            assert_eq!(ranks.n_better, array![0, 1, 2]);
            assert_eq!(ranks.n_worse, array![2, 1, 0]);
            assert!(ranks.better[[0, 2]] && !ranks.better[[2, 0]]);
        }
    }

    #[test]
    fn test_overlapping_scores_are_tied() {
        let scores = array![0.1, 0.0];
        let deviations = array![[1.0, -1.0], [-1.0, 1.0], [0.5, 0.0], [0.0, 0.5]];
        let ranks = clearly_better(&scores.view(), &deviations.view(), None, 0.95, true).unwrap();

        assert_eq!(ranks.n_better, array![0, 0]);
        assert_eq!(ranks.n_worse, array![0, 0]);
    }

    #[test]
    fn test_pair_variance() {
        let scores = array![1.0, 0.0];
        let deviations = array![[0.01, 0.0], [-0.01, 0.0], [0.0, 0.01]];
        let variance = array![[1e-4, 0.0], [0.0, 1e-4]];
        let ranks = clearly_better(
            &scores.view(),
            &deviations.view(),
            Some(&variance.view()),
            0.95,
            true,
        )
        .unwrap();

        assert!(ranks.better[[0, 1]]);
    }

    #[test]
    fn test_draws() {
        let scores = array![1.0, 0.0];
        let draws = array![[1.1, f64::NAN], [0.9, 0.1], [1.0, -0.1], [1.05, 0.0]];
        let result = rank_draws(&scores.view(), &draws.view(), 0.95, true).unwrap();

        assert_eq!(result.missing, array![0.0, 0.25]);
        assert!(result.low[0] < 1.0 && 1.0 < result.high[0]);
        assert!(result.ranks.better[[0, 1]]);
    }

    #[test]
    fn test_checks() {
        let scores = array![1.0, 0.0];
        let value = |message: &str| Error::Value(message.to_owned());

        assert_eq!(
            rank_draws(&scores.view(), &array![[1.0, 0.0, 0.0]].view(), 0.95, true).unwrap_err(),
            value("draws must be resamples x 2 elements, not (1, 3)")
        );
        assert_eq!(
            rank_draws(
                &scores.view(),
                &array![[1.0, f64::INFINITY], [1.0, 0.0]].view(),
                0.95,
                true
            )
            .unwrap_err(),
            value("draws must be finite or NaN for missing")
        );
        assert_eq!(
            rank_draws(
                &scores.view(),
                &array![[1.0, f64::NAN], [1.0, 0.0]].view(),
                0.95,
                true
            )
            .unwrap_err(),
            value("every element needs at least two draws: [1]")
        );
        assert_eq!(
            rank_draws(
                &array![f64::NAN].view(),
                &array![[1.0], [1.0]].view(),
                0.95,
                true
            )
            .unwrap_err(),
            value("scores must be finite")
        );
        assert_eq!(
            rank_draws(
                &scores.view(),
                &array![[1.0, 0.0], [1.0, 0.0]].view(),
                1.0,
                true
            )
            .unwrap_err(),
            value("confidence_level must be between 0 and 1")
        );
    }
}
