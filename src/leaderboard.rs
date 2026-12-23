use std::f64::consts::TAU;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Zip};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::checks::check_confidence_level;
use crate::error::Error;
use crate::linalg::symmetric_eigen;
use crate::utils::{fsum, ndtri, quantile};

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

/// The rank intervals from a covariance of the scores.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalRanks {
    /// Which element is clearly better than which.
    pub ranks: Ranks,
    /// The lower bounds of the per-element normal intervals.
    pub low: Array1<f64>,
    /// The upper bounds of the per-element normal intervals.
    pub high: Array1<f64>,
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
        present.sort_unstable_by(f64::total_cmp);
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

/// Checks a covariance matrix of the scores.
///
/// # Errors
///
/// Returns an error if the matrix is not elements × elements, not finite, not symmetric,
/// or not positive semi-definite.
#[allow(clippy::suboptimal_flops)]
pub fn check_covariance(scores: &ArrayView1<f64>, cov: &ArrayView2<f64>) -> Result<(), Error> {
    let n = scores.len();

    if cov.dim() != (n, n) {
        return Err(Error::Value(format!(
            "cov must be {n} x {n}, not ({}, {})",
            cov.nrows(),
            cov.ncols()
        )));
    }

    if !cov.iter().all(|value| value.is_finite()) {
        return Err(Error::Value("cov must be finite".to_owned()));
    }

    let scale = cov
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));

    if !Zip::from(cov)
        .and(&cov.t())
        .all(|&a, &b| (a - b).abs() <= 1e-12 * scale + 1e-9 * b.abs())
    {
        return Err(Error::Value("cov must be symmetric".to_owned()));
    }

    let (values, _) = symmetric_eigen(cov)?;

    if values.iter().copied().fold(0.0, f64::min) < -1e-9 * scale {
        return Err(Error::Value(
            "cov must be positive semi-definite".to_owned(),
        ));
    }

    Ok(())
}

/// Finds the rank intervals from a covariance of the scores, simulating normal deviations,
/// as `evalica.rank_intervals(scores, cov=...)` in Python, which draws from another generator.
///
/// The deviations are drawn in the order of the scores, best first, so that the order of the input
/// does not change them; the square root of the covariance comes from its eigendecomposition, as
/// `numpy.random.Generator.multivariate_normal(method="eigh")` takes it, and the normal draws
/// from the Box--Muller transform.
///
/// Box, G.E.P., Muller, M.E.: A Note on the Generation of Random Normal Deviates.
/// The Annals of Mathematical Statistics 29(2), 610--611 (1958). <https://doi.org/10.1214/aoms/1177706645>
///
/// # Errors
///
/// Returns an error if the scores are empty or not finite, the confidence level is outside (0, 1),
/// the covariance fails [`check_covariance`], or `n_simulations` is zero.
#[allow(clippy::suboptimal_flops, clippy::manual_midpoint)]
pub fn rank_covariance(
    scores: &ArrayView1<f64>,
    cov: &ArrayView2<f64>,
    confidence_level: f64,
    simultaneous: bool,
    n_simulations: usize,
    seed: Option<u64>,
) -> Result<NormalRanks, Error> {
    check_scores(scores)?;
    check_confidence_level(confidence_level)?;
    check_covariance(scores, cov)?;

    if n_simulations == 0 {
        return Err(Error::Value(
            "n_simulations must be a positive integer".to_owned(),
        ));
    }

    let n = scores.len();
    let mut by_score: Vec<usize> = (0..n).collect();
    by_score.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

    let sorted = Array2::from_shape_fn((n, n), |(i, j)| cov[[by_score[i], by_score[j]]]);
    let (values, vectors) = symmetric_eigen(&sorted.view())?;
    let roots = values.mapv(|value| value.abs().sqrt());
    let factor = &vectors * &roots;

    let mut rng: StdRng =
        seed.map_or_else(|| StdRng::from_rng(&mut rand::rng()), StdRng::seed_from_u64);
    let mut normal = Array1::zeros(n);
    let mut deviations = Array2::zeros((n_simulations, n));

    for mut draw in deviations.rows_mut() {
        for value in &mut normal {
            let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
            *value = radius * (TAU * rng.random::<f64>()).cos();
        }

        let sample = factor.dot(&normal);

        for (position, &element) in by_score.iter().enumerate() {
            draw[element] = sample[position];
        }
    }

    let variance = cov.diag();
    let pair_variance = Array2::from_shape_fn((n, n), |(i, j)| {
        variance[i] + variance[j] - 2.0 * cov[[i, j]]
    });
    let ranks = clearly_better(
        scores,
        &deviations.view(),
        Some(&pair_variance.view()),
        confidence_level,
        simultaneous,
    )?;
    let margin = variance.mapv(|value| ndtri((1.0 + confidence_level) / 2.0) * value.sqrt());

    Ok(NormalRanks {
        ranks,
        low: scores - &margin,
        high: scores + &margin,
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

    let columns = deviations.t();
    let columns = columns.as_standard_layout();
    let columns = columns.view();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
        .collect();
    let delta: Vec<f64> = pairs.iter().map(|&(i, j)| scores[i] - scores[j]).collect();
    let se = pair_variance.map_or_else(
        || pair_stderr(&columns, &pairs),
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

        for p in stepdown(&columns, &pairs, &all, &delta, &se, confidence_level) {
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

        for p in stepdown(&columns, &pairs, &mine, &delta, &se, confidence_level) {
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

/// The standard deviation of every pairwise difference, which is the same in both directions.
///
/// The rows of `columns` are the deviations of one element across the draws.
fn pair_stderr(columns: &ArrayView2<f64>, pairs: &[(usize, usize)]) -> Vec<f64> {
    let n = columns.nrows();
    let mut stderr = Array2::zeros((n, n));

    for i in 0..n {
        for j in 0..i {
            stderr[[i, j]] = difference_stderr(&columns.row(i), &columns.row(j));
            stderr[[j, i]] = stderr[[i, j]];
        }
    }

    pairs.iter().map(|&pair| stderr[pair]).collect()
}

/// The standard deviation of the difference of two elements over the draws where both are present.
///
/// The sums are exactly rounded, as in the Python reference, so that both decide alike;
/// a difference that never varies has the standard deviation 0 exactly, whatever the rounding of its mean.
#[allow(clippy::float_cmp)]
fn difference_stderr(x: &ArrayView1<f64>, y: &ArrayView1<f64>) -> f64 {
    let difference: Vec<f64> = x
        .iter()
        .zip(y)
        .map(|(a, b)| a - b)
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
}

/// The ordered pairs among `candidates` (row better than column) that are clearly apart.
///
/// A rejected pair leaves the next critical value, but its reverse stays, as it is a hypothesis of its own.
fn stepdown(
    columns: &ArrayView2<f64>,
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
        let critical = critical_value(columns, pairs, &active, se, confidence_level);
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
    columns: &ArrayView2<f64>,
    pairs: &[(usize, usize)],
    active: &[usize],
    se: &[f64],
    confidence_level: f64,
) -> f64 {
    let mut largest = Array1::from_elem(columns.ncols(), f64::NEG_INFINITY);

    for &p in active {
        let (x, y) = pairs[p];
        let stderr = se[p];

        Zip::from(&mut largest)
            .and(columns.row(x))
            .and(columns.row(y))
            .for_each(|largest, a, b| *largest = largest.max((a - b) / stderr));
    }

    let mut largest: Vec<f64> = largest
        .into_iter()
        .filter(|maximum| maximum.is_finite())
        .collect();

    if largest.is_empty() {
        return f64::NAN;
    }

    largest.sort_unstable_by(f64::total_cmp);
    quantile(&largest, confidence_level)
}

/// Chooses the pairs to compare next, as `evalica.next_pairs` in Python.
///
/// Of the `total` elements, `present` lists those with the rank intervals `rank_low` and `rank_high`;
/// with `a` elements missing, an element can rank as low as `rank_high + a`, and a missing element
/// anywhere. The undecided elements are those whose interval crosses the border between rank `top`
/// and `top + 1`. Each row of `uniforms` gives a pair of two different undecided elements, the
/// first picking `x` and the second `y`; a single undecided element meets a random other element,
/// and the first uniform decides which of them is `x`. Without undecided elements, there are no pairs.
///
/// Busa-Fekete, R., Szörényi, B., Cheng, W., Weng, P., Hüllermeier, E.: Top-k Selection based on
/// Adaptive Sampling of Noisy Preferences. Proceedings of ICML, 1094--1102 (2013).
/// <https://proceedings.mlr.press/v28/busa-fekete13.html>
///
/// # Errors
///
/// Returns an error if there are fewer than two elements, `top` is zero, `present` repeats an element
/// or names one outside `total`, the lengths do not match, the ranks do not satisfy
/// `1 <= rank_low <= rank_high <= present.len()`, or a uniform is outside [0, 1).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn next_pairs(
    total: usize,
    present: &ArrayView1<usize>,
    rank_low: &ArrayView1<usize>,
    rank_high: &ArrayView1<usize>,
    top: usize,
    uniforms: &ArrayView2<f64>,
) -> Result<(Vec<usize>, Vec<usize>), Error> {
    let n = present.len();

    if total < 2 {
        return Err(Error::Value(
            "index must have at least two elements".to_owned(),
        ));
    }

    if top == 0 {
        return Err(Error::Value("top must be a positive integer".to_owned()));
    }

    if rank_low.len() != n || rank_high.len() != n || uniforms.ncols() != 2 {
        return Err(Error::LengthMismatch);
    }

    if present.iter().any(|&element| element >= total) {
        return Err(Error::IndexOutOfRange);
    }

    let mut low = vec![1; total];
    let mut high = vec![total; total];
    let mut seen = vec![false; total];

    for (k, &element) in present.iter().enumerate() {
        if std::mem::replace(&mut seen[element], true) {
            return Err(Error::Value("index must have unique labels".to_owned()));
        }

        if !(1 <= rank_low[k] && rank_low[k] <= rank_high[k] && rank_high[k] <= n) {
            return Err(Error::Value(format!(
                "rank_low and rank_high must satisfy 1 <= rank_low <= rank_high <= {n}"
            )));
        }

        low[element] = rank_low[k];
        high[element] = rank_high[k] + (total - n);
    }

    if !uniforms.iter().all(|value| (0.0..1.0).contains(value)) {
        return Err(Error::Value("uniforms must be in [0, 1)".to_owned()));
    }

    let undecided: Vec<usize> = (0..total)
        .filter(|&element| low[element] <= top && top < high[element])
        .collect();
    let mut xs = Vec::with_capacity(uniforms.nrows());
    let mut ys = Vec::with_capacity(uniforms.nrows());

    match undecided[..] {
        [] => {}
        [x] => {
            for draw in uniforms.rows() {
                let y = (draw[1] * (total - 1) as f64) as usize;
                let y = y + usize::from(y >= x);
                let (x, y) = if draw[0] < 0.5 { (x, y) } else { (y, x) };
                xs.push(x);
                ys.push(y);
            }
        }
        _ => {
            let count = undecided.len();

            for draw in uniforms.rows() {
                let i = (draw[0] * count as f64) as usize;
                let j = (draw[1] * (count - 1) as f64) as usize;
                xs.push(undecided[i]);
                ys.push(undecided[j + usize::from(j >= i)]);
            }
        }
    }

    Ok((xs, ys))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_rank_covariance() {
        let scores = array![3.0, 2.9, 1.0, 0.0, -0.2];
        let cov = array![
            [0.04, 0.01, 0.0, 0.0, 0.0],
            [0.01, 0.04, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.04, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.04, 0.02],
            [0.0, 0.0, 0.0, 0.02, 0.04]
        ];

        for simultaneous in [true, false] {
            let result = rank_covariance(
                &scores.view(),
                &cov.view(),
                0.95,
                simultaneous,
                10_000,
                Some(0),
            )
            .unwrap();
            assert_eq!(result.ranks.n_better, array![0, 0, 2, 3, 3]);
            assert_eq!(result.ranks.n_worse, array![3, 3, 2, 0, 0]);
            assert!((result.low[0] - 2.608_007_203_091_989).abs() < 1e-12);
            assert!((result.high[4] - 0.191_992_796_908_010_8).abs() < 1e-12);
        }

        let reversed = scores.slice(ndarray::s![..;-1]).to_owned();
        let flipped = cov.slice(ndarray::s![..;-1, ..;-1]).to_owned();
        let a = rank_covariance(&scores.view(), &cov.view(), 0.95, true, 100, Some(7)).unwrap();
        let b =
            rank_covariance(&reversed.view(), &flipped.view(), 0.95, true, 100, Some(7)).unwrap();
        assert_eq!(
            a.ranks.n_better.to_vec(),
            b.ranks.n_better.iter().rev().copied().collect::<Vec<_>>()
        );

        let check = |cov: Array2<f64>, message: &str| {
            let error = rank_covariance(
                &array![1.0, 0.0].view(),
                &cov.view(),
                0.95,
                true,
                10,
                Some(0),
            )
            .unwrap_err();
            assert_eq!(error, Error::Value(message.to_owned()));
        };
        check(Array2::zeros((2, 3)), "cov must be 2 x 2, not (2, 3)");
        check(array![[1.0, f64::NAN], [0.0, 1.0]], "cov must be finite");
        check(array![[1.0, 0.5], [0.0, 1.0]], "cov must be symmetric");
        check(
            array![[1.0, 2.0], [2.0, 1.0]],
            "cov must be positive semi-definite",
        );
        assert_eq!(
            rank_covariance(
                &array![1.0, 0.0].view(),
                &Array2::eye(2).view(),
                0.95,
                true,
                0,
                None
            )
            .unwrap_err(),
            Error::Value("n_simulations must be a positive integer".to_owned())
        );
    }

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
