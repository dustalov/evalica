use std::collections::HashMap;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Zip};

use crate::checks::check_confidence_level;
use crate::error::Error;
use crate::linalg::is_positive_definite;
use crate::method::Interval;
use crate::utils::{fsum, ndtri, student_quantile};

/// A standard error this small, relative to the scores or their own standard errors, is a rounding error.
pub(crate) const ROUNDING: f64 = 1e-12;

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
pub struct CovarianceRanks {
    /// Which element is clearly better than which.
    pub ranks: Ranks,
    /// The lower bounds of the per-element intervals.
    pub low: Array1<f64>,
    /// The upper bounds of the per-element intervals.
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

/// The number of clusters of every difference, and of every element on the diagonal, infinite when not known,
/// from one number for all, one per element, or one per difference, row-major.
fn cluster_counts(n_clusters: Option<&[usize]>, n: usize) -> Result<Array2<f64>, Error> {
    let Some(counts) = n_clusters else {
        return Ok(Array2::from_elem((n, n), f64::INFINITY));
    };

    if ![1, n, n * n].contains(&counts.len()) {
        return Err(Error::Value(format!(
            "n_clusters must be one number, or have {n} or {n} x {n} values, not ({},)",
            counts.len()
        )));
    }

    if counts.iter().any(|&count| count < 2) {
        return Err(Error::Value(
            "n_clusters must be whole numbers of at least 2".to_owned(),
        ));
    }

    let counts = Array2::from_shape_fn((n, n), |(i, j)| {
        if counts.len() == n * n {
            counts[i * n + j]
        } else {
            // Derrick et al. (2016), <https://doi.org/10.20982/tqmp.12.1.p030>: the variances of two independent
            // scores add up, so their difference never has fewer effective clusters, nor degrees of freedom,
            // than the score with fewer.
            counts[i % counts.len()].min(counts[j % counts.len()])
        }
    });

    if counts != counts.t() {
        return Err(Error::Value("n_clusters must be symmetric".to_owned()));
    }

    Ok(counts.mapv(|count| count as f64))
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
/// A pair is compared only on the draws where both elements are present. `n_clusters` is the number of clusters,
/// or of comparisons without clusters, that the resamples draw from, as in [`rank_covariance`].
///
/// The t-test of a pair has the smallest of the numbers of draws and clusters minus 1 degrees of freedom,
/// after `degf` of the R package survey: the rank of the matrix of resampling weights minus 1.
///
/// Lumley, T.: Analysis of Complex Survey Samples. Journal of Statistical Software 9(8), 1--19 (2004).
/// <https://doi.org/10.18637/jss.v009.i08>
///
/// # Errors
///
/// Returns an error if the scores are empty or not finite, the confidence level is outside (0, 1),
/// the draws fail [`check_draws`], or `n_clusters` has a number below 2 or the wrong length.
pub fn rank_draws(
    scores: &ArrayView1<f64>,
    draws: &ArrayView2<f64>,
    n_clusters: Option<&[usize]>,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<DrawRanks, Error> {
    check_scores(scores)?;
    check_confidence_level(confidence_level)?;
    check_draws(scores, draws)?;

    let counts = cluster_counts(n_clusters, scores.len())?;
    let deviations = draws - scores;
    let (stderr, common) = pair_stderr(scores, &deviations.t().as_standard_layout().view());
    let degrees = Array2::from_shape_fn(common.dim(), |(i, j)| {
        counts[[i, j]].min(common[[i, j]]) - 1.0
    });
    let ranks = clearly_better(scores, &stderr, &degrees, confidence_level, simultaneous);
    let mut low = Array1::zeros(scores.len());
    let mut high = Array1::zeros(scores.len());
    let mut missing = Array1::zeros(scores.len());

    for (element, column) in draws.axis_iter(Axis(1)).enumerate() {
        // `check_draws` leaves at least two draws of every element.
        if let Some(interval) = Interval::percentile(column.iter().copied(), confidence_level) {
            low[element] = interval.low;
            high[element] = interval.high;
        }

        missing[element] =
            column.iter().filter(|draw| draw.is_nan()).count() as f64 / column.len() as f64;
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

    // The eigenvalues of A + cI are those of A plus c, so none of A is below -c when A + cI is positive definite.
    let scale = if scale > 0.0 { scale } else { 1.0 };
    let shifted = cov / scale + Array2::<f64>::eye(n) * 1e-9;

    if !is_positive_definite(&shifted.view()) {
        return Err(Error::Value(
            "cov must be positive semi-definite".to_owned(),
        ));
    }

    Ok(())
}

/// Finds the rank intervals from a covariance of the scores, as `evalica.rank_intervals(scores, cov=...)` in Python.
///
/// `n_clusters` is the number of independent clusters behind the covariance: one for all the elements, one
/// per element, or a row-major matrix with one per difference and those of the elements on the diagonal, such as
/// `effective_clusters` of [`crate::covariance::Covariance`]; every item or comparison without a cluster is its own.
/// The t-test of a pair has the number of its difference, or the smaller of those of its elements, minus 1 degrees
/// of freedom, and without the numbers, it is normal. A difference whose estimated standard error is 0 has no t-test and
/// gives no claim.
///
/// Every ordered pair of elements gets a one-sided t-test of whether the first is better than the second, and
/// the correction of Holm (1979) keeps the probability of any false claim below `1 - confidence_level`, whatever
/// the dependence between the tests; the t-tests themselves are approximate, and so is this level.
/// Mogstad et al. (2024) turn such claims into rank intervals, and Bazylik et al. (2024, Theorem 2.1 and
/// Algorithm 2.1) prove that any tests with that property give valid ones.
/// With `simultaneous`, the ranks hold for all the elements at once; otherwise the pairs of each element are
/// corrected alone, and a pair counts as better only when the tests of both elements agree.
///
/// Holm, S.: A Simple Sequentially Rejective Multiple Test Procedure.
/// Scandinavian Journal of Statistics 6(2), 65--70 (1979). <https://www.jstor.org/stable/4615733>
///
/// Mogstad, M., Romano, J.P., Shaikh, A.M., Wilhelm, D.: Inference for Ranks with Applications
/// to Mobility across Neighbourhoods and Academic Achievement across Countries.
/// The Review of Economic Studies 91(1), 476--518 (2024). <https://doi.org/10.1093/restud/rdad006>
///
/// Bazylik, S., Mogstad, M., Romano, J.P., Shaikh, A.M., Wilhelm, D.: Finite- and Large-Sample Inference
/// for Ranks using Multinomial Data with an Application to Ranking Political Parties (2024).
/// <https://arxiv.org/abs/2402.00192>
///
/// Cameron, A.C., Miller, D.L.: A Practitioner's Guide to Cluster-Robust Inference.
/// Journal of Human Resources 50(2), 317--372 (2015). <https://doi.org/10.3368/jhr.50.2.317>
///
/// # Errors
///
/// Returns an error if the scores are empty or not finite, the confidence level is outside (0, 1),
/// the covariance fails [`check_covariance`], or `n_clusters` has a number below 2 or the wrong length.
pub fn rank_covariance(
    scores: &ArrayView1<f64>,
    cov: &ArrayView2<f64>,
    n_clusters: Option<&[usize]>,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<CovarianceRanks, Error> {
    check_scores(scores)?;
    check_confidence_level(confidence_level)?;
    check_covariance(scores, cov)?;
    let refused = |_, _| false;
    rank_checked_covariance(
        scores,
        cov,
        n_clusters,
        refused,
        confidence_level,
        simultaneous,
    )
}

/// Finds the rank intervals as [`rank_covariance`], but leaves the scores, the covariance and the level unchecked:
/// Python has already checked them, and the check of the covariance costs more than all the rest.
/// The `refused` pairs have no t-test, so there are no claims about them.
pub(crate) fn rank_checked_covariance(
    scores: &ArrayView1<f64>,
    cov: &ArrayView2<f64>,
    n_clusters: Option<&[usize]>,
    refused: impl Fn(usize, usize) -> bool,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<CovarianceRanks, Error> {
    let n = scores.len();
    let counts = cluster_counts(n_clusters, n)?;
    let variance = cov.diag();
    let stderr = Array2::from_shape_fn((n, n), |(i, j)| {
        let sum = variance[i] + variance[j];
        let square = sum - 2.0 * cov[[i, j]];

        if square > ROUNDING * sum && !refused(i, j) {
            square.sqrt()
        } else {
            0.0
        }
    });
    let degrees = &counts - 1.0;
    let ranks = clearly_better(scores, &stderr, &degrees, confidence_level, simultaneous);
    // Cameron and Miller (2015), Section VI: Student's t with C - 1 degrees of freedom.
    let margin = Zip::from(counts.diag())
        .and(&variance)
        .map_collect(|&count, &v| {
            critical_value(count - 1.0, (1.0 - confidence_level) / 2.0) * v.max(0.0).sqrt()
        });

    Ok(CovarianceRanks {
        ranks,
        low: scores - &margin,
        high: scores + &margin,
    })
}

/// Decides which element is clearly better than which from the standard errors and the degrees of freedom
/// of the pairwise differences.
fn clearly_better(
    scores: &ArrayView1<f64>,
    stderr: &Array2<f64>,
    degrees: &Array2<f64>,
    confidence_level: f64,
    simultaneous: bool,
) -> Ranks {
    let n = scores.len();
    let mut better = Array2::from_elem((n, n), false);
    let tests = Tests {
        scores,
        stderr,
        degrees,
        confidence_level,
    };

    if simultaneous {
        // Mogstad et al. (2024), Section 3.3: all the ordered pairs form one family for all the ranks at once.
        let pairs = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)));

        for pair in tests.holm(pairs) {
            better[pair] = true;
        }

        let n_better = better.map_axis(Axis(0), |column| column.iter().filter(|&&b| b).count());
        let n_worse = better.map_axis(Axis(1), |row| row.iter().filter(|&&b| b).count());

        return Ranks {
            better,
            n_better,
            n_worse,
        };
    }

    let mut votes = Array2::<u8>::zeros((n, n));
    let mut n_better = Array1::zeros(n);
    let mut n_worse = Array1::zeros(n);

    for k in 0..n {
        // Mogstad et al. (2024), Section 3.2: the ordered pairs of one element form the family for its rank.
        let pairs = (0..n)
            .filter(|&other| other != k)
            .flat_map(|other| [(k, other), (other, k)]);

        for (winner, loser) in tests.holm(pairs) {
            votes[[winner, loser]] += 1;
            n_better[k] += usize::from(loser == k);
            n_worse[k] += usize::from(winner == k);
        }
    }

    better.zip_mut_with(&votes, |b, &v| *b = v == 2);

    Ranks {
        better,
        n_better,
        n_worse,
    }
}

/// The value that Student's t with the given degrees of freedom exceeds with the probability `level`,
/// as `-scipy.special.stdtrit(degrees, level)`; infinite degrees of freedom mean the normal distribution.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn critical_value(degrees: f64, level: f64) -> f64 {
    if degrees.is_infinite() {
        -ndtri(level)
    } else {
        student_quantile(degrees as usize, 2.0f64.mul_add(-level, 1.0))
    }
}

/// The one-sided t-tests of the ordered pairs of elements.
struct Tests<'a> {
    scores: &'a ArrayView1<'a, f64>,
    stderr: &'a Array2<f64>,
    degrees: &'a Array2<f64>,
    confidence_level: f64,
}

impl Tests<'_> {
    /// Finds the pairs (row better than column) of the family whose difference is clearly positive.
    ///
    /// A rejected pair leaves the next steps, but its reverse stays, as it is a hypothesis of its own.
    /// A difference without a standard error, or with an estimate of 0, has no t-test: few data can fail to vary
    /// by chance. Its pair stays in the family, as Holm's correction counts the hypotheses before the data.
    fn holm(&self, pairs: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
        let delta = |(i, j): (usize, usize)| self.scores[i] - self.scores[j];
        let mut active: Vec<(usize, usize)> = pairs.collect();
        let mut rejected = Vec::new();

        while !active.is_empty() {
            // Holm (1979): with m hypotheses left, each of them is tested at the level alpha / m.
            let level = (1.0 - self.confidence_level) / active.len() as f64;
            let mut critical = HashMap::new();
            // A level above 1/2 would accept a negative difference, but such a difference is no evidence.
            let (new, rest): (Vec<_>, Vec<_>) = active.iter().partition(|&&pair| {
                let degrees = self.degrees[pair];
                let critical = *critical
                    .entry(degrees.to_bits())
                    .or_insert_with(|| critical_value(degrees, level));
                self.stderr[pair] > 0.0
                    && delta(pair) > critical * self.stderr[pair]
                    && delta(pair) > 0.0
            });

            if new.is_empty() {
                break;
            }

            rejected.extend(new);
            active = rest;
        }

        rejected
    }
}

/// The standard deviation of every pairwise difference, which is the same in both directions,
/// and the number of draws with both elements.
///
/// The rows of `columns` are the deviations of one element across the draws.
fn pair_stderr(scores: &ArrayView1<f64>, columns: &ArrayView2<f64>) -> (Array2<f64>, Array2<f64>) {
    let n = columns.nrows();
    let mut stderr = Array2::zeros((n, n));
    let mut common = Array2::zeros((n, n));

    for i in 0..n {
        for j in 0..i {
            let rounding = ROUNDING * scores[i].abs().max(scores[j].abs());
            let (deviation, count) = difference_stderr(&columns.row(i), &columns.row(j), rounding);
            stderr[[i, j]] = deviation;
            stderr[[j, i]] = deviation;
            common[[i, j]] = count;
            common[[j, i]] = count;
        }
    }

    (stderr, common)
}

/// The standard deviation of the difference of two elements over the draws where both are present, and their number.
///
/// The sums are exactly rounded, as in the Python reference, so that both decide alike;
/// a difference that varies no more than its `rounding` has the standard deviation 0.
fn difference_stderr(x: &ArrayView1<f64>, y: &ArrayView1<f64>, rounding: f64) -> (f64, f64) {
    let difference: Vec<f64> = x
        .iter()
        .zip(y)
        .map(|(a, b)| a - b)
        .filter(|difference| !difference.is_nan())
        .collect();

    let count = difference.len() as f64;

    if difference.len() < 2 {
        return (f64::NAN, count);
    }

    let lowest = difference.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = difference.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    if highest - lowest <= rounding {
        return (0.0, count);
    }

    let mean = fsum(difference.iter().copied()) / count;
    let squares = fsum(difference.iter().map(|value| (value - mean).powi(2)));
    ((squares / (count - 1.0)).sqrt(), count)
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
/// The rank intervals hold for one look at the comparisons, and every round of this rule is another look
/// (Armitage et al., 1969). To keep the error over at most K rounds, by the inequality of Bonferroni,
/// rank at the confidence level `1 - 0.05 / K`. This is approximate, as the earlier results also decide which pairs
/// come next, which can bias the scores (Nie et al., 2018, <https://arxiv.org/abs/1708.01977>).
///
/// Armitage, P., `McPherson`, C.K., Rowe, B.C.: Repeated Significance Tests on Accumulating Data.
/// Journal of the Royal Statistical Society. Series A 132(2), 235--244 (1969). <https://doi.org/10.2307/2343787>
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
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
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
            let result =
                rank_covariance(&scores.view(), &cov.view(), None, 0.95, simultaneous).unwrap();
            assert_eq!(result.ranks.n_better, array![0, 0, 2, 3, 3]);
            assert_eq!(result.ranks.n_worse, array![3, 3, 2, 0, 0]);
            assert!((result.low[0] - 2.608_007_203_091_989).abs() < 1e-12);
            assert!((result.high[4] - 0.191_992_796_908_010_8).abs() < 1e-12);
        }

        let check = |cov: Array2<f64>, message: &str| {
            let scores = array![1.0, 0.0];
            let error = rank_covariance(&scores.view(), &cov.view(), None, 0.95, true).unwrap_err();
            assert_eq!(error, Error::Value(message.to_owned()));
        };
        check(Array2::zeros((2, 3)), "cov must be 2 x 2, not (2, 3)");
        check(array![[1.0, f64::NAN], [0.0, 1.0]], "cov must be finite");
        check(array![[1.0, 0.5], [0.0, 1.0]], "cov must be symmetric");
        check(
            array![[1.0, 2.0], [2.0, 1.0]],
            "cov must be positive semi-definite",
        );
    }

    #[test]
    fn test_holm() {
        let ranks = |scores: Array1<f64>, n_clusters| {
            let cov = Array2::eye(scores.len()) * 0.5;
            rank_covariance(&scores.view(), &cov.view(), n_clusters, 0.95, true)
                .unwrap()
                .ranks
        };

        // With 2 hypotheses, the level is 0.025: the normal needs a difference of 1.960, t(3) one of 3.182.
        let better =
            |difference: f64, n_clusters| ranks(array![difference, 0.0], n_clusters).better[[0, 1]];
        assert!(better(1.961, None) && !better(1.959, None));
        assert!(better(3.183, Some(&[4][..])) && !better(3.181, Some(&[4])));
        assert!(better(3.183, Some(&[4, 100])) && !better(3.181, Some(&[4, 100])));
        // The difference has its own number, whatever those of the scores are.
        let matrix = Some(&[100, 4, 4, 100][..]);
        assert!(better(3.183, matrix) && !better(3.181, matrix));

        // With 6, the first step needs 2.394 (0.05 / 6), and the second, with 4 left after two rejections, 2.241.
        assert_eq!(
            ranks(array![4.75, 2.25, 0.0], None).n_better,
            array![0, 1, 2]
        );
        assert_eq!(
            ranks(array![2.25, 2.25, 0.0], None).n_better,
            array![0, 0, 0]
        );
    }

    #[test]
    fn test_no_claim_from_a_difference_that_does_not_vary() {
        let scores = array![1.1, 0.3];
        let covariances = [
            Array2::zeros((2, 2)),
            // The variance of the difference is a rounding error.
            array![[0.1 + 0.2, 0.3], [0.3, 0.3]],
        ];

        for (cov, simultaneous) in covariances
            .iter()
            .flat_map(|cov| [(cov, true), (cov, false)])
        {
            let result = rank_covariance(&scores.view(), &cov.view(), None, 0.95, simultaneous);
            assert_eq!(result.unwrap().ranks.n_better, array![0, 0]);
        }

        let draws = Array2::from_shape_fn((50, 2), |(draw, element)| {
            (draw as f64).sin() + scores[element]
        });
        let result = rank_draws(&scores.view(), &draws.view(), None, 0.95, true);
        assert_eq!(result.unwrap().ranks.n_better, array![0, 0]);
    }

    #[test]
    fn test_low_confidence_keeps_the_order() {
        let ranks = rank_covariance(
            &array![1.0, 0.0].view(),
            &Array2::eye(2).view(),
            Some(&[3]),
            0.01,
            true,
        )
        .unwrap()
        .ranks;

        assert!(ranks.better[[0, 1]] && !ranks.better[[1, 0]]);
    }

    #[test]
    fn test_n_clusters_checks() {
        let error = |n_clusters: &[usize]| {
            rank_covariance(
                &array![1.0, 0.0, 0.5].view(),
                &Array2::eye(3).view(),
                Some(n_clusters),
                0.95,
                true,
            )
            .unwrap_err()
        };

        assert_eq!(
            error(&[2, 1, 2]),
            Error::Value("n_clusters must be whole numbers of at least 2".to_owned())
        );
        assert_eq!(
            error(&[2, 2]),
            Error::Value(
                "n_clusters must be one number, or have 3 or 3 x 3 values, not (2,)".to_owned()
            )
        );
        assert_eq!(
            error(&[5, 2, 5, 3, 5, 5, 5, 5, 5]),
            Error::Value("n_clusters must be symmetric".to_owned())
        );
    }

    #[test]
    fn test_missing_draws_lower_the_degrees_of_freedom() {
        let scores = array![1.0, 0.0];
        let draws = Array2::from_shape_fn((100, 2), |(draw, element)| match (element, draw % 2) {
            (1, _) if draw >= 3 => f64::NAN,
            (0, 0) => 1.25,
            (0, _) => 1.0,
            (_, remainder) => [0.0, 0.25][remainder],
        });
        let better = |draws: &Array2<f64>| {
            rank_draws(&scores.view(), &draws.view(), None, 0.95, true)
                .unwrap()
                .ranks
                .better[[0, 1]]
        };

        // The difference is 1 with a standard error of about 0.29: enough for the normal, too little for t(2).
        assert!(!better(&draws));
    }

    #[test]
    fn test_draws() {
        let scores = array![1.0, 0.0];
        let draws = array![[1.1, f64::NAN], [0.9, 0.1], [1.0, -0.1], [1.05, 0.0]];
        let result = rank_draws(&scores.view(), &draws.view(), None, 0.95, true).unwrap();

        assert_eq!(result.missing, array![0.0, 0.25]);
        assert!(result.low[0] < 1.0 && 1.0 < result.high[0]);
        assert!(result.ranks.better[[0, 1]]);
    }

    #[test]
    fn test_checks() {
        let scores = array![1.0, 0.0];
        let value = |message: &str| Error::Value(message.to_owned());

        assert_eq!(
            rank_draws(
                &scores.view(),
                &array![[1.0, 0.0, 0.0]].view(),
                None,
                0.95,
                true
            )
            .unwrap_err(),
            value("draws must be resamples x 2 elements, not (1, 3)")
        );
        assert_eq!(
            rank_draws(
                &scores.view(),
                &array![[1.0, f64::INFINITY], [1.0, 0.0]].view(),
                None,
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
                None,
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
                None,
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
                None,
                1.0,
                true
            )
            .unwrap_err(),
            value("confidence_level must be between 0 and 1")
        );
    }
}
