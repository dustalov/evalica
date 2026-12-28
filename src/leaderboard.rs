use std::collections::HashMap;
use std::str::FromStr;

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

/// The test of the difference between two elements from bootstrap draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrawsTest {
    /// Student's t-test, for draws whose differences are about normal.
    #[default]
    StudentT,
    /// The share of the draws where one element is not better than the other, which needs many draws.
    Percentile,
}

impl FromStr for DrawsTest {
    type Err = Error;

    /// Reads the name that every binding uses.
    fn from_str(name: &str) -> Result<Self, Error> {
        match name {
            "t" => Ok(Self::StudentT),
            "percentile" => Ok(Self::Percentile),
            _ => Err(Error::Value("test must be 't' or 'percentile'".to_owned())),
        }
    }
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

/// The number of clusters of every element, infinite when not known, from one number for all or one per element.
fn cluster_counts(n_clusters: Option<&[usize]>, n: usize) -> Result<Array1<f64>, Error> {
    let Some(counts) = n_clusters else {
        return Ok(Array1::from_elem(n, f64::INFINITY));
    };

    if ![1, n].contains(&counts.len()) {
        return Err(Error::Value(format!(
            "n_clusters must be one number, or have {n} values, not ({},)",
            counts.len()
        )));
    }

    if counts.contains(&0) {
        return Err(Error::Value(
            "n_clusters must be whole numbers of at least 1".to_owned(),
        ));
    }

    Ok(Array1::from_shape_fn(n, |i| {
        counts[i % counts.len()] as f64
    }))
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
/// A pair is compared only on the draws where both elements are present. `n_clusters` is the number of clusters with
/// comparisons of every element, such as that of [`crate::method::Draws`], as in [`rank_covariance`].
///
/// The t-test of a pair has the smallest of the numbers of draws and clusters minus 1 degrees of freedom,
/// after `degf` of the R package survey: the rank of the matrix of resampling weights minus 1.
///
/// The p-value of [`DrawsTest::Percentile`] is the share of the draws where the first element is not better than
/// the second (Liu and Singh, 1997), with one more draw added to both counts, so that it is never 0 (Phipson and
/// Smyth, 2010). It is the same for any increasing function of the scores. It does not allow for few clusters.
///
/// Lumley, T.: Analysis of Complex Survey Samples. Journal of Statistical Software 9(8), 1--19 (2004).
/// <https://doi.org/10.18637/jss.v009.i08>
///
/// Liu, R.Y., Singh, K.: Notions of Limiting P Values Based on Data Depth and Bootstrap.
/// Journal of the American Statistical Association 92(437), 266--277 (1997).
/// <https://doi.org/10.1080/01621459.1997.10473624>
///
/// Phipson, B., Smyth, G.K.: Permutation P-values Should Never Be Zero: Calculating Exact P-values When
/// Permutations Are Randomly Drawn. Statistical Applications in Genetics and Molecular Biology 9(1) (2010).
/// <https://doi.org/10.2202/1544-6115.1585>
///
/// # Errors
///
/// Returns an error if the scores are empty or not finite, the confidence level is outside (0, 1),
/// the draws fail [`check_draws`], `n_clusters` has a 0 or the wrong length, or there are fewer draws than
/// the percentile test needs for the correction of Holm: the number of ordered pairs divided by the error level.
pub fn rank_draws(
    scores: &ArrayView1<f64>,
    draws: &ArrayView2<f64>,
    n_clusters: Option<&[usize]>,
    test: DrawsTest,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<DrawRanks, Error> {
    check_scores(scores)?;
    check_confidence_level(confidence_level)?;
    check_draws(scores, draws)?;

    if test == DrawsTest::Percentile {
        check_percentile(draws, confidence_level, simultaneous)?;
    }

    let counts = cluster_counts(n_clusters, scores.len())?;
    let deviations = draws - scores;
    let (stderr, common) = pair_stderr(scores, &deviations.t().as_standard_layout().view());
    let degrees = Array2::from_shape_fn(common.dim(), |(i, j)| {
        counts[i].min(counts[j]).min(common[[i, j]]) - 1.0
    });
    let test = match test {
        DrawsTest::StudentT => Test::StudentT { stderr, degrees },
        DrawsTest::Percentile => Test::Percentile {
            p_values: percentile_p_values(draws, &stderr, &degrees, &common),
        },
    };
    let ranks = clearly_better(scores, &test, confidence_level, simultaneous);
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

/// Checks that the smallest p-value of the percentile test can pass the correction of Holm.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn check_percentile(
    draws: &ArrayView2<f64>,
    confidence_level: f64,
    simultaneous: bool,
) -> Result<(), Error> {
    let (n_draws, n) = draws.dim();
    let pairs = (if simultaneous { n } else { 2 }) * (n - 1);
    let needed = (pairs as f64 / (1.0 - confidence_level) * 1e6).round() / 1e6;
    let needed = needed.ceil() as usize;

    if n_draws < needed {
        return Err(Error::InsufficientData(
            format!(
                "the percentile test of {n} elements needs at least {needed} draws, not {n_draws}"
            )
            .into(),
        ));
    }

    Ok(())
}

/// The p-values of the percentile test of every ordered pair, infinite for those without a t-test.
fn percentile_p_values(
    draws: &ArrayView2<f64>,
    stderr: &Array2<f64>,
    degrees: &Array2<f64>,
    common: &Array2<f64>,
) -> Array2<f64> {
    let columns = draws.t().as_standard_layout().into_owned();

    Array2::from_shape_fn(common.dim(), |(i, j)| {
        if stderr[[i, j]] > 0.0 && degrees[[i, j]] > 0.0 {
            // Liu and Singh (1997), doi:10.1080/01621459.1997.10473624: one tail of the two-sided 2 min(p, 1 - p),
            // where p is the share of the draws on the side of the hypothesis. A comparison with NaN is false.
            let not_better = Zip::from(columns.row(i))
                .and(columns.row(j))
                .fold(0.0, |count, x, y| count + f64::from(u8::from(x <= y)));
            // Phipson and Smyth (2010), doi:10.2202/1544-6115.1585: (b + 1) / (m + 1) for m random draws.
            (not_better + 1.0) / (common[[i, j]] + 1.0)
        } else {
            f64::INFINITY
        }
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
/// `n_clusters` is the number of independent clusters behind the covariance: one for all the elements, or one per
/// element, such as that of [`crate::covariance::Covariance`], which counts the clusters with the comparisons of each,
/// as the option `dofsubpop` of Stata; every item or comparison without a cluster is its own. An element with one
/// cluster has no degrees of freedom, so nothing is claimed about it, and its interval is infinite.
/// The t-test of a pair has the smaller number of its elements minus 1 degrees of freedom, as Cameron and Miller (2015)
/// advise for clustered standard errors; it is never too large for separate samples (Mickey and Brown, 1966). Without
/// the number, the t-test is normal. A difference whose estimated standard error is 0 has no t-test and gives no claim.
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
/// Mickey, M.R., Brown, M.B.: Bounds on the Distribution Functions of the Behrens-Fisher Statistic.
/// The Annals of Mathematical Statistics 37(3), 639--642 (1966). <https://doi.org/10.1214/aoms/1177699457>
///
/// # Errors
///
/// Returns an error if the scores are empty or not finite, the confidence level is outside (0, 1),
/// the covariance fails [`check_covariance`], or `n_clusters` has a 0 or the wrong length.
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
    // Mickey and Brown (1966): the smaller number is never too large for separate samples.
    let degrees = Array2::from_shape_fn((n, n), |(i, j)| counts[i].min(counts[j]) - 1.0);
    let test = Test::StudentT { stderr, degrees };
    let ranks = clearly_better(scores, &test, confidence_level, simultaneous);
    // Cameron and Miller (2015), Section VI: Student's t with C - 1 degrees of freedom.
    let margin = Zip::from(&counts).and(&variance).map_collect(|&count, &v| {
        if count > 1.0 {
            critical_value(count - 1.0, (1.0 - confidence_level) / 2.0) * v.max(0.0).sqrt()
        } else {
            f64::INFINITY
        }
    });

    Ok(CovarianceRanks {
        ranks,
        low: scores - &margin,
        high: scores + &margin,
    })
}

/// Decides which element is clearly better than which from the tests of the pairwise differences.
fn clearly_better(
    scores: &ArrayView1<f64>,
    test: &Test,
    confidence_level: f64,
    simultaneous: bool,
) -> Ranks {
    let n = scores.len();
    let mut better = Array2::from_elem((n, n), false);
    let tests = Tests {
        scores,
        test,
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
    if degrees < 1.0 {
        f64::INFINITY
    } else if degrees.is_infinite() {
        -ndtri(level)
    } else {
        student_quantile(degrees as usize, 2.0f64.mul_add(-level, 1.0))
    }
}

/// What the tests of the ordered pairs of elements need.
enum Test {
    /// The standard errors and the degrees of freedom of the differences.
    StudentT {
        stderr: Array2<f64>,
        degrees: Array2<f64>,
    },
    /// The p-values, infinite for a pair without a test.
    Percentile { p_values: Array2<f64> },
}

/// The one-sided tests of the ordered pairs of elements.
struct Tests<'a> {
    scores: &'a ArrayView1<'a, f64>,
    test: &'a Test,
    confidence_level: f64,
}

impl Tests<'_> {
    /// Finds the pairs (row better than column) of the family whose difference is clearly positive.
    ///
    /// A rejected pair leaves the next steps, but its reverse stays, as it is a hypothesis of its own.
    /// A difference without a standard error, or with an estimate of 0, has no test: few data can fail to vary
    /// by chance. Its pair stays in the family, as Holm's correction counts the hypotheses before the data.
    /// At a level above 1/2, the test would accept a negative difference, which is no evidence, so none is accepted.
    fn holm(&self, pairs: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
        let delta = |(i, j): (usize, usize)| self.scores[i] - self.scores[j];
        let mut active: Vec<(usize, usize)> = pairs.collect();
        let mut rejected = Vec::new();

        while !active.is_empty() {
            // Holm (1979): with m hypotheses left, each of them is tested at the level alpha / m.
            let level = (1.0 - self.confidence_level) / active.len() as f64;
            let mut critical = HashMap::new();
            let (new, rest): (Vec<_>, Vec<_>) = active.iter().partition(|&&pair| {
                let passes = match self.test {
                    Test::StudentT { stderr, degrees } => {
                        let critical = *critical
                            .entry(degrees[pair].to_bits())
                            .or_insert_with(|| critical_value(degrees[pair], level));
                        stderr[pair] > 0.0 && delta(pair) > critical * stderr[pair]
                    }
                    Test::Percentile { p_values } => p_values[pair] <= level,
                };
                passes && delta(pair) > 0.0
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
        assert!(!better(1e9, Some(&[1])));
        assert!(better(1.961, None) && !better(1.959, None));
        assert!(better(3.183, Some(&[4][..])) && !better(3.181, Some(&[4])));
        assert!(better(3.183, Some(&[4, 100])) && !better(3.181, Some(&[4, 100])));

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

    /// Every order of three elements, with ties, as their scores.
    fn orders() -> Vec<Array1<f64>> {
        (0..27_u8)
            .map(|code| [code / 9, code / 3 % 3, code % 3])
            .filter(|order| (0..order[0].max(order[1]).max(order[2])).all(|x| order.contains(&x)))
            .map(|order| order.into_iter().map(f64::from).collect())
            .collect()
    }

    /// The hypotheses that closed testing rejects, from how many of the levels alpha / 1, alpha / 2, ... each passes.
    fn closed_testing(passed: &[usize]) -> Vec<bool> {
        let contains = |set: usize, i: usize| (set >> i) & 1 == 1;
        // Marcus et al. (1976), doi:10.1093/biomet/63.3.655: a hypothesis is rejected when the test of every set
        // of hypotheses with it rejects, here Bonferroni's.
        let rejects = |set: usize| {
            (0..passed.len()).any(|i| contains(set, i) && passed[i] >= set.count_ones() as usize)
        };

        (0..passed.len())
            .map(|i| {
                (1..1 << passed.len())
                    .filter(|&set| contains(set, i))
                    .all(rejects)
            })
            .collect()
    }

    /// Compares the claims about the element `k` with closed testing, and its ranks with every true order
    /// that makes no true hypothesis pass. Returns the family of its hypotheses with the claims.
    fn check_element(
        ranks: &Ranks,
        passed: &Array2<usize>,
        k: usize,
        simultaneous: bool,
    ) -> Vec<((usize, usize), bool)> {
        let family: Vec<(usize, usize)> = passed
            .indexed_iter()
            .map(|(pair, _)| pair)
            .filter(|&(i, j)| i != j && (simultaneous || i == k || j == k))
            .collect();
        let levels: Vec<usize> = family.iter().map(|&pair| passed[pair]).collect();
        let claims: Vec<_> = family.into_iter().zip(closed_testing(&levels)).collect();
        let count = |of: &dyn Fn(usize, usize) -> bool| {
            claims
                .iter()
                .filter(|&&((i, j), claimed)| claimed && of(i, j))
                .count()
        };

        assert_eq!(ranks.n_better[k], count(&|_, loser| loser == k));
        assert_eq!(ranks.n_worse[k], count(&|winner, _| winner == k));

        for truth in orders() {
            let is_true = |(i, j): (usize, usize)| truth[i] <= truth[j];
            let n_true = claims.iter().filter(|&&(pair, _)| is_true(pair)).count();

            if claims
                .iter()
                .all(|&(pair, _)| !is_true(pair) || passed[pair] < n_true)
            {
                let n_better = truth.iter().filter(|&&other| other > truth[k]).count();
                let n_worse = truth.iter().filter(|&&other| other < truth[k]).count();
                assert!(ranks.n_better[k] <= n_better && ranks.n_worse[k] <= n_worse);
            }
        }

        claims
    }

    #[test]
    fn test_ranks_from_every_outcome_of_three_tests() {
        // A test matters only by how many of the levels alpha / 1, ..., alpha / 6 it passes. The statistic at the
        // place p passes the first p levels, and the last place has no standard error.
        let critical: Vec<f64> = (1..=6)
            .map(|m| critical_value(f64::INFINITY, 0.05 / f64::from(m)))
            .collect();
        let mut statistics = vec![critical[0] / 2.0];
        statistics.extend(critical.windows(2).map(|x| f64::midpoint(x[0], x[1])));
        statistics.extend([critical[5] * 2.0, f64::INFINITY]);
        let degrees = Array2::from_elem((3, 3), f64::INFINITY);

        for (scores, code) in orders()
            .iter()
            .flat_map(|scores| (0..512).map(move |code| (scores, code)))
        {
            let places = [code / 64, code / 8 % 8, code % 8];
            let delta = |i: usize, j: usize| scores[i] - scores[j];
            let stderr = Array2::from_shape_fn((3, 3), |(i, j)| match delta(i, j).abs() {
                _ if i == j => 0.0,
                difference if difference > 0.0 => difference / statistics[places[i + j - 1]],
                _ => 1.0 / statistics[places[i + j - 1]],
            });
            let passed = Array2::from_shape_fn((3, 3), |(i, j)| {
                if delta(i, j) > 0.0 {
                    places[i + j - 1] % 7
                } else {
                    0
                }
            });

            let test = Test::StudentT {
                stderr,
                degrees: degrees.clone(),
            };

            for simultaneous in [true, false] {
                let ranks = clearly_better(&scores.view(), &test, 0.95, simultaneous);
                let mut allowed = Array2::from_shape_fn((3, 3), |(i, j)| i != j);

                for (pair, claimed) in
                    (0..3).flat_map(|k| check_element(&ranks, &passed, k, simultaneous))
                {
                    allowed[pair] &= claimed;
                }

                assert_eq!(ranks.better, allowed);
            }
        }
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
        let result = rank_draws(
            &scores.view(),
            &draws.view(),
            None,
            DrawsTest::StudentT,
            0.95,
            true,
        );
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
            error(&[2, 0, 2]),
            Error::Value("n_clusters must be whole numbers of at least 1".to_owned())
        );
        assert_eq!(
            error(&[2, 2]),
            Error::Value("n_clusters must be one number, or have 3 values, not (2,)".to_owned())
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
            rank_draws(
                &scores.view(),
                &draws.view(),
                None,
                DrawsTest::StudentT,
                0.95,
                true,
            )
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
        let result = rank_draws(
            &scores.view(),
            &draws.view(),
            None,
            DrawsTest::StudentT,
            0.95,
            true,
        )
        .unwrap();

        assert_eq!(result.missing, array![0.0, 0.25]);
        assert!(result.low[0] < 1.0 && 1.0 < result.high[0]);
        assert!(result.ranks.better[[0, 1]]);
    }

    #[test]
    fn test_percentile_test() {
        let scores = array![3.0, 1.0, 0.0];
        // The first element is far ahead in most draws and never behind, but its draws are skewed.
        let draws = Array2::from_shape_fn((120, 3), |(draw, element)| {
            let level = draw as f64 / 120.0;
            [2.0 + (12.0 * level).exp(), 1.0 + level, level * level][element]
        });
        let ranks = |draws: &Array2<f64>, test, simultaneous| {
            rank_draws(
                &scores.view(),
                &draws.view(),
                None,
                test,
                0.95,
                simultaneous,
            )
            .map(|result| result.ranks.n_better)
        };

        for simultaneous in [true, false] {
            assert_eq!(
                ranks(&draws, DrawsTest::Percentile, simultaneous),
                Ok(array![0, 1, 2])
            );
            assert_eq!(
                ranks(&draws.mapv(f64::ln_1p), DrawsTest::Percentile, simultaneous),
                Ok(array![0, 1, 2])
            );
            assert_eq!(
                ranks(&draws, DrawsTest::StudentT, simultaneous).unwrap()[1],
                0
            );
        }

        let few = draws.slice(ndarray::s![1.., ..]).to_owned();
        assert_eq!(
            ranks(&few, DrawsTest::Percentile, true),
            Err(Error::InsufficientData(
                "the percentile test of 3 elements needs at least 120 draws, not 119".into()
            ))
        );
        assert!(ranks(&few, DrawsTest::Percentile, false).is_ok());
        assert_eq!("percentile".parse(), Ok(DrawsTest::Percentile));
        assert_eq!("t".parse(), Ok(DrawsTest::default()));
        assert_eq!(
            "z".parse::<DrawsTest>(),
            Err(Error::Value("test must be 't' or 'percentile'".to_owned()))
        );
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
                DrawsTest::StudentT,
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
                DrawsTest::StudentT,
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
                DrawsTest::StudentT,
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
                DrawsTest::StudentT,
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
                DrawsTest::StudentT,
                1.0,
                true
            )
            .unwrap_err(),
            value("confidence_level must be between 0 and 1")
        );
    }
}
