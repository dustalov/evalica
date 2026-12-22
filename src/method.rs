use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::bradley_terry::{bradley_terry, newman};
use crate::checks::{check_confidence_level, check_damping, check_non_negative, check_tolerance};
use crate::counting::{average_win_rate, counting};
use crate::elo::elo;
use crate::error::Error;
use crate::linalg::{eigen, pagerank};
use crate::utils::{Compared, compared, quantile, separation};
use crate::{Convergence, Winner};

/// The default weight of a win.
pub const WIN_WEIGHT: f64 = 1.0;
/// The default weight of a tie.
pub const TIE_WEIGHT: f64 = 0.5;
/// The default weight of a tie in Newman's method.
pub const NEWMAN_TIE_WEIGHT: f64 = 1.0;
/// The default convergence tolerance of the iterative methods.
pub const TOLERANCE: f64 = 1e-6;
/// The default iteration limit of the iterative methods.
pub const LIMIT: usize = 100;
/// The default smoothing of Bradley–Terry.
pub const SMOOTHING: f64 = 0.0;
/// The default initial tie parameter of Newman's method.
pub const V_INIT: f64 = 0.5;
/// The default damping factor of `PageRank`.
pub const DAMPING: f64 = 0.85;
/// The default initial Elo rating.
pub const INITIAL: f64 = 1000.0;
/// The default base of the Elo formula.
pub const BASE: f64 = 10.0;
/// The default scale of the Elo formula.
pub const SCALE: f64 = 400.0;
/// The default K-factor of Elo.
pub const K: f64 = 4.0;

/// A ranking method with its options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// The number of wins, as `evalica.counting`.
    Counting,
    /// The average pairwise win rate, as `evalica.average_win_rate`.
    AverageWinRate,
    /// The Bradley–Terry scores, as `evalica.bradley_terry`.
    BradleyTerry {
        /// The convergence tolerance.
        tolerance: f64,
        /// The maximum number of iterations.
        limit: usize,
        /// The pseudo-count of wins and comparisons added to every element.
        smoothing: f64,
    },
    /// Newman's scores and tie parameter, as `evalica.newman`.
    Newman {
        /// The initial tie parameter.
        v_init: f64,
        /// The convergence tolerance.
        tolerance: f64,
        /// The maximum number of iterations.
        limit: usize,
    },
    /// The eigenvector scores, as `evalica.eigen`.
    Eigen {
        /// The convergence tolerance.
        tolerance: f64,
        /// The maximum number of iterations.
        limit: usize,
    },
    /// The `PageRank` scores, as `evalica.pagerank`.
    PageRank {
        /// The damping factor.
        damping: f64,
        /// The convergence tolerance.
        tolerance: f64,
        /// The maximum number of iterations.
        limit: usize,
    },
    /// The Elo ratings, as `evalica.elo`.
    Elo {
        /// The initial rating.
        initial: f64,
        /// The base of the logarithm.
        base: f64,
        /// The scale factor.
        scale: f64,
        /// The K-factor.
        k: f64,
    },
}

/// The comparisons that a method ranks; the weights are separate, as the bootstrap changes them.
#[derive(Clone, Copy, Debug)]
pub struct Comparisons<'a> {
    /// The left-hand side elements.
    pub xs: ArrayView1<'a, usize>,
    /// The right-hand side elements.
    pub ys: ArrayView1<'a, usize>,
    /// The outcomes.
    pub winners: ArrayView1<'a, Winner>,
    /// The number of elements.
    pub total: usize,
    /// The weight of a win.
    pub win_weight: f64,
    /// The weight of a tie.
    pub tie_weight: f64,
}

/// The scores of the elements compared with at least one other element.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    /// The scores of the present elements, in their order in the index.
    pub scores: Array1<f64>,
    /// Whether every element of the index is present.
    pub present: Vec<bool>,
    /// How an iterative method stopped.
    pub convergence: Option<Convergence>,
    /// The tie parameter of Newman's method.
    pub v: Option<f64>,
}

impl Fit {
    /// The scores of every element of the index, with NaN for the absent ones.
    #[must_use]
    pub fn expanded(&self) -> Array1<f64> {
        let mut expanded = Array1::from_elem(self.present.len(), f64::NAN);
        let elements = (0..self.present.len()).filter(|&i| self.present[i]);

        for (element, &score) in elements.zip(&self.scores) {
            expanded[element] = score;
        }

        expanded
    }
}

/// Divides the counts by their largest entry, so the iterative solvers never see large numbers.
fn scale(matrix: &Array2<f64>) -> f64 {
    let max = matrix.iter().copied().fold(0.0, f64::max);
    if max > 0.0 { max } else { 1.0 }
}

fn geometric_mean(scores: &[f64]) -> f64 {
    (scores.iter().map(|score| score.ln()).sum::<f64>() / scores.len() as f64).exp()
}

fn l2_norm(scores: &[f64]) -> f64 {
    scores.iter().map(|score| score * score).sum::<f64>().sqrt()
}

fn sum(scores: &[f64]) -> f64 {
    scores.iter().sum()
}

impl Method {
    /// The name of the method in Python.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Counting => "counting",
            Self::AverageWinRate => "average_win_rate",
            Self::BradleyTerry { .. } => "bradley_terry",
            Self::Newman { .. } => "newman",
            Self::Eigen { .. } => "eigen",
            Self::PageRank { .. } => "pagerank",
            Self::Elo { .. } => "elo",
        }
    }

    /// The default weight of a tie, as in Python.
    #[must_use]
    pub const fn tie_weight(&self) -> f64 {
        if matches!(self, Self::Newman { .. }) {
            NEWMAN_TIE_WEIGHT
        } else {
            TIE_WEIGHT
        }
    }

    /// Whether the method compares the elements by the ratios of their scores, so that the logarithms
    /// of the scores are to be subtracted (Bradley and Terry, 1952; Davidson, 1970).
    #[must_use]
    pub const fn compares_ratios(&self) -> bool {
        matches!(self, Self::BradleyTerry { .. } | Self::Newman { .. })
    }

    /// The norm that fixes the scale of the scores, for the methods whose scores are defined up to a scale.
    fn norm(&self) -> Option<fn(&[f64]) -> f64> {
        match self {
            Self::BradleyTerry { .. } | Self::Newman { .. } => Some(geometric_mean),
            Self::Eigen { .. } => Some(l2_norm),
            Self::PageRank { .. } => Some(sum),
            Self::Counting | Self::AverageWinRate | Self::Elo { .. } => None,
        }
    }

    /// The remedy when the scores exist only for one strongly connected group.
    #[allow(clippy::float_cmp)]
    fn hint(&self) -> Option<&'static str> {
        match self {
            Self::BradleyTerry { smoothing, .. } => {
                (*smoothing == 0.0).then_some("set smoothing > 0")
            }
            Self::Newman { .. } => Some("use bradley_terry with smoothing > 0"),
            Self::Eigen { .. } => Some("use pagerank, or bradley_terry with smoothing > 0"),
            _ => None,
        }
    }

    /// Checks the options in the order of the Python reference.
    ///
    /// # Errors
    ///
    /// Returns an error if an option is invalid.
    pub fn check(&self, win_weight: f64, tie_weight: f64) -> Result<(), Error> {
        if matches!(self, Self::Elo { .. }) {
            return Ok(());
        }

        check_non_negative("win_weight", win_weight)?;
        check_non_negative("tie_weight", tie_weight)?;

        match *self {
            Self::BradleyTerry {
                tolerance,
                smoothing,
                ..
            } => {
                check_tolerance(tolerance)?;
                check_non_negative("smoothing", smoothing)
            }
            Self::Newman {
                v_init, tolerance, ..
            } => {
                check_tolerance(tolerance)?;
                check_non_negative("v_init", v_init)
            }
            Self::Eigen { tolerance, .. } => check_tolerance(tolerance),
            Self::PageRank {
                damping, tolerance, ..
            } => {
                check_tolerance(tolerance)?;
                check_damping(damping)
            }
            _ => Ok(()),
        }
    }

    fn compared(
        &self,
        comparisons: &Comparisons,
        weights: &ArrayView1<f64>,
    ) -> Result<Compared, Error> {
        let result = compared(
            &comparisons.xs,
            &comparisons.ys,
            &comparisons.winners,
            weights,
            comparisons.total,
            comparisons.win_weight,
            comparisons.tie_weight,
        )?;

        if let Some(hint) = self.hint() {
            let groups = separation(&(&result.wins + &result.ties).view());

            if groups.len() > 1 {
                let elements: Vec<usize> = (0..comparisons.total)
                    .filter(|&i| result.present[i])
                    .collect();
                let groups = groups
                    .into_iter()
                    .map(|group| group.into_iter().map(|i| elements[i]).collect())
                    .collect();
                return Err(Error::Separated { groups, hint });
            }
        }

        Ok(result)
    }

    /// Ranks the comparisons with the given weights, as the method of the same name in Python.
    ///
    /// # Errors
    ///
    /// Returns an error if an option or the input is invalid, or the scores do not exist.
    #[allow(clippy::too_many_lines)]
    pub fn fit(&self, comparisons: &Comparisons, weights: &ArrayView1<f64>) -> Result<Fit, Error> {
        self.check(comparisons.win_weight, comparisons.tie_weight)?;

        let fit = |scores, present, convergence, v| Fit {
            scores,
            present,
            convergence,
            v,
        };

        match *self {
            Self::Counting | Self::AverageWinRate => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights)?;
                let matrix = &wins + &ties;
                let scores = if matches!(self, Self::Counting) {
                    counting(&matrix.view())?
                } else {
                    average_win_rate(&matrix.view())?
                };
                Ok(fit(scores, present, None, None))
            }
            Self::BradleyTerry {
                tolerance,
                limit,
                smoothing,
            } => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights)?;
                let matrix = &wins + &ties;
                let scale = scale(&matrix);
                let (scores, convergence) = bradley_terry(
                    &(matrix / scale).view(),
                    smoothing / scale,
                    tolerance,
                    limit,
                )?;
                Ok(fit(scores, present, Some(convergence), None))
            }
            Self::Newman {
                v_init,
                tolerance,
                limit,
            } => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights)?;

                if ties.iter().any(|&t| t > 0.0) && !wins.iter().any(|&w| w > 0.0) {
                    return Err(Error::TiesWithoutWins);
                }

                let scale = scale(&(&wins + &ties));
                let (scores, v, convergence) = newman(
                    &(wins / scale).view(),
                    &(ties / scale).view(),
                    v_init,
                    tolerance,
                    limit,
                )?;
                Ok(fit(scores, present, Some(convergence), Some(v)))
            }
            Self::Eigen { tolerance, limit } => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights)?;
                let matrix = &wins + &ties;
                let scale = scale(&matrix);
                let (scores, convergence) = eigen(&(matrix / scale).view(), tolerance, limit)?;
                Ok(fit(scores, present, Some(convergence), None))
            }
            Self::PageRank {
                damping,
                tolerance,
                limit,
            } => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights)?;
                let (scores, convergence) =
                    pagerank(&(&wins + &ties).view(), damping, tolerance, limit)?;
                Ok(fit(scores, present, Some(convergence), None))
            }
            Self::Elo {
                initial,
                base,
                scale,
                k,
            } => {
                let scores = elo(
                    &comparisons.xs,
                    &comparisons.ys,
                    &comparisons.winners,
                    weights,
                    comparisons.total,
                    initial,
                    base,
                    scale,
                    k,
                    comparisons.win_weight,
                    comparisons.tie_weight,
                )?;

                let mut present = vec![false; comparisons.total];

                for ((&x, &y), &weight) in comparisons.xs.iter().zip(&comparisons.ys).zip(weights) {
                    if x != y && weight > 0.0 {
                        present[x] = true;
                        present[y] = true;
                    }
                }

                let played = (0..comparisons.total)
                    .filter(|&i| present[i])
                    .map(|i| scores[i])
                    .collect();
                Ok(fit(played, present, None, None))
            }
        }
    }
}

/// The bootstrap draws of a method.
#[derive(Clone, Debug, PartialEq)]
pub struct Draws {
    /// The fit on all the comparisons.
    pub fit: Fit,
    /// The scores of every element of the index in every resample (resamples x elements); a missing draw is NaN.
    pub draws: Array2<f64>,
    /// How the first resample whose iterative fit did not converge stopped.
    pub unconverged: Option<Convergence>,
}

/// Refits the method on resampled comparisons, as `evalica.bootstrap` in Python.
///
/// Row `r` of `counts` is how many times resample `r` draws each group, and `groups` maps every
/// comparison to its group, so resample `r` weighs comparison `i` by `weights[i] * counts[[r, groups[i]]]`.
/// A resample whose scores do not exist gives a row of NaN, as does an element without comparisons.
/// Scores defined up to a scale are rescaled to the norm of the full fit on the elements they share.
///
/// # Errors
///
/// Returns an error if the input is invalid, the full fit has no scores, or a resample fails for a reason
/// other than its scores not existing.
pub fn bootstrap(
    method: &Method,
    comparisons: &Comparisons,
    weights: &ArrayView1<f64>,
    groups: &ArrayView1<usize>,
    counts: &ArrayView2<f64>,
) -> Result<Draws, Error> {
    let n_groups = groups.iter().max().map_or(0, |&group| group + 1);

    if groups.len() != weights.len() || counts.ncols() != n_groups {
        return Err(Error::LengthMismatch);
    }

    let fit = method.fit(comparisons, weights)?;
    let point = fit.expanded();
    let norm = method.norm();
    let mut draws = Array2::from_elem((counts.nrows(), comparisons.total), f64::NAN);
    let mut unconverged = None;

    for (resample, mut row) in counts.rows().into_iter().zip(draws.rows_mut()) {
        let resampled: Array1<f64> = weights
            .iter()
            .zip(groups)
            .map(|(&weight, &group)| weight * resample[group])
            .collect();

        let refit = match method.fit(comparisons, &resampled.view()) {
            Ok(refit) => refit,
            Err(Error::Separated { .. } | Error::ScoreRange | Error::TiesWithoutWins) => continue,
            Err(error) => return Err(error),
        };

        if let Some(convergence) = refit
            .convergence
            .filter(|convergence| !convergence.converged)
        {
            unconverged = unconverged.or(Some(convergence));
        }

        let mut scores = refit.expanded();

        if let Some(norm) = norm {
            let shared: Vec<usize> = (0..scores.len()).filter(|&i| !scores[i].is_nan()).collect();

            if !shared.is_empty() && shared.len() < fit.scores.len() {
                let full: Vec<f64> = shared.iter().map(|&i| point[i]).collect();
                let part: Vec<f64> = shared.iter().map(|&i| scores[i]).collect();
                let ratio = norm(&full) / norm(&part);
                scores.mapv_inplace(|score| score * ratio);
            }
        }

        row.assign(&scores);
    }

    Ok(Draws {
        fit,
        draws,
        unconverged,
    })
}

/// How many times every resample draws each of `n_groups` groups, drawn uniformly with replacement.
#[must_use]
pub fn resample_counts(n_groups: usize, n_resamples: usize, seed: Option<u64>) -> Array2<f64> {
    let mut rng: StdRng =
        seed.map_or_else(|| StdRng::from_rng(&mut rand::rng()), StdRng::seed_from_u64);
    let mut counts = Array2::zeros((n_resamples, n_groups));

    for mut row in counts.rows_mut() {
        for _ in 0..n_groups {
            row[rng.random_range(0..n_groups)] += 1.0;
        }
    }

    counts
}

/// Rejects the bootstrap settings that cannot give an interval, as `evalica.bootstrap` in Python.
///
/// # Errors
///
/// Returns an error if there are fewer than two groups, no resamples, or the confidence level is outside (0, 1).
pub fn check_bootstrap(
    n_groups: usize,
    n_resamples: usize,
    confidence_level: f64,
) -> Result<(), Error> {
    if n_groups < 2 {
        return Err(Error::Value(
            "bootstrap needs at least two comparisons, or two clusters".to_owned(),
        ));
    }

    if n_resamples < 1 {
        return Err(Error::Value("n_resamples must be positive".to_owned()));
    }

    check_confidence_level(confidence_level)
}

/// An interval of one element and its standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    /// The lower bound.
    pub low: f64,
    /// The upper bound.
    pub high: f64,
    /// The standard deviation of the draws.
    pub stderr: f64,
}

/// The percentile interval of the draws without the missing ones, or the basic interval around the point.
///
/// Efron & Tibshirani (1993), An Introduction to the Bootstrap, Section 13.3: the percentile interval;
/// Davison & Hinkley (1997), Bootstrap Methods and their Application, Section 5.2: the basic interval.
///
/// # Errors
///
/// Returns an error if every draw is missing.
#[allow(clippy::suboptimal_flops)]
pub fn interval(
    element: usize,
    draws: &ArrayView1<f64>,
    point: f64,
    confidence_level: f64,
    basic: bool,
) -> Result<Interval, Error> {
    let mut kept: Vec<f64> = draws
        .iter()
        .copied()
        .filter(|draw| !draw.is_nan())
        .collect();

    if kept.is_empty() {
        return Err(Error::Value(format!(
            "no resample has a score for {element}; increase n_resamples or use smoothing"
        )));
    }

    let n = kept.len() as f64;
    let stderr = if kept.len() > 1 {
        let mean = kept.iter().sum::<f64>() / n;
        (kept.iter().map(|draw| (draw - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
    } else {
        0.0
    };

    kept.sort_by(f64::total_cmp);
    let tail = (1.0 - confidence_level) / 2.0;
    let (low, high) = (quantile(&kept, tail), quantile(&kept, 1.0 - tail));

    Ok(if basic {
        Interval {
            low: 2.0 * point - high,
            high: 2.0 * point - low,
            stderr,
        }
    } else {
        Interval { low, high, stderr }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::array;

    const BT: Method = Method::BradleyTerry {
        tolerance: TOLERANCE,
        limit: LIMIT,
        smoothing: SMOOTHING,
    };

    fn comparisons<'a>(xs: &'a [usize], ys: &'a [usize], winners: &'a [u8]) -> Comparisons<'a> {
        Comparisons {
            xs: ArrayView1::from(xs),
            ys: ArrayView1::from(ys),
            winners: Winner::view_from(&ArrayView1::from(winners)).unwrap(),
            total: 4,
            win_weight: WIN_WEIGHT,
            tie_weight: TIE_WEIGHT,
        }
    }

    #[test]
    fn test_fit_absent() {
        let comparisons = comparisons(&[0, 1, 2], &[1, 2, 0], &[1, 1, 1]);
        let fit = BT.fit(&comparisons, &array![1.0, 1.0, 1.0].view()).unwrap();
        assert_eq!(fit.present, vec![true, true, true, false]);
        assert!(fit.expanded()[3].is_nan());
        assert_relative_eq!(fit.scores[0], fit.scores[1], max_relative = 1e-6);
    }

    #[test]
    fn test_bootstrap_undefined_and_rescaled() {
        let comparisons = comparisons(&[0, 1, 2, 0], &[1, 2, 0, 3], &[1, 1, 1, 0]);
        let weights = array![1.0, 1.0, 1.0, 1.0];
        let groups = array![0, 1, 2, 3];
        let counts = array![
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0]
        ];
        let result = bootstrap(
            &BT,
            &comparisons,
            &weights.view(),
            &groups.view(),
            &counts.view(),
        )
        .unwrap();

        let full = result.fit.expanded();
        for (draw, point) in result.draws.row(0).iter().zip(&full) {
            assert_relative_eq!(draw, point, max_relative = 1e-12);
        }

        assert!(result.draws.row(1).iter().all(|draw| draw.is_nan()));

        let partial = result.draws.row(2);
        assert!(partial[3].is_nan());
        let shared = [0, 1, 2];
        assert_relative_eq!(
            geometric_mean(&shared.map(|i| partial[i])),
            geometric_mean(&shared.map(|i| full[i])),
            max_relative = 1e-12
        );
        assert_eq!(result.unconverged, None);
    }

    #[test]
    fn test_bootstrap_shapes() {
        let comparisons = comparisons(&[0, 1], &[1, 2], &[1, 1]);
        let weights = array![1.0, 1.0];
        let error = bootstrap(
            &Method::Counting,
            &comparisons,
            &weights.view(),
            &array![0, 1].view(),
            &Array2::zeros((1, 3)).view(),
        );
        assert_eq!(error, Err(Error::LengthMismatch));
    }

    #[test]
    fn test_resample_counts() {
        let counts = resample_counts(5, 100, Some(0));
        assert_eq!(counts.dim(), (100, 5));
        assert!(
            counts
                .rows()
                .into_iter()
                .all(|row| (row.sum() - 5.0).abs() < f64::EPSILON)
        );
        assert_eq!(counts, resample_counts(5, 100, Some(0)));
    }

    #[test]
    fn test_interval() {
        let draws = array![1.0, f64::NAN, 2.0, 3.0, 4.0, 5.0];
        let percentile = interval(0, &draws.view(), 3.0, 0.5, false).unwrap();
        assert_relative_eq!(percentile.low, 2.0);
        assert_relative_eq!(percentile.high, 4.0);
        assert_relative_eq!(percentile.stderr, 2.5_f64.sqrt());

        let basic = interval(0, &draws.view(), 2.0, 0.5, true).unwrap();
        assert_relative_eq!(basic.low, 0.0);
        assert_relative_eq!(basic.high, 2.0);

        assert!(interval(0, &array![f64::NAN].view(), 0.0, 0.5, false).is_err());
    }

    #[test]
    fn test_check_bootstrap() {
        assert!(check_bootstrap(1, 10, 0.95).is_err());
        assert!(check_bootstrap(2, 0, 0.95).is_err());
        assert!(check_bootstrap(2, 10, 1.0).is_err());
        assert!(check_bootstrap(2, 10, 0.95).is_ok());
    }
}
