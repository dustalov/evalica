use ndarray::{Array1, Array2, ArrayBase, ArrayView1, CowArray, Data, Ix1};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::bradley_terry::{bradley_terry, newman};
use crate::checks::{check_confidence_level, check_damping, check_non_negative, check_tolerance};
use crate::counting::{average_win_rate, counting};
use crate::covariance::n_clusters;
use crate::elo::elo;
use crate::error::Error;
use crate::linalg::{eigen, pagerank};
use crate::utils::{Compared, compared, quantile, separation, tie_parameter_exists, weakly_linked};
use crate::{Convergence, Winner};

/// The default weight of a win.
pub const WIN_WEIGHT: f64 = 1.0;
/// The default weight of a tie.
pub const TIE_WEIGHT: f64 = 0.5;
/// The default weight of a tie in Newman's method.
pub const NEWMAN_TIE_WEIGHT: f64 = 1.0;
/// The default convergence tolerance of the iterative methods.
pub const TOLERANCE: f64 = 1e-6;
/// The default iteration limit of the iterative methods, as in choix: a few comparisons that link two groups can take
/// thousands of iterations.
pub const LIMIT: usize = 10_000;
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
///
/// The options have the defaults of Python:
///
/// ```
/// use evalica::{BradleyTerry, Elo, Method};
///
/// let elo = Method::from(Elo::default());
/// let smoothed = Method::from(BradleyTerry { smoothing: 1.0, ..Default::default() });
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// The number of wins, as `evalica.counting`.
    Counting,
    /// The average pairwise win rate, as `evalica.average_win_rate`.
    AverageWinRate,
    /// The Bradley–Terry scores, as `evalica.bradley_terry`.
    BradleyTerry(BradleyTerry),
    /// Newman's scores and tie parameter, as `evalica.newman`.
    Newman(Newman),
    /// The eigenvector scores, as `evalica.eigen`.
    Eigen(Eigen),
    /// The `PageRank` scores, as `evalica.pagerank`.
    PageRank(PageRank),
    /// The Elo ratings, as `evalica.elo`.
    Elo(Elo),
}

/// The options of the Bradley–Terry method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BradleyTerry {
    /// The convergence tolerance.
    pub tolerance: f64,
    /// The maximum number of iterations.
    pub limit: usize,
    /// The pseudo-count of wins and comparisons added to every element.
    pub smoothing: f64,
}

impl Default for BradleyTerry {
    fn default() -> Self {
        Self {
            tolerance: TOLERANCE,
            limit: LIMIT,
            smoothing: SMOOTHING,
        }
    }
}

impl From<BradleyTerry> for Method {
    fn from(options: BradleyTerry) -> Self {
        Self::BradleyTerry(options)
    }
}

/// The options of Newman's method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Newman {
    /// The initial tie parameter.
    pub v_init: f64,
    /// The convergence tolerance.
    pub tolerance: f64,
    /// The maximum number of iterations.
    pub limit: usize,
}

impl Default for Newman {
    fn default() -> Self {
        Self {
            v_init: V_INIT,
            tolerance: TOLERANCE,
            limit: LIMIT,
        }
    }
}

impl From<Newman> for Method {
    fn from(options: Newman) -> Self {
        Self::Newman(options)
    }
}

/// The options of the eigenvector method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eigen {
    /// The convergence tolerance.
    pub tolerance: f64,
    /// The maximum number of iterations.
    pub limit: usize,
}

impl Default for Eigen {
    fn default() -> Self {
        Self {
            tolerance: TOLERANCE,
            limit: LIMIT,
        }
    }
}

impl From<Eigen> for Method {
    fn from(options: Eigen) -> Self {
        Self::Eigen(options)
    }
}

/// The options of `PageRank`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageRank {
    /// The damping factor.
    pub damping: f64,
    /// The convergence tolerance.
    pub tolerance: f64,
    /// The maximum number of iterations.
    pub limit: usize,
}

impl Default for PageRank {
    fn default() -> Self {
        Self {
            damping: DAMPING,
            tolerance: TOLERANCE,
            limit: LIMIT,
        }
    }
}

impl From<PageRank> for Method {
    fn from(options: PageRank) -> Self {
        Self::PageRank(options)
    }
}

/// The options of Elo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Elo {
    /// The initial rating.
    pub initial: f64,
    /// The base of the logarithm.
    pub base: f64,
    /// The scale factor.
    pub scale: f64,
    /// The K-factor.
    pub k: f64,
}

impl Default for Elo {
    fn default() -> Self {
        Self {
            initial: INITIAL,
            base: BASE,
            scale: SCALE,
            k: K,
        }
    }
}

impl From<Elo> for Method {
    fn from(options: Elo) -> Self {
        Self::Elo(options)
    }
}

/// The comparisons that a method ranks.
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
    /// The weights of the comparisons, all equal to one by default.
    pub weights: Option<ArrayView1<'a, f64>>,
    /// The weight of a win.
    pub win_weight: f64,
    /// The weight of a tie, by default that of the method.
    pub tie_weight: Option<f64>,
}

impl<'a> Comparisons<'a> {
    /// The comparisons of elements from `0` to `total - 1` with the default weights.
    pub fn new(
        xs: impl Into<ArrayView1<'a, usize>>,
        ys: impl Into<ArrayView1<'a, usize>>,
        winners: impl Into<ArrayView1<'a, Winner>>,
        total: usize,
    ) -> Self {
        Self {
            xs: xs.into(),
            ys: ys.into(),
            winners: winners.into(),
            total,
            weights: None,
            win_weight: WIN_WEIGHT,
            tie_weight: None,
        }
    }

    /// The weight of every comparison; 1 by default.
    pub(crate) fn weights(&self) -> CowArray<'a, f64, Ix1> {
        self.weights.map_or_else(
            || CowArray::from(Array1::ones(self.xs.len())),
            CowArray::from,
        )
    }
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

/// The indices in the input of the groups of present elements.
fn elements(groups: Vec<Vec<usize>>, present: &[bool]) -> Vec<Vec<usize>> {
    let elements: Vec<usize> = (0..present.len()).filter(|&i| present[i]).collect();

    groups
        .into_iter()
        .map(|group| group.into_iter().map(|i| elements[i]).collect())
        .collect()
}

/// Returns an error if groups of elements were hardly compared with each other.
fn check_links(matrix: &Array2<f64>, smoothing: f64, present: &[bool]) -> Result<(), Error> {
    let groups = weakly_linked(&matrix.view(), smoothing);

    if groups.len() > 1 {
        let groups = elements(groups, present);
        return Err(Error::WeaklyLinked { groups });
    }

    Ok(())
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
            Self::BradleyTerry(_) => "bradley_terry",
            Self::Newman(_) => "newman",
            Self::Eigen(_) => "eigen",
            Self::PageRank(_) => "pagerank",
            Self::Elo(_) => "elo",
        }
    }

    /// The default weight of a tie, as in Python.
    #[must_use]
    pub const fn tie_weight(&self) -> f64 {
        if matches!(self, Self::Newman(_)) {
            NEWMAN_TIE_WEIGHT
        } else {
            TIE_WEIGHT
        }
    }

    /// Whether the method compares the elements by the ratios of their scores, so that the logarithms
    /// of the scores are to be subtracted (Bradley and Terry, 1952; Davidson, 1970).
    #[must_use]
    pub const fn compares_ratios(&self) -> bool {
        matches!(self, Self::BradleyTerry(_) | Self::Newman(_))
    }

    /// The norm that fixes the scale of the scores, for the methods whose scores are defined up to a scale.
    fn norm(&self) -> Option<fn(&[f64]) -> f64> {
        match self {
            Self::BradleyTerry(_) | Self::Newman(_) => Some(geometric_mean),
            Self::Eigen(_) => Some(l2_norm),
            Self::PageRank(_) => Some(sum),
            Self::Counting | Self::AverageWinRate | Self::Elo(_) => None,
        }
    }

    /// The remedy when the scores exist only for one strongly connected group.
    fn hint(&self) -> Option<&'static str> {
        match self {
            Self::BradleyTerry(options) => {
                (options.smoothing == 0.0).then_some("set smoothing > 0")
            }
            Self::Newman(_) => Some("use bradley_terry with smoothing > 0"),
            Self::Eigen(_) => Some("use pagerank, or bradley_terry with smoothing > 0"),
            _ => None,
        }
    }

    /// Checks the options in the order of the Python reference.
    ///
    /// # Errors
    ///
    /// Returns an error if an option is invalid.
    pub fn check(&self, win_weight: f64, tie_weight: f64) -> Result<(), Error> {
        if matches!(self, Self::Elo(_)) {
            return Ok(());
        }

        check_non_negative("win_weight", win_weight)?;
        check_non_negative("tie_weight", tie_weight)?;

        match *self {
            Self::BradleyTerry(BradleyTerry {
                tolerance,
                smoothing,
                ..
            }) => {
                check_tolerance(tolerance)?;
                check_non_negative("smoothing", smoothing)
            }
            Self::Newman(Newman {
                v_init, tolerance, ..
            }) => {
                check_tolerance(tolerance)?;
                check_non_negative("v_init", v_init)
            }
            Self::Eigen(Eigen { tolerance, .. }) => check_tolerance(tolerance),
            Self::PageRank(PageRank {
                damping, tolerance, ..
            }) => {
                check_tolerance(tolerance)?;
                check_damping(damping)
            }
            _ => Ok(()),
        }
    }

    /// Counts the wins and ties of the comparisons after checking that the scores exist.
    fn compared(
        &self,
        comparisons: &Comparisons,
        weights: &ArrayView1<f64>,
        tie_weight: f64,
    ) -> Result<Compared, Error> {
        let result = compared(
            &comparisons.xs,
            &comparisons.ys,
            &comparisons.winners,
            weights,
            comparisons.total,
            comparisons.win_weight,
            tie_weight,
        )?;

        if let Some(hint) = self.hint() {
            let groups = separation(&(&result.wins + &result.ties).view());

            if groups.len() > 1 {
                let groups = elements(groups, &result.present);
                return Err(Error::Separated { groups, hint });
            }
        }

        let Compared {
            wins,
            ties,
            present,
        } = &result;

        match self {
            Self::BradleyTerry(BradleyTerry { smoothing, .. }) => {
                let matrix = wins + ties;
                let scale = scale(&matrix);
                check_links(&(matrix / scale), smoothing / scale, present)?;
            }
            Self::Newman(_) => {
                if ties.iter().any(|&t| t > 0.0)
                    && !tie_parameter_exists(&wins.view(), &ties.view())
                {
                    return Err(Error::UndefinedTieParameter);
                }

                let scale = scale(&(wins + ties));
                check_links(&(wins / scale + ties / scale), 0.0, present)?;
            }
            _ => {}
        }

        Ok(result)
    }

    /// Checks that the scores of the comparisons exist, without computing them.
    ///
    /// # Errors
    ///
    /// Returns the error of [`Method::fit`] unless only the iterations can show it.
    pub fn check_comparisons(&self, comparisons: &Comparisons) -> Result<(), Error> {
        let tie_weight = comparisons.tie_weight.unwrap_or_else(|| self.tie_weight());
        self.check(comparisons.win_weight, tie_weight)?;
        self.compared(comparisons, &comparisons.weights().view(), tie_weight)
            .map(|_| ())
    }

    /// Ranks the comparisons, as the method of the same name in Python.
    ///
    /// # Errors
    ///
    /// Returns an error if an option or the input is invalid, or the scores do not exist.
    #[expect(clippy::too_many_lines)]
    pub fn fit(&self, comparisons: &Comparisons) -> Result<Fit, Error> {
        let tie_weight = comparisons.tie_weight.unwrap_or_else(|| self.tie_weight());
        self.check(comparisons.win_weight, tie_weight)?;

        let weights = comparisons.weights();
        let weights = &weights.view();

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
                } = self.compared(comparisons, weights, tie_weight)?;
                let matrix = &wins + &ties;
                let scores = if matches!(self, Self::Counting) {
                    counting(&matrix.view())?
                } else {
                    average_win_rate(&matrix.view())?
                };
                Ok(fit(scores, present, None, None))
            }
            Self::BradleyTerry(BradleyTerry {
                tolerance,
                limit,
                smoothing,
            }) => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights, tie_weight)?;
                let matrix = &wins + &ties;
                let scale = scale(&matrix);
                let matrix = matrix / scale;
                let smoothing = smoothing / scale;
                let (scores, convergence) =
                    bradley_terry(&matrix.view(), smoothing, tolerance, limit)?;
                Ok(fit(scores, present, Some(convergence), None))
            }
            Self::Newman(Newman {
                v_init,
                tolerance,
                limit,
            }) => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights, tie_weight)?;
                let scale = scale(&(&wins + &ties));
                let (wins, ties) = (wins / scale, ties / scale);
                let (scores, v, convergence) =
                    newman(&wins.view(), &ties.view(), v_init, tolerance, limit)?;
                Ok(fit(scores, present, Some(convergence), Some(v)))
            }
            Self::Eigen(Eigen { tolerance, limit }) => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights, tie_weight)?;
                let matrix = &wins + &ties;
                let scale = scale(&matrix);
                let (scores, convergence) = eigen(&(matrix / scale).view(), tolerance, limit)?;
                Ok(fit(scores, present, Some(convergence), None))
            }
            Self::PageRank(PageRank {
                damping,
                tolerance,
                limit,
            }) => {
                let Compared {
                    wins,
                    ties,
                    present,
                } = self.compared(comparisons, weights, tie_weight)?;
                let (scores, convergence) =
                    pagerank(&(&wins + &ties).view(), damping, tolerance, limit)?;
                Ok(fit(scores, present, Some(convergence), None))
            }
            Self::Elo(Elo {
                initial,
                base,
                scale,
                k,
            }) => {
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
                    tie_weight,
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
    /// The number of groups with comparisons of every element of the index.
    pub n_clusters: Vec<usize>,
    /// How the first resample whose iterative fit did not converge stopped.
    pub unconverged: Option<Convergence>,
}

/// Refits the method on resampled comparisons, as `evalica.bootstrap` in Python.
///
/// Every resample is how many times it draws each group, as [`resamples`] gives, and `groups` maps every
/// comparison to its group, so a resample weighs comparison `i` by `weights[i] * resample[groups[i]]`.
/// A resample whose scores do not exist gives a row of NaN, as does an element without comparisons.
/// Scores defined up to a scale are rescaled to the norm of the full fit on the elements they share.
///
/// # Errors
///
/// Returns an error if the input is invalid, the full fit has no scores, or a resample fails for a reason
/// other than its scores not existing.
pub fn bootstrap<S: Data<Elem = f64>>(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
    resamples: impl IntoIterator<Item = ArrayBase<S, Ix1>>,
) -> Result<Draws, Error> {
    let weights = comparisons.weights();
    let n_groups = groups.iter().max().map_or(0, |&group| group + 1);

    if groups.len() != weights.len() {
        return Err(Error::LengthMismatch);
    }

    let fit = method.fit(comparisons)?;
    let point = fit.expanded();
    let norm = method.norm();
    let mut draws = Vec::new();
    let mut n_resamples = 0;
    let mut unconverged = None;

    for resample in resamples {
        if resample.len() != n_groups {
            return Err(Error::LengthMismatch);
        }

        n_resamples += 1;

        let times: Array1<f64> = weights
            .iter()
            .zip(groups)
            .map(|(&weight, &group)| weight * resample[group])
            .collect();

        let refit = match method.fit(&Comparisons {
            weights: Some(times.view()),
            ..*comparisons
        }) {
            Ok(refit) => refit,
            Err(
                Error::Separated { .. }
                | Error::WeaklyLinked { .. }
                | Error::ScoreRange
                | Error::UndefinedTieParameter,
            ) => {
                draws.resize(draws.len() + comparisons.total, f64::NAN);
                continue;
            }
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

        draws.extend(scores);
    }

    Ok(Draws {
        fit,
        draws: Array2::from_shape_vec((n_resamples, comparisons.total), draws)?,
        n_clusters: n_clusters(method, comparisons, groups),
        unconverged,
    })
}

/// How many times every resample draws each of `n_groups` groups, drawn uniformly with replacement.
pub fn resamples(
    n_groups: usize,
    n_resamples: usize,
    seed: Option<u64>,
) -> impl Iterator<Item = Array1<f64>> {
    let mut rng: StdRng = seed.map_or_else(rand::make_rng, StdRng::seed_from_u64);

    (0..n_resamples).map(move |_| {
        let mut counts = Array1::zeros(n_groups);

        for _ in 0..n_groups {
            counts[rng.random_range(0..n_groups)] += 1.0;
        }

        counts
    })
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
        return Err(Error::InsufficientData(
            "bootstrap needs at least two comparisons, or two clusters".into(),
        ));
    }

    if n_resamples < 2 {
        return Err(Error::Value(
            "n_resamples must be an integer of at least 2".to_owned(),
        ));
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
    /// The sample standard deviation of the draws.
    pub stderr: f64,
}

impl Interval {
    /// The equal-tailed percentile interval of the draws without the missing ones, or nothing with fewer than two draws.
    ///
    /// Efron & Tibshirani (1993), An Introduction to the Bootstrap, Section 13.3.
    pub(crate) fn percentile(
        draws: impl IntoIterator<Item = f64>,
        confidence_level: f64,
    ) -> Option<Self> {
        let mut draws: Vec<f64> = draws.into_iter().filter(|draw| !draw.is_nan()).collect();
        draws.sort_unstable_by(f64::total_cmp);

        if draws.len() < 2 {
            return None;
        }

        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let squares: f64 = draws.iter().map(|draw| (draw - mean).powi(2)).sum();
        let tail = (1.0 - confidence_level) / 2.0;

        Some(Self {
            low: quantile(&draws, tail),
            high: quantile(&draws, 1.0 - tail),
            stderr: (squares / (n - 1.0)).sqrt(),
        })
    }
}

/// The percentile interval of the draws without the missing ones, or the basic interval around the point.
///
/// Davison & Hinkley (1997), Bootstrap Methods and their Application, Section 5.2: the basic interval.
///
/// # Errors
///
/// Returns an error if fewer than two draws are defined.
pub fn interval(
    element: usize,
    draws: &ArrayView1<f64>,
    point: f64,
    confidence_level: f64,
    basic: bool,
) -> Result<Interval, Error> {
    let Interval { low, high, stderr } =
        Interval::percentile(draws.iter().copied(), confidence_level).ok_or_else(|| {
            Error::InsufficientData(
                format!(
                    "fewer than two resamples have a score for {element}; increase n_resamples or use smoothing"
                )
                .into(),
            )
        })?;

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

    use Winner::{Draw, X};

    #[test]
    fn test_fit_absent() {
        let comparisons = Comparisons::new(&[0, 1, 2], &[1, 2, 0], &[X, X, X], 4);
        let fit = Method::from(BradleyTerry::default())
            .fit(&comparisons)
            .unwrap();
        assert_eq!(fit.present, vec![true, true, true, false]);
        assert!(fit.expanded()[3].is_nan());
        assert_relative_eq!(fit.scores[0], fit.scores[1], max_relative = 1e-6);
    }

    #[test]
    fn test_bootstrap_undefined_and_rescaled() {
        let comparisons = Comparisons::new(&[0, 1, 2, 0], &[1, 2, 0, 3], &[X, X, X, Draw], 4);
        let counts = array![
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0]
        ];
        let result = bootstrap(
            &BradleyTerry::default().into(),
            &comparisons,
            &[0, 1, 2, 3],
            counts.rows(),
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
        let comparisons = Comparisons::new(&[0, 1], &[1, 2], &[X, X], 3);

        for (groups, n_groups) in [(vec![0, 1], 3), (vec![0], 1)] {
            let resamples = [Array1::<f64>::zeros(n_groups)];
            let error = bootstrap(&Method::Counting, &comparisons, &groups, resamples);
            assert_eq!(error, Err(Error::LengthMismatch));
        }
    }

    #[test]
    fn test_resamples() {
        let counts: Vec<_> = resamples(5, 100, Some(0)).collect();
        assert_eq!(counts.len(), 100);
        assert!(
            counts
                .iter()
                .all(|resample| (resample.sum() - 5.0).abs() < f64::EPSILON)
        );
        assert_eq!(counts, resamples(5, 100, Some(0)).collect::<Vec<_>>());
    }

    #[test]
    fn test_weights() {
        let comparisons = Comparisons::new(&[0, 1, 0], &[1, 2, 2], &[X, X, Draw], 3);
        let explicit = Comparisons {
            weights: Some((&[1.0; 3]).into()),
            tie_weight: Some(0.5),
            ..comparisons
        };
        let counting = Method::Counting.fit(&comparisons).unwrap();
        assert_eq!(counting, Method::Counting.fit(&explicit).unwrap());

        let newman = Method::from(Newman::default());
        assert_ne!(
            newman.fit(&comparisons).unwrap(),
            newman.fit(&explicit).unwrap()
        );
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

        assert!(interval(0, &array![1.0, f64::NAN].view(), 0.0, 0.5, false).is_err());
    }

    #[test]
    fn test_check_bootstrap() {
        assert!(check_bootstrap(1, 10, 0.95).is_err());
        assert!(check_bootstrap(2, 1, 0.95).is_err());
        assert!(check_bootstrap(2, 10, 1.0).is_err());
        assert!(check_bootstrap(2, 10, 0.95).is_ok());
    }
}
