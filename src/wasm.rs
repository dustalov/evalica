use crate::Winner;
use crate::alpha::{self, Distance};
use crate::checks::{FEW_CLUSTERS, check_confidence_level, few_draws};
use crate::covariance::covariance;
use crate::error::Error;
use crate::leaderboard::{next_pairs, rank_covariance, rank_draws};
use crate::method::{
    BASE, Comparisons, DAMPING, Fit, INITIAL, K, LIMIT, Method, NEWMAN_TIE_WEIGHT, SCALE,
    SMOOTHING, TIE_WEIGHT, TOLERANCE, V_INIT, WIN_WEIGHT, bootstrap, check_bootstrap, interval,
    resample_counts,
};
use ndarray::{Array2, ArrayView1, ArrayView2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use wasm_bindgen::prelude::*;

const DISTANCE: &str = "nominal";
const N_RESAMPLES: usize = 5000;
const CONFIDENCE_LEVEL: f64 = 0.95;
const BOOTSTRAP_N_RESAMPLES: usize = 1000;
const BOOTSTRAP_METHOD: &str = "percentile";
const N_SIMULATIONS: usize = 10_000;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn warn(message: &str);
}

/// Every error reaches JavaScript as an `Error` whose `name` is the name of the Python exception;
/// `SeparationError` has the `groups`.
impl From<Error> for JsValue {
    fn from(error: Error) -> Self {
        let thrown = js_sys::Error::new(&error.to_string());
        thrown.set_name(error.name());

        if let Error::Separated { groups, .. } = &error {
            let groups: js_sys::Array = groups
                .iter()
                .map(|group| {
                    group
                        .iter()
                        .map(|&index| Self::from(index))
                        .collect::<js_sys::Array>()
                })
                .collect();

            js_sys::Reflect::set(&thrown, &Self::from_str("groups"), &groups)
                .expect("a new Error accepts any property");
        }

        thrown.into()
    }
}

/// The scores of the elements compared with at least one other element.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct Ranking {
    /// The scores, in the order of `elements`.
    pub scores: Vec<f64>,
    /// The indices of the scored elements.
    pub elements: Vec<usize>,
    /// The indices of the elements without comparisons, which have no scores.
    pub absent: Vec<usize>,
    /// The number of iterations of an iterative method.
    pub iterations: Option<usize>,
    /// The tie parameter of Newman's method.
    pub v: Option<f64>,
}

impl Ranking {
    /// Keeps the scores of the present elements and warns, as Python does, when the method stopped before converging.
    fn from_fit(method: &Method, fit: &Fit) -> Self {
        let (elements, absent) = (0..fit.present.len()).partition(|&i| fit.present[i]);

        if let Some(convergence) = fit.convergence.filter(|convergence| !convergence.converged) {
            warn(&format!(
                "{} did not converge in {} iterations; increase limit",
                method.name(),
                convergence.iterations
            ));
        }

        Self {
            scores: fit.scores.to_vec(),
            elements,
            absent,
            iterations: fit.convergence.map(|convergence| convergence.iterations),
            v: fit.v,
        }
    }
}

/// Krippendorff's alpha with its disagreements.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alpha {
    /// The alpha value.
    pub alpha: f64,
    /// The observed disagreement.
    pub observed: f64,
    /// The expected disagreement.
    pub expected: f64,
}

/// Krippendorff's alpha with its closed-form confidence interval.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlphaConfidenceInterval {
    /// The alpha value.
    pub alpha: f64,
    /// The observed disagreement.
    pub observed: f64,
    /// The expected disagreement.
    pub expected: f64,
    /// The standard error of alpha.
    pub stderr: f64,
    /// The lower bound of the confidence interval.
    pub low: f64,
    /// The upper bound of the confidence interval.
    pub high: f64,
}

/// The bootstrap of Krippendorff's alpha.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct AlphaBootstrap {
    /// The alpha value.
    pub alpha: f64,
    /// The observed disagreement.
    pub observed: f64,
    /// The expected disagreement.
    pub expected: f64,
    /// The standard error of alpha.
    pub stderr: f64,
    /// The lower bound of the confidence interval.
    pub low: f64,
    /// The upper bound of the confidence interval.
    pub high: f64,
    /// The bootstrap distribution of alpha; `NaN` when the ratings of a resample do not vary.
    pub distribution: Vec<f64>,
}

/// Rank intervals from bootstrap draws, in the order of the elements.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct RankIntervals {
    /// The best rank that each element can have; 1 is the best.
    #[wasm_bindgen(js_name = "rankLow")]
    pub rank_low: Vec<usize>,
    /// The worst rank that each element can have.
    #[wasm_bindgen(js_name = "rankHigh")]
    pub rank_high: Vec<usize>,
    /// The lower bounds of the per-element percentile intervals.
    pub low: Vec<f64>,
    /// The upper bounds of the per-element percentile intervals.
    pub high: Vec<f64>,
    /// The share of the draws without a score for each element.
    pub missing: Vec<f64>,
    /// Whether element `i` is clearly better than element `j`, at `i * n + j`.
    pub better: Vec<u8>,
}

/// The log-scores of a pairwise method with their covariance.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct Covariance {
    /// The logarithms of the scores, which sum to zero, in the order of `elements`.
    pub scores: Vec<f64>,
    /// The indices of the scored elements.
    pub elements: Vec<usize>,
    /// The indices of the elements without comparisons, which have no scores.
    pub absent: Vec<usize>,
    /// The number of iterations of the method.
    pub iterations: Option<usize>,
    /// The tie parameter of Newman's method.
    pub v: Option<f64>,
    /// The covariance of the log-scores, row-major.
    pub cov: Vec<f64>,
}

#[wasm_bindgen]
impl Covariance {
    /// Finds the rank intervals of the elements, as `evalica.rank_intervals(result)` in Python,
    /// which draws the normal deviations from another generator.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when the confidence level is outside (0, 1), or `nSimulations` is zero.
    #[wasm_bindgen(js_name = "rankIntervals")]
    pub fn rank_intervals(
        &self,
        confidence_level: Option<f64>,
        simultaneous: Option<bool>,
        n_simulations: Option<usize>,
        random_state: Option<u64>,
    ) -> Result<RankIntervals, Error> {
        rank_intervals_from_covariance_wasm(
            &self.scores,
            &self.cov,
            confidence_level,
            simultaneous,
            n_simulations,
            random_state,
        )
    }
}

/// The bootstrap of a ranking method, in the order of the scored elements.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct Bootstrap {
    /// The scores of the full fit.
    pub scores: Vec<f64>,
    /// The indices of the scored elements.
    pub elements: Vec<usize>,
    /// The indices of the elements without comparisons, which have no scores.
    pub absent: Vec<usize>,
    /// The lower bounds of the confidence intervals.
    pub low: Vec<f64>,
    /// The upper bounds of the confidence intervals.
    pub high: Vec<f64>,
    /// The standard errors of the scores.
    pub stderr: Vec<f64>,
    /// The share of resamples in which each element has no score.
    pub missing: Vec<f64>,
    /// The draws, row-major: one row of the scored elements per resample, with `NaN` for a missing draw.
    pub distribution: Vec<f64>,
    compares_ratios: bool,
}

#[wasm_bindgen]
impl Bootstrap {
    /// Finds the rank intervals of the elements, as `evalica.rank_intervals(result)` in Python.
    ///
    /// The scores of Bradley–Terry and Newman are ranked, and `low` and `high` given, as logarithms.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when an element has fewer than two draws, or the confidence level is outside (0, 1).
    #[wasm_bindgen(js_name = "rankIntervals")]
    pub fn rank_intervals(
        &self,
        confidence_level: Option<f64>,
        simultaneous: Option<bool>,
    ) -> Result<RankIntervals, Error> {
        if !self.compares_ratios {
            return rank_intervals_wasm(
                &self.scores,
                &self.distribution,
                confidence_level,
                simultaneous,
            );
        }

        let logarithms = |values: &[f64]| values.iter().map(|value| value.ln()).collect::<Vec<_>>();
        rank_intervals_wasm(
            &logarithms(&self.scores),
            &logarithms(&self.distribution),
            confidence_level,
            simultaneous,
        )
    }
}

fn winners_view(winners: &[u8]) -> Result<ArrayView1<'_, Winner>, Error> {
    Winner::view_from(&ArrayView1::from(winners))
}

/// `ArrayView2::from_shape` accepts slices longer than the shape, so check the exact length.
fn codes_view(
    codes: &[i64],
    n_units: usize,
    n_raters: usize,
) -> Result<ArrayView2<'_, i64>, Error> {
    if n_units.checked_mul(n_raters) != Some(codes.len()) {
        return Err(Error::LengthMismatch);
    }

    Ok(ArrayView2::from_shape((n_units, n_raters), codes)?)
}

/// Ranks the comparisons with the method, checking the options before the input as Python does.
#[allow(clippy::too_many_arguments)]
fn rank(
    method: Method,
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: f64,
    tie_weight: f64,
) -> Result<Ranking, Error> {
    method.check(win_weight, tie_weight)?;
    let weights = weights.unwrap_or_else(|| vec![1.0; xs.len()]);
    let comparisons = comparisons(xs, ys, winners, total, win_weight, tie_weight)?;
    let fit = method.fit(&comparisons, &ArrayView1::from(&weights))?;
    Ok(Ranking::from_fit(&method, &fit))
}

fn comparisons<'a>(
    xs: &'a [usize],
    ys: &'a [usize],
    winners: &'a [u8],
    total: usize,
    win_weight: f64,
    tie_weight: f64,
) -> Result<Comparisons<'a>, Error> {
    Ok(Comparisons {
        xs: ArrayView1::from(xs),
        ys: ArrayView1::from(ys),
        winners: winners_view(winners)?,
        total,
        win_weight,
        tie_weight,
    })
}

#[wasm_bindgen(js_name = "counting")]
/// Counts the wins of every element, as `evalica.counting` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid.
pub fn counting_wasm(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
) -> Result<Ranking, Error> {
    rank(
        Method::Counting,
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
    )
}

#[wasm_bindgen(js_name = "averageWinRate")]
/// Averages the pairwise win rates of every element, as `evalica.average_win_rate` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid.
pub fn average_win_rate_wasm(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
) -> Result<Ranking, Error> {
    rank(
        Method::AverageWinRate,
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
    )
}

#[wasm_bindgen(js_name = "bradleyTerry")]
/// Computes the Bradley–Terry scores, as `evalica.bradley_terry` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the scores do not exist.
#[allow(clippy::too_many_arguments)]
pub fn bradley_terry_wasm(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
    tolerance: Option<f64>,
    limit: Option<usize>,
    smoothing: Option<f64>,
) -> Result<Ranking, Error> {
    rank(
        MethodJs::bradley_terry(tolerance, limit, smoothing).0,
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
    )
}

#[wasm_bindgen(js_name = "newman")]
/// Computes Newman's scores and tie parameter, as `evalica.newman` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the scores do not exist.
#[allow(clippy::too_many_arguments)]
pub fn newman_wasm(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    v_init: Option<f64>,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
    tolerance: Option<f64>,
    limit: Option<usize>,
) -> Result<Ranking, Error> {
    rank(
        MethodJs::newman(v_init, tolerance, limit).0,
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(NEWMAN_TIE_WEIGHT),
    )
}

#[wasm_bindgen(js_name = "eigen")]
/// Computes the eigenvector scores, as `evalica.eigen` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the scores do not exist.
#[allow(clippy::too_many_arguments)]
pub fn eigen_wasm(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
    tolerance: Option<f64>,
    limit: Option<usize>,
) -> Result<Ranking, Error> {
    rank(
        MethodJs::eigen(tolerance, limit).0,
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
    )
}

#[wasm_bindgen(js_name = "pagerank")]
/// Computes the `PageRank` scores, as `evalica.pagerank` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid.
#[allow(clippy::too_many_arguments)]
pub fn pagerank_wasm(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    damping: Option<f64>,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
    tolerance: Option<f64>,
    limit: Option<usize>,
) -> Result<Ranking, Error> {
    rank(
        MethodJs::pagerank(damping, tolerance, limit).0,
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
    )
}

#[wasm_bindgen(js_name = "elo")]
/// Computes the Elo ratings, as `evalica.elo` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the ratings could overflow.
#[allow(clippy::too_many_arguments)]
pub fn elo_wasm(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    initial: Option<f64>,
    base: Option<f64>,
    scale: Option<f64>,
    k: Option<f64>,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
) -> Result<Ranking, Error> {
    rank(
        MethodJs::elo(initial, base, scale, k).0,
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
    )
}

/// A ranking method with its options, for `bootstrap`.
#[wasm_bindgen(js_name = "Method")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MethodJs(Method);

#[wasm_bindgen(js_class = "Method")]
impl MethodJs {
    /// Counts the wins, as `evalica.counting`.
    #[wasm_bindgen]
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn counting() -> Self {
        Self(Method::Counting)
    }

    /// Averages the pairwise win rates, as `evalica.average_win_rate`.
    #[wasm_bindgen(js_name = "averageWinRate")]
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn average_win_rate() -> Self {
        Self(Method::AverageWinRate)
    }

    /// The Bradley–Terry scores, as `evalica.bradley_terry`.
    #[wasm_bindgen(js_name = "bradleyTerry")]
    #[must_use]
    pub fn bradley_terry(
        tolerance: Option<f64>,
        limit: Option<usize>,
        smoothing: Option<f64>,
    ) -> Self {
        Self(Method::BradleyTerry {
            tolerance: tolerance.unwrap_or(TOLERANCE),
            limit: limit.unwrap_or(LIMIT),
            smoothing: smoothing.unwrap_or(SMOOTHING),
        })
    }

    /// Newman's scores, as `evalica.newman`.
    #[wasm_bindgen]
    #[must_use]
    pub fn newman(v_init: Option<f64>, tolerance: Option<f64>, limit: Option<usize>) -> Self {
        Self(Method::Newman {
            v_init: v_init.unwrap_or(V_INIT),
            tolerance: tolerance.unwrap_or(TOLERANCE),
            limit: limit.unwrap_or(LIMIT),
        })
    }

    /// The eigenvector scores, as `evalica.eigen`.
    #[wasm_bindgen]
    #[must_use]
    pub fn eigen(tolerance: Option<f64>, limit: Option<usize>) -> Self {
        Self(Method::Eigen {
            tolerance: tolerance.unwrap_or(TOLERANCE),
            limit: limit.unwrap_or(LIMIT),
        })
    }

    /// The `PageRank` scores, as `evalica.pagerank`.
    #[wasm_bindgen]
    #[must_use]
    pub fn pagerank(damping: Option<f64>, tolerance: Option<f64>, limit: Option<usize>) -> Self {
        Self(Method::PageRank {
            damping: damping.unwrap_or(DAMPING),
            tolerance: tolerance.unwrap_or(TOLERANCE),
            limit: limit.unwrap_or(LIMIT),
        })
    }

    /// The Elo ratings, as `evalica.elo`.
    #[wasm_bindgen]
    #[must_use]
    pub fn elo(
        initial: Option<f64>,
        base: Option<f64>,
        scale: Option<f64>,
        k: Option<f64>,
    ) -> Self {
        Self(Method::Elo {
            initial: initial.unwrap_or(INITIAL),
            base: base.unwrap_or(BASE),
            scale: scale.unwrap_or(SCALE),
            k: k.unwrap_or(K),
        })
    }
}

#[wasm_bindgen(js_name = "alpha")]
#[allow(clippy::needless_pass_by_value)]
/// Computes Krippendorff's alpha of factorized ratings, as `evalica.alpha` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown, the input is invalid,
/// or the ratings do not vary.
pub fn alpha_wasm(
    codes: &[i64],
    unique_values: &[f64],
    n_units: usize,
    n_raters: usize,
    distance: Option<String>,
) -> Result<Alpha, Error> {
    let distance = Distance::parse(distance.as_deref().unwrap_or(DISTANCE))?;
    let codes = codes_view(codes, n_units, n_raters)?;
    let (alpha, observed, expected) =
        alpha::alpha_from_factorized(&codes, unique_values, distance)?;

    Ok(Alpha {
        alpha,
        observed,
        expected,
    })
}

#[wasm_bindgen(js_name = "alphaConfidenceInterval")]
/// Computes the closed-form confidence interval of Krippendorff's alpha of factorized ratings,
/// as `evalica.alpha_confidence_interval` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown, the input is invalid,
/// the ratings do not vary, or fewer than two units or clusters have two or more ratings.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
pub fn alpha_confidence_interval_wasm(
    codes: &[i64],
    unique_values: &[f64],
    n_units: usize,
    n_raters: usize,
    distance: Option<String>,
    clusters: Option<Vec<usize>>,
    confidence_level: Option<f64>,
) -> Result<AlphaConfidenceInterval, Error> {
    let clustered = clusters.is_some();
    let result = alpha::alpha_confidence_interval_from_factorized(
        &codes_view(codes, n_units, n_raters)?,
        unique_values,
        Distance::parse(distance.as_deref().unwrap_or(DISTANCE))?,
        &clusters.unwrap_or_else(|| (0..n_units).collect()),
        confidence_level.unwrap_or(CONFIDENCE_LEVEL),
    )?;

    warn_if_no_width(result.alpha, result.stderr);

    if clustered {
        warn_if_few_clusters(result.n_clusters);
    } else {
        warn_if_few_units(result.n_clusters);
    }

    Ok(AlphaConfidenceInterval {
        alpha: result.alpha,
        observed: result.observed,
        expected: result.expected,
        stderr: result.stderr,
        low: result.low,
        high: result.high,
    })
}

#[wasm_bindgen(js_name = "alphaBootstrap")]
/// Bootstraps Krippendorff's alpha of factorized ratings, as `evalica.alpha_bootstrap` in Python.
///
/// Every resample draws whole units, or whole clusters of them, with replacement. A resample whose ratings do not vary has no alpha:
/// it is `NaN` in the distribution and left out of the interval.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown, the input is invalid,
/// the ratings do not vary, or fewer than two units or clusters have two or more ratings.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
pub fn alpha_bootstrap_wasm(
    codes: &[i64],
    unique_values: &[f64],
    n_units: usize,
    n_raters: usize,
    distance: Option<String>,
    clusters: Option<Vec<usize>>,
    n_resamples: Option<usize>,
    confidence_level: Option<f64>,
    random_state: Option<u64>,
) -> Result<AlphaBootstrap, Error> {
    let confidence_level = confidence_level.unwrap_or(CONFIDENCE_LEVEL);
    check_confidence_level(confidence_level)?;

    let distance = Distance::parse(distance.as_deref().unwrap_or(DISTANCE))?;
    let codes = codes_view(codes, n_units, n_raters)?;
    let clustered = clusters.is_some();
    let clusters = groups(clusters, n_units)?;
    let units = alpha::pairable_units(&codes);
    let groups = groups(
        Some(units.iter().map(|&unit| clusters[unit]).collect()),
        units.len(),
    )?;
    let n_groups = groups.iter().max().map_or(0, |&group| group + 1);
    let n_resamples = n_resamples.unwrap_or(N_RESAMPLES);
    let result = alpha::alpha_bootstrap_from_factorized(
        &codes.select(ndarray::Axis(0), &units).view(),
        unique_values,
        distance,
        &groups,
        &resample_counts(n_groups, n_resamples, random_state).view(),
    )?;
    let interval = alpha::percentile_interval(&result.distribution, confidence_level)?;
    let undefined = result
        .distribution
        .iter()
        .filter(|draw| draw.is_nan())
        .count();

    if undefined > 0 {
        warn(&format!(
            "{undefined} of {n_resamples} resamples have no alpha and are left out, which can narrow the interval"
        ));
    }

    warn_if_no_width(result.alpha, interval.stderr);

    if clustered {
        warn_if_few_clusters(n_groups);
    } else {
        warn_if_few_units(n_groups);
    }

    Ok(AlphaBootstrap {
        alpha: result.alpha,
        observed: result.observed,
        expected: result.expected,
        stderr: interval.stderr,
        low: interval.low,
        high: interval.high,
        distribution: result.distribution,
    })
}

#[wasm_bindgen(js_name = "rankIntervals")]
/// Finds the rank intervals of the scores from bootstrap draws, as `evalica.rank_intervals(scores, draws=...)` in Python.
///
/// The draws are row-major, one row of all the elements per resample, with `NaN` for a missing draw.
///
/// # Errors
///
/// Throws a `ValueError` when the scores are not finite, the draws do not fit the scores,
/// an element has fewer than two draws, or the confidence level is outside (0, 1).
#[allow(clippy::needless_pass_by_value)]
pub fn rank_intervals_wasm(
    scores: &[f64],
    draws: &[f64],
    confidence_level: Option<f64>,
    simultaneous: Option<bool>,
) -> Result<RankIntervals, Error> {
    let n = scores.len();

    if n > 0 && draws.len() % n != 0 {
        return Err(Error::Value(format!(
            "draws must be resamples x {n} elements, not {} values",
            draws.len()
        )));
    }

    let draws = ArrayView2::from_shape((draws.len().checked_div(n).unwrap_or(0), n), draws)?;
    let confidence_level = confidence_level.unwrap_or(CONFIDENCE_LEVEL);
    let result = rank_draws(
        &ArrayView1::from(scores),
        &draws,
        confidence_level,
        simultaneous.unwrap_or(true),
    )?;
    let threshold = few_draws(confidence_level);
    let present: Vec<usize> = draws
        .columns()
        .into_iter()
        .map(|column| column.iter().filter(|draw| !draw.is_nan()).count())
        .collect();
    let few: Vec<usize> = (0..n).filter(|&i| present[i] < threshold).collect();

    if let Some(fewest) = few.iter().map(|&i| present[i]).min() {
        warn(&format!(
            "only {fewest} draws for {few:?}; with fewer than {threshold}, elements can look clearly better by chance"
        ));
    }

    Ok(RankIntervals {
        rank_low: result
            .ranks
            .n_better
            .iter()
            .map(|better| 1 + better)
            .collect(),
        rank_high: result.ranks.n_worse.iter().map(|worse| n - worse).collect(),
        low: result.low.to_vec(),
        high: result.high.to_vec(),
        missing: result.missing.to_vec(),
        better: result
            .ranks
            .better
            .iter()
            .map(|&better| u8::from(better))
            .collect(),
    })
}

#[wasm_bindgen(js_name = "rankIntervalsFromCovariance")]
/// Finds the rank intervals of the scores from their covariance, as `evalica.rank_intervals(scores, cov=...)`
/// in Python, which draws the normal deviations from another generator.
///
/// The covariance is row-major, such as the `cov` of `covariance(...)` with its `scores`.
///
/// # Errors
///
/// Throws a `ValueError` when the scores are not finite, the covariance is not a symmetric positive
/// semi-definite matrix of their size, the confidence level is outside (0, 1), or `nSimulations` is zero.
#[allow(clippy::needless_pass_by_value)]
pub fn rank_intervals_from_covariance_wasm(
    scores: &[f64],
    cov: &[f64],
    confidence_level: Option<f64>,
    simultaneous: Option<bool>,
    n_simulations: Option<usize>,
    random_state: Option<u64>,
) -> Result<RankIntervals, Error> {
    let n = scores.len();

    if cov.len() != n * n {
        return Err(Error::Value(format!(
            "cov must be {n} x {n}, not {} values",
            cov.len()
        )));
    }

    let result = rank_covariance(
        &ArrayView1::from(scores),
        &ArrayView2::from_shape((n, n), cov)?,
        confidence_level.unwrap_or(CONFIDENCE_LEVEL),
        simultaneous.unwrap_or(true),
        n_simulations.unwrap_or(N_SIMULATIONS),
        random_state,
    )?;

    Ok(RankIntervals {
        rank_low: result
            .ranks
            .n_better
            .iter()
            .map(|better| 1 + better)
            .collect(),
        rank_high: result.ranks.n_worse.iter().map(|worse| n - worse).collect(),
        low: result.low.to_vec(),
        high: result.high.to_vec(),
        missing: vec![0.0; n],
        better: result
            .ranks
            .better
            .iter()
            .map(|&better| u8::from(better))
            .collect(),
    })
}

/// The pairs to compare next, as element indices.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq, Eq)]
pub struct Pairs {
    /// The first element of each pair.
    pub xs: Vec<usize>,
    /// The second element of each pair.
    pub ys: Vec<usize>,
}

#[wasm_bindgen(js_name = "nextPairs")]
/// Chooses the pairs to compare next, as `evalica.next_pairs` in Python, which draws from another generator.
///
/// The `elements` are the indices of the ranked elements out of `total`, such as `bradleyTerry(...).elements`,
/// and the ranks are theirs, such as `rankIntervals(...).rankLow` and `.rankHigh`. No pairs mean the top is found.
///
/// # Errors
///
/// Throws a `ValueError` when there are fewer than two elements, `top` or `size` is zero, an element repeats,
/// or the ranks do not satisfy `1 <= rankLow <= rankHigh <= elements.length`; a `LengthMismatchError` when
/// `elements` and the ranks differ in length, and an `IndexError` when an element is outside `total`.
#[allow(clippy::needless_pass_by_value)]
pub fn next_pairs_wasm(
    elements: &[usize],
    rank_low: &[usize],
    rank_high: &[usize],
    total: usize,
    top: usize,
    size: Option<usize>,
    random_state: Option<u64>,
) -> Result<Pairs, Error> {
    let size = size.unwrap_or(1);

    if size == 0 {
        return Err(Error::Value("size must be a positive integer".to_owned()));
    }

    let mut rng: StdRng =
        random_state.map_or_else(|| StdRng::from_rng(&mut rand::rng()), StdRng::seed_from_u64);
    let uniforms = Array2::from_shape_simple_fn((size, 2), || rng.random::<f64>());
    let (xs, ys) = next_pairs(
        total,
        &ArrayView1::from(elements),
        &ArrayView1::from(rank_low),
        &ArrayView1::from(rank_high),
        top,
        &uniforms.view(),
    )?;

    Ok(Pairs { xs, ys })
}

fn warn_if_no_width(alpha: f64, stderr: f64) {
    if alpha::has_no_width(alpha, stderr) {
        warn(
            "the interval has no width, which does not mean that alpha is certain: \
             the raters never disagree, or every unit changes alpha equally",
        );
    }
}

fn warn_if_few_units(n_units: usize) {
    if n_units < FEW_CLUSTERS {
        warn(&format!(
            "only {n_units} units with two or more ratings; with fewer than {FEW_CLUSTERS}, the interval can be too narrow"
        ));
    }
}

fn warn_if_few_clusters(n_clusters: usize) {
    if n_clusters < FEW_CLUSTERS {
        warn(&format!(
            "only {n_clusters} clusters; with fewer than {FEW_CLUSTERS}, the intervals can be too narrow"
        ));
    }
}

/// Codes every cluster by its first appearance, as `pandas.factorize` does; without clusters, every comparison is its own.
fn groups(clusters: Option<Vec<usize>>, n: usize) -> Result<Vec<usize>, Error> {
    let Some(clusters) = clusters else {
        return Ok((0..n).collect());
    };

    if clusters.len() != n {
        return Err(Error::LengthMismatch);
    }

    let mut codes = std::collections::HashMap::new();

    Ok(clusters
        .into_iter()
        .map(|cluster| {
            let next = codes.len();
            *codes.entry(cluster).or_insert(next)
        })
        .collect())
}

#[wasm_bindgen(js_name = "bootstrap")]
/// Computes bootstrap confidence intervals of a ranking method, as `evalica.bootstrap` in Python.
///
/// Every resample draws the comparisons, or whole clusters of them, with replacement and refits the method;
/// a missing draw is `NaN` and left out of the intervals. The interval is percentile or basic; `BCa` is only in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input or an option is invalid,
/// the full fit has no scores, or an element has no score in any resample.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
pub fn bootstrap_wasm(
    method: &MethodJs,
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
    clusters: Option<Vec<usize>>,
    n_resamples: Option<usize>,
    confidence_level: Option<f64>,
    bootstrap_method: Option<String>,
    random_state: Option<u64>,
) -> Result<Bootstrap, Error> {
    let weights = weights.unwrap_or_else(|| vec![1.0; xs.len()]);

    if weights.len() != xs.len() {
        return Err(Error::LengthMismatch);
    }

    let clustered = clusters.is_some();
    let groups = groups(clusters, xs.len())?;
    let n_groups = groups.iter().max().map_or(0, |&group| group + 1);
    let n_resamples = n_resamples.unwrap_or(BOOTSTRAP_N_RESAMPLES);
    let confidence_level = confidence_level.unwrap_or(CONFIDENCE_LEVEL);
    check_bootstrap(n_groups, n_resamples, confidence_level)?;

    let basic = match bootstrap_method.as_deref().unwrap_or(BOOTSTRAP_METHOD) {
        "percentile" => false,
        "basic" => true,
        "BCa" => {
            return Err(Error::Value(
                "BCa is available only in Python; use percentile or basic".to_owned(),
            ));
        }
        other => {
            return Err(Error::Value(format!(
                "bootstrap_method must be percentile, basic, or BCa, not {other:?}"
            )));
        }
    };

    let win_weight = win_weight.unwrap_or(WIN_WEIGHT);
    let tie_weight = tie_weight.unwrap_or_else(|| method.0.tie_weight());
    method.0.check(win_weight, tie_weight)?;

    let comparisons = comparisons(xs, ys, winners, total, win_weight, tie_weight)?;
    let counts = resample_counts(n_groups, n_resamples, random_state);
    let result = bootstrap(
        &method.0,
        &comparisons,
        &ArrayView1::from(&weights),
        &ArrayView1::from(&groups),
        &counts.view(),
    )?;

    if let Some(convergence) = result.unconverged {
        warn(&format!(
            "{} did not converge in {} iterations; increase limit",
            method.0.name(),
            convergence.iterations
        ));
    }

    let undefined = result
        .draws
        .rows()
        .into_iter()
        .filter(|row| row.iter().all(|draw| draw.is_nan()))
        .count();

    if undefined > 0 && !result.fit.scores.is_empty() {
        warn(&format!(
            "{undefined} of {n_resamples} resamples have no scores and are left out, which can narrow the intervals"
        ));
    }

    if clustered {
        warn_if_few_clusters(n_groups);
    }

    let point = result.fit.expanded();
    let ranking = Ranking::from_fit(&method.0, &result.fit);
    let draws = result.draws.select(ndarray::Axis(1), &ranking.elements);
    let mut bootstrap = Bootstrap {
        scores: ranking.scores,
        elements: ranking.elements,
        absent: ranking.absent,
        low: Vec::new(),
        high: Vec::new(),
        stderr: Vec::new(),
        missing: Vec::new(),
        distribution: draws.iter().copied().collect(),
        compares_ratios: method.0.compares_ratios(),
    };

    for (column, &element) in draws.columns().into_iter().zip(&bootstrap.elements) {
        let interval = interval(element, &column, point[element], confidence_level, basic)?;
        bootstrap.low.push(interval.low);
        bootstrap.high.push(interval.high);
        bootstrap.stderr.push(interval.stderr);
        bootstrap
            .missing
            .push(column.iter().filter(|draw| draw.is_nan()).count() as f64 / n_resamples as f64);
    }

    Ok(bootstrap)
}

#[wasm_bindgen(js_name = "covariance")]
/// Estimates the covariance of the log-scores of Bradley–Terry or Newman, as `evalica.covariance` in Python.
///
/// The clusters group the comparisons that are not independent, such as those of one prompt or user;
/// without them, every comparison is its own cluster. The covariance is row-major, over `elements`.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the method is another one, the input or an option
/// is invalid, the scores do not exist, or the comparisons come from fewer than two clusters.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
pub fn covariance_wasm(
    method: &MethodJs,
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: Option<f64>,
    tie_weight: Option<f64>,
    clusters: Option<Vec<usize>>,
) -> Result<Covariance, Error> {
    let method = &method.0;
    let win_weight = win_weight.unwrap_or(WIN_WEIGHT);
    let tie_weight = tie_weight.unwrap_or_else(|| method.tie_weight());
    method.check(win_weight, tie_weight)?;

    let weights = weights.unwrap_or_else(|| vec![1.0; xs.len()]);
    let clustered = clusters.is_some();
    let groups = groups(clusters, xs.len())?;
    let result = covariance(
        method,
        &comparisons(xs, ys, winners, total, win_weight, tie_weight)?,
        &ArrayView1::from(&weights),
        &ArrayView1::from(&groups),
    )?;
    let ranking = Ranking::from_fit(method, &result.fit);

    if clustered && !ranking.elements.is_empty() {
        warn_if_few_clusters(result.n_clusters);
    }

    Ok(Covariance {
        scores: result.scores.to_vec(),
        elements: ranking.elements,
        absent: ranking.absent,
        iterations: ranking.iterations,
        v: ranking.v,
        cov: result.cov.iter().copied().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use wasm_bindgen_test::*;

    const XS: [usize; 3] = [0, 1, 2];
    const YS: [usize; 3] = [1, 2, 0];
    const CYCLE: [u8; 3] = [1, 1, 1];

    #[wasm_bindgen_test]
    fn test_counting() {
        let result = counting_wasm(&XS, &YS, &CYCLE, 3, None, None, None).unwrap();
        assert_eq!(result.scores, vec![1.0, 1.0, 1.0]);
        assert_eq!(result.elements, vec![0, 1, 2]);
        assert_eq!(result.absent, Vec::<usize>::new());
    }

    #[wasm_bindgen_test]
    fn test_bradley_terry() {
        let result =
            bradley_terry_wasm(&XS, &YS, &CYCLE, 3, None, None, None, None, None, None).unwrap();
        assert_eq!(result.scores.len(), 3);
        assert!(result.iterations.is_some());
    }

    #[wasm_bindgen_test]
    fn test_newman_weights() {
        let ties = [0, 0, 0];
        let both = [1, 0, 1];
        let default = newman_wasm(&XS, &YS, &both, 3, None, None, None, None, None, None).unwrap();
        let explicit = newman_wasm(
            &XS,
            &YS,
            &both,
            3,
            Some(0.5),
            Some(vec![1.0; 3]),
            Some(1.0),
            Some(1.0),
            Some(1e-6),
            Some(100),
        )
        .unwrap();
        assert_eq!(default, explicit);
        assert!(default.v.is_some());

        let unweighted =
            newman_wasm(&XS, &YS, &ties, 3, None, None, None, Some(0.0), None, None).unwrap();
        assert_eq!(unweighted.absent, vec![0, 1, 2]);
    }

    #[wasm_bindgen_test]
    fn test_elo() {
        let result = elo_wasm(
            &[0, 2],
            &[1, 2],
            &[1, 1],
            4,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(result.elements, vec![0, 1]);
        assert_eq!(result.absent, vec![2, 3]);
        assert!(result.scores[0] > result.scores[1]);
    }

    #[wasm_bindgen_test]
    fn test_absent() {
        let result = counting_wasm(&[0, 2], &[1, 2], &[1, 1], 3, None, None, None).unwrap();
        assert_eq!(result.scores, vec![1.0, 0.0]);
        assert_eq!(result.elements, vec![0, 1]);
        assert_eq!(result.absent, vec![2]);
    }

    #[wasm_bindgen_test]
    fn test_alpha() {
        let codes = vec![0, 0, 1, 1, 2, 2];
        let unique_values = vec![1.0, 2.0, 3.0];

        let result = alpha_wasm(&codes, &unique_values, 3, 2, None).unwrap();

        assert_abs_diff_eq!(result.alpha, 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(result.observed, 0.0, epsilon = 1e-12);
    }

    #[wasm_bindgen_test]
    fn test_rank_intervals() {
        let draws = [
            3.1,
            2.0,
            0.0,
            2.9,
            2.1,
            f64::NAN,
            3.0,
            1.9,
            0.1,
            3.05,
            2.0,
            -0.1,
        ];
        let result = rank_intervals_wasm(&[3.0, 2.0, 0.0], &draws, None, None).unwrap();

        assert_eq!(result.rank_low, vec![1, 2, 3]);
        assert_eq!(result.rank_high, vec![1, 2, 3]);
        assert_eq!(result.missing, vec![0.0, 0.0, 0.25]);
        assert_eq!(result.better, vec![0, 1, 1, 0, 0, 1, 0, 0, 0]);
        assert!(result.low[0] <= 3.0 && 3.0 <= result.high[0]);

        let alone = rank_intervals_wasm(&[3.0, 2.0, 0.0], &draws, Some(0.9), Some(false)).unwrap();
        assert_eq!(alone.rank_low, vec![1, 2, 3]);
    }

    #[wasm_bindgen_test]
    fn test_rank_intervals_from_covariance() {
        let cov = [
            0.04, 0.01, 0.0, 0.0, 0.0, 0.01, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.04, 0.02, 0.0, 0.0, 0.0, 0.02, 0.04,
        ];
        let scores = [3.0, 2.9, 1.0, 0.0, -0.2];
        let result =
            rank_intervals_from_covariance_wasm(&scores, &cov, None, None, None, Some(0)).unwrap();

        assert_eq!(result.rank_low, vec![1, 1, 3, 4, 4]);
        assert_eq!(result.rank_high, vec![2, 2, 3, 5, 5]);
        assert_eq!(result.missing, vec![0.0; 5]);
        assert_abs_diff_eq!(result.low[0], 2.608_007_203_091_989, epsilon = 1e-12);

        let alone = rank_intervals_from_covariance_wasm(
            &scores,
            &cov,
            Some(0.9),
            Some(false),
            Some(500),
            None,
        )
        .unwrap();
        assert_eq!(alone.rank_low[2], 3);
    }

    #[allow(clippy::too_many_arguments)]
    fn bootstrap_of(
        method: &MethodJs,
        xs: &[usize],
        ys: &[usize],
        winners: &[u8],
        total: usize,
        clusters: Option<Vec<usize>>,
        n_resamples: Option<usize>,
        confidence_level: Option<f64>,
        bootstrap_method: Option<&str>,
    ) -> Result<Bootstrap, Error> {
        bootstrap_wasm(
            method,
            xs,
            ys,
            winners,
            total,
            None,
            None,
            None,
            clusters,
            n_resamples,
            confidence_level,
            bootstrap_method.map(str::to_owned),
            Some(0),
        )
    }

    #[wasm_bindgen_test]
    fn test_rank_intervals_of_results() {
        let xs = [0, 1, 0, 1, 2, 0, 2, 1].repeat(10);
        let ys = [1, 2, 2, 0, 0, 1, 1, 0].repeat(10);
        let winners = [1, 2, 0, 1, 2, 1, 1, 2].repeat(10);
        let logarithms = |values: &[f64]| values.iter().map(|value| value.ln()).collect::<Vec<_>>();
        let bootstrap = |method: &MethodJs| {
            bootstrap_of(method, &xs, &ys, &winners, 3, None, None, None, None).unwrap()
        };

        for method in [
            MethodJs::bradley_terry(None, None, None),
            MethodJs::newman(None, None, None),
        ] {
            let result = bootstrap(&method);
            assert_eq!(
                result.rank_intervals(None, None).unwrap(),
                rank_intervals_wasm(
                    &logarithms(&result.scores),
                    &logarithms(&result.distribution),
                    None,
                    None
                )
                .unwrap()
            );

            let fit =
                covariance_wasm(&method, &xs, &ys, &winners, 3, None, None, None, None).unwrap();
            assert_eq!(
                fit.rank_intervals(None, None, None, Some(0)).unwrap(),
                rank_intervals_from_covariance_wasm(
                    &fit.scores,
                    &fit.cov,
                    None,
                    None,
                    None,
                    Some(0)
                )
                .unwrap()
            );
        }

        let result = bootstrap(&MethodJs::counting());
        assert_eq!(
            result.rank_intervals(Some(0.9), Some(false)).unwrap(),
            rank_intervals_wasm(&result.scores, &result.distribution, Some(0.9), Some(false))
                .unwrap()
        );
    }

    #[wasm_bindgen_test]
    fn test_covariance() {
        let xs = [0, 1, 2, 0, 1, 2];
        let ys = [1, 2, 0, 1, 2, 0];
        let winners = [1, 1, 1, 2, 0, 1];
        let covariance = |method: &MethodJs| {
            let clusters = Some(vec![0, 0, 1, 1, 2, 2]);
            covariance_wasm(method, &xs, &ys, &winners, 4, None, None, None, clusters).unwrap()
        };
        let of =
            |smoothing| covariance(&MethodJs::bradley_terry(Some(1e-12), Some(1000), smoothing));

        let result = of(None);
        assert_eq!(result.elements, vec![0, 1, 2]);
        assert_eq!(result.absent, vec![3]);

        // evalica.covariance(evalica.bradley_terry, ..., clusters=[0, 0, 1, 1, 2, 2], tolerance=1e-12, limit=1000), naive
        let expected = [
            1.037_037_037_037_037_4,
            -0.397_306_397_306_397_6,
            -0.639_730_639_730_639_7,
            -0.397_306_397_306_397_6,
            0.162_840_526_476_890_32,
            0.234_465_870_829_507_32,
            -0.639_730_639_730_639_7,
            0.234_465_870_829_507_32,
            0.405_264_768_901_132_55,
        ];

        for (actual, expected) in result.cov.iter().zip(expected) {
            assert_abs_diff_eq!(*actual, expected, epsilon = 1e-9);
        }

        // The same with smoothing=1.0
        let smoothed = of(Some(1.0));
        assert_abs_diff_eq!(smoothed.cov[0], 0.349_353_941_337_432_5, epsilon = 1e-9);
        assert_abs_diff_eq!(smoothed.cov[4], 0.053_415_899_066_113_624, epsilon = 1e-9);

        // evalica.covariance(evalica.newman, ..., clusters=[0, 0, 1, 1, 2, 2], tolerance=1e-12, limit=1000), naive
        let newman = covariance(&MethodJs::newman(None, Some(1e-12), Some(1000)));
        assert_abs_diff_eq!(newman.scores.iter().sum::<f64>(), 0.0, epsilon = 1e-9);
        assert_abs_diff_eq!(newman.v.unwrap(), 0.230_234_391_143_614_88, epsilon = 1e-9);
        assert_abs_diff_eq!(newman.cov[0], 2.089_613_983_135_093_3, epsilon = 1e-9);
        assert_abs_diff_eq!(newman.cov[4], 0.323_261_315_832_788_7, epsilon = 1e-9);
    }

    #[wasm_bindgen_test]
    fn test_bootstrap() {
        let xs = [0, 1, 2, 0, 1, 2];
        let ys = [1, 2, 0, 1, 2, 3];
        let winners = [1, 1, 1, 1, 2, 0];
        let method = MethodJs::bradley_terry(None, None, Some(1.0));
        let result =
            bootstrap_of(&method, &xs, &ys, &winners, 5, None, Some(50), None, None).unwrap();

        assert_eq!(result.elements, vec![0, 1, 2, 3]);
        assert_eq!(result.absent, vec![4]);
        assert_eq!(result.distribution.len(), 50 * 4);
        assert!(result.missing[3] > 0.0);

        for i in 0..4 {
            assert!(result.low[i] <= result.high[i]);
            assert!(result.stderr[i] > 0.0);
        }

        let again =
            bootstrap_of(&method, &xs, &ys, &winners, 5, None, Some(50), None, None).unwrap();
        assert_eq!(again.low, result.low);
        assert!(
            again
                .distribution
                .iter()
                .zip(&result.distribution)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        let basic = bootstrap_of(
            &method,
            &xs,
            &ys,
            &winners,
            5,
            None,
            Some(50),
            None,
            Some("basic"),
        )
        .unwrap();
        assert_abs_diff_eq!(
            basic.low[0] + result.high[0],
            result.scores[0] + result.scores[0],
            epsilon = 1e-12
        );

        let clustered = bootstrap_of(
            &MethodJs::counting(),
            &xs,
            &ys,
            &winners,
            5,
            Some(vec![7, 7, 9, 9, 7, 9]),
            Some(20),
            None,
            None,
        )
        .unwrap();
        let rows: Vec<&[f64]> = clustered.distribution.chunks(4).collect();
        assert!(rows.iter().all(|row| row[0] >= 1.0));
    }

    #[wasm_bindgen_test]
    fn test_bootstrap_newman_tie_weight() {
        let (xs, ys, winners) = ([0, 1, 2, 0, 1, 2], [1, 2, 0, 2, 0, 1], [1, 1, 1, 0, 0, 2]);
        let method = MethodJs::newman(None, None, None);
        let result =
            bootstrap_of(&method, &xs, &ys, &winners, 3, None, Some(2), None, None).unwrap();
        let expected =
            newman_wasm(&xs, &ys, &winners, 3, None, None, None, None, None, None).unwrap();
        assert_eq!(result.scores, expected.scores);
    }

    #[wasm_bindgen_test]
    fn test_alpha_confidence_interval() {
        let codes = [
            0, 0, -1, 0, 1, 1, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 1, 2, 3, 3, 3, 3, 3, 0,
            0, 1, 0, 1, 1, 1, 1, -1, 4, 4, 4, -1, -1, 0, 0,
        ];
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        let run = |clusters| {
            alpha_confidence_interval_wasm(&codes, &values, 11, 4, None, clusters, None).unwrap()
        };

        let result = run(None);
        assert_abs_diff_eq!(result.alpha, 0.7434211, epsilon = 1e-6);
        assert_abs_diff_eq!(result.stderr, 0.1419369, epsilon = 1e-6);
        assert_abs_diff_eq!(result.low, 0.2459452, epsilon = 1e-6);
        assert_abs_diff_eq!(result.high, 0.9308977, epsilon = 1e-6);

        let clustered = run(Some((0..11).rev().collect()));
        assert_abs_diff_eq!(clustered.stderr, result.stderr, epsilon = 1e-12);
        assert_abs_diff_eq!(clustered.low, result.low, epsilon = 1e-12);
    }

    #[wasm_bindgen_test]
    fn test_alpha_bootstrap() {
        let codes = vec![
            0, 0, -1, 0, 1, 1, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 1, 2, 3, 3, 3, 3, 3, 0,
            0, 1, 0, 1, 1, 1, 1, -1, 4, 4, 4, -1, -1, 0, 0,
        ];
        let unique_values = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        let result = alpha_bootstrap_wasm(
            &codes,
            &unique_values,
            11,
            4,
            None,
            None,
            Some(1000),
            None,
            Some(12345),
        )
        .unwrap();

        assert_eq!(result.distribution.len(), 1000);
        assert_abs_diff_eq!(result.alpha, 0.7434211, epsilon = 1e-6);
        assert!(result.low <= result.alpha && result.alpha <= result.high);
        assert!(result.distribution.iter().all(|v| v.is_finite()));
        assert!(result.stderr > 0.0);

        let of = |clusters: Vec<usize>| {
            alpha_bootstrap_wasm(
                &codes,
                &unique_values,
                11,
                4,
                None,
                Some(clusters),
                Some(1000),
                None,
                Some(12345),
            )
        };
        assert_eq!(of((0..11).rev().collect()).unwrap(), result);
        assert!(of(vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]).unwrap().stderr > 0.0);
        assert_eq!(of(vec![0; 10]).unwrap_err(), Error::LengthMismatch);
        assert_eq!(
            of(vec![0; 11]).unwrap_err().to_string(),
            "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them"
        );
    }

    #[wasm_bindgen_test]
    #[allow(clippy::too_many_lines)]
    fn test_checks() {
        let value = |message: &str| Error::Value(message.to_owned());

        let separated = bradley_terry_wasm(
            &[0, 2],
            &[1, 2],
            &[1, 1],
            3,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            separated.unwrap_err(),
            Error::Separated {
                groups: vec![vec![0], vec![1]],
                hint: "set smoothing > 0"
            }
        );

        let covariance_of = |method: &MethodJs, clusters| {
            let (xs, ys, winners) = ([0, 1], [1, 2], [1, 1]);
            covariance_wasm(method, &xs, &ys, &winners, 3, None, None, None, clusters).unwrap_err()
        };
        let smoothed = MethodJs::bradley_terry(None, None, Some(1.0));
        assert_eq!(
            covariance_of(&smoothed, Some(vec![7, 7])),
            value("the comparisons must come from at least two clusters")
        );
        assert_eq!(
            covariance_of(&smoothed, Some(vec![7])),
            Error::LengthMismatch
        );
        assert_eq!(
            covariance_of(&MethodJs(Method::Counting), None),
            value("covariance needs bradley_terry or newman, not counting; use bootstrap")
        );

        let short_cov = rank_intervals_from_covariance_wasm(
            &[1.0, 0.0],
            &[1.0, 0.0, 1.0],
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            short_cov.unwrap_err(),
            value("cov must be 2 x 2, not 3 values")
        );

        let asymmetric = rank_intervals_from_covariance_wasm(
            &[1.0, 0.0],
            &[1.0, 0.5, 0.0, 1.0],
            None,
            None,
            None,
            None,
        );
        assert_eq!(asymmetric.unwrap_err(), value("cov must be symmetric"));

        let indefinite = rank_intervals_from_covariance_wasm(
            &[1.0, 0.0],
            &[1.0, 2.0, 2.0, 1.0],
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            indefinite.unwrap_err(),
            value("cov must be positive semi-definite")
        );

        let no_simulations = rank_intervals_from_covariance_wasm(
            &[1.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            None,
            None,
            Some(0),
            None,
        );
        assert_eq!(
            no_simulations.unwrap_err(),
            value("n_simulations must be a positive integer")
        );

        let lopsided = bradley_terry_wasm(
            &[0, 1],
            &[1, 0],
            &[1, 1],
            2,
            Some(vec![1e300, 1e-20]),
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(lopsided.unwrap_err(), Error::ScoreRange);

        let negative = pagerank_wasm(
            &[0],
            &[1],
            &[1],
            2,
            None,
            Some(vec![-1.0]),
            None,
            None,
            None,
            None,
        );
        assert_eq!(negative.unwrap_err(), Error::InvalidWeight);

        let (xs, ys, winners) = ([0, 1], [1, 0], [1, 2]);
        let counting = MethodJs::counting();
        let bootstrap_error = |clusters, n_resamples, confidence_level, method| {
            bootstrap_of(
                &counting,
                &xs,
                &ys,
                &winners,
                2,
                clusters,
                n_resamples,
                confidence_level,
                method,
            )
            .unwrap_err()
        };
        assert_eq!(
            bootstrap_error(Some(vec![0, 0]), None, None, None),
            value("bootstrap needs at least two comparisons, or two clusters")
        );
        assert_eq!(
            bootstrap_error(Some(vec![0]), None, None, None),
            Error::LengthMismatch
        );
        assert_eq!(
            bootstrap_error(None, Some(0), None, None),
            value("n_resamples must be a positive integer")
        );
        assert_eq!(
            bootstrap_error(None, None, Some(1.0), None),
            value("confidence_level must be between 0 and 1")
        );
        assert_eq!(
            bootstrap_error(None, None, None, Some("BCa")),
            value("BCa is available only in Python; use percentile or basic")
        );
        assert_eq!(
            bootstrap_error(None, None, None, Some("normal")),
            value("bootstrap_method must be percentile, basic, or BCa, not \"normal\"")
        );

        let overflow = counting_wasm(
            &[0, 1],
            &[1, 0],
            &[1, 2],
            2,
            Some(vec![1e308, 1e308]),
            Some(2.0),
            None,
        );
        assert_eq!(overflow.unwrap_err(), Error::WeightOverflow);

        let ratings = elo_wasm(
            &[0, 1],
            &[1, 0],
            &[1, 2],
            2,
            None,
            None,
            None,
            None,
            Some(vec![1e308, 1e308]),
            None,
            None,
        );
        assert_eq!(ratings.unwrap_err(), Error::WeightOverflow);

        let tied = newman_wasm(
            &[0, 1],
            &[1, 2],
            &[0, 0],
            3,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(tied.unwrap_err(), Error::TiesWithoutWins);

        let tolerance = bradley_terry_wasm(
            &XS,
            &YS,
            &CYCLE,
            3,
            None,
            None,
            None,
            Some(f64::NAN),
            None,
            None,
        );
        assert_eq!(
            tolerance.unwrap_err(),
            value("tolerance must be finite and positive")
        );

        let smoothing = bradley_terry_wasm(
            &XS,
            &YS,
            &CYCLE,
            3,
            None,
            None,
            None,
            None,
            None,
            Some(-1.0),
        );
        assert_eq!(
            smoothing.unwrap_err(),
            value("smoothing must be finite and non-negative")
        );

        let v_init = newman_wasm(
            &XS,
            &YS,
            &CYCLE,
            3,
            Some(f64::INFINITY),
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            v_init.unwrap_err(),
            value("v_init must be finite and non-negative")
        );

        let damping = pagerank_wasm(&XS, &YS, &CYCLE, 3, Some(1.5), None, None, None, None, None);
        assert_eq!(
            damping.unwrap_err(),
            value("damping must be between 0 and 1")
        );

        let win_weight = eigen_wasm(&XS, &YS, &CYCLE, 3, None, Some(-1.0), None, None, None);
        assert_eq!(
            win_weight.unwrap_err(),
            value("win_weight must be finite and non-negative")
        );

        let base = elo_wasm(
            &XS,
            &YS,
            &CYCLE,
            3,
            None,
            Some(0.0),
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(base.unwrap_err(), value("base must be finite and positive"));

        let unknown = alpha_wasm(&[0, 0], &[1.0], 1, 2, Some("cosine".to_owned()));
        assert_eq!(
            unknown.unwrap_err(),
            Error::UnknownDistance("cosine".to_owned())
        );

        for values in [[0.0, 1e200], [0.0, 1e-200]] {
            let interval = alpha_wasm(&[0, 1, 1, 1], &values, 2, 2, Some("interval".to_owned()));
            assert_eq!(
                interval.unwrap_err(),
                value(
                    "The 'interval' distance requires ratings whose squared differences fit in floating-point numbers; \
                     rescale the ratings, which does not change alpha"
                )
            );
        }

        let constant = alpha_wasm(&[0, 0, 0, 0], &[1.0], 2, 2, None);
        assert_eq!(constant.unwrap_err(), Error::NoVariation);

        let interval = |codes: &[i64], clusters| {
            alpha_confidence_interval_wasm(codes, &[1.0, 2.0], 2, 2, None, clusters, None)
                .unwrap_err()
        };
        assert_eq!(
            interval(&[0, 1, 1, 1], Some(vec![0, 0])),
            value(
                "alpha_confidence_interval needs at least two units with two or more ratings, or two clusters of them"
            )
        );
        assert_eq!(
            interval(&[0, 1, 1, 1], Some(vec![0])),
            Error::LengthMismatch
        );

        let unit = alpha_bootstrap_wasm(
            &[0, 1, 0, -1],
            &[1.0, 2.0],
            2,
            2,
            None,
            None,
            None,
            None,
            Some(0),
        );
        assert_eq!(
            unit.unwrap_err(),
            value(
                "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them"
            )
        );

        let confidence =
            alpha_bootstrap_wasm(&[0, 0], &[1.0], 1, 2, None, None, None, Some(1.0), None);
        assert_eq!(
            confidence.unwrap_err(),
            value("confidence_level must be between 0 and 1")
        );

        let ragged = rank_intervals_wasm(&[1.0, 0.0], &[1.0, 0.0, 1.0], None, None);
        assert_eq!(
            ragged.unwrap_err(),
            value("draws must be resamples x 2 elements, not 3 values")
        );

        let few = rank_intervals_wasm(&[1.0, 0.0], &[1.0, f64::NAN, 1.0, 0.0], None, None);
        assert_eq!(
            few.unwrap_err(),
            value("every element needs at least two draws: [1]")
        );

        let infinite =
            rank_intervals_wasm(&[1.0, 0.0], &[1.0, f64::INFINITY, 1.0, 0.0], None, None);
        assert_eq!(
            infinite.unwrap_err(),
            value("draws must be finite or NaN for missing")
        );

        let empty = rank_intervals_wasm(&[], &[], None, None);
        assert_eq!(empty.unwrap_err(), value("scores must not be empty"));

        let level = rank_intervals_wasm(&[1.0, 0.0], &[1.0, 0.0, 1.0, 0.0], Some(0.0), None);
        assert_eq!(
            level.unwrap_err(),
            value("confidence_level must be between 0 and 1")
        );

        let pairs = |elements: &[usize], low: &[usize], high: &[usize], total, top, size| {
            next_pairs_wasm(elements, low, high, total, top, size, Some(0)).unwrap_err()
        };
        assert_eq!(
            pairs(&[0, 1], &[1, 1], &[2, 2], 2, 1, Some(0)),
            value("size must be a positive integer")
        );
        assert_eq!(
            pairs(&[0, 1], &[1, 1], &[2, 2], 2, 0, None),
            value("top must be a positive integer")
        );
        assert_eq!(
            pairs(&[0], &[1], &[1], 1, 1, None),
            value("index must have at least two elements")
        );
        assert_eq!(
            pairs(&[0, 0], &[1, 1], &[2, 2], 2, 1, None),
            value("index must have unique labels")
        );
        assert_eq!(
            pairs(&[0, 2], &[1, 1], &[2, 2], 2, 1, None),
            Error::IndexOutOfRange
        );
        assert_eq!(
            pairs(&[0], &[1, 1], &[2, 2], 2, 1, None),
            Error::LengthMismatch
        );
        assert_eq!(
            pairs(&[0, 1], &[2, 1], &[1, 2], 2, 1, None),
            value("rank_low and rank_high must satisfy 1 <= rank_low <= rank_high <= 2")
        );
    }

    #[wasm_bindgen_test]
    fn test_next_pairs() {
        let cold = next_pairs_wasm(&[], &[], &[], 3, 1, Some(20), Some(0)).unwrap();
        assert_eq!(cold.xs.len(), 20);
        assert!(
            cold.xs
                .iter()
                .zip(&cold.ys)
                .all(|(x, y)| x != y && *x < 3 && *y < 3)
        );
        assert_eq!(
            cold,
            next_pairs_wasm(&[], &[], &[], 3, 1, Some(20), Some(0)).unwrap()
        );

        let border = next_pairs_wasm(
            &[0, 1, 2, 3],
            &[1, 1, 3, 3],
            &[2, 2, 4, 4],
            4,
            1,
            Some(20),
            Some(0),
        )
        .unwrap();
        assert!(
            border
                .xs
                .iter()
                .chain(&border.ys)
                .all(|&element| element < 2)
        );

        let lone =
            next_pairs_wasm(&[0, 1, 2], &[1, 1, 3], &[1, 2, 3], 3, 1, Some(20), Some(0)).unwrap();
        assert!(
            lone.xs
                .iter()
                .zip(&lone.ys)
                .all(|(&x, &y)| x.min(y) == 1 || x.max(y) == 1)
        );

        let found = next_pairs_wasm(
            &[0, 1, 2, 3],
            &[1, 1, 3, 3],
            &[2, 2, 4, 4],
            4,
            2,
            Some(5),
            Some(0),
        )
        .unwrap();
        assert_eq!(
            found,
            Pairs {
                xs: vec![],
                ys: vec![]
            }
        );
    }
}
