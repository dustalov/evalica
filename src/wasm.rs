use crate::alpha::{self, Distance};
use crate::bradley_terry::{bradley_terry, newman};
use crate::checks::{check_confidence_level, check_damping, check_non_negative, check_tolerance};
use crate::counting::{average_win_rate, counting};
use crate::elo::elo;
use crate::error::Error;
use crate::leaderboard::rank_draws;
use crate::linalg::{eigen, pagerank};
use crate::utils::{Compared, compared, separation};
use crate::{Convergence, Winner};
use ndarray::{Array1, ArrayView1, ArrayView2};
use wasm_bindgen::prelude::*;

const WIN_WEIGHT: f64 = 1.0;
const TIE_WEIGHT: f64 = 0.5;
const NEWMAN_TIE_WEIGHT: f64 = 1.0;
const TOLERANCE: f64 = 1e-6;
const LIMIT: usize = 100;
const SMOOTHING: f64 = 0.0;
const V_INIT: f64 = 0.5;
const DAMPING: f64 = 0.85;
const INITIAL: f64 = 1000.0;
const BASE: f64 = 10.0;
const SCALE: f64 = 400.0;
const K: f64 = 4.0;
const DISTANCE: &str = "nominal";
const N_RESAMPLES: usize = 5000;
const CONFIDENCE_LEVEL: f64 = 0.95;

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
    fn new(scores: &Array1<f64>, present: &[bool]) -> Self {
        let (elements, absent) = (0..present.len()).partition(|&i| present[i]);

        Self {
            scores: scores.to_vec(),
            elements,
            absent,
            iterations: None,
            v: None,
        }
    }

    /// Records the iterations and warns, as Python does, when the method stopped before converging.
    fn converged(mut self, method: &str, convergence: Convergence) -> Self {
        if !convergence.converged {
            warn(&format!(
                "{method} did not converge in {} iterations; increase limit",
                convergence.iterations
            ));
        }

        self.iterations = Some(convergence.iterations);
        self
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
    /// The lower bound of the confidence interval.
    pub low: f64,
    /// The upper bound of the confidence interval.
    pub high: f64,
    /// The bootstrap distribution of alpha.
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

/// Applies the checks of every binding; a hint means that the scores exist only for one group.
#[allow(clippy::too_many_arguments)]
fn checked(
    xs: &[usize],
    ys: &[usize],
    winners: &[u8],
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: f64,
    tie_weight: f64,
    hint: Option<&'static str>,
) -> Result<Compared, Error> {
    let weights = weights.unwrap_or_else(|| vec![1.0; xs.len()]);

    let result = compared(
        &ArrayView1::from(xs),
        &ArrayView1::from(ys),
        &winners_view(winners)?,
        &ArrayView1::from(&weights),
        total,
        win_weight,
        tie_weight,
    )?;

    if let Some(hint) = hint {
        let groups = separation(&(&result.wins + &result.ties).view());

        if groups.len() > 1 {
            let elements: Vec<usize> = (0..total).filter(|&i| result.present[i]).collect();
            let groups = groups
                .into_iter()
                .map(|group| group.into_iter().map(|i| elements[i]).collect())
                .collect();
            return Err(Error::Separated { groups, hint });
        }
    }

    Ok(result)
}

/// Divides the counts by their largest entry, so the iterative solvers never see large numbers.
fn scale(matrix: &ndarray::Array2<f64>) -> f64 {
    let max = matrix.iter().copied().fold(0.0, f64::max);
    if max > 0.0 { max } else { 1.0 }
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
    let Compared {
        wins,
        ties,
        present,
    } = checked(
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
        None,
    )?;
    let scores = counting(&(&wins + &ties).view())?;
    Ok(Ranking::new(&scores, &present))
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
    let Compared {
        wins,
        ties,
        present,
    } = checked(
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
        None,
    )?;
    let scores = average_win_rate(&(&wins + &ties).view())?;
    Ok(Ranking::new(&scores, &present))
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
    let win_weight = win_weight.unwrap_or(WIN_WEIGHT);
    let tie_weight = tie_weight.unwrap_or(TIE_WEIGHT);
    let tolerance = tolerance.unwrap_or(TOLERANCE);
    let smoothing = smoothing.unwrap_or(SMOOTHING);

    check_non_negative("win_weight", win_weight)?;
    check_non_negative("tie_weight", tie_weight)?;
    check_tolerance(tolerance)?;
    check_non_negative("smoothing", smoothing)?;

    let Compared {
        wins,
        ties,
        present,
    } = checked(
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight,
        tie_weight,
        (smoothing == 0.0).then_some("set smoothing > 0"),
    )?;
    let matrix = &wins + &ties;
    let scale = scale(&matrix);
    let (scores, convergence) = bradley_terry(
        &(matrix / scale).view(),
        smoothing / scale,
        tolerance,
        limit.unwrap_or(LIMIT),
    )?;
    Ok(Ranking::new(&scores, &present).converged("bradley_terry", convergence))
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
    let v_init = v_init.unwrap_or(V_INIT);
    let win_weight = win_weight.unwrap_or(WIN_WEIGHT);
    let tie_weight = tie_weight.unwrap_or(NEWMAN_TIE_WEIGHT);
    let tolerance = tolerance.unwrap_or(TOLERANCE);

    check_non_negative("win_weight", win_weight)?;
    check_non_negative("tie_weight", tie_weight)?;
    check_tolerance(tolerance)?;
    check_non_negative("v_init", v_init)?;

    let Compared {
        wins,
        ties,
        present,
    } = checked(
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight,
        tie_weight,
        Some("use bradley_terry with smoothing > 0"),
    )?;

    if ties.iter().any(|&t| t > 0.0) && !wins.iter().any(|&w| w > 0.0) {
        return Err(Error::TiesWithoutWins);
    }

    let scale = scale(&(&wins + &ties));
    let (scores, v, convergence) = newman(
        &(wins / scale).view(),
        &(ties / scale).view(),
        v_init,
        tolerance,
        limit.unwrap_or(LIMIT),
    )?;
    let mut ranking = Ranking::new(&scores, &present).converged("newman", convergence);
    ranking.v = Some(v);
    Ok(ranking)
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
    let win_weight = win_weight.unwrap_or(WIN_WEIGHT);
    let tie_weight = tie_weight.unwrap_or(TIE_WEIGHT);
    let tolerance = tolerance.unwrap_or(TOLERANCE);

    check_non_negative("win_weight", win_weight)?;
    check_non_negative("tie_weight", tie_weight)?;
    check_tolerance(tolerance)?;

    let Compared {
        wins,
        ties,
        present,
    } = checked(
        xs,
        ys,
        winners,
        total,
        weights,
        win_weight,
        tie_weight,
        Some("use pagerank, or bradley_terry with smoothing > 0"),
    )?;
    let matrix = &wins + &ties;
    let scale = scale(&matrix);
    let (scores, convergence) = eigen(&(matrix / scale).view(), tolerance, limit.unwrap_or(LIMIT))?;
    Ok(Ranking::new(&scores, &present).converged("eigen", convergence))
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
    let damping = damping.unwrap_or(DAMPING);
    let win_weight = win_weight.unwrap_or(WIN_WEIGHT);
    let tie_weight = tie_weight.unwrap_or(TIE_WEIGHT);
    let tolerance = tolerance.unwrap_or(TOLERANCE);

    check_non_negative("win_weight", win_weight)?;
    check_non_negative("tie_weight", tie_weight)?;
    check_tolerance(tolerance)?;
    check_damping(damping)?;

    let Compared {
        wins,
        ties,
        present,
    } = checked(
        xs, ys, winners, total, weights, win_weight, tie_weight, None,
    )?;
    let (scores, convergence) = pagerank(
        &(&wins + &ties).view(),
        damping,
        tolerance,
        limit.unwrap_or(LIMIT),
    )?;
    Ok(Ranking::new(&scores, &present).converged("pagerank", convergence))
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
    let weights = weights.unwrap_or_else(|| vec![1.0; xs.len()]);

    let scores = elo(
        &ArrayView1::from(xs),
        &ArrayView1::from(ys),
        &winners_view(winners)?,
        &ArrayView1::from(&weights),
        total,
        initial.unwrap_or(INITIAL),
        base.unwrap_or(BASE),
        scale.unwrap_or(SCALE),
        k.unwrap_or(K),
        win_weight.unwrap_or(WIN_WEIGHT),
        tie_weight.unwrap_or(TIE_WEIGHT),
    )?;

    let mut present = vec![false; total];

    for ((&x, &y), &weight) in xs.iter().zip(ys).zip(&weights) {
        if x != y && weight > 0.0 {
            present[x] = true;
            present[y] = true;
        }
    }

    let played: Array1<f64> = (0..total)
        .filter(|&i| present[i])
        .map(|i| scores[i])
        .collect();
    Ok(Ranking::new(&played, &present))
}

#[wasm_bindgen(js_name = "alpha")]
#[allow(clippy::needless_pass_by_value)]
/// Computes Krippendorff's alpha of factorized ratings, as `evalica.alpha` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown or the input is invalid.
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

#[wasm_bindgen(js_name = "alphaBootstrap")]
/// Bootstraps Krippendorff's alpha of factorized ratings, as `evalica.alpha_bootstrap` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown, the input is invalid,
/// or the expected disagreement is zero.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
pub fn alpha_bootstrap_wasm(
    codes: &[i64],
    unique_values: &[f64],
    n_units: usize,
    n_raters: usize,
    distance: Option<String>,
    n_resamples: Option<usize>,
    confidence_level: Option<f64>,
    random_state: Option<u64>,
) -> Result<AlphaBootstrap, Error> {
    let confidence_level = confidence_level.unwrap_or(CONFIDENCE_LEVEL);
    check_confidence_level(confidence_level)?;

    let distance = Distance::parse(distance.as_deref().unwrap_or(DISTANCE))?;
    let codes = codes_view(codes, n_units, n_raters)?;
    let result = alpha::alpha_bootstrap_from_factorized(
        &codes,
        unique_values,
        distance,
        n_resamples.unwrap_or(N_RESAMPLES),
        random_state,
    )?;
    let (low, high) = alpha::percentile_interval(&result.distribution, confidence_level)?;

    Ok(AlphaBootstrap {
        alpha: result.alpha,
        observed: result.observed,
        expected: result.expected,
        low,
        high,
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
    let result = rank_draws(
        &ArrayView1::from(scores),
        &draws,
        confidence_level.unwrap_or(CONFIDENCE_LEVEL),
        simultaneous.unwrap_or(true),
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
        missing: result.missing.to_vec(),
        better: result
            .ranks
            .better
            .iter()
            .map(|&better| u8::from(better))
            .collect(),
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
            Some(1000),
            None,
            Some(12345),
        )
        .unwrap();

        assert_eq!(result.distribution.len(), 1000);
        assert_abs_diff_eq!(result.alpha, 0.7434211, epsilon = 1e-6);
        assert!(result.low <= result.alpha && result.alpha <= result.high);
        assert!(result.distribution.iter().all(|v| v.is_finite()));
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

        let confidence = alpha_bootstrap_wasm(&[0, 0], &[1.0], 1, 2, None, None, Some(1.0), None);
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
    }
}
