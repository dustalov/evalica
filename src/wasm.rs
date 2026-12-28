// The code that wasm_bindgen generates for an enum compares numbers exactly.
#![allow(clippy::float_cmp)]

use crate::Winner;
use crate::alpha::{self, Distance};
use crate::checks::{
    check_confidence_level, check_weights, constant_scores, few_disagreements, few_draws,
    few_items, few_units, one_sided, self_comparisons, skewed_draws, uneven_comparisons,
};
use crate::covariance::{covariance, few_clusters, few_links};
use crate::error::Error;
use crate::judge::{JudgeOptions, judge_check};
use crate::leaderboard::{DrawsTest, Ranks, rank_covariance, rank_draws};
use crate::lint;
use crate::method::{
    BASE, BradleyTerry, Comparisons, DAMPING, Eigen, Elo, Fit, INITIAL, K, LIMIT, Method, Newman,
    PageRank, SCALE, SMOOTHING, TOLERANCE, V_INIT, WIN_WEIGHT, bootstrap, check_bootstrap,
    interval, resamples,
};
use crate::scores::{ItemScores, leaderboard};
use crate::utils::{matrices, pairwise_scores};
use crate::warning::{Warning, listing};
use js_sys::{Array, BigInt, Float64Array, Function, Map, Object};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis};
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

const DISTANCE: &str = "nominal";
const N_RESAMPLES: usize = 5000;
const CONFIDENCE_LEVEL: f64 = 0.95;
const BOOTSTRAP_N_RESAMPLES: usize = 1000;
const BOOTSTRAP_METHOD: &str = "percentile";

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = "warn")]
    fn console_warn(message: &str);
}

/// Logs the warning with the name of its Python class, so that it can be told apart from the others.
fn warn(warning: &Warning) {
    console_warn(&format!("{}: {warning}", warning.name()));
}

/// The warnings about elements, and differences of elements, that rest on few clusters.
fn few_warnings(
    method: &Method,
    comparisons: &Comparisons,
    groups: &[usize],
    clustered: bool,
) -> Result<[Option<Warning>; 2], Error> {
    let few = few_clusters(method, comparisons, groups, clustered)?;
    let links = few_links(method, comparisons, groups, few.as_ref(), clustered)?;
    Ok([few, links])
}

/// Logs the warnings that the checks return.
fn warn_about(warnings: impl IntoIterator<Item = Option<Warning>>) {
    for warning in warnings.into_iter().flatten() {
        warn(&warning);
    }
}

#[wasm_bindgen(typescript_custom_section)]
const OPTIONS: &str = r#"/// <reference lib="esnext.disposable" />

/** The elements of the comparisons as numbers from 0. */
export interface Indexing<T> {
    /** The numbers of the first elements. */
    xs: number[];
    /** The numbers of the second elements. */
    ys: number[];
    /** The elements by their numbers. */
    index: T[];
}

/**
 * Numbers the elements from 0, as `evalica.indexing` in Python.
 *
 * Throws a `ValueError` when an element is missing, or the index has an element twice or lacks one.
 *
 * @param xs The first element of each comparison.
 * @param ys The second element of each comparison.
 * @param index All the elements that may be compared; by default, those of `xs` and then `ys` as they appear.
 */
export function indexing<T>(xs: ArrayLike<T>, ys: ArrayLike<T>, index?: ArrayLike<T>): Indexing<T>;

/** The options of every function that takes comparisons. */
export interface ComparisonOptions {
    /** One weight per comparison; 1 by default. */
    weights?: ArrayLike<number>;
    /** The weight of a win; 1 by default. */
    winWeight?: number;
    /** The weight of a tie; 0.5 by default, and 1 in Newman's method. */
    tieWeight?: number;
}

/** The options of `matrices`. */
export interface MatricesOptions {
    /** One weight per comparison; 1 by default. */
    weights?: ArrayLike<number>;
}

/** The options of the iterative methods. */
export interface IterationOptions {
    /** How much the scores, or the log-scores of Bradley–Terry and Newman, can change in the last iteration, and Newman's tie parameter relative to it; 1e-6 by default. */
    tolerance?: number;
    /** The maximum number of iterations; 10000 by default. */
    limit?: number;
}

/** The options of the Bradley–Terry method. */
export interface BradleyTerryOptions extends IterationOptions {
    /** The pseudo-count of wins and comparisons added to every element; 0 by default. */
    smoothing?: number;
}

/** The options of Newman's method. */
export interface NewmanOptions extends IterationOptions {
    /** The initial tie parameter; 0.5 by default. */
    vInit?: number;
}

/** The options of PageRank. */
export interface PageRankOptions extends IterationOptions {
    /** The damping factor; 0.85 by default. */
    damping?: number;
}

/** The options of Elo. */
export interface EloOptions {
    /** The initial rating; 1000 by default. */
    initial?: number;
    /** The base of the logarithm; 10 by default. */
    base?: number;
    /** The scale factor; 400 by default. */
    scale?: number;
    /** The K-factor; 4 by default. */
    k?: number;
}

/** The options of `covariance`. */
export interface CovarianceOptions extends ComparisonOptions {
    /** The group of each comparison, such as its prompt or user; by default, each comparison is its own. */
    clusters?: ArrayLike<number>;
}

/** The options of `lint.comparisons`. */
export interface LintComparisonsOptions {
    /** One weight per comparison; 1 by default. */
    weights?: ArrayLike<number>;
    /** The group of each comparison, such as its prompt or user; by default, each comparison is its own. */
    clusters?: ArrayLike<number>;
}

/** The options of `lint.ratings`. */
export interface LintRatingsOptions extends AlphaOptions {
    /** The group of each unit, such as its document; by default, each unit is its own. */
    clusters?: ArrayLike<number>;
}

/** The options of `lint.scores`. */
export interface LintScoresOptions {
    /** The denominators of a ratio of sums, model by model; the scores are then the numerators. */
    denominators?: ArrayLike<number | null>;
    /** The human scores of a random subset of the items, model by model, with `null` or `NaN` for the rest. */
    human?: ArrayLike<number | null>;
    /** The group of each item, such as its passage; by default, each item is its own. */
    clusters?: ArrayLike<number>;
}

/** The options of `leaderboard`. */
export interface LeaderboardOptions extends LintScoresOptions, ResultRankIntervalsOptions {}

/** The options of `judgeCheck`. */
export interface JudgeCheckOptions {
    /** How a label is compared with the other humans: the share of equal labels, or the negative root mean squared difference. */
    scoring?: "accuracy" | "neg_rmse";
    /** The allowed advantage of the humans, at least 0 and below 1; 0.2 by default. */
    epsilon?: number;
    /** The false discovery rate, between 0 and 1; 0.05 by default. */
    q?: number;
    /** The annotators with fewer items are skipped; 30 by default. */
    minItems?: number;
}

/** What is wrong with the data. */
export interface Problem {
    /** The name of the Python class, such as `SeparationError`; the warnings end with `Warning`. */
    name: string;
    /** What is wrong, and what helps. */
    message: string;
    /** The groups of elements of a `SeparationError`, each never losing to the groups after it. */
    groups?: number[][];
    /** The elements that a warning is about. */
    elements?: number[];
    /** The element with the most comparisons, of an `UnevenComparisonsWarning`. */
    most?: number;
    /** The pairs of an `OneSidedPairsWarning`, each with the winner first. */
    pairs?: [number, number][];
}

/** A problem of the data that `lint` finds. */
export interface Finding {
    /** The error or the warning that the functions in `affects` give. */
    problem: Problem;
    /** The names of these functions, with their default options. */
    affects: string[];
}

/** The options of `bootstrap`. */
export interface BootstrapOptions extends CovarianceOptions {
    /** The number of resamples; 1000 by default. */
    nResamples?: number;
    /** The confidence level; 0.95 by default. */
    confidenceLevel?: number;
    /** The kind of the interval; "percentile" by default. */
    bootstrapMethod?: "percentile" | "basic";
    /** The seed, which makes the result reproducible. */
    randomState?: number | bigint;
}

/** The options of the rank intervals of results, such as those of `covariance` and `bootstrap`. */
export interface ResultRankIntervalsOptions {
    /** The confidence level; 0.95 by default. */
    confidenceLevel?: number;
    /** Whether the level holds for all the ranks at once; true by default. */
    simultaneous?: boolean;
}

/** The options of the rank intervals from bootstrap draws. */
export interface DrawsTestOptions {
    /**
     * The test of every pair of elements: "t" by default. "percentile" suits skewed draws and does not depend on
     * the scale of the scores, but needs at least the number of ordered pairs divided by `1 - confidenceLevel` draws.
     */
    test?: "t" | "percentile";
}

/** The options of `rankIntervals` and `rankIntervalsFromCovariance`. */
export interface RankIntervalsOptions extends ResultRankIntervalsOptions {
    /**
     * The number of independent clusters behind the draws or the covariance, or of items when they are independent:
     * one for all the elements, or one per element. By default, it is taken as large, and the t-tests become normal.
     */
    nClusters?: number | ArrayLike<number>;
}

/** The options of `alpha`. */
export interface AlphaOptions {
    /**
     * The distance between two ratings; "nominal" by default. A function takes two of the `values` and returns
     * a finite, non-negative number, used as it is, not squared. The distance from a value to itself is 0, and if
     * the function is not symmetric, alpha uses the mean of both directions.
     */
    distance?: "nominal" | "ordinal" | "interval" | "ratio" | ((left: number, right: number) => number);
}

/** The options of `alphaConfidenceInterval`. */
export interface AlphaConfidenceIntervalOptions extends AlphaOptions {
    /** The group of each unit, such as its document; by default, each unit is its own. */
    clusters?: ArrayLike<number>;
    /** The confidence level; 0.95 by default. */
    confidenceLevel?: number;
}

/** The options of `alphaBootstrap`. */
export interface AlphaBootstrapOptions extends AlphaConfidenceIntervalOptions {
    /** The number of resamples; 5000 by default. */
    nResamples?: number;
    /** The seed, which makes the result reproducible. */
    randomState?: number | bigint;
}
"#;

/// Every error reaches JavaScript as an `Error` whose `name` is the name of the Python exception;
/// `SeparationError` has the `groups`.
impl From<Error> for JsValue {
    fn from(error: Error) -> Self {
        let thrown = js_sys::Error::new(&error.to_string());
        thrown.set_name(error.name());

        set_error_details(&thrown, &error);
        thrown.into()
    }
}

fn set_error_details(object: &Object, error: &Error) {
    if let Error::Separated { groups, .. } = error {
        let groups: Array = groups.iter().map(|group| numbers(group)).collect();
        set(object, "groups", &groups);
    }
}

fn set_warning_details(object: &Object, warning: &Warning) {
    match warning {
        Warning::SmallSample { elements, .. }
        | Warning::ZeroWidth { elements, .. }
        | Warning::SkewedDraws { elements }
        | Warning::FewDraws { elements, .. } => set(object, "elements", &numbers(elements)),
        Warning::UnevenComparisons { most, elements } => {
            set(object, "most", &(*most).into());
            set(object, "elements", &numbers(elements));
        }
        Warning::OneSidedPairs { pairs } => {
            let pairs: Array = pairs
                .iter()
                .map(|&pair| numbers(&<[usize; 2]>::from(pair)))
                .collect();
            set(object, "pairs", &pairs);
        }
        _ => {}
    }
}

fn numbers(values: &[usize]) -> JsValue {
    values
        .iter()
        .map(|&value| JsValue::from(value))
        .collect::<Array>()
        .into()
}

fn set(object: &Object, name: &str, value: &JsValue) {
    js_sys::Reflect::set(object, &JsValue::from_str(name), value)
        .expect("a new object accepts any property");
}

/// The wins and the ties between the elements.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct Matrices {
    /// The wins of element `i` over element `j`, at `i * n + j`.
    #[wasm_bindgen(js_name = "winMatrix")]
    pub win_matrix: Vec<f64>,
    /// The ties between element `i` and element `j`, at `i * n + j`.
    #[wasm_bindgen(js_name = "tieMatrix")]
    pub tie_matrix: Vec<f64>,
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
            warn(&Warning::Convergence {
                method: method.name(),
                limit: convergence.iterations,
            });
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

/// Rank intervals, in the order of the elements.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct RankIntervals {
    /// The scores.
    pub scores: Vec<f64>,
    /// The best rank that each element can have; 1 is the best.
    #[wasm_bindgen(js_name = "rankLow")]
    pub rank_low: Vec<usize>,
    /// The worst rank that each element can have.
    #[wasm_bindgen(js_name = "rankHigh")]
    pub rank_high: Vec<usize>,
    /// The lower bounds of the per-element intervals: percentiles of the draws, or Student's t for a covariance.
    pub low: Vec<f64>,
    /// The upper bounds of the per-element intervals.
    pub high: Vec<f64>,
    /// The share of the draws, or of the items, without a score for each element.
    pub missing: Vec<f64>,
    /// Whether element `i` is clearly better than element `j`, at `i * n + j`.
    pub better: Vec<u8>,
}

impl RankIntervals {
    fn from_ranks(
        scores: Vec<f64>,
        ranks: &Ranks,
        low: Vec<f64>,
        high: Vec<f64>,
        missing: Vec<f64>,
    ) -> Self {
        let n = ranks.better.nrows();

        Self {
            scores,
            rank_low: ranks.n_better.iter().map(|better| 1 + better).collect(),
            rank_high: ranks.n_worse.iter().map(|worse| n - worse).collect(),
            low,
            high,
            missing,
            better: ranks
                .better
                .iter()
                .map(|&better| u8::from(better))
                .collect(),
        }
    }
}

/// The scores of a pairwise method with their covariance.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct Covariance {
    /// The scores, in the order of `elements`; for Bradley–Terry and Newman, their logarithms, which sum to zero.
    pub scores: Vec<f64>,
    /// The indices of the scored elements.
    pub elements: Vec<usize>,
    /// The indices of the elements without comparisons, which have no scores.
    pub absent: Vec<usize>,
    /// The number of iterations of the method.
    pub iterations: Option<usize>,
    /// The tie parameter of Newman's method.
    pub v: Option<f64>,
    /// The covariance of these scores, row-major.
    pub cov: Vec<f64>,
    /// The number of clusters with comparisons of each element; without clusters, of these comparisons.
    #[wasm_bindgen(js_name = "nClusters")]
    pub n_clusters: Vec<usize>,
}

#[wasm_bindgen]
impl Covariance {
    /// Finds the rank intervals of the elements, as `evalica.rank_intervals(result)` in Python.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when the confidence level is outside (0, 1).
    #[wasm_bindgen(js_name = "rankIntervals")]
    pub fn rank_intervals(
        &self,
        #[wasm_bindgen(unchecked_optional_param_type = "ResultRankIntervalsOptions")]
        options: &JsValue,
    ) -> Result<RankIntervals, Error> {
        let options = RankOptions::of_result(options, self.n_clusters.clone(), false)?;
        ranks_from_covariance(&self.scores, &self.cov, &options)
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
    /// The number of clusters with comparisons of each element; without clusters, of these comparisons.
    #[wasm_bindgen(js_name = "nClusters")]
    pub n_clusters: Vec<usize>,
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
    /// Throws a `ValueError` when an element has fewer than two draws, or the confidence level is outside (0, 1),
    /// and an `InsufficientDataError` when there are too few draws for the percentile test.
    #[wasm_bindgen(js_name = "rankIntervals")]
    pub fn rank_intervals(
        &self,
        #[wasm_bindgen(
            unchecked_optional_param_type = "ResultRankIntervalsOptions & DrawsTestOptions"
        )]
        options: &JsValue,
    ) -> Result<RankIntervals, Error> {
        let options = RankOptions::of_result(options, self.n_clusters.clone(), true)?;

        if !self.compares_ratios {
            return ranks_from_draws(&self.scores, &self.distribution, &options);
        }

        let logarithms = |values: &[f64]| values.iter().map(|value| value.ln()).collect::<Vec<_>>();
        ranks_from_draws(
            &logarithms(&self.scores),
            &logarithms(&self.distribution),
            &options,
        )
    }
}

/// The outcome of the pairwise comparison.
#[wasm_bindgen(js_name = "Winner")]
#[derive(Clone, Copy, Debug)]
pub enum WinnerJs {
    /// There is a tie.
    Draw = 0,
    /// The first element won.
    X = 1,
    /// The second element won.
    Y = 2,
}

/// Rejects what JavaScript would round or replace by 0 without an error, such as `undefined`, which arrives as `NaN`.
#[expect(clippy::cast_possible_truncation)]
fn integer(name: &str, value: f64) -> Result<i64, Error> {
    if value.fract() == 0.0 && value.abs() <= js_sys::Number::MAX_SAFE_INTEGER {
        Ok(value as i64)
    } else {
        Err(Error::Value(format!(
            "{name} must be whole numbers, not {value}"
        )))
    }
}

fn index(name: &str, value: f64) -> Result<usize, Error> {
    usize::try_from(integer(name, value)?)
        .map_err(|_| Error::Value(format!("{name} must be indices from 0, not {value}")))
}

fn indices(name: &str, values: &[f64]) -> Result<Vec<usize>, Error> {
    values.iter().map(|&value| index(name, value)).collect()
}

fn winners_of(codes: &[f64]) -> Result<Vec<Winner>, Error> {
    codes
        .iter()
        .map(|&code| {
            integer("winners", code)
                .ok()
                .and_then(|code| u8::try_from(code).ok())
                .and_then(|code| Winner::try_from(code).ok())
                .ok_or_else(|| Error::UnknownWinner(code.to_string()))
        })
        .collect()
}

#[wasm_bindgen]
extern "C" {
    /// An array of numbers from JavaScript, typed or not.
    #[wasm_bindgen(typescript_type = "ArrayLike<number>")]
    #[derive(Debug)]
    pub type Numbers;
}

impl Numbers {
    /// The numbers, with `NaN` for a missing one.
    ///
    /// `Float64Array` converts at once, but it makes `null` and the empty string 0, which is a tie or the first element.
    /// Only an array with those, or with what is not a number, is read value by value.
    fn read(&self, name: &str) -> Result<Vec<f64>, Error> {
        if let Some(values) = self.dyn_ref::<Float64Array>() {
            return Ok(values.to_vec());
        }

        if !self.is_object() {
            return Err(Error::Value(format!("{name} must be an array of numbers")));
        }

        let array = self
            .dyn_ref::<Array>()
            .cloned()
            .unwrap_or_else(|| Array::from(self));
        let blank = [JsValue::NULL, JsValue::from_str("")];

        if !blank.iter().any(|value| array.includes(value, 0)) {
            let values = Float64Array::new(&array).to_vec();

            if !values.iter().any(|value| value.is_nan()) {
                return Ok(values);
            }
        }

        array.iter().map(|value| number_of(name, &value)).collect()
    }
}

fn number_of(name: &str, value: &JsValue) -> Result<f64, Error> {
    if value.is_null() || value.is_undefined() {
        return Ok(f64::NAN);
    }

    value
        .as_f64()
        .or_else(|| value.as_bool().map(|value| f64::from(u8::from(value))))
        .ok_or_else(|| {
            let hint = match name {
                "xs" | "ys" => "; number the elements with indexing",
                "scores" | "denominators" | "human" => {
                    "; map grades to numbers, such as 1 for correct and 0 for wrong"
                }
                _ => "",
            };
            let value = value
                .as_string()
                .map_or_else(|| format!("{value:?}"), |text| format!("{text:?}"));

            Error::Value(format!("{name} must hold numbers, not {value}{hint}"))
        })
}

/// The options of one call. Reading an option removes it, so that whatever is left at the end is unknown.
struct Options(Vec<(String, JsValue)>);

impl Options {
    fn new(options: &JsValue) -> Result<Self, Error> {
        if options.is_undefined() || options.is_null() {
            return Ok(Self(Vec::new()));
        }

        let object: &Object = options
            .dyn_ref()
            .ok_or_else(|| Error::Value("options must be an object".to_owned()))?;

        Ok(Self(
            Object::entries(object)
                .iter()
                .map(|entry| {
                    let entry = Array::from(&entry);
                    (entry.get(0).as_string().unwrap_or_default(), entry.get(1))
                })
                .collect(),
        ))
    }

    fn take<T>(
        &mut self,
        name: &str,
        expected: &str,
        convert: impl FnOnce(&JsValue) -> Option<T>,
    ) -> Result<Option<T>, Error> {
        let Some(position) = self.0.iter().position(|(key, _)| key == name) else {
            return Ok(None);
        };
        let (_, value) = self.0.swap_remove(position);

        if value.is_undefined() || value.is_null() {
            return Ok(None);
        }

        convert(&value)
            .map(Some)
            .ok_or_else(|| Error::Value(format!("{name} must be {expected}")))
    }

    fn number(&mut self, name: &str) -> Result<Option<f64>, Error> {
        self.take(name, "a number", JsValue::as_f64)
    }

    fn numbers(&mut self, name: &str) -> Result<Option<Vec<f64>>, Error> {
        self.take(name, "an array of numbers", |value| {
            value
                .is_object()
                .then(|| value.unchecked_ref::<Numbers>().read(name))
        })?
        .transpose()
    }

    fn indices(&mut self, name: &str) -> Result<Option<Vec<usize>>, Error> {
        self.numbers(name)?
            .map(|values| indices(name, &values))
            .transpose()
    }

    fn count(&mut self, name: &str) -> Result<Option<usize>, Error> {
        self.take(name, "a whole number from 0", |value| {
            index(name, value.as_f64()?).ok()
        })
    }

    fn flag(&mut self, name: &str) -> Result<Option<bool>, Error> {
        self.take(name, "true or false", JsValue::as_bool)
    }

    fn text(&mut self, name: &str) -> Result<Option<String>, Error> {
        self.take(name, "a string", JsValue::as_string)
    }

    fn seed(&mut self) -> Result<Option<u64>, Error> {
        self.take("randomState", "a whole number from 0", |value| {
            value.dyn_ref::<BigInt>().map_or_else(
                || u64::try_from(integer("randomState", value.as_f64()?).ok()?).ok(),
                |value| u64::try_from(value.clone()).ok(),
            )
        })
    }

    fn finish(self) -> Result<(), Error> {
        self.0.first().map_or(Ok(()), |(name, _)| {
            Err(Error::Value(format!("unknown option {name:?}")))
        })
    }
}

/// The options of the rank intervals.
struct RankOptions {
    n_clusters: Option<Vec<usize>>,
    test: DrawsTest,
    confidence_level: f64,
    simultaneous: bool,
}

impl RankOptions {
    /// Reads the options for the scores of the caller, who may know the number of clusters.
    fn read(options: &JsValue, has_draws: bool) -> Result<Self, Error> {
        let mut options = Options::new(options)?;
        let n_clusters = options
            .take("nClusters", "a number or an array of numbers", |value| {
                value.as_f64().map(|count| Ok(vec![count])).or_else(|| {
                    value
                        .is_object()
                        .then(|| value.unchecked_ref::<Numbers>().read("nClusters"))
                })
            })?
            .map(|counts| indices("nClusters", &counts?))
            .transpose()?;
        Self::finish(options, n_clusters, has_draws)
    }

    /// Reads the options for a result, which has its own numbers of clusters.
    fn of_result(
        options: &JsValue,
        n_clusters: Vec<usize>,
        has_draws: bool,
    ) -> Result<Self, Error> {
        Self::finish(Options::new(options)?, Some(n_clusters), has_draws)
    }

    /// Reads the other options; only draws have a choice of the test.
    fn finish(
        mut options: Options,
        n_clusters: Option<Vec<usize>>,
        has_draws: bool,
    ) -> Result<Self, Error> {
        let test = match options.text("test")? {
            Some(name) => name.parse()?,
            None => DrawsTest::default(),
        };

        if test == DrawsTest::Percentile && !has_draws {
            return Err(Error::Value("the percentile test needs draws".to_owned()));
        }

        let confidence_level = options
            .number("confidenceLevel")?
            .unwrap_or(CONFIDENCE_LEVEL);
        let simultaneous = options.flag("simultaneous")?.unwrap_or(true);
        options.finish()?;

        Ok(Self {
            n_clusters,
            test,
            confidence_level,
            simultaneous,
        })
    }
}

/// The comparisons of one call with their weights.
struct Input {
    xs: Vec<usize>,
    ys: Vec<usize>,
    winners: Vec<Winner>,
    total: usize,
    weights: Option<Vec<f64>>,
    win_weight: f64,
    tie_weight: f64,
}

impl Input {
    /// Reads the comparisons with the options that every method shares, checking the options first and warning as Python does.
    fn read(
        method: &Method,
        xs: &Numbers,
        ys: &Numbers,
        winners: &Numbers,
        total: usize,
        mut options: Options,
    ) -> Result<Self, Error> {
        let weights = options.numbers("weights")?;
        let win_weight = options.number("winWeight")?.unwrap_or(WIN_WEIGHT);
        let tie_weight = options
            .number("tieWeight")?
            .unwrap_or_else(|| method.tie_weight());
        options.finish()?;
        method.check(win_weight, tie_weight)?;

        let input = Self {
            xs: indices("xs", &xs.read("xs")?)?,
            ys: indices("ys", &ys.read("ys")?)?,
            winners: winners_of(&winners.read("winners")?)?,
            total,
            weights,
            win_weight,
            tie_weight,
        };

        warn_about([
            self_comparisons(&input.comparisons()),
            uneven_comparisons(method, &input.comparisons())?,
        ]);

        Ok(input)
    }

    fn comparisons(&self) -> Comparisons<'_> {
        Comparisons {
            xs: ArrayView1::from(&self.xs),
            ys: ArrayView1::from(&self.ys),
            winners: ArrayView1::from(&self.winners),
            total: self.total,
            weights: self.weights.as_ref().map(ArrayView1::from),
            win_weight: self.win_weight,
            tie_weight: Some(self.tie_weight),
        }
    }
}

/// Ranks the comparisons with the method whose options `read` takes.
fn rank(
    read: impl FnOnce(&mut Options) -> Result<Method, Error>,
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    options: &JsValue,
) -> Result<Ranking, Error> {
    let mut options = Options::new(options)?;
    let method = read(&mut options)?;
    let input = Input::read(&method, xs, ys, winners, total, options)?;
    let fit = method.fit(&input.comparisons())?;
    Ok(Ranking::from_fit(&method, &fit))
}

/// The ratings, unit by unit, as the index of each value, or -1 when it is missing.
fn codes_of(codes: &[f64], n_units: usize, n_raters: usize) -> Result<Array2<i64>, Error> {
    if n_units.checked_mul(n_raters) != Some(codes.len()) {
        return Err(Error::LengthMismatch);
    }

    let codes: Vec<i64> = codes
        .iter()
        .map(|&code| integer("codes", code))
        .collect::<Result<_, _>>()?;

    Ok(Array2::from_shape_vec((n_units, n_raters), codes)?)
}

/// Reads the distance: its name, or a function of two ratings.
///
/// # Errors
///
/// What the function throws reaches the caller unchanged.
fn distance_of(options: &mut Options, unique_values: &[f64]) -> Result<Distance, JsValue> {
    let distance = options.take("distance", "a string or a function", |value| {
        (value.is_string() || value.is_function()).then(|| value.clone())
    })?;
    let distance = distance.unwrap_or_else(|| DISTANCE.into());

    let Some(func) = distance.dyn_ref::<Function>() else {
        return Ok(distance.as_string().unwrap_or_default().parse()?);
    };

    let n_unique = unique_values.len();
    let mut matrix = Array2::zeros((n_unique, n_unique));

    for ((i, j), distance) in matrix.indexed_iter_mut() {
        let (left, right) = (unique_values[i].into(), unique_values[j].into());
        *distance = func
            .call2(&JsValue::UNDEFINED, &left, &right)?
            .as_f64()
            .unwrap_or(f64::NAN);
    }

    Ok(Distance::CustomMatrix(matrix))
}

fn read_bradley_terry(options: &mut Options) -> Result<Method, Error> {
    Ok(Method::BradleyTerry(BradleyTerry {
        tolerance: options.number("tolerance")?.unwrap_or(TOLERANCE),
        limit: options.count("limit")?.unwrap_or(LIMIT),
        smoothing: options.number("smoothing")?.unwrap_or(SMOOTHING),
    }))
}

fn read_newman(options: &mut Options) -> Result<Method, Error> {
    Ok(Method::Newman(Newman {
        v_init: options.number("vInit")?.unwrap_or(V_INIT),
        tolerance: options.number("tolerance")?.unwrap_or(TOLERANCE),
        limit: options.count("limit")?.unwrap_or(LIMIT),
    }))
}

fn read_eigen(options: &mut Options) -> Result<Method, Error> {
    Ok(Method::Eigen(Eigen {
        tolerance: options.number("tolerance")?.unwrap_or(TOLERANCE),
        limit: options.count("limit")?.unwrap_or(LIMIT),
    }))
}

fn read_pagerank(options: &mut Options) -> Result<Method, Error> {
    Ok(Method::PageRank(PageRank {
        damping: options.number("damping")?.unwrap_or(DAMPING),
        tolerance: options.number("tolerance")?.unwrap_or(TOLERANCE),
        limit: options.count("limit")?.unwrap_or(LIMIT),
    }))
}

fn read_elo(options: &mut Options) -> Result<Method, Error> {
    Ok(Method::Elo(Elo {
        initial: options.number("initial")?.unwrap_or(INITIAL),
        base: options.number("base")?.unwrap_or(BASE),
        scale: options.number("scale")?.unwrap_or(SCALE),
        k: options.number("k")?.unwrap_or(K),
    }))
}

/// Numbers the elements from 0, as `evalica.indexing` in Python.
///
/// # Errors
///
/// Throws a `ValueError` when an element is missing, or the index has an element twice or lacks one.
#[wasm_bindgen(js_name = "indexing", skip_typescript)]
#[expect(clippy::needless_pass_by_value)]
pub fn indexing_wasm(
    xs: Vec<JsValue>,
    ys: Vec<JsValue>,
    index: Option<Vec<JsValue>>,
) -> Result<Object, Error> {
    let numbers = Map::new();
    let labels = Array::new();
    let mut repeated: Vec<&JsValue> = Vec::new();

    for label in index
        .as_ref()
        .map_or_else(|| xs.iter().chain(&ys), |index| index.iter().chain(&[]))
    {
        if label.is_undefined() || label.is_null() || label.as_f64().is_some_and(f64::is_nan) {
            return Err(Error::Value(
                "elements must not be missing; leave out the comparisons without both elements"
                    .to_owned(),
            ));
        }

        if !numbers.has(label) {
            numbers.set(label, &labels.length().into());
            labels.push(label);
        } else if index.is_some() && !repeated.contains(&label) {
            repeated.push(label);
        }
    }

    if !repeated.is_empty() {
        let names: Vec<String> = repeated
            .into_iter()
            .map(|label| label.as_string().unwrap_or_else(|| format!("{label:?}")))
            .collect();
        return Err(Error::Value(format!(
            "index must have unique labels; repeated: {}",
            listing(&names)
        )));
    }

    let numbered = |elements: &[JsValue]| {
        elements
            .iter()
            .map(|label| {
                let number = numbers.get(label);

                if number.is_undefined() {
                    let name = label
                        .as_string()
                        .map_or_else(|| format!("{label:?}"), |name| format!("{name:?}"));
                    Err(Error::Value(format!("index has no {name}")))
                } else {
                    Ok(number)
                }
            })
            .collect::<Result<Array, _>>()
    };

    let result = Object::new();
    set(&result, "xs", &numbered(&xs)?.into());
    set(&result, "ys", &numbered(&ys)?.into());
    set(&result, "index", &labels);
    Ok(result)
}

/// Counts the wins and the ties between the elements, as `evalica.matrices` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid.
#[wasm_bindgen(js_name = "matrices")]
pub fn matrices_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "MatricesOptions")] options: &JsValue,
) -> Result<Matrices, Error> {
    let mut options = Options::new(options)?;
    let weights = options.numbers("weights")?;
    options.finish()?;

    let xs = indices("xs", &xs.read("xs")?)?;
    let weights = weights.unwrap_or_else(|| vec![1.0; xs.len()]);
    check_weights(&ArrayView1::from(&weights))?;

    let (wins, ties) = matrices(
        &ArrayView1::from(&xs),
        &ArrayView1::from(&indices("ys", &ys.read("ys")?)?),
        &ArrayView1::from(&winners_of(&winners.read("winners")?)?),
        &ArrayView1::from(&weights),
        total,
    )?;

    Ok(Matrices {
        win_matrix: wins.into_iter().collect(),
        tie_matrix: ties.into_iter().collect(),
    })
}

/// Estimates how likely every element wins over every other from their scores, as `evalica.pairwise_scores` in Python.
///
/// The probability that element `i` wins over element `j` is at `i * n + j`.
///
/// # Errors
///
/// Throws a `ValueError` when a score is not finite and positive.
#[wasm_bindgen(js_name = "pairwiseScores")]
pub fn pairwise_scores_wasm(scores: &Numbers) -> Result<Vec<f64>, Error> {
    let scores = scores.read("scores")?;
    Ok(pairwise_scores(&ArrayView1::from(&scores))?
        .into_iter()
        .collect())
}

/// Counts the wins of every element, as `evalica.counting` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid.
#[wasm_bindgen(js_name = "counting")]
pub fn counting_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "ComparisonOptions")] options: &JsValue,
) -> Result<Ranking, Error> {
    rank(|_| Ok(Method::Counting), xs, ys, winners, total, options)
}

/// Averages the pairwise win rates of every element, as `evalica.average_win_rate` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid.
#[wasm_bindgen(js_name = "averageWinRate")]
pub fn average_win_rate_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "ComparisonOptions")] options: &JsValue,
) -> Result<Ranking, Error> {
    rank(
        |_| Ok(Method::AverageWinRate),
        xs,
        ys,
        winners,
        total,
        options,
    )
}

/// Computes the Bradley–Terry scores, as `evalica.bradley_terry` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the scores do not exist.
#[wasm_bindgen(js_name = "bradleyTerry")]
pub fn bradley_terry_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "ComparisonOptions & BradleyTerryOptions")]
    options: &JsValue,
) -> Result<Ranking, Error> {
    rank(read_bradley_terry, xs, ys, winners, total, options)
}

/// Computes Newman's scores and tie parameter, as `evalica.newman` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the scores do not exist.
#[wasm_bindgen(js_name = "newman")]
pub fn newman_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "ComparisonOptions & NewmanOptions")]
    options: &JsValue,
) -> Result<Ranking, Error> {
    rank(read_newman, xs, ys, winners, total, options)
}

/// Computes the eigenvector scores, as `evalica.eigen` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the scores do not exist.
#[wasm_bindgen(js_name = "eigen")]
pub fn eigen_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "ComparisonOptions & IterationOptions")] options: &JsValue,
) -> Result<Ranking, Error> {
    rank(read_eigen, xs, ys, winners, total, options)
}

/// Computes the `PageRank` scores, as `evalica.pagerank` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid.
#[wasm_bindgen(js_name = "pagerank")]
pub fn pagerank_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "ComparisonOptions & PageRankOptions")] options: &JsValue,
) -> Result<Ranking, Error> {
    rank(read_pagerank, xs, ys, winners, total, options)
}

/// Computes the Elo ratings, as `evalica.elo` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is invalid or the ratings could overflow.
#[wasm_bindgen(js_name = "elo")]
pub fn elo_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "ComparisonOptions & EloOptions")]
    options: &JsValue,
) -> Result<Ranking, Error> {
    rank(read_elo, xs, ys, winners, total, options)
}

/// A ranking method with its options, for `bootstrap` and `covariance`.
#[wasm_bindgen(js_name = "Method")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MethodJs(Method);

impl MethodJs {
    fn new(
        read: impl FnOnce(&mut Options) -> Result<Method, Error>,
        options: &JsValue,
    ) -> Result<Self, Error> {
        let mut options = Options::new(options)?;
        let method = read(&mut options)?;
        options.finish()?;
        Ok(Self(method))
    }
}

#[wasm_bindgen(js_class = "Method")]
impl MethodJs {
    /// Counts the wins, as `evalica.counting`.
    #[wasm_bindgen]
    #[must_use]
    #[expect(clippy::missing_const_for_fn)]
    pub fn counting() -> Self {
        Self(Method::Counting)
    }

    /// Averages the pairwise win rates, as `evalica.average_win_rate`.
    #[wasm_bindgen(js_name = "averageWinRate")]
    #[must_use]
    #[expect(clippy::missing_const_for_fn)]
    pub fn average_win_rate() -> Self {
        Self(Method::AverageWinRate)
    }

    /// The Bradley–Terry scores, as `evalica.bradley_terry`.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when an option is unknown or of another type.
    #[wasm_bindgen(js_name = "bradleyTerry")]
    pub fn bradley_terry(
        #[wasm_bindgen(unchecked_optional_param_type = "BradleyTerryOptions")] options: &JsValue,
    ) -> Result<Self, Error> {
        Self::new(read_bradley_terry, options)
    }

    /// Newman's scores, as `evalica.newman`.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when an option is unknown or of another type.
    #[wasm_bindgen]
    pub fn newman(
        #[wasm_bindgen(unchecked_optional_param_type = "NewmanOptions")] options: &JsValue,
    ) -> Result<Self, Error> {
        Self::new(read_newman, options)
    }

    /// The eigenvector scores, as `evalica.eigen`.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when an option is unknown or of another type.
    #[wasm_bindgen]
    pub fn eigen(
        #[wasm_bindgen(unchecked_optional_param_type = "IterationOptions")] options: &JsValue,
    ) -> Result<Self, Error> {
        Self::new(read_eigen, options)
    }

    /// The `PageRank` scores, as `evalica.pagerank`.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when an option is unknown or of another type.
    #[wasm_bindgen]
    pub fn pagerank(
        #[wasm_bindgen(unchecked_optional_param_type = "PageRankOptions")] options: &JsValue,
    ) -> Result<Self, Error> {
        Self::new(read_pagerank, options)
    }

    /// The Elo ratings, as `evalica.elo`.
    ///
    /// # Errors
    ///
    /// Throws a `ValueError` when an option is unknown or of another type.
    #[wasm_bindgen]
    pub fn elo(
        #[wasm_bindgen(unchecked_optional_param_type = "EloOptions")] options: &JsValue,
    ) -> Result<Self, Error> {
        Self::new(read_elo, options)
    }
}

/// Computes Krippendorff's alpha of factorized ratings, as `evalica.alpha` in Python.
///
/// The `codes` are the ratings unit by unit, each as the index of its value or -1 when it is missing.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown, the input is invalid,
/// or the ratings do not vary.
#[wasm_bindgen(js_name = "alpha")]
pub fn alpha_wasm(
    codes: &Numbers,
    #[wasm_bindgen(js_name = "values")] unique_values: &Numbers,
    #[wasm_bindgen(js_name = "units")] n_units: usize,
    #[wasm_bindgen(js_name = "raters")] n_raters: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "AlphaOptions")] options: &JsValue,
) -> Result<Alpha, JsValue> {
    let unique_values = unique_values.read("values")?;
    let mut options = Options::new(options)?;
    let distance = distance_of(&mut options, &unique_values)?;
    options.finish()?;

    let codes = codes_of(&codes.read("codes")?, n_units, n_raters)?;
    let (alpha, observed, expected) =
        alpha::alpha_from_factorized(&codes.view(), &unique_values, distance)?;

    Ok(Alpha {
        alpha,
        observed,
        expected,
    })
}

/// Computes the closed-form confidence interval of Krippendorff's alpha of factorized ratings,
/// as `evalica.alpha_confidence_interval` in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown, the input is invalid,
/// the ratings do not vary, or fewer than two units or clusters have two or more ratings.
#[wasm_bindgen(js_name = "alphaConfidenceInterval")]
pub fn alpha_confidence_interval_wasm(
    codes: &Numbers,
    #[wasm_bindgen(js_name = "values")] unique_values: &Numbers,
    #[wasm_bindgen(js_name = "units")] n_units: usize,
    #[wasm_bindgen(js_name = "raters")] n_raters: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "AlphaConfidenceIntervalOptions")]
    options: &JsValue,
) -> Result<AlphaConfidenceInterval, JsValue> {
    let unique_values = unique_values.read("values")?;
    let mut options = Options::new(options)?;
    let distance = distance_of(&mut options, &unique_values)?;
    let clusters = options.indices("clusters")?;
    let confidence_level = options
        .number("confidenceLevel")?
        .unwrap_or(CONFIDENCE_LEVEL);
    options.finish()?;

    let clustered = clusters.is_some();
    let clusters = clusters.unwrap_or_else(|| (0..n_units).collect());
    let codes = codes_of(&codes.read("codes")?, n_units, n_raters)?;
    let result = alpha::alpha_confidence_interval_from_factorized(
        &codes.view(),
        &unique_values,
        distance,
        &clusters,
        confidence_level,
    )?;

    warn_if_no_width(result.alpha, result.stderr);

    warn_about([
        few_units(result.n_clusters, result.effective_clusters, clustered),
        few_disagreements(&codes.view(), &clusters, clustered),
    ]);

    Ok(AlphaConfidenceInterval {
        alpha: result.alpha,
        observed: result.observed,
        expected: result.expected,
        stderr: result.stderr,
        low: result.low,
        high: result.high,
    })
}

/// Bootstraps Krippendorff's alpha of factorized ratings, as `evalica.alpha_bootstrap` in Python.
///
/// Every resample draws whole units, or whole clusters of them, with replacement. A resample whose ratings do not vary has no alpha:
/// it is `NaN` in the distribution and left out of the interval.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the distance is unknown, the input is invalid,
/// the ratings do not vary, or fewer than two units or clusters have two or more ratings.
#[wasm_bindgen(js_name = "alphaBootstrap")]
pub fn alpha_bootstrap_wasm(
    codes: &Numbers,
    #[wasm_bindgen(js_name = "values")] unique_values: &Numbers,
    #[wasm_bindgen(js_name = "units")] n_units: usize,
    #[wasm_bindgen(js_name = "raters")] n_raters: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "AlphaBootstrapOptions")] options: &JsValue,
) -> Result<AlphaBootstrap, JsValue> {
    let unique_values = unique_values.read("values")?;
    let mut options = Options::new(options)?;
    let distance = distance_of(&mut options, &unique_values)?;
    let clusters = options.indices("clusters")?;
    let n_resamples = options.count("nResamples")?.unwrap_or(N_RESAMPLES);
    let confidence_level = options
        .number("confidenceLevel")?
        .unwrap_or(CONFIDENCE_LEVEL);
    let random_state = options.seed()?;
    options.finish()?;
    check_confidence_level(confidence_level)?;

    let codes = codes_of(&codes.read("codes")?, n_units, n_raters)?;
    let clustered = clusters.is_some();
    let clusters = groups(clusters, n_units)?;
    let units = alpha::pairable_units(&codes.view());
    let groups = groups(
        Some(units.iter().map(|&unit| clusters[unit]).collect()),
        units.len(),
    )?;
    let n_groups = groups.iter().max().map_or(0, |&group| group + 1);
    let codes = codes.select(Axis(0), &units);
    let result = alpha::alpha_bootstrap_from_factorized(
        &codes.view(),
        &unique_values,
        distance.clone(),
        &groups,
        resamples(n_groups, n_resamples, random_state),
    )?;
    let interval = alpha::percentile_interval(&result.distribution, confidence_level)?;
    let undefined = result
        .distribution
        .iter()
        .filter(|draw| draw.is_nan())
        .count();

    if undefined > 0 {
        warn(&Warning::UndefinedResamples {
            count: undefined,
            total: n_resamples,
            estimate: "alpha",
        });
    }

    warn_if_no_width(result.alpha, interval.stderr);

    let effective = alpha::effective_clusters(&codes.view(), &unique_values, distance, &groups)?;

    warn_about([
        few_units(n_groups, effective, clustered),
        few_disagreements(&codes.view(), &groups, clustered),
    ]);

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

/// Finds the rank intervals of the scores from bootstrap draws, as `evalica.rank_intervals(scores, draws=...)` in Python.
///
/// The draws are row-major, one row of all the elements per resample, with `NaN` for a missing draw.
///
/// # Errors
///
/// Throws a `ValueError` when the scores are not finite, the draws do not fit the scores,
/// an element has fewer than two draws, `nClusters` has a number below 2 or the wrong length,
/// or the confidence level is outside (0, 1), and an `InsufficientDataError` when there are too few draws
/// for the percentile test.
#[wasm_bindgen(js_name = "rankIntervals")]
pub fn rank_intervals_wasm(
    scores: &Numbers,
    draws: &Numbers,
    #[wasm_bindgen(unchecked_optional_param_type = "RankIntervalsOptions & DrawsTestOptions")]
    options: &JsValue,
) -> Result<RankIntervals, Error> {
    ranks_from_draws(
        &scores.read("scores")?,
        &draws.read("draws")?,
        &RankOptions::read(options, true)?,
    )
}

fn ranks_from_draws(
    scores: &[f64],
    draws: &[f64],
    options: &RankOptions,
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
        options.n_clusters.as_deref(),
        options.test,
        options.confidence_level,
        options.simultaneous,
    )?;
    let threshold = few_draws(options.confidence_level);
    let present: Vec<usize> = draws
        .columns()
        .into_iter()
        .map(|column| column.iter().filter(|draw| !draw.is_nan()).count())
        .collect();
    let few: Vec<usize> = (0..n).filter(|&i| present[i] < threshold).collect();

    if let Some(fewest) = few.iter().map(|&i| present[i]).min() {
        warn(&Warning::FewDraws {
            count: fewest,
            threshold,
            elements: few,
        });
    }

    if options.test == DrawsTest::StudentT {
        warn_about([skewed_draws(&draws)]);
    }

    Ok(RankIntervals::from_ranks(
        scores.to_vec(),
        &result.ranks,
        result.low.to_vec(),
        result.high.to_vec(),
        result.missing.to_vec(),
    ))
}

/// Finds the rank intervals of the scores from their covariance, as `evalica.rank_intervals(scores, cov=...)`
/// in Python.
///
/// The covariance is row-major, such as the `cov` of `covariance(...)` with its `scores` and `nClusters`.
///
/// # Errors
///
/// Throws a `ValueError` when the scores are not finite, the covariance is not a symmetric positive
/// semi-definite matrix of their size, `nClusters` has a number below 2 or the wrong length,
/// or the confidence level is outside (0, 1).
#[wasm_bindgen(js_name = "rankIntervalsFromCovariance")]
pub fn rank_intervals_from_covariance_wasm(
    scores: &Numbers,
    cov: &Numbers,
    #[wasm_bindgen(unchecked_optional_param_type = "RankIntervalsOptions")] options: &JsValue,
) -> Result<RankIntervals, Error> {
    ranks_from_covariance(
        &scores.read("scores")?,
        &cov.read("cov")?,
        &RankOptions::read(options, false)?,
    )
}

fn ranks_from_covariance(
    scores: &[f64],
    cov: &[f64],
    options: &RankOptions,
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
        options.n_clusters.as_deref(),
        options.confidence_level,
        options.simultaneous,
    )?;

    Ok(RankIntervals::from_ranks(
        scores.to_vec(),
        &result.ranks,
        result.low.to_vec(),
        result.high.to_vec(),
        vec![0.0; n],
    ))
}

/// The scores of the models on the items with the options that describe them.
struct ItemInput {
    scores: Array2<f64>,
    denominators: Option<Array2<f64>>,
    human: Option<Array2<f64>>,
    clusters: Option<Vec<usize>>,
}

impl ItemInput {
    fn read(
        scores: &Numbers,
        n_models: usize,
        n_items: usize,
        options: &mut Options,
    ) -> Result<Self, Error> {
        let matrix = |values| -> Result<Array2<f64>, Error> {
            Ok(Array2::from_shape_vec((n_models, n_items), values)?)
        };

        Ok(Self {
            denominators: options.numbers("denominators")?.map(matrix).transpose()?,
            human: options.numbers("human")?.map(matrix).transpose()?,
            clusters: options.indices("clusters")?,
            scores: matrix(scores.read("scores")?)?,
        })
    }

    fn scores(&self) -> ItemScores<'_> {
        ItemScores {
            scores: self.scores.view(),
            denominators: self.denominators.as_ref().map(|values| values.view()),
            human: self.human.as_ref().map(|values| values.view()),
            clusters: self.clusters.as_deref().map(ArrayView1::from),
        }
    }
}

/// Ranks the models by their mean score on the items, with rank intervals, as `evalica.leaderboard` in Python.
///
/// The scores go model by model, with `null` or `NaN` for a missing one; average the repeated runs first.
/// With `denominators`, the score of a model is the sum of its scores over that of its denominators. The `human` scores
/// of a random subset of the items correct the scores of a judge. The result is in the order of the models.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input or an option is invalid, or a model has fewer
/// than two items or clusters.
#[wasm_bindgen(js_name = "leaderboard")]
pub fn leaderboard_wasm(
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number | null>")] scores: &Numbers,
    #[wasm_bindgen(js_name = "models")] n_models: usize,
    #[wasm_bindgen(js_name = "items")] n_items: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "LeaderboardOptions")] options: &JsValue,
) -> Result<RankIntervals, Error> {
    let mut options = Options::new(options)?;
    let input = ItemInput::read(scores, n_models, n_items, &mut options)?;
    let options = RankOptions::finish(options, None, false)?;
    let result = leaderboard(
        &input.scores(),
        options.confidence_level,
        options.simultaneous,
    )?;

    warn_about([
        few_items(
            &result.n_clusters,
            &result.effective_clusters,
            input.clusters.is_some(),
            input.human.is_some(),
        ),
        constant_scores(&result.low.view(), &result.high.view()),
    ]);

    Ok(RankIntervals::from_ranks(
        result.scores.to_vec(),
        &result.ranks,
        result.low.to_vec(),
        result.high.to_vec(),
        result.missing.to_vec(),
    ))
}

/// The result of the alternative annotator test, with one value per tested annotator.
#[wasm_bindgen(getter_with_clone)]
#[derive(Debug, PartialEq)]
pub struct JudgeCheck {
    /// Whether the judge can replace the humans: the winning rate is at least 0.5.
    pub passed: bool,
    /// The share of the tested annotators that the judge can replace.
    #[wasm_bindgen(js_name = "winningRate")]
    pub winning_rate: f64,
    /// How often the judge agrees with the other humans at least as well as an annotator, averaged.
    pub advantage: f64,
    /// The indices of the tested annotators.
    pub annotators: Vec<usize>,
    /// The numbers of items that they were tested on.
    pub items: Vec<usize>,
    /// How often the judge matches the other humans at least as well as the annotator does.
    #[wasm_bindgen(js_name = "judgeAdvantage")]
    pub judge_advantage: Vec<f64>,
    /// How often the annotator matches the other humans at least as well as the judge does.
    #[wasm_bindgen(js_name = "humanAdvantage")]
    pub human_advantage: Vec<f64>,
    /// The p-values before the correction for the number of the annotators.
    #[wasm_bindgen(js_name = "pValue")]
    pub p_value: Vec<f64>,
    /// 1 for every annotator that the judge can replace, and 0 for the others.
    pub replaced: Vec<u8>,
    /// The indices of the annotators with fewer than `minItems` items, who are not tested.
    pub skipped: Vec<usize>,
}

/// Checks whether the judge can replace the human annotators, as `evalica.judge_check` in Python.
///
/// The `judge` has one label per item, and the `humans` go annotator by annotator, with `null` or `NaN` for a missing
/// label. The labels are numbers; `indexing` makes them of names, such as `indexing(labels, []).xs`.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when an option is invalid, the lengths do not match,
/// or no annotator has enough items.
#[wasm_bindgen(js_name = "judgeCheck")]
pub fn judge_check_wasm(
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number | null>")] judge: &Numbers,
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number | null>")] humans: &Numbers,
    #[wasm_bindgen(js_name = "annotators")] n_annotators: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "JudgeCheckOptions")] options: &JsValue,
) -> Result<JudgeCheck, Error> {
    let mut options = Options::new(options)?;
    let default = JudgeOptions::default();
    let test = JudgeOptions {
        scoring: options
            .text("scoring")?
            .map_or(Ok(default.scoring), |name| name.parse())?,
        epsilon: options.number("epsilon")?.unwrap_or(default.epsilon),
        q: options.number("q")?.unwrap_or(default.q),
        min_items: options.count("minItems")?.unwrap_or(default.min_items),
    };
    options.finish()?;

    let judge = judge.read("judge")?;
    let humans = Array2::from_shape_vec((n_annotators, judge.len()), humans.read("humans")?)?;
    let result = judge_check(&ArrayView1::from(&judge), &humans.view(), &test)?;
    let tests = &result.annotators;
    warn_about([crate::judge::few_disagreements(tests)]);

    Ok(JudgeCheck {
        passed: result.passed,
        winning_rate: result.winning_rate,
        advantage: result.advantage,
        annotators: tests.iter().map(|test| test.annotator).collect(),
        items: tests.iter().map(|test| test.items).collect(),
        judge_advantage: tests.iter().map(|test| test.judge_advantage).collect(),
        human_advantage: tests.iter().map(|test| test.human_advantage).collect(),
        p_value: tests.iter().map(|test| test.p_value).collect(),
        replaced: tests.iter().map(|test| test.replaced.into()).collect(),
        skipped: result.skipped,
    })
}

fn warn_if_no_width(alpha: f64, stderr: f64) {
    if alpha::has_no_width(alpha, stderr) {
        warn(&Warning::ZeroWidth {
            reason: if alpha < 1.0 {
                "every unit changes alpha equally"
            } else {
                "the raters never disagree"
            },
            elements: Vec::new(),
        });
    }
}

fn warn_if_constant(elements: Vec<usize>) {
    if !elements.is_empty() {
        warn(&Warning::ZeroWidth {
            reason: "all comparisons, or clusters, change them equally",
            elements,
        });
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

    let mut codes = HashMap::new();

    Ok(clusters
        .into_iter()
        .map(|cluster| {
            let next = codes.len();
            *codes.entry(cluster).or_insert(next)
        })
        .collect())
}

/// Computes bootstrap confidence intervals of a ranking method, as `evalica.bootstrap` in Python.
///
/// Every resample draws the comparisons, or whole clusters of them, with replacement and refits the method;
/// a missing draw is `NaN` and left out of the intervals. The interval is percentile or basic; `BCa` is only in Python.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input or an option is invalid,
/// the full fit has no scores, or an element has no score in any resample.
#[wasm_bindgen(js_name = "bootstrap")]
pub fn bootstrap_wasm(
    method: &MethodJs,
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "BootstrapOptions")] options: &JsValue,
) -> Result<Bootstrap, Error> {
    let mut options = Options::new(options)?;
    let clusters = options.indices("clusters")?;
    let n_resamples = options
        .count("nResamples")?
        .unwrap_or(BOOTSTRAP_N_RESAMPLES);
    let confidence_level = options
        .number("confidenceLevel")?
        .unwrap_or(CONFIDENCE_LEVEL);
    let bootstrap_method = options.text("bootstrapMethod")?;
    let random_state = options.seed()?;
    let input = Input::read(&method.0, xs, ys, winners, total, options)?;

    let clustered = clusters.is_some();
    let groups = groups(clusters, input.xs.len())?;
    let n_groups = groups.iter().max().map_or(0, |&group| group + 1);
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

    let result = bootstrap(
        &method.0,
        &input.comparisons(),
        &groups,
        resamples(n_groups, n_resamples, random_state),
    )?;

    if let Some(convergence) = result.unconverged {
        warn(&Warning::Convergence {
            method: method.0.name(),
            limit: convergence.iterations,
        });
    }

    let undefined = result
        .draws
        .rows()
        .into_iter()
        .filter(|row| row.iter().all(|draw| draw.is_nan()))
        .count();

    if undefined > 0 && !result.fit.scores.is_empty() {
        warn(&Warning::UndefinedResamples {
            count: undefined,
            total: n_resamples,
            estimate: "scores",
        });
    }

    warn_about(few_warnings(
        &method.0,
        &input.comparisons(),
        &groups,
        clustered,
    )?);

    if matches!(method.0, Method::AverageWinRate) {
        warn_about([one_sided(&input.comparisons())?]);
    }

    let point = result.fit.expanded();
    let ranking = Ranking::from_fit(&method.0, &result.fit);
    let draws = result.draws.select(Axis(1), &ranking.elements);
    let n_clusters = ranking
        .elements
        .iter()
        .map(|&i| result.n_clusters[i])
        .collect();
    let mut bootstrap = Bootstrap {
        scores: ranking.scores,
        elements: ranking.elements,
        absent: ranking.absent,
        low: Vec::new(),
        high: Vec::new(),
        stderr: Vec::new(),
        missing: Vec::new(),
        distribution: draws.iter().copied().collect(),
        n_clusters,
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

/// Estimates how uncertain the scores of a method are, as `evalica.covariance` in Python.
///
/// It takes every method except the average win rate and Elo. For Bradley–Terry and Newman, the scores are the logarithms.
/// The clusters group the comparisons that are not independent, such as those of one prompt or user;
/// without them, every comparison is its own cluster. The covariance is row-major, over `elements`.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the method is one of these two, the input or an option is invalid,
/// the scores do not exist, or the comparisons come from fewer than two clusters.
#[wasm_bindgen(js_name = "covariance")]
pub fn covariance_wasm(
    method: &MethodJs,
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "CovarianceOptions")] options: &JsValue,
) -> Result<Covariance, Error> {
    let method = &method.0;
    let mut options = Options::new(options)?;
    let clusters = options.indices("clusters")?;
    let input = Input::read(method, xs, ys, winners, total, options)?;
    let clustered = clusters.is_some();
    let groups = groups(clusters, input.xs.len())?;
    let result = covariance(method, &input.comparisons(), &groups)?;
    let ranking = Ranking::from_fit(method, &result.fit);

    warn_about(few_warnings(
        method,
        &input.comparisons(),
        &groups,
        clustered,
    )?);

    let constant = ranking.elements.iter().zip(result.cov.diag());
    let constant: Vec<usize> = constant
        .filter(|&(_, &variance)| variance == 0.0)
        .map(|(&element, _)| element)
        .collect();
    warn_if_constant(constant);

    Ok(Covariance {
        scores: result.scores.to_vec(),
        elements: ranking.elements,
        absent: ranking.absent,
        iterations: ranking.iterations,
        v: ranking.v,
        cov: result.cov.iter().copied().collect(),
        n_clusters: result.n_clusters,
    })
}

/// Turns the findings into an array of plain objects.
fn findings_of(findings: Vec<lint::Finding>) -> Array {
    findings
        .into_iter()
        .map(|finding| {
            let problem = Object::new();
            set(&problem, "name", &finding.problem.name().into());
            set(&problem, "message", &finding.problem.to_string().into());

            match &finding.problem {
                lint::Problem::Error(error) => set_error_details(&problem, error),
                lint::Problem::Warning(warning) => set_warning_details(&problem, warning),
            }

            let object = Object::new();
            let affects = finding.affects.into_iter().map(camel_case);
            set(&object, "problem", &problem);
            set(
                &object,
                "affects",
                &affects.map(JsValue::from).collect::<Array>(),
            );
            object
        })
        .collect()
}

/// The JavaScript name of a Python function.
fn camel_case(name: &str) -> String {
    let mut words = name.split('_');
    let first = words.next().unwrap_or_default().to_owned();

    words.fold(first, |name, word| {
        let (initial, rest) = word.split_at(1);
        name + &initial.to_uppercase() + rest
    })
}

/// Finds why comparisons may not support a ranking, before fitting any method, as `evalica.lint.comparisons` in Python.
///
/// No findings do not mean that the data are good: no check can see that comparisons are related without `clusters`.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is malformed.
#[wasm_bindgen(js_namespace = lint, js_name = "comparisons", unchecked_return_type = "Finding[]")]
pub fn lint_comparisons_wasm(
    xs: &Numbers,
    ys: &Numbers,
    winners: &Numbers,
    total: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "LintComparisonsOptions")] options: &JsValue,
) -> Result<Array, Error> {
    let mut options = Options::new(options)?;
    let clusters = options.indices("clusters")?;
    let weights = options.numbers("weights")?;
    options.finish()?;

    let xs = indices("xs", &xs.read("xs")?)?;
    let ys = indices("ys", &ys.read("ys")?)?;
    let winners = winners_of(&winners.read("winners")?)?;
    let comparisons = Comparisons {
        weights: weights.as_ref().map(ArrayView1::from),
        ..Comparisons::new(&xs, &ys, &winners, total)
    };
    lint::comparisons(&comparisons, clusters.as_deref()).map(findings_of)
}

/// Finds why scores on the items of a benchmark may not support a leaderboard, as `evalica.lint.scores` in Python.
///
/// No findings do not mean that the data are good: no check can see that the items are related without `clusters`.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is malformed.
#[wasm_bindgen(js_namespace = lint, js_name = "scores", unchecked_return_type = "Finding[]")]
pub fn lint_scores_wasm(
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number | null>")] scores: &Numbers,
    #[wasm_bindgen(js_name = "models")] n_models: usize,
    #[wasm_bindgen(js_name = "items")] n_items: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "LintScoresOptions")] options: &JsValue,
) -> Result<Array, Error> {
    let mut options = Options::new(options)?;
    let input = ItemInput::read(scores, n_models, n_items, &mut options)?;
    options.finish()?;

    lint::scores(&input.scores()).map(findings_of)
}

/// Finds why ratings may not support an interval of Krippendorff's alpha, as `evalica.lint.ratings` in Python.
///
/// No findings do not mean that the data are good: no check can see that units are related without `clusters`.
///
/// # Errors
///
/// Throws an `Error` named after the Python exception when the input is malformed.
#[wasm_bindgen(js_namespace = lint, js_name = "ratings", unchecked_return_type = "Finding[]")]
pub fn lint_ratings_wasm(
    codes: &Numbers,
    #[wasm_bindgen(js_name = "values")] unique_values: &Numbers,
    #[wasm_bindgen(js_name = "units")] n_units: usize,
    #[wasm_bindgen(js_name = "raters")] n_raters: usize,
    #[wasm_bindgen(unchecked_optional_param_type = "LintRatingsOptions")] options: &JsValue,
) -> Result<Array, JsValue> {
    let unique_values = unique_values.read("values")?;
    let mut options = Options::new(options)?;
    let distance = distance_of(&mut options, &unique_values)?;
    let clusters = options.indices("clusters")?;
    options.finish()?;

    let codes = codes_of(&codes.read("codes")?, n_units, n_raters)?;
    let findings = lint::ratings(
        &codes.view(),
        &unique_values,
        &distance,
        clusters.as_deref(),
    )?;
    Ok(findings_of(findings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use wasm_bindgen_test::*;

    const NONE: JsValue = JsValue::UNDEFINED;
    const XS: [f64; 3] = [0.0, 1.0, 2.0];
    const YS: [f64; 3] = [1.0, 2.0, 0.0];
    const CYCLE: [f64; 3] = [1.0, 1.0, 1.0];

    const CODES: [f64; 44] = [
        0.0, 0.0, -1.0, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0,
        1.0, 1.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
        -1.0, 4.0, 4.0, 4.0, -1.0, -1.0, 0.0, 0.0,
    ];
    const VALUES: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];

    macro_rules! options {
        ($($name:ident: $value:expr),*) => {{
            let options = Object::new();
            $(js_sys::Reflect::set(&options, &stringify!($name).into(), &JsValue::from($value)).unwrap();)*
            JsValue::from(options)
        }};
    }

    fn js(values: &[f64]) -> Numbers {
        Float64Array::from(values).unchecked_into()
    }

    fn list(values: &[Option<f64>]) -> Numbers {
        values
            .iter()
            .map(|value| value.map_or(JsValue::NULL, JsValue::from))
            .collect::<Array>()
            .unchecked_into()
    }

    fn value(message: &str) -> Error {
        Error::Value(message.to_owned())
    }

    /// Whether the thrown value is the error, for the functions that also throw what a distance function does.
    impl PartialEq<Error> for JsValue {
        fn eq(&self, error: &Error) -> bool {
            get(self, "name") == error.name()
                && get(self, "message").as_string() == Some(error.to_string())
        }
    }

    fn get(object: &JsValue, name: &str) -> JsValue {
        js_sys::Reflect::get(object, &name.into()).unwrap()
    }

    #[wasm_bindgen_test]
    fn test_counting() {
        let result = counting_wasm(&js(&XS), &js(&YS), &js(&CYCLE), 3, &NONE).unwrap();
        assert_eq!(result.scores, vec![1.0, 1.0, 1.0]);
        assert_eq!(result.elements, vec![0, 1, 2]);
        assert_eq!(result.absent, Vec::<usize>::new());
    }

    #[wasm_bindgen_test]
    fn test_matrices() {
        let run = |weights: JsValue| {
            let winners = js(&[1.0, 2.0, 0.0]);
            matrices_wasm(
                &js(&[0.0, 0.0, 0.0]),
                &js(&[1.0, 1.0, 1.0]),
                &winners,
                2,
                &weights,
            )
        };
        let expected = |win_matrix: [f64; 4], tie_matrix: [f64; 4]| {
            Ok(Matrices {
                win_matrix: win_matrix.to_vec(),
                tie_matrix: tie_matrix.to_vec(),
            })
        };

        assert_eq!(
            run(NONE),
            expected([0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0])
        );
        assert_eq!(
            run(options! { weights: vec![3.0, 2.0, 4.0] }),
            expected([0.0, 3.0, 2.0, 0.0], [0.0, 4.0, 4.0, 0.0])
        );
        assert_eq!(
            run(options! { weights: vec![1.0] }),
            Err(Error::LengthMismatch)
        );
        assert_eq!(
            run(options! { weights: vec![1.0, -1.0, 1.0] }),
            Err(Error::InvalidWeight)
        );
        assert_eq!(
            run(options! { winWeight: 1.0 }),
            Err(value("unknown option \"winWeight\""))
        );
        assert_eq!(
            matrices_wasm(&js(&[0.0]), &js(&[2.0]), &js(&[1.0]), 2, &NONE),
            Err(Error::IndexOutOfRange)
        );
    }

    #[wasm_bindgen_test]
    fn test_pairwise_scores() {
        assert_eq!(
            pairwise_scores_wasm(&js(&[3.0, 1.0])),
            Ok(vec![0.5, 0.75, 0.25, 0.5])
        );

        for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                pairwise_scores_wasm(&js(&[1.0, wrong])),
                Err(value("scores must be finite and positive"))
            );
        }
    }

    #[wasm_bindgen_test]
    fn test_indexing() {
        let labels = |names: &[&str]| -> Vec<JsValue> { names.iter().map(|&s| s.into()).collect() };
        let (xs, ys) = (labels(&["b", "a", "b"]), labels(&["a", "c", "b"]));
        let json = |index: Option<&[&str]>| {
            indexing_wasm(xs.clone(), ys.clone(), index.map(labels))
                .map(|result| String::from(js_sys::JSON::stringify(&result).unwrap()))
        };

        assert_eq!(
            json(None),
            Ok(r#"{"xs":[0,1,0],"ys":[1,2,0],"index":["b","a","c"]}"#.to_owned())
        );
        assert_eq!(
            json(Some(&["a", "b", "c", "d"])),
            Ok(r#"{"xs":[1,0,1],"ys":[0,2,1],"index":["a","b","c","d"]}"#.to_owned())
        );
        assert_eq!(
            json(Some(&["a", "b", "a"])),
            Err(value(r#"index must have unique labels; repeated: ["a"]"#))
        );
        assert_eq!(json(Some(&["a", "b"])), Err(value(r#"index has no "c""#)));

        for missing in [JsValue::UNDEFINED, JsValue::NULL, f64::NAN.into()] {
            assert_eq!(
                indexing_wasm(vec![missing], vec![1.into()], None),
                Err(value(
                    "elements must not be missing; leave out the comparisons without both elements"
                ))
            );
        }
    }

    #[wasm_bindgen_test]
    fn test_options() {
        let run = |options| bradley_terry_wasm(&js(&XS), &js(&YS), &js(&CYCLE), 3, &options);
        let default = run(NONE).unwrap();
        assert_eq!(default.scores.len(), 3);
        assert!(default.iterations.is_some());

        for options in [
            JsValue::NULL,
            options! {},
            options! { smoothing: JsValue::UNDEFINED, weights: JsValue::NULL },
            options! {
                weights: vec![1.0; 3], winWeight: 1.0, tieWeight: 0.5, tolerance: 1e-6, limit: 100, smoothing: 0.0
            },
            options! { weights: Array::of3(&1.into(), &1.into(), &1.into()) },
        ] {
            assert_eq!(run(options).unwrap(), default);
        }

        for (options, message) in [
            (options! { smooting: 1.0 }, "unknown option \"smooting\""),
            (JsValue::from(1.0), "options must be an object"),
            (options! { smoothing: "1" }, "smoothing must be a number"),
            (
                options! { limit: 1.5 },
                "limit must be a whole number from 0",
            ),
            (
                options! { limit: -1 },
                "limit must be a whole number from 0",
            ),
            (
                options! { weights: 1.0 },
                "weights must be an array of numbers",
            ),
        ] {
            assert_eq!(run(options).unwrap_err(), value(message));
        }

        let unknown = MethodJs::bradley_terry(&options! { winWeight: 1.0 });
        assert_eq!(unknown.unwrap_err(), value("unknown option \"winWeight\""));
    }

    #[wasm_bindgen_test]
    fn test_random_state() {
        let run = |options| alpha_bootstrap_wasm(&js(&CODES), &js(&VALUES), 11, 4, &options);
        let seeded = run(options! { nResamples: 20, randomState: 42 }).unwrap();
        let big = options! { nResamples: 20, randomState: 42_u64 };
        assert_eq!(seeded, run(big).unwrap());
        assert_ne!(
            seeded,
            run(options! { nResamples: 20, randomState: u64::MAX }).unwrap()
        );

        for seed in [
            JsValue::from(-1),
            JsValue::from(0.5),
            JsValue::from(-1_i64),
            JsValue::from("42"),
        ] {
            assert_eq!(
                run(options! { randomState: seed }).unwrap_err(),
                value("randomState must be a whole number from 0")
            );
        }
    }

    #[wasm_bindgen_test]
    fn test_arrays() {
        let read = |values: JsValue| values.unchecked_into::<Numbers>().read("weights");
        let array = |values: &[JsValue]| JsValue::from(values.iter().collect::<Array>());

        for values in [
            js(&[1.0, 0.0, 1.0]).into(),
            array(&[1.into(), 0.into(), 1.into()]),
            array(&[true.into(), false.into(), true.into()]),
        ] {
            assert_eq!(read(values), Ok(vec![1.0, 0.0, 1.0]));
        }

        for missing in [JsValue::NULL, JsValue::UNDEFINED, f64::NAN.into()] {
            let values = read(array(&[1.into(), missing])).unwrap();
            assert_eq!(values[0], 1.0);
            assert!(values[1].is_nan());
        }

        for (values, message) in [
            (1.into(), "weights must be an array of numbers"),
            (JsValue::NULL, "weights must be an array of numbers"),
            (array(&["".into()]), "weights must hold numbers, not \"\""),
            (
                array(&[1.into(), "A".into()]),
                "weights must hold numbers, not \"A\"",
            ),
        ] {
            assert_eq!(read(values), Err(value(message)));
        }
    }

    #[wasm_bindgen_test]
    fn test_missing_values() {
        let (first, missing) = (js(&[0.0]), list(&[None]));
        let count = |xs, ys, winners| counting_wasm(xs, ys, winners, 2, &NONE).unwrap_err();

        assert_eq!(
            count(&missing, &first, &first),
            value("xs must be whole numbers, not NaN")
        );
        assert_eq!(
            count(&first, &missing, &first),
            value("ys must be whole numbers, not NaN")
        );
        assert_eq!(
            count(&first, &first, &missing),
            Error::UnknownWinner("NaN".to_owned())
        );

        let labels: Numbers = Array::of1(&"gpt".into()).unchecked_into();
        assert_eq!(
            count(&labels, &first, &first),
            value("xs must hold numbers, not \"gpt\"; number the elements with indexing")
        );

        for options in [
            options! { weights: list(&[None]) },
            options! { weights: vec![f64::NAN] },
        ] {
            counting_wasm(&first, &js(&[1.0]), &js(&[1.0]), 2, &options).unwrap_err();
        }
    }

    #[wasm_bindgen_test]
    fn test_newman_weights() {
        let both = [1.0, 0.0, 1.0];
        let default = newman_wasm(&js(&XS), &js(&YS), &js(&both), 3, &NONE).unwrap();
        let options = options! {
            vInit: 0.5, weights: vec![1.0; 3], winWeight: 1.0, tieWeight: 1.0, tolerance: 1e-6, limit: 100
        };
        assert_eq!(
            default,
            newman_wasm(&js(&XS), &js(&YS), &js(&both), 3, &options).unwrap()
        );
        assert!(default.v.is_some());

        let unweighted = newman_wasm(
            &js(&XS),
            &js(&YS),
            &js(&[0.0; 3]),
            3,
            &options! { tieWeight: 0.0 },
        )
        .unwrap();
        assert_eq!(unweighted.absent, vec![0, 1, 2]);
    }

    #[wasm_bindgen_test]
    fn test_elo() {
        let result = elo_wasm(
            &js(&[0.0, 2.0]),
            &js(&[1.0, 2.0]),
            &js(&[1.0, 1.0]),
            4,
            &NONE,
        )
        .unwrap();
        assert_eq!(result.elements, vec![0, 1]);
        assert_eq!(result.absent, vec![2, 3]);
        assert!(result.scores[0] > result.scores[1]);
    }

    #[wasm_bindgen_test]
    fn test_absent() {
        let result = counting_wasm(
            &js(&[0.0, 2.0]),
            &js(&[1.0, 2.0]),
            &js(&[1.0, 1.0]),
            3,
            &NONE,
        )
        .unwrap();
        assert_eq!(result.scores, vec![1.0, 0.0]);
        assert_eq!(result.elements, vec![0, 1]);
        assert_eq!(result.absent, vec![2]);
    }

    #[wasm_bindgen_test]
    fn test_alpha() {
        let codes = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
        let result = alpha_wasm(&js(&codes), &js(&VALUES[..3]), 3, 2, &NONE).unwrap();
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
        let scores = [3.0, 2.0, 0.0];
        let result = rank_intervals_wasm(&js(&scores), &js(&draws), &NONE).unwrap();

        assert_eq!(result.rank_low, vec![1, 2, 3]);
        assert_eq!(result.rank_high, vec![1, 2, 3]);
        assert_eq!(result.missing, vec![0.0, 0.0, 0.25]);
        assert_eq!(result.better, vec![0, 1, 1, 0, 0, 1, 0, 0, 0]);
        assert!(result.low[0] <= 3.0 && 3.0 <= result.high[0]);

        let options = options! { confidenceLevel: 0.9, simultaneous: false };
        let alone = rank_intervals_wasm(&js(&scores), &js(&draws), &options).unwrap();
        assert_eq!(alone.rank_low, vec![1, 2, 3]);
    }

    #[wasm_bindgen_test]
    fn test_rank_intervals_from_covariance() {
        let cov = [
            0.04, 0.01, 0.0, 0.0, 0.0, 0.01, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.04, 0.02, 0.0, 0.0, 0.0, 0.02, 0.04,
        ];
        let scores = [3.0, 2.9, 1.0, 0.0, -0.2];
        let run = |options| {
            rank_intervals_from_covariance_wasm(&js(&scores), &js(&cov), &options).unwrap()
        };

        let result = run(NONE);
        assert_eq!(result.rank_low, vec![1, 1, 3, 4, 4]);
        assert_eq!(result.rank_high, vec![2, 2, 3, 5, 5]);
        assert_eq!(result.missing, vec![0.0; 5]);
        assert_abs_diff_eq!(result.low[0], 2.608_007_203_091_989, epsilon = 1e-12);

        let alone = run(options! { confidenceLevel: 0.9, simultaneous: false });
        assert_eq!(alone.rank_low[2], 3);

        let single = run(options! { nClusters: 1 });
        assert_eq!(single.rank_low, vec![1; 5]);
        assert_eq!(single.high, vec![f64::INFINITY; 5]);

        // evalica.rank_intervals(..., n_clusters=4)
        let few = run(options! { nClusters: 4 });
        assert_eq!(few, run(options! { nClusters: vec![4.0; 5] }));
        assert_eq!(few.rank_low, vec![1, 1, 2, 3, 3]);
        assert_abs_diff_eq!(few.low[0], 2.363_510_738_943_258_4, epsilon = 1e-12);
    }

    #[wasm_bindgen_test]
    fn test_rank_intervals_of_results() {
        let xs = [0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 2.0, 1.0].repeat(10);
        let ys = [1.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0].repeat(10);
        let winners = [1.0, 2.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0].repeat(10);
        let seed = options! { randomState: 0 };
        let logarithms = |values: &[f64]| values.iter().map(|value| value.ln()).collect::<Vec<_>>();
        let bootstrap = |method: &MethodJs| {
            bootstrap_wasm(method, &js(&xs), &js(&ys), &js(&winners), 3, &seed).unwrap()
        };

        for method in [
            MethodJs::bradley_terry(&NONE).unwrap(),
            MethodJs::newman(&NONE).unwrap(),
        ] {
            let result = bootstrap(&method);
            let clusters = options! { nClusters: numbers(&result.n_clusters) };
            assert_eq!(
                result.rank_intervals(&NONE).unwrap(),
                rank_intervals_wasm(
                    &js(&logarithms(&result.scores)),
                    &js(&logarithms(&result.distribution)),
                    &clusters
                )
                .unwrap()
            );

            let fit =
                covariance_wasm(&method, &js(&xs), &js(&ys), &js(&winners), 3, &NONE).unwrap();
            assert_eq!(fit.n_clusters, result.n_clusters);
            assert_eq!(
                fit.rank_intervals(&NONE).unwrap(),
                rank_intervals_from_covariance_wasm(&js(&fit.scores), &js(&fit.cov), &clusters)
                    .unwrap()
            );
        }

        let result = bootstrap(&MethodJs::counting());
        let options = options! { confidenceLevel: 0.9, simultaneous: false };
        let clustered = options! { confidenceLevel: 0.9, simultaneous: false, nClusters: numbers(&result.n_clusters) };
        assert_eq!(
            result.rank_intervals(&options).unwrap(),
            rank_intervals_wasm(&js(&result.scores), &js(&result.distribution), &clustered)
                .unwrap()
        );
        assert_eq!(
            result.rank_intervals(&clustered).unwrap_err(),
            value("unknown option \"nClusters\"")
        );
    }

    #[wasm_bindgen_test]
    fn test_covariance() {
        let xs = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let ys = [1.0, 2.0, 0.0, 1.0, 2.0, 0.0];
        let winners = [1.0, 1.0, 1.0, 2.0, 0.0, 1.0];
        let covariance = |method: Result<MethodJs, Error>| {
            let options = options! { clusters: vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0] };
            covariance_wasm(
                &method.unwrap(),
                &js(&xs),
                &js(&ys),
                &js(&winners),
                4,
                &options,
            )
            .unwrap()
        };

        let result = covariance(MethodJs::bradley_terry(
            &options! { tolerance: 1e-12, limit: 1000 },
        ));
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
        let smoothed = covariance(MethodJs::bradley_terry(
            &options! { tolerance: 1e-12, limit: 1000, smoothing: 1.0 },
        ));
        assert_abs_diff_eq!(smoothed.cov[0], 0.349_353_941_337_432_5, epsilon = 1e-9);
        assert_abs_diff_eq!(smoothed.cov[4], 0.053_415_899_066_113_624, epsilon = 1e-9);

        // evalica.covariance(evalica.newman, ..., clusters=[0, 0, 1, 1, 2, 2], tolerance=1e-12, limit=1000), naive
        let newman = covariance(MethodJs::newman(
            &options! { tolerance: 1e-12, limit: 1000 },
        ));
        assert_abs_diff_eq!(newman.scores.iter().sum::<f64>(), 0.0, epsilon = 1e-9);
        assert_abs_diff_eq!(newman.v.unwrap(), 0.230_234_391_143_614_88, epsilon = 1e-9);
        assert_abs_diff_eq!(newman.cov[0], 2.089_613_983_135_093_3, epsilon = 1e-9);
        assert_abs_diff_eq!(newman.cov[4], 0.323_261_315_832_788_7, epsilon = 1e-9);

        // evalica.covariance(..., clusters=[0, 0, 1, 1, 2, 2]) of the other methods, naive
        let exact = options! { tolerance: 1e-12, limit: 1000 };
        let others = [
            (Ok(MethodJs::counting()), [1.0, 1.0, 0.25]),
            (
                MethodJs::eigen(&exact),
                [
                    0.380_638_556_666_159_4,
                    0.078_355_729_516_301_58,
                    0.001_773_896_143_391_622,
                ],
            ),
            (
                MethodJs::pagerank(&exact),
                [
                    0.277_507_676_560_962_76,
                    0.013_993_593_518_672_293,
                    0.000_895_694_311_458_618_2,
                ],
            ),
        ];

        for (method, expected) in others {
            let result = covariance(method);

            for (actual, expected) in [result.scores[0], result.cov[0], result.cov[4]]
                .into_iter()
                .zip(expected)
            {
                assert_abs_diff_eq!(actual, expected, epsilon = 1e-9);
            }
        }
    }

    #[wasm_bindgen_test]
    fn test_bootstrap() {
        let xs = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let ys = [1.0, 2.0, 0.0, 1.0, 2.0, 3.0];
        let winners = [1.0, 1.0, 1.0, 1.0, 2.0, 0.0];
        let smoothed = MethodJs::bradley_terry(&options! { smoothing: 1.0 }).unwrap();
        let run = |method: &MethodJs, options| {
            bootstrap_wasm(method, &js(&xs), &js(&ys), &js(&winners), 5, &options).unwrap()
        };
        let result = run(&smoothed, options! { nResamples: 50, randomState: 0 });

        assert_eq!(result.elements, vec![0, 1, 2, 3]);
        assert_eq!(result.absent, vec![4]);
        assert_eq!(result.distribution.len(), 50 * 4);
        assert!(result.missing[3] > 0.0);

        for i in 0..4 {
            assert!(result.low[i] <= result.high[i]);
            assert!(result.stderr[i] > 0.0);
        }

        let again = run(&smoothed, options! { nResamples: 50, randomState: 0 });
        assert_eq!(again.low, result.low);
        assert!(
            again
                .distribution
                .iter()
                .zip(&result.distribution)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        let basic = run(
            &smoothed,
            options! { nResamples: 50, randomState: 0, bootstrapMethod: "basic" },
        );
        assert_abs_diff_eq!(
            basic.low[0] + result.high[0],
            result.scores[0] + result.scores[0],
            epsilon = 1e-12
        );

        let clustered = run(
            &MethodJs::counting(),
            options! { nResamples: 20, randomState: 0, clusters: vec![7.0, 7.0, 9.0, 9.0, 7.0, 9.0] },
        );
        let rows: Vec<&[f64]> = clustered.distribution.chunks(4).collect();
        assert!(rows.iter().all(|row| row[0] >= 1.0));
    }

    #[wasm_bindgen_test]
    fn test_bootstrap_newman_tie_weight() {
        let xs = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let ys = [1.0, 2.0, 0.0, 2.0, 0.0, 1.0];
        let winners = [1.0, 1.0, 1.0, 0.0, 0.0, 2.0];
        let method = MethodJs::newman(&NONE).unwrap();
        let result = bootstrap_wasm(
            &method,
            &js(&xs),
            &js(&ys),
            &js(&winners),
            3,
            &options! { nResamples: 20, randomState: 0 },
        )
        .unwrap();
        let expected = newman_wasm(&js(&xs), &js(&ys), &js(&winners), 3, &NONE).unwrap();
        assert_eq!(result.scores, expected.scores);
    }

    #[wasm_bindgen_test]
    fn test_alpha_confidence_interval() {
        let run = |options| {
            alpha_confidence_interval_wasm(&js(&CODES), &js(&VALUES), 11, 4, &options).unwrap()
        };

        let result = run(NONE);
        assert_abs_diff_eq!(result.alpha, 0.7434211, epsilon = 1e-6);
        assert_abs_diff_eq!(result.stderr, 0.1419369, epsilon = 1e-6);
        assert_abs_diff_eq!(result.low, 0.2969889, epsilon = 1e-6);
        assert_abs_diff_eq!(result.high, 0.9339686, epsilon = 1e-6);

        let reversed: Vec<f64> = (0..11).rev().map(f64::from).collect();
        let clustered = run(options! { clusters: reversed });
        assert_abs_diff_eq!(clustered.stderr, result.stderr, epsilon = 1e-12);
        assert_abs_diff_eq!(clustered.low, result.low, epsilon = 1e-12);
    }

    #[wasm_bindgen_test]
    fn test_alpha_bootstrap() {
        let run = |options| alpha_bootstrap_wasm(&js(&CODES), &js(&VALUES), 11, 4, &options);
        let result = run(options! { nResamples: 1000, randomState: 12345 }).unwrap();

        assert_eq!(result.distribution.len(), 1000);
        assert_abs_diff_eq!(result.alpha, 0.7434211, epsilon = 1e-6);
        assert!(result.low <= result.alpha && result.alpha <= result.high);
        assert!(result.distribution.iter().all(|v| v.is_finite()));
        assert!(result.stderr > 0.0);

        let of = |clusters: Vec<i32>| {
            let clusters: Vec<f64> = clusters.into_iter().map(f64::from).collect();
            run(options! { clusters: clusters, nResamples: 1000, randomState: 12345 })
        };
        assert_eq!(of((0..11).rev().collect()).unwrap(), result);
        assert!(of(vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]).unwrap().stderr > 0.0);
        assert_eq!(of(vec![0; 10]).unwrap_err(), Error::LengthMismatch);
        assert_eq!(
            get(&of(vec![0; 11]).unwrap_err(), "message"),
            "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them"
        );
    }

    #[wasm_bindgen_test]
    fn test_comparison_checks() {
        let missing = counting_wasm(
            &js(&[0.0, f64::NAN]),
            &js(&[1.0, 1.0]),
            &js(&[1.0, 1.0]),
            2,
            &NONE,
        );
        assert_eq!(
            missing.unwrap_err(),
            value("xs must be whole numbers, not NaN")
        );

        let negative = counting_wasm(
            &js(&[0.0, 1.0]),
            &js(&[1.0, -1.0]),
            &js(&[1.0, 1.0]),
            2,
            &NONE,
        );
        assert_eq!(
            negative.unwrap_err(),
            value("ys must be indices from 0, not -1")
        );

        let outside = counting_wasm(
            &js(&[0.0, 2.0]),
            &js(&[1.0, 1.0]),
            &js(&[1.0, 1.0]),
            2,
            &NONE,
        );
        assert_eq!(outside.unwrap_err(), Error::IndexOutOfRange);

        let short = counting_wasm(&js(&[0.0]), &js(&[1.0, 1.0]), &js(&[1.0, 1.0]), 2, &NONE);
        assert_eq!(short.unwrap_err(), Error::LengthMismatch);

        for (code, shown) in [(3.0, "3"), (0.5, "0.5"), (257.0, "257"), (f64::NAN, "NaN")] {
            assert_eq!(
                counting_wasm(&js(&[0.0]), &js(&[1.0]), &js(&[code]), 2, &NONE).unwrap_err(),
                Error::UnknownWinner(shown.to_owned())
            );
        }
    }

    #[wasm_bindgen_test]
    fn test_undefined_scores() {
        let separated = bradley_terry_wasm(
            &js(&[0.0, 2.0]),
            &js(&[1.0, 2.0]),
            &js(&[1.0, 1.0]),
            3,
            &NONE,
        );
        assert_eq!(
            separated.unwrap_err(),
            Error::Separated {
                groups: vec![vec![0], vec![1]],
                hint: "set smoothing > 0"
            }
        );

        let (xs, ys) = (
            [0.0, 1.0, 2.0, 3.0, 0.0, 2.0],
            [1.0, 0.0, 3.0, 2.0, 2.0, 0.0],
        );
        let weak = options! { weights: vec![1.0, 1.0, 1.0, 1.0, 1e-6, 1e-6] };

        for method in [bradley_terry_wasm, newman_wasm] {
            assert_eq!(
                method(&js(&xs), &js(&ys), &js(&[1.0; 6]), 4, &weak).unwrap_err(),
                Error::WeaklyLinked {
                    groups: vec![vec![0, 1], vec![2, 3]]
                }
            );
        }

        let lopsided = options! { weights: vec![1e300, 1e-20] };
        assert_eq!(
            bradley_terry_wasm(
                &js(&[0.0, 1.0]),
                &js(&[1.0, 0.0]),
                &js(&[1.0, 1.0]),
                2,
                &lopsided
            )
            .unwrap_err(),
            Error::ScoreRange
        );

        let negative = options! { weights: vec![-1.0] };
        assert_eq!(
            pagerank_wasm(&js(&[0.0]), &js(&[1.0]), &js(&[1.0]), 2, &negative).unwrap_err(),
            Error::InvalidWeight
        );

        let (xs, ys, winners) = ([0.0, 1.0], [1.0, 0.0], [1.0, 2.0]);
        let huge = options! { weights: vec![1e308, 1e308], winWeight: 2.0 };
        assert_eq!(
            counting_wasm(&js(&xs), &js(&ys), &js(&winners), 2, &huge).unwrap_err(),
            Error::WeightOverflow
        );

        let huge = options! { weights: vec![1e308, 1e308] };
        assert_eq!(
            elo_wasm(&js(&xs), &js(&ys), &js(&winners), 2, &huge).unwrap_err(),
            Error::WeightOverflow
        );

        let tied = newman_wasm(
            &js(&[0.0, 1.0]),
            &js(&[1.0, 2.0]),
            &js(&[0.0, 0.0]),
            3,
            &NONE,
        );
        assert_eq!(tied.unwrap_err(), Error::UndefinedTieParameter);

        let one_sided = newman_wasm(
            &js(&[0.0, 0.0]),
            &js(&[1.0, 1.0]),
            &js(&[1.0, 0.0]),
            2,
            &NONE,
        );
        assert_eq!(one_sided.unwrap_err(), Error::UndefinedTieParameter);
    }

    #[wasm_bindgen_test]
    fn test_option_checks() {
        type Function = fn(&Numbers, &Numbers, &Numbers, usize, &JsValue) -> Result<Ranking, Error>;
        let cases: [(Function, JsValue, &str); 7] = [
            (
                bradley_terry_wasm,
                options! { tolerance: f64::NAN },
                "tolerance must be finite and positive",
            ),
            (
                bradley_terry_wasm,
                options! { smoothing: -1.0 },
                "smoothing must be finite and non-negative",
            ),
            (
                newman_wasm,
                options! { vInit: f64::INFINITY },
                "v_init must be finite and non-negative",
            ),
            (
                pagerank_wasm,
                options! { damping: 1.5 },
                "damping must be between 0 and 1",
            ),
            (
                eigen_wasm,
                options! { winWeight: -1.0 },
                "win_weight must be finite and non-negative",
            ),
            (
                elo_wasm,
                options! { base: 0.0 },
                "base must be finite and positive",
            ),
            (
                average_win_rate_wasm,
                options! { tieWeight: -1.0 },
                "tie_weight must be finite and non-negative",
            ),
        ];

        for (function, options, message) in cases {
            assert_eq!(
                function(&js(&XS), &js(&YS), &js(&CYCLE), 3, &options).unwrap_err(),
                value(message)
            );
        }
    }

    #[wasm_bindgen_test]
    fn test_percentile_test() {
        let draws: Vec<f64> = (0..40)
            .map(|draw| f64::from(draw) / 40.0)
            .flat_map(|level| [1.0 + (12.0 * level).exp(), level])
            .collect();
        let ranks = |draws: &[f64], options: &JsValue| {
            rank_intervals_wasm(&js(&[2.0, 0.0]), &js(draws), options).map(|result| result.better)
        };
        let percentile = options! { test: "percentile" };

        // evalica.rank_intervals(scores, draws=draws, test=...) in Python
        assert_eq!(ranks(&draws, &NONE), Ok(vec![0; 4]));
        assert_eq!(ranks(&draws, &percentile), Ok(vec![0, 1, 0, 0]));

        assert_eq!(
            ranks(&draws[2..], &percentile),
            Err(Error::InsufficientData(
                "the percentile test of 2 elements needs at least 40 draws, not 39".into()
            ))
        );
        assert_eq!(
            ranks(&draws, &options! { test: "z" }),
            Err(value("test must be 't' or 'percentile'"))
        );
        assert_eq!(
            rank_intervals_from_covariance_wasm(
                &js(&[1.0, 0.0]),
                &js(&[1.0, 0.0, 0.0, 1.0]),
                &percentile
            )
            .unwrap_err(),
            value("the percentile test needs draws")
        );
    }

    #[wasm_bindgen_test]
    fn test_n_clusters_checks() {
        let error = |options| {
            rank_intervals_from_covariance_wasm(
                &js(&[1.0, 0.0]),
                &js(&[1.0, 0.0, 0.0, 1.0]),
                &options,
            )
            .unwrap_err()
        };
        assert_eq!(
            error(options! { nClusters: 0 }),
            value("n_clusters must be whole numbers of at least 1")
        );
        assert_eq!(
            error(options! { nClusters: 2.5 }),
            value("nClusters must be whole numbers, not 2.5")
        );
        assert_eq!(
            error(options! { nClusters: vec![2.0; 3] }),
            value("n_clusters must be one number, or have 2 values, not (3,)")
        );
    }

    #[wasm_bindgen_test]
    fn test_uncertainty_checks() {
        let covariance_of = |method: &MethodJs, options| {
            covariance_wasm(
                method,
                &js(&[0.0, 1.0]),
                &js(&[1.0, 2.0]),
                &js(&[1.0, 1.0]),
                3,
                &options,
            )
            .unwrap_err()
        };
        let smoothed = MethodJs::bradley_terry(&options! { smoothing: 1.0 }).unwrap();
        assert_eq!(
            covariance_of(&smoothed, options! { clusters: vec![7.0, 7.0] }),
            Error::InsufficientData("the comparisons must come from at least two clusters".into())
        );
        assert_eq!(
            covariance_of(&smoothed, options! { clusters: vec![7.0] }),
            Error::LengthMismatch
        );
        let undamped = MethodJs::pagerank(&options! { damping: 1.0 }).unwrap();
        assert_eq!(
            covariance_wasm(
                &undamped,
                &js(&[0.0, 1.0, 2.0, 3.0]),
                &js(&[1.0, 0.0, 3.0, 2.0]),
                &js(&[1.0; 4]),
                4,
                &NONE,
            )
            .unwrap_err(),
            value(
                "the comparisons do not determine the scores of pagerank with this damping; use a smaller one"
            )
        );
        assert_eq!(
            covariance_of(&MethodJs::elo(&NONE).unwrap(), NONE),
            value("covariance does not take elo; use bootstrap")
        );
        assert_eq!(
            covariance_of(
                &MethodJs::counting(),
                options! { weights: vec![1e200, 1e200] }
            ),
            Error::WeightRange
        );

        let cov_error = |cov: &[f64], options| {
            rank_intervals_from_covariance_wasm(&js(&[1.0, 0.0]), &js(cov), &options).unwrap_err()
        };
        assert_eq!(
            cov_error(&[1.0, 0.0, 1.0], NONE),
            value("cov must be 2 x 2, not 3 values")
        );
        assert_eq!(
            cov_error(&[1.0, 0.5, 0.0, 1.0], NONE),
            value("cov must be symmetric")
        );
        assert_eq!(
            cov_error(&[1.0, 2.0, 2.0, 1.0], NONE),
            value("cov must be positive semi-definite")
        );
    }

    #[wasm_bindgen_test]
    fn test_bootstrap_checks() {
        let bootstrap_error = |options| {
            let (xs, ys, winners) = ([0.0, 1.0], [1.0, 0.0], [1.0, 2.0]);
            bootstrap_wasm(
                &MethodJs::counting(),
                &js(&xs),
                &js(&ys),
                &js(&winners),
                2,
                &options,
            )
            .unwrap_err()
        };
        assert_eq!(
            bootstrap_error(options! { clusters: vec![0.0, 0.0] }),
            Error::InsufficientData(
                "bootstrap needs at least two comparisons, or two clusters".into()
            )
        );
        assert_eq!(
            bootstrap_error(options! { clusters: vec![0.0] }),
            Error::LengthMismatch
        );
        assert_eq!(
            bootstrap_error(options! { nResamples: 1 }),
            value("n_resamples must be an integer of at least 2")
        );
        assert_eq!(
            bootstrap_error(options! { confidenceLevel: 1.0 }),
            value("confidence_level must be between 0 and 1")
        );
        assert_eq!(
            bootstrap_error(options! { bootstrapMethod: "BCa" }),
            value("BCa is available only in Python; use percentile or basic")
        );
        assert_eq!(
            bootstrap_error(options! { bootstrapMethod: "normal" }),
            value("bootstrap_method must be percentile, basic, or BCa, not \"normal\"")
        );

        let draws_error = |scores: &[f64], draws: &[f64], options| {
            rank_intervals_wasm(&js(scores), &js(draws), &options).unwrap_err()
        };
        let scores = [1.0, 0.0];
        assert_eq!(
            draws_error(&scores, &[1.0, 0.0, 1.0], NONE),
            value("draws must be resamples x 2 elements, not 3 values")
        );
        assert_eq!(
            draws_error(&scores, &[1.0, f64::NAN, 1.0, 0.0], NONE),
            value("every element needs at least two draws: [1]")
        );
        assert_eq!(
            draws_error(&scores, &[1.0, f64::INFINITY, 1.0, 0.0], NONE),
            value("draws must be finite or NaN for missing")
        );
        assert_eq!(
            draws_error(&[], &[], NONE),
            value("scores must not be empty")
        );
        assert_eq!(
            draws_error(
                &scores,
                &[1.0, 0.0, 1.0, 0.0],
                options! { confidenceLevel: 0.0 }
            ),
            value("confidence_level must be between 0 and 1")
        );
        assert_eq!(
            draws_error(&scores, &[1.0, 0.0, 1.0, 0.0], options! { simultaneous: 1 }),
            value("simultaneous must be true or false")
        );
    }

    #[wasm_bindgen_test]
    fn test_alpha_checks() {
        let unknown = alpha_wasm(
            &js(&[0.0, 0.0]),
            &js(&[1.0]),
            1,
            2,
            &options! { distance: "cosine" },
        );
        assert_eq!(
            unknown.unwrap_err(),
            Error::UnknownDistance("cosine".to_owned())
        );

        for values in [[0.0, 1e200], [0.0, 1e-200]] {
            let codes = [0.0, 1.0, 1.0, 1.0];
            let interval = alpha_wasm(
                &js(&codes),
                &js(&values),
                2,
                2,
                &options! { distance: "interval" },
            );
            assert_eq!(
                interval.unwrap_err(),
                value(
                    "The 'interval' distance requires ratings whose squared differences fit in floating-point numbers; \
                     rescale the ratings, which does not change alpha"
                )
            );
        }

        let constant = alpha_wasm(&js(&[0.0; 4]), &js(&[1.0]), 2, 2, &NONE);
        assert_eq!(constant.unwrap_err(), Error::NoVariation);

        let short = alpha_wasm(&js(&[0.0; 3]), &js(&[1.0]), 2, 2, &NONE);
        assert_eq!(short.unwrap_err(), Error::LengthMismatch);

        let missing = alpha_wasm(&js(&[0.0, f64::NAN]), &js(&[1.0]), 1, 2, &NONE);
        assert_eq!(
            missing.unwrap_err(),
            value("codes must be whole numbers, not NaN")
        );

        let interval = |options| {
            let codes = [0.0, 1.0, 1.0, 1.0];
            alpha_confidence_interval_wasm(&js(&codes), &js(&[1.0, 2.0]), 2, 2, &options)
                .unwrap_err()
        };
        assert_eq!(
            interval(options! { clusters: vec![0.0, 0.0] }),
            Error::InsufficientData(
                "alpha_confidence_interval needs at least two units with two or more ratings, or two clusters of them".into()
            )
        );
        assert_eq!(
            interval(options! { clusters: vec![0.0] }),
            Error::LengthMismatch
        );

        let unit = alpha_bootstrap_wasm(&js(&[0.0, 1.0, 0.0, -1.0]), &js(&[1.0, 2.0]), 2, 2, &NONE);
        assert_eq!(
            unit.unwrap_err(),
            Error::InsufficientData(
                "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them".into()
            )
        );

        let options = options! { confidenceLevel: 1.0 };
        let confidence = alpha_bootstrap_wasm(&js(&[0.0, 0.0]), &js(&[1.0]), 1, 2, &options);
        assert_eq!(
            confidence.unwrap_err(),
            value("confidence_level must be between 0 and 1")
        );
    }

    #[wasm_bindgen_test]
    fn test_custom_distance() {
        let func = |body: &str| Function::new_with_args("left, right", body);
        let (codes, values) = (js(&CODES), js(&VALUES));
        let clusters: Vec<f64> = (0..11).map(|unit| f64::from(unit / 2)).collect();

        let alpha = |distance: JsValue| {
            alpha_wasm(&codes, &values, 11, 4, &options! { distance: distance })
        };
        let interval = |distance: JsValue| {
            let options = options! { distance: distance, clusters: clusters.clone() };
            alpha_confidence_interval_wasm(&codes, &values, 11, 4, &options)
        };
        let bootstrap = |distance: JsValue| {
            let options = options! { distance: distance, nResamples: 20, randomState: 0 };
            alpha_bootstrap_wasm(&codes, &values, 11, 4, &options)
        };
        let lint = |distance: JsValue| {
            let options = options! { distance: distance, clusters: clusters.clone() };
            lint_ratings_wasm(&codes, &values, 11, 4, &options).map(|findings| findings.length())
        };

        let named = || JsValue::from("interval");
        let custom = || {
            JsValue::from(func(
                "return left === right ? NaN : (left - right) * (left - right)",
            ))
        };
        assert_eq!(alpha(custom()), alpha(named()));
        assert_eq!(interval(custom()), interval(named()));
        assert_eq!(bootstrap(custom()), bootstrap(named()));
        assert_eq!(lint(custom()), lint(named()));

        for wrong in [
            "return -1",
            "return NaN",
            "return Infinity",
            "return '1'",
            "",
            "return Promise.resolve(1)",
        ] {
            assert_eq!(
                alpha(func(wrong).into()).unwrap_err(),
                value("a custom distance must be finite and non-negative")
            );
        }

        assert_eq!(
            alpha(func("return 1e308").into()).unwrap_err(),
            value(
                "the distances overflow when summed; divide them all by the same number, which does not change alpha"
            )
        );
        assert_eq!(
            alpha(1.into()).unwrap_err(),
            value("distance must be a string or a function")
        );

        let throws = || JsValue::from(func("throw 'no distance'"));
        assert_eq!(alpha(throws()).unwrap_err(), "no distance");
        assert_eq!(interval(throws()).unwrap_err(), "no distance");
        assert_eq!(bootstrap(throws()).unwrap_err(), "no distance");
        assert_eq!(lint(throws()).unwrap_err(), "no distance");
    }

    #[wasm_bindgen_test]
    fn test_lint() {
        let list = |object: &JsValue, name: &str| {
            Array::from(&get(object, name))
                .join(" ")
                .as_string()
                .unwrap()
        };

        let options = options! { clusters: vec![0.0, 1.0, 2.0, 3.0], weights: vec![1.0; 4] };
        let (xs, ys) = ([0.0, 1.0, 2.0, 2.0], [1.0, 2.0, 2.0, 1.0]);
        let findings =
            lint_comparisons_wasm(&js(&xs), &js(&ys), &js(&[1.0; 4]), 3, &options).unwrap();
        let expected = [
            (
                "SeparationError",
                "bradleyTerry eigen newman",
                "groups",
                "0 1,2",
            ),
            (
                "SelfComparisonWarning",
                "averageWinRate bradleyTerry counting eigen elo newman pagerank",
                "elements",
                "",
            ),
            (
                "UnevenComparisonsWarning",
                "counting eigen pagerank",
                "elements",
                "0",
            ),
            (
                "SmallSampleWarning",
                "bootstrap covariance",
                "elements",
                "0 1 2",
            ),
            (
                "OneSidedPairsWarning",
                "bootstrap(averageWinRate)",
                "pairs",
                "0,1",
            ),
        ];
        assert_eq!(findings.length(), 5);
        assert_eq!(get(&get(&findings.get(2), "problem"), "most"), 1);

        for (finding, (name, affects, detail, value)) in findings.iter().zip(expected) {
            let problem = get(&finding, "problem");
            assert_eq!(get(&problem, "name"), name);
            assert_eq!(list(&finding, "affects"), affects);

            if value.is_empty() {
                assert!(get(&problem, detail).is_undefined());
            } else {
                assert_eq!(list(&problem, detail), value);
            }
        }

        let findings = lint_ratings_wasm(&js(&CODES), &js(&VALUES), 11, 4, &NONE).unwrap();
        let names: Vec<_> = findings
            .iter()
            .map(|finding| get(&get(&finding, "problem"), "name").as_string().unwrap())
            .collect();
        assert_eq!(names, ["SmallSampleWarning", "FewDisagreementsWarning"]);

        assert_eq!(
            lint_ratings_wasm(&js(&CODES), &js(&VALUES), 11, 4, &options! { cluster: 1 })
                .unwrap_err(),
            value("unknown option \"cluster\"")
        );
    }

    #[wasm_bindgen_test]
    fn test_judge_check() {
        // evalica.judge_check(judge, humans, scoring="neg_rmse", min_items=5) in Python
        let judge = js(&[0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut humans = [Some(0.0); 20];
        humans[0] = Some(1.0);
        humans[15..19].fill(None);
        let humans = list(&humans);
        let options = options! { scoring: "neg_rmse", minItems: 5 };
        let result = judge_check_wasm(&judge, &humans, 4, &options).unwrap();

        assert!(!result.passed);
        assert_eq!(result.winning_rate, 0.0);
        assert_abs_diff_eq!(result.advantage, 0.8, epsilon = 1e-12);
        assert_eq!(result.annotators, [0, 1, 2]);
        assert_eq!(result.items, [5, 5, 5]);
        assert_eq!(result.judge_advantage, [0.8, 0.8, 0.8]);
        assert_eq!(result.human_advantage, [0.8, 1.0, 1.0]);
        assert_abs_diff_eq!(result.p_value[0], 0.280_719_022_125_262_8, epsilon = 1e-12);
        assert_eq!(result.replaced, [0, 0, 0]);
        assert_eq!(result.skipped, [3]);

        let same = js(&[1.0; 90]);
        assert!(
            judge_check_wasm(&js(&[1.0; 30]), &same, 3, &NONE)
                .unwrap()
                .passed
        );
    }

    #[wasm_bindgen_test]
    fn test_judge_checks() {
        let error = |judge: &[f64], annotators, options| {
            judge_check_wasm(&js(judge), &js(&[1.0; 4]), annotators, &options).unwrap_err()
        };

        for (options, message) in [
            (
                options! { scoring: "f1" },
                "scoring must be 'accuracy' or 'neg_rmse'",
            ),
            (
                options! { epsilon: 1.0 },
                "epsilon must be at least 0 and below 1",
            ),
            (options! { q: 0.0 }, "q must be between 0 and 1"),
            (
                options! { minItems: 1 },
                "min_items must be an integer of at least 2",
            ),
            (options! { min: 1 }, "unknown option \"min\""),
        ] {
            assert_eq!(error(&[1.0; 2], 2, options), value(message));
        }

        assert_eq!(
            error(&[1.0, f64::INFINITY], 2, options! { scoring: "neg_rmse" }),
            value("neg_rmse needs labels between -1e150 and 1e150")
        );
        assert_eq!(error(&[1.0; 3], 2, NONE), Error::LengthMismatch);
        assert_eq!(error(&[1.0; 2], 2, NONE).name(), "InsufficientDataError");
    }

    #[wasm_bindgen_test]
    fn test_leaderboard() {
        let missing = [Some(1.0), Some(0.0), Some(1.0), Some(0.0), None, Some(0.0)];
        let result = leaderboard_wasm(&list(&missing), 2, 3, &NONE).unwrap();
        assert_eq!(result.scores, [2.0 / 3.0, 0.0]);
        assert_eq!(result.missing, [0.0, 1.0 - 2.0 / 3.0]);
        assert_eq!(
            (result.rank_low, result.rank_high),
            (vec![1, 1], vec![2, 2])
        );

        let missing = [1.0, 0.0, 1.0, 0.0, f64::NAN, 0.0];
        let same = leaderboard_wasm(&js(&missing), 2, 3, &NONE).unwrap();
        assert_eq!((same.low, same.high), (result.low, result.high));

        let full: Vec<f64> = (0..80)
            .map(|i| f64::from(u8::from(i < 40 || i % 8 == 0)))
            .collect();
        let clusters: Vec<f64> = (0..40).map(|item| f64::from(item / 4)).collect();
        let options =
            options! { clusters: js(&clusters), confidenceLevel: 0.9, simultaneous: false };
        let result = leaderboard_wasm(&js(&full), 2, 40, &options).unwrap();
        assert_eq!(
            (result.rank_low, result.rank_high),
            (vec![1, 2], vec![1, 2])
        );
        assert_eq!(result.better, [0, 1, 0, 0]);

        let halves = js(&[0.5; 80]);
        let ratio = leaderboard_wasm(&js(&full), 2, 40, &options! { denominators: halves });
        assert_eq!(ratio.unwrap().scores, [2.0, 0.25]);

        let human: Vec<Option<f64>> = (0..80).map(|i| (i % 40 < 20).then_some(full[i])).collect();
        let corrected = leaderboard_wasm(&js(&full), 2, 40, &options! { human: list(&human) });
        assert_eq!(corrected.unwrap().scores[0], 1.0);

        let error = |scores: &Numbers, models: usize, options: &JsValue| {
            leaderboard_wasm(scores, models, 3, options).unwrap_err()
        };
        assert_eq!(error(&js(&[1.0; 6]), 3, &NONE), Error::LengthMismatch);
        assert_eq!(
            error(&JsValue::from(1).unchecked_into(), 2, &NONE),
            value("scores must be an array of numbers")
        );
        assert_eq!(
            error(&Array::of1(&"A".into()).unchecked_into(), 1, &NONE),
            value(
                "scores must hold numbers, not \"A\"; map grades to numbers, such as 1 for correct and 0 for wrong"
            )
        );
        assert_eq!(
            error(&js(&[1.0; 3]), 1, &options! { human: 1 }),
            value("human must be an array of numbers")
        );
        assert_eq!(
            error(&js(&[1.0; 3]), 1, &options! { cluster: 1 }),
            value("unknown option \"cluster\"")
        );
        assert_eq!(
            error(&js(&[f64::NAN; 3]), 1, &NONE),
            Error::InsufficientData("scores need at least two items, or two clusters".into())
        );

        let findings = lint_scores_wasm(&js(&[0.5; 80]), 2, 40, &NONE).unwrap();
        let names: Vec<_> = findings
            .iter()
            .map(|finding| get(&get(&finding, "problem"), "name").as_string().unwrap())
            .collect();
        assert_eq!(names, ["SmallSampleWarning", "ZeroWidthWarning"]);
    }
}
