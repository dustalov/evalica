#![expect(
    clippy::needless_pass_by_value,
    reason = "PyO3 passes the converted arguments by value"
)]

use ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::import_exception;
use pyo3::prelude::*;

use crate::Winner;
use crate::alpha::{self, Distance};
use crate::bradley_terry::{bradley_terry, newman};
use crate::checks::check_elements;
use crate::clusters::count_linking_clusters;
use crate::counting::{average_win_rate, counting};
use crate::covariance::covariance;
use crate::elo::elo;
use crate::error::Error;
use crate::judge::{AnnotatorTest, JudgeOptions, judge_check};
use crate::leaderboard::{Ranks, rank_checked_covariance, rank_draws};
use crate::linalg::{eigen, pagerank};
use crate::method::{
    BASE, BradleyTerry, Comparisons, DAMPING, Eigen, Elo, INITIAL, K, LIMIT, Method, Newman,
    PageRank, SCALE, SMOOTHING, TOLERANCE, V_INIT, bootstrap,
};
use crate::scores::{ItemScores, leaderboard};
use crate::utils::{
    compared, matrices, pairwise_scores, separation, tie_parameter_exists, weakly_linked,
};

import_exception!(evalica, LengthMismatchError);
import_exception!(evalica, InsufficientDataError);
import_exception!(evalica, InsufficientRatingsError);
import_exception!(evalica, NoVariationError);
import_exception!(evalica, UnknownDistanceError);
import_exception!(evalica, UnknownWinnerError);
import_exception!(evalica, WeightError);
import_exception!(evalica, ScoreRangeError);
import_exception!(evalica, ScoresUndefinedError);
import_exception!(evalica, SeparationError);

/// Converts the indices to an array and checks that they are below `total`.
#[pyfunction(name = "indices")]
fn indices_pyo3<'py>(
    indices: &Bound<'py, PyAny>,
    total: usize,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let py = indices.py();
    let indices: Vec<usize> = indices.extract().map_err(|error: PyErr| {
        // A negative index fails to convert with `OverflowError`; it is out of range like any other.
        if error.is_instance_of::<PyOverflowError>(py) {
            Error::IndexOutOfRange.into()
        } else {
            error
        }
    })?;

    check_elements(&ArrayView1::from(&indices), total)?;

    Ok(indices.into_pyarray(py))
}

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        let message = error.to_string();

        match error {
            Error::LengthMismatch => LengthMismatchError::new_err(message),
            Error::IndexOutOfRange => PyIndexError::new_err(message),
            Error::UnknownWinner(_) => UnknownWinnerError::new_err(message),
            Error::UnknownDistance(distance) => UnknownDistanceError::new_err(distance),
            Error::InsufficientData(_) => InsufficientDataError::new_err(message),
            Error::InsufficientRatings => InsufficientRatingsError::new_err(()),
            Error::NoVariation => NoVariationError::new_err(()),
            Error::InvalidWeight | Error::WeightOverflow | Error::WeightRange => {
                WeightError::new_err(message)
            }
            Error::ScoreRange => ScoreRangeError::new_err(message),
            Error::WeaklyLinked { .. } | Error::UndefinedTieParameter => {
                ScoresUndefinedError::new_err(message)
            }
            Error::Separated { groups, hint } => SeparationError::new_err((groups, hint)),
            Error::Value(_) => PyValueError::new_err(message),
        }
    }
}

fn winners_view<'a>(winners: &'a PyArrayLike1<'_, u8>) -> PyResult<ArrayView1<'a, Winner>> {
    Ok(Winner::view_from(&winners.as_array())?)
}

/// Returns the matrices of wins and of ties.
#[pyfunction(name = "matrices")]
fn matrices_pyo3<'py>(
    py: Python<'py>,
    xs: PyArrayLike1<'py, usize>,
    ys: PyArrayLike1<'py, usize>,
    winners: PyArrayLike1<'py, u8>,
    weights: PyArrayLike1<'py, f64>,
    total: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let winners = winners_view(&winners)?;

    let (wins, ties) = matrices(
        &xs.as_array(),
        &ys.as_array(),
        &winners,
        &weights.as_array(),
        total,
    )?;

    Ok((wins.into_pyarray(py), ties.into_pyarray(py)))
}

/// Returns the weighted wins and ties of the elements that were compared, and which elements those are.
#[pyfunction(name = "compared")]
fn compared_pyo3<'py>(
    py: Python<'py>,
    xs: PyArrayLike1<'py, usize>,
    ys: PyArrayLike1<'py, usize>,
    winners: PyArrayLike1<'py, u8>,
    weights: PyArrayLike1<'py, f64>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<bool>>,
)> {
    let winners = winners_view(&winners)?;

    let result = compared(
        &xs.as_array(),
        &ys.as_array(),
        &winners,
        &weights.as_array(),
        total,
        win_weight,
        tie_weight,
    )?;

    Ok((
        result.wins.into_pyarray(py),
        result.ties.into_pyarray(py),
        result.present.into_pyarray(py),
    ))
}

/// Returns the groups of elements that never lose to the groups after them; the scores exist with one group.
#[pyfunction(name = "separation")]
fn separation_pyo3(matrix: PyArrayLike2<'_, f64>) -> Vec<Vec<usize>> {
    separation(&matrix.as_array())
}

/// Returns whether some cycle of results has more wins than ties, so the tie parameter of tied elements is finite.
#[pyfunction(name = "tie_parameter_exists")]
fn tie_parameter_exists_pyo3(
    win_matrix: PyArrayLike2<'_, f64>,
    tie_matrix: PyArrayLike2<'_, f64>,
) -> bool {
    tie_parameter_exists(&win_matrix.as_array(), &tie_matrix.as_array())
}

/// Returns the number of equal clusters worth as much as those that decide the difference of every two elements.
#[pyfunction(name = "linking_clusters")]
fn linking_clusters_pyo3<'py>(
    py: Python<'py>,
    xs: PyArrayLike1<'py, usize>,
    ys: PyArrayLike1<'py, usize>,
    clusters: PyArrayLike1<'py, usize>,
    total: usize,
    enough: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let comparisons: Vec<(usize, usize, usize)> = xs
        .as_array()
        .iter()
        .zip(ys.as_array())
        .zip(clusters.as_array())
        .map(|((&x, &y), &cluster)| (x, y, cluster))
        .collect();

    Ok(count_linking_clusters(&comparisons, total, enough)?.into_pyarray(py))
}

/// Returns the groups of elements that were hardly compared with each other; the scores can be found with one group.
#[pyfunction(name = "weakly_linked")]
fn weakly_linked_pyo3(matrix: PyArrayLike2<'_, f64>, smoothing: f64) -> Vec<Vec<usize>> {
    weakly_linked(&matrix.as_array(), smoothing)
}

/// Returns the probability that the row element beats the column element, for every pair of scores.
#[pyfunction(name = "pairwise_scores")]
fn pairwise_scores_pyo3<'py>(
    py: Python<'py>,
    scores: PyArrayLike1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(pairwise_scores(&scores.as_array())?.into_pyarray(py))
}

/// Returns the sum of the wins of every element.
#[pyfunction(name = "counting")]
fn counting_pyo3<'py>(
    py: Python<'py>,
    matrix: PyArrayLike2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(counting(&matrix.as_array())?.into_pyarray(py))
}

/// Returns the mean win rate of every element over its opponents.
#[pyfunction(name = "average_win_rate")]
fn average_win_rate_pyo3<'py>(
    py: Python<'py>,
    matrix: PyArrayLike2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(average_win_rate(&matrix.as_array())?.into_pyarray(py))
}

/// Returns the Bradley-Terry scores, the number of iterations, and whether they converged.
#[pyfunction(name = "bradley_terry")]
fn bradley_terry_pyo3<'py>(
    py: Python<'py>,
    matrix: PyArrayLike2<'py, f64>,
    smoothing: f64,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, bool)> {
    let (scores, stop) = bradley_terry(&matrix.as_array(), smoothing, tolerance, limit)?;

    Ok((scores.into_pyarray(py), stop.iterations, stop.converged))
}

/// Returns Newman's scores, the tie parameter, the number of iterations, and whether they converged.
#[pyfunction(name = "newman")]
fn newman_pyo3<'py>(
    py: Python<'py>,
    win_matrix: PyArrayLike2<'py, f64>,
    tie_matrix: PyArrayLike2<'py, f64>,
    v_init: f64,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, usize, bool)> {
    let (scores, v, stop) = newman(
        &win_matrix.as_array(),
        &tie_matrix.as_array(),
        v_init,
        tolerance,
        limit,
    )?;

    Ok((scores.into_pyarray(py), v, stop.iterations, stop.converged))
}

/// Returns the Elo ratings after all the comparisons in their order.
#[pyfunction(name = "elo")]
fn elo_pyo3<'py>(
    py: Python<'py>,
    xs: PyArrayLike1<'py, usize>,
    ys: PyArrayLike1<'py, usize>,
    winners: PyArrayLike1<'py, u8>,
    weights: PyArrayLike1<'py, f64>,
    total: usize,
    initial: f64,
    base: f64,
    scale: f64,
    k: f64,
    win_weight: f64,
    tie_weight: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let winners = winners_view(&winners)?;

    let scores = elo(
        &xs.as_array(),
        &ys.as_array(),
        &winners,
        &weights.as_array(),
        total,
        initial,
        base,
        scale,
        k,
        win_weight,
        tie_weight,
    )?;

    Ok(scores.into_pyarray(py))
}

/// Returns the eigenvector scores, the number of iterations, and whether they converged.
#[pyfunction(name = "eigen")]
fn eigen_pyo3<'py>(
    py: Python<'py>,
    matrix: PyArrayLike2<'py, f64>,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, bool)> {
    let (scores, stop) = eigen(&matrix.as_array(), tolerance, limit)?;

    Ok((scores.into_pyarray(py), stop.iterations, stop.converged))
}

/// Returns the `PageRank` scores, the number of iterations, and whether they converged.
#[pyfunction(name = "pagerank")]
fn pagerank_pyo3<'py>(
    py: Python<'py>,
    matrix: PyArrayLike2<'py, f64>,
    damping: f64,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, bool)> {
    let (scores, stop) = pagerank(&matrix.as_array(), damping, tolerance, limit)?;

    Ok((scores.into_pyarray(py), stop.iterations, stop.converged))
}

/// The name of a distance, or the matrix of the distances between the unique values.
#[derive(FromPyObject)]
enum DistanceLike<'py> {
    Name(String),
    Matrix(PyArrayLike2<'py, f64>),
}

impl TryFrom<DistanceLike<'_>> for Distance {
    type Error = Error;

    fn try_from(distance: DistanceLike) -> Result<Self, Error> {
        match distance {
            DistanceLike::Name(name) => name.parse(),
            DistanceLike::Matrix(matrix) => Ok(Self::CustomMatrix(matrix.as_array().to_owned())),
        }
    }
}

/// Returns Krippendorff's alpha with its observed and expected disagreement.
#[pyfunction(name = "alpha")]
fn alpha_pyo3<'py>(
    codes: PyArrayLike2<'py, i64>,
    unique_values: PyArrayLike1<'py, f64>,
    distance: DistanceLike<'py>,
) -> PyResult<(f64, f64, f64)> {
    Ok(alpha::alpha_from_factorized(
        &codes.as_array(),
        unique_values.as_slice()?,
        distance.try_into()?,
    )?)
}

/// Returns the effective number of clusters of the units.
#[pyfunction(name = "alpha_effective_clusters")]
fn alpha_effective_clusters_pyo3<'py>(
    codes: PyArrayLike2<'py, i64>,
    unique_values: PyArrayLike1<'py, f64>,
    distance: DistanceLike<'py>,
    clusters: PyArrayLike1<'py, usize>,
) -> PyResult<usize> {
    Ok(alpha::effective_clusters(
        &codes.as_array(),
        unique_values.as_slice()?,
        distance.try_into()?,
        clusters.as_slice()?,
    )?)
}

/// Returns alpha, its observed and expected disagreement, its standard error, its lower and upper bound,
/// and the effective number of clusters.
#[pyfunction(name = "alpha_confidence_interval")]
fn alpha_confidence_interval_pyo3<'py>(
    codes: PyArrayLike2<'py, i64>,
    unique_values: PyArrayLike1<'py, f64>,
    distance: DistanceLike<'py>,
    clusters: PyArrayLike1<'py, usize>,
    confidence_level: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64, usize)> {
    let result = alpha::alpha_confidence_interval_from_factorized(
        &codes.as_array(),
        unique_values.as_slice()?,
        distance.try_into()?,
        clusters.as_slice()?,
        confidence_level,
    )?;

    Ok((
        result.alpha,
        result.observed,
        result.expected,
        result.stderr,
        result.low,
        result.high,
        result.effective_clusters,
    ))
}

/// Returns alpha, its observed and expected disagreement, and the alpha of every resample.
#[pyfunction(name = "alpha_bootstrap")]
fn alpha_bootstrap_pyo3<'py>(
    py: Python<'py>,
    codes: PyArrayLike2<'py, i64>,
    unique_values: PyArrayLike1<'py, f64>,
    distance: DistanceLike<'py>,
    groups: PyArrayLike1<'py, usize>,
    counts: PyArrayLike2<'py, f64>,
) -> PyResult<(f64, f64, f64, Bound<'py, PyArray1<f64>>)> {
    let result = alpha::alpha_bootstrap_from_factorized(
        &codes.as_array(),
        unique_values.as_slice()?,
        distance.try_into()?,
        groups.as_slice()?,
        counts.as_array().rows(),
    )?;

    Ok((
        result.alpha,
        result.observed,
        result.expected,
        result.distribution.into_pyarray(py),
    ))
}

/// Which elements are clearly better than which, and how many are better and worse than each.
type RanksPy<'py> = (
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<usize>>,
);

fn ranks_py(py: Python<'_>, ranks: Ranks) -> RanksPy<'_> {
    (
        ranks.better.into_pyarray(py),
        ranks.n_better.into_pyarray(py),
        ranks.n_worse.into_pyarray(py),
    )
}

/// Returns the ranks, as which elements are clearly better than which and how many are better and worse
/// than each, and the lower and upper bounds.
#[pyfunction(name = "rank_covariance")]
#[pyo3(signature = (scores, cov, n_clusters, confidence_level, simultaneous))]
fn rank_covariance_pyo3<'py>(
    py: Python<'py>,
    scores: PyArrayLike1<'py, f64>,
    cov: PyArrayLike2<'py, f64>,
    n_clusters: Option<Vec<usize>>,
    confidence_level: f64,
    simultaneous: bool,
) -> PyResult<(
    RanksPy<'py>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let result = rank_checked_covariance(
        &scores.as_array(),
        &cov.as_array(),
        n_clusters.as_deref(),
        |_, _| false,
        confidence_level,
        simultaneous,
    )?;

    Ok((
        ranks_py(py, result.ranks),
        result.low.into_pyarray(py),
        result.high.into_pyarray(py),
    ))
}

/// Returns the scores of the models on the items, their ranks as `rank_covariance` does, and the lower and upper bounds.
#[pyfunction(name = "leaderboard")]
#[pyo3(signature = (scores, denominators, human, clusters, confidence_level, simultaneous))]
fn leaderboard_pyo3<'py>(
    py: Python<'py>,
    scores: PyArrayLike2<'py, f64>,
    denominators: Option<PyArrayLike2<'py, f64>>,
    human: Option<PyArrayLike2<'py, f64>>,
    clusters: PyArrayLike1<'py, usize>,
    confidence_level: f64,
    simultaneous: bool,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    RanksPy<'py>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let scores = ItemScores {
        scores: scores.as_array(),
        denominators: denominators.as_ref().map(|values| values.as_array()),
        human: human.as_ref().map(|values| values.as_array()),
        clusters: Some(clusters.as_array()),
    };
    let result = leaderboard(&scores, confidence_level, simultaneous)?;

    Ok((
        result.scores.into_pyarray(py),
        ranks_py(py, result.ranks),
        result.low.into_pyarray(py),
        result.high.into_pyarray(py),
    ))
}

/// Returns the items, the advantages of the judge and the human and the p-value of every tested annotator,
/// whether the judge replaces them, and the positions of the skipped annotators.
#[pyfunction(name = "judge_check")]
#[pyo3(signature = (judge, humans, scoring, epsilon, q, min_items))]
fn judge_check_pyo3<'py>(
    py: Python<'py>,
    judge: PyArrayLike1<'py, f64>,
    humans: PyArrayLike2<'py, f64>,
    scoring: &str,
    epsilon: f64,
    q: f64,
    min_items: usize,
) -> PyResult<(
    (
        Bound<'py, PyArray1<usize>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ),
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<usize>>,
)> {
    let options = JudgeOptions {
        scoring: scoring.parse()?,
        epsilon,
        q,
        min_items,
    };
    let result = judge_check(&judge.as_array(), &humans.as_array(), &options)?;
    let tests = &result.annotators;
    let column =
        |value: fn(&AnnotatorTest) -> f64| PyArray1::from_iter(py, tests.iter().map(value));

    Ok((
        (
            PyArray1::from_iter(py, tests.iter().map(|test| test.items)),
            column(|test| test.judge_advantage),
            column(|test| test.human_advantage),
            column(|test| test.p_value),
        ),
        PyArray1::from_iter(py, tests.iter().map(|test| test.replaced)),
        result.skipped.into_pyarray(py),
    ))
}

/// Returns the ranks as `rank_covariance` does, the lower and upper bounds, and the share of missing draws.
#[pyfunction(name = "rank_draws")]
#[pyo3(signature = (scores, draws, n_clusters, test, confidence_level, simultaneous))]
fn rank_draws_pyo3<'py>(
    py: Python<'py>,
    scores: PyArrayLike1<'py, f64>,
    draws: PyArrayLike2<'py, f64>,
    n_clusters: Option<Vec<usize>>,
    test: &str,
    confidence_level: f64,
    simultaneous: bool,
) -> PyResult<(
    RanksPy<'py>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let result = rank_draws(
        &scores.as_array(),
        &draws.as_array(),
        n_clusters.as_deref(),
        test.parse()?,
        confidence_level,
        simultaneous,
    )?;

    Ok((
        ranks_py(py, result.ranks),
        result.low.into_pyarray(py),
        result.high.into_pyarray(py),
        result.missing.into_pyarray(py),
    ))
}

/// Builds a method from its Python name; the options of other methods are ignored.
fn method_from(
    name: &str,
    tolerance: Option<f64>,
    limit: Option<usize>,
    smoothing: Option<f64>,
    v_init: Option<f64>,
    damping: Option<f64>,
    initial: Option<f64>,
    base: Option<f64>,
    scale: Option<f64>,
    k: Option<f64>,
) -> PyResult<Method> {
    let tolerance = tolerance.unwrap_or(TOLERANCE);
    let limit = limit.unwrap_or(LIMIT);

    Ok(match name {
        "counting" => Method::Counting,
        "average_win_rate" => Method::AverageWinRate,
        "bradley_terry" => Method::BradleyTerry(BradleyTerry {
            tolerance,
            limit,
            smoothing: smoothing.unwrap_or(SMOOTHING),
        }),
        "newman" => Method::Newman(Newman {
            v_init: v_init.unwrap_or(V_INIT),
            tolerance,
            limit,
        }),
        "eigen" => Method::Eigen(Eigen { tolerance, limit }),
        "pagerank" => Method::PageRank(PageRank {
            damping: damping.unwrap_or(DAMPING),
            tolerance,
            limit,
        }),
        "elo" => Method::Elo(Elo {
            initial: initial.unwrap_or(INITIAL),
            base: base.unwrap_or(BASE),
            scale: scale.unwrap_or(SCALE),
            k: k.unwrap_or(K),
        }),
        _ => return Err(PyValueError::new_err(format!("unknown method {name:?}"))),
    })
}

/// Returns the scores of every resample, and the iterations of the first fit that did not converge.
#[pyfunction(name = "bootstrap")]
#[pyo3(signature = (
    method, xs, ys, winners, weights, total, win_weight, tie_weight, groups, counts, *,
    tolerance=None, limit=None, smoothing=None, v_init=None, damping=None,
    initial=None, base=None, scale=None, k=None,
))]
fn bootstrap_pyo3<'py>(
    py: Python<'py>,
    method: &str,
    xs: PyArrayLike1<'py, usize>,
    ys: PyArrayLike1<'py, usize>,
    winners: PyArrayLike1<'py, u8>,
    weights: PyArrayLike1<'py, f64>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
    groups: PyArrayLike1<'py, usize>,
    counts: PyArrayLike2<'py, f64>,
    tolerance: Option<f64>,
    limit: Option<usize>,
    smoothing: Option<f64>,
    v_init: Option<f64>,
    damping: Option<f64>,
    initial: Option<f64>,
    base: Option<f64>,
    scale: Option<f64>,
    k: Option<f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<usize>)> {
    let method = method_from(
        method, tolerance, limit, smoothing, v_init, damping, initial, base, scale, k,
    )?;
    let comparisons = Comparisons {
        xs: xs.as_array(),
        ys: ys.as_array(),
        winners: winners_view(&winners)?,
        total,
        weights: Some(weights.as_array()),
        win_weight,
        tie_weight: Some(tie_weight),
    };
    let result = bootstrap(
        &method,
        &comparisons,
        groups.as_slice()?,
        counts.as_array().rows(),
    )?;

    Ok((
        result.draws.into_pyarray(py),
        result.unconverged.map(|convergence| convergence.iterations),
    ))
}

/// Returns the clustered covariance of the scores, or of their logarithms for Bradley-Terry and Newman.
#[pyfunction(name = "covariance")]
#[pyo3(signature = (
    method, xs, ys, winners, weights, total, win_weight, tie_weight, groups, *,
    tolerance=None, limit=None, smoothing=None, v_init=None, damping=None,
))]
fn covariance_pyo3<'py>(
    py: Python<'py>,
    method: &str,
    xs: PyArrayLike1<'py, usize>,
    ys: PyArrayLike1<'py, usize>,
    winners: PyArrayLike1<'py, u8>,
    weights: PyArrayLike1<'py, f64>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
    groups: PyArrayLike1<'py, usize>,
    tolerance: Option<f64>,
    limit: Option<usize>,
    smoothing: Option<f64>,
    v_init: Option<f64>,
    damping: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let method = method_from(
        method, tolerance, limit, smoothing, v_init, damping, None, None, None, None,
    )?;
    let comparisons = Comparisons {
        xs: xs.as_array(),
        ys: ys.as_array(),
        winners: winners_view(&winners)?,
        total,
        weights: Some(weights.as_array()),
        win_weight,
        tie_weight: Some(tie_weight),
    };
    let result = covariance(&method, &comparisons, groups.as_slice()?)?;

    Ok(result.cov.into_pyarray(py))
}

/// The Rust core of Evalica.
#[pymodule]
#[pyo3(name = "_brzo")]
mod brzo {
    #[pymodule_export]
    use super::{
        alpha_bootstrap_pyo3, alpha_confidence_interval_pyo3, alpha_effective_clusters_pyo3,
        alpha_pyo3, average_win_rate_pyo3, bootstrap_pyo3, bradley_terry_pyo3, compared_pyo3,
        counting_pyo3, covariance_pyo3, eigen_pyo3, elo_pyo3, indices_pyo3, judge_check_pyo3,
        leaderboard_pyo3, linking_clusters_pyo3, matrices_pyo3, newman_pyo3, pagerank_pyo3,
        pairwise_scores_pyo3, rank_covariance_pyo3, rank_draws_pyo3, separation_pyo3,
        tie_parameter_exists_pyo3, weakly_linked_pyo3,
    };

    /// The version of the Rust core.
    #[pymodule_export]
    #[expect(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");
}
