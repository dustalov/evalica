use ndarray::ArrayView1;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2, PyArrayMethods, PyReadonlyArray1,
};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::import_exception;
use pyo3::prelude::*;

use crate::Winner;
use crate::alpha;
use crate::bradley_terry::{bradley_terry, newman};
use crate::counting::{average_win_rate, counting};
use crate::covariance::covariance;
use crate::elo::elo;
use crate::error::Error;
use crate::leaderboard::{Ranks, next_pairs, rank_checked_covariance, rank_draws};
use crate::linalg::{eigen, pagerank};
use crate::method::{
    BASE, BradleyTerry, Comparisons, DAMPING, Eigen, Elo, INITIAL, K, LIMIT, Method, Newman,
    PageRank, SCALE, SMOOTHING, TOLERANCE, V_INIT, bootstrap,
};
use crate::utils::{compared, separation};
use crate::utils::{matrices, pairwise_scores};

import_exception!(evalica, LengthMismatchError);
import_exception!(evalica, InsufficientRatingsError);
import_exception!(evalica, NoVariationError);
import_exception!(evalica, UnknownDistanceError);
import_exception!(evalica, UnknownWinnerError);
import_exception!(evalica, WeightError);
import_exception!(evalica, ScoreRangeError);
import_exception!(evalica, ScoresUndefinedError);
import_exception!(evalica, SeparationError);

fn indices<'py>(indices: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray1<'py, usize>> {
    if let Ok(array) = indices.cast::<PyArray1<usize>>() {
        return Ok(array.readonly());
    }

    indices
        .extract::<Vec<usize>>()
        .map(|vec| vec.into_pyarray(indices.py()).readonly())
        .map_err(|error| index_error(indices.py(), error))
}

/// Converts the indices to an array and checks that they are below `total`.
#[pyfunction(name = "indices")]
fn indices_pyo3<'py>(
    indices: &Bound<'py, PyAny>,
    total: usize,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let vec: Vec<usize> = indices
        .extract()
        .map_err(|error| index_error(indices.py(), error))?;

    if vec.iter().any(|&index| index >= total) {
        return Err(Error::IndexOutOfRange.into());
    }

    Ok(vec.into_pyarray(indices.py()))
}

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        let message = error.to_string();

        match error {
            Error::LengthMismatch => LengthMismatchError::new_err(message),
            Error::IndexOutOfRange => PyIndexError::new_err(message),
            Error::UnknownWinner(_) => UnknownWinnerError::new_err(message),
            Error::UnknownDistance(distance) => UnknownDistanceError::new_err(distance),
            Error::InsufficientRatings => InsufficientRatingsError::new_err(()),
            Error::NoVariation => NoVariationError::new_err(()),
            Error::InvalidWeight | Error::WeightOverflow | Error::WeightRange => {
                WeightError::new_err(message)
            }
            Error::ScoreRange => ScoreRangeError::new_err(message),
            Error::TiesWithoutWins => ScoresUndefinedError::new_err(message),
            Error::Separated { groups, hint } => SeparationError::new_err((groups, hint)),
            Error::Value(_) => PyValueError::new_err(message),
        }
    }
}

/// A negative index fails to convert with `OverflowError`; it is out of range like any other.
fn index_error(py: Python<'_>, error: PyErr) -> PyErr {
    if error.is_instance_of::<PyOverflowError>(py) {
        Error::IndexOutOfRange.into()
    } else {
        error
    }
}

fn winners_view<'a>(winners: &'a PyArrayLike1<'_, u8>) -> PyResult<ArrayView1<'a, Winner>> {
    Ok(Winner::view_from(&winners.as_array())?)
}

/// Returns the matrices of wins and of ties.
#[pyfunction(name = "matrices")]
fn matrices_pyo3<'py>(
    py: Python<'py>,
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
    winners: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    total: usize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let xs = indices(xs)?;
    let ys = indices(ys)?;
    let winners: PyArrayLike1<'py, u8> = winners.extract()?;
    let winners = winners_view(&winners)?;
    let weights: PyArrayLike1<'py, f64> = weights.extract()?;

    match matrices(
        &xs.as_array(),
        &ys.as_array(),
        &winners,
        &weights.as_array(),
        total,
    ) {
        Ok((wins, ties)) => Ok((
            wins.into_pyarray(py).unbind(),
            ties.into_pyarray(py).unbind(),
        )),
        Err(error) => Err(Error::from(error).into()),
    }
}

/// Returns the weighted wins and ties of the elements that were compared, and which elements those are.
#[pyfunction(name = "compared")]
#[allow(clippy::too_many_arguments)]
fn compared_pyo3<'py>(
    py: Python<'py>,
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
    winners: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>, Py<PyArray1<bool>>)> {
    let xs = indices(xs)?;
    let ys = indices(ys)?;
    let winners: PyArrayLike1<'py, u8> = winners.extract()?;
    let winners = winners_view(&winners)?;
    let weights: PyArrayLike1<'py, f64> = weights.extract()?;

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
        result.wins.into_pyarray(py).unbind(),
        result.ties.into_pyarray(py).unbind(),
        result.present.into_pyarray(py).unbind(),
    ))
}

/// Returns the groups of elements that never lose to the groups after them; the scores exist with one group.
#[pyfunction(name = "separation")]
fn separation_pyo3<'py>(matrix: &Bound<'py, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    let matrix: PyArrayLike2<'py, f64> = matrix.extract()?;

    Ok(separation(&matrix.as_array()))
}

/// Returns the probability that the row element beats the column element, for every pair of scores.
#[pyfunction(name = "pairwise_scores")]
fn pairwise_scores_pyo3<'py>(
    py: Python<'py>,
    scores: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray2<f64>>> {
    let scores: PyArrayLike1<'py, f64> = scores.extract()?;
    let pairwise = pairwise_scores(&scores.as_array())?;

    Ok(pairwise.into_pyarray(py).unbind())
}

/// Returns the sum of the wins of every element.
#[pyfunction(name = "counting")]
fn counting_pyo3<'py>(py: Python<'py>, matrix: &Bound<'py, PyAny>) -> PyResult<Py<PyArray1<f64>>> {
    let matrix: PyArrayLike2<'py, f64> = matrix.extract()?;

    match counting(&matrix.as_array()) {
        Ok(scores) => Ok(scores.into_pyarray(py).unbind()),
        Err(error) => Err(Error::from(error).into()),
    }
}

/// Returns the mean win rate of every element over its opponents.
#[pyfunction(name = "average_win_rate")]
fn average_win_rate_pyo3<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
) -> PyResult<Py<PyArray1<f64>>> {
    let matrix: PyArrayLike2<'py, f64> = matrix.extract()?;

    match average_win_rate(&matrix.as_array()) {
        Ok(scores) => Ok(scores.into_pyarray(py).unbind()),
        Err(error) => Err(Error::from(error).into()),
    }
}

/// Returns the Bradley-Terry scores, the number of iterations, and whether they converged.
#[pyfunction(name = "bradley_terry")]
fn bradley_terry_pyo3<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    smoothing: f64,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Py<PyArray1<f64>>, usize, bool)> {
    let matrix: PyArrayLike2<'py, f64> = matrix.extract()?;

    match bradley_terry(&matrix.as_array(), smoothing, tolerance, limit) {
        Ok((scores, stop)) => Ok((
            scores.into_pyarray(py).unbind(),
            stop.iterations,
            stop.converged,
        )),
        Err(error) => Err(error.into()),
    }
}

/// Returns Newman's scores, the tie parameter, the number of iterations, and whether they converged.
#[pyfunction(name = "newman")]
fn newman_pyo3<'py>(
    py: Python<'py>,
    win_matrix: &Bound<'py, PyAny>,
    tie_matrix: &Bound<'py, PyAny>,
    v_init: f64,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Py<PyArray1<f64>>, f64, usize, bool)> {
    let win_matrix: PyArrayLike2<'py, f64> = win_matrix.extract()?;
    let tie_matrix: PyArrayLike2<'py, f64> = tie_matrix.extract()?;

    match newman(
        &win_matrix.as_array(),
        &tie_matrix.as_array(),
        v_init,
        tolerance,
        limit,
    ) {
        Ok((scores, v, stop)) => Ok((
            scores.into_pyarray(py).unbind(),
            v,
            stop.iterations,
            stop.converged,
        )),
        Err(error) => Err(error.into()),
    }
}

/// Returns the Elo ratings after all the comparisons in their order.
#[pyfunction(name = "elo")]
fn elo_pyo3<'py>(
    py: Python<'py>,
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
    winners: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    total: usize,
    initial: f64,
    base: f64,
    scale: f64,
    k: f64,
    win_weight: f64,
    tie_weight: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let xs = indices(xs)?;
    let ys = indices(ys)?;
    let winners: PyArrayLike1<'py, u8> = winners.extract()?;
    let winners = winners_view(&winners)?;
    let weights: PyArrayLike1<'py, f64> = weights.extract()?;

    elo(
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
    )
    .map_or_else(
        |error| Err(error.into()),
        |scores| Ok(scores.into_pyarray(py).unbind()),
    )
}

/// Returns the eigenvector scores, the number of iterations, and whether they converged.
#[pyfunction(name = "eigen")]
fn eigen_pyo3<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Py<PyArray1<f64>>, usize, bool)> {
    let matrix: PyArrayLike2<'py, f64> = matrix.extract()?;

    match eigen(&matrix.as_array(), tolerance, limit) {
        Ok((scores, stop)) => Ok((
            scores.into_pyarray(py).unbind(),
            stop.iterations,
            stop.converged,
        )),
        Err(error) => Err(error.into()),
    }
}

/// Returns the `PageRank` scores, the number of iterations, and whether they converged.
#[pyfunction(name = "pagerank")]
fn pagerank_pyo3<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    damping: f64,
    tolerance: f64,
    limit: usize,
) -> PyResult<(Py<PyArray1<f64>>, usize, bool)> {
    let matrix: PyArrayLike2<'py, f64> = matrix.extract()?;

    match pagerank(&matrix.as_array(), damping, tolerance, limit) {
        Ok((scores, stop)) => Ok((
            scores.into_pyarray(py).unbind(),
            stop.iterations,
            stop.converged,
        )),
        Err(error) => Err(error.into()),
    }
}

fn alpha_distance_from_py<'py>(
    py: Python<'py>,
    distance: &Bound<'py, PyAny>,
    unique_slice: &[f64],
) -> PyResult<alpha::Distance> {
    if let Ok(matrix) = distance.extract::<PyArrayLike2<'py, f64>>() {
        let array_view = matrix.as_array();

        if array_view.nrows() != unique_slice.len() || array_view.ncols() != unique_slice.len() {
            return Err(PyValueError::new_err(format!(
                "Distance matrix must be {}x{}, got {}x{}",
                unique_slice.len(),
                unique_slice.len(),
                array_view.nrows(),
                array_view.ncols()
            )));
        }

        return Ok(alpha::Distance::CustomMatrix(array_view.to_owned()));
    }

    if distance.is_callable() {
        let py_array = PyArray1::from_slice(py, unique_slice);
        let result = distance.call1((py_array,))?;
        let matrix: PyArrayLike2<'py, f64> = result.extract()?;
        let array_view = matrix.as_array();

        if array_view.nrows() != unique_slice.len() || array_view.ncols() != unique_slice.len() {
            return Err(PyValueError::new_err(format!(
                "Distance matrix must be {}x{}, got {}x{}",
                unique_slice.len(),
                unique_slice.len(),
                array_view.nrows(),
                array_view.ncols()
            )));
        }

        return Ok(alpha::Distance::CustomMatrix(array_view.to_owned()));
    }

    let distance_str: String = distance.extract()?;
    Ok(alpha::Distance::parse(&distance_str)?)
}

/// Returns Krippendorff's alpha with its observed and expected disagreement.
#[pyfunction(name = "alpha")]
fn alpha_pyo3<'py>(
    py: Python<'py>,
    codes: &Bound<'py, PyAny>,
    unique_values: &Bound<'py, PyAny>,
    distance: &Bound<'py, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let codes: PyArrayLike2<'py, i64> = codes.extract()?;
    let unique_values: PyArrayLike1<'py, f64> = unique_values.extract()?;
    let codes_array = codes.as_array();
    let unique_values_array = unique_values.as_array();
    let unique_slice = unique_values_array
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("unique_values must be contiguous"))?;

    let distance_enum = alpha_distance_from_py(py, distance, unique_slice)?;

    Ok(alpha::alpha_from_factorized(
        &codes_array,
        unique_slice,
        distance_enum,
    )?)
}

/// Returns alpha, its observed and expected disagreement, its standard error, and its lower and upper bound.
#[pyfunction(name = "alpha_confidence_interval")]
fn alpha_confidence_interval_pyo3<'py>(
    py: Python<'py>,
    codes: &Bound<'py, PyAny>,
    unique_values: &Bound<'py, PyAny>,
    distance: &Bound<'py, PyAny>,
    clusters: &Bound<'py, PyAny>,
    confidence_level: f64,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let codes: PyArrayLike2<'py, i64> = codes.extract()?;
    let unique_values: PyArrayLike1<'py, f64> = unique_values.extract()?;
    let clusters: PyArrayLike1<'py, usize> = clusters.extract()?;
    let unique_values_array = unique_values.as_array();
    let unique_slice = unique_values_array
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("unique_values must be contiguous"))?;
    let result = alpha::alpha_confidence_interval_from_factorized(
        &codes.as_array(),
        unique_slice,
        alpha_distance_from_py(py, distance, unique_slice)?,
        &clusters.as_array().to_vec(),
        confidence_level,
    )?;

    Ok((
        result.alpha,
        result.observed,
        result.expected,
        result.stderr,
        result.low,
        result.high,
    ))
}

/// Returns alpha, its observed and expected disagreement, and the alpha of every resample.
#[pyfunction(name = "alpha_bootstrap")]
fn alpha_bootstrap_pyo3<'py>(
    py: Python<'py>,
    codes: &Bound<'py, PyAny>,
    unique_values: &Bound<'py, PyAny>,
    distance: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyAny>,
) -> PyResult<(f64, f64, f64, Py<PyArray1<f64>>)> {
    let codes: PyArrayLike2<'py, i64> = codes.extract()?;
    let unique_values: PyArrayLike1<'py, f64> = unique_values.extract()?;
    let groups = indices(groups)?;
    let counts: PyArrayLike2<'py, f64> = counts.extract()?;
    let codes_array = codes.as_array();
    let unique_values_array = unique_values.as_array();
    let unique_slice = unique_values_array
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("unique_values must be contiguous"))?;

    let distance_enum = alpha_distance_from_py(py, distance, unique_slice)?;

    match alpha::alpha_bootstrap_from_factorized(
        &codes_array,
        unique_slice,
        distance_enum,
        &groups.as_array().to_vec(),
        counts.as_array().rows(),
    ) {
        Ok(result) => Ok((
            result.alpha,
            result.observed,
            result.expected,
            result.distribution.into_pyarray(py).unbind(),
        )),
        Err(error) => Err(error.into()),
    }
}

/// Which elements are clearly better than which, and how many are better and worse than each.
type RanksPy = (Py<PyArray2<bool>>, Py<PyArray1<usize>>, Py<PyArray1<usize>>);

fn ranks_py(py: Python<'_>, ranks: Ranks) -> RanksPy {
    (
        ranks.better.into_pyarray(py).unbind(),
        ranks.n_better.into_pyarray(py).unbind(),
        ranks.n_worse.into_pyarray(py).unbind(),
    )
}

/// Returns the ranks, as which elements are clearly better than which and how many are better and worse
/// than each, and the lower and upper bounds.
#[pyfunction(name = "rank_covariance")]
#[pyo3(signature = (scores, cov, n_clusters, confidence_level, simultaneous))]
fn rank_covariance_pyo3<'py>(
    py: Python<'py>,
    scores: &Bound<'py, PyAny>,
    cov: &Bound<'py, PyAny>,
    n_clusters: Option<&Bound<'py, PyAny>>,
    confidence_level: f64,
    simultaneous: bool,
) -> PyResult<(RanksPy, Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
    let scores: PyArrayLike1<'py, f64> = scores.extract()?;
    let cov: PyArrayLike2<'py, f64> = cov.extract()?;
    let n_clusters: Option<Vec<usize>> = n_clusters.map(PyAnyMethods::extract).transpose()?;
    let result = rank_checked_covariance(
        &scores.as_array(),
        &cov.as_array(),
        n_clusters.as_deref(),
        confidence_level,
        simultaneous,
    )?;

    Ok((
        ranks_py(py, result.ranks),
        result.low.into_pyarray(py).unbind(),
        result.high.into_pyarray(py).unbind(),
    ))
}

/// Returns the ranks as `rank_covariance` does, the lower and upper bounds, and the share of missing draws.
#[pyfunction(name = "rank_draws")]
#[pyo3(signature = (scores, draws, n_clusters, confidence_level, simultaneous))]
fn rank_draws_pyo3<'py>(
    py: Python<'py>,
    scores: &Bound<'py, PyAny>,
    draws: &Bound<'py, PyAny>,
    n_clusters: Option<&Bound<'py, PyAny>>,
    confidence_level: f64,
    simultaneous: bool,
) -> PyResult<(
    RanksPy,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
)> {
    let scores: PyArrayLike1<'py, f64> = scores.extract()?;
    let draws: PyArrayLike2<'py, f64> = draws.extract()?;
    let n_clusters: Option<Vec<usize>> = n_clusters.map(PyAnyMethods::extract).transpose()?;
    let result = rank_draws(
        &scores.as_array(),
        &draws.as_array(),
        n_clusters.as_deref(),
        confidence_level,
        simultaneous,
    )?;

    Ok((
        ranks_py(py, result.ranks),
        result.low.into_pyarray(py).unbind(),
        result.high.into_pyarray(py).unbind(),
        result.missing.into_pyarray(py).unbind(),
    ))
}

/// Returns the pairs of elements to compare next.
#[pyfunction(name = "next_pairs")]
fn next_pairs_pyo3<'py>(
    py: Python<'py>,
    total: usize,
    present: &Bound<'py, PyAny>,
    rank_low: &Bound<'py, PyAny>,
    rank_high: &Bound<'py, PyAny>,
    top: usize,
    uniforms: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyArray1<usize>>, Py<PyArray1<usize>>)> {
    let present: PyArrayLike1<'py, usize> = present.extract()?;
    let rank_low: PyArrayLike1<'py, usize> = rank_low.extract()?;
    let rank_high: PyArrayLike1<'py, usize> = rank_high.extract()?;
    let uniforms: PyArrayLike2<'py, f64> = uniforms.extract()?;
    let (xs, ys) = next_pairs(
        total,
        &present.as_array(),
        &rank_low.as_array(),
        &rank_high.as_array(),
        top,
        &uniforms.as_array(),
    )?;

    Ok((xs.into_pyarray(py).unbind(), ys.into_pyarray(py).unbind()))
}

/// Builds a method from its Python name; the options of other methods are ignored.
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
fn bootstrap_pyo3<'py>(
    py: Python<'py>,
    method: &str,
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
    winners: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
    groups: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyAny>,
    tolerance: Option<f64>,
    limit: Option<usize>,
    smoothing: Option<f64>,
    v_init: Option<f64>,
    damping: Option<f64>,
    initial: Option<f64>,
    base: Option<f64>,
    scale: Option<f64>,
    k: Option<f64>,
) -> PyResult<(Py<PyArray2<f64>>, Option<usize>)> {
    let method = method_from(
        method, tolerance, limit, smoothing, v_init, damping, initial, base, scale, k,
    )?;
    let xs = indices(xs)?;
    let ys = indices(ys)?;
    let groups = indices(groups)?;
    let winners: PyArrayLike1<'py, u8> = winners.extract()?;
    let weights: PyArrayLike1<'py, f64> = weights.extract()?;
    let counts: PyArrayLike2<'py, f64> = counts.extract()?;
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
        &groups.as_array().to_vec(),
        counts.as_array().rows(),
    )?;

    Ok((
        result.draws.into_pyarray(py).unbind(),
        result.unconverged.map(|convergence| convergence.iterations),
    ))
}

/// Returns the clustered covariance of the scores, or of their logarithms for Bradley-Terry and Newman.
#[pyfunction(name = "covariance")]
#[pyo3(signature = (
    method, xs, ys, winners, weights, total, win_weight, tie_weight, groups, *,
    tolerance=None, limit=None, smoothing=None, v_init=None, damping=None,
))]
#[allow(clippy::too_many_arguments)]
fn covariance_pyo3<'py>(
    py: Python<'py>,
    method: &str,
    xs: &Bound<'py, PyAny>,
    ys: &Bound<'py, PyAny>,
    winners: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    total: usize,
    win_weight: f64,
    tie_weight: f64,
    groups: &Bound<'py, PyAny>,
    tolerance: Option<f64>,
    limit: Option<usize>,
    smoothing: Option<f64>,
    v_init: Option<f64>,
    damping: Option<f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let method = method_from(
        method, tolerance, limit, smoothing, v_init, damping, None, None, None, None,
    )?;
    let xs = indices(xs)?;
    let ys = indices(ys)?;
    let groups = indices(groups)?;
    let winners: PyArrayLike1<'py, u8> = winners.extract()?;
    let weights: PyArrayLike1<'py, f64> = weights.extract()?;
    let comparisons = Comparisons {
        xs: xs.as_array(),
        ys: ys.as_array(),
        winners: winners_view(&winners)?,
        total,
        weights: Some(weights.as_array()),
        win_weight,
        tie_weight: Some(tie_weight),
    };
    let result = covariance(&method, &comparisons, &groups.as_array().to_vec())?;

    Ok(result.cov.into_pyarray(py).unbind())
}

/// The Rust core of Evalica.
#[pymodule]
#[pyo3(name = "_brzo")]
mod brzo {
    #[pymodule_export]
    use super::alpha_confidence_interval_pyo3;

    #[pymodule_export]
    use super::{
        alpha_bootstrap_pyo3, alpha_pyo3, average_win_rate_pyo3, bootstrap_pyo3,
        bradley_terry_pyo3, compared_pyo3, counting_pyo3, covariance_pyo3, eigen_pyo3, elo_pyo3,
        indices_pyo3, matrices_pyo3, newman_pyo3, next_pairs_pyo3, pagerank_pyo3,
        pairwise_scores_pyo3, rank_covariance_pyo3, rank_draws_pyo3, separation_pyo3,
    };

    /// The version of the Rust core.
    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");
}
