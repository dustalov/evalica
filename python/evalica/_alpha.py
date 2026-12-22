from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
import numpy.typing as npt

from . import DistanceName, InsufficientRatingsError, NoVariationError, UnknownDistanceError

if TYPE_CHECKING:
    import pandas as pd

    from . import DistanceFunc

MIN_RATERS = 2

DistanceMatrix: TypeAlias = "npt.NDArray[np.float64]"


def _as_unit_matrix(data: pd.DataFrame) -> npt.NDArray[np.object_]:
    """
    Convert input ratings to a unit-by-observer matrix.

    Args:
        data: Ratings by observer (rows) and unit (columns).

    Returns:
        A numpy matrix with units as rows and observers as columns.

    """
    valid_counts = data.notna().sum(axis=0)
    frame = data.loc[:, valid_counts > 1].T

    if frame.empty:
        raise InsufficientRatingsError()  # noqa: RSE102

    return frame.to_numpy()


def _coincidence_matrix(
    matrix_indices: npt.NDArray[np.int64],
    n_unique: int,
) -> npt.NDArray[np.float64]:
    """
    Build the coincidence matrix from coded unit values.

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values.
        n_unique: The number of unique non-missing values.

    Returns:
        The coincidence matrix.

    """
    c = np.zeros((matrix_indices.shape[0], n_unique), dtype=np.float64)

    valid = matrix_indices >= 0
    np.add.at(c, (np.nonzero(valid)[0], matrix_indices[valid]), 1.0)

    # Krippendorff (2018): each unit adds its pairs of values, weighted by 1 / (m_u - 1).
    m_u = np.sum(c, axis=1)
    weights = np.divide(1.0, m_u - 1, out=np.zeros_like(m_u), where=m_u >= MIN_RATERS)

    cw = c * weights[:, np.newaxis]
    coincidence: npt.NDArray[np.float64] = cw.T @ c
    np.fill_diagonal(coincidence, coincidence.diagonal() - np.sum(cw, axis=0))

    return coincidence


def _nominal_distance(n_unique: int) -> npt.NDArray[np.float64]:
    """
    Compute nominal distance matrix.

    Args:
        n_unique: Number of unique values.

    Returns:
        Distance matrix where off-diagonal elements are 1.0 and diagonal is 0.0.

    """
    result: npt.NDArray[np.float64] = 1.0 - np.eye(n_unique)
    return result


def _ordinal_distance(coincidence: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Compute ordinal distance matrix based on cumulative frequencies.

    Args:
        coincidence: The coincidence matrix.

    Returns:
        Distance matrix based on squared differences of midpoints.

    """
    n_c = np.sum(coincidence, axis=1)
    # Krippendorff (2018): the ordinal difference is the squared distance between the cumulative midpoints.
    cum_freqs = np.cumsum(n_c)
    midpoints = cum_freqs - (n_c / 2.0)
    result: npt.NDArray[np.float64] = (midpoints[:, None] - midpoints[None, :]) ** 2
    return result


def _interval_distance(unique_values: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
    """
    Compute interval distance matrix.

    Args:
        unique_values: The sorted unique values.

    Returns:
        Distance matrix based on squared differences of values.

    """
    values = np.asarray(unique_values, dtype=np.float64)
    # Krippendorff (2018): the interval difference.
    result: npt.NDArray[np.float64] = (values[:, None] - values[None, :]) ** 2
    return result


def _ratio_distance(unique_values: npt.NDArray[np.object_]) -> npt.NDArray[np.float64]:
    """
    Compute ratio distance matrix.

    Args:
        unique_values: The sorted unique values.

    Returns:
        Distance matrix based on squared relative differences.

    """
    values = np.asarray(unique_values, dtype=np.float64)
    # Krippendorff (2018): the ratio difference.
    m = np.maximum(values[:, None], values[None, :])
    positive = m > 0
    x = np.divide(values[:, None], m, out=np.zeros_like(m), where=positive)
    y = np.divide(values[None, :], m, out=np.zeros_like(m), where=positive)
    result: npt.NDArray[np.float64] = np.divide(x - y, x + y, out=np.zeros_like(m), where=positive) ** 2
    return result


def _custom_distance(
    distance_func: DistanceFunc[float],
    unique_values: npt.NDArray[np.object_],
) -> npt.NDArray[np.float64]:
    """
    Compute distance matrix using a custom distance function.

    Args:
        distance_func: Custom distance function.
        unique_values: The sorted unique values.

    Returns:
        Distance matrix computed using the custom function.

    """
    vectorized = np.vectorize(
        lambda left, right: float(distance_func(left, right)),
        otypes=[np.float64],
    )
    delta: npt.NDArray[np.float64] = vectorized(unique_values[:, None], unique_values[None, :])
    np.fill_diagonal(delta, 0.0)
    return delta


def _compute_delta_matrix(
    distance: DistanceMatrix | DistanceName,
    unique_values: npt.NDArray[np.object_],
    coincidence: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Compute the delta matrix for the requested distance metric.

    Args:
        distance: The distance name or a matrix of distances.
        unique_values: The sorted unique values.
        coincidence: The coincidence matrix (used only for ordinal distance).

    Returns:
        The delta matrix.

    """
    if not isinstance(distance, str):
        return distance

    if distance == "nominal":
        return _nominal_distance(len(unique_values))
    if distance == "ordinal":
        return _ordinal_distance(coincidence)
    if distance == "interval":
        return _interval_distance(unique_values)
    if distance == "ratio":
        return _ratio_distance(unique_values)

    raise UnknownDistanceError(distance)


def _compute_expected_matrix(
    coincidence: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Compute the expected disagreement matrix.

    Args:
        coincidence: The coincidence matrix.

    Returns:
        The expected disagreement matrix.

    """
    n_c = np.sum(coincidence, axis=1)
    n_total = np.sum(n_c)

    if n_total > 1:
        # Krippendorff (2018): the expected coincidences n_c n_k / (n - 1), with n_c (n_c - 1) on the diagonal.
        outer = np.outer(n_c, n_c)
        np.fill_diagonal(outer, n_c * (n_c - 1))
        result: npt.NDArray[np.float64] = outer / (n_total - 1)
        return result

    result_zeros: npt.NDArray[np.float64] = np.zeros_like(coincidence)
    return result_zeros


def _alpha_components(
    matrix_indices: npt.NDArray[np.int64],
    unique_values: npt.NDArray[np.object_],
    distance: DistanceMatrix | DistanceName,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the components required for Krippendorff's alpha.

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values.
        unique_values: The unique values.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a matrix of distances.

    Returns:
        A tuple of (coincidence, expected_matrix, delta).

    """
    coincidence = _coincidence_matrix(matrix_indices, len(unique_values))
    expected_matrix = _compute_expected_matrix(coincidence)
    delta = _compute_delta_matrix(distance, unique_values, coincidence)
    return coincidence, expected_matrix, delta


def _alpha_naive(
    matrix_indices: npt.NDArray[np.int64],
    unique_values: npt.NDArray[np.object_],
    distance: DistanceMatrix | DistanceName,
) -> tuple[float, float, float]:
    """
    Compute Krippendorff's alpha (naive Python implementation).

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values.
        unique_values: The unique values.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a matrix of distances.

    Returns:
        A tuple of (alpha, observed_disagreement, expected_disagreement).

    """
    coincidence, expected_matrix, delta = _alpha_components(matrix_indices, unique_values, distance)
    observed = float(np.sum(coincidence * delta))
    expected = float(np.sum(expected_matrix * delta))

    # Krippendorff (2006): without variation, alpha is 1 - 0 / 0.
    if expected <= 0.0:
        raise NoVariationError

    return (1.0 - observed / expected, observed, expected)


def _alpha_bootstrap_naive(
    matrix_indices: npt.NDArray[np.int64],
    unique_values: npt.NDArray[np.object_],
    distance: DistanceMatrix | DistanceName,
    counts: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """
    Bootstrap Krippendorff's alpha by resampling whole units (naive Python).

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values.
        unique_values: The unique values.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a matrix of distances.
        counts: How many times every resample (row) draws each unit (column).

    Returns:
        The alpha of every resample; NaN when its ratings do not vary.

    """
    distribution = np.full(len(counts), np.nan)

    # Zapf et al. (2016): draw the units with replacement, each with all its ratings, and compute alpha again.
    for resample, times in enumerate(counts):
        with contextlib.suppress(NoVariationError):
            distribution[resample], _, _ = _alpha_naive(
                np.repeat(matrix_indices, times, axis=0),
                unique_values,
                distance,
            )

    return distribution
