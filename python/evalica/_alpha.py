"""The Python reference of Krippendorff's alpha."""

from __future__ import annotations

import contextlib
import math
import sys
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.special import expit, stdtrit

from ._clusters import count_clusters
from ._errors import InsufficientDataError, InsufficientRatingsError, NoVariationError, UnknownDistanceError

if TYPE_CHECKING:
    import pandas as pd

    from ._agreement import DistanceFunc, DistanceName

MIN_RATERS = 2
"""The ratings that a unit needs to count."""

EQUAL_INFLUENCE = 1e-12
"""A standard error this small, relative to 1 - alpha, is a rounding error."""

DistanceMatrix: TypeAlias = "npt.NDArray[np.float64]"
"""The distance between every two values."""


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
        raise InsufficientRatingsError

    return frame.to_numpy()


def _value_counts(matrix_indices: npt.NDArray[np.int64], n_unique: int) -> npt.NDArray[np.float64]:
    """
    Count how many times every unit has each value.

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values.
        n_unique: The number of unique non-missing values.

    Returns:
        The counts by unit (rows) and value (columns).

    """
    counts = np.zeros((len(matrix_indices), n_unique), dtype=np.float64)
    units, raters = np.nonzero(matrix_indices >= 0)
    np.add.at(counts, (units, matrix_indices[units, raters]), 1.0)

    return counts


def _disagreeing(matrix_indices: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    """
    Find the units whose ratings differ.

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values; every unit has two or more ratings.

    Returns:
        Whether the ratings of every unit differ.

    """
    largest = np.max(matrix_indices, axis=1, keepdims=True)
    result: npt.NDArray[np.bool_] = np.any((matrix_indices >= 0) & (matrix_indices != largest), axis=1)
    return result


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
    c = _value_counts(matrix_indices, n_unique)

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
    distance_func: DistanceFunc[Any],
    unique_values: npt.NDArray[np.object_],
    size: int,
) -> npt.NDArray[np.float64]:
    """
    Compute distance matrix using a custom distance function.

    Args:
        distance_func: Custom distance function.
        unique_values: The sorted unique values.
        size: The size of the coded unit matrix.

    Returns:
        Distance matrix computed using the custom function.

    """
    vectorized = np.vectorize(
        lambda left, right: float(distance_func(left, right)),
        otypes=[np.float64],
    )
    delta: npt.NDArray[np.float64] = vectorized(unique_values[:, None], unique_values[None, :])
    np.fill_diagonal(delta, 0.0)

    if not (np.isfinite(delta) & (delta >= 0.0)).all():
        msg = "a custom distance must be finite and non-negative"
        raise ValueError(msg)

    if np.max(delta) > sys.float_info.max / size / size:
        msg = "the distances overflow when summed; divide them all by the same number, which does not change alpha"
        raise ValueError(msg)

    return delta


def _check_span(span: float, size: int) -> None:
    """
    Check that the squared differences of the ratings neither overflow when summed nor all vanish.

    Args:
        span: The difference between the largest and the smallest rating.
        size: The size of the coded unit matrix, so that no resample has more than its square of pairs.

    """
    if span > math.sqrt(sys.float_info.max) / size or 0.0 < span < math.sqrt(sys.float_info.min):
        msg = (
            "The 'interval' distance requires ratings whose squared differences fit in floating-point numbers; "
            "rescale the ratings, which does not change alpha"
        )
        raise ValueError(msg)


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


def _alpha_influence(
    matrix_indices: npt.NDArray[np.int64],
    unique_values: npt.NDArray[np.object_],
    distance: DistanceMatrix | DistanceName,
) -> npt.NDArray[np.float64]:
    """
    Compute how much every unit changes the logarithm of the disagreement ratio, 1 - alpha.

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values; every unit has two or more ratings.
        unique_values: The unique values.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a matrix of distances.

    Returns:
        The influence of every unit.

    """
    coincidence, expected_matrix, delta = _alpha_components(matrix_indices, unique_values, distance)
    expected = np.sum(expected_matrix * delta)
    ratio = np.sum(coincidence * delta) / expected
    relative = delta / expected

    counts = _value_counts(matrix_indices, len(unique_values))
    m_u = np.sum(counts, axis=1)
    n_c = np.sum(coincidence, axis=1)
    n_total = np.sum(n_c)

    # Efron (1981), doi:10.1093/biomet/68.3.589, the infinitesimal jackknife: the derivatives of the logarithms of
    # the observed and of the expected disagreement by the weight of the unit, as in Gwet (2015), Equation (7).
    observed_change = np.sum((counts @ relative) * counts, axis=1) / (m_u - 1)
    expected_change = (counts @ ((relative + relative.T) @ n_c) - m_u) / (n_total - 1)

    if isinstance(distance, str) and distance == "ordinal":
        # Krippendorff (2018): the ordinal ranks are the cumulative midpoints, so a unit moves them as well.
        # Derivative of sum_ck M_ck (r_c - r_k)^2 for a symmetric M: 4 sum_c dr_c (r_c sum_k M_ck - sum_k M_ck r_k).
        midpoints = np.cumsum(n_c) - n_c / 2.0
        moved = np.cumsum(counts, axis=1) - counts / 2.0
        slopes = [4.0 * (midpoints * np.sum(m, axis=1) - m @ midpoints) for m in (coincidence, expected_matrix)]
        observed_change += moved @ (slopes[0] / expected)
        expected_change += moved @ (slopes[1] / expected)

    result: npt.NDArray[np.float64] = observed_change / ratio - expected_change
    return result


def _alpha_effective_clusters_naive(
    matrix_indices: npt.NDArray[np.int64],
    unique_values: npt.NDArray[np.object_],
    distance: DistanceMatrix | DistanceName,
    clusters: npt.NDArray[np.int64],
) -> int:
    """
    Count the equal clusters of units worth as much for alpha as the given ones (naive Python).

    Without clusters, this is the number of units.

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values; every unit has two or more ratings.
        unique_values: The unique values.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a matrix of distances.
        clusters: The code from 0 of the cluster of every unit; every code has a unit.

    Returns:
        The effective number of clusters, at most the number of clusters.

    """
    _, observed, _ = _alpha_naive(matrix_indices, unique_values, distance)
    influence: npt.NDArray[np.float64] = np.zeros(len(clusters))

    if observed > 0.0:
        influence = _alpha_influence(matrix_indices, unique_values, distance)
        influence -= np.mean(influence)
        influence[np.abs(influence) <= EQUAL_INFLUENCE] = 0.0

    units = np.zeros(len(clusters), dtype=np.intp)
    return int(count_clusters(units, clusters.astype(np.intp), np.ones(len(clusters)), influence, 1)[1][0])


def _alpha_confidence_interval_naive(
    matrix_indices: npt.NDArray[np.int64],
    unique_values: npt.NDArray[np.object_],
    distance: DistanceMatrix | DistanceName,
    clusters: npt.NDArray[np.int64],
    confidence_level: float,
) -> tuple[float, float, float, float, float, float, int]:
    """
    Compute the closed-form confidence interval of Krippendorff's alpha (naive Python).

    Args:
        matrix_indices: The coded unit matrix with -1 for missing values; every unit has two or more ratings.
        unique_values: The unique values.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a matrix of distances.
        clusters: The code from 0 of the cluster of every unit; every code has a unit.
        confidence_level: The confidence level.

    Returns:
        A tuple of (alpha, observed_disagreement, expected_disagreement, stderr, low, high, effective_clusters).

    """
    alpha, observed, expected = _alpha_naive(matrix_indices, unique_values, distance)
    n_clusters = len(np.unique(clusters))

    if n_clusters < 2:  # noqa: PLR2004
        msg = "alpha_confidence_interval needs at least two units with two or more ratings, or two clusters of them"
        raise InsufficientDataError(msg)

    ratio = observed / expected

    # Hughes (2022), Section 5.2: the average number of ratings per unit when some are missing.
    sizes = np.sum(matrix_indices >= 0, axis=1).astype(np.float64)
    n_ratings = float(np.sum(sizes))
    raters = (n_ratings - float(sizes @ sizes) / n_ratings) / (len(sizes) - 1)
    scaled = raters - (raters - 1.0) * ratio

    if not scaled > 0.0:
        msg = "alpha has no confidence interval: alpha must be above -1 / (n - 1) for n ratings per unit"
        raise ValueError(msg)

    effective = _alpha_effective_clusters_naive(matrix_indices, unique_values, distance, clusters)

    if ratio <= 0.0:
        return alpha, observed, expected, 0.0, alpha, alpha, effective

    # Cameron and Miller (2015), Section II: sum within the clusters, with the correction C / (C - 1).
    influence = np.bincount(clusters, _alpha_influence(matrix_indices, unique_values, distance))
    deviations = influence - np.mean(influence)
    spread = float(np.sqrt(n_clusters / (n_clusters - 1) * np.sum(deviations**2)))

    if spread <= EQUAL_INFLUENCE:
        return alpha, observed, expected, 0.0, alpha, alpha, effective

    # Hughes (2022), Section 6: the interval of log(theta), where alpha = (theta - 1) / (theta + n - 1), with
    # Student's t with one degree of freedom less than there are units; Cameron and Miller (2015), Section VI: or than
    # there are clusters.
    log_theta = np.log(scaled / ratio)
    margin = -stdtrit(n_clusters - 1, (1.0 - confidence_level) / 2.0) * spread * raters / scaled
    bounds = log_theta + np.array([-margin, margin])
    low, high = 1.0 - raters / (raters - 1.0) * expit(np.log(raters - 1.0) - bounds)

    return alpha, observed, expected, ratio * spread, float(low), float(high), effective
