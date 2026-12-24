"""Krippendorff's alpha with its confidence interval and its bootstrap."""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Collection, Hashable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._alpha import (
    EQUAL_INFLUENCE,
    _alpha_bootstrap_naive,
    _alpha_confidence_interval_naive,
    _alpha_naive,
    _as_unit_matrix,
    _check_span,
    _custom_distance,
    _disagreeing,
)
from ._errors import NonNumericRatingsError
from ._inputs import FEW_CLUSTERS, _check_confidence_level, _clusters, check_positive, warn_if_few_clusters
from ._resampling import _resamples
from ._solver import SOLVER, SolverName, _brzo, _check_solver

T_distance_contra = TypeVar("T_distance_contra", bound=float, contravariant=True)
"""The ratings that a distance function takes."""

FEW_DISAGREEMENTS = 10
"""Disagreeing units below which the interval of alpha is unreliable; textbooks ask for ten cases before they take
a proportion as normal (Brown et al., 2001, doi:10.1214/ss/1009213286)."""

DistanceName = Literal["interval", "nominal", "ordinal", "ratio"]
"""The built-in distances of alpha."""


class DistanceFunc(Protocol[T_distance_contra]):
    """The distance function protocol."""

    def __call__(self, left: T_distance_contra, right: T_distance_contra, /) -> float:
        """
        Compute the distance between the values.

        Args:
            left: The left-hand side value.
            right: The right-hand side value.

        Returns:
            The non-negative distance between the values.

        """
        ...


@dataclass(frozen=True)
class AlphaResult:
    """
    The result of Krippendorff's alpha.

    Attributes:
        alpha: The alpha value.
        observed: The observed disagreement.
        expected: The expected disagreement.
        solver: The solver used.

    """

    alpha: float
    observed: float
    expected: float
    solver: SolverName


@dataclass(frozen=True)
class AlphaBootstrapResult(AlphaResult):
    """
    The bootstrap result of Krippendorff's alpha.

    Attributes:
        alpha: The alpha value.
        observed: The observed disagreement.
        expected: The expected disagreement.
        stderr: The standard error of alpha: the standard deviation of the distribution.
        low: The lower bound of the confidence interval.
        high: The upper bound of the confidence interval.
        distribution: The alpha of every resample; NaN when its ratings do not vary.
        n_resamples: The number of bootstrap samples used.
        confidence_level: The confidence level.
        solver: The solver used.

    """

    stderr: float
    low: float
    high: float
    distribution: pd.Series[float]
    n_resamples: int
    confidence_level: float


@dataclass(frozen=True)
class AlphaConfidenceIntervalResult(AlphaResult):
    """
    Krippendorff's alpha with its closed-form confidence interval.

    Attributes:
        alpha: The alpha value.
        observed: The observed disagreement.
        expected: The expected disagreement.
        stderr: The standard error of alpha.
        low: The lower bound of the confidence interval.
        high: The upper bound of the confidence interval.
        confidence_level: The confidence level.
        solver: The solver used.

    """

    stderr: float
    low: float
    high: float
    confidence_level: float


def _factorize_matrix(matrix: npt.NDArray[np.object_]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.object_]]:
    """
    Map non-missing ratings to integer codes in the sorted order of the ratings.

    Ratings are labels taken as they are: strings stay strings and sort as strings,
    numbers sort as numbers, and no string is ever parsed into a number.

    Args:
        matrix: The unit matrix with object values and missing entries.

    Returns:
        A tuple of (coded matrix, sorted unique labels) where missing values are -1
        (as in pd.factorize): codes are integer indices into the labels, so NaN cannot occur.

    """
    codes, labels = pd.factorize(matrix.ravel(), sort=True)
    return codes.reshape(matrix.shape), np.asarray(labels, dtype=np.object_)


def _ratings(data: pd.DataFrame | npt.ArrayLike) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data

    matrix = np.asarray(data, dtype=object)

    if matrix.ndim != 2:  # noqa: PLR2004
        msg = "data must have one row per rater and one column per unit"
        raise ValueError(msg)

    return pd.DataFrame(matrix)


def _alpha_inputs(
    data: pd.DataFrame,
    distance: DistanceFunc[float] | DistanceName,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.object_],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | DistanceName,
]:
    """
    Factorize the ratings and validate them against the distance once for both solvers.

    Args:
        data: The ratings with one row per rater and one column per unit; a missing rating is None or NaN.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function.

    Returns:
        A tuple of (coded matrix, sorted unique labels, numeric values of the labels, distance name or matrix).
        The numeric values are meaningful only for interval and ratio distances.

    """
    codes, labels = _factorize_matrix(_as_unit_matrix(data))

    if callable(distance):
        return codes, labels, np.arange(len(labels), dtype=np.float64), _custom_distance(distance, labels, codes.size)

    if distance in ("interval", "ratio"):
        for label in labels:
            if not isinstance(label, numbers.Real):
                raise NonNumericRatingsError(distance, label)

        for label in labels:
            if not math.isfinite(label):
                msg = f"The '{distance}' distance requires finite ratings, got {label!r}"
                raise ValueError(msg)

            if distance == "ratio" and label < 0:
                msg = f"The 'ratio' distance requires non-negative ratings, got {label!r}"
                raise ValueError(msg)

        if distance == "interval":
            _check_span(float(labels[-1]) - float(labels[0]), codes.size)

        return codes, labels, np.asarray(labels, dtype=np.float64), distance

    return codes, labels, np.arange(len(labels), dtype=np.float64), distance


def _warn_if_no_width(alpha: float, stderr: float) -> None:
    if stderr <= EQUAL_INFLUENCE * (1.0 - alpha):
        warnings.warn(
            "the interval has no width, which does not mean that alpha is certain: "
            "the raters never disagree, or every unit changes alpha equally",
            UserWarning,
            stacklevel=3,
        )


def _warn_if_few_units(n_units: int) -> None:
    if n_units < FEW_CLUSTERS:
        warnings.warn(
            f"only {n_units} units with two or more ratings; with fewer than {FEW_CLUSTERS}, "
            "the interval can be too narrow",
            UserWarning,
            stacklevel=3,
        )


def _warn_if_few_disagreements(codes: npt.NDArray[np.int64], groups: npt.NDArray[np.int64], *, clustered: bool) -> None:
    disagreeing = len(np.unique(groups[_disagreeing(codes)]))

    if 0 < disagreeing < FEW_DISAGREEMENTS:
        warnings.warn(
            f"the raters disagree in only {disagreeing} {'clusters' if clustered else 'units'}; "
            f"with fewer than {FEW_DISAGREEMENTS}, the interval can be too narrow",
            UserWarning,
            stacklevel=3,
        )


def alpha(
    data: pd.DataFrame | npt.ArrayLike,
    distance: DistanceFunc[float] | DistanceName = "nominal",
    *,
    solver: SolverName = SOLVER,
) -> AlphaResult:
    """
    Compute Krippendorff's alpha.

    Quote:
        Krippendorff, K.: Content Analysis: An Introduction to Its Methodology.
        Sage Publications, Thousand Oaks, CA (2018).

    When all the ratings are the same, alpha is 1 - 0 / 0, and NoVariationError is raised. Krippendorff (2006)
    sets it to 0, irr for R to 1 and statsmodels to NaN; Evalica makes up no value.

    Args:
        data: The ratings with one row per rater and one column per unit; a missing rating is None or NaN.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function.
        solver: The solver to use (naive or pyo3).

    Returns:
        The alpha result.

    """
    _check_solver(solver)
    codes, unique_values, numeric_values, metric = _alpha_inputs(_ratings(data), distance)

    if solver == "pyo3":
        _alpha, observed, expected = _brzo.alpha(codes, numeric_values, metric)
    else:
        _alpha, observed, expected = _alpha_naive(codes, unique_values, metric)

    return AlphaResult(
        alpha=_alpha,
        observed=observed,
        expected=expected,
        solver=solver,
    )


def alpha_confidence_interval(
    data: pd.DataFrame | npt.ArrayLike,
    distance: DistanceFunc[float] | DistanceName = "nominal",
    *,
    clusters: Collection[Hashable] | None = None,
    confidence_level: float = 0.95,
    solver: SolverName = SOLVER,
) -> AlphaConfidenceIntervalResult:
    """
    Compute a confidence interval for Krippendorff's alpha in closed form.

    The standard error is the linearisation of Gwet (2015), Equation (7), for any distance. It differs from his
    in three ways: the expected disagreement is Krippendorff's throughout, where he mixes it with a version for
    many units; the ordinal distance adds how every unit moves the ranks; and with clusters, the changes
    are summed within them. The interval is symmetric for Fisher's z = atanh(alpha) and not for alpha, so it stays
    between -1 and 1, and uses Student's t distribution, as Hughes (2022) recommends for alpha with few units.
    The units, or the clusters, are taken as independent, and fewer than 30 of them raise a warning, as do
    fewer than 10 where the raters disagree: the disagreement that few of them decide is as uncertain as a proportion
    of few cases, however many units agree.
    When the raters never disagree, or every unit changes alpha equally, the interval has no width, and a warning says
    that it does not mean certainty. Alpha at -1 or below, possible only with a custom distance, has no interval.

    Quote:
        Gwet, K.L.: On Krippendorff's Alpha Coefficient (2015).
        Hughes, J.: Toward improved inference for Krippendorff's Alpha agreement coefficient. arXiv:2210.13265 (2022).
        <https://arxiv.org/abs/2210.13265>.

    Args:
        data: The ratings with one row per rater and one column per unit; a missing rating is None or NaN.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function.
        clusters: The cluster of every unit, such as the question that several units share.
        confidence_level: The confidence level.
        solver: The solver to use (naive or pyo3).

    Returns:
        The alpha result with its confidence interval.

    """
    _check_solver(solver)
    _check_confidence_level(confidence_level)

    data = _ratings(data)
    codes, unique_values, numeric_values, metric = _alpha_inputs(data, distance)
    pairable = data.notna().sum(axis=0).to_numpy() > 1
    _, groups = np.unique(_clusters(clusters, data.shape[1], "unit")[pairable], return_inverse=True)

    if solver == "pyo3":
        result = _brzo.alpha_confidence_interval(
            codes,
            numeric_values,
            metric,
            groups.astype(np.uintp),
            confidence_level,
        )
    else:
        result = _alpha_confidence_interval_naive(codes, unique_values, metric, groups, confidence_level)

    _alpha, observed, expected, stderr, low, high = result

    _warn_if_no_width(_alpha, stderr)

    if clusters is None:
        _warn_if_few_units(len(codes))
    else:
        warn_if_few_clusters(groups, clustered=True)

    _warn_if_few_disagreements(codes, groups, clustered=clusters is not None)

    return AlphaConfidenceIntervalResult(
        alpha=_alpha,
        observed=observed,
        expected=expected,
        stderr=stderr,
        low=low,
        high=high,
        confidence_level=confidence_level,
        solver=solver,
    )


def alpha_bootstrap(
    data: pd.DataFrame | npt.ArrayLike,
    distance: DistanceFunc[float] | DistanceName = "nominal",
    *,
    solver: SolverName = SOLVER,
    clusters: Collection[Hashable] | None = None,
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> AlphaBootstrapResult:
    """
    Compute a confidence interval for Krippendorff's alpha by resampling the units.

    Every resample draws whole units with replacement, each with all its ratings, and computes alpha again,
    as Zapf et al. (2016) recommend; the interval is percentile. This is not the algorithm of Krippendorff (2006)
    in the KALPHA macro, which draws single pairs of ratings as if they were independent and keeps the expected
    disagreement: Zapf et al. (2016) found that its 95% intervals contain the true alpha in only 60% of the cases.
    A resample whose ratings do not vary has no alpha: it is NaN in the distribution and left out of the interval,
    and a warning counts such resamples. When units are related, their clusters are drawn whole instead.
    Fewer than 30 units with two or more ratings, or clusters of them, raise a warning, as do fewer than 10
    where the raters disagree.
    When the raters never disagree, or every unit changes alpha equally, all the resamples have the same alpha,
    so the interval has no width, and a warning says that it does not mean certainty.
    alpha_confidence_interval gives an interval without resampling.

    Quote:
        Zapf, A., Castell, S., Morawietz, L., Karch, A.: Measuring inter-rater reliability for nominal data –
        which coefficients and confidence intervals are appropriate? BMC Medical Research Methodology. 16, 93 (2016).
        <https://doi.org/10.1186/s12874-016-0200-9>.

    Args:
        data: The ratings with one row per rater and one column per unit; a missing rating is None or NaN.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function.
        solver: The solver to use (naive or pyo3).
        clusters: The cluster of every unit, such as the question that several units share.
        n_resamples: Number of bootstrap samples.
        confidence_level: The confidence level.
        random_state: The random state.

    Returns:
        The alpha bootstrap result.

    """
    check_positive("n_resamples", n_resamples)
    _check_confidence_level(confidence_level)
    rng = np.random.default_rng(random_state)

    data = _ratings(data)
    point = alpha(data, distance=distance, solver=solver)

    codes, unique_values, numeric_values, metric = _alpha_inputs(data, distance)
    pairable = data.notna().sum(axis=0).to_numpy() > 1
    codes_of_groups, groups = np.unique(_clusters(clusters, data.shape[1], "unit")[pairable], return_inverse=True)
    n_groups = len(codes_of_groups)

    if n_groups < 2:  # noqa: PLR2004
        msg = "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them"
        raise ValueError(msg)

    chunks = []

    for counts in _resamples(rng, n_groups, n_resamples):
        if solver == "pyo3":
            *_, chunk = _brzo.alpha_bootstrap(
                codes,
                numeric_values,
                metric,
                groups.astype(np.uintp),
                counts.astype(np.float64),
            )
        else:
            chunk = _alpha_bootstrap_naive(codes, unique_values, metric, counts[:, groups])

        chunks.append(chunk)

    distribution = np.concatenate(chunks)
    defined = distribution[~np.isnan(distribution)]

    if len(defined) == 0:
        msg = "no resample has an alpha; increase n_resamples"
        raise ValueError(msg)

    if len(defined) < n_resamples:
        warnings.warn(
            f"{n_resamples - len(defined)} of {n_resamples} resamples have no alpha and are left out, "
            "which can narrow the interval",
            UserWarning,
            stacklevel=2,
        )

    stderr = float(defined.std(ddof=1)) if len(defined) > 1 else 0.0
    _warn_if_no_width(point.alpha, stderr)

    if clusters is None:
        _warn_if_few_units(n_groups)
    else:
        warn_if_few_clusters(groups, clustered=True)

    _warn_if_few_disagreements(codes, groups, clustered=clusters is not None)

    tail = (1.0 - confidence_level) / 2.0
    low, high = np.quantile(defined, [tail, 1.0 - tail])

    return AlphaBootstrapResult(
        alpha=point.alpha,
        observed=point.observed,
        expected=point.expected,
        stderr=stderr,
        low=float(low),
        high=float(high),
        distribution=pd.Series(distribution, name="alpha"),
        n_resamples=len(distribution),
        confidence_level=confidence_level,
        solver=solver,
    )
