"""Krippendorff's alpha with its confidence interval and its bootstrap."""

from __future__ import annotations

import math
import numbers
from collections.abc import Collection, Hashable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._alpha import (
    EQUAL_INFLUENCE,
    _alpha_bootstrap_naive,
    _alpha_confidence_interval_naive,
    _alpha_effective_clusters_naive,
    _alpha_naive,
    _as_unit_matrix,
    _check_span,
    _custom_distance,
    _disagreeing,
)
from ._errors import (
    FewDisagreementsWarning,
    InsufficientDataError,
    NonNumericRatingsError,
    SmallSampleWarning,
    UndefinedResamplesWarning,
    ZeroWidthWarning,
)
from ._inputs import FEW_CLUSTERS, _check_confidence_level, _clusters, check_resamples, warn
from ._resampling import _resamples
from ._solver import SOLVER, SolverName, _brzo, _check_solver

T_distance_contra = TypeVar("T_distance_contra", contravariant=True)
"""The ratings that a distance function takes: numbers, strings, frozen sets, or any other labels."""

FEW_DISAGREEMENTS = 10
"""Disagreeing units below which the interval of alpha is unreliable; textbooks ask for five or ten cases
before they take a proportion as normal, which is no guarantee (Brown et al., 2001, doi:10.1214/ss/1009213286)."""

DistanceName = Literal["interval", "nominal", "ordinal", "ratio"]
"""The built-in distances of alpha."""


class DistanceFunc(Protocol[T_distance_contra]):
    """
    The distance between two ratings, for `alpha` and the functions like it.

    The distance is used as it is, not squared: the interval distance is already the squared difference. The distance
    from a rating to itself is 0, whatever the function returns, and if the function is not symmetric, alpha uses
    the mean of both directions.
    """

    def __call__(self, left: T_distance_contra, right: T_distance_contra, /) -> float:
        """
        Compute the distance between the ratings.

        Args:
            left: One rating.
            right: The other rating.

        Returns:
            The finite, non-negative distance between the ratings.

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

    matrix = data if isinstance(data, np.ndarray) else np.asarray(data, dtype=object)

    if matrix.ndim != 2:  # noqa: PLR2004
        msg = "data must have one row per rater and one column per unit"
        raise ValueError(msg)

    if matrix.dtype.kind == "U" and np.any(matrix == "nan"):
        msg = "NumPy turned a missing rating among strings into 'nan'; pass a list, a data frame or an array of objects"
        raise ValueError(msg)

    return pd.DataFrame(matrix)


def _alpha_inputs(
    data: pd.DataFrame,
    distance: DistanceFunc[Any] | DistanceName,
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
        distance: Distance metric (nominal, ordinal, interval, ratio) or a function, as `DistanceFunc` describes.

    Returns:
        A tuple of (coded matrix, sorted unique labels, numeric values of the labels, distance name or matrix).
        The numeric values are meaningful only for interval and ratio distances.

    """
    codes, labels = _factorize_matrix(_as_unit_matrix(data))

    if callable(distance):
        return codes, labels, np.arange(len(labels), dtype=np.float64), _custom_distance(distance, labels, codes.size)

    if distance in ("ordinal", "interval", "ratio"):
        for label in labels:
            if not isinstance(label, numbers.Real):
                raise NonNumericRatingsError(distance, label)

    if distance in ("interval", "ratio"):
        for label in labels:
            if not math.isfinite(label):
                msg = f"the '{distance}' distance requires finite ratings, got {label!r}"
                raise ValueError(msg)

            if distance == "ratio" and label < 0:
                msg = f"the 'ratio' distance requires non-negative ratings, got {label!r}"
                raise ValueError(msg)

        if distance == "interval":
            _check_span(float(labels[-1]) - float(labels[0]), codes.size)

        return codes, labels, np.asarray(labels, dtype=np.float64), distance

    return codes, labels, np.arange(len(labels), dtype=np.float64), distance


def _warn_if_no_width(alpha: float, stderr: float) -> None:
    if stderr <= EQUAL_INFLUENCE * (1.0 - alpha):
        reason = "every unit changes alpha equally" if alpha < 1.0 else "the raters never disagree"
        warn(ZeroWidthWarning(reason))


def few_units(groups: npt.NDArray[np.int64], effective: int, *, clustered: bool) -> SmallSampleWarning | None:
    """Return a warning when there are fewer than `FEW_CLUSTERS` units, or effective clusters of them."""
    uneven = "effective " if effective < len(np.unique(groups)) else ""
    unit = f"{uneven}clusters" if clustered else "units with two or more ratings"
    return SmallSampleWarning(effective, FEW_CLUSTERS, unit) if effective < FEW_CLUSTERS else None


def few_disagreements(
    codes: npt.NDArray[np.int64],
    groups: npt.NDArray[np.int64],
    *,
    clustered: bool,
) -> FewDisagreementsWarning | None:
    """Return a warning when the raters disagree, but in fewer than `FEW_DISAGREEMENTS` units, or clusters of them."""
    disagreeing = len(np.unique(groups[_disagreeing(codes)]))
    unit = "clusters" if clustered else "units"
    few = 0 < disagreeing < FEW_DISAGREEMENTS
    return FewDisagreementsWarning(disagreeing, FEW_DISAGREEMENTS, unit) if few else None


def effective_clusters(
    ratings: tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.object_],
        npt.NDArray[np.float64],
        DistanceName | npt.NDArray[np.float64],
    ],
    groups: npt.NDArray[np.int64],
    solver: SolverName,
) -> int:
    """Return the effective number of clusters of the units, from what `_alpha_inputs` returns."""
    codes, unique_values, numeric_values, metric = ratings

    if solver == "pyo3":
        effective: int = _brzo.alpha_effective_clusters(codes, numeric_values, metric, groups.astype(np.uintp))
        return effective

    return _alpha_effective_clusters_naive(codes, unique_values, metric, groups)


def pairable_groups(data: pd.DataFrame, clusters: Collection[Hashable] | None) -> npt.NDArray[np.int64]:
    """Return the codes from 0 of the clusters of the units with two or more ratings."""
    pairable = data.notna().sum(axis=0).to_numpy() > 1
    _, groups = np.unique(_clusters(clusters, data.shape[1], "unit")[pairable], return_inverse=True)
    return groups


def alpha(
    data: pd.DataFrame | npt.ArrayLike,
    distance: DistanceFunc[Any] | DistanceName = "nominal",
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
        distance: Distance metric (nominal, ordinal, interval, ratio) or a function, as `DistanceFunc` describes.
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
    distance: DistanceFunc[Any] | DistanceName = "nominal",
    *,
    clusters: Collection[Hashable] | None = None,
    confidence_level: float = 0.95,
    solver: SolverName = SOLVER,
) -> AlphaConfidenceIntervalResult:
    """
    Compute a confidence interval for Krippendorff's alpha in closed form.

    The standard error is the infinitesimal jackknife of Efron (1981): it sums the squared derivatives of alpha by
    the weight of every unit. For the nominal distance and many units, these are the terms of Gwet (2015), Equation (7),
    but with the observed agreement of Krippendorff throughout, where Gwet mixes it with a version for many units. With
    clusters, the derivatives are summed within them first (Binder, 1983). The interval is symmetric on the scale of
    Hughes (2022), log((1 + (n - 1) alpha) / (1 - alpha)) for n ratings per unit, or their average number when some are
    missing. So it stays below 1, and it uses Student's t distribution with one degree of freedom less than the number
    of units, or of clusters, as in his jackknife interval.
    The units, or the clusters, are taken as independent. Fewer than 30 raise a warning, where uneven clusters count as
    the smaller number of equal ones that are worth as much, and so do fewer than 10 where the raters disagree: the
    disagreement that few of them decide is as uncertain as a proportion of few cases, however many units agree.
    When the raters never disagree, or every unit changes alpha equally, the interval has no width, and a warning says
    that it does not mean certainty. Alpha at -1 / (n - 1) or below, where raters disagree far more than by chance,
    has no interval.

    Quote:
        Gwet, K.L.: On Krippendorff's Alpha Coefficient (2015).
        Hughes, J.: Toward improved inference for Krippendorff's Alpha agreement coefficient. arXiv:2210.13265 (2022).
        <https://arxiv.org/abs/2210.13265>.
        Efron, B.: Nonparametric Estimates of Standard Error: The Jackknife, the Bootstrap and Other Methods.
        Biometrika. 68, 589–599 (1981). <https://doi.org/10.1093/biomet/68.3.589>.
        Binder, D.A.: On the Variances of Asymptotically Normal Estimators from Complex Surveys.
        International Statistical Review. 51, 279–292 (1983). <https://doi.org/10.2307/1402588>.

    Args:
        data: The ratings with one row per rater and one column per unit; a missing rating is None or NaN.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a function, as `DistanceFunc` describes.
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
    groups = pairable_groups(data, clusters)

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

    _alpha, observed, expected, stderr, low, high, effective = result

    _warn_if_no_width(_alpha, stderr)
    warn(few_units(groups, effective, clustered=clusters is not None))
    warn(few_disagreements(codes, groups, clustered=clusters is not None))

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
    distance: DistanceFunc[Any] | DistanceName = "nominal",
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
    Fewer than 30 units with two or more ratings, or effective clusters of them, raise a warning, as do fewer than 10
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
        distance: Distance metric (nominal, ordinal, interval, ratio) or a function, as `DistanceFunc` describes.
        solver: The solver to use (naive or pyo3).
        clusters: The cluster of every unit, such as the question that several units share.
        n_resamples: Number of bootstrap samples.
        confidence_level: The confidence level.
        random_state: The random state.

    Returns:
        The alpha bootstrap result.

    """
    check_resamples(n_resamples)
    _check_confidence_level(confidence_level)
    rng = np.random.default_rng(random_state)

    data = _ratings(data)
    point = alpha(data, distance=distance, solver=solver)

    ratings = codes, unique_values, numeric_values, metric = _alpha_inputs(data, distance)
    groups = pairable_groups(data, clusters)
    n_groups = int(np.max(groups)) + 1

    if n_groups < 2:  # noqa: PLR2004
        msg = "alpha_bootstrap needs at least two units with two or more ratings, or two clusters of them"
        raise InsufficientDataError(msg)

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

    if len(defined) < 2:  # noqa: PLR2004
        msg = "fewer than two resamples have an alpha; increase n_resamples"
        raise InsufficientDataError(msg)

    if len(defined) < n_resamples:
        warn(UndefinedResamplesWarning(n_resamples - len(defined), n_resamples, "alpha"))

    stderr = float(defined.std(ddof=1))
    _warn_if_no_width(point.alpha, stderr)
    warn(few_units(groups, effective_clusters(ratings, groups, solver), clustered=clusters is not None))
    warn(few_disagreements(codes, groups, clustered=clusters is not None))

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
