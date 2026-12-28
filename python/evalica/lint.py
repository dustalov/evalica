"""
Find the problems of your data before you rank anything.

Every function runs the checks of the methods without fitting them and returns every problem that it finds, while
a method stops at the first error. Malformed input, such as columns of different lengths, still raises an error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ._agreement import (
    _alpha_inputs,
    _ratings,
    alpha,
    effective_clusters,
    few_disagreements,
    few_units,
    pairable_groups,
)
from ._alpha import _disagreeing
from ._errors import (
    EvalicaWarning,
    InsufficientDataError,
    InsufficientRatingsError,
    NoVariationError,
    ScoresUndefinedError,
    SeparationError,
    ZeroWidthWarning,
)
from ._inputs import T, Winner, _clusters, _prepare, as_pandas, few_clusters, self_comparisons, uneven_comparisons
from ._leaderboard import checked_scores, constant_scores, few_items
from ._rankings import bradley_terry_counts, eigen_counts, newman_counts
from ._solver import SOLVER
from ._uncertainty import few_links, one_sided_pairs

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable

    import numpy.typing as npt
    import pandas as pd

    from ._agreement import DistanceFunc, DistanceName
    from ._inputs import Table

RANKINGS = ("average_win_rate", "bradley_terry", "counting", "eigen", "elo", "newman", "pagerank")
"""The methods that rank elements from comparisons."""

COUNTED = ("counting", "eigen", "pagerank")
"""The methods whose scores grow with the number of comparisons."""

RELATIVE = ("bradley_terry", "newman")
"""The methods that place every element relative to the others, also through those between them."""

INTERVALS = ("alpha_bootstrap", "alpha_confidence_interval")
"""The functions that give Krippendorff's alpha an interval."""


@dataclass(frozen=True)
class Finding:
    """
    A problem of the data.

    Attributes:
        problem: The error or the warning that the functions in `affects` give, with its details as attributes.
        affects: The names of these functions, with their default options.

    """

    problem: ValueError | EvalicaWarning
    affects: tuple[str, ...]

    def __str__(self) -> str:
        """Return the name of the problem, its message, and the functions that it affects."""
        return f"{type(self.problem).__name__}: {self.problem} (affects {', '.join(self.affects)})"


def comparisons(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    weights: Collection[float] | None = None,
    clusters: Collection[Hashable] | None = None,
) -> tuple[Finding, ...]:
    """
    Find why comparisons may not support a ranking, before fitting any method.

    The errors come first: the scores of some methods do not exist, or all the comparisons are one cluster.
    The warnings follow: comparisons of an element with itself, elements with far fewer comparisons than another,
    elements with too few effective clusters, or whose differences rest on too few, and pairs where one element won
    every comparison. `covariance` and `bootstrap` also give the problems of the method that they take. What only
    a fit shows, such as a method that does not converge, is not here.

    No finding does not mean that the data are good. No check can see that the comparisons in a cluster are related
    when `clusters` is not given, that the prompts or the voters are not those you care about, or that the votes
    are manipulated.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        clusters: The cluster of every comparison, such as its prompt or its user.

    Returns:
        The findings, or an empty tuple.

    """
    prepared = _prepare(xs, ys, winners, weights, index)
    xs_indexed, ys_indexed, winners_array, weights_array, index = prepared
    groups = _clusters(clusters, len(xs_indexed))
    used = (xs_indexed != ys_indexed) & (weights_array > 0)
    votes = (xs_indexed[used], ys_indexed[used], winners_array[used])
    points = weights_array[used] * np.where(votes[-1] == Winner.Draw, 0.5, 1.0)

    findings = _undefined_scores(*prepared)
    alone = {"bootstrap": len(np.unique(groups)) <= 1, "covariance": len(np.unique(groups[used])) == 1}

    if any(alone.values()):
        problem = InsufficientDataError("the comparisons must come from at least two clusters")
        findings.append(Finding(problem, tuple(name for name, one in alone.items() if one)))

    clustered = clusters is not None
    few = few_clusters(*votes, weights_array[used], groups[used], index, clustered=clustered)
    links = few_links(*votes[:2], groups[used], index, few, clustered=clustered)
    return (
        *findings,
        *_found(self_comparisons(xs_indexed, ys_indexed, weights_array), RANKINGS),
        *_found(uneven_comparisons(xs_indexed, ys_indexed, weights_array, index), COUNTED),
        *_found(few, ("bootstrap", "covariance")),
        *_found(links, tuple(f"{name}({method})" for name in ("bootstrap", "covariance") for method in RELATIVE)),
        *_found(one_sided_pairs(*votes, points, index), ("bootstrap(average_win_rate)",)),
    )


def _undefined_scores(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
    index: pd.Index,
) -> list[Finding]:
    """
    Return why the scores of some methods do not exist; the methods with the same reason share one finding.

    The finding has the hint of Newman's method when that is one of them, as it helps with all three.
    """
    reasons: dict[str, tuple[ScoresUndefinedError, list[str]]] = {}

    for method, check in (("newman", newman_counts), ("eigen", eigen_counts), ("bradley_terry", bradley_terry_counts)):
        try:
            check(xs, ys, winners, weights, index)
        except ScoresUndefinedError as error:  # noqa: PERF203
            reason = str([group.tolist() for group in error.groups] if isinstance(error, SeparationError) else error)
            reasons.setdefault(reason, (error, []))[1].append(method)

    return [Finding(error, tuple(sorted(methods))) for error, methods in reasons.values()]


def _found(problem: EvalicaWarning | None, affects: tuple[str, ...]) -> tuple[Finding, ...]:
    return () if problem is None else (Finding(problem, affects),)


def scores(scores: pd.DataFrame | Table, *, human: pd.DataFrame | Table | None = None) -> tuple[Finding, ...]:
    """
    Find why a table of scores may not support a leaderboard.

    There can be too few items, or clusters of them, for a model, or all the scores are the same, so that the intervals
    have no width. No finding does not mean that the data are good: no check can see that the items are related
    when there is no cluster column, or that they leaked into the training data.

    Args:
        scores: The long table of scores, as in `leaderboard`.
        human: The long table of human scores on a subset of the items, as in `leaderboard`.

    Returns:
        The findings, or an empty tuple.

    """
    affects = ("leaderboard",)

    try:
        checked = checked_scores(as_pandas(scores), as_pandas(human))
    except InsufficientDataError as error:
        return (Finding(error, affects),)

    return *_found(few_items(checked), affects), *_found(constant_scores(checked), affects)


def ratings(
    data: pd.DataFrame | npt.ArrayLike,
    distance: DistanceFunc[Any] | DistanceName = "nominal",
    *,
    clusters: Collection[Hashable] | None = None,
) -> tuple[Finding, ...]:
    """
    Find why ratings may not support an interval of Krippendorff's alpha.

    Alpha does not exist, or there are too few units, or clusters of them, or the raters disagree in too few.
    No finding does not mean that the data are good: no check can see that the units are related when `clusters`
    is not given, or that the raters did not work alone.

    Args:
        data: The ratings with one row per rater and one column per unit; a missing rating is None or NaN.
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function, as in `alpha`.
        clusters: The cluster of every unit, such as the question that several units share.

    Returns:
        The findings, or an empty tuple.

    """
    frame = _ratings(data)
    groups = pairable_groups(frame, clusters)
    clustered = clusters is not None

    try:
        alpha(frame, distance)
    except (InsufficientRatingsError, NoVariationError) as error:
        return (Finding(error, ("alpha", *INTERVALS)),)

    if len(np.unique(groups)) < 2:  # noqa: PLR2004
        msg = "an interval needs at least two units with two or more ratings, or two clusters of them"
        return (Finding(InsufficientDataError(msg), INTERVALS),)

    inputs = _alpha_inputs(frame, distance)
    codes, *_ = inputs
    effective = effective_clusters(inputs, groups, SOLVER)
    never = None if _disagreeing(codes).any() else ZeroWidthWarning("the raters never disagree")
    return (
        *_found(few_units(groups, effective, clustered=clustered), INTERVALS),
        *_found(few_disagreements(codes, groups, clustered=clustered) or never, INTERVALS),
    )
