"""The bootstrap and the covariance of the ranking methods."""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable, Collection, Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtr, ndtri

from ._clusters import count_linking_clusters
from ._errors import (
    ConvergenceWarning,
    InsufficientDataError,
    OneSidedPairsWarning,
    ScoresUndefinedError,
    SelfComparisonWarning,
    SmallSampleWarning,
    UndefinedResamplesWarning,
    UnevenComparisonsWarning,
    ZeroWidthWarning,
)
from ._inputs import (
    FEW_CLUSTERS,
    T,
    Winner,
    _check_confidence_level,
    _clusters,
    _prepare,
    check_resamples,
    few_clusters,
    warn,
)
from ._pairwise import linearized, sandwich, separation, win_rates
from ._rankings import (
    BradleyTerryResult,
    EigenResult,
    NewmanResult,
    PageRankResult,
    RankingMethod,
    Result,
    average_win_rate,
    bradley_terry,
    counting,
    eigen,
    elo,
    newman,
    pagerank,
)
from ._resampling import _leave_one_out, _resamples
from ._solver import SOLVER, SolverName, _brzo, _check_solver


@dataclass(frozen=True)
class BootstrapResult:
    """
    The result of a bootstrap operation.

    Attributes:
        result: The original point estimates (from the full dataset).
        low: Lower bounds of the confidence interval.
        high: Upper bounds of the confidence interval.
        stderr: Standard errors of the scores.
        missing: The share of resamples in which each element has no score.
        distribution: The bootstrap draws (resamples x elements); a missing draw is NaN.
        index: The index of elements.
        n_resamples: The number of resamples.
        n_clusters: The number of clusters with comparisons of each element; without clusters, of these comparisons.
        confidence_level: The confidence level.

    """

    result: Result
    low: pd.Series[float]
    high: pd.Series[float]
    stderr: pd.Series[float]
    missing: pd.Series[float]
    distribution: pd.DataFrame = field(repr=False)
    index: pd.Index
    n_resamples: int
    n_clusters: pd.Series[int]
    confidence_level: float


def bootstrap(
    method: RankingMethod[T],
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    weights: Collection[float] | None = None,
    win_weight: float | None = None,
    tie_weight: float | None = None,
    solver: SolverName = SOLVER,
    clusters: Collection[Hashable] | None = None,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    bootstrap_method: Literal["percentile", "basic", "BCa"] = "percentile",
    random_state: int | np.random.Generator | None = None,
    **kwargs: object,
) -> BootstrapResult:
    """
    Compute bootstrap confidence intervals for the given pairwise comparison.

    Every resample draws the comparisons, or whole clusters of them, with replacement and refits
    the method with the drawn counts as weights. When an element has no comparisons in a resample,
    or the scores of a resample do not exist (ScoresUndefinedError), its draw is missing: it is NaN in
    the distribution, counted in missing, and left out of the intervals; a warning counts the resamples
    without any scores. An element with fewer than two draws raises InsufficientDataError,
    and BCa raises ValueError for an element whose correction is undefined.
    Scores defined up to a scale (Bradley-Terry, Newman, eigen, PageRank) of such a resample are rescaled
    to match the full fit on the rest. With the pyo3 solver, Rust refits Evalica's own methods, also when
    wrapped in functools.partial.

    A warning names the elements whose comparisons come from fewer than 30 effective clusters, or are fewer
    than 30 without clusters, as their intervals can be too narrow. For Bradley-Terry and Newman, another one names
    the elements whose differences rest on fewer, as in `covariance`.

    For elo, the intervals tell how much the ratings vary with these comparisons in this order. They do not tell
    how far a new element still is from the rating where it will settle.

    Args:
        method: The ranking method to use.
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        win_weight: The win weight; None keeps the default of the method.
        tie_weight: The tie weight; None keeps the default of the method, such as 1.0 for Newman.
        solver: The solver.
        clusters: The cluster of every comparison, such as its prompt or user; clusters are resampled whole.
        n_resamples: The number of resamples.
        confidence_level: The confidence level.
        bootstrap_method: The interval: percentile, basic, or BCa (only without clusters).
        random_state: The random state.
        **kwargs: The additional arguments for the ranking method.

    Returns:
        The bootstrap result.

    """
    _check_solver(solver)
    xs_indexed, ys_indexed, winners_array, weights_array, index = _prepare(xs, ys, winners, weights, index)
    groups = _clusters(clusters, len(xs))
    n_groups = int(np.max(groups, initial=-1)) + 1
    _check_bootstrap(n_groups, n_resamples, confidence_level, bootstrap_method, clustered=clusters is not None)

    options: dict[str, Any] = {
        **{
            name: value for name, value in (("win_weight", win_weight), ("tie_weight", tie_weight)) if value is not None
        },
        **kwargs,
    }

    def fit(counts: npt.NDArray[np.int64]) -> Result:
        return method(
            xs=xs,
            ys=ys,
            winners=winners,
            weights=weights_array * counts[groups],
            index=index,
            solver=solver,
            **options,
        )

    result = fit(np.ones(n_groups, dtype=np.int64))
    labels = result.scores.index
    point = result.scores.to_numpy(dtype=np.float64)
    norm = _SCALE_NORMS.get(type(result))

    def draw(counts: npt.NDArray[np.int64]) -> npt.NDArray[np.floating[Any]]:
        try:
            scores: npt.NDArray[np.floating[Any]] = fit(counts).scores.reindex(labels).to_numpy(dtype=np.float64)
        except ScoresUndefinedError:
            return np.full(len(labels), np.nan)

        shared = ~np.isnan(scores)

        if norm is not None and shared.any() and not shared.all():
            scores = scores * (norm(point[shared]) / norm(scores[shared]))

        return scores

    known = _native(method, options)
    native = known if solver == "pyo3" else None
    counted = weights_array if known is None else _counted(*known, winners_array, weights_array)
    keep = (xs_indexed != ys_indexed) & (counted > 0)

    def draws_of(chunks: Iterable[npt.NDArray[np.int64]]) -> npt.NDArray[np.float64]:
        """Refit the method on every resample, without repeating the warning of the first fit about the comparisons."""
        if native is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SelfComparisonWarning)
                warnings.simplefilter("ignore", UnevenComparisonsWarning)
                rows = [draw(counts) for chunk in chunks for counts in chunk]

            return np.array(rows, dtype=np.float64).reshape(len(rows), len(labels))

        comparisons = (xs_indexed, ys_indexed, winners_array, weights_array)
        return _native_draws(*native, comparisons, len(index), groups, chunks)[:, index.get_indexer(labels)]

    rng = np.random.default_rng(random_state)
    draws = draws_of(_resamples(rng, n_groups, n_resamples))
    undefined = int(np.isnan(draws).all(axis=1).sum()) if len(labels) else 0

    points = weights_array if known is None else _points(known[1], winners_array, weights_array)
    used = keep & (points > 0)
    votes = (xs_indexed[used], ys_indexed[used], winners_array[used], weights_array[used], groups[used])
    few = few_clusters(*votes, index, clustered=clusters is not None)
    warn(few)

    if known is not None and known[0] in _RATIO_METHODS:
        links = xs_indexed[used], ys_indexed[used], groups[used]
        warn(few_links(*links, index, few, clustered=clusters is not None, solver=solver))

    if undefined:
        warn(UndefinedResamplesWarning(undefined, n_resamples, "scores"))

    if known is not None and known[0] == average_win_rate.__name__:
        warn(one_sided_pairs(xs_indexed[keep], ys_indexed[keep], winners_array[keep], points[keep], index))

    jackknife = draws_of(_leave_one_out(n_groups)) if bootstrap_method == "BCa" else np.empty((n_groups, len(labels)))

    intervals = [
        _interval(label, draws[:, j], float(point[j]), jackknife[:, j], bootstrap_method, confidence_level)
        for j, label in enumerate(labels)
    ]
    low, high, stderr = np.array(intervals, dtype=np.float64).reshape(len(labels), 3).T

    return BootstrapResult(
        result=result,
        low=float_series(low, labels, "low"),
        high=float_series(high, labels, "high"),
        stderr=float_series(stderr, labels, "stderr"),
        missing=float_series(np.isnan(draws).mean(axis=0), labels, "missing"),
        distribution=pd.DataFrame(draws, columns=labels),
        index=index,
        n_resamples=n_resamples,
        n_clusters=_own_clusters(xs_indexed[keep], ys_indexed[keep], groups[keep], index)[labels],
        confidence_level=confidence_level,
    )


@dataclass(frozen=True)
class CovarianceResult:
    """
    The scores of a pairwise method with their covariance, for `rank_intervals`.

    Attributes:
        result: The result of the method.
        scores: The scores, best first; for Bradley-Terry and Newman, their logarithms, which sum to zero.
        cov: The covariance of these scores, with the rows and columns in the order of the scores.
        n_clusters: The number of clusters with comparisons of each element; without clusters, of these comparisons.

    """

    result: Result
    scores: pd.Series[float]
    cov: pd.DataFrame
    n_clusters: pd.Series[int]


def covariance(
    method: RankingMethod[T],
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    weights: Collection[float] | None = None,
    win_weight: float | None = None,
    tie_weight: float | None = None,
    clusters: Collection[Hashable] | None = None,
    solver: SolverName = SOLVER,
    **kwargs: object,
) -> CovarianceResult:
    """
    Estimate how uncertain the scores of a method are, also when the comparisons come in clusters.

    Fit the method and return its scores with their covariance in closed form. Pass the result to `rank_intervals`:

        >>> rank_intervals(covariance(bradley_terry, xs, ys, winners, clusters=prompts))

    For Bradley-Terry and Newman, the scores are the logarithms, which sum to zero, and the covariance is
    the sandwich H⁻¹JH⁻¹, where J sums the score contributions within each cluster. For Newman, the model of
    Davidson (1970), it includes the uncertainty of the tie parameter; without ties, it is the one of Bradley-Terry.
    With the `smoothing` of Bradley-Terry, H includes the curvature of the penalty, as in arena-rank.

    For counting, eigen and PageRank, the scores are those of the method, and
    the covariance is the infinitesimal jackknife (Efron, 1981), also known as the delta method: the effect
    of every comparison on the scores, to first order, is summed within each cluster, as in the R package survey.
    This is what the bootstrap converges to with many comparisons. Use `bootstrap` for Elo, which
    depends on the order of the comparisons, and for the average win rate, where a pair with one comparison would seem
    certain.

    When all weights are multiplied by the same number, the covariance does not change, so weights say how much
    each comparison counts relative to the others, not how many comparisons there were: turn counts into rows.
    The counting scores are sums of the weights, so their
    standard errors are multiplied by the same number.

    The covariance holds for many comparisons. A warning names the elements whose comparisons come from fewer than
    30 effective clusters, or are fewer than 30 without clusters, as their intervals can be too narrow. Clusters
    that add the variances v to the share of comparisons that an element wins are worth (sum of v)² / (sum of v²) equal
    ones (Carter et al., 2017), where the comparisons of a cluster share one correlation (Imbens and Kolesár, 2016).
    For Bradley-Terry and Newman, another warning names the elements that have enough clusters themselves, but whose
    difference from some other element rests on fewer than 30, as when a few users link two groups of elements.

    Quote:
        Davidson, R.R.: On Extending the Bradley-Terry Model to Accommodate Ties in Paired Comparison Experiments.
        Journal of the American Statistical Association. 65, 317–328 (1970).
        <https://doi.org/10.1080/01621459.1970.10481082>.

        Efron, B.: Nonparametric Estimates of Standard Error: The Jackknife, the Bootstrap and Other Methods.
        Biometrika. 68, 589–599 (1981).
        <https://doi.org/10.1093/biomet/68.3.589>.

        Carter, A.V., Schnepel, K.T., Steigerwald, D.G.: Asymptotic Behavior of a t-Test Robust to Cluster
        Heterogeneity. The Review of Economics and Statistics. 99, 698–709 (2017).
        <https://doi.org/10.1162/REST_a_00639>.

        Imbens, G.W., Kolesár, M.: Robust Standard Errors in Small Samples: Some Practical Advice.
        The Review of Economics and Statistics. 98, 701–712 (2016).
        <https://doi.org/10.1162/REST_a_00552>.

    Args:
        method: The ranking method: any of Evalica except average_win_rate and elo, also wrapped in functools.partial.
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        win_weight: The win weight; None keeps the default of the method.
        tie_weight: The tie weight; None keeps the default of the method, such as 1.0 for Newman.
        clusters: The cluster of every comparison, such as its prompt or its user; without it,
            every comparison is its own cluster.
        solver: The solver.
        **kwargs: The additional arguments for the ranking method, such as smoothing.

    Returns:
        The scores, or their logarithms, with their covariance, and the result of the method.

    """
    _check_solver(solver)

    options: dict[str, Any] = {
        **{
            name: value for name, value in (("win_weight", win_weight), ("tie_weight", tie_weight)) if value is not None
        },
        **kwargs,
    }
    name, arguments = _native(method, options) or (getattr(method, "__name__", type(method).__name__), {})

    if not arguments or name in _RESAMPLED_METHODS:
        msg = f"covariance does not take {name}; use bootstrap"
        raise ValueError(msg)

    groups = _clusters(clusters, len(xs))
    result = method(xs=xs, ys=ys, winners=winners, weights=weights, index=index, solver=solver, **options)

    xs_indexed, ys_indexed, winners_array, weights_array, index = _prepare(xs, ys, winners, weights, index)
    keep = (xs_indexed != ys_indexed) & (_counted(name, arguments, winners_array, weights_array) > 0)
    comparisons = (xs_indexed, ys_indexed, winners_array, weights_array)
    used = keep & (_points(arguments, winners_array, weights_array) > 0)
    votes = (xs_indexed[used], ys_indexed[used], winners_array[used], weights_array[used], groups[used])

    cov = _closed_form(name, arguments, result, comparisons, index, groups, keep, solver)
    few = few_clusters(*votes, index, clustered=clusters is not None)
    warn(few)

    if name in _RATIO_METHODS:
        links = xs_indexed[used], ys_indexed[used], groups[used]
        warn(few_links(*links, index, few, clustered=clusters is not None, solver=solver))

    constant = result.scores.index[np.diag(cov) == 0].tolist()
    warn(ZeroWidthWarning("all comparisons, or clusters, change them equally", constant) if constant else None)

    return CovarianceResult(
        result=result,
        scores=result.scores.transform(np.log) if name in _RATIO_METHODS else result.scores,
        cov=cov,
        n_clusters=_own_clusters(xs_indexed[keep], ys_indexed[keep], groups[keep], index)[result.scores.index],
    )


def _closed_form(
    name: str,
    arguments: dict[str, Any],
    result: Result,
    comparisons: tuple[npt.NDArray[Any], ...],
    index: pd.Index,
    groups: npt.NDArray[np.int64],
    keep: npt.NDArray[np.bool_],
    solver: SolverName,
) -> pd.DataFrame:
    """Return the covariance of the scores, best first."""
    xs, ys, winners, weights = comparisons
    labels = index.difference(result.absent, sort=False)
    cov: npt.NDArray[np.float64]

    if solver == "pyo3":
        cov = _brzo.covariance(
            name,
            xs,
            ys,
            winners,
            weights,
            total=len(index),
            groups=groups.astype(np.uintp),
            **arguments,
        )
    else:
        position = labels.get_indexer(index)
        ties, points = winners == Winner.Draw, _points(arguments, winners, weights)
        scores: npt.NDArray[np.float64] = np.asarray(result.scores.reindex(labels), dtype=np.float64)
        wins, losses = points * (winners == Winner.X), points * (winners == Winner.Y)

        if name != newman.__name__:
            wins, losses = wins + points * ties, losses + points * ties

        votes = {
            "xs": position[xs[keep]],
            "ys": position[ys[keep]],
            "wins": wins[keep],
            "losses": losses[keep],
            "groups": groups[keep],
        }

        if name in _RATIO_METHODS:
            cov = sandwich(
                **votes,
                ties=points[keep] * ties[keep] if name == newman.__name__ else np.zeros(keep.sum()),
                scores=scores,
                v=result.v if isinstance(result, NewmanResult) else 0.0,
                smoothing=arguments.get("smoothing", 0.0),
            )
        else:
            cov = linearized(name, **votes, scores=scores, damping=arguments.get("damping", 0.0))

    best = result.scores.index
    return pd.DataFrame(cov, index=labels, columns=labels).loc[best, best]


def _own_clusters(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    groups: npt.NDArray[np.int64],
    index: pd.Index,
) -> pd.Series[int]:
    """Return the number of clusters with comparisons of every element."""
    n_groups = int(np.max(groups, initial=0)) + 1
    pairs = np.unique(np.concatenate((xs, ys)).astype(np.int64) * n_groups + np.tile(groups, 2))
    return pd.Series(np.bincount(pairs // n_groups, minlength=len(index)), index=index, name="n_clusters")


def few_links(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    groups: npt.NDArray[np.int64],
    index: pd.Index,
    few: SmallSampleWarning | None,
    *,
    clustered: bool,
    solver: SolverName = SOLVER,
) -> SmallSampleWarning | None:
    """
    Return a warning when a few clusters decide the differences of elements that have enough clusters themselves.

    Take only the comparisons of two different elements that count, and the warning of `few_clusters` about them.
    It concerns the methods that place every element relative to the others, also through those between them.
    """
    if solver == "pyo3":
        effective = _brzo.linking_clusters(xs, ys, groups.astype(np.uintp), len(index), FEW_CLUSTERS)
    else:
        left, right = xs.astype(np.intp), ys.astype(np.intp)
        compared = np.zeros((len(index), len(index)))
        np.add.at(compared, (np.append(left, right), np.append(right, left)), 1.0)
        connected = np.zeros(compared.shape, dtype=np.bool_)

        for group in separation(compared):
            connected[np.ix_(group, group)] = True

        effective = count_linking_clusters(left, right, pd.factorize(groups)[0], connected, FEW_CLUSTERS)

    known = index.isin([] if few is None else few.elements)
    effective[known] = effective[:, known] = np.inf
    # The number is rounded down; 1e-6 is for rounding errors.
    fewest = effective.min(axis=1, initial=np.inf) * (1 + 1e-6)
    linked = fewest < FEW_CLUSTERS

    if not linked.any():
        return None

    unit = f"effective {'clusters' if clustered else 'comparisons'} behind some differences"
    return SmallSampleWarning(int(np.min(fewest)), FEW_CLUSTERS, unit, index[linked].tolist())


def one_sided_pairs(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    points: npt.NDArray[np.float64],
    index: pd.Index,
) -> OneSidedPairsWarning | None:
    """Return a warning when one element won every comparison of a pair, as its win rate seems to have no variance."""
    matrix = np.zeros((len(index), len(index)))
    np.add.at(matrix, (xs, ys), points * (winners != Winner.Y))
    np.add.at(matrix, (ys, xs), points * (winners != Winner.X))
    better, worse = np.nonzero(win_rates(matrix) == 1.0)
    pairs = list(zip(index[better].tolist(), index[worse].tolist(), strict=True))
    return OneSidedPairsWarning(pairs) if pairs else None


def _points(
    arguments: dict[str, Any],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the points that every comparison gives with the options of the method."""
    points: npt.NDArray[np.float64] = weights * np.where(
        winners == Winner.Draw, arguments["tie_weight"], arguments["win_weight"]
    )
    return points


def _counted(
    name: str,
    arguments: dict[str, Any],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Return the points of every comparison, which are positive when the method counts it.

    A comparison without points still counts in a sum, as the empty clusters in `svyrecvar` of the R package survey,
    and in Elo, where it takes the expected score away.
    """
    return weights if name in {counting.__name__, elo.__name__} else _points(arguments, winners, weights)


def _geometric_mean(scores: npt.NDArray[np.floating[Any]]) -> float:
    return float(np.exp(np.mean(np.log(scores))))


_RATIO_METHODS = frozenset({bradley_terry.__name__, newman.__name__})
"""The methods that compare the elements by the ratios of their scores (Bradley and Terry, 1952; Davidson, 1970)."""

_RESAMPLED_METHODS = frozenset({average_win_rate.__name__, elo.__name__})
"""The methods whose uncertainty needs the bootstrap."""

_SCALE_NORMS: dict[type, Callable[[npt.NDArray[np.floating[Any]]], float]] = {
    BradleyTerryResult: _geometric_mean,
    NewmanResult: _geometric_mean,
    EigenResult: lambda scores: float(np.linalg.norm(scores)),
    PageRankResult: lambda scores: float(np.sum(scores)),
}


_NATIVE: dict[Callable[..., Any], str] = {
    counting: "counting",
    average_win_rate: "average_win_rate",
    bradley_terry: "bradley_terry",
    newman: "newman",
    eigen: "eigen",
    pagerank: "pagerank",
    elo: "elo",
}


_NATIVE_OPTIONS = frozenset(
    {
        "win_weight",
        "tie_weight",
        "tolerance",
        "limit",
        "smoothing",
        "v_init",
        "damping",
        "initial",
        "base",
        "scale",
        "k",
    },
)


def _native(method: Callable[..., Any], kwargs: dict[str, object]) -> tuple[str, dict[str, Any]] | None:
    """Return the name and options of a method that Rust implements, also through functools.partial, or None."""
    unwrapped, bound = (
        (method.func, method.keywords) if isinstance(method, functools.partial) and not method.args else (method, {})
    )
    name = _NATIVE.get(unwrapped)

    if name is None:
        return None

    options = inspect.signature(unwrapped).bind_partial(**{**bound, **kwargs})
    options.apply_defaults()
    return name, {key: value for key, value in options.arguments.items() if key in _NATIVE_OPTIONS}


def _native_draws(
    name: str,
    arguments: dict[str, Any],
    comparisons: tuple[npt.NDArray[Any], ...],
    total: int,
    groups: npt.NDArray[np.int64],
    chunks: Iterable[npt.NDArray[np.int64]],
) -> npt.NDArray[np.float64]:
    """Refit a method that Rust implements on every resample."""
    xs, ys, winners, weights = comparisons
    draws: list[npt.NDArray[np.float64]] = []
    limits: set[int] = set()

    for counts in chunks:
        chunk, unconverged = _brzo.bootstrap(
            name,
            xs,
            ys,
            winners,
            weights,
            total=total,
            groups=groups.astype(np.uintp),
            counts=counts.astype(np.float64),
            **arguments,
        )
        draws.append(chunk)

        if unconverged is not None:
            limits.add(unconverged)

    for limit in limits:
        warn(ConvergenceWarning(name, limit))

    return np.concatenate(draws)


def _check_bootstrap(
    n_groups: int,
    n_resamples: int,
    confidence_level: float,
    bootstrap_method: str,
    *,
    clustered: bool,
) -> None:
    """Reject the bootstrap settings that cannot give an interval."""
    if n_groups < 2:  # noqa: PLR2004
        msg = "bootstrap needs at least two comparisons, or two clusters"
        raise InsufficientDataError(msg)

    check_resamples(n_resamples)
    _check_confidence_level(confidence_level)

    if bootstrap_method not in {"percentile", "basic", "BCa"}:
        msg = f"bootstrap_method must be percentile, basic, or BCa, not {bootstrap_method!r}"
        raise ValueError(msg)

    if bootstrap_method == "BCa" and clustered:
        msg = "BCa is not available with clusters; use percentile or basic"
        raise ValueError(msg)


def _interval(
    label: Hashable,
    draws: npt.NDArray[np.float64],
    point: float,
    jackknife: npt.NDArray[np.float64],
    bootstrap_method: str,
    confidence_level: float,
) -> tuple[float, float, float]:
    """Compute the interval and the standard error of one element from its draws without the missing ones."""
    draws = draws[~np.isnan(draws)]

    if len(draws) < 2:  # noqa: PLR2004
        msg = f"fewer than two resamples have a score for {label!r}; increase n_resamples or use smoothing"
        raise InsufficientDataError(msg)

    stderr = float(draws.std(ddof=1))
    tail = (1 - confidence_level) / 2
    levels = np.array([tail, 1 - tail])

    if bootstrap_method == "BCa":
        levels = _bca_levels(label, draws, point, jackknife, levels)

    low, high = np.quantile(draws, levels)

    if bootstrap_method == "basic":
        low, high = 2 * point - high, 2 * point - low

    return float(low), float(high), stderr


def _bca_levels(
    label: Hashable,
    draws: npt.NDArray[np.float64],
    point: float,
    jackknife: npt.NDArray[np.float64],
    levels: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Adjust the percentile levels for bias and acceleration (Efron, 1987), as in scipy.stats.bootstrap."""
    below = (np.sum(draws < point) + np.sum(draws <= point)) / (2 * len(draws))

    if not 0 < below < 1:
        msg = f"BCa is undefined for {label!r}: every resample lies on one side of the estimate; use percentile"
        raise ValueError(msg)

    if np.isnan(jackknife).any():
        msg = f"BCa is undefined for {label!r}: a leave-one-out fit has no score for it; use percentile"
        raise ValueError(msg)

    deviations = jackknife.mean() - jackknife
    spread = float(np.sum(deviations**2))

    if spread == 0:
        msg = f"BCa is undefined for {label!r}: every leave-one-out fit gives the same score; use percentile"
        raise ValueError(msg)

    acceleration = float(np.sum(deviations**3)) / (6 * spread**1.5)
    bias = ndtri(below)
    z = bias + ndtri(levels)
    denominator = 1 - acceleration * z

    if not (denominator > 0).all():
        msg = (
            f"BCa is undefined for {label!r}: the acceleration {acceleration:.3g} is too large "
            "for this confidence level; use percentile"
        )
        raise ValueError(msg)

    return np.asarray(ndtr(bias + z / denominator), dtype=np.float64)


def float_series(values: npt.ArrayLike, index: pd.Index, name: str) -> pd.Series[float]:
    """Wrap a float array into a named series."""
    return pd.Series(np.asarray(values, dtype=np.float64), index=index, name=name)
