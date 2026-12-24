"""The leaderboards: scores with their intervals and ranks."""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import stdtrit

from ._inputs import FEW_CLUSTERS, check_positive
from ._rankings import BradleyTerryResult, NewmanResult
from ._solver import SOLVER, _brzo, _check_solver
from ._uncertainty import BootstrapResult, CovarianceResult

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable

    from ._solver import SolverName

Basis = Literal["covariance", "draws", "summaries"]
"""The source of the uncertainty of a leaderboard."""

FEW_ITEMS = 300
"""
The number of items below which the intervals get a warning.

Bowyer et al. (2025), arXiv:2503.01747: no normal intervals in LLM evaluation with fewer than a few hundred items.
"""

FEW_DRAWS = 200
"""
The number of draws below which the intervals get a warning.

Efron and Tibshirani (1993, p. 52): a standard error very seldom needs more than 200 draws.
"""

ROUNDING = 1e-12
"""A standard error this small, relative to the score, is a rounding error."""


@dataclass(frozen=True)
class Leaderboard:
    """
    A ranking with uncertainty, best first.

    Read the scores with low and high; compare the elements with rank_low and rank_high.

    Attributes:
        scores: The point estimates.
        low: Lower bounds of the per-element intervals, for reading the scores, not for comparing elements.
        high: Upper bounds of the per-element intervals.
        rank_low: The best rank that each element can have; 1 is the best.
        rank_high: The worst rank that each element can have.
        tied_with_leader: Whether no element is clearly better than this one.
        missing: The share of the data without a score for each element.
        better: Whether one element is clearly better than another: `better.loc[a, b]` is True when a is.
            Without `simultaneous`, a pair counts only when the tests of both elements agree.
        confidence_level: The confidence level.
        simultaneous: Whether the ranks hold for all the elements at once, or for each element alone.
        basis: The source of the uncertainty: a covariance, bootstrap draws, or summaries.
            Summaries are per-element standard errors without pairing and clustering;
            per-item data give tighter and safer answers.
        solver: The solver used.

    """

    scores: pd.Series[float]
    low: pd.Series[float]
    high: pd.Series[float]
    rank_low: pd.Series[int]
    rank_high: pd.Series[int]
    tied_with_leader: pd.Series[bool]
    missing: pd.Series[float]
    better: pd.DataFrame
    confidence_level: float
    simultaneous: bool
    basis: Basis
    solver: SolverName

    def to_frame(self) -> pd.DataFrame:
        """
        Return the leaderboard as one table.

        Returns:
            The table with one row per element, best first.

        """
        return pd.DataFrame(
            {
                "score": self.scores,
                "low": self.low,
                "high": self.high,
                "rank_low": self.rank_low,
                "rank_high": self.rank_high,
                "tied_with_leader": self.tied_with_leader,
                "missing": self.missing,
            },
        )


def _estimate(
    scores: pd.Series[float] | BootstrapResult | CovarianceResult,
    cov: pd.DataFrame | npt.ArrayLike | None,
    draws: pd.DataFrame | npt.ArrayLike | None,
    stderr: pd.Series[float] | npt.ArrayLike | None,
    n_clusters: int | pd.Series[int] | npt.ArrayLike | None,
) -> tuple[
    pd.Series[float],
    pd.DataFrame | npt.ArrayLike | None,
    pd.DataFrame | npt.ArrayLike | None,
    int | pd.Series[int] | npt.ArrayLike | None,
]:
    """Return the scores to subtract from each other, with their covariance or draws and the number of clusters."""
    given = sum(value is not None for value in (cov, draws, stderr))

    if not isinstance(scores, (BootstrapResult, CovarianceResult)):
        if given != 1:
            msg = "pass exactly one of cov, draws, or stderr"
            raise ValueError(msg)

        return scores, cov, draws, n_clusters

    if given or n_clusters is not None:
        msg = "the result has its own uncertainty; pass no cov, draws, stderr, or n_clusters with it"
        raise ValueError(msg)

    if isinstance(scores, CovarianceResult):
        return scores.scores, scores.cov, None, scores.n_clusters

    if isinstance(scores.result, (BradleyTerryResult, NewmanResult)):
        # Bradley and Terry (1952), Davidson (1970): the probabilities depend only on the ratios of the scores.
        return scores.result.scores.transform(np.log), None, scores.distribution.transform(np.log), scores.n_clusters

    return scores.result.scores, None, scores.distribution, scores.n_clusters


def rank_intervals(
    scores: pd.Series[float] | BootstrapResult | CovarianceResult,
    *,
    cov: pd.DataFrame | npt.ArrayLike | None = None,
    draws: pd.DataFrame | npt.ArrayLike | None = None,
    stderr: pd.Series[float] | npt.ArrayLike | None = None,
    n_clusters: int | pd.Series[int] | npt.ArrayLike | None = None,
    confidence_level: float = 0.95,
    simultaneous: bool = True,
    solver: SolverName = SOLVER,
) -> Leaderboard:
    """
    Turn scores and their uncertainty into a leaderboard with rank intervals.

    Pass the result of `covariance` or `bootstrap`, or any scores with their cov, draws, or stderr:

        >>> rank_intervals(covariance(bradley_terry, xs, ys, winners))
        >>> rank_intervals(bootstrap(pagerank, xs, ys, winners))
        >>> rank_intervals(scores, stderr=stderr, n_clusters=n_items)

    Every ordered pair of elements gets a one-sided t-test of whether the first is better than the second,
    and the correction of Holm (1979) keeps the probability of any false claim among all the pairs below
    1 - confidence_level, whatever the dependence between the tests. Then rank_low is 1 plus the number of
    clearly better elements, and rank_high is the number of elements minus the number of clearly worse ones
    (Mogstad et al., 2024); Bazylik et al. (2024) prove that this holds for any tests with that property,
    and recommend Holm's.

    The t-test of two elements has the smaller of their numbers of clusters minus 1 degrees of freedom,
    as Cameron and Miller (2015) advise for clustered standard errors; `covariance`, `bootstrap`
    and `leaderboard` count the clusters, where every item or comparison without a cluster is its own.
    Draws give at most their number minus 1 degrees of freedom.

    Only differences matter, so the scores may have any location, as Elo scores do. Bradley-Terry and Newman
    compare the elements by the ratios of their scores, so the results of these methods are ranked and shown
    as logarithms; pass logarithms too when passing the scores yourself.

    Quote:
        Holm, S.: A Simple Sequentially Rejective Multiple Test Procedure.
        Scandinavian Journal of Statistics 6(2), 65--70 (1979). https://www.jstor.org/stable/4615733

        Mogstad, M., Romano, J.P., Shaikh, A.M., Wilhelm, D.: Inference for Ranks with Applications
        to Mobility across Neighbourhoods and Academic Achievement across Countries.
        The Review of Economic Studies 91(1), 476--518 (2024). https://doi.org/10.1093/restud/rdad006

        Bazylik, S., Mogstad, M., Romano, J.P., Shaikh, A.M., Wilhelm, D.: Finite- and Large-Sample Inference
        for Ranks using Multinomial Data with an Application to Ranking Political Parties (2024).
        https://arxiv.org/abs/2402.00192

        Cameron, A.C., Miller, D.L.: A Practitioner's Guide to Cluster-Robust Inference.
        Journal of Human Resources 50(2), 317--372 (2015). https://doi.org/10.3368/jhr.50.2.317

    Args:
        scores: The result of `covariance` or `bootstrap`, or the point estimates, one per element.
        cov: The covariance matrix of the scores.
        draws: The bootstrap draws (resamples x elements);
            NaN is a missing draw, and a pair is compared only on the draws where both are present;
            every element needs at least two draws, and a warning names those with too few to be reliable.
        stderr: The standard errors of the scores, taken as independent; positive.
        n_clusters: The number of independent clusters behind cov, draws, or stderr, or of items when they are
            independent: one for all the elements, or one per element. By default, it is taken as large,
            and the t-tests become normal.
        confidence_level: The confidence level.
        simultaneous: Whether the ranks hold for all the elements at once (default),
            or for each element alone.
        solver: The solver.

    Returns:
        The leaderboard.

    """
    scores, cov, draws, n_clusters = _estimate(scores, cov, draws, stderr, n_clusters)
    scores = _scores(scores)
    _check_level(confidence_level)

    _check_solver(solver)

    point = scores.to_numpy().astype(np.float64)
    counts = _cluster_counts(n_clusters, scores.index)
    native_counts = None if n_clusters is None else counts.astype(np.uintp).tolist()
    basis: Basis

    if draws is None:
        if stderr is None:
            covariance = _covariance(cov, scores.index)
            basis = "covariance"
        else:
            covariance = np.diag(_stderr(stderr, scores.index) ** 2)
            basis = "summaries"

        missing = np.zeros(len(point))

        if solver == "pyo3":
            (better, n_better, n_worse), low, high = _brzo.rank_covariance(
                point,
                covariance,
                native_counts,
                confidence_level,
                simultaneous,
            )
        else:
            variance = np.diag(covariance)
            # Cameron and Miller (2015), Section VI: Student's t with C - 1 degrees of freedom.
            margin = -stdtrit(counts - 1, (1 - confidence_level) / 2) * np.sqrt(np.clip(variance, 0.0, None))
            low, high = point - margin, point + margin
            better, n_better, n_worse = _clearly_better(
                point,
                np.sqrt(np.clip(variance[:, np.newaxis] + variance[np.newaxis, :] - 2 * covariance, 0.0, None)),
                np.minimum.outer(counts, counts) - 1,
                confidence_level,
                simultaneous=simultaneous,
            )
    else:
        samples = _draws(draws, scores.index)
        basis = "draws"
        _warn_if_few_draws(samples, scores.index, confidence_level)

        if solver == "pyo3":
            (better, n_better, n_worse), low, high, missing = _brzo.rank_draws(
                point,
                samples,
                native_counts,
                confidence_level,
                simultaneous,
            )
        else:
            low, high = _percentiles(samples, confidence_level)
            missing = np.isnan(samples).mean(axis=0)
            present = (~np.isnan(samples)).astype(np.float64)
            # Lumley's survey::degf: the rank of the matrix of resampling weights, here at most the smaller
            # of the numbers of draws and clusters, minus 1.
            better, n_better, n_worse = _clearly_better(
                point,
                _pair_stderr(samples - point),
                np.minimum(np.minimum.outer(counts, counts), present.T @ present) - 1,
                confidence_level,
                simultaneous=simultaneous,
            )

    rank_low = 1 + n_better
    order = np.argsort(-point, kind="stable")
    index = scores.index[order]

    def series(values: npt.ArrayLike, name: str) -> pd.Series:
        return pd.Series(np.asarray(values)[order], index=index, name=name)

    return Leaderboard(
        scores=series(point, "score"),
        low=series(low, "low"),
        high=series(high, "high"),
        rank_low=series(rank_low.astype(np.int64), "rank_low"),
        rank_high=series(len(point) - n_worse.astype(np.int64), "rank_high"),
        tied_with_leader=series(rank_low == 1, "tied_with_leader"),
        missing=series(missing, "missing"),
        better=pd.DataFrame(better[np.ix_(order, order)], index=index, columns=index),
        confidence_level=confidence_level,
        simultaneous=simultaneous,
        basis=basis,
        solver=solver,
    )


def next_pairs(
    board: Leaderboard,
    *,
    top: int,
    index: pd.Index | Collection[Hashable] | None = None,
    size: int = 1,
    random_state: int | np.random.Generator | None = None,
    solver: SolverName = SOLVER,
) -> pd.DataFrame:
    """
    Choose the pairs to compare next, so that the comparisons settle which elements are the top best.

    An element is undecided when its rank interval crosses the border between rank top and top + 1.
    The elements of index missing from the board count against the ranks of the others: with a
    of them, an element can rank as low as rank_high + a, and a missing element anywhere from 1
    to the size of index. Each pair is two different undecided elements drawn uniformly. Racing
    stops comparing a pair once both of its elements are known to be in or out of the top
    (Busa-Fekete et al., 2013); this rule stops once either is. A single undecided element meets
    a uniformly random other element. With no undecided elements, the top is found and no pairs
    come back. Which element is x is random.

    The rank intervals hold for one look at the comparisons, and every round of this rule is another look
    (Armitage et al., 1969). To keep the error over at most K rounds, by the inequality of Bonferroni, rank
    with `confidence_level=1 - 0.05 / K`:

        >>> board = rank_intervals(covariance(bradley_terry, xs, ys, winners), confidence_level=1 - 0.05 / 20)
        >>> next_pairs(board, top=5, index=models, size=10)

    Quote:
        Busa-Fekete, R., Szörényi, B., Cheng, W., Weng, P., Hüllermeier, E.: Top-k Selection based on
        Adaptive Sampling of Noisy Preferences. Proceedings of ICML, 1094--1102 (2013).
        https://proceedings.mlr.press/v28/busa-fekete13.html

        Armitage, P., McPherson, C.K., Rowe, B.C.: Repeated Significance Tests on Accumulating Data.
        Journal of the Royal Statistical Society. Series A 132(2), 235--244 (1969).
        https://doi.org/10.2307/2343787

    Args:
        board: The leaderboard with the rank intervals, such as from `rank_intervals`.
        top: The number of the best elements to find.
        index: All the elements that may be compared, including those missing from the board;
            by default, the elements of the board.
        size: The number of pairs to choose.
        random_state: The random state.
        solver: The solver.

    Returns:
        The table of size pairs with the columns x and y, or of none when the top is found.

    """
    labels = board.rank_low.index
    if index is None:
        index = labels
    elif not isinstance(index, pd.Index):
        index = pd.Index(list(index))
    _check_index(index, labels)
    check_positive("top", top)
    check_positive("size", size)

    _check_solver(solver)

    rank_low = board.rank_low.to_numpy()
    rank_high = board.rank_high.reindex(labels).to_numpy()

    if not ((rank_low >= 1) & (rank_low <= rank_high) & (rank_high <= len(labels))).all():
        msg = f"rank_low and rank_high must satisfy 1 <= rank_low <= rank_high <= {len(labels)}"
        raise ValueError(msg)

    present = index.get_indexer(labels).astype(np.uintp)
    uniforms = np.random.default_rng(random_state).random((size, 2))
    arguments = (len(index), present, rank_low.astype(np.uintp), rank_high.astype(np.uintp), top, uniforms)

    if solver == "pyo3":
        xs, ys = _brzo.next_pairs(*arguments)
    else:
        xs, ys = _choose_pairs(*arguments)

    return pd.DataFrame({"x": index.take(xs), "y": index.take(ys)})


def _check_index(index: pd.Index, labels: pd.Index) -> None:
    if not index.is_unique:
        msg = "index must have unique labels"
        raise ValueError(msg)

    if len(index) < 2:  # noqa: PLR2004
        msg = "index must have at least two elements"
        raise ValueError(msg)

    lost = labels.difference(index, sort=False)

    if len(lost) > 0:
        msg = f"index has no {lost.tolist()}"
        raise ValueError(msg)


def _choose_pairs(
    total: int,
    present: npt.NDArray[np.uintp],
    rank_low: npt.NDArray[np.uintp],
    rank_high: npt.NDArray[np.uintp],
    top: int,
    uniforms: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp]]:
    """Draw a pair per row of uniforms: the first picks x, the second y."""
    low = np.ones(total, dtype=np.uintp)
    high = np.full(total, total, dtype=np.uintp)
    low[present] = rank_low
    high[present] = rank_high + (total - len(present))
    undecided = np.flatnonzero((low <= top) & (top < high))
    xs, ys = [], []

    if len(undecided) > 1:
        for first, second in uniforms:
            i = int(first * len(undecided))
            j = int(second * (len(undecided) - 1))
            j += j >= i
            xs.append(undecided[i])
            ys.append(undecided[j])
    elif len(undecided) == 1:
        for first, second in uniforms:
            x = int(undecided[0])
            y = int(second * (total - 1))
            y += y >= x
            xs.append(x if first < 0.5 else y)  # noqa: PLR2004
            ys.append(y if first < 0.5 else x)  # noqa: PLR2004

    return np.asarray(xs, dtype=np.uintp), np.asarray(ys, dtype=np.uintp)


def leaderboard(
    scores: pd.DataFrame,
    *,
    human: pd.DataFrame | None = None,
    confidence_level: float = 0.95,
    simultaneous: bool = True,
    solver: SolverName = SOLVER,
) -> Leaderboard:
    """
    Rank the models by their mean score on the items, with rank intervals.

    The input is a long table with the columns model, item, and score; an optional cluster column
    groups the items that are not independent (such as the questions about one passage), and an optional
    sample column numbers the repeated runs of a model on an item, which are averaged first.

    For a ratio of sums, such as the corpus word error rate or micro F1, pass the numerator and
    denominator columns instead of score: the model score is the sum of its numerators divided by
    the sum of its denominators, and its uncertainty comes from the delta method.

    The models may be scored on different items; each model is averaged over its own items.
    The covariance of the means is clustered (CR1), and each item is its own cluster unless the
    cluster column says otherwise. Every model is corrected by C/(C-1) with its own number of
    clusters C, as Stata's `mean, vce(cluster)` and Inspect do for one model. The covariance of
    two models is corrected by the geometric mean of their two corrections, which keeps the matrix
    positive semidefinite; we know of no reference that handles models with different numbers of
    clusters, so treat the intervals of such differences with care. The degrees of freedom of the t-tests
    in `rank_intervals` come from the same numbers of clusters.

    When the scores come from a judge, such as an LLM, pass the human scores of a subset of the
    items as `human` to correct the judge with PPI++ (Angelopoulos et al., 2023): the bias of any
    judge vanishes as the human scores grow in number, and the better the judge, the narrower the
    intervals; a useless judge falls back to the human scores alone. The clusters are then counted
    among the items with human scores, and a warning names the models with too few of them. The human
    subset must be a random sample of the items: labelling only the hard or disputed items breaks
    the guarantee, and no code can check this.

    The interval of a model whose scores do not vary, such as when it solves every item, has no width,
    and a warning says that it does not mean certainty.

    Args:
        scores: The long table of scores.
        human: The long table of human scores on a subset of the items, with the columns model, item, and score.
        confidence_level: The confidence level.
        simultaneous: Whether the ranks hold for all the models at once (default), or for each model alone.
        solver: The solver.

    Returns:
        The leaderboard; missing is the share of the items without a score for each model.

    """
    numerator, denominator, clusters = _score_table(scores)
    models = numerator.index

    if human is None:
        point, influence = _ratio(numerator.to_numpy(), denominator.to_numpy(), models)
        counted = numerator
    elif "score" not in scores.columns:
        msg = "judge-corrected scores need the score column, not numerator and denominator"
        raise ValueError(msg)
    else:
        _check_human(scores, human)
        labels = _score_table(human)[0]
        point, influence = _corrected(numerator, labels)
        counted = labels.reindex(index=models, columns=numerator.columns)

    # Angelopoulos et al. (2023), arXiv:2311.01453, Section 2.2: a judge of weight 0 gives the classical estimate
    # from the human scores, so their clusters, not those of the judge, correct the variance.
    n_clusters = int(np.max(clusters)) + 1
    scored = np.zeros((len(point), n_clusters))
    np.add.at(scored.T, clusters, counted.notna().to_numpy().T)
    per_model = (scored > 0).sum(axis=1)

    single = models[per_model < 2]  # noqa: PLR2004

    if len(single) > 0:
        kind = "scores" if human is None else "human scores"
        msg = f"every model needs {kind} in at least two clusters: {single.tolist()}"
        raise ValueError(msg)

    _warn_if_few(per_model, models, clustered="cluster" in scores.columns, human=human is not None)

    # Cameron and Miller (2015), Section II: the influences are summed within clusters, corrected by C / (C - 1).
    sums = np.zeros((len(point), n_clusters))
    np.add.at(sums.T, clusters, influence.T)
    correction = np.sqrt(per_model / (per_model - 1))
    covariance = correction[:, np.newaxis] * (sums @ sums.T) * correction
    constant = np.sqrt(np.diag(covariance)) <= ROUNDING * np.abs(point)

    if constant.any():
        warnings.warn(
            f"the intervals of {models[constant].tolist()} have no width, which does not mean that their scores "
            "are certain: the scores do not vary",
            UserWarning,
            stacklevel=2,
        )

    board = rank_intervals(
        pd.Series(point, index=models, name="score"),
        cov=pd.DataFrame(covariance, index=models, columns=models),
        n_clusters=per_model,
        confidence_level=confidence_level,
        simultaneous=simultaneous,
        solver=solver,
    )

    counts = numerator.notna().sum(axis=1).to_numpy()
    missing = pd.Series(1 - counts / scores["item"].nunique(), index=models, name="missing")

    return dataclasses.replace(board, missing=missing.reindex(board.scores.index))


def _check_human(scores: pd.DataFrame, human: pd.DataFrame) -> None:
    """Check that the human scores are plain scores and agree with the clusters of the judge scores."""
    if _check_table(human) != ["score"]:
        msg = "human needs the score column, not numerator and denominator"
        raise ValueError(msg)

    if "cluster" not in human.columns:
        return

    if "cluster" not in scores.columns:
        msg = "human has a cluster column but scores does not; the clusters come from scores"
        raise ValueError(msg)

    both = pd.concat([scores[["item", "cluster"]], human[["item", "cluster"]]]).dropna(subset=["cluster"])

    if both.groupby("item")["cluster"].nunique().gt(1).any():
        msg = "human puts an item in another cluster than scores"
        raise ValueError(msg)


def _ratio(
    numerator: npt.NDArray[np.float64],
    denominator: npt.NDArray[np.float64],
    models: pd.Index,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the ratio of sums of every model and the influence of every item on it; a mean is a ratio over 1."""
    present = ~np.isnan(numerator)
    few = models[present.sum(axis=1) < 2]  # noqa: PLR2004

    if len(few) > 0:
        msg = f"every model needs scores on at least two items: {few.tolist()}"
        raise ValueError(msg)

    numerator = np.where(present, numerator, 0.0)
    denominator = np.where(present, denominator, 0.0)
    totals = denominator.sum(axis=1)

    if not (totals > 0).all():
        msg = "every model needs a positive sum of denominators"
        raise ValueError(msg)

    # Cochran (1977), Chapter 6: the linearised variance of a ratio comes from the residuals y - R x.
    point = numerator.sum(axis=1) / totals
    return point, (numerator - point[:, np.newaxis] * denominator) / totals[:, np.newaxis]


def _corrected(
    judge: pd.DataFrame,
    human: pd.DataFrame,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the PPI++ mean of every model and the influence of every item on it."""
    unknown = human.index.difference(judge.index).tolist() + human.columns.difference(judge.columns).tolist()

    if unknown:
        msg = f"every human score needs a judge score on the same model and item: {unknown}"
        raise ValueError(msg)

    f = judge.to_numpy(dtype=np.float64)
    y = human.reindex(index=judge.index, columns=judge.columns).to_numpy(dtype=np.float64)
    labelled = ~np.isnan(y)

    if (labelled & np.isnan(f)).any():
        msg = "every human score needs a judge score on the same model and item"
        raise ValueError(msg)

    few = judge.index[labelled.sum(axis=1) < 2]  # noqa: PLR2004

    if len(few) > 0:
        msg = f"every model needs human scores on at least two items: {few.tolist()}"
        raise ValueError(msg)

    unlabelled = ~np.isnan(f) & ~labelled
    point = np.zeros(len(f))
    influence = np.zeros_like(f)

    for m in range(len(f)):
        f_labelled, y_labelled, f_unlabelled = f[m, labelled[m]], y[m, labelled[m]], f[m, unlabelled[m]]
        weight = _judge_weight(y_labelled, f_labelled, f_unlabelled)
        # Angelopoulos et al. (2023), arXiv:2311.01453, Example 6.1: the mean estimate for a given weight.
        rectifier = y_labelled - weight * f_labelled
        point[m] = rectifier.mean()
        influence[m, labelled[m]] = (rectifier - rectifier.mean()) / len(rectifier)

        if len(f_unlabelled) > 0:
            point[m] += weight * f_unlabelled.mean()
            influence[m, unlabelled[m]] = weight * (f_unlabelled - f_unlabelled.mean()) / len(f_unlabelled)

    return point, influence


def _judge_weight(
    y_labelled: npt.NDArray[np.float64],
    f_labelled: npt.NDArray[np.float64],
    f_unlabelled: npt.NDArray[np.float64],
) -> float:
    """Return the PPI++ weight of the judge in [0, 1] that minimises the variance; 0 ignores the judge."""
    variance = float(np.concatenate([f_labelled, f_unlabelled]).var(ddof=1))

    if len(f_unlabelled) == 0 or variance == 0:
        return 0.0

    # Angelopoulos et al. (2023), arXiv:2311.01453, Example 6.1, clipped to [0, 1] as in Section 6.2.
    covariance = float(np.mean((y_labelled - y_labelled.mean()) * (f_labelled - f_labelled.mean())))
    ratio = len(y_labelled) / len(f_unlabelled)
    return float(np.clip(covariance / ((1 + ratio) * variance), 0.0, 1.0))


def _scores(scores: pd.Series[float]) -> pd.Series[float]:
    if not isinstance(scores, pd.Series):
        msg = "scores must be a pandas Series with the element labels as its index"
        raise TypeError(msg)

    if scores.empty:
        msg = "scores must not be empty"
        raise ValueError(msg)

    if not scores.index.is_unique:
        msg = "scores must have unique labels"
        raise ValueError(msg)

    if not np.isfinite(scores.to_numpy(dtype=np.float64)).all():
        msg = "scores must be finite"
        raise ValueError(msg)

    return scores.astype(np.float64)


def _check_level(confidence_level: float) -> None:
    if not 0 < confidence_level < 1:
        msg = "confidence_level must be between 0 and 1"
        raise ValueError(msg)


def _aligned(values: object, index: pd.Index, name: str) -> npt.NDArray[np.float64]:
    if isinstance(values, (pd.Series, pd.DataFrame)):
        labels = values.index if isinstance(values, pd.Series) else values.columns

        if not labels.is_unique or (name == "cov" and not values.index.is_unique):
            msg = f"{name} must have unique labels"
            raise ValueError(msg)
        lost = index.difference(labels)

        if len(lost) > 0:
            msg = f"{name} has no values for {lost.tolist()}"
            raise ValueError(msg)

        if isinstance(values, pd.Series):
            return values.reindex(index).to_numpy(dtype=np.float64)

        if name == "cov":
            lost = index.difference(values.index)

            if len(lost) > 0:
                msg = f"cov has no rows for {lost.tolist()}"
                raise ValueError(msg)

            return values.loc[index, index].to_numpy(dtype=np.float64)

        return values[index].to_numpy(dtype=np.float64)

    return np.asarray(values, dtype=np.float64)


def _covariance(cov: object, index: pd.Index) -> npt.NDArray[np.float64]:
    matrix = _aligned(cov, index, "cov")

    if matrix.shape != (len(index), len(index)):
        msg = f"cov must be {len(index)} x {len(index)}, not {matrix.shape}"
        raise ValueError(msg)

    if not np.isfinite(matrix).all():
        msg = "cov must be finite"
        raise ValueError(msg)

    scale = float(np.abs(matrix).max(initial=0.0))

    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-12 * scale):
        msg = "cov must be symmetric"
        raise ValueError(msg)

    if np.min(np.linalg.eigvalsh(matrix), initial=0.0) < -1e-9 * scale:
        msg = "cov must be positive semi-definite"
        raise ValueError(msg)

    return matrix


def _stderr(stderr: object, index: pd.Index) -> npt.NDArray[np.float64]:
    values = _aligned(stderr, index, "stderr")

    if values.shape != (len(index),):
        msg = f"stderr must have {len(index)} values, not {values.shape}"
        raise ValueError(msg)

    if not (np.isfinite(values).all() and (values > 0).all()):
        msg = "stderr must be finite and positive; a stderr of 0 is not a measurement"
        raise ValueError(msg)

    return values


def _cluster_counts(n_clusters: object, index: pd.Index) -> npt.NDArray[np.float64]:
    """Return the number of clusters of every element, infinite when it is not known."""
    if n_clusters is None:
        return np.full(len(index), np.inf)

    counts = _aligned(n_clusters, index, "n_clusters")

    if counts.shape not in {(), (len(index),)}:
        msg = f"n_clusters must be one number or have {len(index)} values, not {counts.shape}"
        raise ValueError(msg)

    if not (np.isfinite(counts) & (counts >= 2) & (counts == np.floor(counts))).all():  # noqa: PLR2004
        msg = "n_clusters must be whole numbers of at least 2"
        raise ValueError(msg)

    return np.broadcast_to(counts, (len(index),)).copy()


def _draws(draws: object, index: pd.Index) -> npt.NDArray[np.float64]:
    samples = _aligned(draws, index, "draws")

    if samples.ndim != 2 or samples.shape[1] != len(index):  # noqa: PLR2004
        msg = f"draws must be resamples x {len(index)} elements, not {samples.shape}"
        raise ValueError(msg)

    if np.isinf(samples).any():
        msg = "draws must be finite or NaN for missing"
        raise ValueError(msg)

    few = index[(~np.isnan(samples)).sum(axis=0) < 2]  # noqa: PLR2004

    if len(few) > 0:
        msg = f"every element needs at least two draws: {few.tolist()}"
        raise ValueError(msg)

    return samples


def _percentiles(
    samples: npt.NDArray[np.float64],
    confidence_level: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    tail = (1 - confidence_level) / 2
    low = np.full(samples.shape[1], np.nan)
    high = np.full(samples.shape[1], np.nan)

    for j in range(samples.shape[1]):
        column = samples[:, j][~np.isnan(samples[:, j])]

        if len(column) > 0:
            low[j], high[j] = np.quantile(column, [tail, 1 - tail])

    return low, high


def _clearly_better(
    point: npt.NDArray[np.float64],
    stderr: npt.NDArray[np.float64],
    degrees: npt.NDArray[np.float64],
    confidence_level: float,
    *,
    simultaneous: bool,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    Return which element is clearly better than which, and for each element the numbers of better and worse.

    The standard errors and the degrees of freedom are those of the pairwise differences.
    """
    delta = point[:, np.newaxis] - point[np.newaxis, :]
    pairs = ~np.eye(len(point), dtype=np.bool_)

    if simultaneous:
        # Mogstad et al. (2024), Section 3.3: all the ordered pairs form one family for all the ranks at once.
        better = _holm(delta, stderr, degrees, pairs, confidence_level)
        return better, better.sum(axis=0), better.sum(axis=1)

    votes = np.zeros_like(pairs, dtype=np.int64)
    n_better = np.zeros(len(point), dtype=np.int64)
    n_worse = np.zeros(len(point), dtype=np.int64)

    for k in range(len(point)):
        # Mogstad et al. (2024), Section 3.2: the ordered pairs of one element form the family for its rank.
        mine = np.zeros_like(pairs)
        mine[k, :], mine[:, k] = pairs[k, :], pairs[:, k]
        rejected = _holm(delta, stderr, degrees, mine, confidence_level)
        votes += rejected
        n_better[k], n_worse[k] = rejected[:, k].sum(), rejected[k, :].sum()

    return votes == 2, n_better, n_worse  # noqa: PLR2004


def _pair_stderr(deviations: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Return the standard deviation of every pairwise difference over the draws with both elements.

    The sums are exactly rounded (Shewchuk, 1997), as in the Rust core, so that both decide alike;
    a difference that never varies has the standard deviation 0 exactly, whatever the rounding of its mean.
    """
    n = deviations.shape[1]
    stderr = np.zeros((n, n))

    for i in range(n):
        for j in range(i):
            difference = deviations[:, i] - deviations[:, j]
            difference = difference[~np.isnan(difference)]

            if len(difference) < 2:  # noqa: PLR2004
                stderr[i, j] = np.nan
            elif difference.min() < difference.max():
                mean = math.fsum(difference) / len(difference)
                stderr[i, j] = math.sqrt(math.fsum((difference - mean) ** 2) / (len(difference) - 1))

            stderr[j, i] = stderr[i, j]

    return stderr


def _holm(
    delta: npt.NDArray[np.float64],
    stderr: npt.NDArray[np.float64],
    degrees: npt.NDArray[np.float64],
    pairs: npt.NDArray[np.bool_],
    confidence_level: float,
) -> npt.NDArray[np.bool_]:
    """
    Decide in which of the ordered pairs (row better than column) the difference is clearly positive.

    A rejected pair leaves the next steps, but its reverse stays, as it is a hypothesis of its own.
    A difference with a standard error of 0 needs no test, and one without a standard error cannot have it.
    """
    rejected: npt.NDArray[np.bool_] = pairs & (stderr == 0) & (delta > 0)
    active = pairs & (stderr > 0)

    while active.any():
        # Holm (1979): with m hypotheses left, each of them is tested at the level alpha / m.
        level = (1 - confidence_level) / active.sum()
        new = np.zeros_like(active)
        new[active] = delta[active] > -stdtrit(degrees[active], level) * stderr[active]
        # A level above 1/2 would accept a negative difference, but such a difference is no evidence.
        new &= delta > 0

        if not new.any():
            break

        rejected |= new
        active &= ~new

    return rejected


def _score_table(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, npt.NDArray[np.intp]]:
    """
    Return the models x items numerators and denominators, and the cluster code of every item.

    A plain score is a numerator with the denominator 1; repeated samples are averaged; a missing score is NaN.
    """
    columns = _check_table(scores)
    data = scores.dropna(subset=columns)
    models = pd.Index(scores["model"].unique())

    if not np.isfinite(data[columns].to_numpy(dtype=np.float64)).all():
        msg = "scores must be finite; leave out the rows without a score"
        raise ValueError(msg)

    if len(columns) == 2 and (data["denominator"] < 0).any():  # noqa: PLR2004
        msg = "denominators must be non-negative"
        raise ValueError(msg)

    if "cluster" in data.columns:
        labelled = scores.dropna(subset=["cluster"]).groupby("item")["cluster"].nunique().gt(1).any()

        if labelled or data.groupby("item")["cluster"].nunique(dropna=False).gt(1).any():
            msg = "every item must belong to one cluster"
            raise ValueError(msg)

        clusters = data.groupby("item", sort=True)["cluster"].first()
    else:
        items = data["item"].drop_duplicates()
        clusters = pd.Series(items.to_numpy(), index=items.to_numpy()).sort_index()

    codes, _ = pd.factorize(clusters.astype(object))

    if (codes < 0).any():
        msg = "clusters must not be missing"
        raise ValueError(msg)

    if np.max(codes, initial=-1) < 1:
        msg = "scores need at least two items, or two clusters"
        raise ValueError(msg)

    means = data.pivot_table(index="model", columns="item", values=columns, aggfunc="mean", dropna=False)
    rows = means.index.union(models)
    numerator = pd.DataFrame(means[columns[0]]).reindex(index=rows, columns=clusters.index)

    if len(columns) == 2:  # noqa: PLR2004
        denominator = pd.DataFrame(means["denominator"]).reindex(index=rows, columns=clusters.index)
    else:
        denominator = numerator.notna().astype(np.float64).where(numerator.notna())

    return numerator.astype(np.float64), denominator.astype(np.float64), codes.astype(np.intp)


def _check_table(scores: pd.DataFrame) -> list[str]:
    """Return the score columns after checking the shape of the table."""
    if not isinstance(scores, pd.DataFrame):
        msg = "scores must be a pandas DataFrame with the columns model, item, and score"
        raise TypeError(msg)

    ratio = {"numerator", "denominator"} <= set(scores.columns)

    if ratio == ("score" in scores.columns) or not {"model", "item"} <= set(scores.columns):
        msg = "scores needs the columns model, item, and either score or numerator and denominator"
        raise ValueError(msg)

    keys = ["model", "item", "sample"] if "sample" in scores.columns else ["model", "item"]

    if scores[keys].isna().any(axis=None):
        msg = f"the columns {keys} must not have missing values"
        raise ValueError(msg)

    if scores.duplicated(keys).any():
        msg = "several rows have the same model and item; number the repeated runs in a sample column"
        raise ValueError(msg)

    return ["numerator", "denominator"] if ratio else ["score"]


def _warn_if_few(per_model: npt.NDArray[np.intp], models: pd.Index, *, clustered: bool, human: bool) -> None:
    unit, threshold = ("clusters", FEW_CLUSTERS) if clustered else ("items", FEW_ITEMS)
    few = per_model < threshold

    if few.any():
        warnings.warn(
            f"only {np.min(per_model[few])} {unit}{' with human scores' if human else ''} for {models[few].tolist()}; "
            f"with fewer than {threshold}, the intervals can be too narrow",
            UserWarning,
            stacklevel=3,
        )


def _warn_if_few_draws(samples: npt.NDArray[np.float64], index: pd.Index, confidence_level: float) -> None:
    present = (~np.isnan(samples)).sum(axis=0)
    # A percentile interval from B perfect draws covers (B - 1) / (B + 1) of its level on average,
    # so with ten draws beyond the level, it misses at most a fifth more often than it should.
    threshold = max(FEW_DRAWS, math.ceil(round(10 / (1 - confidence_level), 6)))
    few = present < threshold

    if few.any():
        warnings.warn(
            f"only {np.min(present[few])} draws for {index[few].tolist()}; with fewer than {threshold}, "
            "the intervals can be too narrow",
            UserWarning,
            stacklevel=3,
        )
