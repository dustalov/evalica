"""The leaderboards: scores with their intervals and ranks."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtri, stdtrit

from ._clusters import ROUNDING, count_clusters
from ._errors import (
    FewDrawsWarning,
    InsufficientDataError,
    SkewedDrawsWarning,
    SmallSampleWarning,
    ZeroWidthWarning,
)
from ._inputs import (
    FEW_CLUSTERS,
    Table,
    _check_confidence_level,
    as_pandas,
    check_unique,
    warn,
)
from ._rankings import BradleyTerryResult, NewmanResult
from ._solver import SOLVER, _brzo, _check_solver
from ._uncertainty import BootstrapResult, CovarianceResult, float_series

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._solver import SolverName

    _Passes = Callable[[float], npt.NDArray[np.bool_]]
    _Ranks = tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64], npt.NDArray[np.int64]]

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

SKEWED = 1.0
"""
The absolute skewness above which the draws get a warning.

It is a rule of thumb, usually credited to Bulmer (1979, p. 63): above 1, a distribution is highly skewed.
"""


@dataclass(frozen=True, repr=False)
class Leaderboard:
    """
    A ranking with uncertainty, best first.

    Read the scores with low and high; compare the elements with rank_low and rank_high.
    It prints as the table of `to_frame`.

    Attributes:
        scores: The point estimates.
        low: Lower bounds of the per-element intervals, for reading the scores, not for comparing elements.
            They hold for an element chosen before looking; the score of the winner is too high on average.
        high: Upper bounds of the per-element intervals.
        rank_low: The best rank that each element can have; 1 is the best.
        rank_high: The worst rank that each element can have.
        tied_with_leader: Whether no element is clearly better than this one; it does not mean that they are equal.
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

    def __repr__(self) -> str:
        """Return the table as text."""
        return self.to_frame().to_string(max_rows=pd.get_option("display.max_rows"))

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
    draws: pd.DataFrame | Table | npt.ArrayLike | None,
    stderr: pd.Series[float] | npt.ArrayLike | None,
    n_clusters: int | pd.Series[int] | npt.ArrayLike | None,
) -> tuple[
    pd.Series[float],
    pd.DataFrame | npt.ArrayLike | None,
    pd.DataFrame | Table | npt.ArrayLike | None,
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

    clusters = scores.n_clusters

    if isinstance(scores.result, (BradleyTerryResult, NewmanResult)):
        # Bradley and Terry (1952), Davidson (1970): the probabilities depend only on the ratios of the scores.
        return scores.result.scores.transform(np.log), None, scores.distribution.transform(np.log), clusters

    return scores.result.scores, None, scores.distribution, clusters


def rank_intervals(
    scores: pd.Series[float] | BootstrapResult | CovarianceResult,
    *,
    cov: pd.DataFrame | npt.ArrayLike | None = None,
    draws: pd.DataFrame | Table | npt.ArrayLike | None = None,
    stderr: pd.Series[float] | npt.ArrayLike | None = None,
    n_clusters: int | pd.Series[int] | npt.ArrayLike | None = None,
    test: Literal["t", "percentile"] = "t",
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
    1 - confidence_level, whatever the dependence between the tests. The t-tests themselves are approximate,
    and so is this level. Then rank_low is 1 plus the number of
    clearly better elements, and rank_high is the number of elements minus the number of clearly worse ones
    (Mogstad et al., 2024); Bazylik et al. (2024) prove that this holds for any tests with that property,
    and recommend Holm's.

    The t-tests have the number of clusters minus 1 degrees of freedom, as Cameron and Miller (2015) advise for
    clustered standard errors, and MacKinnon et al. (2024) for logistic models such as that of Bradley and Terry. Every
    item or comparison without a cluster is its own. The results of `covariance` and `bootstrap` count for each element
    only the clusters with its comparisons, as Stata does for subpopulations (StataCorp). Two elements with
    different numbers of clusters get the smaller one, which is never too large for separate samples (Mickey and Brown,
    1966). A few large clusters can still give too many claims, and a warning names the elements that have them.
    Draws give at most their number minus 1 degrees of freedom. An element with one cluster has none, so nothing is
    claimed about it, and its interval from a covariance is infinite. A difference whose estimated standard error
    is 0 has no t-test and gives no claim: few data can fail to vary by chance.

    The t-test needs draws whose differences are about normal, and its answer depends on the scale of the scores. When
    the draws are skewed, a warning asks for `test="percentile"`. The p-value is then the share of the draws where
    the first element is not better than the second (Liu and Singh, 1997), with one more draw added to both counts, so
    that it is never 0 (Phipson and Smyth, 2010). Only the order in every draw matters, so logarithms, or any other
    increasing function of the scores, give the same ranks. The percentiles need many draws for many elements: at
    least the number of ordered pairs divided by 1 - confidence_level, such as 1,800 for ten elements at 95%. They do
    not allow for few clusters, so there the t-test is safer.

    Only differences matter to the t-test, so the scores may have any location, as Elo scores do. Bradley-Terry and
    Newman compare the elements by the ratios of their scores, so the results of these methods are ranked and shown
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

        MacKinnon, J.G., Nielsen, M.Ø., Webb, M.D.: Cluster-Robust Jackknife and Bootstrap Inference
        for Logistic Regression Models (2024). https://arxiv.org/abs/2406.00650

        Mickey, M.R., Brown, M.B.: Bounds on the Distribution Functions of the Behrens-Fisher Statistic.
        The Annals of Mathematical Statistics 37(3), 639--642 (1966). https://doi.org/10.1214/aoms/1177699457

        Liu, R.Y., Singh, K.: Notions of Limiting P Values Based on Data Depth and Bootstrap.
        Journal of the American Statistical Association 92(437), 266--277 (1997).
        https://doi.org/10.1080/01621459.1997.10473624

        Phipson, B., Smyth, G.K.: Permutation P-values Should Never Be Zero: Calculating Exact P-values When
        Permutations Are Randomly Drawn. Statistical Applications in Genetics and Molecular Biology 9(1) (2010).
        https://doi.org/10.2202/1544-6115.1585

        StataCorp: Survey Data Reference Manual, Variance estimation for survey data (option dofsubpop).
        https://www.stata.com/manuals/svyvarianceestimation.pdf

    Args:
        scores: The result of `covariance` or `bootstrap`, or the point estimates, one per element.
        cov: The covariance matrix of the scores.
        draws: The bootstrap draws (resamples x elements); the columns of a table are matched by name;
            NaN is a missing draw, and a pair is compared only on the draws where both are present;
            every element needs at least two draws, and a warning names those with too few to be reliable.
        stderr: The standard errors of the scores, taken as independent; positive.
        n_clusters: The number of independent clusters behind cov, draws, or stderr, or of items when they are
            independent: one for all the elements, or one per element. By default, it is taken as large, and
            the t-tests become normal.
        test: The test of every pair from draws: Student's "t" or "percentile".
        confidence_level: The confidence level.
        simultaneous: Whether the ranks hold for all the elements at once (default),
            or for each element alone.
        solver: The solver.

    Returns:
        The leaderboard.

    """
    scores, cov, draws, n_clusters = _estimate(scores, cov, draws, stderr, n_clusters)
    scores = _scores(scores)
    _check_confidence_level(confidence_level)
    _check_test(test, draws)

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
            (better, n_better, n_worse), low, high = _rank_covariance(
                point,
                covariance,
                counts,
                confidence_level,
                simultaneous=simultaneous,
            )
    else:
        samples = _draws(draws, scores.index)
        basis = "draws"

        if test == "percentile":
            _check_percentile(samples, confidence_level, simultaneous=simultaneous)

        _warn_if_few_draws(samples, scores.index, confidence_level)
        warn(skewed_draws(samples, scores.index) if test == "t" else None)

        if solver == "pyo3":
            (better, n_better, n_worse), low, high, missing = _brzo.rank_draws(
                point,
                samples,
                native_counts,
                test,
                confidence_level,
                simultaneous,
            )
        else:
            tail = (1 - confidence_level) / 2
            low, high = np.nanquantile(samples, [tail, 1 - tail], axis=0)
            missing = np.isnan(samples).mean(axis=0)
            present = (~np.isnan(samples)).astype(np.float64)
            # Lumley (2004), doi:10.18637/jss.v009.i08, `degf` of the R package survey: the rank of the matrix of
            # resampling weights, here at most the smaller of the numbers of draws and clusters, minus 1.
            degrees = np.minimum(np.minimum.outer(counts, counts), present.T @ present) - 1
            stderr = _pair_stderr(samples - point, ROUNDING * np.maximum.outer(np.abs(point), np.abs(point)))
            better, n_better, n_worse = _clearly_better(
                point,
                _t_test(point, stderr, degrees) if test == "t" else _percentile_test(samples, stderr, degrees),
                confidence_level,
                simultaneous=simultaneous,
            )

    return _board(
        point,
        low,
        high,
        (better, n_better, n_worse),
        pd.Series(missing, index=scores.index),
        confidence_level,
        simultaneous=simultaneous,
        basis=basis,
        solver=solver,
    )


def _rank_covariance(
    point: npt.NDArray[np.float64],
    covariance: npt.NDArray[np.float64],
    counts: npt.NDArray[np.float64],
    confidence_level: float,
    *,
    simultaneous: bool,
    refused: npt.NDArray[np.bool_] | None = None,
) -> tuple[_Ranks, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return what `_clearly_better` does, but claim nothing about the refused pairs, and the bounds of the scores."""
    stderr = _difference_stderr(covariance)
    # Cameron and Miller (2015), Section VI: Student's t with C - 1 degrees of freedom.
    deviation = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    margin = np.where(counts > 1, -stdtrit(np.maximum(counts - 1, 1), (1 - confidence_level) / 2) * deviation, np.inf)
    ranks = _clearly_better(
        point,
        _t_test(
            point,
            stderr if refused is None else np.where(refused, 0.0, stderr),
            # Mickey and Brown (1966), doi:10.1214/aoms/1177699457: never too large for separate samples.
            np.minimum.outer(counts, counts) - 1,
        ),
        confidence_level,
        simultaneous=simultaneous,
    )
    return ranks, point - margin, point + margin


def _board(
    point: npt.NDArray[np.float64],
    low: npt.NDArray[np.float64],
    high: npt.NDArray[np.float64],
    ranks: _Ranks,
    missing: pd.Series[float],
    confidence_level: float,
    *,
    simultaneous: bool,
    basis: Basis,
    solver: SolverName,
) -> Leaderboard:
    """Return the leaderboard, best first, from what `_clearly_better` returns."""
    better, n_better, n_worse = ranks
    rank_low = 1 + n_better
    order = np.argsort(-point, kind="stable")
    index = missing.index[order]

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


def leaderboard(
    scores: pd.DataFrame | Table,
    *,
    human: pd.DataFrame | Table | None = None,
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
    The covariance of the means is clustered, and each item is its own cluster unless the
    cluster column says otherwise. Every model is corrected by C/(C-1) with its own number of
    clusters C, as Stata's `mean, vce(cluster)` and Inspect do for one model, and the covariance of
    two models by the square roots of both corrections. When all the clusters of a model have equally many
    items, as without clusters, this is the estimator CR2 of Bell and McCaffrey (2002) for the regression of the scores
    on the models. The t-tests have the smaller number of clusters of the two models minus 1 degrees of freedom: these
    are the paired t-test when the models share all the items, and Welch's with a cautious number of degrees
    of freedom (Mickey and Brown, 1966) when they share none. A warning names the models with fewer than 300 items, or
    with fewer than 30 clusters, where uneven clusters count as the smaller number of equal ones that are worth as much
    (Carter et al., 2017; Imbens and Kolesár, 2016).

    The interval of a score is the score plus or minus t standard errors. When every score in the data is 0 or 1 and
    every item is its own cluster, it is the interval of Wilson (1927) for a proportion, one of those that Brown
    et al. (2001) recommend, as the one with t is too narrow near 0 and 1. Low and high are
    pointwise: they do not allow for the choice of the best of several models, whose score is too high on average
    (Andrews et al., 2024).

    A model that solves all of its few items seems to have no variance. So when the scores of a model do not vary and
    it has fewer items, or clusters, than another, the two are not compared. When its human scores do not vary, it is
    not compared at all, as they do not show how well the judge follows them.

    When the scores come from a judge, such as an LLM, pass the human scores of a subset of the
    items as `human` to correct the judge with PPI++ (Angelopoulos et al., 2023): the bias of any
    judge vanishes as the human scores grow in number, and the better the judge, the narrower the
    intervals; a useless judge falls back to the human scores alone. With clusters, this is
    the method of Broska and Howes (2026). The clusters are then counted
    among the items with human scores, and a warning names the models with too few of them. The human
    subset must be a random sample of the items: labelling only the hard or disputed items breaks
    the guarantee, and no code can check this.

    When the scores of a model do not vary, its interval with t has no width, and a warning says that it does not mean
    certainty.

    When the samples are the ratings of several raters, the intervals are for these raters on other items, and do not
    show whether the raters agree; check it first, such as with `alpha`.

    Quote:
        Wilson, E.B.: Probable Inference, the Law of Succession, and Statistical Inference.
        Journal of the American Statistical Association 22(158), 209--212 (1927).
        https://doi.org/10.1080/01621459.1927.10502953

        Brown, L.D., Cai, T.T., DasGupta, A.: Interval Estimation for a Binomial Proportion.
        Statistical Science 16(2), 101--133 (2001). https://doi.org/10.1214/ss/1009213286

        Carter, A.V., Schnepel, K.T., Steigerwald, D.G.: Asymptotic Behavior of a t-Test Robust to Cluster
        Heterogeneity. The Review of Economics and Statistics 99(4), 698--709 (2017).
        https://doi.org/10.1162/REST_a_00639

        Imbens, G.W., Kolesár, M.: Robust Standard Errors in Small Samples: Some Practical Advice.
        The Review of Economics and Statistics 98(4), 701--712 (2016).
        https://doi.org/10.1162/REST_a_00552

        Bell, R.M., McCaffrey, D.F.: Bias Reduction in Standard Errors for Linear Regression with Multi-Stage
        Samples. Survey Methodology 28(2), 169--181 (2002).

        Mickey, M.R., Brown, M.B.: Bounds on the Distribution Functions of the Behrens-Fisher Statistic.
        The Annals of Mathematical Statistics 37(3), 639--642 (1966). https://doi.org/10.1214/aoms/1177699457

        Broska, D., Howes, M.: Cluster-Robust Prediction-Powered Inference (2026). https://arxiv.org/abs/2610.09601

        Andrews, I., Kitagawa, T., McCloskey, A.: Inference on Winners.
        The Quarterly Journal of Economics 139(1), 305--358 (2024). https://doi.org/10.1093/qje/qjad043

    Args:
        scores: The long table of scores, of pandas or a library that converts to it, such as Polars or PyArrow.
        human: The long table of human scores on a subset of the items, with the columns model, item, and score.
        confidence_level: The confidence level.
        simultaneous: Whether the ranks hold for all the models at once (default), or for each model alone.
        solver: The solver.

    Returns:
        The leaderboard; missing is the share of the items without a score for each model.

    """
    _check_confidence_level(confidence_level)
    _check_solver(solver)

    checked = checked_scores(as_pandas(scores), as_pandas(human))
    models = checked.missing.index
    warn(few_items(checked))
    warn(constant_scores(checked))

    if solver == "pyo3":
        point, ranks, low, high = _brzo.leaderboard(
            checked.numerator,
            checked.denominator,
            checked.human,
            checked.clusters.astype(np.uintp),
            confidence_level,
            simultaneous,
        )
    else:
        point, covariance = _estimated(checked)
        ranks, low, high = _rank_covariance(
            _scores(pd.Series(point, index=models)).to_numpy().astype(np.float64),
            _covariance(covariance, models),
            _cluster_counts(checked.per_model, models),
            confidence_level,
            simultaneous=simultaneous,
            refused=_refused(checked, np.diag(covariance)),
        )

        if checked.proportions:
            low, high = _wilson(point, checked.per_model, confidence_level)

    return _board(
        point,
        low,
        high,
        ranks,
        checked.missing,
        confidence_level,
        simultaneous=simultaneous,
        basis="covariance",
        solver=solver,
    )


@dataclass(frozen=True)
class CheckedScores:
    """
    The checked scores with all that a leaderboard needs of them.

    Attributes:
        numerator: The models x items scores, or numerators, with NaN for a missing score.
        denominator: The models x items denominators, or nothing for plain scores.
        human: The models x items human scores, or nothing.
        ratios: The ratios whose sum is the score.
        clusters: The code of the cluster of every item.
        clustered: Whether the clusters were given, or every item is its own.
        per_model: The number of clusters of every model.
        effective: The effective number of clusters of every model.
        proportions: Whether the scores are proportions of independent items: every item is 0 or 1 and its own cluster.
        missing: The share of the items without a score of every model, by its label.

    """

    numerator: npt.NDArray[np.float64]
    denominator: npt.NDArray[np.float64] | None
    human: npt.NDArray[np.float64] | None
    ratios: list[_Ratio]
    clusters: npt.NDArray[np.intp]
    clustered: bool
    per_model: npt.NDArray[np.intp]
    effective: npt.NDArray[np.intp]
    proportions: bool
    missing: pd.Series[float]


def checked_scores(scores: pd.DataFrame, human: pd.DataFrame | None) -> CheckedScores:
    """
    Check the scores and return what a leaderboard needs of them.

    Args:
        scores: The long table of scores.
        human: The long table of human scores on a subset of the items, or nothing.

    Returns:
        The checked scores.

    """
    table, sizes, clusters = _score_table(scores)
    models = table.index
    numerator, denominator = table.to_numpy(), sizes.to_numpy()
    aligned = None

    if human is None:
        ratios = [_ratio(numerator, denominator, models)]
    elif "score" not in scores.columns:
        msg = "judge-corrected scores need the score column, not numerator and denominator"
        raise ValueError(msg)
    else:
        _check_human(scores, human)
        aligned = _aligned_human(table, _score_table(human)[0])
        ratios = _corrected(numerator, aligned, models)

    # Angelopoulos et al. (2023), arXiv:2311.01453, Section 2.2: a judge of weight 0 gives the classical estimate
    # from the human scores, so their clusters, not those of the judge, correct the variance.
    per_model, effective = ratios[0].count_clusters(clusters)
    single = models[per_model < 2]  # noqa: PLR2004

    if len(single) > 0:
        kind = "scores" if human is None else "human scores"
        msg = f"every model needs {kind} in at least two clusters: {single.tolist()}"
        raise InsufficientDataError(msg)

    counts = table.notna().sum(axis=1).to_numpy()
    plain = human is None and "score" in scores.columns and len(np.unique(clusters)) == len(clusters)
    return CheckedScores(
        numerator=numerator,
        denominator=None if "score" in scores.columns else denominator,
        human=aligned,
        ratios=ratios,
        clusters=clusters,
        clustered="cluster" in scores.columns,
        per_model=per_model,
        effective=effective,
        proportions=plain and bool(np.isin(numerator[~np.isnan(numerator)], (0, 1)).all()),
        missing=float_series(1 - counts / scores["item"].nunique(), models, "missing"),
    )


def constant_scores(checked: CheckedScores) -> ZeroWidthWarning | None:
    """Return a warning when the scores of some models do not vary, so that their intervals have no width."""
    if checked.proportions:
        return None

    point, covariance = _estimated(checked)
    constant = checked.missing.index[np.sqrt(np.diag(covariance)) <= ROUNDING * np.abs(point)]
    return ZeroWidthWarning("the scores do not vary", constant.tolist()) if len(constant) > 0 else None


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


@dataclass(frozen=True)
class _Ratio:
    """
    The ratio of two sums over the items for every model; a mean has the denominators 1.

    Attributes:
        numerator: The models x items numerators, 0 where the model has no score.
        denominator: The models x items denominators, 0 where the model has no score.

    """

    numerator: npt.NDArray[np.float64]
    denominator: npt.NDArray[np.float64]

    def count_clusters(self, clusters: npt.NDArray[np.intp]) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        """Return the number of clusters of every model, and their effective number for the sizes in denominators."""
        models, items = np.nonzero(self.denominator)
        sizes, amounts = self.denominator[models, items], self.numerator[models, items]
        return count_clusters(models, clusters[items], sizes, amounts, len(self.denominator))


def _ratio(
    numerator: npt.NDArray[np.float64],
    denominator: npt.NDArray[np.float64],
    models: pd.Index,
) -> _Ratio:
    """Return the ratio of the scores of every model after checking that each has enough of them."""
    present = ~np.isnan(numerator)
    few = models[present.sum(axis=1) < 2]  # noqa: PLR2004

    if len(few) > 0:
        msg = f"every model needs scores on at least two items: {few.tolist()}"
        raise InsufficientDataError(msg)

    numerator = np.where(present, numerator, 0.0)
    denominator = np.where(present, denominator, 0.0)

    if not (denominator.sum(axis=1) > 0).all():
        msg = "every model needs a positive sum of denominators"
        raise ValueError(msg)

    return _Ratio(numerator, denominator)


def _residuals(values: npt.NDArray[np.float64], fitted: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the values less the fitted ones, or 0 when only a rounding error, which is not data, is left."""
    residuals = values - fitted
    rounding = np.abs(residuals) <= ROUNDING * np.maximum(np.abs(values), np.abs(fitted))
    return np.where(rounding, 0.0, residuals)


def _estimated(checked: CheckedScores) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Return the sums of the ratios of every model with their clustered covariance.

    A ratio without items, such as that of the judge when humans scored every item, adds nothing.
    """
    n_models = len(checked.per_model)
    point, sums = np.zeros(n_models), np.zeros((n_models, int(np.max(checked.clusters)) + 1))

    for ratio in checked.ratios:
        totals = ratio.denominator.sum(axis=1)
        totals = np.where(totals > 0, totals, 1.0)
        part = ratio.numerator.sum(axis=1) / totals
        # Cochran (1977), Chapter 6: the linearised variance of a ratio comes from the residuals y - R x.
        influence = _residuals(ratio.numerator, part[:, np.newaxis] * ratio.denominator) / totals[:, np.newaxis]
        np.add.at(sums.T, checked.clusters, influence.T)
        point += part

    # Cameron and Miller (2015), Section II: the influences are summed within clusters, corrected by C / (C - 1);
    # Bell and McCaffrey (2002): with clusters of m items out of n, the residuals are divided by sqrt(1 - m / n).
    correction = np.sqrt(checked.per_model / (checked.per_model - 1))
    return point, correction[:, np.newaxis] * (sums @ sums.T) * correction


def _refused(checked: CheckedScores, variance: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """Return the pairs that are not compared, as the scores of one model do not vary and are fewer, or from humans."""
    fixed = (variance <= 0)[:, np.newaxis]

    if checked.human is None:
        fixed = fixed & (checked.per_model[:, np.newaxis] < checked.per_model)

    refused: npt.NDArray[np.bool_] = fixed | fixed.T
    return refused


def _wilson(
    share: npt.NDArray[np.float64],
    n: npt.NDArray[np.intp],
    confidence_level: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Return the bounds of the interval of Wilson (1927) for every share of successes among n items.

    The bounds are clipped, as rounding errors can put them on the wrong side of the share or outside of [0, 1].
    """
    square = float(ndtri((1 - confidence_level) / 2)) ** 2
    # Brown et al. (2001), the Wilson interval, doi:10.1214/ss/1009213286.
    centre = (share + square / (2 * n)) / (1 + square / n)
    margin = np.sqrt(square * share * (1 - share) / n + (square / (2 * n)) ** 2) / (1 + square / n)
    return np.clip(centre - margin, 0, share), np.clip(centre + margin, share, 1)


def _aligned_human(judge: pd.DataFrame, human: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return the human scores on the models and the items of the judge, with NaN for a missing score."""
    unknown = human.index.difference(judge.index).tolist() + human.columns.difference(judge.columns).tolist()

    if unknown:
        msg = f"every human score needs a judge score on the same model and item: {unknown}"
        raise ValueError(msg)

    return human.reindex(index=judge.index, columns=judge.columns).to_numpy(dtype=np.float64)


def _corrected(f: npt.NDArray[np.float64], y: npt.NDArray[np.float64], models: pd.Index) -> list[_Ratio]:
    """Return the two means of PPI++ for every model: of the human scores less the judge's, and of the judge scores."""
    labelled = ~np.isnan(y)

    if (labelled & np.isnan(f)).any():
        msg = "every human score needs a judge score on the same model and item"
        raise ValueError(msg)

    few = models[labelled.sum(axis=1) < 2]  # noqa: PLR2004

    if len(few) > 0:
        msg = f"every model needs human scores on at least two items: {few.tolist()}"
        raise InsufficientDataError(msg)

    unlabelled = ~np.isnan(f) & ~labelled
    weight = np.array([_judge_weight(y[m, labelled[m]], f[m, labelled[m]], f[m, unlabelled[m]]) for m in range(len(f))])

    # Angelopoulos et al. (2023), arXiv:2311.01453, Example 6.1: the mean estimate for a given weight.
    judged = weight[:, np.newaxis] * np.nan_to_num(f)
    return [
        _Ratio(np.where(labelled, _residuals(np.nan_to_num(y), judged), 0.0), labelled.astype(np.float64)),
        _Ratio(np.where(unlabelled, judged, 0.0), unlabelled.astype(np.float64)),
    ]


def _judge_weight(
    y_labelled: npt.NDArray[np.float64],
    f_labelled: npt.NDArray[np.float64],
    f_unlabelled: npt.NDArray[np.float64],
) -> float:
    """Return the PPI++ weight of the judge in [0, 1] that minimises the variance; 0 ignores the judge."""
    judged = np.concatenate([f_labelled, f_unlabelled])
    variance = float(judged.var(ddof=1))

    if len(f_unlabelled) == 0 or math.sqrt(variance) <= ROUNDING * np.max(np.abs(judged)):
        return 0.0

    # Angelopoulos et al. (2023), arXiv:2311.01453, Example 6.1, clipped to [0, 1] as in Section 6.2.
    covariance = float(np.cov(y_labelled, f_labelled, ddof=0)[0, 1])
    ratio = len(y_labelled) / len(f_unlabelled)
    return float(np.clip(covariance / ((1 + ratio) * variance), 0.0, 1.0))


def _scores(scores: pd.Series[float]) -> pd.Series[float]:
    if not isinstance(scores, pd.Series):
        msg = "scores must be a pandas Series with the element labels as its index"
        raise TypeError(msg)

    if scores.empty:
        msg = "scores must not be empty"
        raise ValueError(msg)

    check_unique(scores.index, "scores")

    if not np.isfinite(scores.to_numpy(dtype=np.float64)).all():
        msg = "scores must be finite"
        raise ValueError(msg)

    return scores.astype(np.float64)


def _aligned(values: object, index: pd.Index, name: str) -> npt.NDArray[np.float64]:
    values = as_pandas(values)

    if isinstance(values, (pd.Series, pd.DataFrame)):
        labels = values.index if isinstance(values, pd.Series) else values.columns

        square = isinstance(values, pd.DataFrame) and name == "cov"

        check_unique(labels, name)

        if square:
            check_unique(values.index, name)

        lost = index.difference(labels)

        if len(lost) > 0:
            msg = f"{name} has no values for {lost.tolist()}"
            raise ValueError(msg)

        if isinstance(values, pd.Series):
            return values.reindex(index).to_numpy(dtype=np.float64)

        if square:
            lost = index.difference(values.index)

            if len(lost) > 0:
                msg = f"{name} has no rows for {lost.tolist()}"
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
    """Return the number of clusters of every element, infinite when not known."""
    n = len(index)

    if n_clusters is None:
        return np.full(n, np.inf)

    counts = _aligned(n_clusters, index, "n_clusters")

    if counts.shape not in {(), (n,)}:
        msg = f"n_clusters must be one number, or have {n} values, not {counts.shape}"
        raise ValueError(msg)

    if not (np.isfinite(counts) & (counts >= 1) & (counts == np.floor(counts))).all():
        msg = "n_clusters must be whole numbers of at least 1"
        raise ValueError(msg)

    return np.broadcast_to(counts, (n,))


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


def _check_test(test: str, draws: object) -> None:
    if test not in ("t", "percentile"):
        msg = "test must be 't' or 'percentile'"
        raise ValueError(msg)

    if test == "percentile" and draws is None:
        msg = "the percentile test needs draws"
        raise ValueError(msg)


def _check_percentile(samples: npt.NDArray[np.float64], confidence_level: float, *, simultaneous: bool) -> None:
    """Raise an error if even the smallest p-value of the percentile test could not pass the correction of Holm."""
    n_draws, n = samples.shape
    pairs = (n if simultaneous else 2) * (n - 1)
    needed = math.ceil(round(pairs / (1 - confidence_level), 6))

    if n_draws < needed:
        msg = f"the percentile test of {n} elements needs at least {needed} draws, not {n_draws}"
        raise InsufficientDataError(msg)


def _t_test(
    point: npt.NDArray[np.float64],
    stderr: npt.NDArray[np.float64],
    degrees: npt.NDArray[np.float64],
) -> _Passes:
    """Return which ordered pairs pass the one-sided t-test at a level; only those with a standard error have one."""
    delta = point[:, np.newaxis] - point[np.newaxis, :]
    tested = (stderr > 0) & (degrees > 0)

    def passes(level: float) -> npt.NDArray[np.bool_]:
        passed = np.zeros_like(tested)
        passed[tested] = delta[tested] > -stdtrit(degrees[tested], level) * stderr[tested]
        return passed

    return passes


def _percentile_test(
    samples: npt.NDArray[np.float64],
    stderr: npt.NDArray[np.float64],
    degrees: npt.NDArray[np.float64],
) -> _Passes:
    """Return which ordered pairs pass the percentile test at a level; the same pairs have one as with the t-test."""
    present = (~np.isnan(samples)).astype(np.float64)
    not_better = np.array([(samples[:, [i]] <= samples).sum(axis=0) for i in range(samples.shape[1])])
    # Liu and Singh (1997), doi:10.1080/01621459.1997.10473624: one tail of the two-sided 2 min(p, 1 - p), where p is
    # the share of the draws on the side of the hypothesis.
    # Phipson and Smyth (2010), doi:10.2202/1544-6115.1585: (b + 1) / (m + 1) for m random draws.
    p_values = (not_better + 1) / (present.T @ present + 1)
    tested = (stderr > 0) & (degrees > 0)
    return lambda level: tested & (p_values <= level)


def _clearly_better(
    point: npt.NDArray[np.float64],
    passes: _Passes,
    confidence_level: float,
    *,
    simultaneous: bool,
) -> _Ranks:
    """
    Return which element is clearly better than which, and for each element the numbers of better and worse.

    A difference without degrees of freedom or a standard error, or with an estimate of 0, has no test: few data can
    fail to vary by chance.
    """
    delta = point[:, np.newaxis] - point[np.newaxis, :]
    pairs = ~np.eye(len(point), dtype=np.bool_)

    if simultaneous:
        # Mogstad et al. (2024), Section 3.3: all the ordered pairs form one family for all the ranks at once.
        better = _holm(delta, passes, pairs, confidence_level)
        return better, better.sum(axis=0), better.sum(axis=1)

    votes = np.zeros_like(pairs, dtype=np.int64)
    n_better = np.zeros(len(point), dtype=np.int64)
    n_worse = np.zeros(len(point), dtype=np.int64)

    for k in range(len(point)):
        # Mogstad et al. (2024), Section 3.2: the ordered pairs of one element form the family for its rank.
        mine = np.zeros_like(pairs)
        mine[k, :], mine[:, k] = pairs[k, :], pairs[:, k]
        rejected = _holm(delta, passes, mine, confidence_level)
        votes += rejected
        n_better[k], n_worse[k] = rejected[:, k].sum(), rejected[k, :].sum()

    return votes == 2, n_better, n_worse  # noqa: PLR2004


def _difference_stderr(covariance: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the standard error of every pairwise difference, or 0 when only rounding errors are left of it."""
    variance = np.diag(covariance)
    sums = variance[:, np.newaxis] + variance[np.newaxis, :]
    squares = sums - 2 * covariance
    stderr: npt.NDArray[np.float64] = np.sqrt(np.where(squares > ROUNDING * sums, squares, 0.0))
    return stderr


def _pair_stderr(
    deviations: npt.NDArray[np.float64],
    rounding: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Return the standard deviation of every pairwise difference over the draws with both elements.

    The sums are exactly rounded (Shewchuk, 1997), as in the Rust core, so that both decide alike;
    a difference that varies no more than its `rounding` has the standard deviation 0.
    """
    n = deviations.shape[1]
    stderr = np.zeros((n, n))

    for i in range(n):
        for j in range(i):
            difference = deviations[:, i] - deviations[:, j]
            difference = difference[~np.isnan(difference)]

            if len(difference) < 2:  # noqa: PLR2004
                stderr[i, j] = np.nan
            elif difference.max() - difference.min() > rounding[i, j]:
                mean = math.fsum(difference) / len(difference)
                stderr[i, j] = math.sqrt(math.fsum((difference - mean) ** 2) / (len(difference) - 1))

            stderr[j, i] = stderr[i, j]

    return stderr


def _holm(
    delta: npt.NDArray[np.float64],
    passes: _Passes,
    pairs: npt.NDArray[np.bool_],
    confidence_level: float,
) -> npt.NDArray[np.bool_]:
    """
    Decide in which of the ordered pairs (row better than column) the difference is clearly positive.

    A rejected pair leaves the next steps, but its reverse stays, as it is a hypothesis of its own.
    A pair without a test stays in the family, as Holm's correction counts the hypotheses before the data.
    At a level above 1/2, the test would accept a negative difference, which is no evidence, so none is accepted.
    """
    rejected: npt.NDArray[np.bool_] = np.zeros_like(pairs)
    active = pairs.copy()

    while active.any():
        # Holm (1979): with m hypotheses left, each of them is tested at the level alpha / m.
        level = (1 - confidence_level) / active.sum()
        new = active & passes(level) & (delta > 0)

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

    for name in columns:
        _check_numbers(data[name], name)

    data = data.astype(dict.fromkeys(columns, np.float64))

    if not np.isfinite(data[columns].to_numpy()).all():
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
        raise InsufficientDataError(msg)

    means = data.pivot_table(index="model", columns="item", values=columns, aggfunc="mean", dropna=False)
    rows = means.index.union(models)
    numerator = pd.DataFrame(means[columns[0]]).reindex(index=rows, columns=clusters.index)

    if len(columns) == 2:  # noqa: PLR2004
        denominator = pd.DataFrame(means["denominator"]).reindex(index=rows, columns=clusters.index)
    else:
        denominator = numerator.notna().astype(np.float64).where(numerator.notna())

    return numerator.astype(np.float64), denominator.astype(np.float64), codes.astype(np.intp)


def _check_numbers(values: pd.Series, name: str) -> None:
    """Check that the values are numbers or booleans; strings that look like numbers are not."""
    if pd.api.types.is_numeric_dtype(values):
        return

    others = [value for value in values if not isinstance(value, (numbers.Real, Decimal, np.bool_))]

    if others:
        msg = (
            f"{name} must hold numbers, not {others[0]!r}; map grades to numbers, such as 1 for correct and 0 for wrong"
        )
        raise ValueError(msg)


def _check_table(scores: pd.DataFrame) -> list[str]:
    """Return the score columns after checking the shape of the table."""
    if not isinstance(scores, pd.DataFrame):
        msg = "scores must be a table, such as a pandas DataFrame, with the columns model, item, and score"
        raise TypeError(msg)

    ratio = {"numerator", "denominator"} <= set(scores.columns)

    if ratio == ("score" in scores.columns) or not {"model", "item"} <= set(scores.columns):
        msg = (
            "scores needs the columns model, item, and either score or numerator and denominator, "
            f"not {scores.columns.tolist()}; pandas.melt turns a wide table into a long one"
        )
        raise ValueError(msg)

    keys = ["model", "item", "sample"] if "sample" in scores.columns else ["model", "item"]

    if scores[keys].isna().any(axis=None):
        msg = f"the columns {keys} must not have missing values"
        raise ValueError(msg)

    if scores.duplicated(keys).any():
        msg = "several rows have the same model and item; number the repeated runs in a sample column"
        raise ValueError(msg)

    return ["numerator", "denominator"] if ratio else ["score"]


def few_items(checked: CheckedScores) -> SmallSampleWarning | None:
    """Return a warning when some models have too few items, or effective clusters of them."""
    effective = checked.effective
    unit, threshold = ("clusters", FEW_CLUSTERS) if checked.clustered else ("items", FEW_ITEMS)
    few = effective < threshold

    if not few.any():
        return None

    uneven = "effective " if (effective < checked.per_model)[few].any() else ""
    counted = f"{uneven}{unit}{'' if checked.human is None else ' with human scores'}"
    return SmallSampleWarning(int(np.min(effective[few])), threshold, counted, checked.missing.index[few].tolist())


def skewed_draws(samples: npt.NDArray[np.float64], index: pd.Index) -> SkewedDrawsWarning | None:
    """
    Return a warning when the draws of some elements are too skewed for a t-test.

    The skewness is the third standardized moment. With fewer draws than `FEW_DRAWS`, it says little.
    """
    skewed = []

    for label, column in zip(index.tolist(), samples.T, strict=True):
        draws = column[~np.isnan(column)]
        scaled = draws / (np.max(np.abs(draws)) or 1.0)

        if len(draws) >= FEW_DRAWS and np.ptp(scaled) > ROUNDING:
            deviations = scaled - scaled.mean()
            deviations /= np.max(np.abs(deviations))

            if abs(np.mean(deviations**3)) > SKEWED * np.mean(deviations**2) ** 1.5:
                skewed.append(label)

    return SkewedDrawsWarning(skewed) if skewed else None


def _warn_if_few_draws(samples: npt.NDArray[np.float64], index: pd.Index, confidence_level: float) -> None:
    """
    Warn when some elements have too few draws for their percentile intervals.

    An interval from B perfect draws covers (B - 1) / (B + 1) of its level on average, so with ten draws beyond the
    level, a rule of thumb, it misses at most a fifth more often than it should.
    """
    present = (~np.isnan(samples)).sum(axis=0)
    threshold = max(FEW_DRAWS, math.ceil(round(10 / (1 - confidence_level), 6)))
    few = present < threshold

    if few.any():
        warn(FewDrawsWarning(int(np.min(present[few])), threshold, index[few].tolist()))
