"""
The Rust core of Evalica.
"""

from typing import Any, Final, SupportsFloat, SupportsIndex

from _typeshed import Incomplete, SupportsGetItem

__all__ = [
    "__version__",
    "alpha",
    "alpha_bootstrap",
    "alpha_confidence_interval",
    "alpha_effective_clusters",
    "average_win_rate",
    "bootstrap",
    "bradley_terry",
    "compared",
    "counting",
    "covariance",
    "eigen",
    "elo",
    "indices",
    "judge_check",
    "leaderboard",
    "linking_clusters",
    "matrices",
    "newman",
    "pagerank",
    "pairwise_scores",
    "rank_covariance",
    "rank_draws",
    "separation",
    "tie_parameter_exists",
    "weakly_linked",
]

__version__: Final[str]
"""
The version of the Rust core.
"""

def alpha(codes: Incomplete, unique_values: Incomplete, distance: str | Incomplete) -> tuple[float, float, float]:
    """
    Returns Krippendorff's alpha with its observed and expected disagreement.
    """

def alpha_bootstrap(
    codes: Incomplete,
    unique_values: Incomplete,
    distance: str | Incomplete,
    groups: Incomplete,
    counts: Incomplete,
) -> tuple[float, float, float, Incomplete]:
    """
    Returns alpha, its observed and expected disagreement, and the alpha of every resample.
    """

def alpha_confidence_interval(
    codes: Incomplete,
    unique_values: Incomplete,
    distance: str | Incomplete,
    clusters: Incomplete,
    confidence_level: SupportsFloat | SupportsIndex,
) -> tuple[float, float, float, float, float, float, int]:
    """
    Returns alpha, its observed and expected disagreement, its standard error, its lower and upper bound,
    and the effective number of clusters.
    """

def alpha_effective_clusters(
    codes: Incomplete,
    unique_values: Incomplete,
    distance: str | Incomplete,
    clusters: Incomplete,
) -> int:
    """
    Returns the effective number of clusters of the units.
    """

def average_win_rate(matrix: Incomplete) -> Incomplete:
    """
    Returns the mean win rate of every element over its opponents.
    """

def bootstrap(
    method: str,
    xs: Incomplete,
    ys: Incomplete,
    winners: Incomplete,
    weights: Incomplete,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    groups: Incomplete,
    counts: Incomplete,
    *,
    tolerance: SupportsFloat | SupportsIndex | None = None,
    limit: SupportsIndex | None = None,
    smoothing: SupportsFloat | SupportsIndex | None = None,
    v_init: SupportsFloat | SupportsIndex | None = None,
    damping: SupportsFloat | SupportsIndex | None = None,
    initial: SupportsFloat | SupportsIndex | None = None,
    base: SupportsFloat | SupportsIndex | None = None,
    scale: SupportsFloat | SupportsIndex | None = None,
    k: SupportsFloat | SupportsIndex | None = None,
) -> tuple[Incomplete, int | None]:
    """
    Returns the scores of every resample, and the iterations of the first fit that did not converge.
    """

def bradley_terry(
    matrix: Incomplete,
    smoothing: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]:
    """
    Returns the Bradley-Terry scores, the number of iterations, and whether they converged.
    """

def compared(
    xs: Incomplete,
    ys: Incomplete,
    winners: Incomplete,
    weights: Incomplete,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
) -> tuple[Incomplete, Incomplete, Incomplete]:
    """
    Returns the weighted wins and ties of the elements that were compared, and which elements those are.
    """

def counting(matrix: Incomplete) -> Incomplete:
    """
    Returns the sum of the wins of every element.
    """

def covariance(
    method: str,
    xs: Incomplete,
    ys: Incomplete,
    winners: Incomplete,
    weights: Incomplete,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    groups: Incomplete,
    *,
    tolerance: SupportsFloat | SupportsIndex | None = None,
    limit: SupportsIndex | None = None,
    smoothing: SupportsFloat | SupportsIndex | None = None,
    v_init: SupportsFloat | SupportsIndex | None = None,
    damping: SupportsFloat | SupportsIndex | None = None,
) -> Incomplete:
    """
    Returns the clustered covariance of the scores, or of their logarithms for Bradley-Terry and Newman.
    """

def eigen(
    matrix: Incomplete,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]:
    """
    Returns the eigenvector scores, the number of iterations, and whether they converged.
    """

def elo(
    xs: Incomplete,
    ys: Incomplete,
    winners: Incomplete,
    weights: Incomplete,
    total: SupportsIndex,
    initial: SupportsFloat | SupportsIndex,
    base: SupportsFloat | SupportsIndex,
    scale: SupportsFloat | SupportsIndex,
    k: SupportsFloat | SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
) -> Incomplete:
    """
    Returns the Elo ratings after all the comparisons in their order.
    """

def indices(indices: Any, total: SupportsIndex) -> Incomplete:
    """
    Converts the indices to an array and checks that they are below `total`.
    """

def judge_check(
    judge: Incomplete,
    humans: Incomplete,
    scoring: str,
    epsilon: SupportsFloat | SupportsIndex,
    q: SupportsFloat | SupportsIndex,
    min_items: SupportsIndex,
) -> tuple[tuple[Incomplete, Incomplete, Incomplete, Incomplete], Incomplete, Incomplete]:
    """
    Returns the items, the advantages of the judge and the human and the p-value of every tested annotator,
    whether the judge replaces them, and the positions of the skipped annotators.
    """

def leaderboard(
    scores: Incomplete,
    denominators: Incomplete | None,
    human: Incomplete | None,
    clusters: Incomplete,
    confidence_level: SupportsFloat | SupportsIndex,
    simultaneous: bool,
) -> tuple[Incomplete, tuple[Incomplete, Incomplete, Incomplete], Incomplete, Incomplete]:
    """
    Returns the scores of the models on the items, their ranks as `rank_covariance` does, and the lower and upper bounds.
    """

def linking_clusters(
    xs: Incomplete,
    ys: Incomplete,
    clusters: Incomplete,
    total: SupportsIndex,
    enough: SupportsIndex,
) -> Incomplete:
    """
    Returns the number of equal clusters worth as much as those that decide the difference of every two elements.
    """

def matrices(
    xs: Incomplete,
    ys: Incomplete,
    winners: Incomplete,
    weights: Incomplete,
    total: SupportsIndex,
) -> tuple[Incomplete, Incomplete]:
    """
    Returns the matrices of wins and of ties.
    """

def newman(
    win_matrix: Incomplete,
    tie_matrix: Incomplete,
    v_init: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, float, int, bool]:
    """
    Returns Newman's scores, the tie parameter, the number of iterations, and whether they converged.
    """

def pagerank(
    matrix: Incomplete,
    damping: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]:
    """
    Returns the `PageRank` scores, the number of iterations, and whether they converged.
    """

def pairwise_scores(scores: Incomplete) -> Incomplete:
    """
    Returns the probability that the row element beats the column element, for every pair of scores.
    """

def rank_covariance(
    scores: Incomplete,
    cov: Incomplete,
    n_clusters: SupportsGetItem[int, SupportsIndex] | None,
    confidence_level: SupportsFloat | SupportsIndex,
    simultaneous: bool,
) -> tuple[tuple[Incomplete, Incomplete, Incomplete], Incomplete, Incomplete]:
    """
    Returns the ranks, as which elements are clearly better than which and how many are better and worse
    than each, and the lower and upper bounds.
    """

def rank_draws(
    scores: Incomplete,
    draws: Incomplete,
    n_clusters: SupportsGetItem[int, SupportsIndex] | None,
    test: str,
    confidence_level: SupportsFloat | SupportsIndex,
    simultaneous: bool,
) -> tuple[tuple[Incomplete, Incomplete, Incomplete], Incomplete, Incomplete, Incomplete]:
    """
    Returns the ranks as `rank_covariance` does, the lower and upper bounds, and the share of missing draws.
    """

def separation(matrix: Incomplete) -> list[list[int]]:
    """
    Returns the groups of elements that never lose to the groups after them; the scores exist with one group.
    """

def tie_parameter_exists(win_matrix: Incomplete, tie_matrix: Incomplete) -> bool:
    """
    Returns whether some cycle of results has more wins than ties, so the tie parameter of tied elements is finite.
    """

def weakly_linked(matrix: Incomplete, smoothing: SupportsFloat | SupportsIndex) -> list[list[int]]:
    """
    Returns the groups of elements that were hardly compared with each other; the scores can be found with one group.
    """
