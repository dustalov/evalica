"""
The Rust core of Evalica.
"""

from typing import Any, Final, SupportsFloat, SupportsIndex

from _typeshed import Incomplete

__all__ = [
    "__version__",
    "alpha",
    "alpha_bootstrap",
    "alpha_confidence_interval",
    "average_win_rate",
    "bootstrap",
    "bradley_terry",
    "compared",
    "counting",
    "covariance",
    "eigen",
    "elo",
    "indices",
    "matrices",
    "newman",
    "next_pairs",
    "pagerank",
    "pairwise_scores",
    "rank_covariance",
    "rank_draws",
    "separation",
]

__version__: Final[str]
"""
The version of the Rust core.
"""

def alpha(codes: Any, unique_values: Any, distance: Any) -> tuple[float, float, float]:
    """
    Returns Krippendorff's alpha with its observed and expected disagreement.
    """

def alpha_bootstrap(
    codes: Any,
    unique_values: Any,
    distance: Any,
    groups: Any,
    counts: Any,
) -> tuple[float, float, float, Incomplete]:
    """
    Returns alpha, its observed and expected disagreement, and the alpha of every resample.
    """

def alpha_confidence_interval(
    codes: Any,
    unique_values: Any,
    distance: Any,
    clusters: Any,
    confidence_level: SupportsFloat | SupportsIndex,
) -> tuple[float, float, float, float, float, float]:
    """
    Returns alpha, its observed and expected disagreement, its standard error, and its lower and upper bound.
    """

def average_win_rate(matrix: Any) -> Incomplete:
    """
    Returns the mean win rate of every element over its opponents.
    """

def bootstrap(
    method: str,
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    groups: Any,
    counts: Any,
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
    matrix: Any,
    smoothing: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]:
    """
    Returns the Bradley-Terry scores, the number of iterations, and whether they converged.
    """

def compared(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
) -> tuple[Incomplete, Incomplete, Incomplete]:
    """
    Returns the weighted wins and ties of the elements that were compared, and which elements those are.
    """

def counting(matrix: Any) -> Incomplete:
    """
    Returns the sum of the wins of every element.
    """

def covariance(
    method: str,
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    groups: Any,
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

def eigen(matrix: Any, tolerance: SupportsFloat | SupportsIndex, limit: SupportsIndex) -> tuple[Incomplete, int, bool]:
    """
    Returns the eigenvector scores, the number of iterations, and whether they converged.
    """

def elo(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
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

def matrices(xs: Any, ys: Any, winners: Any, weights: Any, total: SupportsIndex) -> tuple[Incomplete, Incomplete]:
    """
    Returns the matrices of wins and of ties.
    """

def newman(
    win_matrix: Any,
    tie_matrix: Any,
    v_init: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, float, int, bool]:
    """
    Returns Newman's scores, the tie parameter, the number of iterations, and whether they converged.
    """

def next_pairs(
    total: SupportsIndex,
    present: Any,
    rank_low: Any,
    rank_high: Any,
    top: SupportsIndex,
    uniforms: Any,
) -> tuple[Incomplete, Incomplete]:
    """
    Returns the pairs of elements to compare next.
    """

def pagerank(
    matrix: Any,
    damping: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]:
    """
    Returns the `PageRank` scores, the number of iterations, and whether they converged.
    """

def pairwise_scores(scores: Any) -> Incomplete:
    """
    Returns the probability that the row element beats the column element, for every pair of scores.
    """

def rank_covariance(
    scores: Any,
    cov: Any,
    n_clusters: Any | None,
    confidence_level: SupportsFloat | SupportsIndex,
    simultaneous: bool,
) -> tuple[tuple[Incomplete, Incomplete, Incomplete], Incomplete, Incomplete]:
    """
    Returns the ranks, as which elements are clearly better than which and how many are better and worse
    than each, and the lower and upper bounds.
    """

def rank_draws(
    scores: Any,
    draws: Any,
    n_clusters: Any | None,
    confidence_level: SupportsFloat | SupportsIndex,
    simultaneous: bool,
) -> tuple[tuple[Incomplete, Incomplete, Incomplete], Incomplete, Incomplete, Incomplete]:
    """
    Returns the ranks as `rank_covariance` does, the lower and upper bounds, and the share of missing draws.
    """

def separation(matrix: Any) -> list[list[int]]:
    """
    Returns the groups of elements that never lose to the groups after them; the scores exist with one group.
    """
