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
    "clearly_better",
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
    "rank_draws",
    "separation",
]

__version__: Final[str]
"""
The version of Evalica Brzo module.
"""

def alpha(codes: Any, unique_values: Any, distance: Any) -> tuple[float, float, float]: ...
def alpha_bootstrap(
    codes: Any,
    unique_values: Any,
    distance: Any,
    groups: Any,
    counts: Any,
) -> tuple[float, float, float, Incomplete]: ...
def alpha_confidence_interval(
    codes: Any,
    unique_values: Any,
    distance: Any,
    clusters: Any,
    confidence_level: SupportsFloat | SupportsIndex,
) -> tuple[float, float, float, float, float, float]: ...
def average_win_rate(matrix: Any) -> Incomplete: ...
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
) -> tuple[Incomplete, int | None]: ...
def bradley_terry(
    matrix: Any,
    smoothing: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]: ...
def clearly_better(
    scores: Any,
    deviations: Any,
    pair_variance: Any | None,
    confidence_level: SupportsFloat | SupportsIndex,
    simultaneous: bool,
) -> tuple[Incomplete, Incomplete, Incomplete]: ...
def compared(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
) -> tuple[Incomplete, Incomplete, Incomplete]: ...
def counting(matrix: Any) -> Incomplete: ...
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
) -> Incomplete: ...
def eigen(
    matrix: Any,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]: ...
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
) -> Incomplete: ...
def indices(indices: Any, total: SupportsIndex) -> Incomplete: ...
def matrices(xs: Any, ys: Any, winners: Any, weights: Any, total: SupportsIndex) -> tuple[Incomplete, Incomplete]: ...
def newman(
    win_matrix: Any,
    tie_matrix: Any,
    v_init: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, float, int, bool]: ...
def next_pairs(
    total: SupportsIndex,
    present: Any,
    rank_low: Any,
    rank_high: Any,
    top: SupportsIndex,
    uniforms: Any,
) -> tuple[Incomplete, Incomplete]: ...
def pagerank(
    matrix: Any,
    damping: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int, bool]: ...
def pairwise_scores(scores: Any) -> Incomplete: ...
def rank_draws(
    scores: Any,
    draws: Any,
    confidence_level: SupportsFloat | SupportsIndex,
    simultaneous: bool,
) -> tuple[tuple[Incomplete, Incomplete, Incomplete], Incomplete, Incomplete, Incomplete]: ...
def separation(matrix: Any) -> list[list[int]]: ...
