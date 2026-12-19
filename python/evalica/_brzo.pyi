from typing import Any, Final, SupportsFloat, SupportsIndex

from _typeshed import Incomplete

__all__ = [
    "__version__",
    "alpha",
    "alpha_bootstrap",
    "average_win_rate",
    "bradley_terry",
    "counting",
    "eigen",
    "elo",
    "indices",
    "matrices",
    "newman",
    "pagerank",
    "pairwise_scores",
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
    n_resamples: SupportsIndex,
    random_state: SupportsIndex | None = None,
) -> tuple[float, float, float, Incomplete]: ...
def average_win_rate(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
) -> Incomplete: ...
def bradley_terry(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int]: ...
def counting(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
) -> Incomplete: ...
def eigen(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int]: ...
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
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    v_init: SupportsFloat | SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, float, int]: ...
def pagerank(
    xs: Any,
    ys: Any,
    winners: Any,
    weights: Any,
    total: SupportsIndex,
    damping: SupportsFloat | SupportsIndex,
    win_weight: SupportsFloat | SupportsIndex,
    tie_weight: SupportsFloat | SupportsIndex,
    tolerance: SupportsFloat | SupportsIndex,
    limit: SupportsIndex,
) -> tuple[Incomplete, int]: ...
def pairwise_scores(scores: Any) -> Incomplete: ...
