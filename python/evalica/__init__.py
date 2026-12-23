"""Evalica, your favourite evaluation toolkit."""

from __future__ import annotations

import functools
import inspect
import math
import numbers
import os
import sys
import warnings
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, runtime_checkable

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtr, ndtri

__version__ = "0.6.0rc2"
"""The version of Evalica."""


class Winner(IntEnum):
    """The outcome of the pairwise comparison."""

    Draw = 0
    """There is a tie."""

    X = 1
    """The first element won."""

    Y = 2
    """The second element won."""


class LengthMismatchError(ValueError):
    """The dataset dimensions mismatched."""


class WeightError(ValueError):
    """The weights are negative, not finite, or overflow when summed."""


class ScoresUndefinedError(ValueError):
    """The scores do not exist for the given comparisons."""


class ScoreRangeError(ScoresUndefinedError):
    """The scores do not fit in floating-point numbers."""


class SolverError(RuntimeError):
    """The requested solver is unknown or not available."""

    def __init__(self, solver: str) -> None:
        """
        Create and return a new object.

        Args:
            solver: The solver name.

        """
        super().__init__(f"The '{solver}' solver is not available; use {' or '.join(map(repr, _available_solvers()))}")


def _available_solvers() -> list[SolverName]:
    return ["pyo3", "naive"] if PYO3_AVAILABLE else ["naive"]


def _check_solver(solver: str) -> None:
    if solver not in _available_solvers():
        raise SolverError(solver)


class SeparationError(ScoresUndefinedError):
    """
    The scores do not exist because the elements split into groups that never lose to later groups.

    Attributes:
        groups: The groups of elements, each never losing to the groups after it.

    """

    def __init__(self, groups: Sequence[Collection[Hashable]], hint: str) -> None:
        """
        Create and return a new object.

        Args:
            groups: The groups of elements, each never losing to the groups after it.
            hint: The suggested remedy.

        """
        self.groups = [pd.Index(list(group)) for group in groups]
        listing = " > ".join(str(group.tolist()) for group in self.groups)
        super().__init__(f"the scores do not exist because each group never lost to a later one: {listing}; {hint}")


class InsufficientRatingsError(ValueError):
    """Raised when no units have at least 2 ratings."""

    def __init__(self) -> None:
        """Create and return a new object."""
        super().__init__("No units have at least 2 ratings.")


class NoVariationError(ValueError):
    """Raised when the ratings do not vary, so Krippendorff's alpha is undefined."""

    def __init__(self) -> None:
        """Create and return a new object."""
        super().__init__("alpha is undefined because the expected disagreement is zero: the ratings do not vary")


class UnknownDistanceError(ValueError):
    """Raised when an unknown distance metric is specified."""

    def __init__(self, distance: str) -> None:
        """
        Create and return a new object.

        Args:
            distance: The distance metric name.

        """
        super().__init__(f"Unknown distance '{distance}'")


class NonNumericRatingsError(TypeError):
    """Raised when a numeric distance is requested for non-numeric ratings."""

    def __init__(self, distance: str, value: object) -> None:
        """
        Create and return a new object.

        Args:
            distance: The distance metric name.
            value: The first non-numeric rating.

        """
        super().__init__(
            f"The '{distance}' distance requires numeric ratings, got {value!r}; "
            "convert the data first, e.g., with pd.to_numeric",
        )


class UnknownWinnerError(ValueError):
    """Raised when an unknown winner is specified."""

    def __init__(self, message: str = "invalid winner value") -> None:
        """
        Create and return a new object.

        Args:
            message: The error message.

        """
        super().__init__(message)


class RustExtensionWarning(RuntimeWarning):
    """The Rust extension could not be imported."""


class ConvergenceWarning(RuntimeWarning):
    """An iterative method stopped at its iteration limit before converging."""

    def __init__(self, method: str, limit: int) -> None:
        """
        Create and return a new object.

        Args:
            method: The method name.
            limit: The maximum number of iterations.

        """
        super().__init__(f"{method} did not converge in {limit} iterations; increase limit")


def _warn_unless_converged(method: str, limit: int, *, converged: bool) -> None:
    if not converged:
        warnings.warn(ConvergenceWarning(method, limit), stacklevel=3)


try:
    if os.environ.get("EVALICA_NIJE_BRZO"):
        raise ImportError  # noqa: TRY301

    from . import _brzo

    PYO3_AVAILABLE = True
    """
    The Rust extension is available and can be used for performance-critical operations.

    Please set the environment variable EVALICA_NIJE_BRZO to disable it.
    """
except ImportError:
    warnings.warn(
        "The Rust extension could not be imported; falling back to the naive implementations.",
        RustExtensionWarning,
        stacklevel=1,
    )

    if not TYPE_CHECKING:
        _brzo = None

    PYO3_AVAILABLE = False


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


T_distance_contra = TypeVar("T_distance_contra", bound=float, contravariant=True)
"""The ratings that a distance function takes."""

DistanceName = Literal["interval", "nominal", "ordinal", "ratio"]
"""The built-in distances of alpha."""

SolverName = Literal["naive", "pyo3"]
"""The Python reference or the Rust core."""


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


SOLVER: SolverName = "pyo3" if PYO3_AVAILABLE else "naive"
"""The default solver."""

_HAS_BLAS: bool = False


if TYPE_CHECKING:
    HAS_BLAS: bool
    """Deprecated: always False."""
else:

    def __getattr__(name: str) -> bool:
        if name == "HAS_BLAS":
            warnings.warn(
                "evalica.HAS_BLAS is deprecated and always False: the Rust extension no longer uses BLAS; "
                "it will be removed in a future release",
                DeprecationWarning,
                stacklevel=2,
            )
            return _HAS_BLAS

        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)


from ._alpha import (  # noqa: E402
    EQUAL_INFLUENCE,
    _alpha_bootstrap_naive,
    _alpha_confidence_interval_naive,
    _alpha_naive,
    _as_unit_matrix,
    _check_span,
    _custom_distance,
)
from ._judge import JudgeCheck, judge_check  # noqa: E402
from ._leaderboard import (  # noqa: E402
    FEW_CLUSTERS,
    Leaderboard,
    check_positive,
    leaderboard,
    next_pairs,
    rank_intervals,
    warn_if_few_clusters,
)
from ._pairwise import average_win_rate as average_win_rate_naive  # noqa: E402
from ._pairwise import bradley_terry as bradley_terry_naive  # noqa: E402
from ._pairwise import compared as compared_naive  # noqa: E402
from ._pairwise import counting as counting_naive  # noqa: E402
from ._pairwise import covariance as covariance_naive  # noqa: E402
from ._pairwise import eigen as eigen_naive  # noqa: E402
from ._pairwise import elo as elo_naive  # noqa: E402
from ._pairwise import matrices as matrices_naive  # noqa: E402
from ._pairwise import newman as newman_naive  # noqa: E402
from ._pairwise import pagerank as pagerank_naive  # noqa: E402
from ._pairwise import pairwise_scores as pairwise_scores_naive  # noqa: E402
from ._pairwise import separation as separation_naive  # noqa: E402
from ._tables import TablePairs, table_pairs  # noqa: E402

WINNERS = list(Winner)
"""Known values of Winner."""

T = TypeVar("T", bound=Hashable)
"""The compared elements."""

T_contra = TypeVar("T_contra", bound=Hashable, contravariant=True)
"""The compared elements that a method takes."""


def _check_non_negative(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value >= 0):
            msg = f"{name} must be finite and non-negative"
            raise ValueError(msg)


def _check_tolerance(tolerance: float) -> None:
    if not (math.isfinite(tolerance) and tolerance > 0):
        msg = "tolerance must be finite and positive"
        raise ValueError(msg)


def _check_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or not 0 <= limit <= sys.maxsize:
        msg = "limit must be a non-negative integer"
        raise ValueError(msg)


def _wrap_weights(weights: Collection[float] | npt.NDArray[np.float64] | None, n: int) -> npt.NDArray[np.float64]:
    if weights is None:
        return np.ones(n, dtype=np.float64)

    array = np.asarray(weights, dtype=np.float64)

    if array.ndim != 1:
        msg = "weights must be one-dimensional"
        raise ValueError(msg)

    if not (np.isfinite(array).all() and (array >= 0).all()):
        msg = "weights must be finite and non-negative"
        raise WeightError(msg)

    return array


def _wrap_winners(winners: Collection[Winner] | npt.NDArray[Any]) -> npt.NDArray[np.uint8]:
    if isinstance(winners, (np.ndarray, pd.Series)) and np.asarray(winners).dtype.kind in "biu":
        array = np.asarray(winners)
    else:
        winners = list(winners)

        try:
            array = np.frombuffer(bytes(winners), np.uint8)
        except (TypeError, ValueError) as e:
            raise _unknown_winner(winners) from e

    if array.ndim != 1:
        msg = "winners must be one-dimensional"
        raise UnknownWinnerError(msg)

    if not np.isin(array, WINNERS).all():
        raise _unknown_winner(array.tolist())

    return array.astype(np.uint8, copy=False)


def _unknown_winner(winners: Collection[Any]) -> UnknownWinnerError:
    unknown = next(winner for winner in winners if not isinstance(winner, numbers.Integral) or winner not in WINNERS)
    msg = f"invalid winner value {unknown!r}; use Winner.X, Winner.Y or Winner.Draw"
    return UnknownWinnerError(msg)


def _wrap_indices(indices: Collection[int], total: int) -> npt.NDArray[np.uintp]:
    if PYO3_AVAILABLE and isinstance(indices, list):
        indexed: npt.NDArray[np.uintp] = _brzo.indices(indices, total)
        return indexed

    items = indices if isinstance(indices, np.ndarray) else list(indices)
    array = np.asarray(items)

    if array.size and array.dtype.kind not in "biu":
        for item in array.tolist() if isinstance(items, np.ndarray) else items:
            if not isinstance(item, numbers.Integral):
                msg = "indices must be integers"
                raise TypeError(msg)

            if not 0 <= int(item) <= np.iinfo(np.uintp).max:
                break

    if array.ndim != 1 or (array.size and (array.dtype.kind not in "biu" or array.min() < 0 or array.max() >= total)):
        msg = "index out of range"
        raise IndexError(msg)

    return array.astype(np.uintp, copy=False)


def indexing(
    xs: Collection[T],
    ys: Collection[T],
    index: pd.Index | Collection[Hashable] | None = None,
) -> tuple[list[int], list[int], pd.Index]:
    """
    Map the input elements into their numerical representations.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        index: The index; if provided, all elements in xs and ys must be present in it.

    Returns:
        The tuple containing the numerical representations of the input elements and the corresponding index.

    """
    xi, yi, index = _indexing(xs, ys, index)
    return xi.tolist(), yi.tolist(), index


_ARRAY_TYPES = (np.ndarray, pd.Series, pd.Index)


def _unique(xs: Collection[T]) -> Iterable[T]:
    return pd.unique(xs) if isinstance(xs, _ARRAY_TYPES) else xs


def _as_index(xs: Collection[T]) -> pd.Index:
    return pd.Index(xs if isinstance(xs, _ARRAY_TYPES) else list(xs))


def _indexing(
    xs: Collection[T],
    ys: Collection[T],
    index: pd.Index | Collection[Hashable] | None = None,
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp], pd.Index]:
    if index is None:
        index = pd.Index(list(dict.fromkeys(chain(_unique(xs), _unique(ys)))))
    elif not isinstance(index, pd.Index):
        index = _as_index(index)

    if not index.is_unique:
        msg = "index must have unique labels"
        raise ValueError(msg)

    if index.hasnans:
        msg = "elements must not be missing; leave out the comparisons without both elements"
        raise ValueError(msg)

    left, right = _as_index(xs), _as_index(ys)
    xi, yi = index.get_indexer(left), index.get_indexer(right)

    if (xi < 0).any() or (yi < 0).any():
        unknown = left[xi < 0].append(right[yi < 0]).unique()
        msg = f"index has no {unknown.tolist()}"
        raise TypeError(msg)

    return xi.astype(np.uintp), yi.astype(np.uintp), index


def _prepare(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner] | npt.NDArray[Any],
    weights: Collection[float] | npt.NDArray[np.float64] | None,
    index: pd.Index | Collection[Hashable] | None,
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp], npt.NDArray[np.uint8], npt.NDArray[np.float64], pd.Index]:
    xs_indexed, ys_indexed, index = _indexing(xs, ys, index)
    winners_array, weights_array = _wrap_winners(winners), _wrap_weights(weights, len(xs_indexed))
    lengths = [len(xs_indexed), len(ys_indexed), len(winners_array), len(weights_array)]

    if len(set(lengths)) > 1:
        msg = "xs, ys, winners and weights must have the same length, not {}, {}, {} and {}".format(*lengths)
        raise LengthMismatchError(msg)

    return xs_indexed, ys_indexed, winners_array, weights_array, index


def _compared(
    xs_indexed: npt.NDArray[np.uintp],
    ys_indexed: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
    index: pd.Index,
    win_weight: float,
    tie_weight: float,
    solver: SolverName,
    hint: str | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """
    Build the weighted win and tie matrices of the elements compared with at least one other element.

    Comparisons of an element with itself are ignored. If a hint is given, the scores exist only
    when the graph of wins and ties is strongly connected, so a separated graph raises SeparationError with the hint.
    """
    _check_solver(solver)

    if solver == "pyo3":
        win_matrix, tie_matrix, present = _brzo.compared(
            xs=xs_indexed,
            ys=ys_indexed,
            winners=winners,
            weights=weights,
            total=len(index),
            win_weight=win_weight,
            tie_weight=tie_weight,
        )
    else:
        win_matrix, tie_matrix, present = compared_naive(
            xs_indexed,
            ys_indexed,
            winners,
            weights,
            len(index),
            win_weight,
            tie_weight,
        )

    if hint is not None:
        matrix = win_matrix + tie_matrix
        groups = _brzo.separation(matrix) if solver == "pyo3" else separation_naive(matrix)

        if len(groups) > 1:
            raise SeparationError([index[present][group] for group in groups], hint)

    return win_matrix, tie_matrix, present


def _scale(matrix: npt.NDArray[np.float64]) -> float:
    """Return the largest entry; the iterative solvers divide the counts by it to never see large numbers."""
    return float(np.max(matrix, initial=0.0)) or 1.0


@dataclass(frozen=True)
class MatricesResult:
    """
    The win and tie matrices.

    Attributes:
        win_matrix: The matrix representing wins between the elements.
        tie_matrix: The matrix representing ties between the elements; it is always symmetric.
        index: The index.

    """

    win_matrix: npt.NDArray[np.float64]
    tie_matrix: npt.NDArray[np.float64]
    index: pd.Index


def matrices(
    xs_indexed: Collection[int],
    ys_indexed: Collection[int],
    winners: Collection[Winner],
    index: pd.Index,
    *,
    weights: Collection[float] | None = None,
    solver: SolverName = SOLVER,
) -> MatricesResult:
    """
    Build win and tie matrices from the given elements.

    Args:
        xs_indexed: The left-hand side elements.
        ys_indexed: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        solver: The solver.

    Returns:
        The win and tie matrices.

    """
    xs_indexed = _wrap_indices(xs_indexed, len(index))
    ys_indexed = _wrap_indices(ys_indexed, len(index))

    winners = _wrap_winners(winners)
    weights = _wrap_weights(weights, len(xs_indexed))

    _check_solver(solver)

    if solver == "pyo3":
        win_matrix, tie_matrix = _brzo.matrices(
            xs=xs_indexed,
            ys=ys_indexed,
            winners=winners,
            weights=weights,
            total=len(index),
        )
    else:
        win_matrix, tie_matrix = matrices_naive(
            xs=xs_indexed,
            ys=ys_indexed,
            winners=winners,
            weights=weights,
            total=len(index),
        )

    return MatricesResult(
        win_matrix=win_matrix,
        tie_matrix=tie_matrix,
        index=index,
    )


@runtime_checkable
class Result(Protocol):
    """The result protocol."""

    @property
    def scores(self) -> pd.Series[float]:
        """The element scores."""

    @property
    def index(self) -> pd.Index:
        """The index."""

    @property
    def absent(self) -> pd.Index:
        """The elements without comparisons, which have no scores."""


@runtime_checkable
class RankingMethod(Protocol[T_contra]):
    """The ranking method protocol."""

    def __call__(
        self,
        xs: Collection[T_contra],
        ys: Collection[T_contra],
        winners: Collection[Winner],
        *,
        index: pd.Index | Collection[Hashable] | None = None,
        weights: Collection[float] | None = None,
        win_weight: float = ...,
        tie_weight: float = ...,
        solver: SolverName = ...,
    ) -> Result:
        """
        Compute the scores for the given pairwise comparison.

        Args:
            xs: The left-hand side elements.
            ys: The right-hand side elements.
            winners: The winner elements.
            index: The index.
            weights: The example weights.
            win_weight: The win weight.
            tie_weight: The tie weight.
            solver: The solver.

        Returns:
            The ranking result.

        """
        ...


@dataclass(frozen=True)
class CountingResult:
    """
    The counting result.

    Attributes:
        scores: The element scores.
        index: The index.
        absent: The elements without comparisons, which have no scores.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.

    """

    scores: pd.Series[float]
    index: pd.Index
    absent: pd.Index
    win_weight: float
    tie_weight: float
    solver: SolverName


def counting(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    weights: Collection[float] | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
) -> CountingResult:
    """
    Count individual elements.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.

    Returns:
        The counting result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)

    xs_indexed, ys_indexed, winners, weights, index = _prepare(xs, ys, winners, weights, index)

    win_matrix, tie_matrix, present = _compared(
        xs_indexed,
        ys_indexed,
        winners,
        weights,
        index,
        win_weight,
        tie_weight,
        solver,
    )

    matrix = win_matrix + tie_matrix

    scores = _brzo.counting(matrix=matrix) if solver == "pyo3" else counting_naive(matrix)

    return CountingResult(
        scores=pd.Series(scores, index=index[present], name=counting.__name__).sort_values(
            ascending=False,
            kind="stable",
        ),
        index=index,
        absent=index[~present],
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
    )


@dataclass(frozen=True)
class AverageWinRateResult:
    """
    The average win rate result.

    Attributes:
        scores: The element scores.
        index: The index.
        absent: The elements without comparisons, which have no scores.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.

    """

    scores: pd.Series[float]
    index: pd.Index
    absent: pd.Index
    win_weight: float
    tie_weight: float
    solver: SolverName


def average_win_rate(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    weights: Collection[float] | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
) -> AverageWinRateResult:
    """
    Count pairwise win rates between the elements and average per element.

    Quote:
        LMSYS: Chatbot Arena: MLE Elo Rating. (2023).
        <https://colab.research.google.com/drive/1KdwokPjirkTmpO_P1WByFNFiqxWQquwH>.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.

    Returns:
        The average win rate result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)

    xs_indexed, ys_indexed, winners, weights, index = _prepare(xs, ys, winners, weights, index)

    win_matrix, tie_matrix, present = _compared(
        xs_indexed,
        ys_indexed,
        winners,
        weights,
        index,
        win_weight,
        tie_weight,
        solver,
    )

    matrix = win_matrix + tie_matrix

    scores = _brzo.average_win_rate(matrix=matrix) if solver == "pyo3" else average_win_rate_naive(matrix)

    return AverageWinRateResult(
        scores=pd.Series(scores, index=index[present], name=average_win_rate.__name__).sort_values(
            ascending=False,
            kind="stable",
        ),
        index=index,
        absent=index[~present],
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
    )


@dataclass(frozen=True)
class BradleyTerryResult:
    """
    The Bradley-Terry result.

    Attributes:
        scores: The element scores.
        index: The index.
        absent: The elements without comparisons, which have no scores.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        iterations: The actual number of iterations.
        limit: The maximum number of iterations.
        smoothing: The smoothing pseudo-count.

    """

    scores: pd.Series[float]
    index: pd.Index
    absent: pd.Index
    win_weight: float
    tie_weight: float
    solver: SolverName
    tolerance: float
    iterations: int
    limit: int
    smoothing: float


def bradley_terry(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    weights: Collection[float] | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
    tolerance: float = 1e-6,
    limit: int = 100,
    smoothing: float = 0.0,
) -> BradleyTerryResult:
    """
    Compute the Bradley-Terry scores for the given pairwise comparison.

    Quote:
        Bradley, R.A., Terry, M.E.: Rank Analysis of Incomplete Block Designs: I.
        The Method of Paired Comparisons. Biometrika. 39, 324–345 (1952).
        <https://doi.org/10.2307/2334029>.

    Quote:
        Newman, M.E.J.: Efficient Computation of Rankings from Pairwise Comparisons.
        Journal of Machine Learning Research. 24, 1–25 (2023).
        <https://www.jmlr.org/papers/v24/22-1086.html>.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        limit: The maximum number of iterations.
        smoothing: The pseudo-count of wins and comparisons added to every element; if positive, scores always exist.

    Returns:
        The Bradley-Terry result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)
    _check_limit(limit)
    _check_tolerance(tolerance)
    _check_non_negative(smoothing=smoothing)

    xs_indexed, ys_indexed, winners, weights, index = _prepare(xs, ys, winners, weights, index)

    win_matrix, tie_matrix, present = _compared(
        xs_indexed,
        ys_indexed,
        winners,
        weights,
        index,
        win_weight,
        tie_weight,
        solver,
        "set smoothing > 0" if smoothing == 0 else None,
    )

    matrix = win_matrix + tie_matrix
    scale = _scale(matrix)
    matrix /= scale
    smoothing_scaled = smoothing / scale

    scores: npt.NDArray[np.float64]

    if solver == "pyo3":
        scores, iterations, converged = _brzo.bradley_terry(
            matrix=matrix,
            smoothing=smoothing_scaled,
            tolerance=tolerance,
            limit=limit,
        )
    else:
        scores, iterations, converged = bradley_terry_naive(
            matrix=matrix,
            smoothing=smoothing_scaled,
            tolerance=tolerance,
            limit=limit,
        )

    _warn_unless_converged(bradley_terry.__name__, limit, converged=converged)

    return BradleyTerryResult(
        scores=pd.Series(scores, index=index[present], name=bradley_terry.__name__).sort_values(
            ascending=False,
            kind="stable",
        ),
        index=index,
        absent=index[~present],
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
        tolerance=tolerance,
        iterations=iterations,
        limit=limit,
        smoothing=smoothing,
    )


@dataclass(frozen=True)
class NewmanResult:
    """
    The Newman's algorithm result.

    Attributes:
        scores: The element scores.
        index: The index.
        absent: The elements without comparisons, which have no scores.
        v: The tie parameter.
        v_init: The initial tie parameter.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        iterations: The actual number of iterations.
        limit: The maximum number of iterations.

    """

    scores: pd.Series[float]
    index: pd.Index
    absent: pd.Index
    v: float
    v_init: float
    win_weight: float
    tie_weight: float
    solver: SolverName
    tolerance: float
    iterations: int
    limit: int


def newman(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    v_init: float = 0.5,
    weights: Collection[float] | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 1.0,
    solver: SolverName = SOLVER,
    tolerance: float = 1e-6,
    limit: int = 100,
) -> NewmanResult:
    """
    Compute the scores for the given pairwise comparison using the Newman's algorithm.

    Quote:
        Newman, M.E.J.: Efficient Computation of Rankings from Pairwise Comparisons.
        Journal of Machine Learning Research. 24, 1–25 (2023).
        <https://www.jmlr.org/papers/v24/22-1086.html>.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        v_init: The initial tie parameter.
        weights: The example weights.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        limit: The maximum number of iterations.

    Returns:
        The Newman's result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)
    _check_limit(limit)
    _check_tolerance(tolerance)
    _check_non_negative(v_init=v_init)

    xs_indexed, ys_indexed, winners, weights, index = _prepare(xs, ys, winners, weights, index)

    win_matrix, tie_matrix, present = _compared(
        xs_indexed,
        ys_indexed,
        winners,
        weights,
        index,
        win_weight,
        tie_weight,
        solver,
        "use bradley_terry with smoothing > 0",
    )

    if tie_matrix.any() and not win_matrix.any():
        msg = "the tie parameter does not exist because there are ties but no wins; use bradley_terry"
        raise ScoresUndefinedError(msg)

    scale = _scale(win_matrix + tie_matrix)
    win_matrix, tie_matrix = win_matrix / scale, tie_matrix / scale

    scores: npt.NDArray[np.float64]

    if solver == "pyo3":
        scores, v, iterations, converged = _brzo.newman(
            win_matrix=win_matrix,
            tie_matrix=tie_matrix,
            v_init=v_init,
            tolerance=tolerance,
            limit=limit,
        )
    else:
        scores, v, iterations, converged = newman_naive(
            win_matrix=win_matrix,
            tie_matrix=tie_matrix,
            v=v_init,
            tolerance=tolerance,
            limit=limit,
        )

    _warn_unless_converged(newman.__name__, limit, converged=converged)

    return NewmanResult(
        scores=pd.Series(scores, index=index[present], name=newman.__name__).sort_values(
            ascending=False,
            kind="stable",
        ),
        index=index,
        absent=index[~present],
        v=v,
        v_init=v_init,
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
        tolerance=tolerance,
        iterations=iterations,
        limit=limit,
    )


@dataclass(frozen=True)
class EloResult:
    """
    The Elo result.

    Attributes:
        scores: The element scores.
        index: The index.
        absent: The elements without comparisons, which have no scores.
        initial: The initial score of each element.
        base: The base of the exponent.
        scale: The scale factor.
        k: The K-factor.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.

    """

    scores: pd.Series[float]
    index: pd.Index
    absent: pd.Index
    initial: float
    base: float
    scale: float
    k: float
    win_weight: float
    tie_weight: float
    solver: SolverName


def elo(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    initial: float = 1000.0,
    base: float = 10.0,
    scale: float = 400.0,
    k: float = 4.0,
    weights: Collection[float] | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
) -> EloResult:
    """
    Compute the Elo scores.

    Quote:
        Elo, A.E.: The rating of chessplayers, past and present. Arco Pub, New York (1978).

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        initial: The initial score of each element.
        base: The base of the exponent.
        scale: The scale factor.
        k: The K-factor.
        weights: The example weights.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.

    Returns:
        The Elo result.

    """
    xs_indexed, ys_indexed, winners, weights, index = _prepare(xs, ys, winners, weights, index)

    _check_solver(solver)

    if solver == "pyo3":
        scores = _brzo.elo(
            xs=xs_indexed,
            ys=ys_indexed,
            winners=winners,
            weights=weights,
            total=len(index),
            initial=initial,
            base=base,
            scale=scale,
            k=k,
            win_weight=win_weight,
            tie_weight=tie_weight,
        )
    else:
        scores = elo_naive(
            xs=xs_indexed,
            ys=ys_indexed,
            winners=winners,
            weights=weights,
            total=len(index),
            initial=initial,
            base=base,
            scale=scale,
            k=k,
            win_weight=win_weight,
            tie_weight=tie_weight,
        )

    played = (xs_indexed != ys_indexed) & (weights > 0)
    present = np.zeros(len(index), dtype=np.bool_)
    present[xs_indexed[played]] = True
    present[ys_indexed[played]] = True

    return EloResult(
        scores=pd.Series(scores[present], index=index[present], name=elo.__name__).sort_values(
            ascending=False,
            kind="stable",
        ),
        index=index,
        absent=index[~present],
        initial=initial,
        base=base,
        scale=scale,
        k=k,
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
    )


@dataclass(frozen=True)
class EigenResult:
    """
    The eigenvalue result.

    Attributes:
        scores: The element scores.
        index: The index.
        absent: The elements without comparisons, which have no scores.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        iterations: The actual number of iterations.
        limit: The maximum number of iterations.

    """

    scores: pd.Series[float]
    index: pd.Index
    absent: pd.Index
    win_weight: float
    tie_weight: float
    solver: SolverName
    tolerance: float
    iterations: int
    limit: int


def eigen(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    weights: Collection[float] | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
    tolerance: float = 1e-6,
    limit: int = 100,
) -> EigenResult:
    """
    Compute the eigenvalue-based scores.

    Quote:
        Bonacich, P.: Power and Centrality: A Family of Measures.
        American Journal of Sociology. 92, 1170–1182 (1987).
        <https://doi.org/10.1086/228631>.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        limit: The maximum number of iterations.

    Returns:
        The eigenvalue result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)
    _check_limit(limit)
    _check_tolerance(tolerance)

    xs_indexed, ys_indexed, winners, weights, index = _prepare(xs, ys, winners, weights, index)

    win_matrix, tie_matrix, present = _compared(
        xs_indexed,
        ys_indexed,
        winners,
        weights,
        index,
        win_weight,
        tie_weight,
        solver,
        "use pagerank, or bradley_terry with smoothing > 0",
    )

    matrix = win_matrix + tie_matrix
    matrix /= _scale(matrix)

    scores: npt.NDArray[np.float64]

    if solver == "pyo3":
        scores, iterations, converged = _brzo.eigen(matrix=matrix, tolerance=tolerance, limit=limit)
    else:
        scores, iterations, converged = eigen_naive(matrix=matrix, tolerance=tolerance, limit=limit)

    _warn_unless_converged(eigen.__name__, limit, converged=converged)

    return EigenResult(
        scores=pd.Series(scores, index=index[present], name=eigen.__name__).sort_values(
            ascending=False,
            kind="stable",
        ),
        index=index,
        absent=index[~present],
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
        tolerance=tolerance,
        iterations=iterations,
        limit=limit,
    )


@dataclass(frozen=True)
class PageRankResult:
    """
    The PageRank result.

    Attributes:
        scores: The element scores.
        index: The index.
        absent: The elements without comparisons, which have no scores.
        damping: The damping (alpha) factor.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        iterations: The actual number of iterations.
        limit: The maximum number of iterations.

    """

    scores: pd.Series[float]
    index: pd.Index
    absent: pd.Index
    damping: float
    win_weight: float
    tie_weight: float
    solver: SolverName
    tolerance: float
    iterations: int
    limit: int


def pagerank(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    *,
    index: pd.Index | Collection[Hashable] | None = None,
    damping: float = 0.85,
    weights: Collection[float] | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
    tolerance: float = 1e-6,
    limit: int = 100,
) -> PageRankResult:
    """
    Compute the PageRank scores.

    Quote:
        Brin, S., Page, L.: The anatomy of a large-scale hypertextual Web search engine.
        Computer Networks and ISDN Systems. 30, 107–117 (1998).
        <https://doi.org/10.1016/S0169-7552(98)00110-X>.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        damping: The damping (alpha) factor.
        weights: The example weights.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        tolerance: The convergence tolerance.
        limit: The maximum number of iterations.

    Returns:
        The PageRank result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)
    _check_limit(limit)
    _check_tolerance(tolerance)

    if not 0.0 <= damping <= 1.0:
        msg = "damping must be between 0 and 1"
        raise ValueError(msg)

    xs_indexed, ys_indexed, winners, weights, index = _prepare(xs, ys, winners, weights, index)

    win_matrix, tie_matrix, present = _compared(
        xs_indexed,
        ys_indexed,
        winners,
        weights,
        index,
        win_weight,
        tie_weight,
        solver,
    )

    matrix = win_matrix + tie_matrix

    scores: npt.NDArray[np.float64]

    if solver == "pyo3":
        scores, iterations, converged = _brzo.pagerank(
            matrix=matrix,
            damping=damping,
            tolerance=tolerance,
            limit=limit,
        )
    else:
        scores, iterations, converged = pagerank_naive(
            matrix=matrix,
            damping=damping,
            tolerance=tolerance,
            limit=limit,
        )

    _warn_unless_converged(pagerank.__name__, limit, converged=converged)

    return PageRankResult(
        scores=pd.Series(scores, index=index[present], name=pagerank.__name__).sort_values(
            ascending=False,
            kind="stable",
        ),
        index=index,
        absent=index[~present],
        damping=damping,
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
        tolerance=tolerance,
        iterations=iterations,
        limit=limit,
    )


class ScoreDimensionError(ValueError):
    """Inappropriate dimension given; it should be 1D."""

    def __init__(self, ndim: int) -> None:
        """
        Create and return a new object.

        Args:
            ndim: The given number of dimensions.

        """
        super().__init__(f"scores should be one-dimensional, {ndim} was provided")


def pairwise_scores(
    scores: npt.ArrayLike,
    *,
    solver: SolverName = SOLVER,
) -> npt.NDArray[np.float64]:
    """
    Estimate the pairwise scores.

    Args:
        scores: The element scores.
        solver: The solver.

    Returns:
        The matrix representing pairwise scores between the elements.

    """
    scores = np.asarray(scores, dtype=np.float64)

    if scores.ndim != 1:
        raise ScoreDimensionError(scores.ndim)

    _check_solver(solver)

    if solver == "pyo3":
        pairwise: npt.NDArray[np.float64] = _brzo.pairwise_scores(scores)
        return pairwise

    return pairwise_scores_naive(scores)


def pairwise_frame(scores: pd.Series[float]) -> pd.DataFrame:
    """
    Create a data frame out of the estimated pairwise scores.

    Args:
        scores: The element scores.

    Returns:
        The data frame representing pairwise scores between the elements.

    """
    return pd.DataFrame(pairwise_scores(scores), index=scores.index, columns=scores.index)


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
    without any scores. BCa raises ValueError for an element whose correction is undefined.
    Scores defined up to a scale (Bradley-Terry, Newman, eigen, PageRank) of such a resample are rescaled
    to match the full fit on the rest. With the pyo3 solver, Rust refits Evalica's own methods, also when
    wrapped in functools.partial.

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
            Fewer than 30 clusters raise a warning.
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

    native = _native(method, options) if solver == "pyo3" else None

    def draws_of(chunks: Iterable[npt.NDArray[np.int64]]) -> npt.NDArray[np.float64]:
        if native is None:
            rows = [draw(counts) for chunk in chunks for counts in chunk]
            return np.array(rows, dtype=np.float64).reshape(len(rows), len(labels))

        comparisons = (xs_indexed, ys_indexed, winners_array, weights_array)
        return _native_draws(*native, comparisons, len(index), groups, chunks)[:, index.get_indexer(labels)]

    rng = np.random.default_rng(random_state)
    draws = draws_of(_resamples(rng, n_groups, n_resamples))
    undefined = int(np.isnan(draws).all(axis=1).sum()) if len(labels) else 0

    warn_if_few_clusters(groups, clustered=clusters is not None)

    if undefined:
        warnings.warn(
            f"{undefined} of {n_resamples} resamples have no scores and are left out, which can narrow the intervals",
            UserWarning,
            stacklevel=2,
        )

    jackknife = draws_of(_leave_one_out(n_groups)) if bootstrap_method == "BCa" else np.empty((n_groups, len(labels)))

    intervals = [
        _interval(label, draws[:, j], point[j], jackknife[:, j], bootstrap_method, confidence_level)
        for j, label in enumerate(labels)
    ]
    low, high, stderr = np.array(intervals, dtype=np.float64).reshape(len(labels), 3).T

    return BootstrapResult(
        result=result,
        low=_float_series(low, labels, "low"),
        high=_float_series(high, labels, "high"),
        stderr=_float_series(stderr, labels, "stderr"),
        missing=_float_series(np.isnan(draws).mean(axis=0), labels, "missing"),
        distribution=pd.DataFrame(draws, columns=labels),
        index=index,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
    )


@dataclass(frozen=True)
class CovarianceResult:
    """
    The log-scores of a pairwise method with their covariance, for `rank_intervals`.

    Attributes:
        result: The result of the method, with the scores themselves.
        scores: The logarithms of the scores, which sum to zero, best first.
        cov: The covariance of the log-scores, with the rows and columns in the order of the scores.

    """

    result: BradleyTerryResult | NewmanResult
    scores: pd.Series[float]
    cov: pd.DataFrame


def covariance(
    method: Callable[..., BradleyTerryResult | NewmanResult],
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
    Estimate how uncertain the Bradley-Terry or Newman scores are, also when the comparisons come in clusters.

    Fit the method and return the logarithms of its scores with their sandwich covariance H⁻¹JH⁻¹, where J sums
    the score contributions within each cluster. For Newman, the model of Davidson (1970), the covariance includes
    the uncertainty of the tie parameter; without ties, it is the one of Bradley-Terry. The log-scores sum to zero;
    with the `smoothing` of Bradley-Terry, H includes the curvature of the penalty, as in arena-rank.
    Pass the result to `rank_intervals`:

        >>> rank_intervals(covariance(bradley_terry, xs, ys, winners, clusters=prompts))

    The covariance does not change when all weights are multiplied by the same number,
    so weights say how much each comparison counts relative to the others.
    The other methods have no closed form here: use `bootstrap`.

    Quote:
        Davidson, R.R.: On Extending the Bradley-Terry Model to Accommodate Ties in Paired Comparison Experiments.
        Journal of the American Statistical Association. 65, 317–328 (1970).
        <https://doi.org/10.1080/01621459.1970.10481082>.

    Args:
        method: The ranking method: bradley_terry or newman, also wrapped in functools.partial.
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        index: The index.
        weights: The example weights.
        win_weight: The win weight; None keeps the default of the method.
        tie_weight: The tie weight; None keeps the default of the method, such as 1.0 for Newman.
        clusters: The cluster of every comparison, such as its prompt or its user; without it,
            every comparison is its own cluster. Fewer than 30 clusters raise a warning.
        solver: The solver.
        **kwargs: The additional arguments for the ranking method, such as smoothing.

    Returns:
        The log-scores with their covariance, and the result of the method.

    """
    _check_solver(solver)

    options: dict[str, Any] = {
        **{
            name: value for name, value in (("win_weight", win_weight), ("tie_weight", tie_weight)) if value is not None
        },
        **kwargs,
    }
    name, arguments = _native(method, options) or (getattr(method, "__name__", type(method).__name__), {})

    if name not in {bradley_terry.__name__, newman.__name__}:
        msg = f"covariance needs bradley_terry or newman, not {name}; use bootstrap"
        raise ValueError(msg)

    groups = _clusters(clusters, len(xs))
    result = method(xs=xs, ys=ys, winners=winners, weights=weights, index=index, solver=solver, **options)

    xs_indexed, ys_indexed, winners_array, weights_array, index = _prepare(xs, ys, winners, weights, index)
    labels = index.difference(result.absent, sort=False)
    ties = winners_array == Winner.Draw
    points = weights_array * np.where(ties, arguments["tie_weight"], arguments["win_weight"])
    keep = (xs_indexed != ys_indexed) & (points > 0)
    warn_if_few_clusters(groups[keep], clustered=clusters is not None)

    cov: npt.NDArray[np.float64]

    if solver == "pyo3":
        cov = _brzo.covariance(
            name,
            xs_indexed,
            ys_indexed,
            winners_array,
            weights_array,
            total=len(index),
            groups=groups.astype(np.uintp),
            **arguments,
        )
    else:
        position = labels.get_indexer(index)
        scores: npt.NDArray[np.float64] = np.asarray(result.scores.reindex(labels), dtype=np.float64)
        wins, losses = points * (winners_array == Winner.X), points * (winners_array == Winner.Y)

        if name == bradley_terry.__name__:
            wins, losses = wins + points * ties, losses + points * ties

        cov = covariance_naive(
            xs=position[xs_indexed[keep]],
            ys=position[ys_indexed[keep]],
            wins=wins[keep],
            losses=losses[keep],
            ties=points[keep] * ties[keep] if name == newman.__name__ else np.zeros(keep.sum()),
            groups=groups[keep],
            scores=scores,
            v=result.v if isinstance(result, NewmanResult) else 0.0,
            smoothing=arguments.get("smoothing", 0.0),
        )

    order = labels.get_indexer(result.scores.index)

    return CovarianceResult(
        result=result,
        scores=result.scores.transform(np.log),
        cov=pd.DataFrame(cov[np.ix_(order, order)], index=result.scores.index, columns=result.scores.index),
    )


def _geometric_mean(scores: npt.NDArray[np.floating[Any]]) -> float:
    return float(np.exp(np.mean(np.log(scores))))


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


RESAMPLED = 1 << 24
"""The number of counts that a bootstrap holds in memory at once."""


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
        warnings.warn(ConvergenceWarning(name, limit), stacklevel=4)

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
        raise ValueError(msg)

    check_positive("n_resamples", n_resamples)

    if not 0 < confidence_level < 1:
        msg = "confidence_level must be between 0 and 1"
        raise ValueError(msg)

    if bootstrap_method not in {"percentile", "basic", "BCa"}:
        msg = f"bootstrap_method must be percentile, basic, or BCa, not {bootstrap_method!r}"
        raise ValueError(msg)

    if bootstrap_method == "BCa" and clustered:
        msg = "BCa is not available with clusters; use percentile or basic"
        raise ValueError(msg)


def _clusters(
    clusters: Collection[Hashable] | None,
    n: int,
    entry: str = "comparison",
) -> npt.NDArray[np.int64]:
    """Map every entry to the code of its cluster; without clusters, every entry is its own."""
    if clusters is None:
        return np.arange(n, dtype=np.int64)

    if len(clusters) != n:
        msg = f"clusters must have one entry per {entry}"
        raise LengthMismatchError(msg)

    codes, _ = pd.factorize(pd.Series(list(clusters), dtype=object))

    if (codes < 0).any():
        msg = "clusters must not be missing"
        raise ValueError(msg)

    return codes.astype(np.int64)


def _steps(n_groups: int, n_rows: int) -> Iterator[tuple[int, int]]:
    """Split the resamples into chunks of (start, size) whose counts fit in memory."""
    step = max(1, RESAMPLED // n_groups)

    for start in range(0, n_rows, step):
        yield start, min(step, n_rows - start)


def _resamples(rng: np.random.Generator, n_groups: int, n_resamples: int) -> Iterator[npt.NDArray[np.int64]]:
    """Draw how many times every resample has each group."""
    for _, size in _steps(n_groups, n_resamples):
        yield rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=size)


def _leave_one_out(n_groups: int) -> Iterator[npt.NDArray[np.int64]]:
    """Leave out each group in turn, as the jackknife does."""
    for start, size in _steps(n_groups, n_groups):
        yield 1 - np.eye(size, n_groups, k=start, dtype=np.int64)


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

    if len(draws) == 0:
        msg = f"no resample has a score for {label!r}; increase n_resamples or use smoothing"
        raise ScoresUndefinedError(msg)

    stderr = float(draws.std(ddof=1)) if len(draws) > 1 else 0.0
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


def _float_series(values: npt.ArrayLike, index: pd.Index, name: str) -> pd.Series[float]:
    """Wrap a float array into a named series."""
    return pd.Series(np.asarray(values, dtype=np.float64), index=index, name=name)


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
    The units, or the clusters, are taken as independent, and fewer than 30 of them raise a warning.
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


def _check_confidence_level(confidence_level: float) -> None:
    if not 0.0 < confidence_level < 1.0:
        msg = "confidence_level must be between 0 and 1"
        raise ValueError(msg)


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
    Fewer than 30 units with two or more ratings, or clusters of them, raise a warning.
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


__all__ = [
    "PYO3_AVAILABLE",
    "SOLVER",
    "WINNERS",
    "AlphaBootstrapResult",
    "AlphaConfidenceIntervalResult",
    "AlphaResult",
    "AverageWinRateResult",
    "BootstrapResult",
    "BradleyTerryResult",
    "ConvergenceWarning",
    "CountingResult",
    "CovarianceResult",
    "DistanceFunc",
    "DistanceName",
    "EigenResult",
    "EloResult",
    "InsufficientRatingsError",
    "JudgeCheck",
    "Leaderboard",
    "LengthMismatchError",
    "MatricesResult",
    "NewmanResult",
    "NoVariationError",
    "NonNumericRatingsError",
    "PageRankResult",
    "RankingMethod",
    "Result",
    "RustExtensionWarning",
    "ScoreDimensionError",
    "ScoreRangeError",
    "ScoresUndefinedError",
    "SeparationError",
    "SolverError",
    "SolverName",
    "TablePairs",
    "UnknownDistanceError",
    "UnknownWinnerError",
    "WeightError",
    "Winner",
    "__version__",
    "alpha",
    "alpha_bootstrap",
    "alpha_confidence_interval",
    "average_win_rate",
    "bootstrap",
    "bradley_terry",
    "counting",
    "covariance",
    "eigen",
    "elo",
    "indexing",
    "judge_check",
    "leaderboard",
    "matrices",
    "newman",
    "next_pairs",
    "pagerank",
    "pairwise_frame",
    "pairwise_scores",
    "rank_intervals",
    "table_pairs",
]
