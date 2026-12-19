"""Evalica, your favourite evaluation toolkit."""

from __future__ import annotations

import math
import numbers
import os
import sys
import warnings
from collections.abc import Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, runtime_checkable

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import bootstrap as scipy_bootstrap

__version__ = "0.5.0"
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
    """The requested solver is not available."""

    def __init__(self, solver: str) -> None:
        """
        Create and return a new object.

        Args:
            solver: The solver name.

        """
        super().__init__(f"The '{solver}' solver is not available")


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
        low: The lower bound of the confidence interval.
        high: The upper bound of the confidence interval.
        distribution: The bootstrap alpha distribution.
        n_resamples: The number of bootstrap samples used.
        confidence_level: The confidence level.
        solver: The solver used.

    """

    low: float
    high: float
    distribution: pd.Series[float]
    n_resamples: int
    confidence_level: float


T_distance_contra = TypeVar("T_distance_contra", bound=float, contravariant=True)


DistanceName = Literal["interval", "nominal", "ordinal", "ratio"]


SolverName = Literal["naive", "pyo3"]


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
    _alpha_bootstrap_naive,
    _alpha_naive,
    _as_unit_matrix,
    _custom_distance,
)
from ._pairwise import average_win_rate as average_win_rate_naive  # noqa: E402
from ._pairwise import bradley_terry as bradley_terry_naive  # noqa: E402
from ._pairwise import counting as counting_naive  # noqa: E402
from ._pairwise import eigen as eigen_naive  # noqa: E402
from ._pairwise import elo as elo_naive  # noqa: E402
from ._pairwise import matrices as matrices_naive  # noqa: E402
from ._pairwise import newman as newman_naive  # noqa: E402
from ._pairwise import pagerank as pagerank_naive  # noqa: E402
from ._pairwise import pairwise_scores as pairwise_scores_naive  # noqa: E402
from ._pairwise import separation as separation_naive  # noqa: E402
from ._pairwise import support as support_naive  # noqa: E402

WINNERS = list(Winner)
"""Known values of Winner."""

T = TypeVar("T", bound=Hashable)
T_contra = TypeVar("T_contra", bound=Hashable, contravariant=True)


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
    if isinstance(winners, (np.ndarray, pd.Series)) and winners.dtype.kind in "biu":
        array = np.asarray(winners)
    else:
        try:
            array = np.frombuffer(bytes(list(winners)), np.uint8)
        except (TypeError, ValueError) as e:
            raise UnknownWinnerError from e

    if array.ndim != 1 or not np.isin(array, (Winner.Draw, Winner.X, Winner.Y)).all():
        raise UnknownWinnerError

    return array.astype(np.uint8, copy=False)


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
    index: pd.Index | None = None,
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
    index: pd.Index | None = None,
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp], pd.Index]:
    if index is None:
        index = pd.Index(list(dict.fromkeys(chain(_unique(xs), _unique(ys)))))

    xi = index.get_indexer(_as_index(xs))
    yi = index.get_indexer(_as_index(ys))

    if (xi < 0).any() or (yi < 0).any():
        msg = "Unknown element in reindexing"
        raise TypeError(msg)

    return xi.astype(np.uintp), yi.astype(np.uintp), index


def _prepare(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner] | npt.NDArray[Any],
    weights: Collection[float] | npt.NDArray[np.float64] | None,
    index: pd.Index | None,
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp], npt.NDArray[np.uint8], npt.NDArray[np.float64], pd.Index]:
    xs_indexed, ys_indexed, index = _indexing(xs, ys, index)

    return xs_indexed, ys_indexed, _wrap_winners(winners), _wrap_weights(weights, len(xs_indexed)), index


def _support(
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
    if solver == "pyo3" and not PYO3_AVAILABLE:
        raise SolverError(solver)

    if solver == "pyo3":
        win_matrix, tie_matrix, present = _brzo.support(
            xs=xs_indexed,
            ys=ys_indexed,
            winners=winners,
            weights=weights,
            total=len(index),
            win_weight=win_weight,
            tie_weight=tie_weight,
        )
    else:
        win_matrix, tie_matrix, present = support_naive(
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

    if solver == "pyo3":
        if not PYO3_AVAILABLE:
            raise SolverError(solver)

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
        index: pd.Index | None = None,
        weights: Collection[float] | None = None,
        *,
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
    index: pd.Index | None = None,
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

    win_matrix, tie_matrix, present = _support(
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
    index: pd.Index | None = None,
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

    win_matrix, tie_matrix, present = _support(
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
    index: pd.Index | None = None,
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

    win_matrix, tie_matrix, present = _support(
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
    index: pd.Index | None = None,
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

    win_matrix, tie_matrix, present = _support(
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
    index: pd.Index | None = None,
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

    if solver == "pyo3":
        if not PYO3_AVAILABLE:
            raise SolverError(solver)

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
    index: pd.Index | None = None,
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

    win_matrix, tie_matrix, present = _support(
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
    index: pd.Index | None = None,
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

    win_matrix, tie_matrix, present = _support(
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
    scores: npt.NDArray[np.float64],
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
    if scores.ndim != 1:
        raise ScoreDimensionError(scores.ndim)

    if solver == "pyo3":
        if not PYO3_AVAILABLE:
            raise SolverError(solver)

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
    arr = np.asarray(scores.array, dtype=np.float64)
    return pd.DataFrame(pairwise_scores(arr), index=scores.index, columns=scores.index)


@dataclass(frozen=True)
class BootstrapResult:
    """
    The result of a bootstrap operation.

    Attributes:
        result: The original point estimates (from the full dataset).
        low: Lower bounds of the confidence interval.
        high: Upper bounds of the confidence interval.
        stderr: Standard errors of the scores.
        distribution: The full bootstrap distribution (resamples x elements).
        index: The index of elements.

    """

    result: Result
    low: pd.Series[float]
    high: pd.Series[float]
    stderr: pd.Series[float]
    distribution: pd.DataFrame = field(repr=False)
    index: pd.Index


def bootstrap(
    method: RankingMethod[T],
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    weights: Collection[float] | None = None,
    index: pd.Index | None = None,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    bootstrap_method: Literal["percentile", "basic", "BCa"] = "BCa",
    random_state: int | np.random.Generator | None = None,
    **kwargs: object,
) -> BootstrapResult:
    """
    Compute weighted bootstrap confidence intervals for the given pairwise comparison.

    Args:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        weights: The example weights.
        method: The ranking method to use.
        index: The index.
        win_weight: The win weight.
        tie_weight: The tie weight.
        solver: The solver.
        n_resamples: The number of resamples.
        confidence_level: The confidence level.
        bootstrap_method: The bootstrap method (percentile, basic, or BCa).
        random_state: The random state.
        **kwargs: The additional arguments for the ranking method.

    Returns:
        The bootstrap result.

    """
    _, _, index = _indexing(xs, ys, index)

    result = method(
        xs=xs,
        ys=ys,
        winners=winners,
        weights=weights,
        index=index,
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
        **kwargs,
    )

    winners_array = _wrap_winners(winners)
    weights_array = _wrap_weights(weights, len(xs))

    samples = (np.array(xs, dtype=object), np.array(ys, dtype=object), winners_array, weights_array)

    def statistic(*data: npt.NDArray[np.generic]) -> npt.NDArray[np.floating[Any]]:
        """Compute scores for a single bootstrap resample."""
        xs_sample, ys_sample, winners_sample, weights_sample = data

        result_sample = method(
            xs=xs_sample,
            ys=ys_sample,
            winners=winners_sample,
            index=index,
            weights=weights_sample,
            win_weight=win_weight,
            tie_weight=tie_weight,
            solver=solver,
            **kwargs,
        )

        return result_sample.scores.reindex(result.scores.index).to_numpy(dtype=np.float64)

    bootstrap_result = scipy_bootstrap(
        data=samples,
        statistic=statistic,
        paired=True,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        method=bootstrap_method,
        random_state=random_state,
        vectorized=False,
    )

    return BootstrapResult(
        result=result,
        low=_float_series(bootstrap_result.confidence_interval.low, result.scores.index, "low"),
        high=_float_series(bootstrap_result.confidence_interval.high, result.scores.index, "high"),
        stderr=_float_series(bootstrap_result.standard_error, result.scores.index, "stderr"),
        distribution=pd.DataFrame(bootstrap_result.bootstrap_distribution.T, columns=result.scores.index),
        index=index,
    )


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


def _alpha_inputs(
    data: pd.DataFrame,
    distance: DistanceFunc[float] | DistanceName,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.object_], npt.NDArray[np.float64]]:
    """
    Factorize the ratings and validate them against the distance once for both solvers.

    Args:
        data: Ratings by observer (rows) and unit (columns).
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function.

    Returns:
        A tuple of (coded matrix, sorted unique labels, numeric values of the labels).
        The numeric values are meaningful only for interval and ratio distances.

    """
    codes, labels = _factorize_matrix(_as_unit_matrix(data))

    if not callable(distance) and distance in ("interval", "ratio"):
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

        return codes, labels, np.asarray(labels, dtype=np.float64)

    return codes, labels, np.arange(len(labels), dtype=np.float64)


def alpha(
    data: pd.DataFrame,
    distance: DistanceFunc[float] | DistanceName = "nominal",
    solver: SolverName = SOLVER,
) -> AlphaResult:
    """
    Compute Krippendorff's alpha.

    Quote:
        Krippendorff, K.: Content Analysis: An Introduction to Its Methodology.
        Sage Publications, Thousand Oaks, CA (2018).

    Args:
        data: Ratings by observer (rows) and unit (columns).
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function.
        solver: The solver to use (naive or pyo3).

    Returns:
        The alpha result.

    """
    codes, unique_values, numeric_values = _alpha_inputs(data, distance)

    if solver == "pyo3":
        if not PYO3_AVAILABLE:
            raise SolverError(solver)

        if callable(distance):
            distance_matrix = _custom_distance(distance, unique_values)
            _alpha, observed, expected = _brzo.alpha(codes, numeric_values, distance_matrix)
        else:
            _alpha, observed, expected = _brzo.alpha(codes, numeric_values, distance)
    else:
        _alpha, observed, expected = _alpha_naive(codes, unique_values, distance)

    return AlphaResult(
        alpha=_alpha,
        observed=observed,
        expected=expected,
        solver=solver,
    )


def alpha_bootstrap(
    data: pd.DataFrame,
    distance: DistanceFunc[float] | DistanceName = "nominal",
    solver: SolverName = SOLVER,
    *,
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    random_state: int | None = None,
) -> AlphaBootstrapResult:
    """
    Compute confidence intervals for Krippendorff's alpha using KALPHA-style bootstrap.

    Quote:
        Krippendorff, K.: Bootstrapping Distributions for Krippendorff's Alpha. (2006).
        <https://www.asc.upenn.edu/sites/default/files/2021-03/Algorithm%20for%20Bootstrapping%20a%20Distribution%20of%20Alpha.pdf>.

    Quote:
        Hayes, A.F.: Statistical Methods and Macros for SPSS, SAS, and R.
        <https://afhayes.com/spss-sas-and-r-macros-and-code.html>.

    Args:
        data: Ratings by observer (rows) and unit (columns).
        distance: Distance metric (nominal, ordinal, interval, ratio) or a custom function.
        solver: The solver to use (naive or pyo3).
        n_resamples: Number of bootstrap samples.
        confidence_level: The confidence level.
        random_state: The random seed (non-negative integer or None).

    Returns:
        The alpha bootstrap result.

    """
    if n_resamples <= 0:
        msg = "n_resamples must be a positive integer"
        raise ValueError(msg)
    if not 0.0 < confidence_level < 1.0:
        msg = "confidence_level must be in (0, 1)"
        raise ValueError(msg)
    if random_state is not None and random_state < 0:
        msg = "random_state must be a non-negative integer or None"
        raise ValueError(msg)

    random_seed = random_state

    codes, unique_values, numeric_values = _alpha_inputs(data, distance)

    if solver == "pyo3":
        if not PYO3_AVAILABLE:
            raise SolverError(solver)

        if callable(distance):
            distance_matrix = _custom_distance(distance, unique_values)
            _alpha, observed, expected, distribution = _brzo.alpha_bootstrap(
                codes,
                numeric_values,
                distance_matrix,
                n_resamples,
                random_seed,
            )
        else:
            _alpha, observed, expected, distribution = _brzo.alpha_bootstrap(
                codes,
                numeric_values,
                distance,
                n_resamples,
                random_seed,
            )
    else:
        _alpha, observed, expected = _alpha_naive(codes, unique_values, distance)
        distribution = _alpha_bootstrap_naive(
            codes,
            unique_values,
            distance,
            n_resamples,
            random_seed,
        )

    distribution = np.asarray(distribution, dtype=np.float64)
    alpha_tail = (1.0 - confidence_level) / 2.0
    low_quantile, high_quantile = np.quantile(distribution, [alpha_tail, 1.0 - alpha_tail])
    low = float(low_quantile)
    high = float(high_quantile)

    return AlphaBootstrapResult(
        alpha=float(_alpha),
        observed=float(observed),
        expected=float(expected),
        low=low,
        high=high,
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
    "AlphaResult",
    "AverageWinRateResult",
    "BootstrapResult",
    "BradleyTerryResult",
    "ConvergenceWarning",
    "CountingResult",
    "DistanceFunc",
    "DistanceName",
    "EigenResult",
    "EloResult",
    "InsufficientRatingsError",
    "LengthMismatchError",
    "MatricesResult",
    "NewmanResult",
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
    "UnknownDistanceError",
    "UnknownWinnerError",
    "WeightError",
    "Winner",
    "__version__",
    "alpha",
    "alpha_bootstrap",
    "average_win_rate",
    "bootstrap",
    "bradley_terry",
    "counting",
    "eigen",
    "elo",
    "indexing",
    "matrices",
    "newman",
    "pagerank",
    "pairwise_frame",
    "pairwise_scores",
]
