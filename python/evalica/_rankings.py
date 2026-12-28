"""The ranking methods and the results that they return."""

from __future__ import annotations

from collections.abc import Collection, Hashable
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._errors import ConvergenceWarning, ScoreDimensionError, ScoresUndefinedError, SeparationError
from ._inputs import (
    T,
    Winner,
    _check_limit,
    _check_non_negative,
    _check_tolerance,
    _prepare,
    _wrap_indices,
    _wrap_weights,
    _wrap_winners,
    self_comparisons,
    uneven_comparisons,
    warn,
)
from ._pairwise import average_win_rate as average_win_rate_naive
from ._pairwise import bradley_terry as bradley_terry_naive
from ._pairwise import compared as compared_naive
from ._pairwise import counting as counting_naive
from ._pairwise import eigen as eigen_naive
from ._pairwise import elo as elo_naive
from ._pairwise import matrices as matrices_naive
from ._pairwise import newman as newman_naive
from ._pairwise import pagerank as pagerank_naive
from ._pairwise import pairwise_scores as pairwise_scores_naive
from ._pairwise import separation as separation_naive
from ._pairwise import tie_parameter_exists as tie_parameter_exists_naive
from ._pairwise import weakly_linked as weakly_linked_naive
from ._solver import SOLVER, SolverName, _brzo, _check_solver

T_contra = TypeVar("T_contra", bound=Hashable, contravariant=True)
"""The compared elements that a method takes."""


LIMIT = 10_000
"""The default iteration limit, as in choix: a few comparisons that link two groups can take thousands of iterations."""

WEAK = "add comparisons between them or rank each group alone"
"""The suggested remedy when groups of elements were hardly compared with each other."""


def _warn_unless_converged(method: str, limit: int, *, converged: bool) -> None:
    if not converged:
        warn(ConvergenceWarning(method, limit))


def _best_first(scores: npt.NDArray[np.float64], index: pd.Index, name: str) -> pd.Series[float]:
    return pd.Series(scores, index=index, name=name).sort_values(ascending=False, kind="stable")


def _comparisons(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    weights: Collection[float] | None,
    index: pd.Index | Collection[Hashable] | None,
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp], npt.NDArray[np.uint8], npt.NDArray[np.float64], pd.Index]:
    """Prepare the comparisons for a method, which warns about those of an element with itself and leaves them out."""
    prepared = _prepare(xs, ys, winners, weights, index)
    xs_indexed, ys_indexed, _, weights_array, _ = prepared
    warn(self_comparisons(xs_indexed, ys_indexed, weights_array))
    return prepared


def _counted_comparisons(
    xs: Collection[T],
    ys: Collection[T],
    winners: Collection[Winner],
    weights: Collection[float] | None,
    index: pd.Index | Collection[Hashable] | None,
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp], npt.NDArray[np.uint8], npt.NDArray[np.float64], pd.Index]:
    """Prepare the comparisons for a method whose scores grow with their number, which warns when it is uneven."""
    prepared = _comparisons(xs, ys, winners, weights, index)
    xs_indexed, ys_indexed, _, weights_array, index = prepared
    warn(uneven_comparisons(xs_indexed, ys_indexed, weights_array, index))
    return prepared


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

    Comparisons of an element with itself are left out. If a hint is given, the scores exist only when the graph
    of wins and ties is strongly connected, so a separated graph raises SeparationError with the hint.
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


def _check_links(
    matrix: npt.NDArray[np.float64],
    smoothing: float,
    elements: pd.Index,
    solver: SolverName,
) -> None:
    """Raise an error if groups of elements were hardly compared with each other."""
    groups = (_brzo.weakly_linked if solver == "pyo3" else weakly_linked_naive)(matrix, smoothing)

    if len(groups) > 1:
        listing = ", ".join(str(elements[group].tolist()) for group in groups)
        msg = f"the scores cannot be found because these groups were hardly compared with each other: {listing}; {WEAK}"
        raise ScoresUndefinedError(msg)


def bradley_terry_counts(
    xs_indexed: npt.NDArray[np.uintp],
    ys_indexed: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
    index: pd.Index,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
    smoothing: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_], float]:
    """Return the scaled win matrix, who is present, and the scaled smoothing, or raise when no scores exist."""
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
    _check_links(matrix, smoothing / scale, index[present], solver)
    return matrix, present, smoothing / scale


def newman_counts(
    xs_indexed: npt.NDArray[np.uintp],
    ys_indexed: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
    index: pd.Index,
    win_weight: float = 1.0,
    tie_weight: float = 1.0,
    solver: SolverName = SOLVER,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Return the scaled win and tie matrices and who is present, or raise when no scores exist."""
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

    tie_parameter_exists = _brzo.tie_parameter_exists if solver == "pyo3" else tie_parameter_exists_naive

    if tie_matrix.any() and not tie_parameter_exists(win_matrix, tie_matrix):
        msg = "the tie parameter does not exist because no cycle of results has more wins than ties; use bradley_terry"
        raise ScoresUndefinedError(msg)

    scale = _scale(win_matrix + tie_matrix)
    win_matrix, tie_matrix = win_matrix / scale, tie_matrix / scale
    _check_links(win_matrix + tie_matrix, 0.0, index[present], solver)
    return win_matrix, tie_matrix, present


def eigen_counts(
    xs_indexed: npt.NDArray[np.uintp],
    ys_indexed: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
    index: pd.Index,
    win_weight: float = 1.0,
    tie_weight: float = 0.5,
    solver: SolverName = SOLVER,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Return the scaled win matrix and who is present, or raise when no scores exist."""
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
    return matrix, present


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

    The score of an element grows with its number of comparisons, so an element with few of them ranks low
    however good it is. A warning names the elements with less than half of the comparisons of another.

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

    xs_indexed, ys_indexed, winners, weights, index = _counted_comparisons(xs, ys, winners, weights, index)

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
        scores=_best_first(scores, index[present], counting.__name__),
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

    xs_indexed, ys_indexed, winners, weights, index = _comparisons(xs, ys, winners, weights, index)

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
        scores=_best_first(scores, index[present], average_win_rate.__name__),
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
        tolerance: The largest change of a log-score in the last iteration.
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
    limit: int = LIMIT,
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
        tolerance: The largest change of a log-score in the last iteration.
        limit: The maximum number of iterations.
        smoothing: The pseudo-count of wins and comparisons added to every element; if positive, scores always exist.

    Returns:
        The Bradley-Terry result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)
    _check_limit(limit)
    _check_tolerance(tolerance)
    _check_non_negative(smoothing=smoothing)

    comparisons = _comparisons(xs, ys, winners, weights, index)
    index = comparisons[-1]
    matrix, present, smoothing_scaled = bradley_terry_counts(*comparisons, win_weight, tie_weight, solver, smoothing)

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
        scores=_best_first(scores, index[present], bradley_terry.__name__),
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
        tolerance: The largest change of a log-score, and of v relative to it, in the last iteration.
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
    limit: int = LIMIT,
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
        tolerance: The largest change of a log-score, and of v relative to it, in the last iteration.
        limit: The maximum number of iterations.

    Returns:
        The Newman's result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)
    _check_limit(limit)
    _check_tolerance(tolerance)
    _check_non_negative(v_init=v_init)

    comparisons = _comparisons(xs, ys, winners, weights, index)
    index = comparisons[-1]
    win_matrix, tie_matrix, present = newman_counts(*comparisons, win_weight, tie_weight, solver)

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
        scores=_best_first(scores, index[present], newman.__name__),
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
    xs_indexed, ys_indexed, winners, weights, index = _comparisons(xs, ys, winners, weights, index)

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
        scores=_best_first(scores[present], index[present], elo.__name__),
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
        tolerance: The largest norm of the change of the scores in the last iteration.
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
    limit: int = LIMIT,
) -> EigenResult:
    """
    Compute the eigenvalue-based scores.

    The score of an element grows with its number of comparisons, so a new element with few of them ranks low
    however good it is. A warning names the elements with less than half of the comparisons of another.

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
        tolerance: The largest norm of the change of the scores in the last iteration.
        limit: The maximum number of iterations.

    Returns:
        The eigenvalue result.

    """
    _check_non_negative(win_weight=win_weight, tie_weight=tie_weight)
    _check_limit(limit)
    _check_tolerance(tolerance)

    comparisons = _counted_comparisons(xs, ys, winners, weights, index)
    index = comparisons[-1]
    matrix, present = eigen_counts(*comparisons, win_weight, tie_weight, solver)

    scores: npt.NDArray[np.float64]

    if solver == "pyo3":
        scores, iterations, converged = _brzo.eigen(matrix=matrix, tolerance=tolerance, limit=limit)
    else:
        scores, iterations, converged = eigen_naive(matrix=matrix, tolerance=tolerance, limit=limit)

    _warn_unless_converged(eigen.__name__, limit, converged=converged)

    return EigenResult(
        scores=_best_first(scores, index[present], eigen.__name__),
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
        tolerance: The largest norm of the change of the scores in the last iteration.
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
    limit: int = LIMIT,
) -> PageRankResult:
    """
    Compute the PageRank scores.

    The score of an element grows with its number of comparisons, so a new element with few of them ranks low
    however good it is. A warning names the elements with less than half of the comparisons of another.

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
        tolerance: The largest norm of the change of the scores in the last iteration.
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

    xs_indexed, ys_indexed, winners, weights, index = _counted_comparisons(xs, ys, winners, weights, index)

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
        scores=_best_first(scores, index[present], pagerank.__name__),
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
