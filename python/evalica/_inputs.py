"""The checks and the conversions of the input, which every function shares."""

from __future__ import annotations

import math
import numbers
import sys
import warnings
from collections.abc import Callable, Collection, Hashable, Iterable
from enum import IntEnum
from itertools import chain
from typing import Any, Protocol, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._clusters import count_clusters
from ._errors import (
    EvalicaWarning,
    LengthMismatchError,
    SelfComparisonWarning,
    SmallSampleWarning,
    UnevenComparisonsWarning,
    UnknownWinnerError,
    WeightError,
    _listing,
)
from ._solver import PYO3_AVAILABLE, _brzo


class Winner(IntEnum):
    """The outcome of the pairwise comparison."""

    Draw = 0
    """There is a tie."""

    X = 1
    """The first element won."""

    Y = 2
    """The second element won."""


WINNERS = list(Winner)
"""Known values of Winner."""

FEW_CLUSTERS = 30
"""
The number of effective clusters below which the intervals get a warning.

Cameron and Miller (2015), Section VI: with few clusters, the intervals are too narrow. They give no exact limit:
few means fewer than 20 to 50 clusters, and 30 lies in this range. Without clusters, every comparison is its own.
MacKinnon et al. (2023), Section 7: an effective number much smaller than the number of clusters is a useful warning.
"""

T = TypeVar("T", bound=Hashable)
"""The compared elements."""


class Table(Protocol):
    """A table of another library that converts to pandas, such as Polars or PyArrow."""

    @property
    def shape(self) -> tuple[int, ...]:
        """The numbers of rows and columns."""

    def to_pandas(self) -> pd.DataFrame:
        """Return the table as a pandas one."""


def as_pandas(table: Any) -> Any:  # noqa: ANN401
    """Return a table of another library as a pandas one, to read its column names; leave anything else as it is."""
    return table.to_pandas() if hasattr(table, "to_pandas") and len(getattr(table, "shape", ())) == 2 else table  # noqa: PLR2004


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


def check_resamples(n_resamples: object) -> None:
    """Raise an error unless there are at least two resamples, as one has no standard error."""
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)) or n_resamples < 2:  # noqa: PLR2004
        msg = "n_resamples must be an integer of at least 2"
        raise ValueError(msg)


def _check_confidence_level(confidence_level: float) -> None:
    if not 0.0 < confidence_level < 1.0:
        msg = "confidence_level must be between 0 and 1"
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


def _as_list(xs: Collection[T]) -> list[T]:
    """Return the elements as a list of Python values; iterating over a PyArrow column would give its own scalars."""
    to_pylist: Callable[[], list[T]] | None = getattr(xs, "to_pylist", None)
    return list(xs) if to_pylist is None else to_pylist()


def check_strings(values: object, name: str) -> None:
    """Raise an error if NumPy made a string of a missing value, as `np.array(["a", np.nan])` does."""
    if isinstance(values, np.ndarray) and values.dtype.kind == "U" and np.any(values == "nan"):
        msg = f"NumPy turned a missing {name} among strings into 'nan'; pass a list or an array of objects"
        raise ValueError(msg)


def check_unique(labels: pd.Index, name: str) -> None:
    """Raise an error that names the labels that repeat, if any do."""
    if not labels.is_unique:
        repeated = labels[labels.duplicated()].unique().tolist()
        msg = f"{name} must have unique labels; repeated: {_listing(repeated)}"
        raise ValueError(msg)


def _wrap_winners(winners: Collection[Winner] | npt.NDArray[Any]) -> npt.NDArray[np.uint8]:
    """Return the codes of the winners; booleans are rejected, as False would be taken for a tie."""
    if isinstance(winners, (np.ndarray, pd.Series)) and np.asarray(winners).dtype.kind in "iu":
        array = np.asarray(winners)
    else:
        winners = winners if isinstance(winners, list) else _as_list(winners)

        if not {bool, np.bool_}.isdisjoint(map(type, winners)):
            raise _unknown_winner(winners)

        try:
            array = np.frombuffer(bytes(winners), np.uint8)
        except (TypeError, ValueError) as e:
            raise _unknown_winner(winners) from e

    if array.ndim != 1:
        msg = "winners must be one-dimensional"
        raise UnknownWinnerError(msg)

    if not (np.min(array, initial=0) >= min(WINNERS) and np.max(array, initial=0) <= max(WINNERS)):
        raise _unknown_winner(array.tolist())

    return array.astype(np.uint8, copy=False)


def _unknown_winner(winners: Collection[Any]) -> UnknownWinnerError:
    unknown = next(
        winner
        for winner in winners
        if isinstance(winner, bool) or not isinstance(winner, numbers.Integral) or winner not in WINNERS
    )
    msg = f"invalid winner value {unknown!r}; use Winner.X, Winner.Y or Winner.Draw"
    return UnknownWinnerError(msg)


def _wrap_indices(indices: Collection[int], total: int) -> npt.NDArray[np.uintp]:
    if PYO3_AVAILABLE and isinstance(indices, list):
        indexed: npt.NDArray[np.uintp] = _brzo.indices(indices, total)
        return indexed

    items = indices if isinstance(indices, np.ndarray) else _as_list(indices)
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


def _collected(xs: Collection[T]) -> Collection[T]:
    """Return the elements as an array or a list, as an iterator can be read only once."""
    return xs if isinstance(xs, (list, *_ARRAY_TYPES)) else _as_list(xs)


def _unique(xs: Collection[T]) -> Iterable[T]:
    return pd.unique(xs) if isinstance(xs, _ARRAY_TYPES) else xs


def _as_index(xs: Collection[T]) -> pd.Index:
    return pd.Index(_collected(xs))


def _indexing(
    xs: Collection[T],
    ys: Collection[T],
    index: pd.Index | Collection[Hashable] | None = None,
) -> tuple[npt.NDArray[np.uintp], npt.NDArray[np.uintp], pd.Index]:
    xs, ys = _collected(xs), _collected(ys)

    for values in (xs, ys, index):
        check_strings(values, "element")

    if index is None:
        index = pd.Index(list(dict.fromkeys(chain(_unique(xs), _unique(ys)))))
    elif not isinstance(index, pd.Index):
        index = _as_index(index)

    check_unique(index, "index")

    if index.hasnans:
        msg = "elements must not be missing; leave out the comparisons without both elements"
        raise ValueError(msg)

    left, right = _as_index(xs), _as_index(ys)
    xi, yi = index.get_indexer(left), index.get_indexer(right)

    if (xi < 0).any() or (yi < 0).any():
        unknown = left[xi < 0].append(right[yi < 0]).unique()
        msg = f"index has no {unknown.tolist()}"
        raise ValueError(msg)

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

    check_strings(clusters, "cluster")
    codes, _ = pd.factorize(pd.Series(_as_list(clusters), dtype=object))

    if (codes < 0).any():
        msg = "clusters must not be missing"
        raise ValueError(msg)

    return codes.astype(np.int64)


def few_clusters(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    winners: npt.NDArray[np.uint8],
    weights: npt.NDArray[np.float64],
    groups: npt.NDArray[np.int64],
    index: pd.Index,
    *,
    clustered: bool,
) -> SmallSampleWarning | None:
    """
    Return a warning when the comparisons of some elements have fewer than `FEW_CLUSTERS` effective clusters.

    Take only the comparisons of two different elements that count. The number of clusters comes from the shares
    that the elements won, not from a fit, so that it is the same for every method.
    """
    elements = np.concatenate((xs, ys)).astype(np.intp)
    sizes = np.tile(weights, 2)
    won = np.select([winners == Winner.X, winners == Winner.Y], [1.0, 0.0], 0.5)
    amounts = sizes * np.concatenate((won, 1.0 - won))
    n_clusters, effective = count_clusters(elements, np.tile(groups, 2), sizes, amounts, len(index))
    few = (n_clusters > 0) & (effective < FEW_CLUSTERS)

    if not few.any():
        return None

    uneven = "effective " if (effective < n_clusters)[few].any() else ""
    unit = f"{uneven}{'clusters' if clustered else 'comparisons'}"
    return SmallSampleWarning(int(np.min(effective[few])), FEW_CLUSTERS, unit, index[few].tolist())


def self_comparisons(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    weights: npt.NDArray[np.float64],
) -> SelfComparisonWarning | None:
    """Return a warning when elements are compared with themselves, which every method leaves out."""
    count = int(np.sum((xs == ys) & (weights > 0)))
    return SelfComparisonWarning(count, int(np.sum(weights > 0))) if count else None


def uneven_comparisons(
    xs: npt.NDArray[np.uintp],
    ys: npt.NDArray[np.uintp],
    weights: npt.NDArray[np.float64],
    index: pd.Index,
) -> UnevenComparisonsWarning | None:
    """
    Return a warning when some elements have less than half of the comparisons of the one with the most.

    It concerns the methods whose scores grow with the number of comparisons. With half of them, an element that wins
    all has as many wins as one that wins every second, so the limit is a rule of thumb.
    """
    used = (xs != ys) & (weights > 0)

    if not used.any():
        return None

    if not used.all():
        xs, ys, weights = xs[used], ys[used], weights[used]

    elements = np.concatenate((xs, ys)).astype(np.intp, copy=False)
    scaled = weights / np.max(weights)
    totals = np.bincount(elements, np.concatenate((scaled, scaled)), minlength=len(index))
    few = totals < np.max(totals) / 2

    if few.any():
        few &= np.bincount(elements, minlength=len(index)) > 0

    if not few.any():
        return None

    most, *_ = index[[int(np.argmax(totals))]].tolist()
    return UnevenComparisonsWarning(most, index[few].tolist())


def warn(problem: EvalicaWarning | None) -> None:
    """Warn about the problem, if there is one, at the line outside the package that called it, as pandas does."""
    if problem is None:
        return

    frame, stacklevel = sys._getframe(1), 2  # noqa: SLF001

    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith(f"{__package__}._"):
        frame, stacklevel = frame.f_back, stacklevel + 1

    warnings.warn(problem, stacklevel=stacklevel)
