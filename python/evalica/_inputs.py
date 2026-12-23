"""The checks and the conversions of the input, which every function shares."""

from __future__ import annotations

import math
import numbers
import sys
import warnings
from collections.abc import Collection, Hashable, Iterable
from enum import IntEnum
from itertools import chain
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._errors import LengthMismatchError, UnknownWinnerError, WeightError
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
The number of clusters below which the intervals get a warning.

Cameron and Miller (2015), Section VI: with few clusters, the intervals are too narrow. They give no exact limit:
few means fewer than 20 to 50 clusters, and 30 lies in this range.
"""

T = TypeVar("T", bound=Hashable)
"""The compared elements."""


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


def check_positive(name: str, value: object) -> None:
    """Raise an error that names the argument unless it is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        msg = f"{name} must be a positive integer"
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


def warn_if_few_clusters(groups: npt.NDArray[np.int64], *, clustered: bool) -> None:
    """Warn that the intervals can be too narrow with fewer than `FEW_CLUSTERS` clusters."""
    n_clusters = len(np.unique(groups))

    if clustered and 0 < n_clusters < FEW_CLUSTERS:
        warnings.warn(
            f"only {n_clusters} clusters; with fewer than {FEW_CLUSTERS}, the intervals can be too narrow",
            UserWarning,
            stacklevel=3,
        )
