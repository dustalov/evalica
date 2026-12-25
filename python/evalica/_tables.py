"""The conversion of a table of models and benchmarks into pairwise comparisons."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import pandas as pd

from ._errors import WeightError
from ._inputs import Winner

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    import numpy.typing as npt


class TablePairs(TypedDict):
    """
    Pairwise comparisons for any pairwise method: `bradley_terry(**table_pairs(table))`.

    Attributes:
        xs: The left-hand side elements.
        ys: The right-hand side elements.
        winners: The winner elements.
        weights: The weight of every comparison, which is the weight of its benchmark.
        index: All the elements of the table, including those without comparisons.

    """

    xs: list[Hashable]
    ys: list[Hashable]
    winners: list[Winner]
    weights: list[float]
    index: pd.Index


def table_pairs(table: pd.DataFrame, *, weights: Mapping[Any, float] | pd.Series[float] | None = None) -> TablePairs:
    """
    Turn a table of models and benchmarks into pairwise comparisons.

    Every benchmark compares every two models that have a score on it: the higher score wins,
    and equal scores tie (Levtsov & Ustalov, 2025). The columns can be items instead of benchmarks.
    A missing score (NaN) gives no comparisons, so models run on fewer
    benchmarks are not penalised, as long as the method is not `counting`, whose totals reward coverage.
    Pass the result to any pairwise method, such as `bradley_terry(**table_pairs(table))`.

    Negate the columns where lower is better, and select the columns to rank on a subset.
    A summary table has no sampling unit, so it gives a ranking, not intervals;
    check its robustness with `scipy.stats.kendalltau` instead. When the columns are items, `leaderboard` gives
    the intervals; `covariance` needs the column of every comparison as its cluster, as they all share the item.

    Args:
        table: The scores with one row per model and one column per benchmark; higher is better.
        weights: The weight of every benchmark; all are 1 by default.

    Returns:
        The comparisons, their weights, and the index of the models.

    """
    if not isinstance(table, pd.DataFrame):
        msg = "table must be a pandas DataFrame with one row per model and one column per benchmark"
        raise TypeError(msg)

    if table.index.has_duplicates:
        msg = f"every model must have one row: {table.index[table.index.duplicated()].unique().tolist()}"
        raise ValueError(msg)

    if table.columns.has_duplicates:
        msg = f"every benchmark must have one column: {table.columns[table.columns.duplicated()].unique().tolist()}"
        raise ValueError(msg)

    non_numeric = table.map(lambda value: isinstance(value, (str, bytes, bool, np.bool_))).to_numpy().any()
    values = table.apply(pd.to_numeric, errors="coerce").where(table.notna())

    if non_numeric or values.notna().sum().sum() < table.notna().sum().sum():
        msg = "table must hold numbers, with NaN for missing scores"
        raise ValueError(msg)

    if np.isinf(values.to_numpy(dtype=np.float64)).any():
        msg = "table must hold finite numbers, with NaN for missing scores"
        raise ValueError(msg)

    benchmark_weights = _benchmark_weights(weights, table.columns)
    rows, cols = np.triu_indices(len(table), k=1)
    xs: list[npt.NDArray[np.intp]] = []
    ys: list[npt.NDArray[np.intp]] = []
    winners: list[npt.NDArray[np.uint8]] = []
    pair_weights: list[npt.NDArray[np.float64]] = []

    for column, weight in zip(table.columns, benchmark_weights, strict=True):
        scores = values[column].to_numpy(dtype=np.float64)
        both = ~np.isnan(scores[rows]) & ~np.isnan(scores[cols])
        x, y = rows[both], cols[both]
        outcome = np.select([scores[x] > scores[y], scores[x] < scores[y]], [Winner.X, Winner.Y], Winner.Draw)

        xs.append(x)
        ys.append(y)
        winners.append(outcome.astype(np.uint8))
        pair_weights.append(np.full(len(x), weight))

    labels = table.index

    return TablePairs(
        xs=labels[np.concatenate(xs or [rows[:0]])].tolist(),
        ys=labels[np.concatenate(ys or [cols[:0]])].tolist(),
        winners=[Winner(winner) for winner in np.concatenate(winners or [np.zeros(0, dtype=np.uint8)])],
        weights=np.concatenate(pair_weights or [np.zeros(0)]).tolist(),
        index=labels,
    )


def _benchmark_weights(
    weights: Mapping[Any, float] | pd.Series[float] | None,
    columns: pd.Index,
) -> npt.NDArray[np.float64]:
    if weights is None:
        return np.ones(len(columns))

    series = pd.Series(weights, dtype=np.float64)

    if not series.index.is_unique:
        msg = "weights must have one value per benchmark"
        raise ValueError(msg)
    lost = columns.difference(series.index)

    if len(lost) > 0:
        msg = f"weights has no values for {lost.tolist()}"
        raise ValueError(msg)

    values: npt.NDArray[np.float64] = np.asarray(series.reindex(columns), dtype=np.float64)

    if not (np.isfinite(values).all() and (values >= 0).all()):
        msg = "weights must be finite and non-negative"
        raise WeightError(msg)

    return values
