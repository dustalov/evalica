from __future__ import annotations

import hypothesis.strategies as st
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from hypothesis import given
from hypothesis.extra.numpy import arrays

import evalica
from evalica import Winner


@st.composite
def tables(draw: st.DrawFn, *, complete: bool = False) -> pd.DataFrame:
    n_models = draw(st.integers(2, 6))
    n_benchmarks = draw(st.integers(1, 4))
    values = draw(arrays(np.float64, (n_models, n_benchmarks), elements=st.integers(0, 4).map(float)))

    if not complete:
        holes = draw(arrays(np.bool_, (n_models, n_benchmarks)))
        values[holes] = np.nan

    return pd.DataFrame(
        values,
        index=[f"m{i}" for i in range(n_models)],
        columns=[f"b{j}" for j in range(n_benchmarks)],
    )


@given(table=tables(complete=True))
def test_counting_on_complete_table_is_borda(table: pd.DataFrame) -> None:
    result = evalica.counting(**evalica.table_pairs(table))

    ranks = table.rank(method="average") - 1
    borda = ranks.sum(axis=1)

    pd.testing.assert_series_equal(
        result.scores.reindex(table.index),
        borda.reindex(table.index),
        check_names=False,
    )


@given(table=tables())
def test_monotone_rescaling_changes_nothing(table: pd.DataFrame) -> None:
    rescaled = pd.DataFrame(np.exp(table.to_numpy()) * 3 - 7, index=table.index, columns=table.columns)

    pairs, pairs_rescaled = evalica.table_pairs(table), evalica.table_pairs(rescaled)

    for key in ("xs", "ys", "winners", "weights"):
        assert pairs_rescaled[key] == pairs[key]


@given(table=tables(), weights=arrays(np.float64, 4, elements=st.floats(0, 10)))
def test_pairs_follow_the_cells(table: pd.DataFrame, weights: npt.NDArray[np.float64]) -> None:
    benchmark_weights = dict(zip(table.columns, weights.tolist(), strict=False))
    pairs = evalica.table_pairs(table, weights=benchmark_weights)

    expected = []

    for benchmark in table.columns:
        for i, x in enumerate(table.index):
            for y in table.index[i + 1 :]:
                a, b = table.loc[x, benchmark], table.loc[y, benchmark]

                if not (np.isnan(a) or np.isnan(b)):
                    winner = Winner.X if a > b else Winner.Y if a < b else Winner.Draw
                    expected.append((x, y, winner, benchmark_weights[benchmark]))

    assert list(zip(pairs["xs"], pairs["ys"], pairs["winners"], pairs["weights"], strict=True)) == expected
    assert pairs["index"].equals(table.index)


def test_model_without_scores_is_absent() -> None:
    table = pd.DataFrame({"b0": [1.0, 2.0, np.nan], "b1": [3.0, 1.0, np.nan]}, index=["a", "b", "c"])

    result = evalica.bradley_terry(**evalica.table_pairs(table))

    assert list(result.absent) == ["c"]
    assert sorted(result.scores.index) == ["a", "b"]


@pytest.mark.parametrize(
    ("table", "weights", "error", "match"),
    [
        (pd.DataFrame({"b": [1.0, 2.0]}, index=["a", "a"]), None, ValueError, "one row"),
        (pd.DataFrame({"b": [1.0, "x"]}, index=["a", "c"]), None, ValueError, "hold numbers"),
        (pd.DataFrame({"b": [1.0, "2"]}, index=["a", "c"]), None, ValueError, "hold numbers"),
        (pd.DataFrame({"b": [True, False]}, index=["a", "c"]), None, ValueError, "hold numbers"),
        (pd.DataFrame({"b": [1.0, np.inf]}, index=["a", "c"]), None, ValueError, "finite numbers"),
        (pd.DataFrame([[1.0, 2.0], [2.0, 1.0]], columns=["b", "b"], index=["a", "c"]), None, ValueError, "one column"),
        (
            pd.DataFrame({"b": [1.0, 2.0]}, index=["a", "c"]),
            pd.Series([1.0, 2.0], index=["b", "b"]),
            ValueError,
            "one value per benchmark",
        ),
        (pd.DataFrame({"b": [1.0, 2.0]}, index=["a", "c"]), {"z": 1.0}, ValueError, r"no values for \['b'\]"),
        (pd.DataFrame({"b": [1.0, 2.0]}, index=["a", "c"]), {"b": -1.0}, ValueError, "non-negative"),
        ([[1.0, 2.0]], None, TypeError, "DataFrame"),
    ],
)
def test_table_pairs_errors(
    table: object,
    weights: dict[str, float] | None,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        evalica.table_pairs(table, weights=weights)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
