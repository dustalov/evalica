from __future__ import annotations

import warnings
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import pandas as pd
import pytest
from evalica import WINNERS, ConvergenceWarning, Winner
from hypothesis import assume
from hypothesis import strategies as st
from hypothesis.strategies import composite

if TYPE_CHECKING:
    from collections.abc import Generator

    from _pytest.fixtures import TopRequest
    from hypothesis.strategies import DrawFn


class Comparison(NamedTuple):
    """A tuple holding comparison data."""

    xs: list[str]
    ys: list[str]
    winners: list[Winner]
    weights: list[float] | None = None


def enumerate_sizes(n: int) -> list[tuple[int, ...]]:
    return [xs for xs in product([0, 1], repeat=n) if 0 < sum(xs) < n]


@contextmanager
def convergence_warnings() -> Generator[list[str]]:
    """Record the convergence warnings instead of failing on them; any other warning still fails."""
    messages: list[str] = []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        yield messages

    messages.extend(str(warning.message) for warning in caught if issubclass(warning.category, ConvergenceWarning))


MAPPING = {
    "left": Winner.X,
    "right": Winner.Y,
    "tie": Winner.Draw,
}


@composite
def comparisons(
    draw: DrawFn,
    shape: Literal["good", "bad"] = "good",
) -> Comparison:
    length = draw(st.integers(0, 5))

    if shape == "good":
        xs = st.lists(st.text(max_size=length), min_size=length, max_size=length)
        ys = st.lists(st.text(max_size=length), min_size=length, max_size=length)
        winners = st.lists(st.sampled_from(WINNERS), min_size=length, max_size=length)
        weights = st.lists(
            st.floats(min_value=0, max_value=1e300, allow_nan=False),
            min_size=length,
            max_size=length,
        )
    else:
        min_x, min_y, min_z = draw(st.sampled_from(enumerate_sizes(3)))

        length_x, length_y, length_z = (1 + length) * min_x, (1 + length) * min_y, (1 + length) * min_z

        xs = st.lists(st.text(max_size=length_x), min_size=length_x, max_size=length_x)
        ys = st.lists(st.text(max_size=length_y), min_size=length_y, max_size=length_y)
        winners = st.lists(st.sampled_from(WINNERS), min_size=length_z, max_size=length_z)
        weights = st.lists(
            st.floats(min_value=0, max_value=1e300, allow_nan=False),
            min_size=length_z,
            max_size=length_z,
        )

    has_weights = draw(st.booleans())

    return Comparison(xs=draw(xs), ys=draw(ys), winners=draw(winners), weights=draw(weights) if has_weights else None)


@pytest.fixture
def simple() -> Comparison:
    df_simple = pd.read_csv(Path(__file__).resolve().parent / "simple.csv", dtype=str)

    xs = df_simple["left"].tolist()
    ys = df_simple["right"].tolist()
    winners = df_simple["winner"].map(MAPPING).tolist()

    return Comparison(xs=xs, ys=ys, winners=winners)


@pytest.fixture
def simple_golden() -> pd.DataFrame:
    df_golden = pd.read_csv(Path(__file__).resolve().parent / "simple-golden.csv", dtype=str)

    df_golden["score"] = df_golden["score"].astype(float)

    return df_golden


@pytest.fixture
def food() -> Comparison:
    df_food = pd.read_csv(Path(__file__).resolve().parent / "food.csv", dtype=str)

    xs = df_food["left"].tolist()
    ys = df_food["right"].tolist()
    winners = df_food["winner"].map(MAPPING).tolist()

    return Comparison(xs=xs, ys=ys, winners=winners)


@pytest.fixture
def food_golden() -> pd.DataFrame:
    df_golden = pd.read_csv(Path(__file__).resolve().parent / "food-golden.csv", dtype=str)

    df_golden["score"] = df_golden["score"].astype(float)

    return df_golden


@pytest.fixture
def llmfao() -> Comparison:
    df_llmfao = pd.read_csv(Path(__file__).resolve().parent / "llmfao.csv", dtype=str)

    xs = df_llmfao["left"].tolist()
    ys = df_llmfao["right"].tolist()
    winners = df_llmfao["winner"].map(MAPPING).tolist()

    return Comparison(xs=xs, ys=ys, winners=winners)


@pytest.fixture
def llmfao_golden() -> pd.DataFrame:
    df_golden = pd.read_csv(Path(__file__).resolve().parent / "llmfao-golden.csv", dtype=str)

    df_golden["score"] = df_golden["score"].astype(float)

    return df_golden


@pytest.fixture
def codings() -> pd.DataFrame:
    """https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf"""
    return pd.read_csv(Path(__file__).resolve().parent / "codings.csv", header=None)


@pytest.fixture
def gcl() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).resolve().parent / "gcl.csv", header=None, dtype=str)


@composite
def rating_dataframes(
    draw: st.DrawFn,
    min_observers: int = 2,
    max_observers: int = 5,
    min_units: int = 2,
    max_units: int = 8,
) -> pd.DataFrame:
    n_observers = draw(st.integers(min_observers, max_observers))
    n_units = draw(st.integers(min_units, max_units))

    values = st.sampled_from([None, 1, 2, 3, 4, 5])

    rows = []
    for _ in range(n_observers):
        row = [draw(values) for _ in range(n_units)]
        rows.append(row)

    df = pd.DataFrame(rows)

    valid_counts = df.notna().sum(axis=0)
    assume((valid_counts > 1).any())

    return df


DATASETS = frozenset(("simple", "food", "llmfao"))


@pytest.fixture
def comparison(request: TopRequest, dataset: str) -> Comparison:
    assert dataset in DATASETS, f"unknown dataset: {dataset}"

    return cast("Comparison", request.getfixturevalue(dataset))


@pytest.fixture
def comparison_golden(request: TopRequest, dataset: str, algorithm: str) -> pd.Series[float]:
    assert dataset in DATASETS, f"unknown dataset: {dataset}"

    df_golden = cast("pd.DataFrame", request.getfixturevalue(f"{dataset}_golden"))

    df_slice = df_golden[df_golden["algorithm"] == algorithm][["item", "score"]].set_index("item")

    series = cast("pd.Series[float]", df_slice.squeeze())
    series.index.name = None
    series.name = algorithm

    return series
