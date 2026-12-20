from __future__ import annotations

from typing import TYPE_CHECKING

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis.extra.numpy import arrays
from scipy.special import ndtri

import evalica

if TYPE_CHECKING:
    import numpy.typing as npt

Z = float(ndtri(0.975))


@st.composite
def score_sets(draw: st.DrawFn) -> tuple[pd.Series[float], npt.NDArray[np.float64]]:
    n = draw(st.integers(1, 7))
    values = draw(arrays(np.float64, n, elements=st.floats(-10, 10), unique=True))
    stderr = draw(arrays(np.float64, n, elements=st.floats(0.01, 3)))
    return pd.Series(values, index=[f"m{i}" for i in range(n)]), stderr


@given(data=score_sets(), simultaneous=st.booleans())
def test_rank_bounds(data: tuple[pd.Series[float], npt.NDArray[np.float64]], *, simultaneous: bool) -> None:
    scores, stderr = data
    board = evalica.rank_intervals(scores, stderr=stderr, simultaneous=simultaneous, n_simulations=500, random_state=0)

    assert list(board.scores) == sorted(scores, reverse=True)
    assert (board.rank_low >= 1).all()
    assert (board.rank_low <= board.rank_high).all()
    assert (board.rank_high <= len(scores)).all()
    assert (board.low <= board.scores).all()
    assert (board.scores <= board.high).all()
    assert board.tied_with_leader.iloc[0]
    if simultaneous:
        assert (board.rank_low == 1 + board.better.sum(axis=0)).all()
        assert (board.rank_high == len(scores) - board.better.sum(axis=1)).all()
    else:
        assert (board.rank_low >= 1 + board.better.sum(axis=0)).all()
        assert (board.rank_high <= len(scores) - board.better.sum(axis=1)).all()
    assert board.to_frame().index.equals(board.scores.index)


@given(data=score_sets())
def test_tiny_stderr_gives_point_ranks(data: tuple[pd.Series[float], npt.NDArray[np.float64]]) -> None:
    scores = data[0].round()
    scores += np.arange(len(scores)) * 100
    board = evalica.rank_intervals(scores, stderr=np.full(len(scores), 1e-3), n_simulations=500, random_state=0)

    expected = np.arange(1, len(scores) + 1)
    np.testing.assert_array_equal(board.rank_low, expected)
    np.testing.assert_array_equal(board.rank_high, expected)


@given(data=score_sets(), seed=st.integers(0, 2**32 - 1))
def test_relabelling_permutes(data: tuple[pd.Series[float], npt.NDArray[np.float64]], seed: int) -> None:
    scores, stderr = data
    permutation = np.random.default_rng(seed).permutation(len(scores))
    shuffled = scores.iloc[permutation]

    board = evalica.rank_intervals(scores, stderr=pd.Series(stderr, index=scores.index), random_state=0)
    board_shuffled = evalica.rank_intervals(
        shuffled,
        stderr=pd.Series(stderr, index=scores.index),
        random_state=0,
    )

    pd.testing.assert_frame_equal(board.to_frame(), board_shuffled.to_frame().loc[board.scores.index])


@given(data=score_sets())
def test_stderr_is_diagonal_cov(data: tuple[pd.Series[float], npt.NDArray[np.float64]]) -> None:
    scores, stderr = data

    from_stderr = evalica.rank_intervals(scores, stderr=stderr, n_simulations=500, random_state=1)
    from_cov = evalica.rank_intervals(scores, cov=np.diag(stderr**2), n_simulations=500, random_state=1)

    pd.testing.assert_frame_equal(from_stderr.to_frame(), from_cov.to_frame())
    assert from_stderr.basis == "summaries"
    assert from_cov.basis == "covariance"


def test_separated_and_tied() -> None:
    scores = pd.Series({"a": 10.0, "b": 9.9, "c": 0.0})
    board = evalica.rank_intervals(scores, stderr=[1.0, 1.0, 1.0], random_state=0)

    assert board.rank_low.to_dict() == {"a": 1, "b": 1, "c": 3}
    assert board.rank_high.to_dict() == {"a": 2, "b": 2, "c": 3}
    assert board.tied_with_leader.to_dict() == {"a": True, "b": True, "c": False}


def test_draws_with_missing() -> None:
    rng = np.random.default_rng(0)
    scores = pd.Series({"a": 3.0, "b": 2.0, "c": 0.0})
    draws = pd.DataFrame(rng.normal(scores.to_numpy(), 0.1, size=(500, 3)), columns=scores.index)
    draws.loc[:99, "c"] = np.nan

    board = evalica.rank_intervals(scores, draws=draws)

    assert board.missing.to_dict() == {"a": 0.0, "b": 0.0, "c": 0.2}
    assert board.rank_low.to_dict() == {"a": 1, "b": 2, "c": 3}
    assert board.rank_high.to_dict() == {"a": 1, "b": 2, "c": 3}
    assert board.basis == "draws"


def test_bootstrap_draws() -> None:
    xs = ["a", "a", "b", "b", "c", "c"] * 20
    ys = ["b", "c", "c", "a", "a", "b"] * 20
    x, y, draw = evalica.Winner.X, evalica.Winner.Y, evalica.Winner.Draw
    winners = [x, x, x, x, y, draw] * 20
    winners[3::12] = [y] * len(winners[3::12])

    result = evalica.bootstrap(evalica.bradley_terry, xs, ys, winners, n_resamples=200, random_state=0)
    board = evalica.rank_intervals(result.result.scores, draws=result.distribution)

    assert board.scores.index[0] == "a"
    assert set(board.scores.index) == {"a", "b", "c"}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "exactly one"),
        ({"stderr": [1.0, 1.0], "cov": np.eye(2)}, "exactly one"),
        ({"stderr": [1.0, 0.0]}, "stderr must be finite and positive"),
        ({"stderr": [1.0]}, "stderr must have 2 values"),
        ({"cov": np.array([[1.0, 2.0], [0.0, 1.0]])}, "symmetric"),
        ({"cov": np.array([[1.0, 2.0], [2.0, 1.0]])}, "positive semi-definite"),
        ({"cov": np.eye(3)}, "2 x 2"),
        ({"draws": np.ones((5, 3))}, "resamples x 2"),
        ({"draws": pd.DataFrame({"a": [1.0]})}, "no values for"),
        ({"cov": pd.DataFrame(np.eye(2), index=["a", "x"], columns=["a", "b"])}, r"cov has no rows for \['b'\]"),
        ({"cov": pd.DataFrame(np.eye(3), index=["a", "b", "b"], columns=["a", "b", "c"])}, "unique labels"),
        ({"draws": pd.DataFrame(np.ones((3, 3)), columns=["a", "b", "b"])}, "unique labels"),
        ({"draws": np.array([[1.0, np.nan], [0.5, np.nan]])}, r"at least two draws: \['b'\]"),
        ({"draws": np.array([[1.0, 0.0], [0.5, np.nan]])}, r"at least two draws: \['b'\]"),
        ({"stderr": [1.0, 1.0], "n_simulations": 0}, "n_simulations must be a positive integer"),
        ({"stderr": [1.0, 1.0], "n_simulations": 10.5}, "n_simulations must be a positive integer"),
        ({"stderr": [1.0, 1.0], "confidence_level": 1.0}, "confidence_level"),
        ({"cov": np.array([[1.0, np.inf], [np.inf, 1.0]])}, "cov must be finite"),
        ({"draws": np.array([[1.0, 0.0], [np.inf, 0.0]])}, "draws must be finite or NaN"),
    ],
)
def test_rank_intervals_errors(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        evalica.rank_intervals(pd.Series({"a": 1.0, "b": 0.0}), **kwargs)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("scores", "match"),
    [
        (pd.Series([], dtype=np.float64), "scores must not be empty"),
        (pd.Series([1.0, 0.0], index=["a", "a"]), "scores must have unique labels"),
        (pd.Series({"a": 1.0, "b": np.nan}), "scores must be finite"),
    ],
)
def test_rank_intervals_bad_scores(scores: pd.Series[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        evalica.rank_intervals(scores, stderr=np.ones(len(scores)))


def test_rank_intervals_needs_series() -> None:
    with pytest.raises(TypeError, match="pandas Series"):
        evalica.rank_intervals([1.0, 0.0], stderr=[1.0, 1.0])  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]


def test_bradley_terry_covariance_matches_bootstrap() -> None:
    rng = np.random.default_rng(0)
    strengths = np.linspace(-1, 1, 5)
    xs = rng.integers(0, 5, 3000)
    ys = (xs + rng.integers(1, 5, 3000)) % 5
    wins = rng.random(3000) < 1 / (1 + np.exp(strengths[ys] - strengths[xs]))
    winners = np.where(wins, evalica.Winner.X, evalica.Winner.Y).tolist()
    xs_labels, ys_labels = [f"m{i}" for i in xs], [f"m{i}" for i in ys]

    cov = evalica.bradley_terry_covariance(xs_labels, ys_labels, winners)
    result = evalica.bootstrap(evalica.bradley_terry, xs_labels, ys_labels, winners, n_resamples=500, random_state=0)
    draws = result.distribution.apply(np.log)
    draws = draws.sub(draws.mean(axis=1), axis=0)

    np.testing.assert_allclose(np.sqrt(np.diag(cov)), draws.std()[cov.index], rtol=0.15)
