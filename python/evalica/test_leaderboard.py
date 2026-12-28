from __future__ import annotations

import itertools
import re
import warnings
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, TypeAlias

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis.extra.numpy import arrays
from scipy.special import ndtri, stdtr, stdtrit

import evalica
from conftest import OtherTable
from evalica._leaderboard import _clearly_better, _estimated, _t_test, checked_scores

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from evalica import SolverName


def _half_width(n_clusters: int) -> float:
    """Return the half-width of a 95% interval in standard errors."""
    return float(-stdtrit(n_clusters - 1, 0.025))


@st.composite
def score_sets(draw: st.DrawFn) -> tuple[pd.Series[float], npt.NDArray[np.float64]]:
    n = draw(st.integers(1, 7))
    values = draw(arrays(np.float64, n, elements=st.floats(-10, 10), unique=True))
    stderr = draw(arrays(np.float64, n, elements=st.floats(0.01, 3)))
    return pd.Series(values, index=[f"m{i}" for i in range(n)]), stderr


levels = st.floats(0.01, 0.999)


ClusterCounts: TypeAlias = "int | npt.NDArray[np.int64] | None"


@st.composite
def cluster_counts(draw: st.DrawFn) -> ClusterCounts:
    """Give an unknown number of clusters, one for all, or one per element of up to seven."""
    count = st.integers(1, 20_000)
    return draw(st.none() | count | arrays(np.int64, 7, elements=count))


def _first(counts: ClusterCounts, n: int) -> ClusterCounts:
    """Return the numbers of clusters of the first n elements."""
    return counts[:n] if isinstance(counts, np.ndarray) else counts


def _table(rng: np.random.Generator, n_items: int = 400, models: int = 4) -> pd.DataFrame:
    rows = [
        (f"m{m}", f"i{i}", float(rng.random() < 0.4 + 0.05 * m), f"c{i // 10}")
        for m in range(models)
        for i in range(n_items)
    ]
    return pd.DataFrame(rows, columns=["model", "item", "score", "cluster"])


@given(data=score_sets(), confidence_level=levels, simultaneous=st.booleans())
def test_rank_bounds(
    data: tuple[pd.Series[float], npt.NDArray[np.float64]],
    confidence_level: float,
    *,
    simultaneous: bool,
) -> None:
    scores, stderr = data
    board = evalica.rank_intervals(
        scores,
        stderr=stderr,
        confidence_level=confidence_level,
        simultaneous=simultaneous,
    )

    assert not (board.better & board.better.T).to_numpy().any()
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


@given(data=score_sets(), n_clusters=st.none() | st.integers(2, 100), confidence_level=levels)
def test_ranks_follow_the_algorithm_of_bazylik_et_al(
    data: tuple[pd.Series[float], npt.NDArray[np.float64]],
    n_clusters: int | None,
    confidence_level: float,
) -> None:
    scores, stderr = data
    board = evalica.rank_intervals(scores, stderr=stderr, n_clusters=n_clusters, confidence_level=confidence_level)

    # Bazylik et al. (2024), arXiv:2402.00192, Algorithm 2.1 with Holm: the hypothesis with the l-th smallest
    # of the p-values is rejected when each of the first l is at most alpha / (their number + 1 - its place).
    point, variance = scores.to_numpy(), stderr**2
    pairs = [(i, j) for i in range(len(point)) for j in range(len(point)) if i != j]
    statistics = [(point[i] - point[j]) / np.sqrt(variance[i] + variance[j]) for i, j in pairs]
    p_values = stdtr(np.inf if n_clusters is None else n_clusters - 1, -np.array(statistics))
    n_better, n_worse = np.zeros(len(point)), np.zeros(len(point))

    for place, k in enumerate(np.argsort(p_values)):
        if p_values[k] > (1 - confidence_level) / (len(pairs) - place) or p_values[k] >= 0.5:
            break

        n_worse[pairs[k][0]] += 1
        n_better[pairs[k][1]] += 1

    np.testing.assert_array_equal(board.rank_low[scores.index], 1 + n_better)
    np.testing.assert_array_equal(board.rank_high[scores.index], len(point) - n_worse)


def _families(n: int, *, simultaneous: bool) -> npt.NDArray[np.bool_]:
    """Give the ordered pairs that are tested together: all of them, or for each element those with it."""
    pairs = ~np.eye(n, dtype=np.bool_)
    mine = np.eye(n, dtype=np.bool_)
    return pairs[np.newaxis] if simultaneous else pairs & (mine[:, :, np.newaxis] | mine[:, np.newaxis, :])


@pytest.mark.parametrize("simultaneous", [True, False])
def test_ranks_from_every_outcome_of_three_tests(*, simultaneous: bool) -> None:
    """
    The claims are those of closed testing, and without a false one, the ranks contain the true ones.

    A test matters only by how many of the levels alpha / 1, ..., alpha / 6 it passes, so these are all the cases.
    """
    orders = np.array([x for x in itertools.product(range(3), repeat=3) if set(x) == set(range(max(x) + 1))])
    cases = np.array(list(itertools.product(range(len(orders)), *[range(8)] * 3)))
    rows, columns = np.triu_indices(3, 1)
    places = np.zeros((len(cases), 3, 3), dtype=np.int64)
    places[:, rows, columns] = places[:, columns, rows] = cases[:, 1:]
    scores = orders[cases[:, 0]].astype(np.float64)
    delta = scores[:, :, np.newaxis] - scores[:, np.newaxis, :]

    # The statistic at the place p passes the first p levels, and the last place has no standard error.
    critical = -ndtri(0.05 / np.arange(1, 7))
    statistics = np.array([critical[0] / 2, *(critical[:-1] + critical[1:]) / 2, critical[-1] * 2, np.inf])[places]
    stderr = np.where(delta == 0, 1, np.abs(delta)) / statistics
    passed = np.where(delta > 0, places % 7, 0)

    degrees = np.full((3, 3), np.inf)
    results = [
        _clearly_better(score, _t_test(score, error, degrees), 0.95, simultaneous=simultaneous)
        for score, error in zip(scores, stderr, strict=True)
    ]
    better, n_better, n_worse = (np.array(values) for values in zip(*results, strict=True))
    allowed = np.broadcast_to(~np.eye(3, dtype=np.bool_), better.shape).copy()
    n_right_claims = 0

    for k, family in enumerate(_families(3, simultaneous=simultaneous)):
        pairs = np.argwhere(family)
        claims = np.broadcast_to(family, better.shape).copy()

        # Marcus et al. (1976), doi:10.1093/biomet/63.3.655: a hypothesis is rejected when the test of every set
        # of hypotheses with it rejects, here Bonferroni's.
        for size in range(1, len(pairs) + 1):
            for hypotheses in itertools.combinations(pairs, size):
                i, j = np.transpose(hypotheses)
                claims[:, i, j] &= (passed[:, i, j] >= size).any(axis=1, keepdims=True)

        allowed &= claims | ~family
        mine = slice(None) if simultaneous else [k]
        np.testing.assert_array_equal(n_better[:, mine], claims.sum(axis=1)[:, mine])
        np.testing.assert_array_equal(n_worse[:, mine], claims.sum(axis=2)[:, mine])

        for truth in orders:
            true = family & (truth[:, np.newaxis] <= truth)
            right = (passed[:, true] < true.sum()).all(axis=1)
            n_right_claims += n_better[right].sum()
            assert (n_better[right] <= (truth[:, np.newaxis] > truth).sum(axis=0))[:, mine].all()
            assert (n_worse[right] <= (truth[:, np.newaxis] < truth).sum(axis=0))[:, mine].all()

    assert n_right_claims > 0
    np.testing.assert_array_equal(better, allowed)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(
    data=score_sets(),
    errors=arrays(np.float64, 7, elements=st.floats(-1.5, 1.5)),
    n_clusters=st.none() | st.integers(2, 100),
    confidence_level=levels,
    simultaneous=st.booleans(),
)
def test_ranks_contain_the_truth_without_a_false_claim(
    data: tuple[pd.Series[float], npt.NDArray[np.float64]],
    errors: npt.NDArray[np.float64],
    n_clusters: int | None,
    confidence_level: float,
    solver: SolverName,
    *,
    simultaneous: bool,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    values, stderr = data
    n = len(values)
    truth = values.round().to_numpy()
    scores = values.round() + errors[:n] * stderr
    board = evalica.rank_intervals(
        scores,
        stderr=stderr,
        n_clusters=n_clusters,
        confidence_level=confidence_level,
        simultaneous=simultaneous,
        solver=solver,
    )
    point, variance = scores.to_numpy(), stderr**2
    statistics = (point[:, np.newaxis] - point) / np.sqrt(variance[:, np.newaxis] + variance)
    families = _families(n, simultaneous=simultaneous)

    for k, model in enumerate(scores.index):
        # Holm (1979): there is no false claim if no true hypothesis passes alpha / m, with m true ones in the family.
        true = families[0 if simultaneous else k] & (truth[:, np.newaxis] <= truth)
        critical = -stdtrit(
            np.inf if n_clusters is None else n_clusters - 1, (1 - confidence_level) / max(true.sum(), 1)
        )

        if (statistics[true] < critical - 1e-6).all():
            assert board.rank_low[model] <= 1 + (truth > truth[k]).sum()
            assert board.rank_high[model] >= n - (truth < truth[k]).sum()
            assert board.tied_with_leader[model] or truth[k] < truth.max()


@given(data=score_sets(), fewer=st.integers(2, 100), more=st.integers(2, 100), simultaneous=st.booleans())
def test_fewer_clusters_claim_no_more(
    data: tuple[pd.Series[float], npt.NDArray[np.float64]],
    fewer: int,
    more: int,
    *,
    simultaneous: bool,
) -> None:
    scores, stderr = data
    boards = [
        evalica.rank_intervals(scores, stderr=stderr, n_clusters=n_clusters, simultaneous=simultaneous)
        for n_clusters in [min(fewer, more), max(fewer, more), None]
    ]

    for cautious, bold in itertools.pairwise(boards):
        assert (cautious.better <= bold.better).to_numpy().all()
        assert (cautious.rank_low <= bold.rank_low).all()
        assert (cautious.rank_high >= bold.rank_high).all()
        assert (cautious.low <= bold.low).all()
        assert (cautious.high >= bold.high).all()


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("name", ["stderr", "draws"])
def test_one_cluster_says_nothing(name: str, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    scores = pd.Series({"a": 1000.0, "b": 10.0, "c": 0.0})
    draws = scores.to_numpy() + np.random.default_rng(0).normal(size=(200, 3))
    stderr = [1.0, 1.0, 1.0]
    board = evalica.rank_intervals(
        scores,
        stderr=stderr if name == "stderr" else None,
        draws=draws if name == "draws" else None,
        n_clusters=[1, 30, 30],
        solver=solver,
    )

    # Student's t without degrees of freedom has infinite quantiles.
    assert board.better.to_numpy().tolist() == [[False] * 3, [False, False, True], [False] * 3]
    assert name == "draws" or (board.low["a"], board.high["a"]) == (-np.inf, np.inf)
    assert np.isfinite(board.low[["b", "c"]]).all()


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_results_count_the_clusters_of_every_element(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    xs, ys = ["a", "b", "a", "b", "c", "a"], ["b", "a", "b", "a", "a", "a"]
    winners = [evalica.Winner.X, evalica.Winner.X, evalica.Winner.Draw, evalica.Winner.X, evalica.Winner.Draw]
    votes = xs, ys, [*winners, evalica.Winner.X]
    clusters, weights = [0, 1, 1, 2, 3, 4], [1, 1, 1, 0, 1, 1]
    fit = evalica.covariance(evalica.pagerank, *votes, clusters=clusters, weights=weights, solver=solver)
    draws = evalica.bootstrap(evalica.elo, *votes, clusters=clusters, weights=weights, random_state=0, solver=solver)

    assert fit.n_clusters.to_dict() == draws.n_clusters.to_dict() == {"a": 3, "b": 2, "c": 1}


def test_a_pair_has_the_clusters_of_its_smaller_element() -> None:
    scores = pd.Series({"a": 4.4, "b": 2.2, "c": 0.0})
    counts = pd.Series({"c": 5, "a": 1000, "b": 1000})
    board = evalica.rank_intervals(scores, stderr=[0.5, 0.5, 0.5], n_clusters=counts)

    # a - b and b - c have the same statistic, but the t-test of the second has only 4 degrees of freedom.
    assert board.better.loc["a", "b"]
    assert not board.better.loc["b", "c"]
    half_widths = pd.Series({name: 0.5 * _half_width(count) for name, count in counts.items()})
    np.testing.assert_allclose((board.high - board.scores)[counts.index], half_widths, rtol=1e-7)


@given(data=score_sets())
def test_tiny_stderr_gives_point_ranks(data: tuple[pd.Series[float], npt.NDArray[np.float64]]) -> None:
    scores = data[0].round()
    scores += np.arange(len(scores)) * 100
    board = evalica.rank_intervals(scores, stderr=np.full(len(scores), 1e-3))

    expected = np.arange(1, len(scores) + 1)
    np.testing.assert_array_equal(board.rank_low, expected)
    np.testing.assert_array_equal(board.rank_high, expected)


@given(data=score_sets(), seed=st.integers(0, 2**32 - 1))
def test_relabelling_permutes(data: tuple[pd.Series[float], npt.NDArray[np.float64]], seed: int) -> None:
    scores, stderr = data
    permutation = np.random.default_rng(seed).permutation(len(scores))
    shuffled = scores.iloc[permutation]

    board = evalica.rank_intervals(scores, stderr=pd.Series(stderr, index=scores.index))
    board_shuffled = evalica.rank_intervals(shuffled, stderr=pd.Series(stderr, index=scores.index))

    pd.testing.assert_frame_equal(board.to_frame(), board_shuffled.to_frame().loc[board.scores.index])


@given(data=score_sets())
def test_stderr_is_diagonal_cov(data: tuple[pd.Series[float], npt.NDArray[np.float64]]) -> None:
    scores, stderr = data

    from_stderr = evalica.rank_intervals(scores, stderr=stderr)
    from_cov = evalica.rank_intervals(scores, cov=np.diag(stderr**2))

    pd.testing.assert_frame_equal(from_stderr.to_frame(), from_cov.to_frame())
    assert from_stderr.basis == "summaries"
    assert from_cov.basis == "covariance"


def test_separated_and_tied() -> None:
    scores = pd.Series({"a": 10.0, "b": 9.9, "c": 0.0})
    board = evalica.rank_intervals(scores, stderr=[1.0, 1.0, 1.0])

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


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("simultaneous", [True, False])
@pytest.mark.parametrize(
    "uncertainty",
    [
        {"cov": np.zeros((3, 3))},
        # The two variances of 0.3 differ in the last digit, so the variance of the difference is a rounding error.
        {"cov": np.array([[0.1 + 0.2, 0.3, 0.3], [0.3, 0.3, 0.3], [0.3, 0.3, 0.1 + 0.2]])},
        {"draws": np.random.default_rng(0).normal(size=(500, 1)) + np.array([1.1, 0.3, 0.0])},
    ],
)
def test_no_claim_from_a_difference_that_does_not_vary(
    uncertainty: dict[str, npt.NDArray[np.float64]],
    solver: SolverName,
    *,
    simultaneous: bool,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    scores = pd.Series({"a": 1.1, "b": 0.3, "c": 0.0})
    board = evalica.rank_intervals(
        scores,
        cov=uncertainty.get("cov"),
        draws=uncertainty.get("draws"),
        simultaneous=simultaneous,
        solver=solver,
    )

    assert not board.better.to_numpy().any()
    assert (board.rank_low == 1).all()
    assert (board.rank_high == 3).all()


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_draws_without_shared_rows(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    draws = np.random.default_rng(0).normal([1.0, 0.0], 0.01, size=(400, 2))
    draws[:200, 0], draws[200:, 1] = np.nan, np.nan
    board = evalica.rank_intervals(pd.Series({"a": 1.0, "b": 0.0}), draws=draws, solver=solver)

    # No draw has both elements, so nothing says how much their difference varies.
    assert not board.better.to_numpy().any()
    assert board.rank_low.to_dict() == {"a": 1, "b": 1}


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(2, 6),
    spread=st.floats(0.1, 1.5),
    missing=st.booleans(),
    simultaneous=st.booleans(),
)
def test_percentile_test_depends_only_on_the_order(
    solver: SolverName,
    seed: int,
    n: int,
    spread: float,
    *,
    missing: bool,
    simultaneous: bool,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    rng = np.random.default_rng(seed)
    scores = pd.Series(rng.normal(size=n), index=list("abcdef")[:n])
    draws = scores.to_numpy() + spread * rng.normal(size=(700, n))
    draws[rng.random(draws.shape) < 0.1 * missing] = np.nan

    def ranks(scores: pd.Series[float], draws: npt.NDArray[np.float64]) -> pd.DataFrame:
        with warnings.catch_warnings():
            warnings.simplefilter("error", evalica.SkewedDrawsWarning)
            return evalica.rank_intervals(
                scores, draws=draws, test="percentile", simultaneous=simultaneous, solver=solver
            ).better

    board = ranks(scores, draws)
    pd.testing.assert_frame_equal(ranks(scores.transform(np.exp), np.exp(draws)), board)
    pd.testing.assert_frame_equal(ranks(scores.transform(np.arctan), np.arctan(draws)), board)

    # Holm's correction claims no less than Bonferroni's and no more than none, and only what most draws say.
    pairs = n * (n - 1) if simultaneous else 2 * (n - 1)

    for better, worse in itertools.permutations(range(n), 2):
        shared = draws[~np.isnan(draws[:, [better, worse]]).any(axis=1)]
        p_value = (1 + np.sum(shared[:, better] <= shared[:, worse])) / (1 + len(shared))
        leads = scores.iloc[better] > scores.iloc[worse]
        claimed = bool(board.loc[scores.index[better], scores.index[worse]])
        assert claimed <= (leads and p_value <= 0.05)
        assert claimed >= (leads and p_value <= 0.0499 / pairs)


def test_skewed_draws_warn() -> None:
    rng = np.random.default_rng(0)
    scores = pd.Series({"a": 2.0, "b": 1.0, "c": 0.0})
    draws = np.exp(rng.normal(size=(1000, 3)) * [0.05, 1.0, 0.05]) + scores.to_numpy()
    draws[:, 2] = 0.0

    with pytest.warns(evalica.SkewedDrawsWarning) as caught:
        evalica.rank_intervals(scores, draws=draws)

    (warning,) = [item.message for item in caught]
    assert isinstance(warning, evalica.SkewedDrawsWarning)
    assert warning.elements == ["b"]
    assert str(warning) == (
        "the draws of ['b'] are skewed, so the t-tests of the ranks can be wrong; use the percentile test"
    )


@st.composite
def draw_sets(draw: st.DrawFn) -> tuple[pd.Series[float], npt.NDArray[np.float64]]:
    n = draw(st.integers(1, 5))
    scores = draw(arrays(np.float64, n, elements=st.floats(-3, 3), unique=True))
    samples = draw(arrays(np.float64, (draw(st.integers(2, 40)), n), elements=st.floats(-5, 5) | st.just(np.nan)))
    assume(((~np.isnan(samples)).sum(axis=0) >= 2).all())
    return pd.Series(scores, index=[f"m{i}" for i in range(n)]), samples


def _same(board: evalica.Leaderboard, reference: evalica.Leaderboard) -> None:
    pd.testing.assert_frame_equal(board.to_frame(), reference.to_frame(), rtol=1e-12)
    pd.testing.assert_frame_equal(board.better, reference.better)


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
@given(data=draw_sets(), n_clusters=cluster_counts(), simultaneous=st.booleans(), percentile=st.booleans())
def test_solvers_agree_on_draws(
    data: tuple[pd.Series[float], npt.NDArray[np.float64]],
    n_clusters: ClusterCounts,
    *,
    simultaneous: bool,
    percentile: bool,
) -> None:
    scores, samples = data
    n_clusters = _first(n_clusters, len(scores))
    # Five elements need 400 draws for the percentile test.
    samples = np.tile(samples, (200, 1)) if percentile else samples
    naive, pyo3 = (
        evalica.rank_intervals(
            scores,
            draws=samples,
            n_clusters=n_clusters,
            test="percentile" if percentile else "t",
            simultaneous=simultaneous,
            solver=solver,
        )
        for solver in ("naive", "pyo3")
    )

    _same(pyo3, naive)
    assert (naive.solver, pyo3.solver) == ("naive", "pyo3")


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
@given(data=score_sets(), n_clusters=cluster_counts(), confidence_level=levels, simultaneous=st.booleans())
def test_solvers_agree_on_stderr(
    data: tuple[pd.Series[float], npt.NDArray[np.float64]],
    n_clusters: ClusterCounts,
    confidence_level: float,
    *,
    simultaneous: bool,
) -> None:
    scores, stderr = data
    n_clusters = _first(n_clusters, len(scores))
    naive, pyo3 = (
        evalica.rank_intervals(
            scores,
            stderr=stderr,
            n_clusters=n_clusters,
            confidence_level=confidence_level,
            simultaneous=simultaneous,
            solver=solver,
        )
        for solver in ("naive", "pyo3")
    )

    _same(pyo3, naive)


def test_bootstrap_draws() -> None:
    xs = ["a", "a", "b", "b", "c", "c"] * 20
    ys = ["b", "c", "c", "a", "a", "b"] * 20
    x, y, draw = evalica.Winner.X, evalica.Winner.Y, evalica.Winner.Draw
    winners = [x, x, x, x, y, draw] * 20
    winners[3::12] = [y] * len(winners[3::12])

    result = evalica.bootstrap(evalica.bradley_terry, xs, ys, winners, n_resamples=200, random_state=0)
    board = evalica.rank_intervals(result)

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
        ({"stderr": [1.0, 1.0], "n_clusters": 0}, "n_clusters must be whole numbers of at least 1"),
        ({"stderr": [1.0, 1.0], "n_clusters": [10, 10.5]}, "n_clusters must be whole numbers of at least 1"),
        ({"stderr": [1.0, 1.0], "n_clusters": np.inf}, "n_clusters must be whole numbers of at least 1"),
        (
            {"stderr": [1.0, 1.0], "n_clusters": [10]},
            r"n_clusters must be one number, or have 2 values, not \(1,\)",
        ),
        (
            {"stderr": [1.0, 1.0], "n_clusters": np.full((2, 2), 9)},
            r"n_clusters must be one number, or have 2 values, not \(2, 2\)",
        ),
        ({"stderr": [1.0, 1.0], "n_clusters": pd.Series({"a": 10})}, r"n_clusters has no values for \['b'\]"),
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


def _cr1(values: npt.ArrayLike, clusters: npt.ArrayLike | None = None) -> tuple[float, float]:
    """Return the interval of a mean with the clustered standard error CR1 and Student's t."""
    values = np.asarray(values, dtype=np.float64)
    names, clusters = np.unique(np.arange(len(values)) if clusters is None else clusters, return_inverse=True)
    n_clusters = len(names)
    squares = (np.bincount(clusters, values - values.mean()) ** 2).sum()
    half = _half_width(n_clusters) * np.sqrt(n_clusters / (n_clusters - 1) * squares) / len(values)

    return values.mean() - half, values.mean() + half


def test_leaderboard_is_the_textbook_interval() -> None:
    df = _table(np.random.default_rng(0)).drop(columns="cluster")
    df["score"] *= 2
    board = evalica.leaderboard(df)

    np.testing.assert_allclose(board.scores.sort_index(), df.groupby("model")["score"].mean(), rtol=1e-12)

    for model, rows in df.groupby("model"):
        assert (board.low[model], board.high[model]) == pytest.approx(_cr1(rows["score"]), rel=1e-7)


@pytest.mark.parametrize("n_repeats", [1, 3])
@given(seed=st.integers(0, 2**32 - 1), missing=st.floats(0, 0.5))
def test_leaderboard_is_cr2(n_repeats: int, seed: int, missing: float) -> None:
    rng = np.random.default_rng(seed)
    kept = np.repeat(rng.random((3, 12)) >= missing, n_repeats, axis=1)
    assume((kept.sum(axis=1) > n_repeats).all())
    models, items = np.nonzero(kept)
    clusters, scores = items // n_repeats, rng.normal(size=len(items))
    design = np.eye(3)[models]

    # Pustejovsky and Tipton (2018), arXiv:1601.01981, Equations (3) and (4), without weights: the residuals of a
    # cluster are multiplied by the inverse square root of their part of I - H, where H projects on the design.
    bread = np.linalg.inv(design.T @ design)
    residuals = scores - design @ bread @ design.T @ scores
    meat = np.zeros((3, 3))

    for cluster in np.unique(clusters):
        rows = design[clusters == cluster]
        values, vectors = np.linalg.eigh(np.eye(len(rows)) - rows @ bread @ rows.T)
        score = rows.T @ (vectors / np.sqrt(values)) @ vectors.T @ residuals[clusters == cluster]
        meat += np.outer(score, score)

    table = pd.DataFrame({"model": models, "item": items, "cluster": clusters, "score": scores})
    _, covariance = _estimated(checked_scores(table, None))
    np.testing.assert_allclose(covariance, bread @ meat @ bread, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(successes=st.lists(st.integers(0, 40), min_size=1, max_size=3), confidence_level=levels)
def test_leaderboard_of_proportions_is_wilson(
    successes: list[int],
    confidence_level: float,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", evalica.SmallSampleWarning)
        table = _own_items({str(model): (solved, 40) for model, solved in enumerate(successes)})
        board = evalica.leaderboard(table, confidence_level=confidence_level, solver=solver)

    z = -ndtri((1 - confidence_level) / 2)

    for model, solved in enumerate(successes):
        share, low, high = solved / 40, board.low[str(model)], board.high[str(model)]
        assert 0 <= low <= share <= high <= 1

        # Wilson (1927): the bounds are the proportions p from which the share is exactly z standard errors away.
        for bound in (low, high):
            assert (share - bound) ** 2 == pytest.approx(z**2 * bound * (1 - bound) / 40, rel=1e-9, abs=1e-12)


def test_leaderboard_clustered_is_cr1() -> None:
    df = _table(np.random.default_rng(1))
    board = evalica.leaderboard(df)

    for model, rows in df.groupby("model"):
        expected = _cr1(rows["score"], rows["cluster"])
        assert (board.low[model], board.high[model]) == pytest.approx(expected, rel=1e-7)


def test_leaderboard_samples_are_averaged() -> None:
    df = _table(np.random.default_rng(2)).drop(columns="cluster")
    doubled = pd.concat([df.assign(sample=0), df.assign(sample=1, score=1 - df["score"])])
    averaged = df.assign(score=0.5)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        board = evalica.leaderboard(doubled)

    np.testing.assert_allclose(board.scores, 0.5)
    assert board.scores.index.isin(averaged["model"]).all()


def test_leaderboard_ratio_with_unit_denominators_is_mean() -> None:
    df = _table(np.random.default_rng(3))
    ratio = df.rename(columns={"score": "numerator"}).assign(denominator=1.0)

    pd.testing.assert_frame_equal(
        evalica.leaderboard(df).to_frame(),
        evalica.leaderboard(ratio).to_frame(),
    )


def test_leaderboard_ratio_matches_bootstrap() -> None:
    rng = np.random.default_rng(4)
    words = rng.integers(5, 40, size=600).astype(np.float64)
    rows = [
        (f"m{m}", i, rng.binomial(int(words[i]), 0.1 + 0.02 * m), words[i]) for m in range(3) for i in range(len(words))
    ]
    df = pd.DataFrame(rows, columns=["model", "item", "numerator", "denominator"])
    board = evalica.leaderboard(df)

    wide = df.pivot_table(index="item", columns="model", values=["numerator", "denominator"])
    resamples = rng.integers(0, len(words), size=(2000, len(words)))
    numerator = wide["numerator"].to_numpy()[resamples].sum(axis=1)
    denominator = wide["denominator"].to_numpy()[resamples].sum(axis=1)
    bootstrap_se = pd.Series((numerator / denominator).std(axis=0, ddof=1), index=wide["numerator"].columns)

    np.testing.assert_allclose(
        ((board.high - board.low) / (2 * _half_width(600))).sort_index(),
        bootstrap_se.sort_index(),
        rtol=0.1,
    )


def test_leaderboard_item_without_scores() -> None:
    scores = pd.DataFrame(
        [(model, item, np.nan if item == 0 else float(item % 2)) for model in "ab" for item in range(4)],
        columns=["model", "item", "score"],
    )

    with pytest.warns(evalica.SmallSampleWarning, match="with fewer than"):
        board = evalica.leaderboard(scores)

    assert board.missing.to_dict() == {"a": 0.25, "b": 0.25}


def test_leaderboard_ragged() -> None:
    df = _table(np.random.default_rng(5)).drop(columns="cluster")
    df["score"] *= 2
    ragged = df[~((df["model"] == "m0") & (df["item"].str[1:].astype(int) % 4 == 0))]

    board = evalica.leaderboard(ragged)

    assert board.missing["m0"] == pytest.approx(0.25)
    assert (board.missing.drop("m0") == 0).all()

    m0 = ragged.loc[ragged["model"] == "m0", "score"]
    assert board.scores["m0"] == pytest.approx(m0.mean())
    assert (board.low["m0"], board.high["m0"]) == pytest.approx(_cr1(m0), rel=1e-7)


def test_leaderboard_corrects_each_model_by_its_own_clusters() -> None:
    rng = np.random.default_rng(7)
    full = pd.DataFrame({"model": "a", "item": range(60), "cluster": np.arange(60) // 2, "score": rng.random(60)})
    part = pd.DataFrame({"model": "b", "item": range(20), "cluster": np.arange(20) // 2, "score": rng.random(20)})

    with pytest.warns(evalica.SmallSampleWarning, match=r"only 10 clusters for \['b'\]"):
        board = evalica.leaderboard(pd.concat([full, part]))

    expected = _cr1(part["score"], part["cluster"])
    assert (board.low["b"], board.high["b"]) == pytest.approx(expected, rel=1e-7)


def _own_items(successes: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """Return the scores of models that solve so many of so many items, each model on its own items."""
    rows = [
        (model, f"{model}{item}", float(item < solved))
        for model, (solved, items) in successes.items()
        for item in range(items)
    ]
    return pd.DataFrame(rows, columns=["model", "item", "score"])


@pytest.mark.parametrize(
    "successes",
    [
        {"a": (30, 30), "b": (240, 300)},
        {"a": (300, 300), "b": (240, 300)},
        {"a": (300, 300), "b": (30, 30)},
        {"a": (24, 30), "b": (12, 30)},
        {"a": (23, 30), "b": (15, 30)},
        {"a": (300, 300), "b": (0, 300)},
    ],
)
@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.filterwarnings("ignore:only")
def test_leaderboard_of_two_proportions(successes: dict[str, tuple[int, int]], solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    board = evalica.leaderboard(_own_items(successes), solver=solver)
    (x, n), (y, m) = successes["a"], successes["b"]
    p, q = x / n, y / m
    error = np.sqrt(p * (1 - p) / (n - 1) + q * (1 - q) / (m - 1))
    clear = p - q > _half_width(min(n, m)) * error

    # A perfect score on fewer items is not compared, and neither are two scores without any variance.
    fixed = {"a": p in {0, 1}, "b": q in {0, 1}}
    compared = error > 0 and not (fixed["a"] and n < m) and not (fixed["b"] and m < n)

    assert board.better.loc["a", "b"] == (compared and clear)
    assert board.scores.to_dict() == {"a": p, "b": q}


@pytest.mark.filterwarnings("ignore::evalica.AssumptionWarning")
@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_equal_human_scores_give_no_claims(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    # The judge is always right, but no human score of a shows it.
    truth = pd.DataFrame({"a": np.arange(1000) % 20 > 0, "b": np.arange(1000) % 20 > 1}).astype(float)
    table = truth.rename_axis("item").reset_index().melt("item", var_name="model", value_name="score")
    human = table[(table["item"] % 20 > 0) & (table["item"] < 100)]
    board = evalica.leaderboard(table, human=human, solver=solver)

    assert board.scores["a"] == 1
    assert board.scores["b"] < 0.95
    assert not board.better.any(axis=None)


@pytest.mark.filterwarnings("ignore:only")
@pytest.mark.filterwarnings("ignore:the intervals of")
@given(
    data=arrays(np.float64, st.tuples(st.integers(2, 5), st.integers(3, 30)), elements=st.sampled_from([0.0, 0.5, 1])),
    seed=st.integers(0, 2**32 - 1),
)
def test_leaderboard_ranks(data: npt.NDArray[np.float64], seed: int) -> None:
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(data).rename_axis("model").reset_index().melt("model", var_name="item", value_name="score")
    clusters = pd.Series(rng.integers(0, 6, data.shape[1]))
    table["cluster"] = table["item"].map(clusters)
    assume(len(set(table["cluster"])) > 1)

    board = evalica.leaderboard(table)
    place = np.arange(1, len(data) + 1)
    assert ((board.rank_low <= place) & (place <= board.rank_high)).all()

    # Copies of the items inside their clusters say nothing new, so they give no new claims. As they agree, the items of
    # a cluster seem more related, which can take claims away. Another unit of the scores changes nothing.
    copies = pd.concat([table, table.assign(item=table["item"] + 1000)])
    rescaled = table.assign(score=100 - 25 * table["score"])

    assert not (evalica.leaderboard(copies).better & ~board.better).any(axis=None)
    pd.testing.assert_frame_equal(
        evalica.leaderboard(rescaled).better.T.loc[board.better.index, board.better.columns],
        board.better,
    )


@pytest.mark.parametrize("shared", [0.0, 0.5, 1.0])
def test_leaderboard_warns_of_uneven_clusters(shared: float) -> None:
    rng = np.random.default_rng(0)
    cluster = np.repeat(np.arange(41), [40] + [5] * 40)
    values = shared * rng.normal(size=(41, 2))[cluster] + (1 - shared) * rng.normal(size=(240, 2))
    residuals = values - values.mean(axis=0)
    pairs = (cluster[:, np.newaxis] == cluster) & ~np.eye(240, dtype=bool)

    # Imbens and Kolesar (2016), Section 4: the variance and the covariance of the errors, averaged over the items
    # and over the pairs of items in one cluster; Carter et al. (2017): (sum of v)^2 / (sum of v^2).
    variance = (residuals**2).mean(axis=0)
    covariance = np.array([np.outer(e, e)[pairs].mean() for e in residuals.T]).clip(0, variance)
    sizes = np.bincount(cluster)[:, np.newaxis]
    added = sizes * variance + sizes * (sizes - 1) * covariance
    effective = np.floor(added.sum(axis=0) ** 2 / (added**2).sum(axis=0) + 1e-6).astype(int)
    table = pd.concat(
        [pd.DataFrame({"model": m, "item": range(240), "cluster": cluster, "score": values[:, m]}) for m in range(2)]
    )

    with pytest.warns(evalica.SmallSampleWarning, match=f"only {min(effective)} effective clusters"):
        board = evalica.leaderboard(table)

    for model in range(2):
        expected = _cr1(values[:, model], cluster)
        assert (board.low[model], board.high[model]) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("score", [0.0, 0.1, 1.0])
def test_leaderboard_warns_about_intervals_without_width(score: float) -> None:
    df = _table(np.random.default_rng(6), n_items=50)
    df.loc[df["model"] == "m0", "score"] = score

    with pytest.warns(evalica.ZeroWidthWarning, match=r"the intervals of \['m0'\] have no width"):
        board = evalica.leaderboard(df)

    np.testing.assert_allclose([board.low["m0"], board.high["m0"]], score, rtol=1e-12)


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_leaderboard_perfect_scores_have_a_width(score: float) -> None:
    df = _table(np.random.default_rng(6)).drop(columns="cluster")
    df.loc[df["model"] == "m0", "score"] = score
    board = evalica.leaderboard(df)

    # Wilson (1927): of n equal scores, the other bound is z² / (n + z²) away.
    assert board.high["m0"] - board.low["m0"] == pytest.approx(ndtri(0.975) ** 2 / (400 + ndtri(0.975) ** 2))


@pytest.mark.filterwarnings("ignore::evalica.AssumptionWarning")
@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("simultaneous", [True, False])
def test_equal_scores_give_no_claims(solver: SolverName, *, simultaneous: bool) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    # The mean of 0.1 over some numbers of items is not 0.1, but by a rounding error.
    for n_items in range(4, 40):
        rows = [(model, item, 0.1) for model in range(3) for item in range(n_items) if item < 2 or (item + model) % 4]
        table = pd.DataFrame(rows, columns=["model", "item", "score"])
        board = evalica.leaderboard(table, simultaneous=simultaneous, solver=solver)
        assert not board.better.any(axis=None)


@st.composite
def score_tables(draw: st.DrawFn) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Draw scores or ratios, with clusters or without, some missing, and the human scores of some items."""
    n_models, n_items = draw(st.integers(1, 4)), draw(st.integers(2, 12))
    n = n_models * n_items
    numbers = draw(st.sampled_from([st.sampled_from([0.0, 1.0]), st.sampled_from([0.1, 0.3, 0.7]), st.floats(-9, 9)]))
    values = st.lists(numbers, min_size=n, max_size=n)
    table = pd.DataFrame(
        {"model": np.repeat(np.arange(n_models), n_items), "item": np.tile(np.arange(n_items), n_models)}
    )
    human = None

    if draw(st.booleans()):
        table["numerator"] = draw(values)
        table["denominator"] = draw(st.lists(st.integers(0, 5), min_size=n, max_size=n))
    else:
        table["score"] = draw(values)

        if draw(st.booleans()):
            labelled = draw(st.integers(2, n_items))
            human = table.assign(score=draw(values))[table["item"] < labelled]

    if draw(st.booleans()):
        clusters = draw(st.lists(st.integers(0, 5), min_size=n_items, max_size=n_items))
        table["cluster"] = np.array(clusters)[table["item"]]

    if human is None:
        table = table[draw(st.lists(st.booleans(), min_size=n, max_size=n))]

    return table, human


@pytest.mark.filterwarnings("ignore::evalica.AssumptionWarning")
@given(tables=score_tables())
def test_tables_of_other_libraries(tables: tuple[pd.DataFrame, pd.DataFrame | None]) -> None:
    table, human = tables
    others = OtherTable(table), None if human is None else OtherTable(human)

    try:
        expected = evalica.leaderboard(table, human=human)
    except ValueError as error:
        with pytest.raises(type(error), match=re.escape(str(error))):
            evalica.leaderboard(others[0], human=others[1])

        return

    pd.testing.assert_frame_equal(evalica.leaderboard(others[0], human=others[1]).to_frame(), expected.to_frame())
    assert str(evalica.lint.scores(others[0], human=others[1])) == str(evalica.lint.scores(table, human=human))


@given(order=st.permutations(["a", "b", "c"]))
def test_draws_of_other_libraries_match_by_name(order: list[str]) -> None:
    scores = pd.Series({"a": 3.0, "b": 2.0, "c": 1.0})
    draws = pd.DataFrame(np.random.default_rng(0).normal(scores, 0.1, (300, 3)), columns=scores.index)

    expected = evalica.rank_intervals(scores, draws=draws).to_frame()
    actual = evalica.rank_intervals(scores, draws=OtherTable(draws[order])).to_frame()

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
@pytest.mark.filterwarnings("ignore::evalica.AssumptionWarning")
@given(tables=score_tables(), confidence_level=levels, simultaneous=st.booleans())
def test_solvers_agree_on_leaderboards(
    tables: tuple[pd.DataFrame, pd.DataFrame | None],
    confidence_level: float,
    *,
    simultaneous: bool,
) -> None:
    table, human = tables
    ranked = partial(
        evalica.leaderboard, table, human=human, confidence_level=confidence_level, simultaneous=simultaneous
    )

    try:
        naive = ranked(solver="naive")
    except ValueError as error:
        with pytest.raises(type(error), match=re.escape(str(error))):
            ranked(solver="pyo3")

        return

    pyo3 = ranked(solver="pyo3")
    models = naive.scores.index

    for name in ("scores", "low", "high"):
        # SciPy before 1.17 computes `stdtrit` with a relative error of up to 1e-8.
        np.testing.assert_allclose(getattr(pyo3, name)[models], getattr(naive, name), rtol=1e-7, atol=1e-7)

    for name in ("rank_low", "rank_high", "tied_with_leader", "missing"):
        pd.testing.assert_series_equal(getattr(pyo3, name)[models], getattr(naive, name))

    pd.testing.assert_frame_equal(pyo3.better.loc[models, models], naive.better)


def test_leaderboard_warns_on_few_items() -> None:
    df = _table(np.random.default_rng(6), n_items=50).drop(columns="cluster")

    with pytest.warns(evalica.SmallSampleWarning, match="only 50 items"):
        evalica.leaderboard(df)


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (pd.DataFrame({"model": ["a"], "item": [1]}), "either score or numerator"),
        (pd.DataFrame({"model": ["a", "a"], "item": [1, 1], "score": [1.0, 0.0]}), "sample column"),
        (pd.DataFrame({"model": ["a", "a"], "item": [1, 2], "score": [1.0, np.inf]}), "finite"),
        (pd.DataFrame({"model": ["a", "b"], "item": [1, 1], "score": [1.0, 0.0]}), "at least two items"),
        (
            pd.DataFrame({"model": ["a", "b"], "item": [1, 1], "score": [1.0, 0.0], "cluster": ["x", "y"]}),
            "one cluster",
        ),
        (
            pd.DataFrame({"model": ["a", "a", "b"], "item": [1, 2, 1], "score": [1.0, 0.0, 1.0]}),
            r"at least two items: \['b'\]",
        ),
        (
            pd.DataFrame({"model": ["a", "a"], "item": [1, 2], "numerator": [1.0, 0.0], "denominator": [0.0, 0.0]}),
            "positive sum of denominators",
        ),
        (
            pd.DataFrame({"model": ["a", "a", "b"], "item": [1, 2, 1], "score": [1.0, 0.0, np.nan]}),
            r"at least two items: \['b'\]",
        ),
        (
            pd.DataFrame(
                {"model": ["a", "a", "b"], "item": [1, 2, 1], "score": [1.0, 0.0, np.nan], "cluster": ["x", "y", "z"]},
            ),
            "one cluster",
        ),
        (
            pd.DataFrame(
                {
                    "model": ["a", "a", "b", "b"],
                    "item": [1, 2, 1, 3],
                    "score": [1.0, 0.0, 1.0, 0.0],
                    "cluster": ["x", "y", "x", "x"],
                },
            ),
            r"at least two clusters: \['b'\]",
        ),
        (
            pd.DataFrame({"model": ["a", "a"], "item": [1, 2], "score": [1.0, 0.0], "cluster": ["x", None]}),
            "clusters must not be missing",
        ),
        (
            pd.DataFrame({"model": ["a", "a", "a"], "item": [1, 2, None], "score": [1.0, 0.0, 1.0]}),
            r"the columns \['model', 'item'\] must not have missing values",
        ),
        (
            pd.DataFrame({"model": ["a", "a"], "item": [1, 2], "numerator": [2, 1], "denominator": [2, -1]}),
            "denominators must be non-negative",
        ),
    ],
)
def test_leaderboard_errors(frame: pd.DataFrame, match: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        with pytest.raises(ValueError, match=match):
            evalica.leaderboard(frame)


def _random_votes(seed: int) -> tuple[list[str], list[str], list[evalica.Winner]]:
    rng = np.random.default_rng(seed)
    strengths = np.linspace(-1.5, 1.5, 6)
    xs = rng.integers(0, 6, 300)
    ys = (xs + rng.integers(1, 6, 300)) % 6
    wins = rng.random(300) < 1 / (1 + np.exp(strengths[ys] - strengths[xs]))
    winners = np.select([rng.random(300) < 0.2, wins], [evalica.Winner.Draw, evalica.Winner.X], evalica.Winner.Y)
    return [f"m{i}" for i in xs], [f"m{i}" for i in ys], winners.tolist()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("method", [evalica.bradley_terry, evalica.newman])
def test_rank_intervals_turn_over_with_the_winners(method: evalica.RankingMethod[str], seed: int) -> None:
    xs, ys, winners = _random_votes(seed)
    board, swapped = (
        evalica.rank_intervals(evalica.bootstrap(method, x, y, winners, n_resamples=300, random_state=0))
        for x, y in [(xs, ys), (ys, xs)]
    )

    pd.testing.assert_series_equal(board.rank_low, 7 - swapped.rank_high[board.rank_low.index], check_names=False)
    pd.testing.assert_series_equal(board.low, -swapped.high[board.low.index], check_names=False, atol=1e-3)


@pytest.mark.parametrize(
    "method", ["average_win_rate", "bradley_terry", "counting", "eigen", "elo", "newman", "pagerank"]
)
def test_rank_intervals_of_a_bootstrap(method: str) -> None:
    result = evalica.bootstrap(getattr(evalica, method), *_random_votes(0), n_resamples=200, random_state=0)
    assert (result.n_resamples, result.confidence_level) == (200, 0.95)

    votes = pd.Series([element for elements in _random_votes(0)[:2] for element in elements]).value_counts()
    pd.testing.assert_series_equal(result.n_clusters, votes[result.result.scores.index], check_names=False)

    scores, draws = result.result.scores, result.distribution

    if method in {"bradley_terry", "newman"}:
        scores, draws = scores.transform(np.log), draws.transform(np.log)

    _same(evalica.rank_intervals(result), evalica.rank_intervals(scores, draws=draws, n_clusters=result.n_clusters))


def test_rank_intervals_of_a_covariance() -> None:
    xs, ys, winners = _random_votes(0)
    fit = evalica.covariance(evalica.bradley_terry, xs, ys, winners)

    votes = pd.Series([element for elements in _random_votes(0)[:2] for element in elements]).value_counts()
    pd.testing.assert_series_equal(fit.n_clusters, votes[fit.scores.index], check_names=False)
    _same(evalica.rank_intervals(fit), evalica.rank_intervals(fit.scores, cov=fit.cov, n_clusters=fit.n_clusters))


@pytest.mark.parametrize("name", ["cov", "draws", "stderr", "n_clusters"])
def test_rank_intervals_of_a_result_take_no_uncertainty(name: str) -> None:
    fit = evalica.covariance(evalica.bradley_terry, *_random_votes(0))

    with pytest.raises(ValueError, match="the result has its own uncertainty"):
        evalica.rank_intervals(fit, **{name: np.eye(6)})  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("method", [evalica.bradley_terry, evalica.newman])
def test_covariance_matches_bootstrap(method: Callable[..., evalica.BradleyTerryResult | evalica.NewmanResult]) -> None:
    rng = np.random.default_rng(0)
    strengths = np.linspace(-1, 1, 5)
    xs = rng.integers(0, 5, 3000)
    ys = (xs + rng.integers(1, 5, 3000)) % 5
    draws = rng.random(3000) < 0.25
    wins = rng.random(3000) < 1 / (1 + np.exp(strengths[ys] - strengths[xs]))
    winners = np.select([draws, wins], [evalica.Winner.Draw, evalica.Winner.X], evalica.Winner.Y).tolist()
    votes = [f"m{i}" for i in xs], [f"m{i}" for i in ys], winners
    clusters = (np.arange(3000) // 10).tolist()

    cov = evalica.covariance(method, *votes, clusters=clusters).cov
    result = evalica.bootstrap(method, *votes, clusters=clusters, n_resamples=500, random_state=0)
    logs = result.distribution.apply(np.log)
    logs = logs.sub(logs.mean(axis=1), axis=0)

    np.testing.assert_allclose(np.sqrt(np.diag(cov)), logs.std()[cov.index], rtol=0.15)


def test_covariance_is_centred_with_many_votes() -> None:
    rng = np.random.default_rng(1)
    strengths = np.linspace(-1, 1, 6)
    xs = rng.integers(0, 6, 3000)
    ys = (xs + rng.integers(1, 6, 3000)) % 6
    draws = rng.random(3000) < 0.25
    wins = rng.random(3000) < 1 / (1 + np.exp(strengths[ys] - strengths[xs]))
    winners = np.select([draws, wins], [evalica.Winner.Draw, evalica.Winner.X], evalica.Winner.Y).tolist()

    clusters = (xs * 6 + ys).tolist()
    cov = evalica.covariance(evalica.bradley_terry, xs.tolist(), ys.tolist(), winners, clusters=clusters).cov
    matrix = cov.to_numpy()

    np.testing.assert_allclose(matrix.sum(axis=1), 0, atol=1e-12 * np.abs(matrix).max())
    evalica.rank_intervals(pd.Series(np.zeros(len(cov)), index=cov.index), cov=cov)


def _judged(
    seed: int,
    models: int = 3,
    items: int = 800,
    accuracy: float = 0.85,
) -> tuple[pd.DataFrame, pd.DataFrame, npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    truth = rng.random((models, items)) < np.linspace(0.5, 0.7, models)[:, np.newaxis]
    judge = np.where(rng.random((models, items)) < accuracy, truth, ~truth).astype(np.float64)
    labelled = rng.random(items) < 0.2
    judge_rows = [(f"m{m}", i, judge[m, i]) for m in range(models) for i in range(items)]
    human_rows = [(f"m{m}", i, float(truth[m, i])) for m in range(models) for i in range(items) if labelled[i]]
    columns = ["model", "item", "score"]
    return (
        pd.DataFrame(judge_rows, columns=columns),
        pd.DataFrame(human_rows, columns=columns),
        truth.astype(np.float64),
        labelled,
    )


@pytest.mark.parametrize("cluster_size", [None, 4])
def test_useless_judge_falls_back_to_humans(cluster_size: int | None) -> None:
    judge, human, _, _ = _judged(3, accuracy=0.5)
    constant = judge.assign(score=1.0)

    if cluster_size is not None:
        constant["cluster"] = constant["item"] // cluster_size
        human["cluster"] = human["item"] // cluster_size

    board = evalica.leaderboard(constant, human=human).to_frame()
    # With denominators, proportions also have the interval with t.
    alone = evalica.leaderboard(human.rename(columns={"score": "numerator"}).assign(denominator=1.0)).to_frame()

    pd.testing.assert_frame_equal(board[["score", "low", "high"]], alone[["score", "low", "high"]])


def test_corrected_warns_on_few_human_scores() -> None:
    judge, human, _, _ = _judged(3)
    few = human[human["item"].isin(human["item"].unique()[:12])]

    with pytest.warns(
        evalica.SmallSampleWarning,
        match=r"only 12 items with human scores for \['m0', 'm1', 'm2'\]; with fewer than 300",
    ):
        evalica.leaderboard(judge, human=few)


def test_corrected_needs_two_human_clusters() -> None:
    judge, _, _, _ = _judged(5, models=1)
    judge = judge.assign(cluster=judge["item"] // 100)
    human = pd.DataFrame({"model": "m0", "item": [0, 1, 2], "score": [1.0, 0.0, 1.0]})

    with pytest.raises(
        evalica.InsufficientDataError, match=r"every model needs human scores in at least two clusters: \['m0'\]"
    ):
        evalica.leaderboard(judge, human=human)


@pytest.mark.parametrize(("level", "threshold"), [(0.8, 200), (0.95, 200), (0.99, 1000)])
def test_few_draws_warn(level: float, threshold: int) -> None:
    rng = np.random.default_rng(0)
    scores = pd.Series({"a": 1.0, "b": 0.0})
    draws = rng.normal(scores.to_numpy(), 0.1, size=(threshold, 2))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        evalica.rank_intervals(scores, draws=draws, confidence_level=level)

    draws[0, 1] = np.nan

    with pytest.warns(
        evalica.FewDrawsWarning, match=rf"only {threshold - 1} draws for \['b'\]; with fewer than {threshold}"
    ):
        evalica.rank_intervals(scores, draws=draws, confidence_level=level)


def test_perfect_judge_is_close_to_the_judge_alone() -> None:
    judge, _, _, _ = _judged(4)
    human = judge[judge["item"] % 5 == 0]

    corrected = evalica.leaderboard(judge, human=human)
    alone = evalica.leaderboard(judge)

    np.testing.assert_allclose(corrected.scores.sort_index(), alone.scores.sort_index(), atol=1e-3)
    # That the judge agrees with all of 160 human scores does not prove that it is always right.
    wider = ((corrected.high - corrected.low) / (alone.high - alone.low)).to_numpy()
    assert ((wider > 1) & (wider < 1.25)).all()


def test_corrected_coverage() -> None:
    hits = 0

    for seed in range(200):
        judge, human, _, _ = _judged(100 + seed, models=1, items=600, accuracy=0.8)
        board = evalica.leaderboard(judge, human=human)
        hits += board.low.iloc[0] <= 0.5 <= board.high.iloc[0]

    assert 0.9 <= hits / 200 <= 0.99


@pytest.mark.parametrize(
    ("human", "match"),
    [
        (pd.DataFrame({"model": ["zz", "zz"], "item": [0, 1], "score": [1.0, 0.0]}), "judge score"),
        (pd.DataFrame({"model": ["m0", "m0"], "item": [0, 99999], "score": [1.0, 0.0]}), "judge score"),
        (
            pd.DataFrame({"model": ["m0", "m0"], "item": [0, 1], "score": [1.0, 0.0]}),
            r"human scores on at least two items: \['m1'",
        ),
        (
            pd.DataFrame({"model": ["m0", "m0"], "item": [0, 1], "numerator": [1.0, 0.0], "denominator": [1.0, 1.0]}),
            "human needs the score column",
        ),
        (
            pd.DataFrame({"model": ["m0", "m0"], "item": [0, 1], "score": [1.0, 0.0], "cluster": ["x", "y"]}),
            "the clusters come from scores",
        ),
    ],
)
def test_corrected_errors(human: pd.DataFrame, match: str) -> None:
    judge, _, _, _ = _judged(5)

    with pytest.raises(ValueError, match=match):
        evalica.leaderboard(judge, human=human)


def test_leaderboard_needs_a_data_frame() -> None:
    with pytest.raises(TypeError, match="pandas DataFrame"):
        evalica.leaderboard([1.0, 0.0])  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("value", ["C", "1.0", "", pd.Timestamp(0)])
def test_leaderboard_needs_numbers(value: object) -> None:
    scores = pd.DataFrame(
        {"model": [*"aabb"], "item": [1, 2, 1, 2], "score": pd.Series([1, value, 0, 1], dtype=object)}
    )

    with pytest.raises(ValueError, match=re.escape(f"score must hold numbers, not {value!r}")):
        evalica.leaderboard(scores)


@pytest.mark.filterwarnings("ignore::evalica.AssumptionWarning")
@pytest.mark.parametrize(
    "scores",
    [
        pd.Series([True, False, False, True]),
        pd.Series([Decimal(1), Decimal(0), Decimal(0), Decimal(1)]),
        pd.Series([1, 0, 0, 1], dtype="Int64"),
        pd.Series([1, False, *np.zeros(1, dtype=np.bool_), 1.0], dtype=object),
    ],
)
def test_leaderboard_takes_any_numbers(scores: pd.Series) -> None:
    table = pd.DataFrame({"model": [*"aabb"], "item": [1, 2, 1, 2]})

    actual = evalica.leaderboard(table.assign(score=scores))
    expected = evalica.leaderboard(table.assign(score=[1.0, 0.0, 0.0, 1.0]))

    pd.testing.assert_frame_equal(actual.to_frame(), expected.to_frame())


def test_leaderboard_names_the_columns() -> None:
    wide = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]})

    with pytest.raises(ValueError, match=r"not \['a', 'b'\]; pandas.melt"):
        evalica.leaderboard(wide)


def test_leaderboard_prints_as_a_table() -> None:
    scores = pd.Series(np.arange(100.0), index=[f"a model with a long name {i}" for i in range(100)])
    board = evalica.rank_intervals(scores, stderr=np.ones(100))
    header, *rows = str(board).splitlines()

    assert str(board) == repr(board)
    assert header.split() == board.to_frame().columns.tolist()
    assert len(rows) < 100


def test_corrected_needs_scores() -> None:
    judge, human, _, _ = _judged(5)
    ratio = judge.rename(columns={"score": "numerator"}).assign(denominator=1.0)

    with pytest.raises(ValueError, match="judge-corrected scores need the score column"):
        evalica.leaderboard(ratio, human=human)


def test_corrected_needs_every_judge_score() -> None:
    judge, human, _, _ = _judged(5)
    first = human.iloc[0]
    judge.loc[(judge["model"] == first["model"]) & (judge["item"] == first["item"]), "score"] = np.nan

    with pytest.raises(ValueError, match="every human score needs a judge score"):
        evalica.leaderboard(judge, human=human)


def test_corrected_needs_the_same_clusters() -> None:
    judge, _, _, _ = _judged(5)
    judge = judge.assign(cluster=judge["item"] // 2)
    human = pd.DataFrame({"model": ["m0", "m0"], "item": [0, 1], "score": [1.0, 0.0], "cluster": [0, 1]})

    with pytest.raises(ValueError, match="another cluster"):
        evalica.leaderboard(judge, human=human)


def test_rank_intervals_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evalica._solver.PYO3_AVAILABLE", False)

    with pytest.raises(evalica.SolverError):
        evalica.rank_intervals(pd.Series([1.0, 0.0], index=["a", "b"]), stderr=[1.0, 1.0], solver="pyo3")
