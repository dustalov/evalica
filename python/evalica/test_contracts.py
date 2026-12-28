from __future__ import annotations

import inspect
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import combinations, permutations
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, example, given, settings
from scipy.sparse.csgraph import connected_components

import evalica
from conftest import Comparison, OtherTable, convergence_warnings
from evalica import WINNERS, SolverName, Winner
from evalica._pairwise import compared as compared_naive
from evalica._pairwise import sandwich
from evalica._pairwise import separation as separation_naive
from evalica._pairwise import tie_parameter_exists as tie_parameter_exists_naive
from evalica._pairwise import weakly_linked as weakly_linked_naive

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

SOLVERS: list[SolverName] = ["naive", "pyo3"]

METHODS = ["counting", "average_win_rate", "bradley_terry", "newman", "elo", "eigen", "pagerank"]


class Games(NamedTuple):
    xs: list[str]
    ys: list[str]
    winners: list[Winner]
    weights: list[float]


def _skip_unavailable(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")


def _method(name: str) -> Callable[..., Any]:
    method: Callable[..., Any] = getattr(evalica, name)
    return method


@st.composite
def games(draw: st.DrawFn, max_models: int = 6, max_games: int = 30) -> Games:
    models = [f"m{i}" for i in range(draw(st.integers(2, max_models)))]
    pairs = draw(
        st.lists(
            st.tuples(st.sampled_from(models), st.sampled_from(models)).filter(lambda pair: pair[0] != pair[1]),
            min_size=1,
            max_size=max_games,
        ),
    )
    winners = draw(st.lists(st.sampled_from(WINNERS), min_size=len(pairs), max_size=len(pairs)))
    weights = draw(st.lists(st.integers(1, 3).map(float), min_size=len(pairs), max_size=len(pairs)))
    return Games([x for x, _ in pairs], [y for _, y in pairs], winners, weights)


@st.composite
def connected_games(draw: st.DrawFn, max_models: int = 6, max_games: int = 30) -> Games:
    extra = draw(games(max_models, max_games))
    models = sorted(set(extra.xs) | set(extra.ys))
    cycle = list(zip(models, models[1:] + models[:1], strict=True))
    return Games(
        [x for x, _ in cycle] + extra.xs,
        [y for _, y in cycle] + extra.ys,
        [Winner.X] * len(cycle) + extra.winners,
        [1.0] * len(cycle) + extra.weights,
    )


@st.composite
def round_robins(draw: st.DrawFn, max_models: int = 6, max_rounds: int = 3) -> Games:
    models = [f"m{i}" for i in range(draw(st.integers(2, max_models)))]
    pairs = list(combinations(models, 2)) * draw(st.integers(1, max_rounds))
    winners = draw(st.lists(st.sampled_from(WINNERS), min_size=len(pairs), max_size=len(pairs)))
    return Games([x for x, _ in pairs], [y for _, y in pairs], winners, [1.0] * len(pairs))


def _graph(data: Games) -> tuple[pd.Index, npt.NDArray[np.bool_]]:
    index = pd.Index(sorted(set(data.xs) | set(data.ys)))
    graph = np.zeros((len(index), len(index)), dtype=np.bool_)

    for x, y, winner in zip(data.xs, data.ys, data.winners, strict=True):
        i, j = index.get_loc(x), index.get_loc(y)
        graph[i, j] |= winner in {Winner.X, Winner.Draw}
        graph[j, i] |= winner in {Winner.Y, Winner.Draw}

    return index, graph


def _strong_components(data: Games) -> int:
    _, graph = _graph(data)
    n_components, _ = connected_components(graph, directed=True, connection="strong")
    return int(n_components)


def _primitive(graph: npt.NDArray[np.bool_]) -> bool:
    n = graph.shape[0]
    power = np.linalg.matrix_power(graph.astype(np.float64), (n - 1) ** 2 + 1)
    return bool((power > 0).all())


def _wins(data: Games, tie_weight: float = 0.5) -> pd.Series[float]:
    wins = pd.Series(0.0, index=sorted(set(data.xs) | set(data.ys)))

    for x, y, winner, weight in zip(data.xs, data.ys, data.winners, data.weights, strict=True):
        if winner == Winner.X:
            wins[x] += weight
        elif winner == Winner.Y:
            wins[y] += weight
        else:
            wins[x] += tie_weight * weight
            wins[y] += tie_weight * weight

    return wins


def _run(name: str, data: Games, solver: SolverName, index: pd.Index | None = None) -> Any:  # noqa: ANN401
    with convergence_warnings():
        return _method(name)(data.xs, data.ys, data.winners, weights=data.weights, index=index, solver=solver)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", METHODS)
@given(data=connected_games())
def test_absent_model_is_reported(data: Games, name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    _, _, index = evalica.indexing(data.xs, data.ys)

    result = _run(name, data, solver, index.append(pd.Index(["absent"])))

    assert "absent" not in result.scores.index
    assert list(result.absent) == ["absent"]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", METHODS)
@given(data=connected_games())
def test_absent_model_changes_nothing(data: Games, name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    _, _, index = evalica.indexing(data.xs, data.ys)

    result = _run(name, data, solver, index)
    result_absent = _run(name, data, solver, index.append(pd.Index(["absent"])))

    np.testing.assert_allclose(
        result_absent.scores.reindex(index).to_numpy(),
        result.scores.reindex(index).to_numpy(),
        rtol=1e-9,
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["bradley_terry", "newman"])
@given(data=connected_games())
def test_connected_is_finite(data: Games, name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    assert _strong_components(data) == 1

    with convergence_warnings():
        result = _method(name)(data.xs, data.ys, data.winners, weights=data.weights, solver=solver)

    assert np.isfinite(result.scores).all()
    assert (result.scores > 0).all()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["bradley_terry", "newman"])
@given(data=games())
def test_separated_names_groups(data: Games, name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    assume(_strong_components(data) > 1)
    index, graph = _graph(data)

    with pytest.raises(evalica.SeparationError) as error:
        _method(name)(data.xs, data.ys, data.winners, weights=data.weights, solver=solver)

    groups = error.value.groups
    assert len(groups) == _strong_components(data)
    assert sorted(str(label) for group in groups for label in group) == list(index)

    for earlier, later in combinations(groups, 2):
        assert not graph[np.ix_(index.get_indexer(later), index.get_indexer(earlier))].any()


@pytest.mark.parametrize("solver", SOLVERS)
@given(data=games(), smoothing=st.floats(0.1, 2.0))
def test_smoothing_is_finite(data: Games, smoothing: float, solver: SolverName) -> None:
    _skip_unavailable(solver)

    result = evalica.bradley_terry(
        data.xs,
        data.ys,
        data.winners,
        weights=data.weights,
        smoothing=smoothing,
        solver=solver,
    )

    assert result.smoothing == smoothing
    assert np.isfinite(result.scores).all()
    assert (result.scores > 0).all()


@pytest.mark.parametrize("solver", SOLVERS)
@given(data=games(), smoothing=st.floats(0.1, 2.0))
def test_smoothing_is_penalised_maximum(data: Games, smoothing: float, solver: SolverName) -> None:
    _skip_unavailable(solver)

    result = evalica.bradley_terry(
        data.xs,
        data.ys,
        data.winners,
        weights=data.weights,
        smoothing=smoothing,
        solver=solver,
        tolerance=1e-12,
        limit=100_000,
    )

    index, _ = _graph(data)
    xs, ys = index.get_indexer(pd.Index(data.xs)), index.get_indexer(pd.Index(data.ys))
    matrix = np.zeros((len(index), len(index)))
    shares = {Winner.X: (1.0, 0.0), Winner.Y: (0.0, 1.0), Winner.Draw: (0.5, 0.5)}

    for x, y, winner, weight in zip(xs, ys, data.winners, data.weights, strict=True):
        matrix[x, y] += weight * shares[winner][0]
        matrix[y, x] += weight * shares[winner][1]

    scores = result.scores.reindex(index).to_numpy(copy=True)
    scores /= scores.mean()
    share = scores[:, np.newaxis] / (scores[:, np.newaxis] + scores[np.newaxis, :])
    gradient = (matrix * share.T).sum(axis=1) - (matrix.T * share).sum(axis=1) + smoothing * (1 - scores)

    np.testing.assert_allclose(gradient, 0, atol=1e-6 * (matrix.sum() + smoothing))


@pytest.mark.parametrize("solver", SOLVERS)
@given(data=round_robins(), smoothing=st.floats(0.1, 2.0))
def test_smoothing_round_robin_follows_wins(data: Games, smoothing: float, solver: SolverName) -> None:
    _skip_unavailable(solver)

    result = evalica.bradley_terry(
        data.xs,
        data.ys,
        data.winners,
        weights=data.weights,
        smoothing=smoothing,
        solver=solver,
        limit=1000,
    )

    assert result.smoothing == smoothing
    wins = _wins(data)
    scores = result.scores.reindex(wins.index)

    for i, j in combinations(wins.index, 2):
        if wins[i] != wins[j]:
            assert (scores[i] > scores[j]) == (wins[i] > wins[j])


@pytest.mark.parametrize("solver", SOLVERS)
@given(data=round_robins())
def test_eigen_is_perron_vector(data: Games, solver: SolverName) -> None:
    _skip_unavailable(solver)
    index, graph = _graph(data)
    assume(_primitive(graph))

    xs_indexed, ys_indexed, _ = evalica.indexing(data.xs, data.ys, index)
    matrices = evalica.matrices(xs_indexed, ys_indexed, data.winners, index, weights=data.weights)
    matrix = matrices.win_matrix + 0.5 * matrices.tie_matrix

    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    expected = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
    expected /= np.linalg.norm(expected)

    result = evalica.eigen(
        data.xs,
        data.ys,
        data.winners,
        weights=data.weights,
        solver=solver,
        tolerance=1e-12,
        limit=10_000,
    )
    actual = result.scores.reindex(index).to_numpy()

    np.testing.assert_allclose(actual / np.linalg.norm(actual), expected, atol=1e-6)


EXACT: dict[str, Any] = {"tolerance": 1e-12, "limit": 100_000}

COVARIANCES: dict[str, dict[str, Any]] = {
    "counting": {},
    "bradley_terry": EXACT,
    "smoothed bradley_terry": {**EXACT, "smoothing": 0.5},
    "newman": EXACT,
    "eigen": EXACT,
    "pagerank": EXACT,
}

SCALE_FREE = [name for name in COVARIANCES if name not in {"counting", "smoothed bradley_terry"}]


def _covariance(data: Games, name: str, solver: SolverName, **kwargs: Any) -> evalica.CovarianceResult:  # noqa: ANN401
    return evalica.covariance(
        _method(name.rsplit(maxsplit=1)[-1]),
        data.xs,
        data.ys,
        data.winners,
        weights=kwargs.pop("weights", data.weights),
        solver=solver,
        **COVARIANCES[name],
        **kwargs,
    )


def _assert_same_covariance(actual: pd.DataFrame, expected: pd.DataFrame, atol: float, floor: float = 0.0) -> None:
    matrix = expected.to_numpy()
    aligned = actual.loc[expected.index, expected.columns].to_numpy()

    np.testing.assert_allclose(aligned, matrix, atol=max(atol * np.abs(matrix).max(), floor))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", COVARIANCES)
@given(data=connected_games())
def test_covariance_is_centred_covariance(data: Games, name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)

    fit = _covariance(data, name, solver)
    matrix = fit.cov.to_numpy()
    scale = np.abs(matrix).max()

    assert list(fit.cov.index) == list(fit.cov.columns) == list(fit.scores.index)
    assert sorted(fit.cov.index) == sorted(set(data.xs) | set(data.ys))
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12 * scale)
    assert np.linalg.eigvalsh(matrix).min() >= -1e-9 * scale
    evalica.rank_intervals(fit)

    ratios = name.endswith(("bradley_terry", "newman"))
    pd.testing.assert_series_equal(fit.scores, fit.result.scores.transform(np.log) if ratios else fit.result.scores)

    if ratios or name == "pagerank":
        assert fit.scores.sum() == pytest.approx(0 if ratios else 1, abs=1e-9)
        np.testing.assert_allclose(matrix.sum(axis=1), 0, atol=1e-9 * scale + 1e-15)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", COVARIANCES)
@settings(max_examples=15, deadline=None)
@given(data=connected_games(max_models=4, max_games=10), seed=st.integers(0, 2**32 - 1))
def test_covariance_sums_the_effects_of_the_clusters(data: Games, name: str, seed: int, solver: SolverName) -> None:
    _skip_unavailable(solver)

    clusters = np.random.default_rng(seed).integers(0, 3, len(data.xs))
    codes = np.unique(clusters)
    assume(len(codes) > 1)

    fit = _covariance(data, name, solver, clusters=clusters.tolist())
    step = 1e-4
    effects = []

    for code in codes:
        up, down = (
            _covariance(data, name, solver, weights=list(data.weights * np.where(clusters == code, 1 + change, 1)))
            for change in (step, -step)
        )
        effects.append((up.scores - down.scores)[fit.cov.index].to_numpy() / (2 * step))

    if name == "counting":
        # The effects of the clusters on a sum add up to the sum itself, not to zero.
        effects -= np.mean(effects, axis=0)

    expected = len(codes) / (len(codes) - 1) * np.transpose(effects) @ np.array(effects)
    np.testing.assert_allclose(fit.cov.to_numpy(), expected, atol=1e-4 * np.abs(expected).max() + 1e-9)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", SCALE_FREE)
@given(data=connected_games(), factor=st.sampled_from([1e-300, 1e-6, 3.0, 1e6, 1e300]))
def test_covariance_ignores_weight_scale(data: Games, name: str, factor: float, solver: SolverName) -> None:
    _skip_unavailable(solver)

    cov = _covariance(data, name, solver).cov
    scaled = _covariance(data, name, solver, weights=[factor * weight for weight in data.weights]).cov

    _assert_same_covariance(scaled, cov, atol=1e-6, floor=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@settings(deadline=None)
@given(
    data=connected_games(),
    seed=st.integers(0, 2**32 - 1),
    tie_weight=st.sampled_from([0.0, 0.5, 1.0]),
    factor=st.sampled_from([1e-100, 1.0, 1e100]),
)
def test_covariance_of_counting_is_that_of_a_sum(
    data: Games,
    seed: int,
    tie_weight: float,
    factor: float,
    solver: SolverName,
) -> None:
    _skip_unavailable(solver)

    clusters = np.random.default_rng(seed).integers(0, 4, len(data.xs))
    assume(len(np.unique(clusters)) > 1)
    weights = [factor * weight for weight in data.weights]
    fit = _covariance(data, "counting", solver, weights=weights, tie_weight=tie_weight, clusters=clusters.tolist())

    values = {Winner.X: (1.0, 0.0), Winner.Draw: (tie_weight, tie_weight), Winner.Y: (0.0, 1.0)}
    votes = pd.DataFrame(
        [
            (cluster, element, weight * value)
            for x, y, winner, weight, cluster in zip(data.xs, data.ys, data.winners, weights, clusters, strict=True)
            for element, value in zip((x, y), values[winner], strict=True)
        ],
        columns=["cluster", "element", "points"],
    )
    points = votes.pivot_table(index="cluster", columns="element", values="points", aggfunc="sum", fill_value=0.0)
    expected = len(np.unique(clusters)) * points.cov()

    pd.testing.assert_series_equal(
        fit.n_clusters.sort_index(), votes.groupby("element")["cluster"].nunique(), check_names=False
    )
    _assert_same_covariance(fit.cov, expected, atol=1e-9, floor=1e-12 * factor**2)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["counting", *SCALE_FREE])
@given(data=connected_games())
def test_covariance_clusters_of_copies(data: Games, name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)

    copies = Games(data.xs * 2, data.ys * 2, data.winners * 2, data.weights * 2)
    clusters = [f"c{i}" for i in range(len(data.xs))] * 2

    cov = _covariance(data, name, solver).cov
    singletons = _covariance(data, name, solver, clusters=list(range(len(data.xs)))).cov
    clustered = _covariance(copies, name, solver, clusters=clusters).cov

    # A count of the copies is twice the count, so its variance is four times larger.
    expected = 4 * cov if name == "counting" else cov

    _assert_same_covariance(singletons, cov, atol=1e-12)
    _assert_same_covariance(clustered, expected, atol=1e-6, floor=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@given(data=connected_games())
def test_covariance_of_newman_without_ties_is_bradley_terry(data: Games, solver: SolverName) -> None:
    _skip_unavailable(solver)

    winners: list[Winner] = [Winner.X if winner == Winner.Draw else winner for winner in data.winners]
    decided = Games(data.xs, data.ys, winners, data.weights)
    newman = _covariance(decided, "newman", solver).cov
    expected = _covariance(decided, "bradley_terry", solver).cov

    _assert_same_covariance(newman, expected, atol=1e-6)


@pytest.mark.parametrize("name", COVARIANCES)
@given(data=connected_games(), seed=st.integers(0, 2**32 - 1))
def test_covariance_solver_parity(data: Games, name: str, seed: int) -> None:
    _skip_unavailable("pyo3")

    clusters = np.random.default_rng(seed).integers(0, 3, len(data.xs)).tolist()
    assume(len(set(clusters)) > 1)

    naive = _covariance(data, name, "naive", clusters=clusters).cov
    pyo3 = _covariance(data, name, "pyo3", clusters=clusters).cov

    _assert_same_covariance(pyo3, naive, atol=1e-6, floor=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["bradley_terry", "newman"])
@given(data=connected_games(), tiny=st.sampled_from([1e-20, 1e-60, 1e-120]))
def test_covariance_with_tiny_weights(data: Games, name: str, tiny: float, solver: SolverName) -> None:
    _skip_unavailable(solver)
    first, second = data.xs[:2]

    # The votes of a new element hardly move the others, so how small their weights are does not matter.
    def with_new(factor: float) -> pd.DataFrame:
        votes = [(first, "new", 2.0), ("new", first, 1.0), (second, "new", 1.0), ("new", second, 3.0)]
        extended = Games(
            data.xs + [x for x, _, _ in votes],
            data.ys + [y for _, y, _ in votes],
            data.winners + [Winner.X] * len(votes),
            data.weights + [factor * weight for _, _, weight in votes],
        )
        return _covariance(extended, name, solver).cov

    _assert_same_covariance(with_new(tiny), with_new(1e-14), atol=1e-6)


@pytest.mark.parametrize("scores", [[1.0, 1.0, 1e10, 1e10], [1.0, 1.0, 1e200, 1e200], [1e-200, 1e200, 1e200, 1e200]])
def test_covariance_needs_information(scores: list[float]) -> None:
    xs, ys, ones = np.array([0, 2, 1, 3]), np.array([1, 3, 2, 0]), np.ones(4)

    with pytest.raises(evalica.ScoreRangeError):
        sandwich(xs, ys, ones, ones, 0 * ones, np.arange(4), np.array(scores), 0.0, 0.0)


TWO_GROUPS = Games(list("abcdac"), list("badcca"), [Winner.X] * 6, [2.0, 1.0, 1.0, 3.0, 2.0, 1.0])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["bradley_terry", "newman"])
@pytest.mark.parametrize("link", 10.0 ** np.arange(-12, 0))
def test_weak_links_do_not_stop_the_iterations_early(link: float, name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    weights = np.array(TWO_GROUPS.weights) * [1, 1, 1, 1, link, link]
    fit = partial(_method(name), TWO_GROUPS.xs, TWO_GROUPS.ys, TWO_GROUPS.winners, weights=weights, solver=solver)

    if link <= 1e-5:
        with pytest.raises(evalica.ScoresUndefinedError, match=r"hardly compared .*: \['a', 'b'\], \['c', 'd'\]"):
            fit()
        return

    scores = np.log(fit(limit=10**6).scores)

    # Every cut of this cycle has one link, so the scores follow from the odds of each pair.
    assert scores["a"] - scores["b"] == pytest.approx(np.log(2), abs=0.05)
    assert scores["d"] - scores["c"] == pytest.approx(np.log(3), abs=0.05)
    assert scores["a"] - scores["c"] == pytest.approx(np.log(2), abs=0.05)


@pytest.mark.parametrize("solver", SOLVERS)
def test_smoothing_links_the_groups(solver: SolverName) -> None:
    _skip_unavailable(solver)
    fit = partial(evalica.bradley_terry, list("abcd"), list("badc"), [Winner.X] * 4, solver=solver)

    np.testing.assert_allclose(fit(smoothing=1.0).scores, 1.0, atol=1e-5)

    with pytest.raises(evalica.ScoresUndefinedError, match="hardly compared"):
        fit(smoothing=1e-9)


@given(data=games(), exponents=st.lists(st.integers(-9, 0), min_size=30, max_size=30))
def test_weakly_linked_solver_parity(data: Games, exponents: list[int]) -> None:
    _skip_unavailable("pyo3")

    from evalica import _brzo  # noqa: PLC0415

    xs, ys, index = evalica.indexing(data.xs, data.ys)
    matrix = np.zeros((len(index), len(index)))
    np.add.at(matrix, (xs, ys), 10.0 ** np.array(exponents[: len(xs)]))

    for smoothing in (0.0, 1e-6, 1.0):
        groups = weakly_linked_naive(matrix, smoothing)
        assert _brzo.weakly_linked(matrix, smoothing) == groups
        assert sorted(element for group in groups for element in group) == list(range(len(index)))


@pytest.mark.parametrize("solver", SOLVERS)
def test_covariance_takes_a_partial(solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys, winners = ["a", "b", "a"], ["b", "a", "b"], [Winner.X, Winner.X, Winner.Draw]

    bound = evalica.covariance(partial(evalica.newman, tie_weight=0.5), xs, ys, winners, solver=solver)
    passed = evalica.covariance(evalica.newman, xs, ys, winners, tie_weight=0.5, solver=solver)

    pd.testing.assert_frame_equal(bound.cov, passed.cov)


def _caught(function: Callable[..., object], *args: Any, **kwargs: Any) -> list[Warning]:  # noqa: ANN401
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*args, **kwargs)

    kinds = (evalica.SelfComparisonWarning, evalica.SmallSampleWarning)
    return [item.message for item in caught if isinstance(item.message, kinds)]


UNCERTAIN: dict[str, Callable[..., Any]] = {
    "covariance": partial(evalica.covariance, evalica.bradley_terry),
    "bootstrap": partial(evalica.bootstrap, evalica.counting, n_resamples=20, random_state=0),
    "bootstrap of elo": partial(evalica.bootstrap, evalica.elo, n_resamples=20, random_state=0),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", UNCERTAIN)
def test_few_clusters_warn(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys, winners = ["a", "b"] * 45, ["b", "a"] * 45, ([Winner.X] * 4 + [Winner.Draw]) * 18
    warned = partial(_caught, UNCERTAIN[name], solver=solver)

    def message(count: int, unit: str) -> str:
        return f"only {count} {unit} for ['a', 'b']; with fewer than 30, the intervals can be too narrow"

    (few,) = warned(xs, ys, winners, clusters=[i % 5 for i in range(90)])
    assert str(few) == message(5, "clusters")

    # One cluster has half of the comparisons, the other 45 have one each.
    (uneven,) = warned(xs, ys, winners, clusters=[max(i, 45) for i in range(90)])
    assert isinstance(uneven, evalica.SmallSampleWarning)
    assert uneven.unit == "effective clusters"
    assert uneven.count < 30

    (small,) = warned(xs[:20], ys[:20], winners[:20])
    assert str(small) == message(20, "comparisons")

    # A comparison without weight does not count.
    (weightless,) = warned(xs, ys, winners, weights=[1.0] * 25 + [0.0] * 65)
    assert str(weightless) == message(25, "comparisons")

    assert not warned(xs, ys, winners)
    assert not warned(xs, ys, winners, clusters=[i // 3 for i in range(90)])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", UNCERTAIN)
def test_few_clusters_name_only_the_elements_concerned(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys = ["a", "b"] * 30 + ["c", "a"] * 5, ["b", "a"] * 30 + ["a", "c"] * 5

    (few,) = _caught(UNCERTAIN[name], xs, ys, [Winner.X] * 70, index=["d", "c", "b", "a"], solver=solver)
    assert isinstance(few, evalica.SmallSampleWarning)
    assert (few.count, few.unit, few.elements) == (10, "comparisons", ["c"])


@pytest.mark.parametrize("solver", SOLVERS)
def test_clusters_of_self_comparisons_do_not_count(solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys, winners = ["a", "b"] * 45 + ["a"] * 40, ["b", "a"] * 45 + ["a"] * 40, [Winner.X, Winner.X] * 65
    clusters = [i % 5 for i in range(90)] + list(range(5, 45))

    for function in UNCERTAIN.values():
        loops, few = _caught(function, xs, ys, winners, clusters=clusters, solver=solver)
        assert str(loops) == "40 of 130 comparisons are of an element with itself and are left out"
        assert isinstance(few, evalica.SmallSampleWarning)
        assert few.count == 5


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", METHODS)
def test_self_comparisons_warn(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys, winners = ["a", "b", "a", "b", "b"], ["b", "a", "a", "b", "b"], [Winner.X] * 5
    method = partial(_method(name), solver=solver)

    (loops,) = _caught(method, xs, ys, winners, weights=[1.0, 1.0, 2.0, 1.0, 0.0])
    assert isinstance(loops, evalica.SelfComparisonWarning)
    assert (loops.count, loops.total) == (2, 4)
    assert not _caught(method, xs[:2], ys[:2], winners[:2])


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", METHODS)
def test_uneven_comparisons_warn(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys = ["a", "b", "a", "a", "b", "c", "c"], ["b", "a", "c", "b", "a", "a", "c"]
    votes, methods = (xs, ys, [Winner.X] * 7), {"counting", "eigen", "pagerank"}
    counted = name in methods

    def caught(function: Callable[..., object], *args: Any, **kwargs: Any) -> list[str]:  # noqa: ANN401
        with warnings.catch_warnings(record=True) as problems:
            warnings.simplefilter("always")
            function(*args, solver=solver, **kwargs)

        return [str(item.message) for item in problems if issubclass(item.category, evalica.UnevenComparisonsWarning)]

    message = "compared less than half as often as 'a': ['c']; the scores grow with the number of comparisons, "
    expected = [message + "so consider bradley_terry"] * counted

    # The comparison of c with itself does not count.
    assert caught(_method(name), *votes) == expected
    assert caught(evalica.bootstrap, _method(name), *votes, n_resamples=20, random_state=0) == expected
    # Weights count: half of the comparisons, or more, are enough, whatever their size.
    assert not caught(_method(name), *votes, weights=[1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 9.0])
    assert caught(_method(name), *votes, weights=[1e300, 1e300, 1.0, 1e300, 1e300, 1.0, 1.0]) == expected


@pytest.mark.parametrize("function", [evalica.bradley_terry, UNCERTAIN["covariance"], UNCERTAIN["bootstrap"]])
def test_warnings_point_at_the_caller(function: Callable[..., Any]) -> None:
    with pytest.warns(evalica.EvalicaWarning) as caught:
        function(["a", "b", "a"], ["b", "a", "a"], [Winner.X] * 3)

    assert {warning.filename for warning in caught} == {__file__}


def test_long_lists_of_elements_are_shortened() -> None:
    warning = evalica.SmallSampleWarning(5, 30, "clusters", list(range(12)))

    assert str(warning) == (
        "only 5 clusters for [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] and 2 more; "
        "with fewer than 30, the intervals can be too narrow"
    )
    assert warning.elements == list(range(12))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("damping", [0.85, 1 - 1e-12, 1.0])
def test_covariance_of_pagerank_is_the_jackknife_with_any_damping(damping: float, solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys = ["a", "a", "b", "b", "c", "a"] * 10, ["b", "c", "c", "a", "a", "b"] * 10
    winners, step = [Winner.X, Winner.X, Winner.X, Winner.X, Winner.X, Winner.Draw] * 10, 1e-5
    method = partial(evalica.pagerank, damping=damping, tolerance=1e-15, solver=solver)

    def scores(change: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        fit = method(xs, ys, winners, weights=(1 + step * change).tolist())
        return np.asarray(fit.scores[["a", "b", "c"]], dtype=np.float64)

    effects = np.array([(scores(one) - scores(-one)) / (2 * step) for one in np.eye(60)])
    fit = evalica.covariance(method, xs, ys, winners)

    np.testing.assert_allclose(fit.cov.loc[["a", "b", "c"], ["a", "b", "c"]], 60 / 59 * effects.T @ effects, rtol=1e-4)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    ("name", "winners"),
    [
        ("counting", [Winner.X] * 12),
        ("pagerank", [Winner.X, Winner.Y, Winner.Draw] * 4),
    ],
)
def test_covariance_of_constant_scores_warns(name: str, winners: list[Winner], solver: SolverName) -> None:
    _skip_unavailable(solver)

    with pytest.warns(evalica.ZeroWidthWarning, match=r"the intervals of \['a', 'b'\] have no width, which does not"):
        fit = evalica.covariance(_method(name), ["a"] * 12, ["b"] * 12, winners, solver=solver)

    assert (fit.cov == 0).all(axis=None)
    assert not evalica.rank_intervals(fit).better.to_numpy().any()


@pytest.mark.parametrize("solver", SOLVERS)
def test_average_win_rate_of_large_weights(solver: SolverName) -> None:
    _skip_unavailable(solver)
    votes = ["a", "a"], ["b", "b"], [Winner.X, Winner.Y]
    large = evalica.average_win_rate(*votes, weights=[1.5e308, 1e308], solver=solver)

    assert large.scores.to_dict() == pytest.approx({"a": 0.6, "b": 0.4})


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", COVARIANCES)
def test_covariance_of_nothing_and_of_one_cluster(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)

    empty = _covariance(Games([], [], [], []), name, solver)
    assert empty.cov.shape == (0, 0)
    assert empty.n_clusters.empty

    cycle = Games(["a", "b"], ["b", "a"], [Winner.X, Winner.X], [1.0, 1.0])

    with pytest.raises(evalica.InsufficientDataError, match="the comparisons must come from at least two clusters"):
        _covariance(cycle, name, solver, clusters=["p", "p"])


@pytest.mark.parametrize("solver", SOLVERS)
def test_covariance_needs_existing_scores_and_clusters(solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys, winners = ["a", "b"], ["b", "c"], [Winner.X, Winner.X]

    with pytest.raises(evalica.SeparationError, match="set smoothing > 0"):
        evalica.covariance(evalica.bradley_terry, xs, ys, winners, solver=solver)

    cov = evalica.covariance(evalica.bradley_terry, xs, ys, winners, smoothing=1.0, solver=solver).cov
    assert np.isfinite(cov.to_numpy()).all()

    with pytest.raises(evalica.InsufficientDataError, match="at least two clusters"):
        evalica.covariance(evalica.bradley_terry, xs, ys, winners, smoothing=1.0, clusters=["p", "p"], solver=solver)

    with pytest.raises(evalica.LengthMismatchError):
        evalica.covariance(evalica.bradley_terry, xs, ys, winners, smoothing=1.0, clusters=["p"], solver=solver)


def _outcome(function: Callable[..., Any], arguments: tuple[Any, ...]) -> Any:  # noqa: ANN401
    try:
        return function(*arguments)
    except ValueError as error:
        return error


@given(
    data=games(),
    weights=st.lists(st.sampled_from([0.0, 1.0, 2.0, 1e308]), min_size=30, max_size=30),
    win_weight=st.sampled_from([0.0, 0.5, 1.0]),
    tie_weight=st.sampled_from([0.0, 0.5, 1.0]),
)
@example(
    data=Games(["a", "a"], ["b", "b"], [Winner.X, Winner.X], [1.0, 1.0]),
    weights=[1e308] * 30,
    win_weight=1.0,
    tie_weight=0.0,
)
def test_compared_solver_parity(data: Games, weights: list[float], win_weight: float, tie_weight: float) -> None:
    _skip_unavailable("pyo3")
    xs, ys, index = evalica.indexing(data.xs, data.ys)
    arguments = (
        np.asarray(xs, dtype=np.uintp),
        np.asarray(ys, dtype=np.uintp),
        np.array([int(winner) for winner in data.winners], dtype=np.uint8),
        np.array(weights[: len(data.xs)]),
        len(index),
        win_weight,
        tie_weight,
    )

    from evalica import _brzo  # noqa: PLC0415

    naive, pyo3 = _outcome(compared_naive, arguments), _outcome(_brzo.compared, arguments)

    if isinstance(naive, ValueError) or isinstance(pyo3, ValueError):
        assert (type(naive), str(naive)) == (type(pyo3), str(pyo3))
        return

    for left, right in zip(pyo3, naive, strict=True):
        np.testing.assert_array_equal(left, right)

    matrix = naive[0] + naive[1]
    assert _brzo.separation(matrix) == separation_naive(matrix)
    assert _brzo.tie_parameter_exists(*naive[:2]) == tie_parameter_exists_naive(*naive[:2])


def _all_outcomes(n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Give the win and tie matrices of every set of outcomes between n elements: each pair has 8 of them."""
    rows, columns = np.triu_indices(n, 1)
    codes = np.arange(8 ** len(rows))[:, np.newaxis] >> (3 * np.arange(len(rows)))
    wins, ties = np.zeros((2, len(codes), n, n))
    wins[:, rows, columns] = codes & 1
    wins[:, columns, rows] = (codes >> 1) & 1
    ties[:, rows, columns] = ties[:, columns, rows] = (codes >> 2) & 1
    return wins, ties


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_separation_of_every_small_graph(n: int, solver: SolverName) -> None:
    """The groups are the strongly connected components, and none of them loses to a later one."""
    _skip_unavailable(solver)
    separation: Callable[..., list[list[int]]] = separation_naive

    if solver == "pyo3":
        from evalica import _brzo  # noqa: PLC0415

        separation = _brzo.separation

    wins, ties = _all_outcomes(n)

    for matrix in wins[~ties.any(axis=(1, 2))]:
        groups = separation(matrix)
        _, labels = connected_components(matrix, connection="strong")
        assert sorted(groups) == sorted(np.flatnonzero(labels == label).tolist() for label in np.unique(labels))
        assert not any(matrix[np.ix_(later, earlier)].any() for earlier, later in combinations(groups, 2))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_tie_parameter_exists_for_every_small_graph(n: int, solver: SolverName) -> None:
    """The tie parameter exists when one of the listed cycles has more wins than ties."""
    _skip_unavailable(solver)
    tie_parameter_exists: Callable[..., bool] = tie_parameter_exists_naive

    if solver == "pyo3":
        from evalica import _brzo  # noqa: PLC0415

        tie_parameter_exists = _brzo.tie_parameter_exists

    wins, ties = _all_outcomes(n)
    # A cycle takes the win over the next element if there is one, or else the tie with it.
    gains = np.where(wins > 0, 1.0, np.where(ties > 0, -1.0, -np.inf))
    cycles = [
        list(cycle) for length in range(2, n + 1) for cycle in permutations(range(n), length) if cycle[0] == min(cycle)
    ]
    expected = np.any([gains[:, cycle, cycle[1:] + cycle[:1]].sum(axis=1) > 0 for cycle in cycles], axis=0)
    actual = [tie_parameter_exists(wins[code], ties[code]) for code in range(len(wins))]

    assert expected.any()
    assert not expected.all()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["counting", "average_win_rate", "pagerank"])
@given(data=games(), win_weight=st.sampled_from([0.0, 1.0]), tie_weight=st.sampled_from([0.0, 0.5]))
def test_zero_weighted_outcomes_are_absent(
    data: Games,
    name: str,
    win_weight: float,
    tie_weight: float,
    solver: SolverName,
) -> None:
    _skip_unavailable(solver)
    result = _method(name)(
        data.xs,
        data.ys,
        data.winners,
        weights=data.weights,
        win_weight=win_weight,
        tie_weight=tie_weight,
        solver=solver,
    )

    counted = {
        model
        for x, y, winner in zip(data.xs, data.ys, data.winners, strict=True)
        if (tie_weight if winner == Winner.Draw else win_weight) > 0
        for model in (x, y)
    }

    assert set(result.scores.index) == counted
    assert set(result.absent) == (set(data.xs) | set(data.ys)) - counted


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", METHODS)
@given(data=games(), winner=st.sampled_from(WINNERS))
def test_self_comparisons_change_nothing(data: Games, name: str, winner: Winner, solver: SolverName) -> None:
    _skip_unavailable(solver)
    models = sorted(set(data.xs) | set(data.ys))

    def run(xs: list[str], ys: list[str], winners: list[Winner], weights: list[float]) -> pd.Series | str:
        try:
            result = _method(name)(xs, ys, winners, weights=weights, win_weight=2.0, solver=solver)
        except (evalica.ScoresUndefinedError, evalica.ConvergenceWarning) as error:
            return type(error).__name__
        return cast("pd.Series", result.scores)

    expected = run(data.xs, data.ys, data.winners, data.weights)
    actual = run(
        data.xs + models,
        data.ys + models,
        data.winners + [winner] * len(models),
        data.weights + [1.0] * len(models),
    )

    if isinstance(expected, str) or isinstance(actual, str):
        assert actual == expected
    else:
        pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index())


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["bradley_terry", "newman"])
def test_unrepresentable_scores_are_an_error(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        with pytest.raises(evalica.ScoreRangeError, match="do not fit in floating-point numbers"):
            _method(name)(["a", "b"], ["b", "a"], [Winner.X, Winner.X], weights=[1e300, 1e-20], solver=solver)


SCALE_NORMS: dict[str, Callable[[npt.NDArray[np.floating[Any]]], float]] = {
    "bradley_terry": lambda scores: float(np.exp(np.log(scores).mean())),
    "newman": lambda scores: float(np.exp(np.log(scores).mean())),
    "eigen": lambda scores: float(np.linalg.norm(scores)),
    "pagerank": lambda scores: float(scores.sum()),
}


@pytest.mark.filterwarnings("ignore:.*resamples have no scores:UserWarning")
@pytest.mark.parametrize("name", SCALE_NORMS)
@given(data=games(max_models=4, max_games=8))
def test_bootstrap_keeps_scale_of_missing_draws(data: Games, name: str) -> None:
    method = partial(evalica.bradley_terry, smoothing=1.0) if name == "bradley_terry" else _method(name)

    try:
        result = evalica.bootstrap(
            method,
            data.xs,
            data.ys,
            data.winners,
            weights=data.weights,
            n_resamples=20,
            random_state=0,
        )
    except ValueError:
        return

    norm = SCALE_NORMS[name]
    point = result.result.scores.to_numpy(dtype=np.float64)

    for draw in result.distribution.to_numpy(dtype=np.float64):
        shared = ~np.isnan(draw)

        if shared.any():
            np.testing.assert_allclose(norm(draw[shared]), norm(point[shared]), rtol=1e-9)


@pytest.mark.filterwarnings("ignore:.*resamples have no scores:UserWarning")
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", ["bradley_terry", "newman", "eigen", "pagerank"])
def test_too_few_iterations_warn(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    votes = [*"aaabc"], [*"bbbca"], [Winner.X, Winner.X, Winner.Draw, Winner.X, Winner.X]
    method = partial(_method(name), solver=solver, limit=1)
    message = f"{name} did not converge in 1 iterations; increase limit"

    with pytest.warns(evalica.ConvergenceWarning, match=message):
        method(*votes)

    with pytest.warns(evalica.ConvergenceWarning, match=message):
        evalica.bootstrap(method, *votes, n_resamples=10, random_state=0, solver=solver)


@pytest.mark.parametrize("solver", SOLVERS)
@given(data=games(max_models=4, max_games=8))
def test_newman_finds_the_maximum_or_raises(data: Games, solver: SolverName) -> None:
    _skip_unavailable(solver)

    try:
        result = evalica.newman(data.xs, data.ys, data.winners, weights=data.weights, solver=solver)
    except evalica.ScoresUndefinedError:
        return

    # At the maximum of the likelihood of an exponential family, the expected ties are the observed ones.
    left, right = result.scores[data.xs].to_numpy(), result.scores[data.ys].to_numpy()
    ties = 2 * result.v * np.sqrt(left * right)
    expected = np.sum(np.asarray(data.weights) * ties / (left + right + ties))
    observed = sum(w for w, winner in zip(data.weights, data.winners, strict=True) if winner == Winner.Draw)

    np.testing.assert_allclose(expected, observed, atol=1e-3)


@pytest.mark.filterwarnings("ignore:.*resamples have no scores:UserWarning")
@pytest.mark.parametrize("name", [*METHODS, "smoothed"])
@given(data=games(max_models=4, max_games=8))
def test_bootstrap_in_rust_matches_the_loop(data: Games, name: str) -> None:
    _skip_unavailable("pyo3")
    method = partial(evalica.bradley_terry, smoothing=1.0) if name == "smoothed" else _method(name)

    def run(method: Callable[..., Any]) -> evalica.BootstrapResult | tuple[type, str]:
        try:
            return evalica.bootstrap(
                method,
                data.xs,
                data.ys,
                data.winners,
                weights=data.weights,
                n_resamples=20,
                random_state=0,
                solver="pyo3",
            )
        except ValueError as error:
            return type(error), str(error)

    native = run(method)
    loop = run(lambda *args, **kwargs: method(*args, **kwargs))  # noqa: PLW0108

    if isinstance(native, tuple) or isinstance(loop, tuple):
        assert native == loop
        return

    pd.testing.assert_frame_equal(native.distribution, loop.distribution, rtol=1e-12)
    pd.testing.assert_series_equal(native.missing, loop.missing)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", METHODS)
def test_bootstrap_keeps_the_defaults_of_the_method(name: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    xs, ys = ["a", "b", "c", "a", "b", "c"], ["b", "c", "a", "c", "a", "b"]
    winners = [Winner.X, Winner.X, Winner.X, Winner.Draw, Winner.Draw, Winner.Y]
    expected = _method(name)(xs, ys, winners, solver=solver).scores

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = evalica.bootstrap(_method(name), xs, ys, winners, n_resamples=20, random_state=0, solver=solver)

    pd.testing.assert_series_equal(result.result.scores, expected)


@pytest.mark.parametrize("solver", SOLVERS)
def test_threads_can_share_the_data(food: Comparison, codings: pd.DataFrame, solver: SolverName) -> None:
    _skip_unavailable(solver)
    data = np.array(food.xs), np.array(food.ys), food.winners

    def compute(name: str) -> pd.Series[float] | pd.DataFrame:
        if name == "covariance":
            return evalica.covariance(evalica.bradley_terry, *data, solver=solver).cov

        if name == "bootstrap":
            return evalica.bootstrap(evalica.elo, *data, n_resamples=20, random_state=0, solver=solver).distribution

        if name == "alpha_bootstrap":
            return evalica.alpha_bootstrap(codings, n_resamples=20, random_state=0, solver=solver).distribution

        scores: pd.Series[float] = _method(name)(*data, solver=solver).scores
        return scores

    names = [*METHODS, "covariance", "bootstrap", "alpha_bootstrap"] * 4

    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, actual in zip(names, pool.map(compute, names), strict=True):
            pd.testing.assert_frame_equal(pd.DataFrame(actual), pd.DataFrame(compute(name)), check_exact=True)


def test_options_are_keyword_only() -> None:
    data = {"method", "xs", "ys", "winners", "xs_indexed", "ys_indexed", "index"}
    data |= {"data", "distance", "scores", "board", "table", "judge", "humans"}

    for name in evalica.__all__:
        function = getattr(evalica, name)

        if inspect.isfunction(function):
            parameters = inspect.signature(function).parameters.values()
            assert {p.name for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD} <= data, name


X2 = (["a", "b"], ["b", "a"], [Winner.X, Winner.Y])
BOARD = evalica.rank_intervals(pd.Series([1.0, 0.0], index=["a", "b"]), stderr=[1.0, 1.0])
COV = pd.DataFrame(np.eye(2), columns=["a", "b"])
JUDGED = (pd.Series([1, 2]), pd.DataFrame([[1, 2], [1, 2]]))

ERRORS: dict[str, tuple[Callable[..., Any], type[Exception], str | None]] = {
    "negative weight": (
        partial(evalica.counting, *X2, weights=[1.0, -1.0]),
        evalica.WeightError,
        "weights must be finite and non-negative",
    ),
    "overflowing weights": (
        partial(evalica.counting, *X2, weights=[1e308, 1e308], win_weight=2.0),
        evalica.WeightError,
        "weights overflow when summed",
    ),
    "overflowing ratings": (
        partial(evalica.elo, *X2, weights=[1e308, 1e308]),
        evalica.WeightError,
        "weights overflow when summed",
    ),
    "unrepresentable scores": (
        partial(evalica.bradley_terry, ["a", "b"], ["b", "a"], [Winner.X, Winner.X], weights=[1e300, 1e-20]),
        evalica.ScoreRangeError,
        "do not fit in floating-point numbers",
    ),
    "pagerank of two separate groups without damping": (
        partial(evalica.covariance, evalica.pagerank, list("abcd"), list("badc"), [Winner.X] * 4, damping=1.0),
        ValueError,
        "the comparisons do not determine the scores of pagerank with this damping; use a smaller one",
    ),
    "ties without wins": (
        partial(evalica.newman, ["a", "b"], ["b", "c"], [Winner.Draw, Winner.Draw]),
        evalica.ScoresUndefinedError,
        "the tie parameter does not exist because no cycle of results has more wins than ties; use bradley_terry",
    ),
    "as many ties as wins in the only cycle": (
        partial(evalica.newman, ["a", "a"], ["b", "b"], [Winner.X, Winner.Draw]),
        evalica.ScoresUndefinedError,
        "no cycle of results has more wins than ties",
    ),
    "unknown winner": (
        partial(evalica.counting, ["a", "b"], ["b", "a"], cast("list[Winner]", [Winner.X, "b"])),
        evalica.UnknownWinnerError,
        "invalid winner value 'b'; use Winner.X, Winner.Y or Winner.Draw",
    ),
    "unknown winner code": (
        partial(evalica.counting, ["a", "b"], ["b", "a"], cast("list[Winner]", np.array([1, 7]))),
        evalica.UnknownWinnerError,
        "invalid winner value 7",
    ),
    "missing winner": (
        partial(evalica.counting, ["a", "b"], ["b", "a"], cast("list[Winner]", pd.Series([np.nan, 1.0]))),
        evalica.UnknownWinnerError,
        "invalid winner value nan",
    ),
    "matrix of winners": (
        partial(evalica.counting, ["a", "b"], ["b", "a"], cast("list[Winner]", np.ones((2, 1), dtype=np.uint8))),
        evalica.UnknownWinnerError,
        "winners must be one-dimensional",
    ),
    "short winners": (
        partial(evalica.counting, ["a", "b"], ["b", "a"], [Winner.X]),
        evalica.LengthMismatchError,
        "xs, ys, winners and weights must have the same length, not 2, 2, 1 and 2",
    ),
    "short winners of matrices": (
        partial(evalica.matrices, [0, 1], [1, 0], [Winner.X], index=pd.Index(["a", "b"])),
        evalica.LengthMismatchError,
        None,
    ),
    "short weights to resample": (
        partial(evalica.bootstrap, evalica.counting, *X2, weights=[1.0]),
        evalica.LengthMismatchError,
        "xs, ys, winners and weights must have the same length, not 2, 2, 2 and 1",
    ),
    "missing element": (
        partial(evalica.counting, ["a", None], ["b", "a"], [Winner.X, Winner.Y]),
        ValueError,
        "elements must not be missing",
    ),
    "missing element among strings": (
        partial(evalica.counting, np.array(["a", np.nan]), ["b", "a"], [Winner.X, Winner.Y]),
        ValueError,
        "NumPy turned a missing element among strings into 'nan'",
    ),
    "missing cluster among strings": (
        partial(evalica.covariance, evalica.counting, *X2, clusters=np.array(["p", np.nan])),
        ValueError,
        "NumPy turned a missing cluster among strings into 'nan'",
    ),
    "element outside index": (
        partial(evalica.counting, *X2, index=["a", "c"]),
        ValueError,
        r"index has no \['b'\]",
    ),
    "repeated element": (
        partial(evalica.counting, *X2, index=["a", "b", "a"]),
        ValueError,
        r"index must have unique labels; repeated: \['a'\]",
    ),
    "fractional resamples": (
        partial(evalica.bootstrap, evalica.counting, *X2, n_resamples=10.5),  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
        ValueError,
        "n_resamples must be an integer of at least 2",
    ),
    "ratings of one rater": (
        partial(evalica.alpha, [1, 2, 3]),
        ValueError,
        "one row per rater and one column per unit",
    ),
    "missing ratings among strings": (
        partial(evalica.alpha, np.array([["yes", "no"], ["yes", np.nan]])),
        ValueError,
        "NumPy turned a missing rating among strings into 'nan'",
    ),
    "separation": (
        partial(evalica.bradley_terry, ["a"], ["b"], [Winner.X]),
        evalica.SeparationError,
        "never lost to a later one",
    ),
    "weak links": (
        partial(evalica.bradley_terry, [*"abcdac"], [*"badcca"], [Winner.X] * 6, weights=[1.0] * 4 + [1e-6] * 2),
        evalica.ScoresUndefinedError,
        r"these groups were hardly compared with each other: \['a', 'b'\], \['c', 'd'\]; add comparisons",
    ),
    "weak links of newman": (
        partial(evalica.newman, [*"abcdac"], [*"badcca"], [Winner.X] * 6, weights=[1.0] * 4 + [1e-6] * 2),
        evalica.ScoresUndefinedError,
        r"these groups were hardly compared with each other: \['a', 'b'\], \['c', 'd'\]; add comparisons",
    ),
    "zero base": (partial(evalica.elo, *X2, base=0.0), ValueError, "base must be finite and positive"),
    "zero scale": (partial(evalica.elo, *X2, scale=0.0), ValueError, "scale must be finite and non-zero"),
    "infinite k": (partial(evalica.elo, *X2, k=float("inf")), ValueError, "k must be finite"),
    "unknown argument": (
        partial(evalica.bradley_terry, *X2, smothing=1.0),  # type: ignore[call-arg] # ty: ignore[unknown-argument]
        TypeError,
        "smothing",
    ),
    "nan tolerance": (
        partial(evalica.bradley_terry, *X2, tolerance=float("nan")),
        ValueError,
        "tolerance must be finite and positive",
    ),
    "negative elo win weight": (
        partial(evalica.elo, *X2, win_weight=-1.0),
        ValueError,
        "win_weight must be finite and non-negative",
    ),
    "covariance of elo": (
        partial(evalica.covariance, _method("elo"), *X2),
        ValueError,
        "covariance does not take elo; use bootstrap",
    ),
    "covariance of average win rate": (
        partial(evalica.covariance, evalica.average_win_rate, *X2),
        ValueError,
        "covariance does not take average_win_rate; use bootstrap",
    ),
    "covariance of counting overflows": (
        partial(evalica.covariance, evalica.counting, *X2, weights=[1e200, 1e200]),
        evalica.WeightError,
        "the covariance of counting overflows or vanishes with these weights; rescale them",
    ),
    "covariance of counting vanishes": (
        partial(evalica.covariance, evalica.counting, *X2, weights=[1e-200, 1e-200]),
        evalica.WeightError,
        "the covariance of counting overflows or vanishes with these weights; rescale them",
    ),
    "zero score": (partial(evalica.pairwise_scores, np.array([1.0, 0.0])), ValueError, "finite and positive"),
    "negative ratio": (
        partial(evalica.alpha, pd.DataFrame([[1.0, -1.0], [1.0, 2.0]]), distance="ratio"),
        ValueError,
        "requires non-negative ratings",
    ),
    "infinite interval": (
        partial(evalica.alpha, pd.DataFrame([[1.0, np.inf], [1.0, 2.0]]), distance="interval"),
        ValueError,
        "requires finite ratings",
    ),
    "interval too wide": (
        partial(evalica.alpha, pd.DataFrame([[0.0, 1e200], [1e200, 1e200]]), distance="interval"),
        ValueError,
        "squared differences fit in floating-point numbers",
    ),
    "interval too narrow": (
        partial(evalica.alpha, pd.DataFrame([[0.0, 1e-200], [1e-200, 1e-200]]), distance="interval"),
        ValueError,
        "squared differences fit in floating-point numbers",
    ),
    "infinite custom distance": (
        partial(evalica.alpha, pd.DataFrame([[1.0, 2.0], [2.0, 2.0]]), distance=lambda _left, _right: np.inf),
        ValueError,
        "a custom distance must be finite and non-negative",
    ),
    "negative custom distance": (
        partial(evalica.alpha, pd.DataFrame([[1.0, 2.0], [2.0, 2.0]]), distance=lambda _left, _right: -1.0),
        ValueError,
        "a custom distance must be finite and non-negative",
    ),
    "overflowing custom distance": (
        partial(evalica.alpha, pd.DataFrame([[1.0, 2.0], [2.0, 2.0]]), distance=lambda _left, _right: 1e308),
        ValueError,
        "the distances overflow when summed",
    ),
    "constant ratings": (
        partial(evalica.alpha, pd.DataFrame([[1.0, 1.0], [1.0, 1.0]])),
        evalica.NoVariationError,
        "the ratings do not vary",
    ),
    "one unit to resample": (
        partial(evalica.alpha_bootstrap, pd.DataFrame([[1.0], [2.0]])),
        evalica.InsufficientDataError,
        "at least two units with two or more ratings",
    ),
    "one cluster to resample": (
        partial(evalica.alpha_bootstrap, pd.DataFrame([[1.0, 1.0], [2.0, 1.0]]), clusters=["a", "a"]),
        evalica.InsufficientDataError,
        "at least two units with two or more ratings, or two clusters",
    ),
    "cluster length to resample": (
        partial(evalica.alpha_bootstrap, pd.DataFrame([[1.0, 1.0], [2.0, 1.0]]), clusters=["a"]),
        evalica.LengthMismatchError,
        "clusters must have one entry per unit",
    ),
    "interval of a low alpha": (
        partial(
            evalica.alpha_confidence_interval,
            pd.DataFrame([[1.0, 3.0], [2.0, 4.0]]),
            distance=lambda left, right: float({left, right} in ({1.0, 2.0}, {3.0, 4.0})),
        ),
        ValueError,
        r"alpha has no confidence interval: alpha must be above -1 / \(n - 1\) for n ratings per unit",
    ),
    "interval without variation": (
        partial(evalica.alpha_confidence_interval, pd.DataFrame([[1.0, 1.0], [1.0, 1.0]])),
        evalica.NoVariationError,
        "the ratings do not vary",
    ),
    "interval of one unit": (
        partial(evalica.alpha_confidence_interval, pd.DataFrame([[1.0, 1.0], [2.0, None]])),
        evalica.InsufficientDataError,
        "at least two units with two or more ratings, or two clusters",
    ),
    "interval of one cluster": (
        partial(evalica.alpha_confidence_interval, pd.DataFrame([[1.0, 1.0], [2.0, 1.0]]), clusters=["a", "a"]),
        evalica.InsufficientDataError,
        "at least two units with two or more ratings, or two clusters",
    ),
    "interval cluster length": (
        partial(evalica.alpha_confidence_interval, pd.DataFrame([[1.0, 1.0], [2.0, 1.0]]), clusters=["a"]),
        evalica.LengthMismatchError,
        "clusters must have one entry per unit",
    ),
    "interval confidence level": (
        partial(evalica.alpha_confidence_interval, pd.DataFrame([[1.0, 1.0], [2.0, 1.0]]), confidence_level=1.0),
        ValueError,
        "confidence_level must be between 0 and 1",
    ),
    "fractional index": (
        partial(evalica.matrices, cast("list[int]", [0.5]), [0], [Winner.X], index=pd.Index(["a"])),
        TypeError,
        None,
    ),
    "too few draws": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0], index=["a", "b"]), draws=[[1.0, np.nan], [1.0, 0.0]]),
        ValueError,
        "every element needs at least two draws",
    ),
    "infinite draws": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0], index=["a", "b"]), draws=[[1.0, np.inf], [1.0, 0.0]]),
        ValueError,
        "draws must be finite or NaN for missing",
    ),
    "covariance without the names of the rows": (
        partial(
            evalica.rank_intervals, pd.Series([1.0, 0.0], index=["a", "b"]), cov=cast("pd.DataFrame", OtherTable(COV))
        ),
        ValueError,
        r"cov has no rows for \['a', 'b'\]",
    ),
    "ragged draws": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0], index=["a", "b"]), draws=[[1.0, 0.0, 1.0]]),
        ValueError,
        "draws must be resamples x 2 elements",
    ),
    "infinite scores": (
        partial(evalica.rank_intervals, pd.Series([1.0, np.inf], index=["a", "b"]), stderr=[1.0, 1.0]),
        ValueError,
        "scores must be finite",
    ),
    "rank confidence level": (
        partial(
            evalica.rank_intervals,
            pd.Series([1.0, 0.0], index=["a", "b"]),
            stderr=[1.0, 1.0],
            confidence_level=1.0,
        ),
        ValueError,
        "confidence_level must be between 0 and 1",
    ),
    "too few clusters": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0], index=["a", "b"]), stderr=[1.0, 1.0], n_clusters=0),
        ValueError,
        "n_clusters must be whole numbers of at least 1",
    ),
    "ragged clusters": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0], index=["a", "b"]), cov=np.eye(2), n_clusters=[2, 2, 2]),
        ValueError,
        r"n_clusters must be one number, or have 2 values, not \(3,\)",
    ),
    "negative index": (
        partial(evalica.matrices, [-1], [0], [Winner.X], index=pd.Index(["a"])),
        IndexError,
        "index out of range",
    ),
    "huge index": (
        partial(evalica.matrices, (2**64,), [0], [Winner.X], index=pd.Index(["a"])),
        IndexError,
        "index out of range",
    ),
    "judge scoring": (
        partial(evalica.judge_check, *JUDGED, scoring=cast("Any", "f1")),
        ValueError,
        "scoring must be 'accuracy' or 'neg_rmse'",
    ),
    "judge epsilon": (
        partial(evalica.judge_check, *JUDGED, epsilon=1.0),
        ValueError,
        "epsilon must be at least 0 and below 1",
    ),
    "judge discovery rate": (
        partial(evalica.judge_check, *JUDGED, q=0.0),
        ValueError,
        "q must be between 0 and 1",
    ),
    "judge items": (
        partial(evalica.judge_check, *JUDGED, min_items=1),
        ValueError,
        "min_items must be an integer of at least 2",
    ),
    "too few items to judge": (
        partial(evalica.judge_check, *JUDGED),
        evalica.InsufficientDataError,
        "another human label; give humans one row per annotator, or lower min_items",
    ),
    "annotators in columns": (
        lambda solver: evalica.judge_check(
            pd.Series(1, index=[f"item {i}" for i in range(40)]),
            pd.DataFrame(1, index=[f"item {i}" for i in range(40)], columns=["ann", "bob", "cat"]),
            solver=solver,
        ),
        evalica.InsufficientDataError,
        "give humans one row per annotator",
    ),
    "repeated item to judge": (
        partial(evalica.judge_check, pd.Series([1, 1], index=["x", "x"]), JUDGED[1]),
        ValueError,
        r"judge must have unique labels; repeated: \['x'\]",
    ),
    "repeated score": (
        partial(evalica.rank_intervals, pd.Series([2.0, 1.0, 0.0], index=["a", "b", "a"]), stderr=[1.0, 1.0, 1.0]),
        ValueError,
        r"scores must have unique labels; repeated: \['a'\]",
    ),
    "unknown test": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0]), draws=np.eye(2), test=cast("Any", "z")),
        ValueError,
        "test must be 't' or 'percentile'",
    ),
    "percentile test without draws": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0]), stderr=[1.0, 1.0], test="percentile"),
        ValueError,
        "the percentile test needs draws",
    ),
    "too few draws for the percentile test": (
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0]), draws=[[1.0, 0.0]] * 39, test="percentile"),
        evalica.InsufficientDataError,
        "the percentile test of 2 elements needs at least 40 draws, not 39",
    ),
    "infinite label": (
        partial(evalica.judge_check, pd.Series([1, np.inf]), JUDGED[1], scoring="neg_rmse"),
        ValueError,
        "neg_rmse needs labels between -1e150 and 1e150",
    ),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("case", ERRORS.keys())
def test_errors_are_named_in_both_solvers(case: str, solver: SolverName) -> None:
    _skip_unavailable(solver)
    function, error, match = ERRORS[case]

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        with pytest.raises(error, match=match) as info:
            function(solver=solver)

    assert type(info.value) is error


PROBLEMS: dict[type[Exception], Exception] = {
    type(problem): problem
    for problem in (
        evalica.AssumptionWarning("message"),
        evalica.ConvergenceWarning("newman", 100),
        evalica.EvalicaWarning("message"),
        evalica.FewDisagreementsWarning(3, 10, "units"),
        evalica.FewDrawsWarning(50, 200, ["a"]),
        evalica.InsufficientDataError("message"),
        evalica.InsufficientRatingsError(),
        evalica.LengthMismatchError("message"),
        evalica.NoVariationError(),
        evalica.NonNumericRatingsError("interval", "good"),
        evalica.OneSidedPairsWarning([("a", "b")]),
        evalica.RustExtensionWarning("message"),
        evalica.ScoreDimensionError(2),
        evalica.ScoreRangeError("message"),
        evalica.ScoresUndefinedError("message"),
        evalica.SelfComparisonWarning(2, 5),
        evalica.SeparationError([["a"], ["b"]], "set smoothing > 0"),
        evalica.SkewedDrawsWarning(["a", "b"]),
        evalica.SmallSampleWarning(5, 30, "clusters", ["a", "b"]),
        evalica.SolverError("rust"),
        evalica.UndefinedResamplesWarning(3, 100, "scores"),
        evalica.UnevenComparisonsWarning("a", ["b", "c"]),
        evalica.UnknownDistanceError("cosine"),
        evalica.UnknownWinnerError("message"),
        evalica.WeightError("message"),
        evalica.ZeroWidthWarning("the raters never disagree"),
    )
}


def _public_problems() -> list[type[Exception]]:
    public = [getattr(evalica, name) for name in evalica.__all__]
    return [item for item in public if isinstance(item, type) and issubclass(item, Exception)]


@pytest.mark.parametrize("problem", _public_problems())
def test_problems_survive_pickling(problem: type[Exception]) -> None:
    original = PROBLEMS[problem]
    restored = pickle.loads(pickle.dumps(original))  # noqa: S301

    assert type(restored) is problem
    assert str(restored) == str(original)
    assert str(vars(restored)) == str(vars(original))


def test_warnings_have_one_base() -> None:
    kinds = [problem for problem in _public_problems() if issubclass(problem, Warning)]

    assert kinds
    assert all(issubclass(kind, evalica.EvalicaWarning) for kind in kinds)
    # The filters written for the untyped warnings keep working.
    assert issubclass(evalica.EvalicaWarning, UserWarning)
    assert issubclass(evalica.ConvergenceWarning, RuntimeWarning)
    assert issubclass(evalica.RustExtensionWarning, RuntimeWarning)


@pytest.mark.parametrize(
    "function",
    [
        *(partial(_method(name), *X2) for name in METHODS),
        partial(evalica.bootstrap, evalica.counting, *X2),
        partial(evalica.covariance, evalica.bradley_terry, *X2),
        partial(evalica.matrices, [0], [1], [Winner.X], pd.Index(["a", "b"])),
        partial(evalica.pairwise_scores, [1.0, 2.0]),
        partial(evalica.alpha, [[1, 2], [1, 1]]),
        partial(evalica.alpha_bootstrap, [[1, 2], [1, 1]]),
        partial(evalica.alpha_confidence_interval, [[1, 2], [1, 1]]),
        partial(evalica.rank_intervals, pd.Series([1.0, 0.0]), stderr=[1.0, 1.0]),
    ],
)
def test_unknown_solver(function: Callable[..., Any]) -> None:
    with pytest.raises(evalica.SolverError, match=r"the 'rust' solver is not available; use .*'naive'"):
        function(solver="rust")
