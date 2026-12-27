from __future__ import annotations

import io
import re
import string
import unittest.mock
import warnings
from functools import partial
from typing import TYPE_CHECKING

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings

import evalica
from conftest import rating_dataframes
from evalica import (
    AlphaBootstrapResult,
    AlphaConfidenceIntervalResult,
    AlphaResult,
    DistanceFunc,
    DistanceName,
    SolverName,
)
from evalica.__main__ import read_alpha_csv
from evalica._alpha import _coincidence_matrix, _compute_expected_matrix

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    import numpy.typing as npt
    from pytest_codspeed import BenchmarkFixture


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha(codings: pd.DataFrame, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    result = evalica.alpha(codings, solver=solver)
    assert result.alpha == pytest.approx(904 / 1216)
    assert result.solver == solver


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_gcl(gcl: pd.DataFrame, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    result = evalica.alpha(gcl, solver=solver)
    assert result.alpha == pytest.approx(0.0833333)
    assert result.solver == solver


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_nominal_default(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = [
        [1, 1, None, 1],
        [2, 2, 3, 2],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [2, 2, 2, 2],
        [1, 2, 3, 4],
        [4, 4, 4, 4],
        [1, 1, 2, 1],
        [2, 2, 2, 2],
        [None, 5, 5, 5],
        [None, None, 1, 1],
    ]
    df = pd.DataFrame(data).T
    result = evalica.alpha(df, solver=solver)
    assert result.alpha == pytest.approx(0.7434211)
    assert result.solver == solver


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_interval(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = [[1, 2], [2, 3], [3, 4]]
    df = pd.DataFrame(data).T

    res_nom = evalica.alpha(df, distance="nominal", solver=solver)
    assert res_nom.alpha == pytest.approx(-0.1538462)
    assert res_nom.solver == solver

    res_int = evalica.alpha(df, distance="interval", solver=solver)
    assert res_int.alpha == pytest.approx(0.5454545)
    assert res_int.solver == solver


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_ordinal(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = [[1, 2], [2, 3]]
    df = pd.DataFrame(data).T
    res_ord = evalica.alpha(df, distance="ordinal", solver=solver)
    res_int = evalica.alpha(df, distance="interval", solver=solver)
    assert res_ord.alpha == res_int.alpha
    assert res_ord.solver == solver
    assert res_int.solver == solver


def _varies(data: pd.DataFrame) -> bool:
    pairable = data.loc[:, data.notna().sum(axis=0) > 1]
    return len(pairable.melt()["value"].dropna().unique()) > 1


@st.composite
def coded_ratings(draw: st.DrawFn, n_labels: int = 6) -> pd.DataFrame:
    n_observers = draw(st.integers(2, 5))
    n_units = draw(st.integers(2, 8))
    cell = st.none() | st.integers(0, n_labels - 1)
    df = pd.DataFrame([[draw(cell) for _ in range(n_units)] for _ in range(n_observers)], dtype=object)
    assume(_varies(df))
    return df


@st.composite
def clustered_ratings(draw: st.DrawFn) -> tuple[pd.DataFrame, list[int]]:
    codes = draw(coded_ratings())
    clusters = draw(st.lists(st.integers(0, 3), min_size=codes.shape[1], max_size=codes.shape[1]))
    return codes, clusters


def _relabel(codes: pd.DataFrame, labels: Sequence[object]) -> pd.DataFrame:
    rows = [[None if code is None else labels[code] for code in row] for row in codes.itertuples(index=False)]
    return pd.DataFrame(rows, dtype=object)


def _assert_same_alpha(actual: AlphaResult, expected: AlphaResult) -> None:
    assert actual.alpha == pytest.approx(expected.alpha, nan_ok=True)
    assert actual.observed == pytest.approx(expected.observed, nan_ok=True)
    assert actual.expected == pytest.approx(expected.expected, nan_ok=True)


numbers_strategy = st.integers() | st.floats(allow_nan=False, allow_infinity=False)
strings_strategy = st.text() | st.integers().map(str) | st.floats().map(str)
labels_strategy = numbers_strategy | strings_strategy


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(codes=coded_ratings(), labels=st.lists(labels_strategy, min_size=6, max_size=6, unique=True))
def test_alpha_nominal_label_invariance(codes: pd.DataFrame, labels: list[object], solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    expected = evalica.alpha(codes, distance="nominal", solver=solver)
    actual = evalica.alpha(_relabel(codes, labels), distance="nominal", solver=solver)

    _assert_same_alpha(actual, expected)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(
    codes=coded_ratings(),
    labels=st.one_of(
        st.lists(numbers_strategy, min_size=6, max_size=6, unique=True),
        st.lists(strings_strategy, min_size=6, max_size=6, unique=True),
    ).map(sorted),
)
def test_alpha_ordinal_rank_invariance(codes: pd.DataFrame, labels: list[object], solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    expected = evalica.alpha(codes, distance="ordinal", solver=solver)
    actual = evalica.alpha(_relabel(codes, labels), distance="ordinal", solver=solver)

    _assert_same_alpha(actual, expected)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize(("distance", "shift"), [("interval", st.integers(-100, 100)), ("ratio", st.just(0))])
@given(
    codes=coded_ratings(),
    labels=st.lists(st.integers(0, 1000), min_size=6, max_size=6, unique=True),
    data=st.data(),
)
def test_alpha_numeric_scale_invariance(
    codes: pd.DataFrame,
    labels: list[int],
    data: st.DataObject,
    distance: DistanceName,
    shift: st.SearchStrategy[int],
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    scale = data.draw(st.integers(1, 100))
    offset = data.draw(shift)
    transformed = [scale * label + offset for label in labels]

    expected = evalica.alpha(_relabel(codes, labels), distance=distance, solver=solver)
    actual = evalica.alpha(_relabel(codes, transformed), distance=distance, solver=solver)

    assert actual.alpha == pytest.approx(expected.alpha)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(codes=coded_ratings(), exponent=st.integers(-1000, 1000))
def test_alpha_interval_is_right_or_rejected_at_any_scale(
    codes: pd.DataFrame,
    exponent: int,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    scaled = _relabel(codes, [label * 2.0**exponent for label in range(6)])
    expected = evalica.alpha(codes, distance="interval", solver=solver)

    try:
        actual = evalica.alpha(scaled, distance="interval", solver=solver)
    except ValueError as error:
        assert "squared differences" in str(error)  # noqa: PT017
        assert abs(exponent) > 500
    else:
        assert actual.alpha == pytest.approx(expected.alpha)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("dtype", [np.float64, np.object_, np.str_])
@given(codes=coded_ratings())
def test_alpha_of_an_array(codes: pd.DataFrame, dtype: type[np.generic], solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = codes.astype(np.float64).to_numpy().astype(dtype)

    if dtype is np.str_ and codes.isna().to_numpy().any():
        with pytest.raises(ValueError, match="missing rating among strings"):
            evalica.alpha(data, solver=solver)
    else:
        _assert_same_alpha(evalica.alpha(data, solver=solver), evalica.alpha(codes, solver=solver))


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("distance", ["interval", "ratio"])
@given(
    codes=coded_ratings(),
    text=strings_strategy,
    numbers=st.lists(st.integers(), min_size=5, max_size=5, unique=True),
)
def test_alpha_numeric_distance_rejects_labels(
    codes: pd.DataFrame,
    text: str,
    numbers: list[int],
    distance: DistanceName,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    rated_units = codes.loc[:, codes.notna().sum(axis=0) > 1]
    assume(rated_units.isin([0]).to_numpy().any())

    data = _relabel(codes, [text, *numbers])

    with pytest.raises(evalica.NonNumericRatingsError, match=distance):
        evalica.alpha(data, distance=distance, solver=solver)

    with pytest.raises(evalica.NonNumericRatingsError, match=distance):
        evalica.alpha_bootstrap(data, distance=distance, solver=solver, n_resamples=2)


@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
@given(codes=coded_ratings(), labels=st.lists(st.integers(0, 1000), min_size=6, max_size=6, unique=True))
def test_read_alpha_csv_numbers(codes: pd.DataFrame, labels: list[int], distance: DistanceName) -> None:
    data = _relabel(codes, labels)
    parsed = read_alpha_csv(io.StringIO(data.to_csv(header=False, index=False)))

    _assert_same_alpha(evalica.alpha(parsed, distance=distance), evalica.alpha(data, distance=distance))


@given(
    codes=coded_ratings(),
    text=st.text(string.ascii_letters).map(lambda text: f"x{text}"),
    numbers=st.lists(st.integers(-1000, 1000), min_size=5, max_size=5, unique=True),
)
def test_read_alpha_csv_labels(codes: pd.DataFrame, text: str, numbers: list[int]) -> None:
    assume(codes.isin([0]).to_numpy().any())

    data = _relabel(codes, [text, *numbers])
    parsed = read_alpha_csv(io.StringIO(data.to_csv(header=False, index=False)))

    assert all(isinstance(value, str) for value in parsed.to_numpy().ravel() if pd.notna(value))
    _assert_same_alpha(evalica.alpha(parsed, distance="nominal"), evalica.alpha(data, distance="nominal"))


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_ratio(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = [[1, 2], [2, 4]]
    df = pd.DataFrame(data).T
    res_ratio = evalica.alpha(df, distance="ratio", solver=solver)
    assert res_ratio.alpha == pytest.approx(0.1712707)
    assert res_ratio.solver == solver


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_unknown_distance(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = [[1, 2], [2, 3]]
    df = pd.DataFrame(data).T
    with pytest.raises(
        evalica.UnknownDistanceError,
        match="unknown distance 'mystery'; use nominal, ordinal, interval, ratio or a function",
    ):
        evalica.alpha(df, distance="mystery", solver=solver)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_no_pairable_units(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    df = pd.DataFrame([[1, None], [None, 2]])
    with pytest.raises(evalica.InsufficientRatingsError, match="no unit has two or more ratings"):
        evalica.alpha(df, solver=solver)


@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
def test_alpha_distances_codings(codings: pd.DataFrame, distance: DistanceName) -> None:
    if not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    result_pyo3 = evalica.alpha(codings, distance=distance, solver="pyo3")
    result_naive = evalica.alpha(codings, distance=distance, solver="naive")

    for result in (result_pyo3, result_naive):
        assert isinstance(result, AlphaResult)
        assert isinstance(result.alpha, float)
        assert isinstance(result.observed, float)
        assert isinstance(result.expected, float)
        assert result.solver in ("pyo3", "naive")

    assert result_pyo3.alpha == pytest.approx(result_naive.alpha)
    assert result_pyo3.observed == pytest.approx(result_naive.observed)
    assert result_pyo3.expected == pytest.approx(result_naive.expected)


@pytest.mark.parametrize("distance", ["nominal", "ordinal"])
def test_alpha_distances_gcl(gcl: pd.DataFrame, distance: DistanceName) -> None:
    if not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    result_pyo3 = evalica.alpha(gcl, distance=distance, solver="pyo3")
    result_naive = evalica.alpha(gcl, distance=distance, solver="naive")

    for result in (result_pyo3, result_naive):
        assert isinstance(result, AlphaResult)
        assert isinstance(result.alpha, float)
        assert isinstance(result.observed, float)
        assert isinstance(result.expected, float)
        assert result.solver in ("pyo3", "naive")

    assert result_pyo3.alpha == pytest.approx(result_naive.alpha)
    assert result_pyo3.observed == pytest.approx(result_naive.observed)
    assert result_pyo3.expected == pytest.approx(result_naive.expected)


@pytest.mark.parametrize(
    ("distance", "solver"),
    [
        ("nominal", "naive"),
        ("nominal", "pyo3"),
        ("ordinal", "naive"),
        ("ordinal", "pyo3"),
        ("interval", "naive"),
        ("interval", "pyo3"),
        ("ratio", "naive"),
        ("ratio", "pyo3"),
    ],
)
@given(data=rating_dataframes())
def test_alpha_properties(data: pd.DataFrame, distance: DistanceName, solver: SolverName) -> None:
    if not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    result = evalica.alpha(data, distance=distance, solver=solver)

    assert isinstance(result, AlphaResult)
    assert isinstance(result.alpha, float)
    assert np.isfinite(result.alpha)
    assert result.observed >= 0.0
    assert result.expected >= 0.0
    assert result.solver == solver


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
@given(data=rating_dataframes())
def test_alpha_solvers_hypothesis(data: pd.DataFrame, distance: DistanceName) -> None:
    result_pyo3 = evalica.alpha(data, distance=distance, solver="pyo3")
    result_naive = evalica.alpha(data, distance=distance, solver="naive")

    assert result_pyo3.alpha == pytest.approx(result_naive.alpha)
    assert result_pyo3.observed == pytest.approx(result_naive.observed)
    assert result_pyo3.expected == pytest.approx(result_naive.expected)


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
@settings(max_examples=12, deadline=None)
@given(
    data=rating_dataframes(),
    distance=st.sampled_from(["nominal", "ordinal", "interval", "ratio"]),
)
def test_alpha_bootstrap_solvers_hypothesis(
    data: pd.DataFrame,
    distance: DistanceName,
) -> None:
    alpha_pyo3 = evalica.alpha(data, distance=distance, solver="pyo3")
    alpha_naive = evalica.alpha(data, distance=distance, solver="naive")
    assume(alpha_pyo3.expected > 0.0 and alpha_naive.observed > 0.0)
    assume((data.notna().sum(axis=0) > 1).sum() > 1)

    n_resamples = 1000
    confidence_level = 0.95
    random_state = 42

    result_pyo3 = evalica.alpha_bootstrap(
        data,
        distance=distance,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
        solver="pyo3",
    )
    result_naive = evalica.alpha_bootstrap(
        data,
        distance=distance,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
        solver="naive",
    )

    for result in (result_pyo3, result_naive):
        assert isinstance(result, AlphaBootstrapResult)
        assert isinstance(result, AlphaResult)
        assert result.n_resamples == n_resamples
        assert result.confidence_level == confidence_level
        assert len(result.distribution) == n_resamples
        assert not np.isinf(result.distribution).any()

    assert result_pyo3.alpha == pytest.approx(result_naive.alpha)
    assert result_pyo3.observed == pytest.approx(result_naive.observed)
    assert result_pyo3.expected == pytest.approx(result_naive.expected)
    np.testing.assert_allclose(result_pyo3.distribution, result_naive.distribution, rtol=1e-9, atol=1e-9)
    assert result_pyo3.low == pytest.approx(result_naive.low)
    assert result_pyo3.high == pytest.approx(result_naive.high)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(data=rating_dataframes())
def test_alpha_perfect_agreement_bounds(data: pd.DataFrame, solver: SolverName) -> None:
    if not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    result = evalica.alpha(data, distance="nominal", solver=solver)

    assert result.alpha <= 1.0


@pytest.mark.parametrize(
    ("distance", "solver"),
    [
        ("nominal", "naive"),
        ("nominal", "pyo3"),
        ("ordinal", "naive"),
        ("ordinal", "pyo3"),
        ("interval", "naive"),
        ("interval", "pyo3"),
        ("ratio", "naive"),
        ("ratio", "pyo3"),
    ],
)
def test_alpha_performance(
    codings: pd.DataFrame,
    distance: DistanceName,
    solver: SolverName,
    benchmark: BenchmarkFixture,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    func = partial(evalica.alpha, codings, distance=distance, solver=solver)

    benchmark(func)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_non_numeric(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    df = pd.DataFrame([["A", "B"], ["B", "A"], ["A", "A"]]).T
    result = evalica.alpha(df, distance="nominal", solver=solver)
    assert isinstance(result.alpha, float)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("function", [evalica.alpha, evalica.alpha_bootstrap])
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio", lambda left, right: abs(left - right)])
@given(rating=st.integers(0, 5), raters=st.integers(2, 4), units=st.integers(1, 4))
def test_alpha_without_variation(
    function: Callable[..., AlphaResult],
    distance: DistanceName,
    rating: int,
    raters: int,
    units: int,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    with pytest.raises(evalica.NoVariationError, match="the ratings do not vary"):
        function(pd.DataFrame(np.full((raters, units), rating)), distance=distance, solver=solver)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_single_rater_units(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    df = pd.DataFrame(
        {
            "rater1": ["A", "B", np.nan],
            "rater2": ["A", "B", np.nan],
            "rater3": [np.nan, np.nan, "C"],
        },
    ).T
    result = evalica.alpha(df, distance="nominal", solver=solver)
    assert isinstance(result, AlphaResult)
    assert result.alpha == 1.0


def test_coincidence_matrix_skip_insufficient_raters() -> None:
    matrix_indices = np.array(
        [
            [0, 1, -1],
            [-1, -1, -1],
            [2, 3, 4],
        ],
        dtype=np.int64,
    )

    result = _coincidence_matrix(matrix_indices, n_unique=5)

    assert result.shape == (5, 5)
    assert isinstance(result, np.ndarray)


def test_compute_expected_matrix_zero_case() -> None:
    coincidence = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64)

    result = _compute_expected_matrix(coincidence)

    assert result.shape == (2, 2)
    assert np.array_equal(result, np.zeros((2, 2)))


def test_alpha_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evalica._solver.PYO3_AVAILABLE", False)
    data = pd.DataFrame([[1, 2], [2, 3]])

    for function in (evalica.alpha, evalica.alpha_bootstrap, evalica.alpha_confidence_interval):
        with pytest.raises(evalica.SolverError, match="the 'pyo3' solver is not available"):
            function(data, solver="pyo3")


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_nominal_reference(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = [
        [1, 1, None, 1],
        [2, 2, 3, 2],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [2, 2, 2, 2],
        [1, 2, 3, 4],
        [4, 4, 4, 4],
        [1, 1, 2, 1],
        [2, 2, 2, 2],
        [None, 5, 5, 5],
        [None, None, 1, 1],
    ]
    df = pd.DataFrame(data).T
    result = evalica.alpha_bootstrap(df, distance="nominal", n_resamples=5000, random_state=12345, solver=solver)

    assert isinstance(result, AlphaBootstrapResult)
    assert isinstance(result, AlphaResult)
    assert result.alpha == pytest.approx(0.7434211)
    assert 0.35 <= result.low <= 0.48
    assert result.high == 1.0
    assert result.n_resamples == 5000
    assert result.confidence_level == 0.95
    assert len(result.distribution) == 5000
    assert result.solver == solver


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
def test_alpha_bootstrap_solvers_match(
    codings: pd.DataFrame,
    distance: DistanceName,
) -> None:
    n_resamples = 1000
    confidence_level = 0.95
    random_state = 42

    result_pyo3 = evalica.alpha_bootstrap(
        codings,
        distance=distance,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
        solver="pyo3",
    )
    result_naive = evalica.alpha_bootstrap(
        codings,
        distance=distance,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
        solver="naive",
    )

    for result in (result_pyo3, result_naive):
        assert isinstance(result, AlphaBootstrapResult)
        assert isinstance(result, AlphaResult)
        assert result.n_resamples == n_resamples
        assert result.confidence_level == confidence_level
        assert len(result.distribution) == n_resamples

    assert result_pyo3.alpha == pytest.approx(result_naive.alpha)
    assert result_pyo3.observed == pytest.approx(result_naive.observed)
    assert result_pyo3.expected == pytest.approx(result_naive.expected)
    assert result_pyo3.low == pytest.approx(result_naive.low)
    assert result_pyo3.high == pytest.approx(result_naive.high)

    np.testing.assert_allclose(result_pyo3.distribution, result_naive.distribution, rtol=1e-9)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_no_truncation(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    df = pd.DataFrame([[1, 1, 2], [2, 2, 2], [3, 3, 3], [1, 2, 1]]).T
    result = evalica.alpha_bootstrap(
        df,
        n_resamples=2300,
        random_state=7,
        solver=solver,
    )
    assert result.n_resamples == 2300
    assert len(result.distribution) == 2300


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_needs_two_units(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    with pytest.raises(ValueError, match="at least two units with two or more ratings"):
        evalica.alpha_bootstrap(pd.DataFrame([[1, 2], [2, None]]), solver=solver)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_leaves_out_undefined(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    data = pd.DataFrame([[1, 1], [1, 2]])

    with pytest.warns(evalica.UndefinedResamplesWarning, match="have no alpha") as caught:
        result = evalica.alpha_bootstrap(data, n_resamples=100, random_state=0, solver=solver)

    undefined = int(result.distribution.isna().sum())
    messages = [str(warning.message) for warning in caught]

    assert 0 < undefined < 100
    assert messages[0].startswith(f"{undefined} of 100 resamples have no alpha")
    assert messages[1].startswith("only 2 units with two or more ratings; with fewer than 30")
    assert result.n_resamples == 100
    assert np.isfinite([result.low, result.high]).all()

    draws = {seed: np.random.default_rng(seed).multinomial(2, [0.5, 0.5], 2)[:, 0].tolist() for seed in range(50)}
    seed = next(seed for seed, counts in draws.items() if counts == [2, 1])

    with pytest.raises(evalica.InsufficientDataError, match="fewer than two resamples have an alpha"):
        evalica.alpha_bootstrap(data, n_resamples=2, random_state=seed, solver=solver)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_takes_a_generator(codings: pd.DataFrame, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    run = partial(evalica.alpha_bootstrap, codings, n_resamples=10, solver=solver)
    seeded = run(random_state=0)
    generated = run(random_state=np.random.default_rng(0))

    pd.testing.assert_series_equal(generated.distribution, seeded.distribution)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_negative_random_state_error(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    df = pd.DataFrame([[1, 2], [2, 1], [1, 1]]).T
    with pytest.raises(ValueError, match="non-negative integer"):
        evalica.alpha_bootstrap(df, n_resamples=1000, random_state=-1, solver=solver)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_invalid_n_resamples_error(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    df = pd.DataFrame([[1, 2], [2, 1], [1, 1]]).T
    with pytest.raises(ValueError, match="n_resamples must be an integer of at least 2"):
        evalica.alpha_bootstrap(df, n_resamples=0, solver=solver)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_invalid_confidence_level_error(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    df = pd.DataFrame([[1, 2], [2, 1], [1, 1]]).T
    with pytest.raises(ValueError, match="confidence_level must be between 0 and 1"):
        evalica.alpha_bootstrap(df, n_resamples=1000, confidence_level=1.5, solver=solver)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
@pytest.mark.parametrize("clustered", [False, True])
@settings(max_examples=25)
@given(ratings=clustered_ratings(), seed=st.integers(0, 2**32 - 1))
def test_alpha_bootstrap_draws_whole_units(
    ratings: tuple[pd.DataFrame, list[int]],
    seed: int,
    *,
    clustered: bool,
    distance: DistanceName,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    codes, clusters = ratings if clustered else (ratings[0], None)
    pairable = codes.notna().sum(axis=0).to_numpy() > 1
    groups = np.arange(codes.shape[1]) if clusters is None else np.array(clusters)
    present = [group for group in dict.fromkeys(groups) if group in groups[pairable]]
    n_groups = len(present)
    assume(n_groups > 1 and evalica.alpha(codes, distance, solver=solver).observed > 0.0)
    draws = np.random.default_rng(seed).multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=5)
    expected = []

    for times in draws:
        drawn = [np.flatnonzero(pairable & (groups == group)) for group in np.repeat(present, times)]
        units = codes.take(np.concatenate(drawn), axis=1)
        resample = units.set_axis(range(units.shape[1]), axis=1)
        expected.append(evalica.alpha(resample, distance, solver=solver).alpha if _varies(resample) else np.nan)

    assume(np.isfinite(expected).sum() > 1)
    result = evalica.alpha_bootstrap(
        codes, distance, solver=solver, clusters=clusters, n_resamples=5, random_state=seed
    )

    np.testing.assert_allclose(result.distribution, expected, atol=1e-9)
    assert result.stderr == pytest.approx(pd.Series(expected).std(), abs=1e-9)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_bootstrap_chunks_change_nothing(codings: pd.DataFrame, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    whole = evalica.alpha_bootstrap(codings, n_resamples=50, random_state=0, solver=solver)

    with unittest.mock.patch("evalica._resampling.RESAMPLED", 1):
        chunked = evalica.alpha_bootstrap(codings, n_resamples=50, random_state=0, solver=solver)

    pd.testing.assert_series_equal(chunked.distribution, whole.distribution)


def _has_interval(codes: pd.DataFrame, clusters: Collection[int], distance: DistanceName = "nominal") -> bool:
    try:
        return evalica.alpha_confidence_interval(codes, distance, clusters=clusters, solver="naive").stderr > 0
    except ValueError:
        return False


def _masi(left: frozenset[int], right: frozenset[int]) -> float:
    shared = len(left & right)
    monotonicity = 1.0 if left == right else 2 / 3 if left <= right or right <= left else 1 / 3
    return 1.0 - monotonicity * shared / len(left | right)


CUSTOM_DISTANCES: dict[DistanceName, DistanceFunc[int]] = {
    "nominal": lambda left, right: float(left != right),
    "interval": lambda left, right: (left - right) ** 2,
    "ratio": lambda left, right: ((left - right) / (left + right)) ** 2 if left != right else 0.0,
}


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("distance", ["nominal", "interval", "ratio"])
@given(ratings=clustered_ratings())
def test_alpha_custom_distance_equals_the_named(
    ratings: tuple[pd.DataFrame, list[int]],
    distance: DistanceName,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    codes, clusters = ratings
    func = CUSTOM_DISTANCES[distance]
    _assert_same_alpha(evalica.alpha(codes, func, solver=solver), evalica.alpha(codes, distance, solver=solver))
    findings = [list(map(str, evalica.lint.ratings(codes, metric, clusters=clusters))) for metric in (func, distance)]
    assert findings[0] == findings[1]

    assume(_has_interval(codes, clusters, distance))
    actual = evalica.alpha_confidence_interval(codes, func, clusters=clusters, solver=solver)
    expected = evalica.alpha_confidence_interval(codes, distance, clusters=clusters, solver=solver)
    assert (actual.low, actual.high) == pytest.approx((expected.low, expected.high))

    bootstrap = partial(
        evalica.alpha_bootstrap, codes, clusters=clusters, n_resamples=20, random_state=0, solver=solver
    )
    np.testing.assert_allclose(bootstrap(func).distribution, bootstrap(distance).distribution, atol=1e-12)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(
    codes=coded_ratings(),
    labels=st.lists(st.frozensets(st.integers(0, 5), min_size=1), min_size=6, max_size=6, unique=True),
)
def test_alpha_custom_distance_takes_any_labels(
    codes: pd.DataFrame,
    labels: list[frozenset[int]],
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    expected = evalica.alpha(codes, lambda left, right: _masi(labels[left], labels[right]), solver=solver)
    actual = evalica.alpha(_relabel(codes, labels), _masi, solver=solver)

    _assert_same_alpha(actual, expected)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(
    codes=coded_ratings(),
    table=st.lists(st.lists(st.integers(1, 100), min_size=6, max_size=6), min_size=6, max_size=6).map(np.array),
    scale=st.integers(1, 100),
    itself=st.sampled_from([0.0, 1.0, -1.0, np.nan]),
)
def test_alpha_custom_distance_takes_both_directions(
    codes: pd.DataFrame,
    table: npt.NDArray[np.int64],
    scale: int,
    itself: float,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    mean = (table + table.T) / 2
    expected = evalica.alpha(codes, lambda left, right: float(mean[left, right]), solver=solver)

    def distance(left: int, right: int) -> float:
        return scale * table[left, right] if left != right else itself

    assert evalica.alpha(codes, distance, solver=solver).alpha == pytest.approx(expected.alpha)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_custom_distance_raises_its_own_error(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    error = LookupError("no distance")

    def distance(_left: object, _right: object) -> float:
        raise error

    with pytest.raises(LookupError) as raised:
        evalica.alpha([[1, 2], [2, 2]], distance, solver=solver)

    assert raised.value is error


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_confidence_interval_reference(codings: pd.DataFrame, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    result = evalica.alpha_confidence_interval(codings, solver=solver)

    # Gwet (2015), Table 3, prints 0.1455: he mixes two versions of the agreement, which differ by O(1 / n).
    assert result.alpha == pytest.approx(904 / 1216)
    assert result.stderr == pytest.approx(0.1455, rel=0.03)
    assert result.stderr == pytest.approx(0.1419369)

    # Hughes (2022), Section 5.2: the 11 units have 40 ratings, and the squares of their numbers add up to 150.
    raters = (40 - 150 / 40) / 10

    def log_theta(alpha: float) -> float:
        return float(np.log((1 + (raters - 1) * alpha) / (1 - alpha)))

    slope = raters / ((1 + (raters - 1) * result.alpha) * (1 - result.alpha))
    margin = 2.228138851986274 * result.stderr * slope
    assert log_theta(result.low) == pytest.approx(log_theta(result.alpha) - margin)
    assert log_theta(result.high) == pytest.approx(log_theta(result.alpha) + margin)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_confidence_interval_of_two_raters(solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    codes = pd.DataFrame([[1, 2, 1, 2, 1, 2], [1, 2, 1, 2, 2, 2]])
    result = evalica.alpha_confidence_interval(codes, solver=solver)

    # For two raters, the scale of Hughes (2022) is twice Fisher's z, atanh(alpha), with the slope 1 / (1 - alpha^2).
    margin = 2.570581835636314 * result.stderr / (1 - result.alpha**2)
    assert np.arctanh(result.low) == pytest.approx(np.arctanh(result.alpha) - margin)
    assert np.arctanh(result.high) == pytest.approx(np.arctanh(result.alpha) + margin)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
@settings(max_examples=25, deadline=None)
@given(ratings=clustered_ratings())
def test_alpha_confidence_interval_is_the_limit_of_the_jackknife(
    ratings: tuple[pd.DataFrame, list[int]],
    distance: DistanceName,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    codes, clusters = ratings
    times, n_units = 200, codes.shape[1]
    copies = codes.take(np.tile(np.arange(n_units), times), axis=1).set_axis(range(times * n_units), axis=1)
    copied = np.concatenate([np.array(clusters) + 4 * copy for copy in range(times)])
    assume(_has_interval(copies, copied, distance))
    result = evalica.alpha_confidence_interval(copies, distance, clusters=copied, solver=solver)

    present = np.unique(np.array(clusters)[codes.notna().sum(axis=0).to_numpy() > 1])
    rest = [copies.drop(columns=copies.columns[copied == cluster]) for cluster in present]
    left_out = np.array([evalica.alpha(data, distance, solver=solver).alpha for data in rest])
    n_clusters = times * len(present)
    jackknife = np.sqrt((n_clusters - 1) * np.mean((left_out - np.mean(left_out)) ** 2))

    assert result.stderr == pytest.approx(jackknife, rel=0.02, abs=1e-4)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
@given(ratings=clustered_ratings(), data=st.data())
def test_alpha_confidence_interval_properties(
    ratings: tuple[pd.DataFrame, list[int]],
    data: st.DataObject,
    distance: DistanceName,
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    codes, clusters = ratings
    assume(_has_interval(codes, clusters, distance))
    result = evalica.alpha_confidence_interval(codes, distance, clusters=clusters, solver=solver)

    point = evalica.alpha(codes, distance, solver=solver)
    assert (result.alpha, result.observed, result.expected) == (point.alpha, point.observed, point.expected)
    assert result.stderr > 0
    assert -1 <= result.low < result.alpha < result.high <= 1

    wider = evalica.alpha_confidence_interval(codes, distance, clusters=clusters, confidence_level=0.99, solver=solver)
    assert wider.low <= result.low
    assert result.high <= wider.high

    units = data.draw(st.permutations(range(codes.shape[1])))
    raters = data.draw(st.permutations(range(codes.shape[0])))
    names = data.draw(st.permutations(["a", "b", "c", "d"]))
    shuffled = evalica.alpha_confidence_interval(
        codes.iloc[raters, units],
        distance,
        clusters=[names[clusters[unit]] for unit in units],
        solver=solver,
    )
    np.testing.assert_allclose(
        [shuffled.stderr, shuffled.low, shuffled.high],
        [result.stderr, result.low, result.high],
        atol=1e-9,
    )


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
@pytest.mark.parametrize(
    "distance",
    ["nominal", "ordinal", "interval", "ratio", lambda left, right: max(left - right, 0) ** 0.5],
)
@given(ratings=clustered_ratings(), confidence_level=st.floats(0.01, 0.999), clustered=st.booleans())
def test_alpha_confidence_interval_solvers_match(
    ratings: tuple[pd.DataFrame, list[int]],
    confidence_level: float,
    distance: DistanceName | Callable[[float, float], float],
    clustered: bool,  # noqa: FBT001
) -> None:
    codes, clusters = ratings
    interval = partial(
        evalica.alpha_confidence_interval,
        codes,
        distance,
        clusters=clusters if clustered else None,
        confidence_level=confidence_level,
    )

    try:
        naive = interval(solver="naive")
    except ValueError as error:
        with pytest.raises(type(error), match=re.escape(str(error))):
            interval(solver="pyo3")

        return

    pyo3 = interval(solver="pyo3")
    np.testing.assert_allclose([pyo3.alpha, pyo3.stderr], [naive.alpha, naive.stderr], rtol=1e-9, atol=1e-9)
    # SciPy before 1.17 computes `stdtrit` with a relative error of up to 1e-8.
    np.testing.assert_allclose([pyo3.low, pyo3.high], [naive.low, naive.high], rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(ratings=clustered_ratings())
def test_alpha_confidence_interval_own_clusters_change_nothing(
    ratings: tuple[pd.DataFrame, list[int]],
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    codes, _ = ratings
    assume(_has_interval(codes, range(codes.shape[1])))

    result = evalica.alpha_confidence_interval(codes, solver=solver)
    assert evalica.alpha_confidence_interval(codes, solver=solver, clusters=range(codes.shape[1])) == result


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize(
    "function", [evalica.alpha_confidence_interval, partial(evalica.alpha_bootstrap, n_resamples=20)]
)
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval", "ratio"])
@given(codes=coded_ratings(), agree=st.booleans())
def test_alpha_warns_about_intervals_without_width(
    codes: pd.DataFrame,
    agree: bool,  # noqa: FBT001
    distance: DistanceName,
    function: Callable[..., AlphaConfidenceIntervalResult | AlphaBootstrapResult],
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    if agree:
        row = codes.iloc[0].fillna(0)
        assume((row != row[0]).any())
        data = pd.DataFrame([row, row, row])
    else:
        data = pd.DataFrame([[0, 3], [3, 0]] * codes.shape[0])

    reason = "the raters never disagree" if agree else "every unit changes alpha equally"

    with pytest.warns(evalica.ZeroWidthWarning, match=f"does not mean that alpha is certain: {reason}"):
        result = function(data, distance, solver=solver)

    point = evalica.alpha(data, distance, solver=solver).alpha
    np.testing.assert_allclose([result.alpha, result.low, result.high], point, rtol=1e-12)
    assert result.stderr == pytest.approx(0, abs=1e-12)
    assert not agree or (result.low, result.high) == (1.0, 1.0)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
def test_alpha_confidence_interval_warns_about_few_units(codings: pd.DataFrame, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    n_units = codings.shape[1]

    with pytest.warns(evalica.SmallSampleWarning, match=r"only \d+ units with two or more ratings"):
        evalica.alpha_confidence_interval(codings, solver=solver)

    with pytest.warns(evalica.SmallSampleWarning, match=r"only [234] (effective )?clusters"):
        evalica.alpha_confidence_interval(codings, solver=solver, clusters=np.arange(n_units) % 4)


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@pytest.mark.parametrize("function", [evalica.alpha_confidence_interval, evalica.alpha_bootstrap])
def test_alpha_counts_effective_clusters(
    function: Callable[..., AlphaConfidenceIntervalResult | AlphaBootstrapResult],
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    # The units of a cluster are copies, so a cluster adds a variance proportional to its squared size.
    sizes = np.array([4] * 10 + [1] * 40)
    clusters = np.repeat(np.arange(50), sizes)
    ratings = pd.DataFrame([clusters % 2, np.where(clusters < 5, 1 - clusters % 2, clusters % 2)])
    effective = int((sizes**2).sum() ** 2 / (sizes**4).sum())

    with pytest.warns(evalica.SmallSampleWarning, match=f"only {effective} effective clusters; with fewer than 30"):
        function(ratings, clusters=clusters, solver=solver)

    with warnings.catch_warnings():
        warnings.simplefilter("error", evalica.SmallSampleWarning)
        function(ratings, solver=solver)


@pytest.mark.parametrize("solver", ["pyo3", "naive"])
@pytest.mark.parametrize("function", [evalica.alpha_confidence_interval, evalica.alpha_bootstrap])
def test_alpha_warns_of_few_disagreements(
    function: Callable[..., AlphaConfidenceIntervalResult | AlphaBootstrapResult],
    solver: SolverName,
) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    first = np.tile([0, 1], 50)

    def messages(disagreeing: int, clusters: npt.NDArray[np.int64] | None = None) -> list[str]:
        second = np.where(np.arange(100) < disagreeing, 1 - first, first)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            function(pd.DataFrame([first, second]), clusters=clusters, solver=solver)

        return [str(item.message) for item in caught if issubclass(item.category, evalica.FewDisagreementsWarning)]

    assert messages(9) == [
        "the raters disagree in only 9 units; with fewer than 10, the result can look more certain than it is",
    ]
    assert not messages(10)
    assert not messages(20, np.arange(100) // 2)
    assert messages(18, np.arange(100) // 2) == [
        "the raters disagree in only 9 clusters; with fewer than 10, the result can look more certain than it is",
    ]
