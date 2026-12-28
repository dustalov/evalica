from __future__ import annotations

import warnings
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings

import evalica
from evalica import Winner, lint
from evalica._clusters import count_linking_clusters
from evalica._solver import _brzo

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from evalica import DistanceName, SolverName
    from evalica.lint import Finding

MAX_ELEMENTS = 5
"""The largest number of elements in a test."""


class Votes(NamedTuple):
    xs: list[int]
    ys: list[int]
    winners: list[Winner]
    weights: list[float] | None
    clusters: list[int] | None


@st.composite
def votes(draw: st.DrawFn) -> Votes:
    n = draw(st.integers(0, 60))
    elements = st.lists(st.integers(0, draw(st.integers(0, MAX_ELEMENTS - 1))), min_size=n, max_size=n)
    # The weights are far enough apart for weak links, but their sums do not overflow.
    weights = st.lists(st.sampled_from([0.0, 1e-9, 1e-4, 1.0, 3.0]), min_size=n, max_size=n)
    clusters = st.lists(st.integers(0, 40), min_size=n, max_size=n)
    return Votes(
        draw(elements),
        draw(elements),
        draw(st.lists(st.sampled_from(list(Winner)), min_size=n, max_size=n)),
        draw(st.none() | weights),
        draw(st.none() | clusters),
    )


@st.composite
def score_tables(draw: st.DrawFn) -> pd.DataFrame:
    rows = [
        (model, item, draw(st.sampled_from([0.0, 1.0])))
        for model in range(draw(st.integers(1, 3)))
        for item in range(draw(st.integers(1, 8)))
        if draw(st.integers(0, 9))
    ]
    table = pd.DataFrame(rows or [(0, 0, 0.0)], columns=["model", "item", "score"])
    return table.assign(cluster=table["item"] % 3) if draw(st.booleans()) else table


@st.composite
def rating_tables(draw: st.DrawFn) -> tuple[npt.NDArray[np.float64], list[int] | None]:
    n_units = draw(st.integers(1, 35))
    rating = st.sampled_from([0.0, 0.0, 0.0, 1.0, 2.0, np.nan])
    row = st.lists(rating, min_size=n_units, max_size=n_units)
    clusters = st.lists(st.integers(0, 40), min_size=n_units, max_size=n_units)
    return np.array(draw(st.lists(row, min_size=2, max_size=3))), draw(st.none() | clusters)


def _reported(function: Callable[[], object]) -> list[tuple[str, str]]:
    """Return the class and the message of the error, or of the warnings about the data, that the function gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        try:
            function()
        except ValueError as error:
            return [(type(error).__name__, str(error))]

    problems = [warning.message for warning in caught if issubclass(warning.category, evalica.AssumptionWarning)]
    return sorted((type(problem).__name__, str(problem)) for problem in problems)


def _promised(findings: tuple[Finding, ...], *names: str) -> list[tuple[str, str]]:
    """Return what the findings say that these functions report: the first error, or all the warnings."""
    problems = [finding.problem for name in names for finding in findings if name in finding.affects]
    errors = [problem for problem in problems if isinstance(problem, ValueError)]
    return sorted((type(problem).__name__, str(problem)) for problem in (errors[:1] or problems))


def _without(problems: list[tuple[str, str]], name: str) -> list[tuple[str, str]]:
    return [problem for problem in problems if problem[0] != name]


def _reason(problem: tuple[str, str]) -> tuple[str, str]:
    """Leave out the hint, which depends on the method."""
    name, message = problem
    return (name, message.rsplit("; ", 1)[0]) if name == "SeparationError" else problem


@given(votes())
@settings(deadline=None)
def test_comparisons_find_what_the_methods_report(data: Votes) -> None:
    findings = lint.comparisons(data.xs, data.ys, data.winners, weights=data.weights, clusters=data.clusters)

    for name in lint.RANKINGS:
        reported = _reported(partial(getattr(evalica, name), data.xs, data.ys, data.winners, weights=data.weights))
        assert list(map(_reason, reported)) == list(map(_reason, _promised(findings, name)))


@given(votes(), st.sampled_from(lint.RANKINGS), st.sampled_from(["bootstrap", "covariance"]))
@example(Votes([0, 1, 2, 3, 4], [1, 2, 3, 4, 0], [Winner.X] * 5, None, None), "bradley_terry", "bootstrap")
@settings(deadline=None)
def test_comparisons_find_what_the_intervals_report(data: Votes, name: str, function: str) -> None:
    if function == "covariance" and name in {"average_win_rate", "elo"}:
        return

    findings = lint.comparisons(data.xs, data.ys, data.winners, weights=data.weights, clusters=data.clusters)
    options: dict[str, Any] = {"n_resamples": 10, "random_state": 0} if function == "bootstrap" else {}
    reported = _reported(
        partial(
            getattr(evalica, function),
            getattr(evalica, name),
            data.xs,
            data.ys,
            data.winners,
            weights=data.weights,
            clusters=data.clusters,
            **options,
        )
    )
    promised = _promised(findings, name, function, f"{function}({name})")

    if promised and issubclass(getattr(evalica, promised[0][0]), ValueError):
        # Which of the two errors comes first depends on the function.
        assert reported[0][0] in {type(finding.problem).__name__ for finding in findings}
    elif not reported or issubclass(getattr(evalica, reported[0][0], ValueError), Warning):
        # Only a fit shows that every comparison changes a score equally.
        assert _without(reported, "ZeroWidthWarning") == promised
    else:
        # Only a fit shows that the scores do not fit in floating-point numbers, or in fewer than two resamples.
        assert reported[0][0] in {"ScoreRangeError", "InsufficientDataError"}


@given(score_tables())
@settings(deadline=None)
def test_scores_find_what_a_leaderboard_reports(table: pd.DataFrame) -> None:
    assert _reported(partial(evalica.leaderboard, table)) == _promised(lint.scores(table), "leaderboard")


@pytest.mark.parametrize("function", lint.INTERVALS)
@pytest.mark.parametrize("distance", ["nominal", "ordinal", "interval"])
@given(rating_tables())
@example((np.array([[0.0, 1.0], [1.0, 0.0]]), None))
@settings(deadline=None)
def test_ratings_find_what_the_intervals_report(
    distance: DistanceName,
    function: str,
    data: tuple[npt.NDArray[np.float64], list[int] | None],
) -> None:
    table, clusters = data
    findings = lint.ratings(table, distance, clusters=clusters)
    options = {"n_resamples": 50, "random_state": 0} if function == "alpha_bootstrap" else {}
    reported = _reported(partial(getattr(evalica, function), table, distance, clusters=clusters, **options))
    promised = _promised(findings, function)

    if promised[:1] and promised[0][0] == "InsufficientDataError":
        assert [name for name, _ in reported] == ["InsufficientDataError"]
    elif ("ZeroWidthWarning" in dict(reported)) and "ZeroWidthWarning" not in dict(promised):
        # Only the influence of the units shows that they are equal.
        assert "equally" in dict(reported)["ZeroWidthWarning"]
        assert _without(reported, "ZeroWidthWarning") == promised
    else:
        assert reported == promised


def test_findings_have_details() -> None:
    findings = lint.comparisons(["a", "b", "c", "c"], ["b", "c", "c", "b"], [Winner.X, Winner.X, Winner.X, Winner.X])
    separation, itself, uneven, few, one_sided = findings

    assert isinstance(separation.problem, evalica.SeparationError)
    assert [group.tolist() for group in separation.problem.groups] == [["a"], ["b", "c"]]
    assert separation.affects == ("bradley_terry", "eigen", "newman")
    assert str(itself) == (
        "SelfComparisonWarning: 1 of 4 comparisons are of an element with itself and are left out "
        "(affects average_win_rate, bradley_terry, counting, eigen, elo, newman, pagerank)"
    )
    assert isinstance(uneven.problem, evalica.UnevenComparisonsWarning)
    assert (uneven.problem.most, uneven.problem.elements) == ("b", ["a"])
    assert uneven.affects == ("counting", "eigen", "pagerank")
    assert isinstance(few.problem, evalica.SmallSampleWarning)
    assert few.problem.elements == ["a", "b", "c"]
    assert isinstance(one_sided.problem, evalica.OneSidedPairsWarning)
    assert one_sided.problem.pairs == [("a", "b")]


def test_few_users_who_link_groups_are_found() -> None:
    triads = [(x, y) for x, y in [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "d")] * 40]
    xs, ys = zip(*triads, *[("c", "d")] * 4, strict=True)
    winners = ([Winner.X] * 6 + [Winner.Y] * 6) * 20 + [Winner.X, Winner.Y] * 2
    (few,) = lint.comparisons(xs, ys, winners, clusters=[*range(240), *[240, 241] * 2])

    assert isinstance(few.problem, evalica.SmallSampleWarning)
    assert (few.problem.count, few.problem.elements) == (2, ["a", "b", "c", "d", "e", "f"])
    assert str(few) == (
        "SmallSampleWarning: only 2 effective clusters behind some differences for ['a', 'b', 'c', 'd', 'e', 'f']; "
        "with fewer than 30, the intervals can be too narrow (affects bootstrap(bradley_terry), bootstrap(newman), "
        "covariance(bradley_terry), covariance(newman))"
    )


@pytest.mark.parametrize("solver", ["naive", "pyo3"])
@given(data=votes())
def test_linking_clusters_are_those_of_the_differences(data: Votes, solver: SolverName) -> None:
    if solver == "pyo3" and not evalica.PYO3_AVAILABLE:
        pytest.skip("Rust extension is not available")

    xs, ys = np.array(data.xs, dtype=np.intp), np.array(data.ys, dtype=np.intp)
    used = xs != ys
    clusters = np.arange(len(xs)) if data.clusters is None else np.array(data.clusters, dtype=np.intp)
    xs, ys, clusters = xs[used], ys[used], clusters[used]
    design = np.eye(MAX_ELEMENTS)[xs] - np.eye(MAX_ELEMENTS)[ys]
    inverse = np.linalg.pinv(design.T @ design)
    reached = np.linalg.matrix_power(np.eye(MAX_ELEMENTS) + abs(design.T @ design), MAX_ELEMENTS) > 0

    if solver == "pyo3":
        left, right, groups = (values.astype(np.uintp) for values in (xs, ys, clusters))
        effective = _brzo.linking_clusters(left, right, groups, MAX_ELEMENTS, 30)
    else:
        effective = count_linking_clusters(xs, ys, clusters, reached, 30)

    for i, j in np.ndindex(effective.shape):
        # Carter, Schnepel, and Steigerwald (2017), doi:10.1162/REST_a_00639, for the difference of two scores.
        effects = design @ (inverse[i] - inverse[j])
        added = np.array([np.sum(effects[clusters == cluster] ** 2) for cluster in np.unique(clusters)])
        expected = np.sum(added) ** 2 / np.sum(added**2) if i != j and reached[i, j] else np.inf

        if np.isinf(effective[i, j]):
            assert expected >= 30 - 1e-6
        else:
            assert effective[i, j] == pytest.approx(expected)


def test_good_data_have_no_findings() -> None:
    xs, ys, winners = ["a", "b"] * 40, ["b", "a"] * 40, [Winner.X, Winner.X, Winner.Y] * 26 + [Winner.X] * 2
    table = pd.DataFrame({"model": ["a", "b"] * 400, "item": np.arange(800) // 2, "score": np.arange(800) % 3})

    assert lint.comparisons(xs, ys, winners) == ()
    assert lint.scores(table) == ()
    assert lint.ratings([["yes", "no"] * 20, ["yes", "no", "no", "no"] * 10]) == ()


def test_human_scores_are_checked() -> None:
    table = pd.DataFrame({"model": ["a", "b"] * 400, "item": np.arange(800) // 2, "score": np.arange(800) % 3})
    (few,) = lint.scores(table, human=table[:20])
    (one,) = lint.scores(table, human=table[:2])

    assert isinstance(few.problem, evalica.SmallSampleWarning)
    assert few.problem.unit == "items with human scores"
    assert isinstance(one.problem, evalica.InsufficientDataError)


def test_malformed_input_raises() -> None:
    with pytest.raises(evalica.LengthMismatchError):
        lint.comparisons(["a"], ["b", "a"], [Winner.X])

    with pytest.raises(evalica.WeightError):
        lint.comparisons(["a"], ["b"], [Winner.X], weights=[-1.0])

    with pytest.raises(ValueError, match="columns"):
        lint.scores(pd.DataFrame({"model": ["a"]}))

    with pytest.raises(evalica.LengthMismatchError):
        lint.ratings([["yes", "no"], ["yes", "yes"]], clusters=[1])
