from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import false_discovery_control
from scipy.stats import t as student

import evalica
from evalica._judge import _benjamini_yekutieli
from evalica._solver import _available_solvers

if TYPE_CHECKING:
    from evalica import SolverName


@given(p_values=st.lists(st.floats(0, 1), min_size=1, max_size=20))
def test_benjamini_yekutieli_is_the_one_of_scipy(p_values: list[float]) -> None:
    expected = false_discovery_control(p_values, method="by")

    np.testing.assert_allclose(_benjamini_yekutieli(np.array(p_values)), expected, rtol=1e-12)


def test_string_labels_and_skipped() -> None:
    rng = np.random.default_rng(0)
    truth = rng.choice(["yes", "no", "maybe"], 60)
    humans = pd.DataFrame([truth, truth, truth], index=["a", "b", "c"], dtype=object)
    humans.iloc[2, 10:] = np.nan
    result = evalica.judge_check(pd.Series(truth), humans)

    assert result.passed
    assert result.winning_rate == 1
    assert result.skipped == ("c",)
    assert list(result.annotators.index) == ["a", "b"]


def test_bad_judge_fails() -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 80)
    humans = pd.DataFrame([truth, truth, truth])
    result = evalica.judge_check(pd.Series(1 - truth), humans)

    assert not result.passed
    assert result.advantage == 0


@pytest.mark.parametrize("solver", _available_solvers())
@pytest.mark.parametrize(("epsilon", "passed"), [(0.0, False), (0.1, True)])
def test_a_judge_without_mistakes_warns(epsilon: float, solver: SolverName, *, passed: bool) -> None:
    truth = np.arange(30) % 2
    humans = pd.DataFrame([truth, truth, truth])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = evalica.judge_check(pd.Series(truth), humans, epsilon=epsilon, solver=solver)

    assert (result.annotators["p_value"] == (0.0 if passed else 1.0)).all()
    assert result.passed == passed
    assert [str(warning.message) for warning in caught] == [
        "the raters disagree in only 0 items; with fewer than 10, the result can look more certain than it is",
    ] * passed


@pytest.mark.parametrize("mistakes", [9, 10])
def test_enough_disagreements_do_not_warn(mistakes: int) -> None:
    truth = np.zeros(300)
    judge = np.where(np.arange(300) < mistakes, 1.0, truth)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert evalica.judge_check(pd.Series(judge), pd.DataFrame([truth, truth, truth])).passed

    assert [warning.category for warning in caught] == [evalica.FewDisagreementsWarning] * (mistakes < 10)


def test_errors() -> None:
    humans = pd.DataFrame([[1, 2], [1, 2]])
    judge = pd.Series([1, 2])

    with pytest.raises(TypeError, match="Series"):
        evalica.judge_check([1, 2], humans)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="min_items"):
        evalica.judge_check(judge, humans, min_items=2.5)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="the items must be unique"):
        evalica.judge_check(judge, pd.DataFrame([[1, 2], [1, 2]], columns=["x", "x"]))


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="the Rust extension is not available")
@given(
    labels=st.integers(2, 12).flatmap(
        lambda n: st.lists(
            st.lists(st.sampled_from([np.nan, 0.0, 1.0, 2.5, -1e150]), min_size=n, max_size=n),
            min_size=2,
            max_size=6,
        ),
    ),
    scoring=st.sampled_from(["accuracy", "neg_rmse"]),
    epsilon=st.floats(0, 0.9),
    q=st.floats(0.01, 0.99),
    min_items=st.integers(2, 4),
)
def test_solvers_agree(
    labels: list[list[float]],
    scoring: Literal["accuracy", "neg_rmse"],
    epsilon: float,
    q: float,
    min_items: int,
) -> None:
    def outcome(solver: SolverName) -> evalica.JudgeCheck | str:
        try:
            return evalica.judge_check(
                pd.Series(labels[0]),
                pd.DataFrame(labels[1:]),
                scoring=scoring,
                epsilon=epsilon,
                q=q,
                min_items=min_items,
                solver=solver,
            )
        except evalica.InsufficientDataError as error:
            return str(error)

    naive, core = outcome("naive"), outcome("pyo3")

    if isinstance(naive, str) or isinstance(core, str):
        assert naive == core
        return

    pd.testing.assert_frame_equal(naive.annotators, core.annotators, rtol=1e-9)
    assert (naive.solver, core.solver) == ("naive", "pyo3")
    assert naive.skipped == core.skipped
    assert naive.passed == core.passed
    assert naive.winning_rate == core.winning_rate
    assert naive.advantage == pytest.approx(core.advantage)


def test_neg_rmse_by_hand() -> None:
    humans = pd.DataFrame([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], index=["a", "b", "c"], dtype=float)
    result = evalica.judge_check(pd.Series([0, 0, 1, 0, 0], dtype=float), humans, scoring="neg_rmse", min_items=5)

    # Calderon et al. (2025), by hand: the differences are [-1, 0, 1, 0, 0] for a and [0, 0, 1, 0, 0] for b and c.
    a = float(student.cdf((0 - 0.2) / np.sqrt(2 / 4 / 5), 4))
    b = float(student.cdf((1 / 5 - 0.2) / np.sqrt((1 - 1 / 5) / 4 / 5), 4))
    assert result.annotators["p_value"].tolist() == pytest.approx([a, b, b])
    assert result.annotators["judge_advantage"].tolist() == pytest.approx([0.8, 0.8, 0.8])
    assert result.annotators["human_advantage"].tolist() == pytest.approx([0.8, 1.0, 1.0])
    assert not result.annotators["replaced"].any()
    assert result.advantage == pytest.approx(0.8)
    assert not result.passed
