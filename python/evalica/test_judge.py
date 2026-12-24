from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import false_discovery_control
from scipy.stats import t as student

import evalica
from evalica._judge import _benjamini_yekutieli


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


@pytest.mark.parametrize(("n_items", "passed"), [(10, False), (30, True)])
def test_a_judge_without_mistakes_is_not_certain(n_items: int, *, passed: bool) -> None:
    truth = np.arange(n_items) % 2
    humans = pd.DataFrame([truth, truth, truth])
    result = evalica.judge_check(pd.Series(truth), humans, epsilon=0.1, min_items=10)

    # Humans who win 10% of the items win none of 10 in 35% of the cases, and none of 30 in 4%.
    assert (result.annotators["p_value"] > 0.01).all()
    assert result.passed == passed


def test_errors() -> None:
    humans = pd.DataFrame([[1, 2], [1, 2]])
    judge = pd.Series([1, 2])

    with pytest.raises(TypeError, match="Series"):
        evalica.judge_check([1, 2], humans)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="scoring"):
        evalica.judge_check(judge, humans, scoring="f1")  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="epsilon"):
        evalica.judge_check(judge, humans, epsilon=1)

    with pytest.raises(ValueError, match="q must"):
        evalica.judge_check(judge, humans, q=0)

    with pytest.raises(ValueError, match="min_items"):
        evalica.judge_check(judge, humans, min_items=1)

    with pytest.raises(ValueError, match="no annotator"):
        evalica.judge_check(judge, humans)

    with pytest.raises(ValueError, match="min_items"):
        evalica.judge_check(judge, humans, min_items=2.5)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="finite"):
        evalica.judge_check(pd.Series([1, np.inf]), humans, scoring="neg_rmse", min_items=5)

    with pytest.raises(ValueError, match="the items must be unique"):
        evalica.judge_check(judge, pd.DataFrame([[1, 2], [1, 2]], columns=["x", "x"]))


def test_neg_rmse_by_hand() -> None:
    humans = pd.DataFrame([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], index=["a", "b", "c"], dtype=float)
    result = evalica.judge_check(pd.Series([0, 0, 1, 0, 0], dtype=float), humans, scoring="neg_rmse", min_items=5)

    # Calderon et al. (2025), by hand: the differences are [-1, 0, 1, 0, 0] for a and [0, 0, 1, 0, 0] for b and c,
    # and Bonett and Price (2012) add -1 and 1 to each.
    a = float(student.cdf((0 - 0.2) / np.sqrt(4 / 6 / 7), 4))
    b = float(student.cdf((1 / 7 - 0.2) / np.sqrt((3 - 1 / 7) / 6 / 7), 4))
    assert result.annotators["p_value"].tolist() == pytest.approx([a, b, b])
    assert result.annotators["judge_advantage"].tolist() == pytest.approx([0.8, 0.8, 0.8])
    assert result.annotators["human_advantage"].tolist() == pytest.approx([0.8, 1.0, 1.0])
    assert not result.annotators["replaced"].any()
    assert result.advantage == pytest.approx(0.8)
    assert not result.passed
