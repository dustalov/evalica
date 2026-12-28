"""The test of whether a judge can replace the human annotators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import stdtr

from ._agreement import FEW_DISAGREEMENTS
from ._errors import FewDisagreementsWarning, InsufficientDataError
from ._inputs import check_unique, warn
from ._solver import SOLVER, _brzo, _check_solver

if TYPE_CHECKING:
    from ._solver import SolverName

LABEL_LIMIT = 1e150
"""The largest absolute value of a label whose squared differences cannot overflow when summed."""

MIN_ITEMS = 30
"""The items that an annotator needs to be tested, by default."""


@dataclass(frozen=True)
class JudgeCheck:
    """
    The result of the alternative annotator test.

    Attributes:
        passed: Whether the judge can replace the humans: the winning rate is at least 0.5.
            Its error rate can be above q with many annotators.
        winning_rate: The share of the tested annotators that the judge can replace.
        advantage: How often the judge agrees with the other humans at least as well as an annotator, averaged.
        annotators: One row per tested annotator: items, judge_advantage, human_advantage, p_value, replaced.
        skipped: The annotators with fewer than `min_items` items; they are not tested.
        epsilon: The allowed advantage of the humans.
        q: The false discovery rate.
        solver: The solver used.

    """

    passed: bool
    winning_rate: float
    advantage: float
    annotators: pd.DataFrame
    skipped: tuple[object, ...]
    epsilon: float
    q: float
    solver: SolverName


def judge_check(
    judge: pd.Series,
    humans: pd.DataFrame,
    *,
    scoring: Literal["accuracy", "neg_rmse"] = "accuracy",
    epsilon: float = 0.2,
    q: float = 0.05,
    min_items: int = MIN_ITEMS,
    solver: SolverName = SOLVER,
) -> JudgeCheck:
    """
    Check whether the judge can replace the human annotators.

    This is the alternative annotator test of Calderon et al. (ACL 2025). Each annotator is left out in turn.
    On every item, the judge and the left-out annotator are scored by how well they match the remaining humans.
    The judge replaces that annotator when it matches at least as often, up to `epsilon`, by a one-sided t-test.
    When the two rarely differ, the difference hardly varies, or not at all, and the t-test takes that as certainty:
    with 30 items, it can accept a judge that is worse by just `epsilon=0.1` in 18% of the cases at the 5% level.
    So a warning says when the judge replaces an annotator, but one of the two does better on fewer than 10 items.
    The p-values are corrected by Benjamini-Yekutieli at the rate `q`, the largest expected share of the wrong
    replacements among all. The judge passes when it replaces at least half of the annotators. When it can truly
    replace some, but fewer than half, the probability of passing can be above `q`.

    Only items with a judge label and at least two human labels count. The authors recommend 50-100 such items;
    use `epsilon=0.2` for expert annotators and 0.1 for crowd workers.

    Quote:
        Calderon, N., Reichart, R., Dror, R.: The Alternative Annotator Test for LLM-as-a-Judge: How to Statistically
        Justify Replacing Human Annotators with LLMs. In: Proceedings of the 63rd Annual Meeting of the Association
        for Computational Linguistics, pp. 16051--16081 (2025). <https://doi.org/10.18653/v1/2025.acl-long.782>

    Args:
        judge: The judge labels by item.
        humans: The human labels by annotator (rows) and item (columns), as in `alpha`; missing labels are NaN.
        scoring: How a label is compared with the remaining humans: the share of equal labels (accuracy) or
            the negative root mean squared difference (neg_rmse, for numbers).
        epsilon: The allowed advantage of the humans, between 0 and 1.
        q: The false discovery rate, between 0 and 1.
        min_items: Annotators with fewer items are skipped.
        solver: The solver.

    Returns:
        The test result.

    """
    _check_solver(solver)
    _check_arguments(judge, humans, scoring=scoring, epsilon=epsilon, q=q, min_items=min_items)

    labels = humans[humans.columns.intersection(judge.index[judge.notna()], sort=False)]
    labels = labels.loc[:, labels.notna().sum(axis=0) >= 2]  # noqa: PLR2004
    machine = judge[labels.columns]

    if scoring == "accuracy":
        coded, _ = pd.factorize(
            pd.concat([pd.Series(labels.to_numpy(dtype=object).ravel()), machine.astype(object)]),
        )
        values = coded[: labels.size].reshape(labels.shape).astype(np.float64)
        values[values < 0] = np.nan
        predicted = coded[labels.size :].astype(np.float64)
    else:
        values = labels.to_numpy(dtype=np.float64)
        predicted = machine.to_numpy(dtype=np.float64)

    test = _brzo.judge_check if solver == "pyo3" else _judge_check
    (items, judge_advantage, human_advantage, p_values), replaced, skipped = test(
        predicted,
        values,
        scoring,
        epsilon,
        q,
        min_items,
    )
    table = pd.DataFrame(
        {
            "items": np.asarray(items, dtype=np.int64),
            "judge_advantage": judge_advantage,
            "human_advantage": human_advantage,
            "p_value": p_values,
            "replaced": replaced,
        },
        index=labels.index.delete(skipped).rename("annotator"),
    )
    warn(few_disagreements(table))
    winning_rate = float(table["replaced"].mean())

    return JudgeCheck(
        passed=winning_rate >= 0.5,  # noqa: PLR2004
        winning_rate=winning_rate,
        advantage=float(table["judge_advantage"].mean()),
        annotators=table,
        skipped=tuple(labels.index[skipped]),
        epsilon=epsilon,
        q=q,
        solver=solver,
    )


def few_disagreements(annotators: pd.DataFrame) -> FewDisagreementsWarning | None:
    """Return a warning when the judge replaces an annotator, but too few items tell the two apart."""
    replaced = annotators[annotators["replaced"]]
    disagreements = replaced["items"] * (2 - replaced["judge_advantage"] - replaced["human_advantage"])
    count = int(disagreements.min().round()) if len(replaced) else FEW_DISAGREEMENTS
    return FewDisagreementsWarning(count, FEW_DISAGREEMENTS, "items") if count < FEW_DISAGREEMENTS else None


def _check_arguments(
    judge: pd.Series,
    humans: pd.DataFrame,
    *,
    scoring: str,
    epsilon: float,
    q: float,
    min_items: int,
) -> None:
    if not isinstance(judge, pd.Series) or not isinstance(humans, pd.DataFrame):
        msg = "judge must be a pandas Series by item and humans a DataFrame with one row per annotator"
        raise TypeError(msg)

    if scoring not in ("accuracy", "neg_rmse"):
        msg = "scoring must be 'accuracy' or 'neg_rmse'"
        raise ValueError(msg)

    if not 0 <= epsilon < 1:
        msg = "epsilon must be at least 0 and below 1"
        raise ValueError(msg)

    if not 0 < q < 1:
        msg = "q must be between 0 and 1"
        raise ValueError(msg)

    if not isinstance(min_items, (int, np.integer)) or min_items < 2:  # noqa: PLR2004
        msg = "min_items must be an integer of at least 2"
        raise ValueError(msg)

    check_unique(judge.index, "judge")
    check_unique(humans.columns, "the columns of humans")


def _judge_check(
    judge: npt.NDArray[np.float64],
    humans: npt.NDArray[np.float64],
    scoring: str,
    epsilon: float,
    q: float,
    min_items: int,
) -> tuple[tuple[npt.NDArray[Any], ...], npt.NDArray[np.bool_], npt.NDArray[np.intp]]:
    """
    Test the judge against every annotator with enough items, as the Rust core does.

    Args:
        judge: The judge labels by item, coded as numbers.
        humans: The human labels by annotator and item, two or more per item; missing labels are NaN.
        scoring: How a label is compared with the remaining humans.
        epsilon: The allowed advantage of the humans.
        q: The false discovery rate.
        min_items: Annotators with fewer items are skipped.

    Returns:
        The items, the advantages of the judge and the human and the p-value of every tested annotator,
        whether the judge replaces them, and the positions of the skipped annotators.

    """
    if scoring == "neg_rmse" and (np.abs(judge) > LABEL_LIMIT).any() | (np.abs(humans) > LABEL_LIMIT).any():
        msg = "neg_rmse needs labels between -1e150 and 1e150"
        raise ValueError(msg)

    present = ~np.isnan(humans)
    counts = present.sum(axis=1)
    rows = []

    for position in np.flatnonzero(counts >= min_items):
        rated = present[position]
        others = np.delete(humans[:, rated], position, axis=0)
        human = _score(humans[position, rated], others, scoring)
        machine = _score(judge[rated], others, scoring)
        judge_wins = (machine >= human).astype(np.float64)
        human_wins = (human >= machine).astype(np.float64)
        rows.append((judge_wins.mean(), human_wins.mean(), _p_value(human_wins - judge_wins, epsilon)))

    if not rows:
        msg = (
            f"no annotator has {min_items} items with a judge label and another human label; "
            "give humans one row per annotator, or lower min_items"
        )
        raise InsufficientDataError(msg)

    judge_advantage, human_advantage, p_values = np.array(rows).T
    replaced = _benjamini_yekutieli(p_values) <= q

    return (
        (counts[counts >= min_items], judge_advantage, human_advantage, p_values),
        replaced,
        np.flatnonzero(counts < min_items),
    )


def _score(label: npt.NDArray[np.float64], others: npt.NDArray[np.float64], scoring: str) -> npt.NDArray[np.float64]:
    present = ~np.isnan(others)
    count = present.sum(axis=0)

    if scoring == "accuracy":
        return np.asarray((present & (others == label)).sum(axis=0) / count)

    squared = np.where(present, (others - label) ** 2, 0.0)
    return np.asarray(-np.sqrt(squared.sum(axis=0) / count))


def _p_value(differences: npt.NDArray[np.float64], epsilon: float) -> float:
    """One-sided paired t-test that the mean difference is below epsilon."""
    # Calderon et al. (2025), Section 3: a paired t-test, whose statistic is infinite when the differences do not vary.
    n = len(differences)
    total = differences.sum()
    mean = total / n
    variance = ((differences**2).sum() - total * mean) / (n - 1)

    if variance <= 0:
        return float(mean >= epsilon)

    return float(stdtr(n - 1, (mean - epsilon) / np.sqrt(variance / n)))


def _benjamini_yekutieli(p_values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Adjust the p-values for the false discovery rate under any dependence, as scipy.stats does."""
    order = np.argsort(p_values)
    ranks = np.arange(1, len(p_values) + 1)

    # Benjamini and Yekutieli (2001), Theorem 1.3: the step-up procedure at the rate q / (1 + 1/2 + ... + 1/m).
    scaled: npt.NDArray[np.float64] = p_values[order] * len(p_values) / ranks * np.sum(1 / ranks)
    adjusted = np.empty_like(scaled)
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)

    return adjusted
