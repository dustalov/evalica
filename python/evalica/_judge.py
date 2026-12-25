"""The test of whether a judge can replace the human annotators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import stdtr

from ._errors import InsufficientDataError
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
    Unlike the paper, the t-test counts one more item that the judge wins and one that the annotator wins,
    as Bonett and Price (2012) do for paired proportions. When the annotator rarely wins, the difference hardly
    varies, or not at all, and the plain t-test takes that as certainty: with 30 items, it can accept a judge
    that is worse by just `epsilon=0.1` in 18% of the cases at the 5% level, and the corrected one in 4%.
    The p-values are corrected by Benjamini-Yekutieli at the rate `q`, the largest expected share of the wrong
    replacements among all. The judge passes when it replaces at least half of the annotators. When it can truly
    replace some, but fewer than half, the probability of passing can be above `q`.

    Only items with a judge label and at least two human labels count. The authors recommend 50-100 such items;
    use `epsilon=0.2` for expert annotators and 0.1 for crowd workers.

    Quote:
        Calderon, N., Reichart, R., Dror, R.: The Alternative Annotator Test for LLM-as-a-Judge: How to Statistically
        Justify Replacing Human Annotators with LLMs. In: Proceedings of the 63rd Annual Meeting of the Association
        for Computational Linguistics, pp. 16051--16081 (2025). <https://doi.org/10.18653/v1/2025.acl-long.782>

        Bonett, D.G., Price, R.M.: Adjusted Wald Confidence Interval for a Difference of Binomial Proportions Based on
        Paired Data. Journal of Educational and Behavioral Statistics 37(4), 479--488 (2012).
        <https://doi.org/10.3102/1076998611411915>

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

    if not humans.columns.is_unique or not judge.index.is_unique:
        msg = "the items must be unique"
        raise ValueError(msg)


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
        msg = f"no annotator has {min_items} items with a judge label and another human label; lower min_items"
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
    """One-sided t-test that the mean difference is below epsilon, after one more win for each side."""
    # Bonett and Price (2012), doi:10.3102/1076998611411915: add one item to each kind of disagreement of two paired
    # proportions, as Agresti and Caffo (2000) do for independent ones.
    adjusted = np.append(differences, [1.0, -1.0])
    statistic = (adjusted.mean() - epsilon) / (adjusted.std(ddof=1) / np.sqrt(len(adjusted)))

    return float(stdtr(len(differences) - 1, statistic))


def _benjamini_yekutieli(p_values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Adjust the p-values for the false discovery rate under any dependence, as scipy.stats does."""
    order = np.argsort(p_values)
    ranks = np.arange(1, len(p_values) + 1)

    # Benjamini and Yekutieli (2001), Theorem 1.3: the step-up procedure at the rate q / (1 + 1/2 + ... + 1/m).
    scaled: npt.NDArray[np.float64] = p_values[order] * len(p_values) / ranks * np.sum(1 / ranks)
    adjusted = np.empty_like(scaled)
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)

    return adjusted
