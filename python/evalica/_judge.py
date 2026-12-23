"""The test of whether a judge can replace the human annotators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import stdtr

MIN_ITEMS = 30
"""The items that an annotator needs to be tested, by default."""


@dataclass(frozen=True)
class JudgeCheck:
    """
    The result of the alternative annotator test.

    Attributes:
        passed: Whether the judge can replace the humans: the winning rate is at least 0.5.
        winning_rate: The share of the tested annotators that the judge can replace.
        advantage: How often the judge agrees with the other humans at least as well as an annotator, averaged.
        annotators: One row per tested annotator: items, judge_advantage, human_advantage, p_value, replaced.
        skipped: The annotators with fewer than `min_items` items; they are not tested.
        epsilon: The allowed advantage of the humans.
        q: The false discovery rate.

    """

    passed: bool
    winning_rate: float
    advantage: float
    annotators: pd.DataFrame
    skipped: tuple[object, ...]
    epsilon: float
    q: float


def judge_check(
    judge: pd.Series,
    humans: pd.DataFrame,
    *,
    scoring: Literal["accuracy", "neg_rmse"] = "accuracy",
    epsilon: float = 0.2,
    q: float = 0.05,
    min_items: int = MIN_ITEMS,
) -> JudgeCheck:
    """
    Check whether the judge can replace the human annotators.

    This is the alternative annotator test of Calderon et al. (ACL 2025). Each annotator is left out in turn.
    On every item, the judge and the left-out annotator are scored by how well they match the remaining humans.
    The judge replaces that annotator when it matches at least as often, up to `epsilon`, by a one-sided t-test.
    The p-values are corrected by Benjamini-Yekutieli at the rate `q`. The judge passes when it replaces at least
    half of the annotators.

    Only items with a judge label and at least two human labels count. The authors recommend 50-100 such items;
    use `epsilon=0.2` for expert annotators and 0.1 for crowd workers.

    Args:
        judge: The judge labels by item.
        humans: The human labels by annotator (rows) and item (columns), as in `alpha`; missing labels are NaN.
        scoring: How a label is compared with the remaining humans: the share of equal labels (accuracy) or
            the negative root mean squared difference (neg_rmse, for numbers).
        epsilon: The allowed advantage of the humans, between 0 and 1.
        q: The false discovery rate, between 0 and 1.
        min_items: Annotators with fewer items are skipped.

    Returns:
        The test result.

    """
    _check_arguments(judge, humans, scoring=scoring, epsilon=epsilon, q=q, min_items=min_items)

    items = humans.columns.intersection(judge.index[judge.notna()], sort=False)
    labels = humans[items]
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

        if np.isinf(values).any() or np.isinf(predicted).any():
            msg = "neg_rmse needs finite labels"
            raise ValueError(msg)

    rows, skipped = [], []

    for position, annotator in enumerate(labels.index):
        rated = ~np.isnan(values[position])

        if rated.sum() < min_items:
            skipped.append(annotator)
            continue

        others = np.delete(values[:, rated], position, axis=0)
        human = _score(values[position, rated], others, scoring)
        machine_score = _score(predicted[rated], others, scoring)
        judge_wins = (machine_score >= human).astype(np.float64)
        human_wins = (human >= machine_score).astype(np.float64)
        rows.append(
            {
                "annotator": annotator,
                "items": int(rated.sum()),
                "judge_advantage": judge_wins.mean(),
                "human_advantage": human_wins.mean(),
                "p_value": _p_value(human_wins - judge_wins, epsilon),
            },
        )

    if not rows:
        msg = f"no annotator has {min_items} items with a judge label and another human label; lower min_items"
        raise ValueError(msg)

    table = pd.DataFrame(rows).set_index("annotator")
    adjusted = _benjamini_yekutieli(table["p_value"].to_numpy())
    table["replaced"] = adjusted <= q

    winning_rate = float(table["replaced"].mean())

    return JudgeCheck(
        passed=winning_rate >= 0.5,  # noqa: PLR2004
        winning_rate=winning_rate,
        advantage=float(table["judge_advantage"].mean()),
        annotators=table,
        skipped=tuple(skipped),
        epsilon=epsilon,
        q=q,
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


def _score(label: npt.NDArray[np.float64], others: npt.NDArray[np.float64], scoring: str) -> npt.NDArray[np.float64]:
    present = ~np.isnan(others)
    count = present.sum(axis=0)

    if scoring == "accuracy":
        return np.asarray((present & (others == label)).sum(axis=0) / count)

    squared = np.where(present, (others - label) ** 2, 0.0)
    return np.asarray(-np.sqrt(squared.sum(axis=0) / count))


def _p_value(differences: npt.NDArray[np.float64], epsilon: float) -> float:
    """One-sided t-test that the mean difference is below epsilon; a constant difference decides by itself."""
    mean = differences.mean()
    spread = differences.std(ddof=1)

    if spread == 0:
        return 0.0 if mean < epsilon else 1.0

    statistic = (mean - epsilon) / (spread / np.sqrt(len(differences)))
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
