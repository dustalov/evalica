from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtri

if TYPE_CHECKING:
    from collections.abc import Iterator

Basis = Literal["covariance", "draws", "summaries"]

CHUNK = 1 << 22


@dataclass(frozen=True)
class Leaderboard:
    """
    A ranking with uncertainty, best first.

    Read the scores with low and high; compare the elements with rank_low and rank_high.

    Attributes:
        scores: The point estimates.
        low: Lower bounds of the per-element intervals, for reading the scores, not for comparing elements.
        high: Upper bounds of the per-element intervals.
        rank_low: The best rank that each element can have; 1 is the best.
        rank_high: The worst rank that each element can have.
        tied_with_leader: Whether no element is clearly better than this one.
        missing: The share of the data without a score for each element.
        better: Whether one element is clearly better than another: `better.loc[a, b]` is True when a is.
            Without `simultaneous`, a pair counts only when the tests of both elements agree.
        confidence_level: The confidence level.
        simultaneous: Whether the ranks hold for all the elements at once, or for each element alone.
        basis: The source of the uncertainty: a covariance, bootstrap draws, or summaries.
            Summaries are per-element standard errors without pairing and clustering;
            per-item data give tighter and safer answers.

    """

    scores: pd.Series[float]
    low: pd.Series[float]
    high: pd.Series[float]
    rank_low: pd.Series[int]
    rank_high: pd.Series[int]
    tied_with_leader: pd.Series[bool]
    missing: pd.Series[float]
    better: pd.DataFrame
    confidence_level: float
    simultaneous: bool
    basis: Basis

    def to_frame(self) -> pd.DataFrame:
        """
        Return the leaderboard as one table.

        Returns:
            The table with one row per element, best first.

        """
        return pd.DataFrame(
            {
                "score": self.scores,
                "low": self.low,
                "high": self.high,
                "rank_low": self.rank_low,
                "rank_high": self.rank_high,
                "tied_with_leader": self.tied_with_leader,
                "missing": self.missing,
            },
        )


def rank_intervals(
    scores: pd.Series[float],
    *,
    cov: pd.DataFrame | npt.ArrayLike | None = None,
    draws: pd.DataFrame | npt.ArrayLike | None = None,
    stderr: pd.Series[float] | npt.ArrayLike | None = None,
    confidence_level: float = 0.95,
    simultaneous: bool = True,
    n_simulations: int = 10_000,
    random_state: int | np.random.Generator | None = None,
) -> Leaderboard:
    """
    Turn scores and their uncertainty into a leaderboard with rank intervals.

    An element is clearly better than another when their difference stays positive in simultaneous
    confidence intervals for all the differences, refined step by step (Mogstad et al., 2024).
    Then rank_low is 1 plus the number of clearly better elements, and rank_high is the number
    of elements minus the number of clearly worse ones. Only differences matter,
    so the scores may have any location, as Bradley-Terry and Elo scores do.

    Quote:
        Mogstad, M., Romano, J.P., Shaikh, A.M., Wilhelm, D.: Inference for Ranks with Applications
        to Mobility across Neighbourhoods and Academic Achievement across Countries.
        The Review of Economic Studies 91(1), 476--518 (2024). https://doi.org/10.1093/restud/rdad006

    Args:
        scores: The point estimates, one per element.
        cov: The covariance matrix of the scores.
        draws: The bootstrap draws (resamples x elements), such as BootstrapResult.distribution;
            NaN is a missing draw, and a pair is compared only on the draws where both are present;
            every element needs at least two draws.
        stderr: The standard errors of the scores, taken as independent; positive.
        confidence_level: The confidence level.
        simultaneous: Whether the ranks hold for all the elements at once (default),
            or for each element alone.
        n_simulations: The number of normal draws for cov and stderr.
        random_state: The random state for cov and stderr.

    Returns:
        The leaderboard.

    """
    scores = _scores(scores)
    _check_level(confidence_level)

    if sum(value is not None for value in (cov, draws, stderr)) != 1:
        msg = "pass exactly one of cov, draws, or stderr"
        raise ValueError(msg)

    point = scores.to_numpy(dtype=np.float64)
    basis: Basis

    if draws is None:
        if stderr is None:
            covariance = _covariance(cov, scores.index)
            basis = "covariance"
        else:
            covariance = np.diag(_stderr(stderr, scores.index) ** 2)
            basis = "summaries"

        if not isinstance(n_simulations, (int, np.integer)) or n_simulations < 1:
            msg = "n_simulations must be a positive integer"
            raise ValueError(msg)

        rng = np.random.default_rng(random_state)
        by_score = np.argsort(-point, kind="stable")
        deviations: npt.NDArray[np.float64] = np.empty((n_simulations, len(point)))
        deviations[:, by_score] = rng.multivariate_normal(
            np.zeros(len(point)),
            covariance[np.ix_(by_score, by_score)],
            size=n_simulations,
            method="eigh",
        )
        margin = ndtri((1 + confidence_level) / 2) * np.sqrt(np.diag(covariance))
        variance = np.diag(covariance)
        pair_variance = variance[:, np.newaxis] + variance[np.newaxis, :] - 2 * covariance
        low, high = point - margin, point + margin
        missing = np.zeros(len(point))
    else:
        samples = _draws(draws, scores.index)
        deviations = samples - point
        low, high = _percentiles(samples, confidence_level)
        missing = np.isnan(samples).mean(axis=0)
        basis = "draws"
        pair_variance = None

    better, n_better, n_worse = _clearly_better(
        point.astype(np.float64),
        deviations,
        pair_variance,
        confidence_level,
        simultaneous=simultaneous,
    )

    rank_low = 1 + n_better
    order = np.argsort(-point, kind="stable")
    index = scores.index[order]

    def series(values: npt.ArrayLike, name: str) -> pd.Series:
        return pd.Series(np.asarray(values)[order], index=index, name=name)

    return Leaderboard(
        scores=series(point, "score"),
        low=series(low, "low"),
        high=series(high, "high"),
        rank_low=series(rank_low, "rank_low"),
        rank_high=series(len(point) - n_worse, "rank_high"),
        tied_with_leader=series(rank_low == 1, "tied_with_leader"),
        missing=series(missing, "missing"),
        better=pd.DataFrame(better[np.ix_(order, order)], index=index, columns=index),
        confidence_level=confidence_level,
        simultaneous=simultaneous,
        basis=basis,
    )


def _scores(scores: pd.Series[float]) -> pd.Series[float]:
    if not isinstance(scores, pd.Series):
        msg = "scores must be a pandas Series with the element labels as its index"
        raise TypeError(msg)

    if scores.empty:
        msg = "scores must not be empty"
        raise ValueError(msg)

    if not scores.index.is_unique:
        msg = "scores must have unique labels"
        raise ValueError(msg)

    if not np.isfinite(scores.to_numpy(dtype=np.float64)).all():
        msg = "scores must be finite"
        raise ValueError(msg)

    return scores.astype(np.float64)


def _check_level(confidence_level: float) -> None:
    if not 0 < confidence_level < 1:
        msg = "confidence_level must be between 0 and 1"
        raise ValueError(msg)


def _aligned(values: object, index: pd.Index, name: str) -> npt.NDArray[np.float64]:
    if isinstance(values, (pd.Series, pd.DataFrame)):
        labels = values.index if isinstance(values, pd.Series) else values.columns

        if not labels.is_unique or (name == "cov" and not values.index.is_unique):
            msg = f"{name} must have unique labels"
            raise ValueError(msg)
        lost = index.difference(labels)

        if len(lost) > 0:
            msg = f"{name} has no values for {lost.tolist()}"
            raise ValueError(msg)

        if isinstance(values, pd.Series):
            return values.reindex(index).to_numpy(dtype=np.float64)

        if name == "cov":
            lost = index.difference(values.index)

            if len(lost) > 0:
                msg = f"cov has no rows for {lost.tolist()}"
                raise ValueError(msg)

            return values.loc[index, index].to_numpy(dtype=np.float64)

        return values[index].to_numpy(dtype=np.float64)

    return np.asarray(values, dtype=np.float64)


def _covariance(cov: object, index: pd.Index) -> npt.NDArray[np.float64]:
    matrix = _aligned(cov, index, "cov")

    if matrix.shape != (len(index), len(index)):
        msg = f"cov must be {len(index)} x {len(index)}, not {matrix.shape}"
        raise ValueError(msg)

    if not np.isfinite(matrix).all():
        msg = "cov must be finite"
        raise ValueError(msg)

    scale = float(np.abs(matrix).max(initial=0.0))

    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-12 * scale):
        msg = "cov must be symmetric"
        raise ValueError(msg)

    if np.min(np.linalg.eigvalsh(matrix), initial=0.0) < -1e-9 * scale:
        msg = "cov must be positive semi-definite"
        raise ValueError(msg)

    return matrix


def _stderr(stderr: object, index: pd.Index) -> npt.NDArray[np.float64]:
    values = _aligned(stderr, index, "stderr")

    if values.shape != (len(index),):
        msg = f"stderr must have {len(index)} values, not {values.shape}"
        raise ValueError(msg)

    if not (np.isfinite(values).all() and (values > 0).all()):
        msg = "stderr must be finite and positive; a stderr of 0 is not a measurement"
        raise ValueError(msg)

    return values


def _draws(draws: object, index: pd.Index) -> npt.NDArray[np.float64]:
    samples = _aligned(draws, index, "draws")

    if samples.ndim != 2 or samples.shape[1] != len(index):  # noqa: PLR2004
        msg = f"draws must be resamples x {len(index)} elements, not {samples.shape}"
        raise ValueError(msg)

    if np.isinf(samples).any():
        msg = "draws must be finite or NaN for missing"
        raise ValueError(msg)

    few = index[(~np.isnan(samples)).sum(axis=0) < 2]  # noqa: PLR2004

    if len(few) > 0:
        msg = f"every element needs at least two draws: {few.tolist()}"
        raise ValueError(msg)

    return samples


def _percentiles(
    samples: npt.NDArray[np.float64],
    confidence_level: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    tail = (1 - confidence_level) / 2
    low = np.full(samples.shape[1], np.nan)
    high = np.full(samples.shape[1], np.nan)

    for j in range(samples.shape[1]):
        column = samples[:, j][~np.isnan(samples[:, j])]

        if len(column) > 0:
            low[j], high[j] = np.quantile(column, [tail, 1 - tail])

    return low, high


def _clearly_better(
    point: npt.NDArray[np.float64],
    deviations: npt.NDArray[np.float64],
    pair_variance: npt.NDArray[np.float64] | None,
    confidence_level: float,
    *,
    simultaneous: bool,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return which element is clearly better than which, and for each element the numbers of better and worse."""
    n = len(point)
    rows, cols = np.nonzero(~np.eye(n, dtype=np.bool_))
    delta = point[rows] - point[cols]

    if pair_variance is None:
        se = _pair_stderr(deviations, rows, cols)
    else:
        se = np.sqrt(np.clip(pair_variance[rows, cols], 0.0, None))

    if simultaneous:
        better = np.zeros((n, n), dtype=np.bool_)
        rejected = _stepdown(deviations, rows, cols, delta, se, confidence_level)
        better[rows[rejected], cols[rejected]] = True
        return better, better.sum(axis=0), better.sum(axis=1)

    votes = np.zeros((n, n), dtype=np.int64)
    n_better = np.zeros(n, dtype=np.int64)
    n_worse = np.zeros(n, dtype=np.int64)

    for k in range(n):
        mine = (rows == k) | (cols == k)
        rejected = _stepdown(deviations, rows[mine], cols[mine], delta[mine], se[mine], confidence_level)
        winners, losers = rows[mine][rejected], cols[mine][rejected]
        votes[winners, losers] += 1
        n_better[k] = np.sum(losers == k)
        n_worse[k] = np.sum(winners == k)

    return votes == 2, n_better, n_worse  # noqa: PLR2004


def _differences(
    deviations: npt.NDArray[np.float64],
    rows: npt.NDArray[np.intp],
    cols: npt.NDArray[np.intp],
) -> Iterator[npt.NDArray[np.float64]]:
    step = max(1, CHUNK // max(1, len(rows)))

    for start in range(0, len(deviations), step):
        block = deviations[start : start + step]
        yield block[:, rows] - block[:, cols]


def _pair_stderr(
    deviations: npt.NDArray[np.float64],
    rows: npt.NDArray[np.intp],
    cols: npt.NDArray[np.intp],
) -> npt.NDArray[np.float64]:
    """Standard deviation of every pairwise difference over the draws where both elements are present."""
    count = np.zeros(len(rows))
    total = np.zeros(len(rows))

    for block in _differences(deviations, rows, cols):
        present = ~np.isnan(block)
        count += present.sum(axis=0)
        total += np.where(present, block, 0.0).sum(axis=0)

    mean = np.divide(total, count, out=np.zeros(len(rows)), where=count > 0)
    squares = np.zeros(len(rows))

    for block in _differences(deviations, rows, cols):
        squares += (np.where(np.isnan(block), 0.0, block - mean) ** 2).sum(axis=0)

    se: npt.NDArray[np.float64] = np.sqrt(
        np.divide(squares, count - 1, out=np.full(len(rows), np.nan), where=count > 1),
    )
    return se


def _stepdown(
    deviations: npt.NDArray[np.float64],
    rows: npt.NDArray[np.intp],
    cols: npt.NDArray[np.intp],
    delta: npt.NDArray[np.float64],
    se: npt.NDArray[np.float64],
    confidence_level: float,
) -> npt.NDArray[np.bool_]:
    """
    Decide which ordered pairs (row better than column) are clearly apart.

    A rejected pair leaves the next critical value, but its reverse stays, as it is a hypothesis of its own.
    """
    rejected: npt.NDArray[np.bool_] = (se == 0) & (delta > 0)
    active = se > 0

    while active.any():
        critical = _critical_value(deviations, rows[active], cols[active], se[active], confidence_level)
        new = active & (delta > critical * se)

        if not new.any():
            break

        rejected |= new
        active &= ~new

    return rejected


def _critical_value(
    deviations: npt.NDArray[np.float64],
    rows: npt.NDArray[np.intp],
    cols: npt.NDArray[np.intp],
    se: npt.NDArray[np.float64],
    confidence_level: float,
) -> float:
    """The quantile of the largest standardised deviation of the ordered differences across the draws."""
    maxima = []

    for block in _differences(deviations, rows, cols):
        standardised = block / se
        maxima.append(np.where(np.isnan(standardised), -np.inf, standardised).max(axis=1))

    largest = np.concatenate(maxima)
    largest = largest[np.isfinite(largest)]

    return float(np.quantile(largest, confidence_level))
