from __future__ import annotations

import warnings
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import evalica
from evalica import Winner

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

LEVEL = 0.95


def _covers(study: Callable[[np.random.Generator], bool], runs: int) -> None:
    """Check that the share of the runs that hold is not below the confidence level by more than chance explains."""
    hits = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        for seed in range(runs):
            hits += study(np.random.default_rng(seed))

    assert hits / runs >= LEVEL - 0.01 - 3 * np.sqrt(LEVEL * (1 - LEVEL) / runs)


def _contains(board: evalica.Leaderboard, truth: npt.NDArray[np.float64]) -> bool:
    """Check that the rank intervals contain the true ranks of all the elements, however their ties are broken."""
    actual = pd.Series(truth).reindex(board.scores.index).to_numpy()
    best = 1 + (actual[:, np.newaxis] < actual).sum(axis=1)
    worst = (actual[:, np.newaxis] <= actual).sum(axis=1)
    return bool((board.rank_low <= best).all() and (worst <= board.rank_high).all())


def _votes(
    rng: np.random.Generator,
    strengths: npt.NDArray[np.float64],
    n: int,
) -> tuple[list[int], list[int], list[Winner]]:
    xs = rng.integers(0, len(strengths), n)
    ys = (xs + rng.integers(1, len(strengths), n)) % len(strengths)
    wins = rng.random(n) < expit(strengths[xs] - strengths[ys])
    return xs.tolist(), ys.tolist(), np.where(wins, Winner.X, Winner.Y).tolist()


@pytest.mark.parametrize("raters", [2, 5, 10])
def test_alpha_bootstrap_coverage(raters: int) -> None:
    # Two equally likely labels, each reported correctly with probability 0.8: two raters differ with probability
    # 2 * 0.8 * 0.2, and by chance with probability 0.5.
    truth = 1 - 0.32 / 0.5

    def study(rng: np.random.Generator) -> bool:
        labels = rng.random(60) < 0.5
        ratings = np.where(rng.random((raters, 60)) < 0.8, labels, ~labels).astype(int)
        seed = int(rng.integers(2**32))
        result = evalica.alpha_bootstrap(pd.DataFrame(ratings), n_resamples=200, random_state=seed)
        return result.low <= truth <= result.high

    _covers(study, 200)


@pytest.mark.parametrize("raters", [2, 5, 10])
def test_alpha_confidence_interval_coverage(raters: int) -> None:
    truth = 1 - 0.32 / 0.5

    def study(rng: np.random.Generator) -> bool:
        labels = rng.random(30) < 0.5
        ratings = np.where(rng.random((raters, 30)) < 0.8, labels, ~labels).astype(int)
        result = evalica.alpha_confidence_interval(pd.DataFrame(ratings))
        return result.low <= truth <= result.high

    _covers(study, 500)


@pytest.mark.parametrize(
    ("interval", "n_questions", "runs"),
    [
        (evalica.alpha_confidence_interval, 40, 500),
        (partial(evalica.alpha_bootstrap, n_resamples=1000), 100, 200),
    ],
)
def test_alpha_coverage_in_clusters(
    interval: Callable[..., evalica.AlphaConfidenceIntervalResult | evalica.AlphaBootstrapResult],
    n_questions: int,
    runs: int,
) -> None:
    # The raters guess on 30% of the questions, each with five units, and are right with probability 0.95 on the others.
    truth = 1 - (0.3 * 0.5 + 0.7 * 2 * 0.95 * 0.05) / 0.5
    questions = np.repeat(np.arange(n_questions), 5)

    def study(rng: np.random.Generator) -> bool:
        labels = rng.random(len(questions)) < 0.5
        correct = np.where(rng.random(n_questions) < 0.3, 0.5, 0.95)[questions]
        ratings = np.where(rng.random((3, len(questions))) < correct, labels, ~labels).astype(int)
        result = interval(pd.DataFrame(ratings), clusters=questions)
        return result.low <= truth <= result.high

    _covers(study, runs)


@pytest.mark.parametrize("strengths", [np.zeros(5), np.linspace(-0.5, 0.5, 5)])
def test_covariance_coverage(strengths: npt.NDArray[np.float64]) -> None:
    def study(rng: np.random.Generator) -> bool:
        votes = _votes(rng, strengths, 600)
        fit = evalica.covariance(evalica.bradley_terry, *votes)
        board = evalica.rank_intervals(fit)
        return _contains(board, strengths)

    _covers(study, 200)


def test_covariance_coverage_in_clusters() -> None:
    def study(rng: np.random.Generator) -> bool:
        users = np.repeat(np.arange(60), 10)
        tastes = rng.normal(0, 1, (60, 4))
        xs = rng.integers(0, 4, 600)
        ys = (xs + rng.integers(1, 4, 600)) % 4
        wins = rng.random(600) < expit(tastes[users, xs] - tastes[users, ys])
        votes = xs.tolist(), ys.tolist(), np.where(wins, Winner.X, Winner.Y).tolist()
        fit = evalica.covariance(evalica.bradley_terry, *votes, clusters=users.tolist())
        board = evalica.rank_intervals(fit)
        return _contains(board, np.zeros(4))

    _covers(study, 200)


@pytest.mark.parametrize("name", ["counting", "average_win_rate", "eigen", "pagerank"])
def test_covariance_coverage_of_other_methods(name: str) -> None:
    strengths = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
    shares = expit(np.subtract.outer(strengths, strengths))
    pairs = [(x, y) for x in range(5) for y in range(5) if x != y]
    method = getattr(evalica, name)

    # The expected number of wins of every element over every other gives the scores in the long run.
    truth = method(*zip(*pairs, strict=True), [Winner.X] * 20, weights=[shares[pair] * 60 for pair in pairs]).scores

    def study(rng: np.random.Generator) -> bool:
        fit = evalica.covariance(method, *_votes(rng, strengths, 600))
        board = evalica.rank_intervals(fit, simultaneous=False)
        return bool(board.low[0] <= truth[0] <= board.high[0]) and _contains(evalica.rank_intervals(fit), strengths)

    # The score interval and the rank intervals must both hold, so their errors add up.
    hits = sum(study(np.random.default_rng(seed)) for seed in range(300))
    assert hits / 300 >= 2 * LEVEL - 1 - 0.01 - 3 * np.sqrt(0.1 * 0.9 / 300)


@pytest.mark.parametrize("v", [0.05, 0.5])
def test_newman_covariance_coverage(v: float) -> None:
    strengths = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])

    def study(rng: np.random.Generator) -> bool:
        xs = rng.integers(0, 5, 600)
        ys = (xs + rng.integers(1, 5, 600)) % 5
        half = np.exp((strengths[xs] - strengths[ys]) / 2)
        won, lost, tied = half, 1 / half, np.full(600, 2 * v)
        draw = rng.random(600) * (won + lost + tied)
        winners = np.select([draw < won, draw < won + lost], [Winner.X, Winner.Y], Winner.Draw).tolist()
        fit = evalica.covariance(evalica.newman, xs.tolist(), ys.tolist(), winners)
        board = evalica.rank_intervals(fit)
        return _contains(board, strengths)

    _covers(study, 200)


def test_bootstrap_coverage() -> None:
    def study(rng: np.random.Generator) -> bool:
        votes = _votes(rng, np.zeros(4), 300)
        result = evalica.bootstrap(evalica.average_win_rate, *votes, n_resamples=300, random_state=rng)
        inside = bool(result.low[0] <= 0.5 <= result.high[0])
        return inside and _contains(evalica.rank_intervals(result), np.zeros(4))

    # The score interval and the rank intervals must both hold, so their errors add up.
    hits = sum(study(np.random.default_rng(seed)) for seed in range(100))
    assert hits / 100 >= 2 * LEVEL - 1 - 0.01 - 3 * np.sqrt(0.1 * 0.9 / 100)


@pytest.mark.parametrize("clustered", [False, True])
def test_leaderboard_coverage(*, clustered: bool) -> None:
    def study(rng: np.random.Generator) -> bool:
        difficulty = np.repeat(rng.random(80), 5) if clustered else rng.random(400)
        scores = pd.DataFrame((rng.random((400, 5)) < difficulty[:, np.newaxis]).astype(float))
        table = scores.rename_axis("item").reset_index().melt("item", var_name="model", value_name="score")

        if clustered:
            table["cluster"] = table["item"] // 5

        board = evalica.leaderboard(table)
        return _contains(board, np.zeros(5))

    _covers(study, 150)


@pytest.mark.parametrize("n_models", [5, 20])
def test_leaderboard_coverage_in_few_clusters(n_models: int) -> None:
    def study(rng: np.random.Generator) -> bool:
        effects = np.repeat(rng.normal(size=(12, n_models)), 5, axis=0) + rng.normal(size=(60, n_models))
        table = pd.DataFrame(effects).rename_axis("item").reset_index()
        table = table.melt("item", var_name="model", value_name="score")
        board = evalica.leaderboard(table.assign(cluster=table["item"] // 5))
        return _contains(board, np.zeros(n_models))

    _covers(study, 400)


@pytest.mark.parametrize(("accuracy", "n_items"), [(0.9, 30), (0.96, 30), (0.96, 300)])
def test_leaderboard_coverage_of_few_own_items(accuracy: float, n_items: int) -> None:
    items = np.repeat([n_items, 1000], 5)

    def study(rng: np.random.Generator) -> bool:
        table = pd.DataFrame({"model": np.repeat(np.arange(10), items), "item": np.arange(items.sum())})
        board = evalica.leaderboard(table.assign(score=(rng.random(len(table)) < accuracy).astype(float)))
        return _contains(board, np.zeros(10))

    _covers(study, 200)


def test_leaderboard_coverage_in_uneven_clusters() -> None:
    clusters = np.repeat(np.arange(30), [145] + [5] * 29)

    def study(rng: np.random.Generator) -> bool:
        scores = rng.normal(size=(30, 5))[clusters] + rng.normal(size=(len(clusters), 5))
        table = pd.DataFrame(scores).rename_axis("item").reset_index()
        table = table.melt("item", var_name="model", value_name="score")
        board = evalica.leaderboard(table.assign(cluster=clusters[table["item"]]))
        return _contains(board, np.zeros(5))

    _covers(study, 200)


@pytest.mark.parametrize("accuracy", [0.8, 1.0])
def test_leaderboard_coverage_of_few_human_scores(accuracy: float) -> None:
    def study(rng: np.random.Generator) -> bool:
        truth = rng.random((4, 1000)) < 0.95
        judge = np.where(rng.random((4, 1000)) < accuracy, truth, ~truth)
        rows = [(m, 1000 * m + i, judge[m, i], truth[m, i]) for m in range(4) for i in range(1000)]
        table = pd.DataFrame(rows, columns=["model", "item", "score", "truth"]).astype({"score": float, "truth": float})
        few = (table["model"] < 2) & (table["item"] % 1000 >= 15) | (table["item"] % 1000 >= 500)
        human = table[~few].drop(columns="score").rename(columns={"truth": "score"})
        return _contains(evalica.leaderboard(table.drop(columns="truth"), human=human), np.zeros(4))

    _covers(study, 200)


@pytest.mark.parametrize("n_votes", [3, 10, 50])
def test_covariance_coverage_of_a_new_element(n_votes: int) -> None:
    def study(rng: np.random.Generator) -> bool:
        xs, ys, winners = _votes(rng, np.zeros(5), 2000)
        xs, ys = xs + [5] * n_votes, ys + rng.integers(0, 5, n_votes).tolist()
        winners += rng.choice([Winner.X, Winner.Y], n_votes).tolist()
        fit = evalica.covariance(evalica.bradley_terry, xs, ys, winners, smoothing=1.0)
        return _contains(evalica.rank_intervals(fit), np.zeros(6))

    _covers(study, 200)


@pytest.mark.parametrize("n_draws", [10, 200])
def test_rank_intervals_coverage_from_few_draws(n_draws: int) -> None:
    def study(rng: np.random.Generator) -> bool:
        scores = rng.normal(size=5)
        board = evalica.rank_intervals(pd.Series(scores), draws=scores + rng.normal(size=(n_draws, 5)))
        return _contains(board, np.zeros(5))

    _covers(study, 400)


@pytest.mark.parametrize("n_votes", [1, 10, 50, 100])
@pytest.mark.parametrize("n_users", [None, 5])
def test_win_rate_coverage_of_a_new_element(n_votes: int, n_users: int | None) -> None:
    def study(rng: np.random.Generator) -> bool:
        old_xs, old_ys, _ = _votes(rng, np.zeros(5), 2000)
        xs, ys = np.r_[old_xs, [5] * n_votes], np.r_[old_ys, rng.integers(0, 5, n_votes)]
        users = np.r_[np.arange(2000), 2000 + np.arange(n_votes) % (n_users or n_votes)]
        tastes = rng.normal(0, 1, (len(users), 6)) if n_users else np.zeros((len(users), 6))
        winners = np.where(rng.random(len(xs)) < expit(tastes[users, xs] - tastes[users, ys]), Winner.X, Winner.Y)
        fit = evalica.covariance(evalica.average_win_rate, xs, ys, winners.tolist(), clusters=users)
        return _contains(evalica.rank_intervals(fit), np.zeros(6))

    _covers(study, 200)
