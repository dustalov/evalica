# Reading a Leaderboard

A leaderboard is a set of estimates. This page explains what Evalica's intervals mean, what they assume, and where they break. The [how-to guide](guide.md) shows the code.

## Score Intervals and Rank Intervals

`low` and `high` bound a model's score. `rank_low` and `rank_high` bound its place in the leaderboard. Two models can have overlapping score intervals and still be clearly apart, because their scores are correlated when they share items; the rank intervals look at the differences directly ([Mogstad et al., 2024](https://doi.org/10.1093/restud/rdad006)). On [SWE-bench](case-studies/swe-bench.ipynb), the per-item results settle 23 pairs of models where the standard errors alone settle 12. `rank_low` is one plus the number of models clearly better than it, and `rank_high` is the number of models minus those clearly worse.

`tied_with_leader` marks the models whose rank interval includes 1. Report them as a group, not as first, second and third.

## When One Model Is Clearly Better

For every two models, two t-tests ask whether the first is better than the second and the second better than the first. With many models there are many tests, and some come out positive by chance. The correction of [Holm (1979)](https://www.jstor.org/stable/4615733) keeps the probability of even one such false claim below 5%, as far as the t-tests are right. It takes the p-values from the smallest: with m tests, the first must be at most 5% / m, the second at most 5% / (m − 1), and so on, until one is not. The remaining pairs are not settled. A t-test is exact only for normal data, so the 5% is approximate too; we checked by simulation that it holds with few items, votes and clusters, and the sections below say where it does not. When the difference between two models does not vary at all in the data, there is no t-test and no claim.

This is the choice of [Bazylik et al. (2024)](https://arxiv.org/abs/2402.00192), who prove that ranks counted from such claims hold for all the models at once (Theorem 2.1), and prefer Holm's correction to Bonferroni's, as it never claims less (Section 2.2). It assumes nothing about how the tests depend on each other, so it works for a covariance and for bootstrap draws alike. It is also the default of `pairwise.t.test` in R.

[Mogstad et al. (2024)](https://doi.org/10.1093/restud/rdad006), whose rank intervals these are, bootstrap the largest difference instead. This uses the correlations between the tests and can settle a few more pairs ([Romano and Wolf, 2005](https://doi.org/10.1198/016214504000000539)). Both are approximate in small samples. We take Holm's, which needs no simulation, gives the same answer on every run, and allows for [few clusters](#dependent-items).

## Few Items and Perfect Scores

A model that solves all of its 30 items has a standard error of zero, and the t-test would call it better than any model with a mistake. Yet 30 successes in a row are common for a model that is right 96% of the time. For the difference of two proportions, [Agresti and Caffo (2000)](https://doi.org/10.1080/00031305.2000.10474560) add one success and one failure to each before testing, which corrects both the standard error and the skewness. `leaderboard` does this in its t-tests, for every model. The published scores, `low` and `high` stay as they are.

Scores are not always 0 or 1, items come in clusters, and some scores are [ratios](leaderboard.md). There we add an item with the lowest score in the data and one with the highest, or a whole average cluster of each; for a ratio, these are the items in the data that lower and raise it the most. This extension is ours, so we test it. Take ten equal models with 30 items each and ten with 1,000, all on different items, and count how often some model is called clearly better than another:

```pycon
>>> import warnings
>>> import numpy as np
>>> import pandas as pd
>>> from evalica import leaderboard, rank_intervals
>>> rng = np.random.default_rng(0)
>>> items = np.repeat([30, 1000], 10)
>>> table = pd.DataFrame({"model": np.repeat(np.arange(20), items), "item": np.arange(items.sum())})
>>> def false_claims(draw):
...     claims = np.zeros(2)
...     for _ in range(300):
...         scores = table.assign(score=draw(len(table)))
...         by_model = scores.groupby("model")["score"]
...         plain = rank_intervals(by_model.mean(), cov=np.diag(by_model.sem() ** 2), n_clusters=items)
...         claims += [plain.better.any(axis=None), leaderboard(scores).better.any(axis=None)]
...     return {"plain": round(float(claims[0] / 300), 3), "leaderboard": round(float(claims[1] / 300), 3)}
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     {
...         "right 96% of the time": false_claims(lambda n: rng.random(n) < 0.96),
...         "stars, mostly 5 of 5": false_claims(lambda n: rng.choice([1, 2, 3, 4, 5], n, p=[0.01, 0.02, 0.04, 0.13, 0.8])),
...         "log-normal": false_claims(lambda n: rng.lognormal(size=n)),
...     }
{'right 96% of the time': {'plain': 0.97, 'leaderboard': 0.013}, 'stars, mostly 5 of 5': {'plain': 0.23, 'leaderboard': 0.003}, 'log-normal': {'plain': 0.193, 'leaderboard': 0.0}}

```

The price is small: with ten models and 100 shared items, 13.1 pairs are settled on average instead of 13.5 in our simulation. Scores with long tails pay more: the highest score is then far from the others, and one extreme outlier in the data makes the tests very cautious.

## All at Once or One at a Time

By default, the rank intervals hold for all the models at once: with 95% confidence, every model is within its interval. This is the right reading for a published table, where readers compare any rows they like. Pass `simultaneous=False` when you care about one model only, such as your own; its interval is then narrower. On the [WebDev Arena](case-studies/webdev-arena.ipynb) votes, 24 models are tied with the leader at once, but 16 when each is looked at alone.

## Dependent Items

The intervals assume that the items, or the votes, are independent. They are not when several questions share a passage or a repository, or when one user casts many votes. Pass the shared unit as a cluster: a `cluster` column to `leaderboard`, `clusters=` to `covariance` and `bootstrap`. The intervals then account for the dependence.

Clustered intervals need many clusters. With few, their standard errors are themselves uncertain, so the tests and the score intervals use Student's t with one degree of freedom less than the clusters, as [Cameron and Miller (2015)](https://doi.org/10.3368/jhr.50.2.317), Section VI, advise at a minimum. Two models with different numbers of clusters get the smaller one, which is never above the degrees of freedom of Welch's test ([Derrick et al., 2016](https://doi.org/10.20982/tqmp.12.1.p030)).

A few large clusters decide the standard error alone, whatever the number of small ones. So we count the clusters by their sizes: clusters of n items are worth (Σn)² / Σn² equal ones, the effective number of [Carter et al. (2017)](https://doi.org/10.1162/REST_a_00639) when the items of a cluster are as similar as can be. With 30 clusters, one of which holds half of the items, this gives 3 clusters, and the false claims of `leaderboard` in our simulation fall from 54% to none; with 50 clusters of very uneven sizes, they fall from 12% to below 2%. In `covariance` and `bootstrap`, every model has the clusters of its own votes, so a new model with ten votes is tested as such, even when the others have thousands. The results give these numbers as `effective_clusters`.

`leaderboard`, `covariance` and `bootstrap` count the clusters themselves; without clusters, every item or vote is its own. When you pass your own `cov`, `draws` or `stderr` to `rank_intervals`, pass `n_clusters` too. Without it, the tests are normal, as if the clusters were many. Take five equal models and count how often some model is called clearly better, which should happen in at most 5% of the cases:

```pycon
>>> rng = np.random.default_rng(0)
>>> def false_claims(n, n_clusters):
...     claims = 0
...     for _ in range(1000):
...         items = pd.DataFrame(rng.normal(size=(n, 5)))
...         board = rank_intervals(items.mean(), cov=items.cov() / n, n_clusters=n_clusters)
...         claims += board.better.to_numpy().any()
...     return round(float(claims / 1000), 3)
>>> {n: {"normal": false_claims(n, None), "Student's t": false_claims(n, n)} for n in [12, 30, 300]}
{12: {'normal': 0.117, "Student's t": 0.046}, 30: {'normal': 0.063, "Student's t": 0.043}, 300: {'normal': 0.039, "Student's t": 0.041}}

```

Even so, few clusters can give intervals that are too narrow, as the standard errors come out too small on average. There is no exact limit: "few" ranges from fewer than 20 to fewer than 50 clusters (Cameron and Miller, 2015, Section VI). `leaderboard`, `covariance` and `bootstrap` warn below 30, our choice within that range. Without clusters, `leaderboard` warns below 300 items: normal intervals are unreliable with fewer than a few hundred ([Bowyer et al., 2025](https://arxiv.org/abs/2503.01747)). The [SWE-bench](case-studies/swe-bench.ipynb) issues come from 12 repositories, too few to cluster on, so the case study reports the unclustered intervals and says so.

The units of [Krippendorff's alpha](alpha.md#related-units) can be related too, such as answers to the same question. `alpha_confidence_interval` and `alpha_bootstrap` take `clusters=`, and warn below 30 units or clusters.

## Few Draws

`rank_intervals(..., draws=...)` takes the standard errors from the draws, and few draws make them uncertain, just as few clusters do. The tests then have at most one degree of freedom less than the draws. This follows `degf` of the R package [survey](https://cran.r-project.org/package=survey), which takes the rank of the matrix of resampling weights minus 1: no more than the draws, nor than the clusters they come from. So few draws make the rank intervals wide rather than wrong, unless the clusters are few too, as the two uncertainties then add up.

The score intervals, `low` and `high`, are percentiles of the draws, and percentiles need more draws than a standard error. Even with perfect draws, a 95% interval from B of them covers 95% · (B − 1) / (B + 1) on average: 94.1% for 200 and 94.8% for 1,000.

`rank_intervals` warns when an element has fewer than 200 draws: a standard error very seldom needs more ([Efron and Tibshirani, 1993](https://doi.org/10.1201/9780429246593), p. 52). For the percentiles, the warning also asks for ten draws beyond the confidence level, which is our choice: 200 for 95%, 1,000 for 99%. The intervals then miss at most a fifth more often than they should. Prefer 1,000 or more, the default of `bootstrap`.

## Looking More Than Once

The intervals hold for one look at the data. When you compute the leaderboard again and again as the votes come in, and stop as soon as some model is clearly better, every look is another chance of a false claim ([Armitage et al., 1969](https://doi.org/10.2307/2343787)). Here are five equal models again, with 100 new items before every look:

```pycon
>>> def false_stops(looks, confidence_level=0.95):
...     stops = 0
...     for _ in range(300):
...         items = pd.DataFrame(rng.normal(size=(100 * looks, 5)))
...         for n in range(100, 100 * looks + 1, 100):
...             seen = items[:n]
...             board = rank_intervals(
...                 seen.mean(),
...                 cov=seen.cov() / n,
...                 n_clusters=n,
...                 confidence_level=confidence_level,
...             )
...             if board.better.to_numpy().any():
...                 stops += 1
...                 break
...     return round(float(stops / 300), 3)
>>> {looks: false_stops(looks) for looks in [1, 10]}
{1: 0.037, 10: 0.223}
>>> false_stops(10, confidence_level=1 - 0.05 / 10)
0.03

```

Decide in advance how many times you will look, and divide the error between the looks: with K of them, pass `confidence_level=1 - 0.05 / K`. Whatever the number of models, the probability of a false claim at any look is then at most 5%, by the inequality of Bonferroni. Otherwise, look once, at the end. The same goes for collecting votes with `next_pairs`, which needs the leaderboard after every round.

## Few Comparisons

`covariance` is a sandwich estimator: correct for many comparisons, too small for few ([Kauermann and Carroll, 2001](https://doi.org/10.1198/016214501753382309)). A model with a handful of votes gets a standard error that looks reasonable and means nothing; in the [WebDev Arena](case-studies/webdev-arena.ipynb) data, one model has a single vote. The t-tests count the votes of each model, so its rank interval is wide, but its score interval can be wrong. Count the comparisons of every model before reading it.

The average win rate needs a correction. After two or three comparisons, a pair of models often has a win rate of 0 or 1, and the usual estimate of its variance, p(1 − p) / n, is then zero, as if the rate were certain. So `covariance` takes p after adding two wins and two losses to every pair, as [Agresti and Coull (1998)](https://doi.org/10.1080/00031305.1998.10480550) do for the interval of a proportion. We keep n in the denominator, because the score itself does not change. With clusters, the votes of one cluster count together. Take five models, where the i-th wins against the j-th with probability 0.5 + 0.1 · (j − i), and count how often the 95% intervals contain the true score for 3, 5, 10 and 50 comparisons of every pair:

```pycon
>>> from itertools import combinations
>>> from evalica import Winner, average_win_rate, covariance
>>> rng = np.random.default_rng(0)
>>> i, j = np.array(list(combinations(range(5), 2))).T
>>> truth = pd.Series([0.75, 0.625, 0.5, 0.375, 0.25])
>>> def coverage(n):
...     inside = []
...     for _ in range(500):
...         winners = np.where(rng.random((n, 10)) < 0.5 + 0.1 * (j - i), Winner.X, Winner.Y).ravel()
...         board = rank_intervals(covariance(average_win_rate, np.tile(i, n), np.tile(j, n), winners))
...         inside.append(board.low.le(truth) & board.high.ge(truth))
...     return round(float(np.mean(inside)), 3)
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     {n: coverage(n) for n in [3, 5, 10, 50]}
{3: 0.986, 5: 0.975, 10: 0.956, 50: 0.948}

```

With few comparisons, the intervals are too wide rather than too narrow. In our simulation of ten equally good models with about 1,000 votes each and a new one with 1 to 1,000 votes, there was a false claim in at most 5% of the leaderboards; without the correction, it was up to 96%. The `bootstrap` has no such correction, so prefer `covariance` for this method. The correction does not fix who met whom: a model that met only weak opponents still looks strong.

A score whose interval has no width is not certain either. When a model solves all its items, its score is 1 in every resample, and `leaderboard` warns about it. The rank intervals make no claims from a difference that does not vary.

## Missing Results

`leaderboard` averages each model over the items it has, and reports the share it lacks as `missing`. A model that ran only on the easy items then looks better than it is. Decide before ranking whether a missing result is a failure, and fill it with zero if so. The [SWE-bench](case-studies/swe-bench.ipynb) case study shows both readings.

## Judges

An LLM judge is cheap and biased: it can prefer longer answers or answers from its own family ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)). Pass human scores on a random subset of the items as `human` to `leaderboard`, and the scores are corrected with prediction-powered inference ([Angelopoulos et al., 2023](https://arxiv.org/abs/2311.01453)): the bias of the judge vanishes as the human scores grow in number, whatever the judge, and a better judge gives narrower intervals. With a few human scores a small bias can remain, because the weight of the judge is estimated from the same scores. The subset must be random. Labelling only the hard items breaks the guarantee, and no code can detect that. Intervals measure sampling noise for a given judge, not whether the judge is right: in the [Same Words](case-studies/same-words.ipynb) case study, people prefer the longer answer 61.8% of the time, and the interval of an AI rater alone, from 37.2% to 53.7%, excludes them.

The human scores, not the judge's, decide how far to trust these intervals: 1,000 judged items do not help if only ten have a human score. So `leaderboard` counts the items, or the clusters, with human scores, both for its warning and for the correction C / (C − 1) of the variance. This correction is ours; the paper has none, as it makes no difference for large samples. We count the human scores because PPI++ with a useless judge is the classical estimate from the human scores alone (Angelopoulos et al., 2023, Section 2.2), and the intervals must then be the same as those of `leaderboard(human_scores)`.

Before trusting a judge at all, check that the humans agree with each other (`alpha`, with `alpha_confidence_interval` for [its interval](alpha.md#confidence-interval)) and that the judge can replace them (`judge_check`, after [Calderon et al., 2025](https://aclanthology.org/2025.acl-long.782/)). The [Same Words](case-studies/same-words.ipynb) case study does both.

## What to Report

- The score with its interval, and the rank interval, for every model.
- Whether the rank intervals are simultaneous.
- The clusters, or why there are none.
- The number of items or comparisons per model, and how missing results were counted.
