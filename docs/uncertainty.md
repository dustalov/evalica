# Reading a Leaderboard

A leaderboard is a set of estimates. This page explains what Evalica's intervals mean, what they assume, and where they break. The [how-to guide](guide.md) shows the code.

## Score Intervals and Rank Intervals

`low` and `high` bound a model's score. `rank_low` and `rank_high` bound its place in the leaderboard. Two models can have overlapping score intervals and still be clearly apart, because their scores are correlated when they share items; the rank intervals look at the differences directly ([Mogstad et al., 2024](https://doi.org/10.1093/restud/rdad006)). On [SWE-bench](case-studies/swe-bench.ipynb), the per-item results settle 25 pairs of models where the standard errors alone settle 12. A model is clearly better than another when their difference stays positive in confidence intervals for all the differences at once; `rank_low` is one plus the number of models clearly better than it.

`tied_with_leader` marks the models whose rank interval includes 1. Report them as a group, not as first, second and third.

## All at Once or One at a Time

By default, the rank intervals hold for all the models at once: with 95% confidence, every model is within its interval. This is the right reading for a published table, where readers compare any rows they like. Pass `simultaneous=False` when you care about one model only, such as your own; its interval is then narrower. On the [WebDev Arena](case-studies/webdev-arena.ipynb) votes, 17 models are tied with the leader at once, but 12 when each is looked at alone.

## Dependent Items

The intervals assume that the items, or the votes, are independent. They are not when several questions share a passage or a repository, or when one user casts many votes. Pass the shared unit as a cluster: a `cluster` column to `leaderboard`, `clusters=` to `bradley_terry_covariance` and `bootstrap`. The intervals then account for the dependence.

Clustered intervals need many clusters. With few, they come out too narrow. There is no exact limit: "few" ranges from fewer than 20 to fewer than 50 clusters ([Cameron and Miller, 2015](https://doi.org/10.3368/jhr.50.2.317), Section VI). `leaderboard`, `bradley_terry_covariance` and `bootstrap` warn below 30, our choice within that range. Without clusters, `leaderboard` warns below 300 items: normal intervals are unreliable with fewer than a few hundred ([Bowyer et al., 2025](https://arxiv.org/abs/2503.01747)). The [SWE-bench](case-studies/swe-bench.ipynb) issues come from 12 repositories, too few to cluster on, so the case study reports the unclustered intervals and says so.

The units of [Krippendorff's alpha](alpha.md#related-units) can be related too, such as answers to the same question. `alpha_confidence_interval` takes `clusters=`, and warns below 30 units or clusters.

## Few Draws

`rank_intervals(..., draws=...)` estimates both the standard errors and the critical value from the draws. With too few, equal models look clearly better than others by chance. Take ten equal models and count how often some model is called clearly better, which should happen in at most 5% of the cases:

```pycon
>>> import warnings
>>> import numpy as np
>>> import pandas as pd
>>> from evalica import rank_intervals
>>> warnings.simplefilter("ignore")
>>> rng = np.random.default_rng(0)
>>> def false_claims(n_draws):
...     claims = 0
...     for _ in range(500):
...         scores = rng.normal(size=10)
...         board = rank_intervals(pd.Series(scores), draws=scores + rng.normal(size=(n_draws, 10)))
...         claims += board.better.to_numpy().any()
...     return round(float(claims / 500), 3)
>>> {n_draws: false_claims(n_draws) for n_draws in [10, 100, 200, 1000]}
{10: 0.478, 100: 0.064, 200: 0.054, 1000: 0.038}

```

`rank_intervals` warns when an element has fewer than 200 draws. A standard error, which the ranks use, very seldom needs more ([Efron and Tibshirani, 1993](https://doi.org/10.1201/9780429246593), p. 52). The ranks also use a quantile of the draws, so the warning asks for ten draws beyond the confidence level, which is our choice: 200 for 95%, 1,000 for 99%.

The score intervals, `low` and `high`, are percentiles of the draws, and percentiles need more draws than a standard error. Even with perfect draws, a 95% interval from B of them covers 95% · (B − 1) / (B + 1) on average: 94.1% for 200 and 94.8% for 1,000. Prefer 1,000 or more, the default of `bootstrap`.

## Few Comparisons

`bradley_terry_covariance` is a sandwich estimator: correct for many comparisons, too small for few ([Kauermann and Carroll, 2001](https://doi.org/10.1198/016214501753382309)). A model with a handful of votes gets an interval that looks reasonable and means nothing; in the [WebDev Arena](case-studies/webdev-arena.ipynb) data, one model has a single vote. Count the comparisons of every model before reading its interval.

## Missing Results

`leaderboard` averages each model over the items it has, and reports the share it lacks as `missing`. A model that ran only on the easy items then looks better than it is. Decide before ranking whether a missing result is a failure, and fill it with zero if so. The [SWE-bench](case-studies/swe-bench.ipynb) case study shows both readings.

## Judges

An LLM judge is cheap and biased: it can prefer longer answers or answers from its own family ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)). Pass human scores on a random subset of the items as `human` to `leaderboard`, and the scores are corrected with prediction-powered inference ([Angelopoulos et al., 2023](https://arxiv.org/abs/2311.01453)): the bias of the judge vanishes as the human scores grow in number, whatever the judge, and a better judge gives narrower intervals. With a few human scores a small bias can remain, because the weight of the judge is estimated from the same scores. The subset must be random. Labelling only the hard items breaks the guarantee, and no code can detect that. Intervals measure sampling noise for a given judge, not whether the judge is right: in the [Same Words](case-studies/same-words.ipynb) case study, people prefer the longer answer 61.8% of the time, and the interval of an AI rater alone, from 37.3% to 53.6%, excludes them.

The human scores, not the judge's, decide how far to trust these intervals: 1,000 judged items do not help if only ten have a human score. So `leaderboard` counts the items, or the clusters, with human scores, both for its warning and for the correction C / (C − 1) of the variance. This correction is ours; the paper has none, as it makes no difference for large samples. We count the human scores because PPI++ with a useless judge is the classical estimate from the human scores alone (Angelopoulos et al., 2023, Section 2.2), and the intervals must then be the same as those of `leaderboard(human_scores)`.

Before trusting a judge at all, check that the humans agree with each other (`alpha`, with `alpha_confidence_interval` for [its interval](alpha.md#confidence-interval)) and that the judge can replace them (`judge_check`, after [Calderon et al., 2025](https://aclanthology.org/2025.acl-long.782/)). The [Same Words](case-studies/same-words.ipynb) case study does both.

## What to Report

- The score with its interval, and the rank interval, for every model.
- Whether the rank intervals are simultaneous.
- The clusters, or why there are none.
- The number of items or comparisons per model, and how missing results were counted.
