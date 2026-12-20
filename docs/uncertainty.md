# Reading a Leaderboard

A leaderboard is a set of estimates. This page explains what Evalica's intervals mean, what they assume, and where they break. The [how-to guide](guide.md) shows the code.

## Score Intervals and Rank Intervals

`low` and `high` bound a model's score. `rank_low` and `rank_high` bound its place in the leaderboard. Two models can have overlapping score intervals and still be clearly apart, because their scores are correlated when they share items; the rank intervals look at the differences directly ([Mogstad et al., 2024](https://doi.org/10.1093/restud/rdad006)). On [SWE-bench](case-studies/swe-bench.ipynb), the per-item results settle 25 pairs of models where the standard errors alone settle 12. A model is clearly better than another when their difference stays positive in confidence intervals for all the differences at once; `rank_low` is one plus the number of models clearly better than it.

`tied_with_leader` marks the models whose rank interval includes 1. Report them as a group, not as first, second and third.

## All at Once or One at a Time

By default, the rank intervals hold for all the models at once: with 95% confidence, every model is within its interval. This is the right reading for a published table, where readers compare any rows they like. Pass `simultaneous=False` when you care about one model only, such as your own; its interval is then narrower. On the [WebDev Arena](case-studies/webdev-arena.ipynb) votes, 17 models are tied with the leader at once, but 12 when each is looked at alone.

## Dependent Items

The intervals assume that the items, or the votes, are independent. They are not when several questions share a passage or a repository, or when one user casts many votes. Pass the shared unit as a cluster: a `cluster` column to `leaderboard`, `clusters=` to `bradley_terry_covariance` and `bootstrap`. The intervals then account for the dependence.

Clustered intervals need many clusters. With fewer than about 30, they come out too narrow ([Cameron and Miller, 2015](https://doi.org/10.3368/jhr.50.2.317)), and `leaderboard` warns. The [SWE-bench](case-studies/swe-bench.ipynb) issues come from 12 repositories, too few to cluster on, so the case study reports the unclustered intervals and says so.

## Few Comparisons

`bradley_terry_covariance` is a sandwich estimator: correct for many comparisons, too small for few ([Kauermann and Carroll, 2001](https://doi.org/10.1198/016214501753382309)). A model with a handful of votes gets an interval that looks reasonable and means nothing; in the [WebDev Arena](case-studies/webdev-arena.ipynb) data, one model has a single vote. Count the comparisons of every model before reading its interval.

## Missing Results

`leaderboard` averages each model over the items it has, and reports the share it lacks as `missing`. A model that ran only on the easy items then looks better than it is. Decide before ranking whether a missing result is a failure, and fill it with zero if so. The [SWE-bench](case-studies/swe-bench.ipynb) case study shows both readings.

## Judges

An LLM judge is cheap and biased: it can prefer longer answers or answers from its own family ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)). Pass human scores on a random subset of the items as `human` to `leaderboard`, and the scores are corrected with prediction-powered inference ([Angelopoulos et al., 2023](https://arxiv.org/abs/2311.01453)): they are unbiased whatever the judge, and a better judge gives narrower intervals. The subset must be random. Labelling only the hard items breaks the guarantee, and no code can detect that. Intervals measure sampling noise for a given judge, not whether the judge is right: in the [Same Words](case-studies/same-words.ipynb) case study, people prefer the longer answer 61.8% of the time, and the interval of an AI rater alone, from 37.3% to 53.6%, excludes them.

Before trusting a judge at all, check that the humans agree with each other (`alpha`) and that the judge can replace them (`judge_check`, after [Calderon et al., 2025](https://aclanthology.org/2025.acl-long.782/)). The [Same Words](case-studies/same-words.ipynb) case study does both.

## What to Report

- The score with its interval, and the rank interval, for every model.
- Whether the rank intervals are simultaneous.
- The clusters, or why there are none.
- The number of items or comparisons per model, and how missing results were counted.
