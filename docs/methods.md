# Choosing a Pairwise Method

All the pairwise methods take the same input: who was compared with whom, and who won. They differ in what they assume and in what they can tell you about uncertainty.

| Method | What it assumes | Order of votes matters | Intervals | Use it for |
|---|---|:---:|---|---|
| `bradley_terry` | P(i beats j) = s{sub}`i` / (s{sub}`i` + s{sub}`j`) | no | closed form, or bootstrap | the default |
| `newman` | Bradley–Terry with a tie parameter | no | closed form, or bootstrap | data with many ties |
| `elo` | ratings drift as games are played | yes | bootstrap | streams of games, where recency matters |
| `counting` | nothing: the number of wins | no | closed form, or bootstrap | a baseline |
| `average_win_rate` | nothing: the mean win rate over the opponents met | no | bootstrap, or closed form with many votes per pair | a baseline |
| `eigen`, `pagerank` | beating strong opponents counts more | no | closed form, or bootstrap | graphs of comparisons, such as tournaments |

## Start with Bradley–Terry

The Bradley–Terry model ([Bradley and Terry, 1952](https://doi.org/10.2307/2334029)) gives every model a strength and the probability that one beats another. Its scores are maximum-likelihood estimates, so they do not depend on the order of the votes, and their covariance has a closed form: `covariance` gives it, and `rank_intervals` turns it into ranks you can report. Evalica fits it with the iteration of [Newman (2023)](https://jmlr.org/papers/v24/22-1086.html), which converges in a few iterations on real data: 9 on the 6,124 WebDev Arena votes in the [case study](case-studies/webdev-arena.ipynb).

Chatbot Arena switched from Elo to Bradley–Terry for these reasons ([LMSYS, 2023](https://lmsys.org/blog/2023-12-07-leaderboard/)), and the Arena leaderboards still use it.

A tie counts as half a win for each side; change `win_weight` and `tie_weight` to count it otherwise. `newman` estimates how likely ties are instead of fixing their weight. This is the model of [Davidson (1970)](https://doi.org/10.1080/01621459.1970.10481082), and `covariance` takes it too: the uncertainty of the tie parameter is part of the result, and without ties, the covariance is the one of Bradley–Terry.

Both methods place two groups of models relative to each other only by the votes between the groups. When these are less than 0.001% of the votes of the smaller group, the iterations would stop before they find its place, so the methods raise `ScoresUndefinedError` and name the groups: collect more votes between them, or rank each group alone.

## When Elo Is Right, and When It Is Not

Elo updates the ratings after every game, so the last games weigh more than the first. That is the point for chess players, whose skill changes. A model does not change between votes, and then Elo's dependence on the order is noise: shuffling the same votes changes the ranks ([Boubdir et al., 2023](https://aclanthology.org/2023.gem-1.28/)). In the [WebDev Arena case study](case-studies/webdev-arena.ipynb), Elo puts the 5th model by Bradley–Terry first, and five shuffles of the same votes move the ranks below it. Use Elo for a stream of games, and set its `k` for how fast the ratings should move.

## Baselines and Graphs

`counting` and `average_win_rate` are easy to explain, but a model that met only weak opponents looks strong. They are a sanity check: if they disagree a lot with Bradley–Terry, look at who was paired with whom.

`eigen` ([Bonacich, 1987](https://doi.org/10.1086/228631)) and `pagerank` ([Brin and Page, 1998](https://doi.org/10.1016/S0169-7552(98)00110-X)) score a model by the scores of the models it beat. They give no probability of winning. Their scores also grow with the number of votes: in an arena with equally good models, a new one with few votes comes last, and its rank interval says so with confidence. The intervals measure the noise in the votes, not this. Use them when every model has about the same number of votes; otherwise, use Bradley–Terry.

## Getting Intervals for Any Method

Every method goes through the same three steps:

| Step | Function |
|---|---|
| Score the models | `bradley_terry`, `newman`, `eigen`, `pagerank`, `elo`, `counting` or `average_win_rate` |
| Measure how uncertain the scores are | `covariance(method, ...)`, in closed form, for any method except `elo`; `bootstrap(method, ...)`, by resampling, for any method |
| Rank the models | `rank_intervals(result)` |

`covariance` and `bootstrap` score the models themselves, take the comparisons that belong together as `clusters=`, and give a result that goes into `rank_intervals` as it is:

```pycon
>>> from evalica import Winner, bootstrap, bradley_terry, covariance, rank_intervals
>>> xs = ["a", "a", "b", "b", "c", "a", "c", "b"] * 30
>>> ys = ["b", "c", "c", "a", "a", "b", "b", "c"] * 30
>>> X, Y, Draw = Winner.X, Winner.Y, Winner.Draw
>>> winners = [X, Y, X, Y, Y, X, Draw, X] * 30
>>> closed_form = covariance(bradley_terry, xs, ys, winners)
>>> rank_intervals(closed_form).to_frame()[["rank_low", "rank_high"]]
   rank_low  rank_high
a         1          1
b         2          2
c         3          3
>>> resampled = bootstrap(bradley_terry, xs, ys, winners, random_state=0)
>>> rank_intervals(resampled).to_frame()[["rank_low", "rank_high"]]
   rank_low  rank_high
a         1          1
b         2          2
c         3          3

```

For Bradley–Terry and Newman, the closed form is the sandwich covariance of a maximum-likelihood estimate. The other methods have no likelihood, so `covariance` sums how much each vote moves the scores, to first order. This is the infinitesimal jackknife, also known as the delta method ([Efron, 1981](https://doi.org/10.1093/biomet/68.3.589)), and with many votes it agrees with the bootstrap; the [WebDev Arena case study](case-studies/webdev-arena.ipynb) compares the two for every method. It sums the votes within clusters as the R package [survey](https://cran.r-project.org/package=survey) does. For `eigen`, the derivatives are those of the leading eigenvector ([Fercoq, 2014](https://doi.org/10.1016/j.apnum.2012.12.006), Proposition 6), and for `pagerank`, those of its linear system ([Langville and Meyer, 2004](https://doi.org/10.1080/15427951.2004.10129091), Eq. 5.2). For `average_win_rate`, the covariance is corrected for pairs of models with few votes; see [Few Comparisons](uncertainty.md#few-comparisons). `elo` has no closed form here, as its ratings depend on the order of the votes.

The scores of `counting` are sums, so a model that was shown more often has a higher score, and the uncertainty includes how often each model was shown.

The ranks hold for all the models at once; see [Reading a Leaderboard](uncertainty.md). They come from the differences between the scores. Bradley–Terry and Newman compare models by the ratios of their scores, so `rank_intervals` takes the logarithms of their results, and its `score`, `low` and `high` are log-scores. When you pass your own `scores` with `cov=`, `draws=` or `stderr=`, take the logarithms yourself.
