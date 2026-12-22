# Choosing a Pairwise Method

All the pairwise methods take the same input: who was compared with whom, and who won. They differ in what they assume and in what they can tell you about uncertainty.

| Method | What it assumes | Order of votes matters | Intervals | Use it for |
|---|---|:---:|---|---|
| `bradley_terry` | P(i beats j) = s{sub}`i` / (s{sub}`i` + s{sub}`j`) | no | closed form, or bootstrap | the default |
| `newman` | Bradley–Terry with a tie parameter | no | closed form, or bootstrap | data with many ties |
| `elo` | ratings drift as games are played | yes | bootstrap | streams of games, where recency matters |
| `counting` | nothing: the number of wins | no | bootstrap | a baseline |
| `average_win_rate` | nothing: the mean win rate over the opponents met | no | bootstrap | a baseline |
| `eigen`, `pagerank` | beating strong opponents counts more | no | bootstrap | graphs of comparisons, such as tournaments |

## Start with Bradley–Terry

The Bradley–Terry model ([Bradley and Terry, 1952](https://doi.org/10.2307/2334029)) gives every model a strength and the probability that one beats another. Its scores are maximum-likelihood estimates, so they do not depend on the order of the votes, and their covariance has a closed form: `covariance` gives it, and `rank_intervals` turns it into ranks you can report. Evalica fits it with the iteration of [Newman (2023)](https://jmlr.org/papers/v24/22-1086.html), which converges in a few iterations on real data: 9 on the 6,124 WebDev Arena votes in the [case study](case-studies/webdev-arena.ipynb).

Chatbot Arena switched from Elo to Bradley–Terry for these reasons ([LMSYS, 2023](https://lmsys.org/blog/2023-12-07-leaderboard/)), and the Arena leaderboards still use it.

A tie counts as half a win for each side; change `win_weight` and `tie_weight` to count it otherwise. `newman` estimates how likely ties are instead of fixing their weight. This is the model of [Davidson (1970)](https://doi.org/10.1080/01621459.1970.10481082), and `covariance` takes it too: the uncertainty of the tie parameter is part of the result, and without ties, the covariance is the one of Bradley–Terry.

## When Elo Is Right, and When It Is Not

Elo updates the ratings after every game, so the last games weigh more than the first. That is the point for chess players, whose skill changes. A model does not change between votes, and then Elo's dependence on the order is noise: shuffling the same votes changes the ranks ([Boubdir et al., 2023](https://aclanthology.org/2023.gem-1.28/)). In the [WebDev Arena case study](case-studies/webdev-arena.ipynb), Elo puts the 5th model by Bradley–Terry first, and five shuffles of the same votes move the ranks below it. Use Elo for a stream of games, and set its `k` for how fast the ratings should move.

## Baselines and Graphs

`counting` and `average_win_rate` are easy to explain, but a model that met only weak opponents looks strong. They are a sanity check: if they disagree a lot with Bradley–Terry, look at who was paired with whom.

`eigen` ([Bonacich, 1987](https://doi.org/10.1086/228631)) and `pagerank` ([Brin and Page, 1998](https://doi.org/10.1016/S0169-7552(98)00110-X)) score a model by the scores of the models it beat. They give no probability of winning.

## Getting Intervals for Any Method

`covariance(method, xs, ys, winners, clusters=...)` is the quick way for `bradley_terry` and `newman`: pass its `scores` and `cov` to `rank_intervals`. The other methods have no closed form in Evalica, and `covariance` rejects them.

`bootstrap(method, xs, ys, winners, clusters=...)` resamples the comparisons, or whole clusters of them, and refits the method. Pass its `distribution` to `rank_intervals(..., draws=...)` to get ranks that hold for all models at once. See [Reading a Leaderboard](uncertainty.md).

`rank_intervals` works with differences, but Bradley–Terry and Newman compare models by the ratios of their scores. For these methods, pass the logarithms of both the scores and the draws.
