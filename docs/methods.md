# Choosing a Pairwise Method

All the pairwise methods take the same input: who was compared with whom, and who won. They differ in what they assume and in what they can tell you about uncertainty. [Statistical Foundations](foundations.md) says why each is right, and when it is not. The reference lists every option of [`bradley_terry` and `newman`](bradley-terry.md), [`elo`](elo.md), [`counting` and `average_win_rate`](counting.md), [`eigen` and `pagerank`](linalg.md), and [`covariance` and `bootstrap`](covariance.md). The examples without tabs are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options.

| Method | What it assumes | Order of votes matters | Intervals | Use it for |
|---|---|:---:|---|---|
| `bradley_terry` | P(i beats j) = s{sub}`i` / (s{sub}`i` + s{sub}`j`) | no | closed form, or bootstrap | the default |
| `newman` | Bradley–Terry with a tie parameter | no | closed form, or bootstrap | data with many ties |
| `elo` | ratings drift as games are played | yes | bootstrap | streams of games, where recency matters |
| `counting` | every model was shown equally often | no | closed form, or bootstrap | a baseline |
| `average_win_rate` | every model met the same opponents | no | bootstrap, with [many votes per pair](uncertainty.md#few-comparisons) | a baseline |
| `eigen`, `pagerank` | beating strong opponents counts more, and every model has about as many votes | no | closed form, or bootstrap | graphs of comparisons, such as tournaments |

## Start with Bradley–Terry

The Bradley–Terry model ([Bradley and Terry, 1952](https://doi.org/10.2307/2334029)) gives every model a strength and the probability that one beats another. Its scores are maximum-likelihood estimates, so they do not depend on the order of the votes, and their covariance has a closed form: `covariance` gives it, and `rank_intervals` turns it into ranks you can report. Evalica fits it with the iteration of [Newman (2023)](https://jmlr.org/papers/v24/22-1086.html), which converges in a few iterations on real data: 8 on the 6,124 WebDev Arena votes in the [case study](case-studies/webdev-arena.ipynb). It stops when no log-score moves by the `tolerance`, 10{sup}`−6`, or more, so a small score is as exact as a large one. The more weakly the models are linked, the more iterations it needs, up to a few thousand; the limit is 10,000, as in [choix](https://choix.lum.li/en/latest/api.html), and reaching it raises a `ConvergenceWarning`.

Chatbot Arena switched from Elo to Bradley–Terry for these reasons ([LMSYS, 2023](https://lmsys.org/blog/2023-12-07-leaderboard/)), and the Arena leaderboards still use it.

A tie counts as half a win for each side; change `win_weight` and `tie_weight` to count it otherwise. `newman` estimates how likely ties are instead of fixing their weight. This is the model of [Davidson (1970)](https://doi.org/10.1080/01621459.1970.10481082), and `covariance` takes it too: the uncertainty of the tie parameter is part of the result, and without ties, the covariance is the one of Bradley–Terry.

The tie parameter exists only when the votes contradict each other more often than they tie: follow each win from the winner to the loser and each tie either way, and some cycle must have more wins than ties. Otherwise, more ties and larger differences always fit the votes better, so no estimate is the best ([Albert and Anderson, 1984](https://doi.org/10.1093/biomet/71.1.1)), and `newman` raises `ScoresUndefinedError`. This happens with few votes, for example when one model won once, tied once and never lost, where `bradley_terry` still has scores:

```pycon
>>> import evalica
>>> from evalica import Winner
>>> votes = (["a", "a"], ["b", "b"], [Winner.X, Winner.Draw])
>>> evalica.newman(*votes)
Traceback (most recent call last):
    ...
evalica._errors.ScoresUndefinedError: the tie parameter does not exist because no cycle of results has more wins than ties; use bradley_terry
>>> evalica.bradley_terry(*votes).scores.round(2).to_dict()
{'a': 1.73, 'b': 0.58}

```

Both methods place two groups of models relative to each other only by the votes between the groups. When these are less than 0.001% of the votes of the smaller group, the iterations would stop before they find its place, so the methods raise `ScoresUndefinedError` and name the groups: collect more votes between them, or rank each group alone.

## When Elo Is Right, and When It Is Not

Elo updates the ratings after every game, so the last games weigh more than the first. That is the point for chess players, whose skill changes. A model does not change between votes, and then Elo's dependence on the order is noise: shuffling the same votes changes the ranks ([Boubdir et al., 2023](https://aclanthology.org/2023.gem-1.28/)). In the [WebDev Arena case study](case-studies/webdev-arena.ipynb), Elo puts the 5th model by Bradley–Terry first, and five shuffles of the same votes move the ranks below it. Use Elo for a stream of games, and set its `k` for how fast the ratings should move.

### A New Model

A new model starts with the average rating and needs time to climb. Its interval does not know this: it tells how much the rating varies, not how far it still has to go. `pagerank` has the same problem for another reason, as its scores grow with the number of votes. Here, four models have 4,000 votes, and a fifth, which is the best, joins with 20 or 1,000. How often is it called clearly worse than some other model?

```pycon
>>> import warnings
>>> import numpy as np
>>> from scipy.special import expit
>>> from evalica import Winner, bootstrap, bradley_terry, covariance, elo, pagerank, rank_intervals
>>> rng = np.random.default_rng(0)
>>> strengths = np.array([0, 1, 2, 3, 3.5])
>>> def wrongly_worse(new_votes):
...     claims = {"elo": 0, "pagerank": 0, "bradley_terry": 0}
...     for _ in range(20):
...         xs = np.append(rng.integers(0, 4, 4000), np.full(new_votes, 4))
...         ys = np.append((xs[:4000] + rng.integers(1, 4, 4000)) % 4, rng.integers(0, 4, new_votes))
...         votes = rng.permutation(len(xs))  # the new model plays among the others
...         xs, ys = xs[votes], ys[votes]
...         winners = np.where(rng.random(len(xs)) < expit(strengths[xs] - strengths[ys]), Winner.X, Winner.Y)
...         results = {
...             "elo": bootstrap(elo, xs, ys, winners, n_resamples=200, random_state=0),
...             "pagerank": covariance(pagerank, xs, ys, winners),
...             "bradley_terry": covariance(bradley_terry, xs, ys, winners, smoothing=0.01),
...         }
...         for name, result in results.items():
...             claims[name] += int(rank_intervals(result).rank_low[4] > 1)
...     return {name: count / 20 for name, count in claims.items()}
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     {new_votes: wrongly_worse(new_votes) for new_votes in [20, 1000]}
{20: {'elo': 1.0, 'pagerank': 1.0, 'bradley_terry': 0.0}, 1000: {'elo': 0.0, 'pagerank': 1.0, 'bradley_terry': 0.0}}

```

With `k=4`, the default, Elo needs hundreds of votes to find the place of a model; a larger `k` is faster and noisier. Bradley–Terry has no such delay: its interval for the new model is wide and contains the truth.

## Baselines and Graphs

`counting` and `average_win_rate` are easy to explain, but a model that met only weak opponents looks strong. They are a sanity check: if they disagree a lot with Bradley–Terry, look at who was paired with whom.

`eigen` ([Bonacich, 1987](https://doi.org/10.1086/228631)) and `pagerank` ([Brin and Page, 1998](https://doi.org/10.1016/S0169-7552(98)00110-X)) score a model by the scores of the models it beat. They give no probability of winning. Their scores also grow with the number of votes: a new model with few votes comes last, however good it is, and its rank interval [says so with confidence](#a-new-model). The intervals measure the noise in the votes, not this. Use them when every model has about the same number of votes; otherwise, use Bradley–Terry.

The scores of `counting` grow with the number of votes too, as they are sums. So these three methods warn when some model has less than half of the votes of another. It is a rule of thumb: with half of the votes, a model that wins all of them has as many wins as one that wins every second.

## Getting Intervals for Any Method

Every method goes through the same three steps:

| Step | Function |
|---|---|
| Score the models | `bradley_terry`, `newman`, `eigen`, `pagerank`, `elo`, `counting` or `average_win_rate` |
| Measure how uncertain the scores are | `covariance(method, ...)`, in closed form, for any method except `average_win_rate` and `elo`; `bootstrap(method, ...)`, by resampling, for any method |
| Rank the models | `rank_intervals(result)` |

`covariance` and `bootstrap` score the models themselves, take the comparisons that belong together as `clusters=`, and give a result that goes into `rank_intervals` as it is:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> from evalica import Winner, bradley_terry, covariance, rank_intervals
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

```
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{BradleyTerry, Comparisons, Method, Winner, covariance::covariance, leaderboard::rank_covariance};

fn main() -> Result<(), evalica::Error> {
    let models = ["a", "b", "c"];
    let xs = [0, 0, 1, 1, 2, 0, 2, 1].repeat(30);
    let ys = [1, 2, 2, 0, 0, 1, 1, 2].repeat(30);
    let (x, y, draw) = (Winner::X, Winner::Y, Winner::Draw);
    let winners = [x, y, x, y, y, x, draw, x].repeat(30);

    let comparisons = Comparisons::new(&xs, &ys, &winners, models.len());
    let clusters: Vec<usize> = (0..xs.len()).collect(); // every comparison is its own cluster
    let result = covariance(&Method::from(BradleyTerry::default()), &comparisons, &clusters)?;

    // n_clusters, confidence_level, simultaneous
    let board = rank_covariance(&result.scores.view(), &result.cov.view(), Some(&result.n_clusters), 0.95, true)?;

    for (i, model) in models.iter().enumerate() {
        println!("{model} {} {}", 1 + board.ranks.n_better[i], models.len() - board.ranks.n_worse[i]);
    }
    // a 1 1
    // b 2 2
    // c 3 3

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { Method, Winner, covariance } = require("evalica");

const models = ["a", "b", "c"];
const repeat = (values) => Array(30).fill(values).flat();
const xs = repeat([0, 0, 1, 1, 2, 0, 2, 1]);
const ys = repeat([1, 2, 2, 0, 0, 1, 1, 2]);
const { X, Y, Draw } = Winner;
const winners = repeat([X, Y, X, Y, Y, X, Draw, X]);

const result = covariance(Method.bradleyTerry(), xs, ys, winners, models.length).rankIntervals();

models.forEach((model, i) => console.log(model, result.rankLow[i], result.rankHigh[i]));
// a 1 1
// b 2 2
// c 3 3
```
:::
::::

`bootstrap` gives the same ranks here:

```pycon
>>> from evalica import bootstrap
>>> resampled = bootstrap(bradley_terry, xs, ys, winners, random_state=0)
>>> rank_intervals(resampled).to_frame()[["rank_low", "rank_high"]]
   rank_low  rank_high
a         1          1
b         2          2
c         3          3

```

For Bradley–Terry and Newman, the closed form is the sandwich covariance of a maximum-likelihood estimate. It uses what the votes did rather than what the model expects of them. So when the model is wrong, for example when three models beat each other in a circle, the standard errors are still right for the scores that the method finds ([White, 1982](https://doi.org/10.2307/1912526)). But these scores then depend on [which pairs met how often](foundations.md#bradleyterry-and-newman), and votes on the same prompt need [clusters](uncertainty.md#dependent-items). For Bradley–Terry, it takes a few lines:

```pycon
>>> import numpy as np
>>> models = closed_form.scores.index
>>> sides = np.array([[(x == m) - (y == m) for m in models] for x, y in zip(xs, ys)], dtype=float)
>>> won = np.select([[w == X for w in winners], [w == Y for w in winners]], [1.0, 0.0], 0.5)
>>> p = 1 / (1 + np.exp(-sides @ closed_form.scores))
>>> bread = np.linalg.pinv(sides.T @ (sides * (p * (1 - p))[:, None]))  # the inverse of the information
>>> effects = (won - p)[:, None] * sides @ bread  # of every vote on the log-scores
>>> n = len(xs)
>>> bool(np.allclose(n / (n - 1) * effects.T @ effects, closed_form.cov))
True

```

With clusters, the effects are summed within them first, and n is the number of clusters. The other methods have no likelihood, so `covariance` sums how much each vote moves the scores, to first order. This is the infinitesimal jackknife, also known as the delta method ([Efron, 1981](https://doi.org/10.1093/biomet/68.3.589)), and with many votes it agrees with the bootstrap; the [WebDev Arena case study](case-studies/webdev-arena.ipynb) compares the two for every method. It sums the votes within clusters as the R package [survey](https://cran.r-project.org/package=survey) does. The same can be had, slowly, by changing the weight of each vote a little; here for PageRank:

```pycon
>>> from evalica import pagerank
>>> step = 1e-4 * np.eye(n)
>>> def scores(weights):
...     return pagerank(xs, ys, winners, weights=weights, tolerance=1e-14).scores[models].to_numpy()
>>> effects = np.array([(scores(1 + step[i]) - scores(1 - step[i])) / 2e-4 for i in range(n)])
>>> closed_form = covariance(pagerank, xs, ys, winners, tolerance=1e-14).cov.loc[models, models]
>>> bool(np.allclose(n / (n - 1) * effects.T @ effects, closed_form, rtol=1e-4))
True

```

The derivatives themselves have closed forms. For `eigen`, the derivatives are those of the leading eigenvector ([Fercoq, 2014](https://doi.org/10.1016/j.apnum.2012.12.006), Proposition 6), and for `pagerank`, those of its linear system ([Langville and Meyer, 2004](https://doi.org/10.1080/15427951.2004.10129091), Eq. 5.2). The first order is not enough when a few comparisons outweigh all the others, and far from enough for `average_win_rate`, where a pair of models with one vote would seem certain, and `elo` depends on the order of the votes. `covariance` takes neither: use `bootstrap`, and read [Few Comparisons](uncertainty.md#few-comparisons).

The scores of `counting` are sums, so a model that was shown more often has a higher score, and the uncertainty includes how often each model was shown.

The ranks hold for all the models at once; see [Reading a Leaderboard](uncertainty.md). They come from the differences between the scores. Bradley–Terry and Newman compare models by the ratios of their scores, so `rank_intervals` takes the logarithms of their results, and its `score`, `low` and `high` are log-scores. When you pass your own `scores` with `cov=`, `draws=` or `stderr=`, take the logarithms yourself.
