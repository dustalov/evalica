# Moving to Evalica

You keep your data and your scores, and learn how far to trust the ranking. This page shows the code before and after for popular Python tools. The scores were compared in December 2026.

**What you gain:**

- **Ranks you can defend.** `rank_intervals` says which ranks each model could have, for all models at once, and which models are tied with the leader.
- **Intervals for related votes.** Votes of the same user or on the same prompt depend on each other. Pass the user or the prompt as `clusters`, and the intervals allow for it.
- **Answers at once.** The intervals have a closed form, so there is no need to resample.
- **Clear errors and warnings.** Evalica tells when an outcome is unknown, when a score does not exist, and when there are too few data for an interval.
- **One small package.** It needs only NumPy, pandas and SciPy, and the same methods run in [Rust and JavaScript](languages.md).

| From | To |
|---|---|
| [Chatbot Arena notebook, FastChat](#from-the-chatbot-arena-notebook-and-fastchat): `compute_mle_elo`, `compute_bt` | `covariance(bradley_terry, ...)` |
| [Arena-Rank](#from-arena-rank): `compute_ratings_and_cis` | `covariance`, then `rank_intervals` |
| [OpenSkill, TrueSkill](#from-openskill-and-trueskill): a loop over `rate` | `covariance`, then `rank_intervals` |
| [choix](#from-choix): `ilsr_pairwise`, `mm_pairwise` | `bradley_terry` |
| [Crowd-Kit](#from-crowd-kit): `BradleyTerry` | `bradley_terry` |
| [krippendorff, NLTK, simpledorff, irrCAC](#from-krippendorff-nltk-simpledorff-and-irrcac) | `alpha_confidence_interval` |
| [ppi-python](#from-ppi-python): `ppi_mean_ci` | `leaderboard(..., human=...)` |

## From the Chatbot Arena Notebook and FastChat

Many projects copy `compute_mle_elo` from the [notebook of Chatbot Arena](https://colab.research.google.com/drive/1KdwokPjirkTmpO_P1WByFNFiqxWQquwH): it builds a design matrix, doubles the rows to count ties, fits a logistic regression, and repeats this 100 times for the intervals. Evalica takes the same three columns:

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> from evalica import Winner, bradley_terry, covariance, rank_intervals
>>> votes = pd.DataFrame(
...     [
...         ("pizza", "burger", "model_a"),
...         ("pizza", "sushi", "model_b"),
...         ("burger", "sushi", "model_a"),
...         ("burger", "pizza", "model_b"),
...         ("sushi", "pizza", "model_b"),
...         ("pizza", "burger", "model_a"),
...         ("sushi", "burger", "tie"),
...         ("burger", "sushi", "model_a"),
...     ]
...     * 30,
...     columns=["model_a", "model_b", "winner"],
... )
>>> outcomes = {
...     "model_a": Winner.X,
...     "model_b": Winner.Y,
...     "tie": Winner.Draw,
...     "both_bad": Winner.Draw,
... }
>>> winners = votes["winner"].map(outcomes)
>>> fit = covariance(bradley_terry, votes["model_a"], votes["model_b"], winners)
>>> board = rank_intervals(fit).to_frame()
>>> ratings = ["score", "low", "high"]
>>> board[ratings] = 400 / np.log(10) * board[ratings] + 1000
>>> board.drop(columns="missing").round(1)
         score     low    high  rank_low  rank_high  tied_with_leader
pizza   1167.1  1113.8  1220.4         1          1              True
burger   954.0   930.6   977.4         2          2             False
sushi    878.8   828.8   928.8         3          3             False

```

The ratings are those of the notebook. The scores of Evalica are natural logarithms, and the line before the last puts them on the Elo scale with a mean of 1000. To give one model a fixed rating, as FastChat does, add the same number to every rating.

It is fast, too. On the [135,634 votes](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) that Arena released in 2025, `covariance` takes 0.3 seconds on a machine with four cores, instead of almost three minutes for the 100 fits.

The online ratings of FastChat, `compute_elo`, are `elo` with the same defaults.

## From Arena-Rank

[Arena-Rank](https://github.com/Arena-OSS/arena-rank) fits the same model with the same kind of covariance. This is the example of its documentation:

```python
from arena_rank.models.bradley_terry import BradleyTerry
from arena_rank.utils.data_utils import PairDataset

dataset = PairDataset.from_pandas(votes)
model = BradleyTerry(n_competitors=len(dataset.competitors))
results = model.compute_ratings_and_cis(dataset, significance_level=0.05)
```

And in Evalica, now with the session of each vote as its cluster:

```python
fit = covariance(
    bradley_terry,
    votes["model_a"],
    votes["model_b"],
    winners,
    clusters=votes["evaluation_session_id"],
)
board = rank_intervals(fit)
```

On the 135,634 votes above, both give the same ratings, to a tenth of a point and up to a constant. Evalica adds the answers to three questions:

- **Who is first?** The highest rating is that of gemini-2.5-pro, but 53 models make 1,378 pairs, and some pairs differ by chance. `rank_intervals` allows for this: four models could be first, as the [Style Control](case-studies/style-control.ipynb) case study shows.
- **Which models need more votes?** One of these four has only two votes. Evalica warns about it, and the rank interval says it plainly: anything from 1 to 53.
- **Do ties matter?** Replace `bradley_terry` with `newman`, which estimates how likely a tie is.

Style-controlled leaderboards get rank intervals, too: fit the regression with any library, such as statsmodels, JAX or PyTorch, and pass its scores and their covariance to `rank_intervals`. The same case study shows how with statsmodels, and first reproduces the style coefficients that Arena published.

## From OpenSkill and TrueSkill

[OpenSkill](https://github.com/vivekjoshy/openskill.py) and [TrueSkill](https://trueskill.org/) rate players whose skill changes, one game at a time:

```python
from openskill.models import PlackettLuce

model = PlackettLuce()
ratings = {name: model.rating(name=name) for name in names}

for winner, loser in games:
    teams = [[ratings[winner]], [ratings[loser]]]
    [[ratings[winner]], [ratings[loser]]] = model.rate(teams)
```

An AI model stays the same between votes, so its rank should not depend on their order. `bradley_terry` uses all the votes at once and needs no loop:

```pycon
>>> games = [
...     ("pizza", "burger"),
...     ("burger", "sushi"),
...     ("sushi", "pizza"),
...     ("pizza", "sushi"),
... ] * 20
>>> winners, losers = zip(*games)
>>> fit = covariance(bradley_terry, winners, losers, [Winner.X] * len(games))
>>> rank_intervals(fit).to_frame()[["rank_low", "rank_high", "tied_with_leader"]]
        rank_low  rank_high  tied_with_leader
pizza          1          2              True
burger         1          3              True
sushi          2          3             False

```

Instead of `mu - 3 * sigma`, report the ranks. If recent games must weigh more, use [`elo`](methods.md#when-elo-is-right-and-when-it-is-not). For matchmaking, teams and games of many players, OpenSkill and TrueSkill are the right tools.

## From choix

[choix](https://github.com/lucasmaystre/choix) takes numbered pairs of a winner and a loser. `zip` turns them into the two columns of Evalica, and names work as well as numbers:

```python
params = choix.ilsr_pairwise(3, data)
```

```pycon
>>> data = [(0, 1), (2, 0), (1, 2), (0, 1), (0, 2), (0, 1), (1, 2)] * 20
>>> winners, losers = zip(*data)
>>> fit = covariance(bradley_terry, winners, losers, [Winner.X] * len(data))
>>> fit.scores.round(3)
0    0.981
1   -0.191
2   -0.790
Name: bradley_terry, dtype: float64

```

These are the parameters of choix, and `fit` already has what `rank_intervals` needs. You can now also count ties. `alpha` of `choix.mm_pairwise` is `smoothing` here. For rankings of three or more items, choix is the right tool.

## From Crowd-Kit

[Crowd-Kit](https://github.com/Toloka/crowd-kit) names the winner in the column `label`:

```python
from crowdkit.aggregation import BradleyTerry

scores = BradleyTerry(n_iter=100, tol=0).fit_predict(df)
```

Compare this column with the left one, and divide by the sum to get the scores of Crowd-Kit:

```pycon
>>> df = pd.DataFrame(
...     [
...         ("item1", "item2", "item1"),
...         ("item3", "item2", "item2"),
...         ("item3", "item1", "item3"),
...         ("item1", "item3", "item1"),
...     ],
...     columns=["left", "right", "label"],
... )
>>> winners = np.where(df["label"] == df["left"], Winner.X, Winner.Y)
>>> scores = bradley_terry(df["left"], df["right"], winners).scores
>>> (scores / scores.sum()).round(3)
item1    0.479
item2    0.315
item3    0.207
Name: bradley_terry, dtype: float64

```

You can now also count ties and get rank intervals. The two work well together: Crowd-Kit finds the true labels in the answers of a crowd, with Dawid–Skene and many other methods, and Evalica ranks with them.

## From krippendorff, NLTK, simpledorff and irrCAC

All of them compute Krippendorff's alpha, and `alpha` returns the same number. `alpha_confidence_interval` adds what a paper should report with it, also when the items are [related](agreement.md#related-units):

```pycon
>>> from evalica import alpha_confidence_interval
>>> rng = np.random.default_rng(0)
>>> truth = rng.integers(1, 6, 200)
>>> long = pd.DataFrame(
...     [
...         (coder, item, label if rng.random() < 0.8 else rng.integers(1, 6))
...         for coder in ["ann", "bob", "cat"]
...         for item, label in enumerate(truth)
...     ],
...     columns=["coder", "item", "label"],
... )
>>> ratings = long.pivot(index="coder", columns="item", values="label")
>>> result = alpha_confidence_interval(ratings, distance="ordinal")
>>> print(f"{result.alpha:.2f}, 95% interval from {result.low:.2f} to {result.high:.2f}")
0.63, 95% interval from 0.52 to 0.71

```

| From | Your data | Your distance |
|---|---|---|
| [krippendorff](https://github.com/pln-fing-udelar/fast-krippendorff) | as it is; instead of `value_domain`, [number the words](agreement.md) in their order | `level_of_measurement` is `distance`; its default is `"interval"`, ours is `"nominal"` |
| [NLTK](https://www.nltk.org/) | triples; `pivot` them as above | `binary_distance` is `"nominal"`, `interval_distance` is `"interval"`, and `masi_distance` or your own function works as it is |
| [simpledorff](https://github.com/LightTag/simpledorff) | long; `pivot` it as above | the default is `"nominal"` |
| [irrCAC](https://github.com/afergadis/irrCAC) | raters in columns; transpose it with `.T` | `identity` is `"nominal"`, `quadratic` is `"interval"`, `ratio` is `"ratio"` |

## From ppi-python

[ppi-python](https://github.com/aangelopoulos/ppi_py) corrects the scores of a judge with a few human ones, given as three aligned arrays for one mean:

```python
from ppi_py import ppi_mean_ci

ppi_mean_ci(human, judge_on_the_same_items, judge_on_other_items, alpha=0.05)
```

`leaderboard` takes two tables, matches the items itself, and ranks all the models:

```pycon
>>> from evalica import leaderboard
>>> rng = np.random.default_rng(0)
>>> judge, human = [], []
>>> for model, accuracy in [("a", 0.7), ("b", 0.6), ("c", 0.4)]:
...     right = rng.random(2000) < accuracy
...     said = np.where(rng.random(2000) < 0.85, right, ~right)
...     table = pd.DataFrame({"model": model, "item": range(2000)})
...     judge.append(table.assign(score=said.astype(float)))
...     human.append(table.assign(score=right.astype(float)).head(500))
>>> board = leaderboard(pd.concat(judge), human=pd.concat(human))
>>> board.to_frame().drop(columns="missing").round(3)
   score    low   high  rank_low  rank_high  tied_with_leader
a  0.675  0.641  0.709         1          1              True
b  0.587  0.552  0.621         2          2             False
c  0.391  0.357  0.425         3          3             False

```

The scores and the intervals are those of ppi-python. Its intervals are at 90% by default, and ours at 95%. For quantiles and regressions, ppi-python is the right tool.

[Evalica and Other Libraries](alternatives.md) lists what else each library does.
