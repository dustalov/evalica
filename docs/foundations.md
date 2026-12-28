# Statistical Foundations

This page says why you can trust the numbers in Evalica, what they assume, and when not to use them. It starts with what matters for a decision, then follows one small example from scores to ranks, and then goes method by method. The proofs and the finer limits are in boxes that you can open or skip. [Reading a Leaderboard](uncertainty.md) has the practical advice, with simulations. The examples are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options.

In short:

- **The methods are standard.** Means, ratios, maximum likelihood, clustered standard errors, t-tests and Holm's correction, each with its source. Evalica adds no statistics of its own.
- **The intervals are approximate.** They rest on theory for large samples. We test them by simulation, and Evalica warns when the data are few, but no formula here is exact for all data.
- **"Clearly better" is a claim. "Tied" is not.** The data support the first with a controlled risk of error. The second says only that they cannot tell the models apart, not that the models are equal.
- **The mathematics covers the noise of sampling, nothing else.** A biased judge, a leaked benchmark or the wrong prompts give narrow intervals around a wrong number.

## Before a Decision That Matters

1. Write down the question, the models and the confidence level before you see the results.
2. Say what the items, votes or units are a sample of. If you cannot, the intervals do not mean what you want.
3. Find what they share, such as a user, a document or a repository, and pass it as [clusters](uncertainty.md#dependent-items).
4. Run [`lint`](check-data.md), and act on the warnings rather than silencing them.
5. Prefer `leaderboard` on per-item scores. For votes, prefer `bradley_terry` with `covariance`, or `newman` when ties are common.
6. Compare models by `rank_low` and `rank_high`, and report the ties.
7. Look once, or [fix the number of looks](uncertainty.md#looking-more-than-once).
8. Try another reasonable choice, such as another method, other clusters, or without the largest user. In the data of Chatbot Arena, dropping 0.003% of the votes, chosen for the purpose, changed the top model ([Huang et al., 2025](https://arxiv.org/abs/2508.11847)).
9. Confirm the winner on new data.

## What No Interval Can Tell

- **Whether the benchmark measures what you need**, or whether the models saw it in training.
- **Whether the scorer works.** In the [Open LLM Leaderboard](case-studies/open-llm-leaderboard.ipynb), some of the best models had almost no points in mathematics, because the scorer could not read their answers.
- **Whether the comparison was fair.** Testing many private variants and publishing the best, or showing some models more often, tilts a leaderboard without a trace in the votes ([Singh et al., 2025](https://arxiv.org/abs/2504.20879)).
- **Whether the raters or the judge are right.** Agreement is not truth.
- **What another run would give.** With one answer per item, the randomness of the model is part of the noise between the items, but another prompt, version or training run is another model.
- **What will hold tomorrow.** Models behind an interface, judges and users change.
- **Whether a difference matters.** With enough items, any difference is clear. Look at its size.

## How We Check

- **Twice.** Every method is written in plain Python from its source, and again in Rust. The tests require the same results from both.
- **Against the sources.** The [case studies](index.md#what-evalica-answers) first reproduce a published number. The formulas that rest on a derivative are compared with numeric derivatives.
- **By simulation.** [`test_coverage.py`](https://github.com/dustalov/evalica/blob/master/python/evalica/test_coverage.py) simulates data where the truth is known, for few items, few and uneven clusters, missing results, new models, few human labels and more, and requires that the intervals contain the truth as often as they promise. Where an assumption is broken on purpose, it checks that they do not.
- **In this documentation.** The numbers under a code block come from that code, which runs in the tests.

A simulation shows that a method works where we looked. If your data look different, simulate them: it takes the few lines shown on these pages.

## What Each Function Estimates

The first thing to check is whether the function answers your question. A correct interval for the wrong quantity does not help.

| Function | What it estimates | What the uncertainty covers | Check first |
|---|---|---|---|
| `leaderboard(scores)` | the mean score of every model over all the items that yours stand for | which items were drawn | are the items, or their clusters, independent? |
| `leaderboard` with `numerator` and `denominator` | the ratio of the two means over those items, such as errors per word; not the mean of the ratios | which items were drawn | do a few items make up most of either total? |
| `leaderboard(scores, human=...)` | the mean *human* score, with help from a judge | which items were drawn, and which of them people labelled | did every item have the same chance to be labelled? |
| `bradley_terry`, `newman` | the strengths that best explain who beats whom, for this mix of pairs | which votes were cast | does one number per model describe it? |
| `average_win_rate` | the win rate, averaged over the opponents met | which votes were cast | did all the models meet the same opponents? |
| `counting` | the number of wins, with a tie as half | which votes were cast, and how often each model was shown | did every model meet the same opponents, equally often? |
| `eigen`, `pagerank` | the place in the network of wins | which votes were cast | does every model have about as many votes, against similar opponents? |
| `elo` | the rating after the last game, in this order | which games were played, but not their order | does the order mean anything? |
| `alpha` | the agreement of these raters beyond chance | which units were rated | do these raters matter, or raters in general? |
| `judge_check` | how many of the people the judge can replace: those who win on a larger share of the items than the judge by less than `epsilon`, or not at all | which items were labelled | was `epsilon` fixed in advance? |

## From Scores to Ranks

Every leaderboard in Evalica takes the same four steps: scores, standard errors, claims about pairs of models, and ranks. Here they are by hand, for three models with grades from 0 to 10 on the same ten items, one item per row:

```pycon
>>> import pandas as pd
>>> grades = pd.DataFrame(
...     [
...         [9, 8, 5],
...         [7, 7, 4],
...         [10, 9, 8],
...         [6, 4, 3],
...         [8, 9, 6],
...         [9, 7, 7],
...         [5, 5, 1],
...         [8, 8, 6],
...         [10, 9, 7],
...         [7, 6, 5],
...     ],
...     columns=["a", "b", "c"],
... )
>>> scores = grades.mean()
>>> scores.to_dict()
{'a': 7.9, 'b': 7.2, 'c': 5.2}

```

Is `a` really better than `b`, and `b` than `c`? Ten items are too few for a real decision, and `leaderboard` would warn about it, but they fit on the page.

### From a Sample to a Standard Error

Ten other items would give other means. The *standard error* says by how much a score typically moves from one such sample to another.

To find it, ask how much each item pulls the score. We call this the *effect* of the item. For a mean over n items, it is (grade − mean) / n: an easy item pulls the score up, a hard one down. The standard error is the root of the sum of the squared effects, times a small correction for using the same items to find the mean:

```pycon
>>> n = len(grades)
>>> effects = (grades - scores) / n
>>> def standard_error(effect):
...     return float((n / (n - 1) * (effect**2).sum()) ** 0.5)
>>> {model: round(standard_error(effects[model]), 2) for model in "abc"}
{'a': 0.53, 'b': 0.55, 'c': 0.66}

```

To compare two models, subtract their effects item by item. An item that is hard for both cancels out, so the difference is known better than either score:

```pycon
>>> round(standard_error(effects["a"] - effects["b"]), 2)
0.3

```

All the other methods follow this recipe. Only the effect differs: it is always how fast the score changes when one item, or one vote, starts to count a little more.

**What it assumes.**

- **The data are a sample of something larger.** For a benchmark, that is all the tasks that its items stand for ([Miller, 2024](https://arxiv.org/abs/2411.00640), makes this case for language models). If the benchmark itself is all that you care about, and another run would give the same answers, there is nothing left to be uncertain about.
- **The items are independent.** When they are not, such as several questions about one document or many votes of one user, pass what they share as a [cluster](uncertainty.md#dependent-items). The effects are then added up within each cluster first, and the clusters take the place of the items.
- **There are many of them, and no few decide everything.** Evalica [warns](uncertainty.md#dependent-items) otherwise, but only more data help.
- **They are related in one way at most.** Votes can share a user *and* a prompt, and Evalica takes one kind of cluster at a time. Try both and take the wider interval as the least that the data allow.

:::{dropdown} Why it is right

The sum of many independent effects, none of which dominates, is close to a normal distribution if their variance is finite. This is the central limit theorem. It carries over to a smooth function of such sums, which is called the delta method, and to an estimate that maximizes a smooth likelihood ([van der Vaart, 1998](https://doi.org/10.1017/CBO9780511802256), Chapters 3 and 5). Summing within the clusters first allows for any dependence inside them ([Liang and Zeger, 1986](https://doi.org/10.1093/biomet/73.1.13); [Cameron and Miller, 2015](https://doi.org/10.3368/jhr.50.2.317)). Models scored on the same items share these effects, so their covariance accounts for the pairing without a model of it.

:::

:::{dropdown} The formula, and the effect for every method

For C independent clusters, the variance of the score is

```text
C / (C − 1) · Σ over clusters (Σ effects within the cluster)²
```

and the covariance of two scores multiplies the sums of the one by those of the other. Without clusters, every item is a cluster. The effects add up to zero; where they do not, as in `counting`, we subtract their average. For a mean, the recipe gives the usual variance s{sup}`2` / n.

| Score | Effect of one item or vote | Source |
|---|---|---|
| Mean | (y − mean) / n | textbook |
| Ratio R of the sums of y and x | (y − R · x) / Σx | Cochran (1977), *Sampling Techniques*, Chapter 6 |
| Bradley–Terry, Newman | the inverse of the information (how sharply the likelihood peaks) times the gradient of the vote's log-likelihood; the result is called the sandwich estimator | [White (1982)](https://doi.org/10.2307/1912526) |
| Counting, eigenvector, PageRank | the derivative with respect to the weight of the vote | [Efron (1981)](https://doi.org/10.1093/biomet/68.3.589) |
| Judge correction | the sum of the effects on its two means | [Angelopoulos et al. (2023)](https://arxiv.org/abs/2311.01453) |
| Krippendorff's alpha | the derivative with respect to the weight of the unit | Efron (1981), as in [Gwet (2015)](agreement.md#where-the-formula-comes-from) |

Every model has its own correction C / (C − 1), and the covariance of two models has the square roots of both. When all the clusters of a model have equally many items, as without clusters, this is the estimator CR2 of Bell and McCaffrey (2002), as in [Pustejovsky and Tipton (2018)](https://arxiv.org/abs/1601.01981); the tests check it. Otherwise, it is the usual correction for one model ([Cameron and Miller, 2015](https://doi.org/10.3368/jhr.50.2.317), Section II).

:::

:::{dropdown} Finer limits

- If only the runs vary and the items do not, the intervals are wider than you need, because they also count the differences between the items ([Abadie et al., 2020](https://doi.org/10.3982/ECTA12675), show this for a population seen in full).
- There is an estimator for two kinds of clusters at once ([Cameron et al., 2011](https://doi.org/10.1198/jbes.2010.07136)), which Evalica does not have. With equal parts of the noise from users and from prompts, the wider of the two intervals has only half of the variance.

:::

### From Standard Errors to Claims

A difference is convincing when it is large compared with its standard error. The *t-test* turns this ratio into a p-value: the probability of a difference at least this large if the two models were equally good. Evalica tests every pair in both directions, whether the first model is better than the second, and the second than the first:

```pycon
>>> from itertools import permutations
>>> from scipy.stats import t
>>> p_values = {}
>>> for x, y in permutations("abc", 2):
...     ratio = (scores[x] - scores[y]) / standard_error(effects[x] - effects[y])
...     p_values[f"{x} > {y}"] = float(t.sf(ratio, n - 1))
>>> {pair: round(p_value, 4) for pair, p_value in p_values.items()}
{'a > b': 0.0223, 'a > c': 0.0, 'b > a': 0.9777, 'b > c': 0.0003, 'c > a': 1.0, 'c > b': 0.9997}

```

The `n - 1` are the *degrees of freedom*. With few items, the standard error is itself uncertain, and Student's t allows for it, where the normal distribution would be too sure. With clusters, it is their number less one, the [usual choice](uncertainty.md#dependent-items).

**When not to rely on it.** The t-test is sensitive to lopsided data, such as nearly perfect scores, costs and latencies. This matters most when one model has far fewer items than another: in [our simulation](uncertainty.md#few-items-and-perfect-scores), up to 24% of the leaderboards had a false claim with 30 items against 1,000, and at most 7% with 300. It also matters more with many models, as every test must then pass a smaller level.

So Evalica warns below 30 clusters or 300 items. These are rules of thumb from the ranges in the literature: data above them can be too few, and below them enough. And it makes no claim about

- a model whose scores [never vary](uncertainty.md#few-items-and-perfect-scores), when it has fewer items or clusters than the other, or when it is judged and its human scores never vary;
- a model whose votes all come from one cluster, which gets an infinite interval.

:::{dropdown} Why it is right

With clusters of equal size and normal sums, this is the textbook t-test of a mean. It holds up when the clusters differ in how much they vary: for the mean of independent normal values, which may all have different variances, it makes no more false claims than its level says, for one-sided levels up to 4.2% ([Bakirov and Székely, 2006](https://doi.org/10.1007/s10958-006-0366-5)). This carries over to estimates made in each cluster separately, if the clusters are large ([Ibragimov and Müller, 2010](https://doi.org/10.1198/jbes.2009.08046)). At the default confidence level of 95%, no claim about ranks has a one-sided level above 2.5%.

The theorem weighs all the clusters equally, and Evalica fits all of them together. When their sizes differ much, there is no such guarantee, and the test makes [too many false claims](uncertainty.md#dependent-items), which is why there is a warning.

:::

:::{dropdown} Which clusters count

- Of two models with different numbers of clusters, the smaller number decides. For separate samples, it is never too large ([Mickey and Brown, 1966](https://doi.org/10.1214/aoms/1177699457)).
- Only the clusters with votes for or against a model count for it, as with the option `dofsubpop` of [Stata](https://www.stata.com/manuals/svyvarianceestimation.pdf), for a part of a survey.

:::

:::{dropdown} How many models are too many

With 100 models, the first of 9,900 tests must reach 0.0005% on one side. The t-test keeps its accuracy only while the logarithm of the number of tests is small compared with the cube root of the number of independent items or clusters, and only if the tails of the scores are not too long ([Fan et al., 2007](https://doi.org/10.1198/016214507000000969); [Delaigle et al., 2011](https://doi.org/10.1111/j.1467-9868.2010.00761.x)). For 9,900 tests, the logarithm is 9.2, and the cube root of 1,000 items is 10. So with that many models and lopsided scores, even a thousand items are not many: take the claims as approximate, or rank fewer models.

:::

### From Claims to Ranks

Six tests are six chances to be wrong. [Holm's correction (1979)](https://www.jstor.org/stable/4615733) keeps the probability of even one false claim at 5% or less. It goes through the p-values from the smallest: with six tests left, a p-value must be at most 5% / 6, with five left at most 5% / 5, and so on. It stops at the first that fails:

```pycon
>>> claims = []
>>> for left, pair in zip(range(6, 0, -1), sorted(p_values, key=p_values.get)):
...     if p_values[pair] > 0.05 / left:
...         break
...     claims.append(pair)
>>> claims
['a > c', 'b > c']

```

`a > b` had a p-value of 0.0223. Tested alone, that would do; as the third of six tests, it needs 0.0125. So the data do not settle it.

The ranks count the claims. The best rank that a model can have is one plus the number of models clearly better than it; the worst is the number of models less those clearly worse:

```pycon
>>> better = {model: sum(claim.endswith(model) for claim in claims) for model in "abc"}
>>> worse = {model: sum(claim.startswith(model) for claim in claims) for model in "abc"}
>>> {model: (1 + better[model], 3 - worse[model]) for model in "abc"}
{'a': (1, 2), 'b': (1, 2), 'c': (3, 3)}

```

`leaderboard` does all of this in one call:

```pycon
>>> from evalica import leaderboard
>>> table = grades.rename_axis("item").reset_index().melt("item", var_name="model", value_name="score")
>>> board = leaderboard(table)
>>> board.to_frame()[["score", "low", "high", "rank_low", "rank_high", "tied_with_leader"]].round(2)
   score   low  high  rank_low  rank_high  tied_with_leader
a    7.9  6.71  9.09         1          2              True
b    7.2  5.95  8.45         1          2              True
c    5.2  3.70  6.70         3          3             False

```

The score intervals of `b` and `c` overlap, and yet `b` is clearly better: the items are shared, and only the difference counts.

**How to read the ranks.**

- With probability 95% or more, *all* the rank intervals hold together, as good as the t-tests under them. With `simultaneous=False`, this holds only for one model, chosen in advance.
- The models with `tied_with_leader` then include the best one.
- A tie is no evidence of equality. With few items, everything is tied. To show that two models are about equally good, choose in advance the largest difference that does not matter, and collect enough items to exclude a larger one; read the difference and its standard error, not the ranks.
- All this is for [one look](#collecting-until-it-is-clear) at the data.

:::{dropdown} Why it is right

Holm's correction works however the tests depend on each other, as long as each test is right on its own.

Suppose that no claim is false. Then the models claimed to be better really are better, so the true rank is at least `rank_low`; and those claimed to be worse really are worse, so it is at most `rank_high`. If models are exactly equal, this is true of every place that they share. This happens with probability 95% or more, and then all the rank intervals hold together. It is Theorem 2.1 of [Bazylik et al. (2024)](https://arxiv.org/abs/2402.00192), on the intervals of [Mogstad et al. (2024)](https://doi.org/10.1093/restud/rdad006).

To find only the models that may be the best, there are sharper tools, such as the comparisons with the best of [Hsu (1984)](https://doi.org/10.1214/aos/1176346732) and the confidence set of [Hansen et al. (2011)](https://doi.org/10.3982/ECTA5771). Ours answers the question for every place at once, so it is more cautious.

:::

## Score Intervals and the Winner's Curse

`low` and `high` hold for one model at a time, chosen before looking. Of 20 models, expect one to miss its 95% interval. The leader is worse off, because it is chosen for its high score: some of that score is luck. For equal models on separate items, equally many for each, and exact intervals, the interval of whichever comes first contains the true score with this probability, by the number of models:

```pycon
>>> {models: round(0.975**models - 0.025**models, 2) for models in [1, 2, 5, 10, 30]}
{1: 0.95, 2: 0.95, 5: 0.88, 10: 0.78, 30: 0.47}

```

The more models are close to the top, and the wider their intervals, the more the winning score exaggerates. So compare models by their ranks, which by default hold for all the models at once, and before you quote the score of the winner, score it again on new items. [Andrews et al. (2024)](https://doi.org/10.1093/qje/qjad043) give intervals that allow for the choice; Evalica does not have them.

## Method by Method

What each method assumes on top of the above, and when to choose another. [Choosing a Pairwise Method](methods.md) shows the pairwise ones at work.

### Means and Ratios

`leaderboard` needs no model of how the scores arise, only that their average means something. That makes it the safest method here: if you have a score for every model and item, use it rather than a pairwise method.

- **Ratios** of totals, such as errors per word, need a stable denominator (Cochran, 1977, Chapter 6). They do not have one when a few long texts or expensive tasks make up most of it, and Evalica warns about this. They are not close to normal either when most of the errors are in a few items, which it does not look at.
- **A missing result** must be missing for a reason that has nothing to do with the score, nor with how hard the item is ([Rubin, 1976](https://doi.org/10.1093/biomet/63.3.581), calls it missing completely at random). A model that failed on the hard items and is averaged over the rest [looks better than it is](uncertainty.md#missing-results).

### Bradley–Terry and Newman

These find the strengths that make the observed votes most likely, which is called maximum likelihood. They say that one number per model predicts every pair. When this is wrong, the scores are the best approximation *for the pairs that met in these data*, and the standard errors are right for this approximation ([White, 1982](https://doi.org/10.2307/1912526)). With other pairs, the approximation is another one.

Take three models that beat each other in a circle, 70% of the time each. None is the best, and with equally many votes for every pair the ranks say so. When most of the votes are between `a` and `b`, they do not:

```pycon
>>> from evalica import Winner, bradley_terry, covariance, rank_intervals
>>> def ranks(votes):
...     xs, ys, winners = [], [], []
...     for (x, y), n in votes.items():
...         xs, ys = xs + [x] * n, ys + [y] * n
...         winners += [Winner.X] * (7 * n // 10) + [Winner.Y] * (3 * n // 10)
...     board = rank_intervals(covariance(bradley_terry, xs, ys, winners))
...     return {model: (int(board.rank_low[model]), int(board.rank_high[model])) for model in "abc"}
>>> ranks({("a", "b"): 1000, ("b", "c"): 1000, ("c", "a"): 1000})
{'a': (1, 3), 'b': (1, 3), 'c': (1, 3)}
>>> ranks({("a", "b"): 2400, ("b", "c"): 300, ("c", "a"): 300})
{'a': (1, 1), 'b': (3, 3), 'c': (2, 2)}

```

Both answers are right for their own mix of pairs, which is why the mix matters. So let every pair meet about equally often. A plan made before the first vote is not enough, as the one above could have been such a plan. And look at the win rates of the pairs with `pairwise_frame` before you trust one number per model.

**Ties.** `bradley_terry` counts a tie as half a win. `newman` also models how likely ties are between models of given strengths. If ties are common, compare the two.

**Options that change what is estimated.**

- `weights` say how much a vote counts, not how many votes there were. A vote with weight 100 is still one vote, with one piece of evidence. Expand counts into rows.
- `smoothing` pulls the scores towards each other. The intervals are then around the smoothed scores, not the true ones, which matters most with few votes. Use as little as the data need.

:::{dropdown} When the strengths exist

Without `smoothing`, the strengths exist, and are unique up to their scale, exactly when, however you split the models into two groups, each group has a win or a tie against the other ([Ford, 1957](https://doi.org/10.2307/2308513); [Hunter, 2004](https://doi.org/10.1214/aos/1079120141)). `newman` also needs [enough wins among the ties](methods.md#start-with-bradleyterry). Evalica checks this and raises an error otherwise.

It also raises an error when groups of models are linked by less than 0.001% of their votes, as the iterations would [stop too early](methods.md#start-with-bradleyterry), and [warns](uncertainty.md#dependent-items) when groups are linked by fewer than 30 clusters.

:::

:::{dropdown} Why half a win is right

With ties as halves, the likelihood is only a quasi-likelihood: it gets the average result right, but not how much the results vary ([Wedderburn, 1974](https://doi.org/10.1093/biomet/61.3.439)). The scores still find the right strengths if the share of wins plus half the share of ties follows the model, and the sandwich estimator gives the right errors whatever the variance of the results.

:::

### Average Win Rate and Counting

These describe the votes and assume no model, but they do not correct for the opponents: a model that met only weak ones looks strong. Use `average_win_rate` only when every model met the same opponents, and `counting` only when it also met them equally often; Evalica [warns](methods.md#baselines-and-graphs) when it clearly did not. The uncertainty of `average_win_rate` comes from the bootstrap, and with a few votes for a pair, above all when one model won them all, it is [far too small](uncertainty.md#few-comparisons). Evalica warns about this; `bradley_terry` does better.

### Eigenvector and PageRank

These are descriptions of a network, not estimates of a strength. The intervals are for the same description of all the votes that yours are a sample of. They cannot say that a model has a low score only because it is new: PageRank puts even the best newcomer [clearly below](methods.md#a-new-model) weaker models. Use them only when all the models have about the same number of votes, against similar opponents. Evalica [warns](methods.md#baselines-and-graphs) when some model has less than half of the votes of another.

### Elo

Elo is a recursion, not an estimate of a fixed quantity: the rating is a weighted memory of the last games. `bootstrap` keeps the games in their order and counts each of them zero, one or more times, so its intervals tell how much the final rating varies *with this order and this many games*. They do not tell how far the rating is from where it will settle. A new model starts at the average, and until it has played enough, it is [clearly in the wrong place](methods.md#a-new-model). Use Elo to follow players whose strength changes, not to compare models that do not.

### Correcting a Judge

`leaderboard(judge, human=...)` is PPI++ ([Angelopoulos et al., 2023](https://arxiv.org/abs/2311.01453)). It takes the mean of the judge on the items without a human score, times a weight between 0 and 1, and adds the mean of what the weighted judge misses on the items with one. The better the judge predicts people, the larger the weight. [Judges](uncertainty.md#judges) shows it in code.

For large samples, the result is right for *any* judge, however biased, because the error is measured, not assumed. This rests on how the items were chosen for labelling: at random, each with the same chance, and not used to tune the judge. If you label the hard items, the answer is wrong, and no code can see it. And the result estimates what *these people* would say about all the items. If they are wrong, so is the corrected score.

:::{dropdown} It is no free lunch

For many independent items, the interval is never wider than that from the human scores alone. With few human scores and a poor judge, it can be: the correlation between the two must be more than about 1 / √(n − 2) for n human scores ([Mani et al., 2025](https://arxiv.org/abs/2505.20178)). With clusters, for which we follow [Broska and Howes (2026)](https://arxiv.org/abs/2610.09601), it can be too, as the weight is chosen from the items and not from the clusters; the interval is still right, only wider.

The correction C / (C − 1) counts the human scores. With it, a useless judge gives the [classical interval](uncertainty.md#judges), as in Section 2.2 of Angelopoulos et al. (2023).

:::

### Can a Judge Replace a Person?

`judge_check` is the test of [Calderon et al. (2025)](https://aclanthology.org/2025.acl-long.782/). It asks about one annotator at a time and corrects with [Benjamini and Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998), which keeps the expected share of wrong replacements at `q` or less, whatever the dependence between the tests. This is as good as the t-tests under it, and they are [too certain](judges.md#when-the-two-rarely-differ) when the judge and the annotator rarely differ, for which there is a warning.

- Annotators with fewer than `min_items` items are not tested and do not count.
- There are no clusters in this test, so take one item per document.
- With `scoring="neg_rmse"`, `epsilon` is still a difference between shares of items won, not between errors.

`passed` is a rule on top, at least half of the annotators, and `q` is not exactly its error rate. If the judge can replace nobody, it passes with probability `q` at most. If it can replace some annotators, but fewer than half, the probability can be larger: up to 7% with three annotators, but 19% with thirteen. With many annotators, read their table rather than `passed` alone, or pass a smaller `q`.

:::{dropdown} Where these numbers come from

Say that t of m annotators can be replaced, and that passing takes r, the smallest number that is half of them. When the judge passes, it replaces r annotators or more, and at most t of them rightly, so at least (r − t) / r of its replacements are wrong. The expected share of wrong ones is at most q · (m − t) / m, so by Markov's inequality the judge passes with a probability of at most q · (m − t) / m · r / (r − t). In the worst case, one replacement short of half:

```pycon
>>> from math import ceil
>>> def largest_error(m, q=0.05):
...     r = ceil(m / 2)
...     t = r - 1
...     return round(q * (m - t) / m * r / (r - t), 2)
>>> {annotators: largest_error(annotators) for annotators in [3, 5, 9, 13]}
{3: 0.07, 5: 0.09, 9: 0.14, 13: 0.19}

```

A formal test of "at least half" is another one ([Benjamini and Heller, 2008](https://doi.org/10.1111/j.1541-0420.2007.00984.x)).

:::

### Krippendorff's Alpha

The interval is for *these* raters on other units, not for other raters. It needs units on which the raters disagree: with three on average, its coverage [falls to 81%](agreement.md#rare-disagreement) in one of our simulations, and Evalica warns below ten, a rule of thumb. A missing rating must be missing completely at random, as a missing score. Alpha says that raters agree, not that they are right.

The interval is computed on the scale of [Hughes (2022)](https://arxiv.org/abs/2210.13265), who [derives it](agreement.md#where-the-formula-comes-from) for a slightly different estimate. It keeps the interval below 1 and above −1 / (n − 1) for n ratings per unit.

### The Bootstrap

`bootstrap` draws the votes, or whole clusters of them, again with replacement and refits. It rests on the same theory as the closed forms and assumes the same independent clusters, so it is no remedy for few of them. Its `low` and `high` are percentiles of the draws, which are not widened for few clusters; the ranks are. Prefer `covariance` where it exists: it is as good for large samples and needs no seed. Use `bootstrap` for `average_win_rate`, for `elo`, for your own methods, and to check a closed form.

Few draws make the standard errors uncertain too. So the tests have no more degrees of freedom than the draws less one, as in the R package [survey](https://cran.r-project.org/package=survey), and Evalica [warns below 200](uncertainty.md#few-draws), a rule of thumb.

The t-test takes the differences between the scores as about normal, which the draws can show to be wrong. Then Evalica warns and offers the [percentile test](uncertainty.md#skewed-draws), which assumes only that some scale exists on which they are normal ([Efron and Tibshirani, 1993](https://doi.org/10.1201/9780429246593), Chapter 13), but needs more draws and does not allow for few clusters.

## Collecting until It Is Clear

The intervals are for votes collected by a plan that does not depend on their results. Two habits break this.

The first is to look again and again and stop once some model is clearly better. Every look is another chance of a false claim. Fix the number of looks in advance and [divide the error between them](uncertainty.md#looking-more-than-once).

The second is to let the results so far decide which models meet next, as a bandit or a match-making system does. What was collected then depends on who was ahead. Averages of such data can be biased ([Nie et al., 2018](https://arxiv.org/abs/1708.01977)), and the usual intervals may not hold even for large samples ([Zhang et al., 2020](https://arxiv.org/abs/2002.03217); [Hadad et al., 2021](https://doi.org/10.1073/pnas.2014602118)). Dividing the error does not correct this, and no bootstrap does. Methods for such data exist ([Howard et al., 2021](https://doi.org/10.1214/20-AOS1991)); Evalica does not have them. Use such votes to find the candidates, then compare these on new votes, for a number of votes fixed in advance.
