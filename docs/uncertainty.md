# Reading a Leaderboard

A leaderboard is a set of estimates. This page explains what Evalica's intervals mean, what they assume, and where they break. The [how-to guide](guide.md) shows the code, and [Statistical Foundations](foundations.md) says why the methods are right. The examples are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options.

## What the Intervals Assume

No interval is right for every kind of data. These are the assumptions, when they are reasonable, and what Evalica does about each. What it cannot see in the data, only you can check.

| Assumption | Reasonable when | Otherwise | Evalica |
|---|---|---|---|
| The items are a sample of the items you care about | the benchmark stands for a larger task | the intervals say nothing about other tasks | cannot see it |
| The items, or the votes, are independent | every question was written on its own; every user voted once | pass what they share as [clusters](#dependent-items) | cannot see it; without clusters, it takes them as independent |
| There are enough of them, and no few decide everything | hundreds of items, or 30 clusters or votes per model, or more | collect more | warns when they are few, or when [a few of them](#dependent-items) hold most of the data |
| A result is missing for a reason unrelated to the score | a random part of the runs was lost | count the [failures](#missing-results) as zero | reports the share as `missing` |
| The order of the models does not depend on who votes, what is asked, or which models meet | the votes come from the users and prompts you care about, and every pair meets about as often | rank each group on its own | the intervals are for [this mix of votes](foundations.md#bradleyterry-and-newman), not for another |
| The pairs were not chosen by hand to flatter a model | the pairs are random, or follow a plan made before the first vote | use Bradley–Terry, which allows for the strength of the opponents | cannot see it |
| The score you quote was not picked for being the highest | you named the model before looking | the winner's score is [too high on average](foundations.md#score-intervals-and-the-winner-s-curse); score it on new items | the rank intervals allow for it, `low` and `high` do not |
| You look once | the leaderboard is computed when the data are complete | divide the error [between the looks](#looking-more-than-once) | cannot see it |
| The human scores of a judged benchmark are right, and for a random subset of the items | the items were drawn before anyone saw them | label a new random subset; nothing fixes a wrong choice afterwards | warns when [they are few](#judges), cannot see how they were chosen |

[Annotators and Judges](judges.md#what-it-assumes) and [Measuring Agreement](agreement.md#confidence-interval) list what their methods assume on top. The tests of Evalica simulate related items, missing results and the choice of the human subset both ways: with the assumption, the 95% intervals contain the truth in about 95% of these studies or more; without it, they do not. This shows that the methods work on the data we simulated, not on all data.

## Score Intervals and Rank Intervals

`low` and `high` bound the score of one model at a time. `rank_low` and `rank_high` bound its place in the leaderboard. Two models can have overlapping score intervals and still be clearly apart, because their scores are correlated when they share items; the rank intervals look at the differences directly ([Mogstad et al., 2024](https://doi.org/10.1093/restud/rdad006)). On [SWE-bench](case-studies/swe-bench.ipynb), the per-item results settle 24 pairs of models where the standard errors alone settle 12. `rank_low` is one plus the number of models clearly better than it, and `rank_high` is the number of models minus those clearly worse.

`tied_with_leader` marks the models whose rank interval includes 1. Report them as a group, not as first, second and third. That two models are tied means that the data cannot tell them apart, not that they are equally good.

## When One Model Is Clearly Better

For every two models, two t-tests ask whether the first is better than the second and the second better than the first. With many models there are many tests, and some come out positive by chance. The correction of [Holm (1979)](https://www.jstor.org/stable/4615733) keeps the probability of even one such false claim below 5%, as far as the t-tests are right. It takes the p-values from the smallest: with m tests, the first must be at most 5% / m, the second at most 5% / (m − 1), and so on, until one is not. The remaining pairs are not settled. With `simultaneous=False`, the rank of every model has a family of tests of its own, those with this model, and `better` marks a pair only when the families of both models settle it. In code:

```pycon
>>> def holm(p_values, level=0.05):
...     settled = 0
...     for p_value in sorted(p_values):
...         if p_value > level / (len(p_values) - settled):
...             break
...         settled += 1
...     return settled
>>> holm([0.001, 0.015, 0.02, 0.6])
3
>>> sum(p_value <= 0.05 / 4 for p_value in [0.001, 0.015, 0.02, 0.6])  # Bonferroni
1

```

A t-test is exact only for normal data, so the 5% is approximate too; we checked by simulation that it holds with few items, votes and clusters, and the sections below say where it does not. When the difference between two models does not vary at all in the data, there is no t-test and no claim.

This is the choice of [Bazylik et al. (2024)](https://arxiv.org/abs/2402.00192), who prove that ranks counted from such claims hold for all the models at once (Theorem 2.1), and prefer Holm's correction to Bonferroni's, as it never claims less (Section 2.2). It assumes nothing about how the tests depend on each other, so it works for a covariance and for bootstrap draws alike. It is also the default of `pairwise.t.test` in R.

[Mogstad et al. (2024)](https://doi.org/10.1093/restud/rdad006), whose rank intervals these are, bootstrap the largest difference instead. This uses the correlations between the tests and can settle a few more pairs ([Romano and Wolf, 2005](https://doi.org/10.1198/016214504000000539)). Both are approximate in small samples. We take Holm's, which needs no simulation, gives the same answer on every run, and allows for [few clusters](#dependent-items).

## Few Items and Perfect Scores

A t-test needs scores that vary. A model that solves all of its 30 items has a standard error of zero, and the t-test would call it better than any model with a mistake. Yet 30 successes in a row are common for a model that is right 96% of the time. So `leaderboard` does not compare a model whose scores never vary with models that have more items, or more clusters if there are any: it claims nothing about these pairs, whatever the scores. With [human scores](#judges), a model whose human scores never vary is not compared at all.

With equally many items, it does compare them. The standard error still misses the part of the perfect model, but the other model needs several mistakes before the test makes a claim, and two equally good models seldom differ by so much. The binomial distribution gives the exact probability of a false claim about two equal models on separate items. Here is the largest one for any accuracy from 50% to 100%, which should be 5%:

```pycon
>>> import numpy as np
>>> from scipy.stats import binom, t
>>> def worst_false_claims(n):
...     share = np.arange(n + 1) / n
...     variance = share * (1 - share) / (n - 1)
...     stderr = np.sqrt(np.add.outer(variance, variance))
...     claimed = np.abs(np.subtract.outer(share, share)) > t.ppf(0.975, n - 1) * stderr
...     chances = [binom.pmf(np.arange(n + 1), n, accuracy) for accuracy in np.linspace(0.5, 1, 501)]
...     return round(max(float(chance @ claimed @ chance) for chance in chances), 3)
>>> {n: worst_false_claims(n) for n in [30, 100, 300]}
{30: 0.055, 100: 0.056, 300: 0.052}

```

The score intervals need care too. The interval in every textbook, the score plus or minus t standard errors, is too narrow near 0 and 1, and [Brown et al. (2001)](https://doi.org/10.1214/ss/1009213286) recommend not to use it for proportions. For up to 40 items, they recommend the interval of [Wilson (1927)](https://doi.org/10.1080/01621459.1927.10502953) or that of Jeffreys. For more, they find these two and the one of Agresti and Coull comparable, and prefer the last for its simple form. `leaderboard` takes Wilson's for any number of items, so that the method does not change with the data. It uses it for `low` and `high` when every score in the data is 0 or 1 and there are no clusters, denominators or human scores. It is not symmetric around the score and stays between 0 and 1. Its coverage still moves around 95%, and falls most when the true share is very near 0 or 1 (Section 3.2). It assumes that the items are independent draws from all those that yours stand for. Then the binomial distribution gives the exact probability that a 95% interval contains the true share of correct answers:

```pycon
>>> import warnings
>>> import pandas as pd
>>> from evalica import leaderboard, rank_intervals
>>> def exact_coverage(accuracy, n):
...     inside = np.zeros((n + 1, 2))
...     for right in range(n + 1):
...         answers = pd.Series(np.arange(n) < right, dtype=float)
...         plain = rank_intervals(pd.Series({"model": answers.mean()}), cov=[[answers.sem() ** 2]], n_clusters=n)
...         table = pd.DataFrame({"model": "model", "item": np.arange(n), "score": answers})
...         for k, board in enumerate([plain, leaderboard(table)]):
...             inside[right, k] = board.low["model"] <= accuracy <= board.high["model"]
...     covered = binom.pmf(np.arange(n + 1), n, accuracy) @ inside
...     return {"plain": round(float(covered[0]), 3), "leaderboard": round(float(covered[1]), 3)}
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     for accuracy, n in [(0.7, 100), (0.95, 100), (0.99, 100), (0.99, 300)]:
...         print(f"right {accuracy:.0%} of the time, {n} items: {exact_coverage(accuracy, n)}")
right 70% of the time, 100 items: {'plain': 0.95, 'leaderboard': 0.937}
right 95% of the time, 100 items: {'plain': 0.877, 'leaderboard': 0.966}
right 99% of the time, 100 items: {'plain': 0.633, 'leaderboard': 0.921}
right 99% of the time, 300 items: {'plain': 0.799, 'leaderboard': 0.967}

```

Scores with a long tail, such as costs, or stars that are mostly 5 of 5, have no such remedy. With few items, the tail is often missing from the data, and the standard error is then too small. This does little harm when all the models have equally many items, because they err alike. It does harm when one model has far fewer. Take ten equal models with 30, 100 or 300 items each and ten with 1,000, all on different items, and count how often some model is called clearly better than another:

```pycon
>>> rng = np.random.default_rng(0)
>>> def false_claims(few, draw):
...     items = np.repeat([few, 1000], 10)
...     table = pd.DataFrame({"model": np.repeat(np.arange(20), items), "item": np.arange(items.sum())})
...     claims = [leaderboard(table.assign(score=draw(len(table)))).better.any(axis=None) for _ in range(300)]
...     return round(float(np.mean(claims)), 3)
>>> scores = {
...     "right 96% of the time": lambda n: (rng.random(n) < 0.96).astype(float),
...     "stars, mostly 5 of 5": lambda n: rng.choice([1, 2, 3, 4, 5], n, p=[0.01, 0.02, 0.04, 0.13, 0.8]),
...     "log-normal": lambda n: rng.lognormal(size=n),
... }
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     for name, draw in scores.items():
...         print(name, {few: false_claims(few, draw) for few in [30, 100, 300, 1000]})
right 96% of the time {30: 0.013, 100: 0.033, 300: 0.073, 1000: 0.027}
stars, mostly 5 of 5 {30: 0.243, 100: 0.067, 300: 0.047, 1000: 0.037}
log-normal {30: 0.183, 100: 0.123, 300: 0.033, 1000: 0.013}

```

`leaderboard` warns about every model with fewer than 300 items. Take the warning seriously when the scores have a long tail: give all the models the same items, or collect more.

## All at Once or One at a Time

By default, the rank intervals hold for all the models at once: with 95% confidence, every model is within its interval. This is the right reading for a published table, where readers compare any rows they like. Pass `simultaneous=False` when you care about one model only, such as your own; its interval is then narrower. On the [WebDev Arena](case-studies/webdev-arena.ipynb) votes, 24 models are tied with the leader at once, but 16 when each is looked at alone.

## Dependent Items

The intervals assume that the items, or the votes, are independent. They are not when several questions share a passage or a repository, or when one user casts many votes. Pass the shared unit as a cluster: a `cluster` column to `leaderboard`, `clusters=` to `covariance` and `bootstrap`. The intervals then account for the dependence.

Clustered intervals need many clusters. With few, their standard errors are themselves uncertain, so the tests and the score intervals use Student's t with one degree of freedom less than the clusters. [Cameron and Miller (2015)](https://doi.org/10.3368/jhr.50.2.317), Section VI, advise this at a minimum, and [MacKinnon et al. (2024)](https://arxiv.org/abs/2406.00650) prefer it to the normal distribution for logistic models too, such as that of Bradley and Terry. Every model counts only the clusters with its own items or votes, as [Stata](https://www.stata.com/manuals/svyvarianceestimation.pdf) does for a part of a survey (`dofsubpop`), and two models get the smaller of their numbers. For models scored on separate items, this is never too large ([Mickey and Brown, 1966](https://doi.org/10.1214/aoms/1177699457)).

It is not enough when a few clusters hold most of the data. They decide the standard error alone, whatever the number of small ones, and the tests are too certain ([MacKinnon et al., 2023](https://doi.org/10.1016/j.jeconom.2022.04.001), Section 7). Take five equal models with 500 or so items, where a third of the variance is shared within the clusters, and count how often some model is called clearly better, which should happen in at most 5% of the cases:

```pycon
>>> rng = np.random.default_rng(0)
>>> def cluster_claims(sizes):
...     clusters = np.repeat(np.arange(len(sizes)), sizes)
...     claims = 0
...     for _ in range(300):
...         shared = rng.normal(size=(len(sizes), 5))[clusters]
...         items = pd.DataFrame(np.sqrt(1 / 3) * shared + np.sqrt(2 / 3) * rng.normal(size=(len(clusters), 5)))
...         table = items.rename_axis("item").reset_index().melt("item", var_name="model", value_name="score")
...         claims += leaderboard(table.assign(cluster=clusters[table["item"]])).better.any(axis=None)
...     return round(float(claims / 300), 3)
>>> studies = {
...     "50 clusters of 10 items": [10] * 50,
...     "20 of 20 and 100 of 1": [20] * 20 + [1] * 100,
...     "5 of 60 and 200 of 1": [60] * 5 + [1] * 200,
... }
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     for name, sizes in studies.items():
...         print(name, cluster_claims(sizes))
50 clusters of 10 items 0.04
20 of 20 and 100 of 1 0.093
5 of 60 and 200 of 1 0.227

```

There are corrections for this in regression, but none that is common practice and published for every method here. So Evalica keeps the usual test and warns. Take the warning seriously: collect more clusters, or leave out the largest one and see whether the ranks stay.

The warning goes by the number of equal clusters that would be worth as much, the effective number of [Carter et al. (2017)](https://doi.org/10.1162/REST_a_00639): clusters that add the variances v to a score are worth (Σv){sup}`2` / Σv{sup}`2`. How much a cluster adds depends on how similar its items are, so we estimate one correlation within all the clusters from the data, as [Imbens and Kolesár (2016)](https://doi.org/10.1162/REST_a_00552) do in Section 4. MacKinnon et al. (2023) recommend this number as a warning, and Evalica uses it for nothing else.

`leaderboard`, `covariance` and `bootstrap` count the clusters themselves; without clusters, every item or vote is its own. When you pass your own `cov`, `draws` or `stderr` to `rank_intervals`, pass `n_clusters` too. Without it, the tests are normal, as if the clusters were many. Take five equal models with independent items:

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

Even so, few clusters can give intervals that are too narrow, as the standard errors come out too small on average. There is no exact limit: "few" ranges from fewer than 20 to fewer than 50 clusters (Cameron and Miller, 2015, Section VI). `leaderboard`, `covariance` and `bootstrap` warn when a model has fewer than 30 effective clusters, a rule of thumb within that range. Here, 40 workers voted, but one of them cast 41 of the 80 votes:

```pycon
>>> from evalica import Winner, bradley_terry, covariance
>>> workers = [0] * 40 + list(range(40))
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     fit = covariance(bradley_terry, ["a", "b"] * 40, ["b", "a"] * 40, [Winner.X] * 80, clusters=workers)
>>> print(caught[0].message)
only 3 effective clusters for ['a', 'b']; with fewer than 30, the intervals can be too narrow

```

The warning counts the clusters from the shares of the votes that each model won, before any fit, so it is the same for every method. But a difference can rest on fewer votes than either score: below, two groups of four equal models have 1,000 votes each, but only a few users, each with a taste of their own, compare models across the groups. Every model has hundreds of independent votes, and yet too many of the leaderboards have a false claim:

```pycon
>>> def linked_claims(n_users):
...     tastes = rng.normal(0, 2, (n_users, 8))
...     xs, ys = rng.integers(0, 4, 2000), rng.integers(0, 3, 2000)
...     ys, group = (xs + 1 + ys) % 4, np.repeat([0, 4], 1000)
...     users, left, right = np.arange(60) % n_users, rng.integers(0, 4, 60), rng.integers(4, 8, 60)
...     odds = np.append(np.ones(2000), np.exp(tastes[users, left] - tastes[users, right]))
...     winners = np.where(rng.random(2060) < odds / (1 + odds), Winner.X, Winner.Y)
...     xs, ys = np.append(xs + group, left), np.append(ys + group, right)
...     fit = covariance(bradley_terry, xs, ys, winners, clusters=np.append(np.arange(2000), 2000 + users))
...     return rank_intervals(fit).better.any(axis=None)
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     {n: round(float(np.mean([linked_claims(n) for _ in range(300)])), 3) for n in [3, 5, 20]}
{3: 0.19, 5: 0.083, 20: 0.027}
>>> print(caught[0].message)
only 3 effective clusters behind some differences for [2, 3, 1, 0, 5, 7, 6, 4]; with fewer than 30, the intervals can be too narrow

```

So for `bradley_terry` and `newman`, which place every model relative to the others, `covariance` and `bootstrap` also warn when fewer than 30 effective clusters decide a difference. They apply the same formula to the difference of two least-squares scores, with every vote counted once. That is an approximation: it depends only on who was compared with whom, not on who won. When groups of models rarely meet, find more users who link them, or rank each group on its own.

Without clusters, every vote is its own, so `covariance` and `bootstrap` also warn about a model with fewer than 30 votes, and `leaderboard` warns below 300 items: normal intervals are unreliable with fewer than a few hundred ([Bowyer et al., 2025](https://arxiv.org/abs/2503.01747)). The [SWE-bench](case-studies/swe-bench.ipynb) issues come from 12 repositories, too few to cluster on, and treating them as independent understates the uncertainty, so the case study shows both intervals and says so.

The units of [Krippendorff's alpha](agreement.md#related-units) can be related too, such as answers to the same question. `alpha_confidence_interval` and `alpha_bootstrap` take `clusters=`, and warn below 30 units or [clusters](agreement.md#uneven-clusters).

## Few Draws

`rank_intervals(..., draws=...)` takes the standard errors from the draws, and few draws make them uncertain, just as few clusters do. The tests then have at most one degree of freedom less than the draws. This follows `degf` of the R package [survey](https://cran.r-project.org/package=survey), which takes the rank of the matrix of resampling weights minus 1: no more than the draws, nor than the clusters they come from. So few draws make the rank intervals wide rather than wrong, unless the clusters are few too, as the two uncertainties then add up.

The score intervals, `low` and `high`, are percentiles of the draws, and percentiles need more draws than a standard error. Even with perfect draws, a 95% interval from B of them covers 95% · (B − 1) / (B + 1) on average: 94.1% for 200 and 94.8% for 1,000.

`rank_intervals` warns when an element has fewer than 200 draws: a standard error very seldom needs more ([Efron and Tibshirani, 1993](https://doi.org/10.1201/9780429246593), p. 52). For the percentiles, the warning also asks for ten draws beyond the confidence level, which is a rule of thumb: 200 for 95%, 1,000 for 99%. The intervals then miss at most a fifth more often than they should. Prefer 1,000 or more, the default of `bootstrap`.

## Skewed Draws

The t-test takes the difference between two scores as about normal. Some scores are far from it, such as times, prices, or ratios with a small denominator: their draws have a long tail on one side, but the standard error counts it on both. Then the ranks also depend on the scale. Here are the same draws, first as logarithms and then as they are:

```pycon
>>> rng = np.random.default_rng(0)
>>> logarithms = pd.Series({"model-a": 3.0, "model-b": 1.0, "model-c": 0.0})
>>> draws = pd.DataFrame(rng.normal(logarithms, [0.6, 0.2, 0.2], (1000, 3)), columns=logarithms.index)
>>> rank_intervals(logarithms, draws=draws).rank_low.tolist()
[1, 2, 3]
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     rank_intervals(np.exp(logarithms), draws=np.exp(draws)).rank_low.tolist()
[1, 1, 2]
>>> print(caught[0].message)
the draws of ['model-a'] are skewed, so the t-tests of the ranks can be wrong; use the percentile test

```

`rank_intervals` warns when the skewness of the draws of an element is above 1 or below −1, a rule of thumb usually credited to Bulmer (1979, p. 63). Take a scale on which the draws are about symmetric, such as logarithms, or the percentile test:

```pycon
>>> rank_intervals(np.exp(logarithms), draws=np.exp(draws), test="percentile").rank_low.tolist()
[1, 2, 3]

```

Its p-value is the share of the draws where the first model is not better than the second ([Liu and Singh, 1997](https://doi.org/10.1080/01621459.1997.10473624)), counted as if there were one more such draw, so that it is never 0 ([Phipson and Smyth, 2010](https://doi.org/10.2202/1544-6115.1585)). Only the order of the models in every draw matters, so every increasing function of the scores gives the same ranks. Holm's correction stays the same.

It is not the default for two reasons. First, it needs many draws. The smallest p-value is about one over their number, and it must pass the correction for all the ordered pairs: at 95%, ten models need 1,800 draws and twenty need 7,600. With fewer, no claim is possible, and `rank_intervals` raises `InsufficientDataError`. Second, percentiles do not allow for few items or clusters. Take three equal models with skewed scores, and count how often some model is called clearly better than another:

```pycon
>>> def skewed_claims(n_items, test):
...     claims = 0
...     for _ in range(300):
...         items = np.exp(rng.normal(size=(n_items, 3)))
...         means = items[rng.integers(n_items, size=(1000, n_items))].mean(axis=1)
...         board = rank_intervals(pd.Series(items.mean(axis=0)), draws=means, n_clusters=n_items, test=test)
...         claims += board.better.any(axis=None)
...     return round(float(claims / 300), 3)
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     {n: {test: skewed_claims(n, test) for test in ["t", "percentile"]} for n in [20, 200]}
{20: {'t': 0.04, 'percentile': 0.083}, 200: {'t': 0.043, 'percentile': 0.04}}

```

With few items, the percentile test makes too many false claims; with 200, both keep the promise.

## Looking More Than Once

The intervals hold for one look at the data. When you compute the leaderboard again and again as the votes come in, and stop as soon as some model is clearly better, every look is another chance of a false claim ([Armitage et al., 1969](https://doi.org/10.2307/2343787)). Here are five equal models again, with 100 new items before every look:

```pycon
>>> rng = np.random.default_rng(0)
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
{1: 0.04, 10: 0.157}
>>> false_stops(10, confidence_level=1 - 0.05 / 10)
0.023

```

Decide in advance how many times you will look, and divide the error between the looks: with K of them, pass `confidence_level=1 - 0.05 / K`. Whatever the number of models, the probability of a false claim at any look is then at most 5%, by the inequality of Bonferroni, as long as the intervals of every look are right on their own. Otherwise, look once, at the end. If the earlier votes also decide which pairs come next, this argument is [not enough](foundations.md#collecting-until-it-is-clear).

## Few Comparisons

`covariance` is a [sandwich estimator](methods.md#getting-intervals-for-any-method): correct for many comparisons, too small for few ([Kauermann and Carroll, 2001](https://doi.org/10.1198/016214501753382309)). A model with a handful of votes gets a standard error that looks reasonable and means nothing; in the [WebDev Arena](case-studies/webdev-arena.ipynb) data, one model has a single vote. The t-tests have one degree of freedom less than its votes, so its intervals are wide, but they can still be wrong, and `covariance` warns below 30 votes. After a single vote, nothing can be said: the score interval is infinite, and the rank interval has every place.

The average win rate suffers the most. After two or three comparisons, a pair of models often has a win rate of 0 or 1, and every resample of the bootstrap gives the same rate, as if it were certain. Both models then look more certain than they are. `covariance` does not take this method at all, because its first-order formula is worse still. Take ten equally good models with about 1,000 votes each and a new one with a few, and count how often some model is called clearly better than another:

```pycon
>>> from evalica import average_win_rate, bootstrap
>>> rng = np.random.default_rng(0)
>>> def new_model(uncertainty, n_votes):
...     claims = 0
...     for _ in range(100):
...         xs = np.append(rng.integers(0, 10, 5000), [10] * n_votes)
...         ys = np.append((xs[:5000] + rng.integers(1, 10, 5000)) % 10, rng.integers(0, 10, n_votes))
...         winners = rng.choice([Winner.X, Winner.Y], len(xs))
...         claims += rank_intervals(uncertainty(xs, ys, winners)).better.any(axis=None)
...     return round(float(claims / 100), 2)
>>> methods = {
...     "average win rate": lambda *votes: bootstrap(average_win_rate, *votes, n_resamples=200, random_state=rng),
...     "Bradley–Terry": lambda *votes: covariance(bradley_terry, *votes, smoothing=1.0),
... }
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     for name, uncertainty in methods.items():
...         print(name, {n_votes: new_model(uncertainty, n_votes) for n_votes in [1, 5, 10, 50, 300]})
average win rate {1: 0.03, 5: 0.25, 10: 0.36, 50: 0.22, 300: 0.06}
Bradley–Terry {1: 0.05, 5: 0.07, 10: 0.03, 50: 0.03, 300: 0.03}

```

So `bootstrap` gives an `OneSidedPairsWarning` when a win rate is 0 or 1. Then use `bradley_terry`, which learns about a model from all its votes together, or leave out the models with few votes. If you must rank by the average win rate, the [percentile test](#skewed-draws) makes fewer false claims, though still too many:

```pycon
>>> def few_votes(n_votes):
...     claims = {"t": 0, "percentile": 0}
...     for _ in range(100):
...         xs = np.append(rng.integers(0, 4, 1000), [4] * n_votes)
...         ys = np.append((xs[:1000] + rng.integers(1, 4, 1000)) % 4, rng.integers(0, 4, n_votes))
...         winners = rng.choice([Winner.X, Winner.Y], len(xs))
...         result = bootstrap(average_win_rate, xs, ys, winners, random_state=rng)
...         for test in claims:
...             claims[test] += int(rank_intervals(result, test=test).better.any(axis=None))
...     return {test: count / 100 for test, count in claims.items()}
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     {n_votes: few_votes(n_votes) for n_votes in [5, 10]}
{5: {'t': 0.47, 'percentile': 0.11}, 10: {'t': 0.32, 'percentile': 0.09}}

```

No interval fixes who met whom: in the average win rate, a model that met only weak opponents still looks strong.

A score whose interval has no width is not certain either. When the scores of a model never vary, `leaderboard` warns about it, unless Wilson's interval applies. The rank intervals make no claims from a difference that does not vary.

## Missing Results

`leaderboard` averages each model over the items it has, and reports the share it lacks as `missing`. A model that ran only on the easy items then looks better than it is. Decide before ranking whether a missing result is a failure, and fill it with zero if so. The [SWE-bench](case-studies/swe-bench.ipynb) case study shows both readings.

## Judges

An LLM judge is cheap and biased: it can prefer longer answers or answers from its own family ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)). Pass human scores on a random subset of the items as `human` to `leaderboard`, and the scores are corrected with prediction-powered inference ([Angelopoulos et al., 2023](https://arxiv.org/abs/2311.01453)): the bias of the judge vanishes as the human scores grow in number, whatever the judge, and a better judge gives narrower intervals. For one model with the judge scores f of all the items and the human scores y of some:

```pycon
>>> rng = np.random.default_rng(0)
>>> truth = (rng.random(1000) < 0.7).astype(float)
>>> f = np.where(rng.random(1000) < 0.2, 1.0, truth)  # the judge accepts some of the mistakes
>>> labelled = rng.permutation(1000) < 200
>>> y = truth[labelled]
>>> ratio = labelled.sum() / (~labelled).sum()
>>> weight = np.clip(np.cov(y, f[labelled], ddof=0)[0, 1] / ((1 + ratio) * f.var(ddof=1)), 0, 1)
>>> corrected = weight * f[~labelled].mean() + (y - weight * f[labelled]).mean()
>>> {
...     name: round(float(value), 3)
...     for name, value in [("judge", f.mean()), ("corrected", corrected), ("truth", truth.mean())]
... }
{'judge': 0.757, 'corrected': 0.71, 'truth': 0.678}

```

With a few human scores a small bias can remain, because the weight of the judge is estimated from the same scores. The subset must be random. Labelling only the hard items breaks the guarantee, and no code can detect that. Intervals measure sampling noise for a given judge, not whether the judge is right: in the [Same Words](case-studies/same-words.ipynb) case study, people prefer the longer answer 61.8% of the time, and the interval of an AI rater alone, from 37.2% to 53.7%, excludes them.

The human scores, not the judge's, decide how far to trust these intervals: 1,000 judged items do not help if only ten have a human score. So `leaderboard` counts the items, or the clusters, with human scores, both for its warning and for the correction C / (C − 1) of the variance. The paper needs only a consistent estimate of the variance, and the code of its authors leaves the correction out, which makes no difference for large samples. We keep it, because PPI++ with a useless judge is the classical estimate from the human scores alone (Angelopoulos et al., 2023, Section 2.2), and the intervals must then be the same as those of `leaderboard(human_scores)`. With clusters, the effects are summed within them, as [Broska and Howes (2026)](https://arxiv.org/abs/2610.09601) show for PPI++.

Before trusting a judge at all, check that the humans agree with each other (`alpha`, with `alpha_confidence_interval` for [its interval](agreement.md#confidence-interval)) and that the judge can replace them (`judge_check`, after [Calderon et al., 2025](https://aclanthology.org/2025.acl-long.782/)). The [Same Words](case-studies/same-words.ipynb) case study does both.

## What to Report

- The score with its interval, and the rank interval, for every model.
- Whether the rank intervals are simultaneous.
- The clusters, or why there are none.
- The number of items or comparisons per model, and how missing results were counted.
- That the winner's score is too high on average, or its score on new items.
