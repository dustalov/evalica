# Statistical Foundations

This page says what every number in Evalica estimates, why the method behind it is right, what it assumes, and when not to use it. Read it before you choose Evalica, or one of its methods, for a decision that matters. [Choosing a Pairwise Method](methods.md) and [Reading a Leaderboard](uncertainty.md) show the methods at work, with code.

In short:

- **The methods are standard.** Means, ratios, maximum likelihood, clustered standard errors, t-tests and Holm's correction, each with its source. The few choices of our own are [listed below](#what-we-add), with the evidence for each.
- **The intervals are approximate.** They rest on theory for large samples. We test them by simulation, and Evalica warns when the data are few, but no formula here is exact for all data.
- **"Clearly better" is a claim. "Tied" is not.** The data support the first with a controlled risk of error. The second says only that they cannot tell the models apart, not that the models are equal.
- **The mathematics covers the noise of sampling, nothing else.** A biased judge, a leaked benchmark or the wrong prompts give narrow intervals around a wrong number.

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

## From a Sample to a Standard Error

A 95% interval is a range computed in such a way that it contains the true value for 95% of the samples that we could have drawn. So the data must be a sample of something larger. For a benchmark, that is all the tasks that its items stand for ([Miller, 2024](https://arxiv.org/abs/2411.00640), makes this case for language models). If the benchmark itself is all that you care about, and another run would give the same answers, there is nothing left to be uncertain about. If only the runs vary, the intervals are wider than you need, because they also count the differences between the items ([Abadie et al., 2020](https://doi.org/10.3982/ECTA12675), show this for a population seen in full).

The closed forms in Evalica follow one recipe. The *effect* of an item, or of a vote, is how fast the score changes when this item starts to count more. The effects add up to zero; where they do not, as in `counting`, we subtract their average. For C independent clusters, the variance of the score is

```text
C / (C − 1) · Σ over clusters (Σ effects within the cluster)²
```

and the covariance of two scores multiplies the sums of the one by those of the other. Without clusters, every item is a cluster. For a mean, the effect of an item is (score − mean) / n, and the recipe gives the usual variance of a mean, s² / n; the standard error is its square root. The other methods differ in the effect:

| Score | Effect of one item or vote | Source |
|---|---|---|
| Mean | (y − mean) / n | textbook |
| Ratio R of the sums of y and x | (y − R · x) / Σx | Cochran (1977), *Sampling Techniques*, Chapter 6 |
| Bradley–Terry, Newman | the inverse of the information times the score function, which gives the sandwich estimator | [White (1982)](https://doi.org/10.2307/1912526) |
| Counting, eigenvector, PageRank | the derivative with respect to the weight of the vote | [Efron (1981)](https://doi.org/10.1093/biomet/68.3.589) |
| Judge correction | the sum of the effects on its two means | [Angelopoulos et al. (2023)](https://arxiv.org/abs/2311.01453) |
| Krippendorff's alpha | the derivative with respect to the weight of the unit | [Gwet (2015)](https://www.researchgate.net/publication/267823285), [corrected](agreement.md#where-the-formula-comes-from) |

**Why it is right.** The sum of many independent effects with a finite variance, none of which dominates, is close to normal by the central limit theorem. So is a smooth function of such sums, which is the delta method, and so is an estimate that maximizes a smooth likelihood ([van der Vaart, 1998](https://doi.org/10.1017/CBO9780511802256), Chapters 3 and 5). Summing within the clusters first allows for any dependence inside them ([Liang and Zeger, 1986](https://doi.org/10.1093/biomet/73.1.13); [Cameron and Miller, 2015](https://doi.org/10.3368/jhr.50.2.317)). Models scored on the same items share these effects, so their covariance accounts for the pairing without a model of it.

**When it is not.** The recipe needs independent clusters, many of them, and none that decides the result alone. The intervals are too narrow when

- items or votes are related and nobody said so: pass [clusters](uncertainty.md#dependent-items);
- there are few clusters, or one of them is most of the data: Evalica [counts the effective ones](uncertainty.md#dependent-items) and warns, but [collect more](uncertainty.md#dependent-items);
- the data depend on each other in two ways at once, such as votes that share a user *and* a prompt: Evalica takes one kind of cluster at a time, and the estimator for both ([Cameron et al., 2011](https://doi.org/10.1198/jbes.2010.07136)) is not here. Try both kinds and take the wider interval as the least that the data allow: with equal parts of the noise from users and from prompts, it has only half of the variance.

## From Standard Errors to Claims

For every two models, two one-sided t-tests ask whether the first is better than the second, and the second than the first. We use Student's t rather than the normal distribution, because with few clusters the standard error is itself uncertain. Its degrees of freedom are the [effective number of clusters](uncertainty.md#dependent-items) less one.

**Why it is right.** Take the mean of independent normal values, which may all have different variances. The t-test with one degree of freedom less than their number then makes no more false claims than its level says, for one-sided levels up to 4.2%, which are two-sided ones up to 8.3% ([Bakirov and Székely, 2006](https://doi.org/10.1007/s10958-006-0366-5)). This carries over to estimates made in each cluster separately, if the clusters are large ([Ibragimov and Müller, 2010](https://doi.org/10.1198/jbes.2009.08046)). At the default confidence level of 95%, no claim about ranks has a one-sided level above 2.5%. The theorem weighs all the clusters equally, and Evalica fits all of them together. For clusters of different sizes there is no such guarantee. Counting the effective ones is an approximation. [MacKinnon and Webb (2017)](https://doi.org/10.1002/jae.2508) test it in simulated regressions: it usually improves on counting all the clusters, but it is not always reliable. With very uneven clusters, it is too cautious, so it can miss real differences; in some designs, it makes somewhat too many false claims. They prefer the wild cluster bootstrap, which Evalica does not have. We [simulate our use of it](uncertainty.md#dependent-items) on leaderboards.

**When it is not.** The t-test is sensitive to lopsided data, and the more so, the smaller the level:

- Nearly perfect scores are lopsided, and so are costs and latencies. This matters most when one model has far fewer items than another: in our simulation, up to 24% of the leaderboards had a false claim with 30 items against 1,000, and at most 7% with 300. Evalica [warns below 300 items](uncertainty.md#few-items-and-perfect-scores), and does not compare a model whose scores never vary with one that has more items or clusters.
- With many models, there are many tests, and each must pass a tiny level: with 100 models, the first of 9,900 tests must reach 0.0005% on one side. The t-test keeps its accuracy only while the logarithm of the number of tests is small compared with the cube root of the number of independent items or clusters, and only if the tails of the scores are not too long ([Fan et al., 2007](https://doi.org/10.1198/016214507000000969); [Delaigle et al., 2011](https://doi.org/10.1111/j.1467-9868.2010.00761.x)). For 9,900 tests, the logarithm is 9.2, and the cube root of 1,000 items is 10. So with that many models and lopsided scores, even a thousand items are not many: take the claims as approximate, or rank fewer models.

## From Claims to Ranks

[Holm's correction (1979)](https://www.jstor.org/stable/4615733) keeps the probability of even one false claim among all the tests at 5% or less, however the tests depend on each other, as long as each test is right on its own. This is the default; with `simultaneous=False`, it covers the tests of one model, chosen in advance. The rank intervals count the claims: `rank_low` is one plus the number of models clearly better than this one, and `rank_high` is the number of models less those clearly worse.

**Why it is right.** Suppose that no claim is false. Then the models claimed to be better really are better, so the true rank is at least `rank_low`; and those claimed to be worse really are worse, so it is at most `rank_high`. If models are exactly equal, this is true of every place that they share. This happens with probability 95% or more, and then *all* the rank intervals hold together. It is Theorem 2.1 of [Bazylik et al. (2024)](https://arxiv.org/abs/2402.00192), on the intervals of [Mogstad et al. (2024)](https://doi.org/10.1093/restud/rdad006).

**What follows from it.**

- The models with `tied_with_leader` include the best one with probability 95% or more. For this question alone there are sharper tools, such as the comparisons with the best of [Hsu (1984)](https://doi.org/10.1214/aos/1176346732) and the confidence set of [Hansen et al. (2011)](https://doi.org/10.3982/ECTA5771). Ours answers it for every place at once, so it is more cautious.
- A tie is no evidence of equality. With few items, everything is tied. To show that two models are about equally good, choose in advance the largest difference that does not matter, and collect enough items to exclude a larger one; read the difference and its standard error, not the ranks.
- The guarantee is as good as the t-tests under it, and it is for [one look](#collecting-until-it-is-clear) at the data.

## Score Intervals and the Winner's Curse

`low` and `high` hold for one model at a time, chosen before looking. Of 20 models, expect one to miss its 95% interval. The leader is worse off, because it is chosen for its high score: some of that score is luck. For equal models on separate items, equally many for each, and exact intervals, the interval of whichever comes first contains the true score with this probability, by the number of models:

```pycon
>>> {models: round(0.975**models - 0.025**models, 2) for models in [1, 2, 5, 10, 30]}
{1: 0.95, 2: 0.95, 5: 0.88, 10: 0.78, 30: 0.47}

```

The more models are close to the top, and the wider their intervals, the more the winning score exaggerates. [Andrews et al. (2024)](https://doi.org/10.1093/qje/qjad043) give intervals that allow for this; Evalica does not have them. The rank intervals are not affected, as by default they hold for all the models at once. So compare models by their ranks, and before you quote the score of the winner, score it again on new items.

## Method by Method

### Means and Ratios

`leaderboard` needs no model of how the scores arise, only that their average means something. That makes it the safest method here: if you have a score for every model and item, use it rather than a pairwise method.

A ratio of totals is close to normal only when the denominator is stable (Cochran, 1977, Chapter 6). It is not when a few long texts or expensive tasks make up most of it, or when most of the errors are in a few items. Evalica counts the effective items of both totals and warns when they are few.

A [missing result](uncertainty.md#missing-results) must be missing completely at random: for a reason that has nothing to do with the score, nor with how hard the item is ([Rubin, 1976](https://doi.org/10.1093/biomet/63.3.581)). A model that failed on the hard items and is averaged over the rest looks better than it is.

### Bradley–Terry and Newman

Both are fitted by maximum likelihood. Without `smoothing`, the strengths exist, and are unique up to their scale, exactly when, however you split the models into two groups, each group has a win or a tie against the other ([Ford, 1957](https://doi.org/10.2307/2308513); [Hunter, 2004](https://doi.org/10.1214/aos/1079120141)). `newman` also needs [enough wins among the ties](methods.md#start-with-bradleyterry). Evalica checks this and raises an error otherwise.

A tie in `bradley_terry` counts as half a win, so the likelihood is only a quasi-likelihood ([Wedderburn, 1974](https://doi.org/10.1093/biomet/61.3.439)). The scores still find the right strengths if the share of wins plus half the share of ties follows the model, and the sandwich gives the right errors whatever the variance of the results. `newman` assumes something else about ties: how likely they are between models of given strengths. If ties are common, compare the two.

The model says that one number per model predicts every pair. When this is wrong, the scores are the best approximation *for the pairs that met in these data*, and the standard errors are right for this approximation ([White, 1982](https://doi.org/10.2307/1912526)). With other pairs, the approximation is another one. Take three models that beat each other in a circle, 70% of the time each. None is the best, and with equally many votes for every pair the ranks say so. When most of the votes are between `a` and `b`, they do not:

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

Two options change what is estimated:

- `weights` say how much a vote counts, not how many votes there were. A vote with weight 100 is still one vote, with one piece of evidence. Expand counts into rows.
- `smoothing` pulls the scores towards each other. The intervals are then around the smoothed scores, not the true ones, which matters most with few votes. Use as little as the data need.

### Average Win Rate and Counting

These describe the votes and assume no model, but they do not correct for the opponents: a model that met only weak ones looks strong. Use `average_win_rate` only when every model met the same opponents, and `counting` only when it also met them equally often. The uncertainty of `average_win_rate` comes from the bootstrap, and with a few votes for a pair, above all when one model won them all, it is [far too small](uncertainty.md#few-comparisons). Evalica warns about this; `bradley_terry` does better.

### Eigenvector and PageRank

These are descriptions of a network, not estimates of a strength. The intervals are for the same description of all the votes that yours are a sample of. They cannot say that a model has a low score only because it is new: PageRank puts even the best newcomer [clearly below](methods.md#a-new-model) weaker models. Use them only when all the models have about the same number of votes, against similar opponents.

### Elo

Elo is a recursion, not an estimate of a fixed quantity: the rating is a weighted memory of the last games. `bootstrap` keeps the games in their order and counts each of them zero, one or more times, so its intervals tell how much the final rating varies *with this order and this many games*. They do not tell how far the rating is from where it will settle. A new model starts at the average, and until it has played enough, it is [clearly in the wrong place](methods.md#a-new-model). Use Elo to follow players whose strength changes, not to compare models that do not.

### Correcting a Judge

`leaderboard(judge, human=...)` is PPI++ ([Angelopoulos et al., 2023](https://arxiv.org/abs/2311.01453)). It takes the mean of the judge on the items without a human score, times a weight between 0 and 1, and adds the mean of what the weighted judge misses on the items with one. The better the judge predicts people, the larger the weight. For large samples, the result is right for *any* judge, however biased, because the error is measured, not assumed. This rests on how the items were chosen for labelling: at random, each with the same chance, and not used to tune the judge. If you label the hard items, the answer is wrong, and no code can see it.

It is no free lunch. For many independent items, the interval is never wider than that from the human scores alone. With few human scores and a poor judge, it can be: the correlation between the two must be more than about 1 / √(n − 2) for n human scores ([Mani et al., 2025](https://arxiv.org/abs/2505.20178)). With clusters, it can be too, as the weight is chosen from the items and not from the clusters; the interval is still right, only wider. The result estimates what *these people* would say about all the items. If they are wrong, so is the corrected score.

### Can a Judge Replace a Person?

`judge_check` is the test of [Calderon et al. (2025)](https://aclanthology.org/2025.acl-long.782/), with [one more item for each side](judges.md#one-more-win-for-each-side). It asks about one annotator at a time and corrects with [Benjamini and Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998), which keeps the expected share of wrong replacements at `q` or less, whatever the dependence between the tests. This is as good as the t-tests under it, and they are [not exact](judges.md#one-more-win-for-each-side). Annotators with fewer than `min_items` items are not tested and do not count.

`passed` is a rule on top, at least half of the annotators, and `q` is not exactly its error rate. If the judge can replace nobody, it passes with probability `q` at most. If it can replace some annotators, but fewer than half, the probability can be larger. Say that t of m annotators can be replaced, and that passing takes r, the smallest number that is half of them. When the judge passes, it replaces r annotators or more, and at most t of them rightly, so at least (r − t) / r of its replacements are wrong. The expected share of wrong ones is at most q · (m − t) / m, so by Markov's inequality the judge passes with a probability of at most q · (m − t) / m · r / (r − t). In the worst case, one replacement short of half:

```pycon
>>> from math import ceil
>>> def largest_error(m, q=0.05):
...     r = ceil(m / 2)
...     t = r - 1
...     return round(q * (m - t) / m * r / (r - t), 2)
>>> {annotators: largest_error(annotators) for annotators in [3, 5, 9, 13]}
{3: 0.07, 5: 0.09, 9: 0.14, 13: 0.19}

```

With three annotators this hardly matters. With more, read the table of annotators rather than `passed` alone, or pass a smaller `q`. A formal test of "at least half" is another one ([Benjamini and Heller, 2008](https://doi.org/10.1111/j.1541-0420.2007.00984.x)). There are no clusters in this test, so take one item per document. With `scoring="neg_rmse"`, `epsilon` is still a difference between shares of items won, not between errors.

### Krippendorff's Alpha

The interval is for *these* raters on other units, not for other raters. It is computed on the scale of Fisher's z, which keeps it between −1 and 1, and it needs units on which the raters disagree: with three on average, its coverage [falls to 80%](agreement.md#rare-disagreement) in one of our simulations, and Evalica warns below ten. A missing rating must be missing completely at random, as a missing score. Alpha says that raters agree, not that they are right.

### The Bootstrap

`bootstrap` draws the votes, or whole clusters of them, again with replacement and refits. It rests on the same theory as the closed forms and assumes the same independent clusters, so it is no remedy for few of them. Its `low` and `high` are percentiles of the draws, which are not widened for few clusters; the ranks are. Prefer `covariance` where it exists: it is as good for large samples and needs no seed. Use `bootstrap` for `average_win_rate`, for `elo`, for your own methods, and to check a closed form.

### Collecting until It Is Clear

`next_pairs` proposes the pairs whose order is still open, and this changes the statistics twice. First, every round is another look at the data. Second, the votes are no longer independent of the past, as what was collected depends on who was ahead. Averages of such data can be biased ([Nie et al., 2018](https://arxiv.org/abs/1708.01977)), and the usual intervals may not hold even for large samples ([Zhang et al., 2020](https://arxiv.org/abs/2002.03217); [Hadad et al., 2021](https://doi.org/10.1073/pnas.2014602118)).

Fix the largest number of rounds K in advance and pass `confidence_level=1 - 0.05 / K`. This [allows for the looks](uncertainty.md#looking-more-than-once). For the dependence on the past, it is a rule of thumb without a proof, so we try it. Four models are equally good, and one is worse. There are 200 votes to start and ten looks, with 100 votes on the proposed pairs after each, and the worse model soon drops out of them. How often does some look call a model clearly better than one of the best?

```pycon
>>> import warnings
>>> import numpy as np
>>> from scipy.special import expit
>>> from evalica import next_pairs
>>> rng = np.random.default_rng(0)
>>> strengths = np.array([0, 0, 0, 0, -1])
>>> def vote(xs, ys):
...     return np.where(rng.random(len(xs)) < expit(strengths[xs] - strengths[ys]), Winner.X, Winner.Y)
>>> def false_claims(confidence_level):
...     claims = 0
...     for _ in range(200):
...         xs = rng.integers(0, 5, 200)
...         ys = (xs + rng.integers(1, 5, 200)) % 5
...         winners = vote(xs, ys)
...         for _ in range(10):
...             board = rank_intervals(covariance(bradley_terry, xs, ys, winners), confidence_level=confidence_level)
...             if board.better[[0, 1, 2, 3]].any(axis=None):
...                 claims += 1
...                 break
...             pairs = next_pairs(board, top=1, size=100, random_state=rng)
...             xs, ys = np.append(xs, pairs.x), np.append(ys, pairs.y)
...             winners = np.append(winners, vote(pairs.x, pairs.y))
...     return claims / 200
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     {"95%": false_claims(0.95), "95%, divided by ten looks": false_claims(1 - 0.05 / 10)}
{'95%': 0.095, '95%, divided by ten looks': 0.01}

```

The rule works here, and in six more simulations with 5 or 10 models and 1,000 rounds each, where the share was below 1%. In all of them, the model of Bradley–Terry holds. That is evidence, not a proof. Sequential methods with a proof exist ([Howard et al., 2021](https://doi.org/10.1214/20-AOS1991)); Evalica does not have them. For a decision that matters, collect with `next_pairs`, then confirm the winner on new votes, collected without looking.

## What We Add

Where the literature stops, we had to choose. None of these choices has a theorem behind it for the case where we use it, so each has other evidence.

| Our choice | It extends | The evidence |
|---|---|---|
| No claim about a model whose scores never vary, when it has fewer items or clusters than the other, or when its human scores never vary | the t-test, which needs a variance | models with 30 and with 1,000 items: [Few Items](uncertainty.md#few-items-and-perfect-scores); 15 human scores per model, in the tests |
| Effective clusters for every difference of every method, rounded down, at least 2 | [Carter et al. (2017)](https://doi.org/10.1162/REST_a_00639) and [Imbens and Kolesár (2016)](https://doi.org/10.1162/REST_a_00552) for regression, tested by [MacKinnon and Webb (2017)](https://doi.org/10.1002/jae.2508) | uneven clusters, and groups of models linked by few users: [Dependent Items](uncertainty.md#dependent-items) |
| Two models with different numbers of clusters: the smaller number for t, the geometric mean of the two corrections C / (C − 1) | Welch's test, for separate samples; the geometric mean keeps the covariance valid | models with 30 and with 1,000 items: [Few Items](uncertainty.md#few-items-and-perfect-scores); missing results, in the tests |
| C / (C − 1) from the human scores in the judge correction | the classical estimate, which it must equal for a useless judge ([Judges](uncertainty.md#judges)) | 15 human scores per model, in the tests |
| No strengths for groups linked by less than 0.001% of their votes | the condition of Ford (1957), which asks for one | below it, the iterations [stop too early](methods.md#start-with-bradleyterry) |
| One more item for each side in `judge_check` | [Bonett and Price (2012)](https://doi.org/10.3102/1076998611411915), from an interval to a test | exact error rates: [One More Win for Each Side](judges.md#one-more-win-for-each-side) |
| No more degrees of freedom than draws less one | the R package [survey](https://cran.r-project.org/package=survey) | few draws: [Few Draws](uncertainty.md#few-draws) |
| Fisher's z for alpha with any number of raters | [Hughes (2022)](https://arxiv.org/abs/2210.13265), whose scale is Fisher's z for two raters | coverage for three raters: [Where the Formula Comes From](agreement.md#where-the-formula-comes-from) |
| The changes to Gwet's formula for alpha | [Gwet (2015)](https://www.researchgate.net/publication/267823285) | equal to the numeric derivative: [Where the Formula Comes From](agreement.md#where-the-formula-comes-from) |
| Warnings below 30 clusters, 300 items, 200 draws and 10 disagreements | ranges in the literature | these are rules of thumb, not limits: data above them can be too few, and below them enough |

## How We Check

- **Twice.** Every method is written in plain Python from its source, and again in Rust. The tests require the same results from both.
- **Against the sources.** The [case studies](index.md#what-evalica-answers) first reproduce a published number. The sandwich, the derivatives and the standard error of alpha are compared with numeric derivatives.
- **By simulation.** [`test_coverage.py`](https://github.com/dustalov/evalica/blob/master/python/evalica/test_coverage.py) simulates data where the truth is known, for few items, few and uneven clusters, missing results, new models, few human labels and more, and requires that the intervals contain the truth as often as they promise. Where an assumption is broken on purpose, it checks that they do not.
- **In this documentation.** The numbers under a code block come from that code, which runs in the tests.

A simulation shows that a method works where we looked. If your data look different, simulate them: it takes the few lines shown on these pages.

## Before a Decision That Matters

1. Write down the question, the models and the confidence level before you see the results.
2. Say what the items, votes or units are a sample of. If you cannot, the intervals do not mean what you want.
3. Find what they share, such as a user, a document or a repository, and pass it as clusters.
4. Run [`lint`](check-data.md), and act on the warnings rather than silencing them.
5. Prefer `leaderboard` on per-item scores. For votes, prefer `bradley_terry` with `covariance`, or `newman` when ties are common.
6. Compare models by `rank_low` and `rank_high`, and report the ties.
7. Look once, or fix the number of looks.
8. Try another reasonable choice, such as another method, other clusters, or without the largest user. In the data of Chatbot Arena, dropping 0.003% of the votes, chosen for the purpose, changed the top model ([Huang et al., 2025](https://arxiv.org/abs/2508.11847)).
9. Confirm the winner on new data.

## What No Interval Can Tell

- **Whether the benchmark measures what you need**, or whether the models saw it in training.
- **Whether the comparison was fair.** Testing many private variants and publishing the best, or showing some models more often, tilts a leaderboard without a trace in the votes ([Singh et al., 2025](https://arxiv.org/abs/2504.20879)).
- **Whether the raters or the judge are right.** Agreement is not truth.
- **What another run would give.** With one answer per item, the randomness of the model is part of the noise between the items, but another prompt, version or training run is another model.
- **What will hold tomorrow.** Models behind an interface, judges and users change.
- **Whether a difference matters.** With enough items, any difference is clear. Look at its size.
