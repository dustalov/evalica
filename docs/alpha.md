# Alpha

`alpha` takes a matrix with one row per rater and one column per unit; a missing rating is `None` or NaN.

```pycon
>>> import pandas as pd
>>> from evalica import alpha
>>> data = pd.DataFrame(
...     [
...         [1, 1, None, 1],
...         [2, 2, 3, 2],
...         [3, 3, 3, 3],
...         [3, 3, 3, 3],
...         [2, 2, 2, 2],
...         [1, 2, 3, 4],
...         [4, 4, 4, 4],
...         [1, 1, 2, 1],
...         [2, 2, 2, 2],
...         [None, 5, 5, 5],
...         [None, None, 1, 1],
...     ]
... ).T
>>> result = alpha(data, distance="nominal")
>>> round(result.alpha, 3)
0.743

```

The distance is `nominal`, `ordinal`, `interval`, `ratio`, or a function. Choose it by what the labels are: `nominal` for categories, `ordinal` for ranks, `interval` for scores with equal steps, and `ratio` for amounts with a true zero, such as counts or durations. These data are the example of [Krippendorff (2011)](https://repository.upenn.edu/asc_papers/43), which gives alpha with all four distances:

```pycon
>>> distances = ["nominal", "ordinal", "interval", "ratio"]
>>> {distance: round(alpha(data, distance=distance).alpha, 3) for distance in distances}
{'nominal': 0.743, 'ordinal': 0.815, 'interval': 0.849, 'ratio': 0.797}

```

Strings are categorical labels, so `interval` and `ratio` need numbers; convert strings with `pd.to_numeric` first.

## Why the Interval Resamples Whole Units

`alpha` follows Krippendorff's definition. Its interval does not follow the algorithm that [Krippendorff (2006)](https://www.asc.upenn.edu/sites/default/files/2021-03/Algorithm%20for%20Bootstrapping%20a%20Distribution%20of%20Alpha.pdf) proposed for it, although KALPHA, the macro for SPSS and SAS, does. The two differ in what they draw:

| | Krippendorff (2006) | `alpha_bootstrap` |
|---|---|---|
| One draw | a pair of ratings, from the pairs of all the units | a whole unit, with all its ratings |
| Expected disagreement | kept from the data | computed again for every resample |

[Zapf et al. (2016)](https://doi.org/10.1186/s12874-016-0200-9) tested Krippendorff's algorithm in simulations with 100 units: its 95% intervals contained the true alpha in 60% of the cases (the median over their scenarios). They name the reason: drawing single pairs ignores that the ratings of one unit depend on each other. Ten raters give 45 pairs per unit, but not 45 independent pieces of evidence. They resample whole units instead, found the coverage close to 95%, and recommend it. The bootstrap of alpha in statsmodels makes the same choice for the same reason.

You can check the coverage yourself. Ten raters report one of two equally likely labels, each correctly with probability 0.8. Two raters then differ with probability 2 · 0.8 · 0.2 = 0.32, and by chance with probability 0.5, so the true alpha is 1 − 0.32 / 0.5 = 0.36:

```pycon
>>> import numpy as np
>>> from evalica import alpha_bootstrap
>>> rng = np.random.default_rng(0)
>>> hits = 0
>>> for seed in range(400):
...     labels = rng.random(100) < 0.5
...     ratings = np.where(rng.random((10, 100)) < 0.8, labels, ~labels).astype(int)
...     result = alpha_bootstrap(pd.DataFrame(ratings), n_resamples=500, random_state=seed)
...     hits += result.low <= 0.36 <= result.high
>>> hits / 400
0.935

```

Expect other numbers than from KALPHA: about the same with two raters, and usually a wider interval with more. The interval assumes that the units are independent and many; with fewer than 30, `alpha_bootstrap` warns, as `leaderboard` does for clusters. It describes the raters at hand, not other raters.

## Ratings without Variation

When all the ratings are the same, both the observed and the expected disagreement are zero, and alpha is 1 − 0 / 0. The sources disagree on what to return:

| Source | Alpha |
|---|---|
| [Krippendorff (2006)](https://www.asc.upenn.edu/sites/default/files/2021-03/Algorithm%20for%20Bootstrapping%20a%20Distribution%20of%20Alpha.pdf) | 0, "by definition" |
| [irr](https://github.com/cran/irr/blob/master/R/kripp.alpha.R) for R | 1 |
| [statsmodels](https://www.statsmodels.org/devel/generated/statsmodels.stats.inter_rater.krippendorff_alpha.html) | NaN |
| Evalica | `NoVariationError` |

The raters may agree perfectly, or may never have seen a unit that deserves another label; such data cannot tell. A 0 reads as no agreement and a 1 as perfect agreement, and both would be made up, so Evalica raises an error. A resample without variation has no alpha either: `alpha_bootstrap` leaves it out of the interval and warns how many there were.

```{eval-rst}
.. autofunction:: evalica.alpha

.. autoclass:: evalica.AlphaResult
   :members:

.. autofunction:: evalica.alpha_bootstrap

.. autoclass:: evalica.AlphaBootstrapResult
   :members:

.. autodata:: evalica.DistanceName

.. autoclass:: evalica.DistanceFunc
   :special-members: __call__
```
