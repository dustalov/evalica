# Measuring Agreement

Krippendorff's alpha tells how well several raters agree beyond chance. The [reference](alpha.md) lists every option. The examples without tabs are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options.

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

Ratings listed one per row, with their rater and unit, become such a matrix with `pivot`:

```pycon
>>> ratings = pd.DataFrame(
...     [
...         ("ann", "q1", "yes"),
...         ("ann", "q2", "no"),
...         ("bob", "q1", "yes"),
...         ("bob", "q2", "yes"),
...         ("cat", "q2", "no"),
...     ],
...     columns=["rater", "unit", "label"],
... )
>>> round(alpha(ratings.pivot(index="rater", columns="unit", values="label")).alpha, 3)
0.333

```

The distance is `nominal`, `ordinal`, `interval`, `ratio`, or a function. Choose it by what the labels are: `nominal` for categories, `ordinal` for ranks, `interval` for scores with equal steps, and `ratio` for amounts with a true zero, such as counts or durations. For anything else, [write your own](#a-distance-of-your-own). Ratings and distances whose sums do not fit in floating-point numbers are rejected; rescale them, which does not change alpha. These data are the example of [Krippendorff (2011)](https://repository.upenn.edu/asc_papers/43), which gives alpha with all four distances:

```pycon
>>> distances = ["nominal", "ordinal", "interval", "ratio"]
>>> {distance: round(alpha(data, distance=distance).alpha, 3) for distance in distances}
{'nominal': 0.743, 'ordinal': 0.815, 'interval': 0.849, 'ratio': 0.797}

```

Strings are categorical labels, so the other distances need numbers. Convert strings of digits with `pd.to_numeric`, and number words in their order, as Evalica does not know that "fair" is between "poor" and "good":

```pycon
>>> grades = pd.DataFrame([["poor", "fair", "good", "good"], ["poor", "good", "good", "fair"]])
>>> order = {"poor": 1, "fair": 2, "good": 3}
>>> round(alpha(grades.apply(lambda column: column.map(order)), distance="ordinal").alpha, 3)
0.562

```

## A Distance of Your Own

When a rater can give a unit several labels, the rating is a set. The `nominal` distance then takes "rude" and "rude and spam" for a complete disagreement, although the raters agree on one label. MASI ([Passonneau, 2006](https://aclanthology.org/L06-1392/)) is a distance made for this case: one minus the share of common labels, multiplied by 2/3 if one set contains the other, and by 1/3 if each has a label that the other does not.

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> def masi(left, right):
...     shared = len(left & right) / len(left | right)
...     if left == right:
...         return 0.0
...     if left <= right or right <= left:
...         return 1 - 2 / 3 * shared
...     return 1 - 1 / 3 * shared
>>> labels = pd.DataFrame(
...     [
...         ["rude", "rude spam", "spam", "off-topic", "rude", "spam"],
...         ["rude spam", "rude spam", "spam", "off-topic", "rude", "off-topic spam"],
...     ]
... )
>>> sets = labels.apply(lambda unit: unit.str.split().map(frozenset))
>>> print(f"{alpha(sets).alpha:.3f} {alpha(sets, distance=masi).alpha:.3f}")
0.607 0.694

```

A function takes two ratings as they are in the data. NLTK has this one as `nltk.metrics.distance.masi_distance`.
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{alpha::{Distance, alpha_from_factorized}, ndarray::{Array2, array}};
use std::collections::BTreeSet;

fn masi(left: &BTreeSet<&str>, right: &BTreeSet<&str>) -> f64 {
    let shared = left.intersection(right).count() as f64 / left.union(right).count() as f64;

    if left == right {
        0.0
    } else if left.is_subset(right) || right.is_subset(left) {
        1.0 - 2.0 / 3.0 * shared
    } else {
        1.0 - 1.0 / 3.0 * shared
    }
}

fn main() -> Result<(), evalica::Error> {
    // one row per unit, one column per rater: the index of the rating in `labels`, or -1 if missing
    let codes = array![[0, 1], [1, 1], [2, 2], [3, 3], [0, 0], [2, 4]];
    let labels = ["rude", "rude spam", "spam", "off-topic", "off-topic spam"]
        .map(|label| label.split(' ').collect::<BTreeSet<_>>());
    let values = [0.0, 1.0, 2.0, 3.0, 4.0]; // only their number matters here

    let distances = Array2::from_shape_fn((5, 5), |(i, j)| masi(&labels[i], &labels[j]));

    let (nominal, ..) = alpha_from_factorized(&codes.view(), &values, Distance::Nominal)?;
    let (custom, ..) = alpha_from_factorized(&codes.view(), &values, Distance::CustomMatrix(distances))?;

    println!("{nominal:.3} {custom:.3}");
    // 0.607 0.694

    Ok(())
}
```

When the ratings are numbers, `Distance::CustomFunc` takes a function of two of them, such as `|left, right| (left - right).abs()`. It cannot capture variables, so other ratings need a matrix, as here.
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { alpha } = require("evalica");

function masi(left, right) {
    const common = left.filter((label) => right.includes(label)).length;
    const shared = common / new Set([...left, ...right]).size;

    if (common === left.length && common === right.length) return 0;
    if (common === left.length || common === right.length) return 1 - 2 / 3 * shared;
    return 1 - 1 / 3 * shared;
}

// one row per unit, one column per rater: the index of the rating in `labels`, or -1 if missing
const codes = [[0, 1], [1, 1], [2, 2], [3, 3], [0, 0], [2, 4]];
const labels = [["rude"], ["rude", "spam"], ["spam"], ["off-topic"], ["off-topic", "spam"]];
const values = [0, 1, 2, 3, 4];

const nominal = alpha(codes.flat(), values, codes.length, 2);
const custom = alpha(codes.flat(), values, codes.length, 2, {
    distance: (left, right) => masi(labels[left], labels[right]),
});

console.log(nominal.alpha.toFixed(3), custom.alpha.toFixed(3));
// 0.607 0.694
```

A function takes two of the `values`, which are numbers, so the other ratings are found by their index, as here.
:::
::::

A distance must be finite and non-negative. Alpha uses it as it is, not squared: `interval` is already the squared difference. The distance from a rating to itself is always 0, and if the function is not symmetric, alpha uses the mean of both directions. The confidence interval, the bootstrap and `lint.ratings` take the same function. It runs for every pair of values before the computation, not again for every resample, and any error in it reaches you unchanged.

Choose the distance before you see the result: another distance gives another alpha, and picking the highest one says nothing about the raters. The [GoEmotions case study](case-studies/go-emotions.ipynb) compares three distances on real ratings.

## Confidence Interval

`alpha_confidence_interval` gives alpha with its standard error and confidence interval. It is a formula, so there are no resamples and no seed:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> from evalica import alpha_confidence_interval
>>> result = alpha_confidence_interval(data, distance="nominal")
>>> print(f"{result.alpha:.3f} ± {result.stderr:.3f}, 95% CI [{result.low:.3f}, {result.high:.3f}]")
0.743 ± 0.142, 95% CI [0.297, 0.934]

```
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{alpha::{Distance, alpha_confidence_interval_from_factorized}, ndarray::array};

fn main() -> Result<(), evalica::Error> {
    // one row per unit, one column per rater: the index of the rating in `values`, or -1 if missing
    let codes = array![
        [0, 0, -1, 0],
        [1, 1, 2, 1],
        [2, 2, 2, 2],
        [2, 2, 2, 2],
        [1, 1, 1, 1],
        [0, 1, 2, 3],
        [3, 3, 3, 3],
        [0, 0, 1, 0],
        [1, 1, 1, 1],
        [-1, 4, 4, 4],
        [-1, -1, 0, 0]
    ];
    let values = [1.0, 2.0, 3.0, 4.0, 5.0];
    let clusters: Vec<usize> = (0..codes.nrows()).collect(); // every unit is its own cluster

    let result = alpha_confidence_interval_from_factorized(&codes.view(), &values, Distance::Nominal, &clusters, 0.95)?;

    println!("{:.3} ± {:.3}, 95% CI [{:.3}, {:.3}]", result.alpha, result.stderr, result.low, result.high);
    // 0.743 ± 0.142, 95% CI [0.297, 0.934]

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { alphaConfidenceInterval } = require("evalica");

// one row per unit, one column per rater: the index of the rating in `values`, or -1 if missing
const codes = [
    [0, 0, -1, 0], [1, 1, 2, 1], [2, 2, 2, 2], [2, 2, 2, 2], [1, 1, 1, 1], [0, 1, 2, 3],
    [3, 3, 3, 3], [0, 0, 1, 0], [1, 1, 1, 1], [-1, 4, 4, 4], [-1, -1, 0, 0],
];
const values = [1, 2, 3, 4, 5];

const result = alphaConfidenceInterval(codes.flat(), values, codes.length, 4, { distance: "nominal" });

const [estimate, stderr, low, high] =
    [result.alpha, result.stderr, result.low, result.high].map((value) => value.toFixed(3));
console.log(`${estimate} ± ${stderr}, 95% CI [${low}, ${high}]`);
// 0.743 ± 0.142, 95% CI [0.297, 0.934]
```
:::
::::

The interval assumes the following:

| Assumption | Reasonable when | Otherwise |
|---|---|---|
| The units are a random sample of those you care about | they were drawn at random | the interval describes only units like these |
| The units are independent | each has its own text, image or conversation | pass what they share as [clusters](#related-units) |
| There are enough units | 30 or more, or 30 clusters [of about equal size](#uneven-clusters) | Evalica warns |
| The raters disagree often enough | in ten units or more | Evalica warns; see [Rare Disagreement](#rare-disagreement) |
| The raters are the ones you ask about | the same people label the rest of the data | the interval does not cover other raters; have more people rate |
| A rating is missing for a reason unrelated to it | the units were split among the raters at random | raters who skip what they find hard make alpha too high |

Eleven units are few, so the interval is wide. With fewer than 30, Evalica also warns that the interval can be too narrow: [Hughes (2022)](https://arxiv.org/abs/2210.13265) and [Zapf et al. (2016)](https://doi.org/10.1186/s12874-016-0200-9) both found this for alpha with few units, and 30 is the limit that `leaderboard` uses for [clusters](uncertainty.md#dependent-items).

### Related Units

The interval takes the units as independent. They are not when several units share a question, a document or a conversation. Pass what they share as `clusters`, with one entry per column of the data. The next example has 40 questions with five units each, and the raters guess on 30% of the questions. The interval should contain the true alpha, 0.567, in 95% of the studies:

```pycon
>>> import warnings
>>> import numpy as np
>>> warnings.simplefilter("ignore")
>>> rng = np.random.default_rng(0)
>>> questions = np.repeat(np.arange(40), 5)
>>> hits = {"units": 0, "questions": 0}
>>> for _ in range(1000):
...     labels = rng.random(200) < 0.5
...     correct = np.where(rng.random(40) < 0.3, 0.5, 0.95)[questions]
...     ratings = pd.DataFrame(np.where(rng.random((3, 200)) < correct, labels, ~labels).astype(int))
...     for name, clusters in [("units", None), ("questions", questions)]:
...         result = alpha_confidence_interval(ratings, clusters=clusters)
...         hits[name] += result.low <= 0.567 <= result.high
>>> {name: count / 1000 for name, count in hits.items()}
{'units': 0.802, 'questions': 0.947}

```

### Uneven Clusters

A few large clusters decide the standard error alone, whatever the number of small ones, and the interval is then too narrow. In the next studies, the raters guess as above on 30 questions, but one question has a third of the units:

```pycon
>>> questions = np.repeat(np.arange(30), [145] + [10] * 29)
>>> hits = 0
>>> for _ in range(1000):
...     labels = rng.random(435) < 0.5
...     correct = np.where(rng.random(30) < 0.3, 0.5, 0.95)[questions]
...     ratings = pd.DataFrame(np.where(rng.random((3, 435)) < correct, labels, ~labels).astype(int))
...     result = alpha_confidence_interval(ratings, clusters=questions)
...     hits += result.low <= 0.567 <= result.high
>>> hits / 1000
0.873

```

Evalica warns when the clusters are worth fewer than 30 equal ones, as [for leaderboards](uncertainty.md#dependent-items), for example "only 2 effective clusters". Then rate more questions, or fewer units of the large one.

### Where the Formula Comes From

The standard error is the infinitesimal jackknife of [Efron (1981)](https://doi.org/10.1093/biomet/68.3.589): it measures how much alpha changes when the weight of one unit changes a little, and sums the squares of these changes. [Gwet (2015)](https://www.researchgate.net/publication/267823285) derives the changes for alpha (Equation 7). We checked his formula by hand and against the numeric derivative of alpha. Evalica differs from it as follows:

| | Gwet (2015) | `alpha_confidence_interval` | Why |
|---|---|---|---|
| Observed agreement | mixes Krippendorff's with a version for many units | Krippendorff's throughout | the mix is not the derivative of alpha; the two differ by a share of about 1/n, so his Table 3 has a standard error of 0.1455 for the eleven units above, and we get 0.142 |
| `ordinal` | fixed weights | adds how a unit moves the ranks | Krippendorff's ordinal distance depends on how often every value occurs, so every unit changes the distances too |
| Related units | none | sums the changes within the clusters | the estimator of [Binder (1983)](https://doi.org/10.2307/1402588), as in `leaderboard`; Student's t then has one degree of freedom less than the clusters |
| Interval | alpha ± t · stderr | the same on the scale of Hughes (2022), then back | alpha ends at 1, so its errors are lopsided near 1, and alpha ± t · stderr can pass 1 |

[Hughes (2022)](https://arxiv.org/abs/2210.13265) derives this scale from the ratio of two variances, θ, in Section 6: with n ratings per unit, alpha = (θ − 1) / (θ + n − 1), and log θ has a stable variance and an interval with Student's t with one degree of freedom less than there are units. When ratings are missing, n is his average for such data (Section 5.2), which is a little below the plain one: (N − Σm{sup}`2` / N) / (a − 1) for a units with m ratings each and N in all. For two raters, log θ is twice Fisher's z. He writes that the method suits the usual alpha too, but shows it for his own, slightly different estimate, and derives the scale for normal data; for the usual alpha and for labels, our evidence is the simulations on this page. He takes the standard error from the jackknife, and we from its limit for many units: the tests check this for every distance, with and without clusters.

The scale matters when the raters almost always agree. Three raters report one of two equally likely labels, each correctly with probability 0.98, for 100 units. The true alpha is 1 − 2 · 0.98 · 0.02 / 0.5 = 0.9216:

```pycon
>>> from scipy.stats import t
>>> from evalica import alpha_bootstrap
>>> rng = np.random.default_rng(0)
>>> hits = {"scale of Hughes": 0, "alpha ± t · stderr": 0, "bootstrap": 0}
>>> for seed in range(1000):
...     labels = rng.random(100) < 0.5
...     ratings = pd.DataFrame(np.where(rng.random((3, 100)) < 0.98, labels, ~labels).astype(int))
...     result = alpha_confidence_interval(ratings)
...     margin = t.ppf(0.975, 99) * result.stderr
...     draws = alpha_bootstrap(ratings, n_resamples=500, random_state=seed)
...     hits["scale of Hughes"] += result.low <= 0.9216 <= result.high
...     hits["alpha ± t · stderr"] += bool(abs(result.alpha - 0.9216) <= margin)
...     hits["bootstrap"] += draws.low <= 0.9216 <= draws.high
>>> {name: count / 1000 for name, count in hits.items()}
{'scale of Hughes': 0.96, 'alpha ± t · stderr': 0.935, 'bootstrap': 0.924}

```

In both rows with t, the margin is 1.98 standard errors. On the scale of Hughes, the standard error is multiplied by the derivative of log θ, which is 3 / ((1 + 2 · alpha) · (1 − alpha)) for three raters:

```pycon
>>> theta = (1 + 2 * result.alpha) / (1 - result.alpha)
>>> margin = t.ppf(0.975, 99) * result.stderr * 3 / ((1 + 2 * result.alpha) * (1 - result.alpha))
>>> low, high = theta * np.exp([-margin, margin])
>>> bool(np.allclose([(low - 1) / (low + 2), (high - 1) / (high + 2)], [result.low, result.high]))
True

```

### Rare Disagreement

All that alpha knows about the disagreement comes from the units where the raters disagree. When these are few, their number is as uncertain as that of any rare event, however many units agree, and textbooks ask for five or ten cases before they take a proportion as normal. [Brown et al. (2001)](https://doi.org/10.1214/ss/1009213286) show that even these rules cannot be trusted. So `alpha_confidence_interval` and `alpha_bootstrap` warn below ten such units, or clusters with them, and more than ten are no guarantee. Take three raters who are right 99% of the time about two labels, one of which is right for 2% or 50% of the units, and count how often the interval from 100 units contains the true alpha:

```pycon
>>> def coverage(share, n_units=100, accuracy=0.99, n_studies=1000):
...     seen = share * accuracy + (1 - share) * (1 - accuracy)
...     truth = 1 - accuracy * (1 - accuracy) / (seen * (1 - seen))
...     hits, disagreements = 0, 0
...     for _ in range(n_studies):
...         labels = rng.random(n_units) < share
...         ratings = np.where(rng.random((3, n_units)) < accuracy, labels, ~labels).astype(int)
...         if ratings.min() == ratings.max():  # alpha is undefined
...             continue
...         result = alpha_confidence_interval(pd.DataFrame(ratings))
...         hits += result.low <= truth <= result.high
...         disagreements += (ratings.min(axis=0) != ratings.max(axis=0)).sum()
...     return {
...         "covered": round(hits / n_studies, 2),
...         "units with disagreement": round(float(disagreements / n_studies), 1),
...     }
>>> {f"label with {share:.0%}": coverage(share) for share in [0.02, 0.5]}
{'label with 2%': {'covered': 0.81, 'units with disagreement': 3.0}, 'label with 50%': {'covered': 0.93, 'units with disagreement': 2.9}}
>>> coverage(0.02, n_units=1000)
{'covered': 0.95, 'units with disagreement': 29.5}

```

Here, three disagreements are too few, and thirty are enough. Other raters and labels can need more, so ten is a warning, not a guarantee. The remedy is more units.

### Perfect Agreement

When the raters never disagree, alpha is 1, and the interval is [1, 1]. This does not mean that alpha is certain. If two raters are each right with probability 0.98, the true alpha is 0.9216, as above, but in most studies with ten units they never disagree:

```pycon
>>> round((0.98**2 + 0.02**2) ** 10, 2)
0.67

```

[Bowyer et al. (2025)](https://arxiv.org/abs/2503.01747) call such a vanishing interval "clearly not right", but it is what both the formula and the bootstrap give, and what other packages return: the percentile `bootstrap` in SciPy and `cohens_kappa` in statsmodels give it without a word. So `alpha_confidence_interval` and `alpha_bootstrap` return it with a warning:

```pycon
>>> agreement = pd.DataFrame([[1, 2, 2], [1, 2, 2]])
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     result = alpha_confidence_interval(agreement)
>>> (result.low, result.high)
(1.0, 1.0)
>>> print(caught[0].category.__name__, caught[0].message, sep=": ")
ZeroWidthWarning: the interval has no width, which does not mean that alpha is certain: the raters never disagree

```

The same happens when every unit changes alpha equally, for example when all the units have the same ratings, and `leaderboard` warns in the same way when none of the scores vary. Report alpha with the number of units then, or rate more units. Only alpha at −1 / (n − 1) or below, for n ratings per unit, has no interval at all: the raters then disagree far more than by chance, and `alpha_confidence_interval` raises a `ValueError`.

## Why the Bootstrap Resamples Whole Units

`alpha_bootstrap` gives the interval by resampling, for when you need the draws themselves. It does not follow the algorithm that [Krippendorff (2006)](https://www.asc.upenn.edu/sites/default/files/2021-03/Algorithm%20for%20Bootstrapping%20a%20Distribution%20of%20Alpha.pdf) proposed for it, although KALPHA, the macro for SPSS and SAS, does. The two differ in what they draw:

| | Krippendorff (2006) | `alpha_bootstrap` |
|---|---|---|
| One draw | a pair of ratings, from the pairs of all the units | a whole unit, with all its ratings |
| Expected disagreement | kept from the data | computed again for every resample |

[Zapf et al. (2016)](https://doi.org/10.1186/s12874-016-0200-9) tested Krippendorff's algorithm in simulations with 100 units: its 95% intervals contained the true alpha in 60% of the cases (the median over their scenarios). They name the reason: drawing single pairs ignores that the ratings of one unit depend on each other. Ten raters give 45 pairs per unit, but not 45 independent pieces of evidence. They resample whole units instead, found the coverage close to 95%, and recommend it. The bootstrap of alpha in statsmodels makes the same choice for the same reason.

You can check the coverage yourself. Ten raters report one of two equally likely labels, each correctly with probability 0.8. Two raters then differ with probability 2 · 0.8 · 0.2 = 0.32, and by chance with probability 0.5, so the true alpha is 1 − 0.32 / 0.5 = 0.36:

```pycon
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

Expect other numbers than from KALPHA: about the same with two raters, and usually a wider interval with more. The bootstrap takes [related units](#related-units) as `clusters` too, and then draws whole clusters, each with all its units; it warns below 30 units or clusters. Both intervals describe the raters at hand, not other raters.

## Ratings without Variation

When all the ratings are the same, both the observed and the expected disagreement are zero, and alpha is 1 − 0 / 0. The sources disagree on what to return:

| Source | Alpha |
|---|---|
| [Krippendorff (2006)](https://www.asc.upenn.edu/sites/default/files/2021-03/Algorithm%20for%20Bootstrapping%20a%20Distribution%20of%20Alpha.pdf) | 0, "by definition" |
| [irr](https://github.com/cran/irr/blob/master/R/kripp.alpha.R) for R | 1 |
| [statsmodels](https://www.statsmodels.org/devel/generated/statsmodels.stats.inter_rater.krippendorff_alpha.html) | NaN |
| Evalica | `NoVariationError` |

The raters may agree perfectly, or may never have seen a unit that deserves another label; such data cannot tell. A 0 reads as no agreement and a 1 as perfect agreement, and both would be made up, so Evalica raises an error. A resample without variation has no alpha either: `alpha_bootstrap` leaves it out of the interval and warns how many there were.
