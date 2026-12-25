# Annotators and Judges

Three questions come up when people or models label data:

- Do the human annotators agree beyond chance? Use `alpha`, and `alpha_confidence_interval` for how certain it is, or Cohen's and Fleiss' kappa from statsmodels (`statsmodels.stats.inter_rater`).
- Can an LLM judge replace the annotators? Use `judge_check`. It needs items labelled by at least two humans.
- The judge labelled everything, but humans labelled only a random subset. What are the scores? Pass both to `leaderboard(judge_scores, human=human_scores)`. This works with one human label per item.

The reference lists every option of [`judge_check`](judge-check.md), [`alpha`](alpha.md) and [`leaderboard`](leaderboard.md).

## Testing a Judge

Three people and a judge marked 36 answers as right, `1`, or wrong, `0`. The judge differs from the people about as often as they do from each other:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> import pandas as pd
>>> from evalica import judge_check
>>> humans = pd.DataFrame(
...     [
...         [1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1] * 3,
...         [1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1] * 3,
...         [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1] * 3,
...     ],
...     index=["ann", "bob", "cat"],
... )
>>> judge = pd.Series([1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1] * 3)
>>> result = judge_check(judge, humans)
>>> result.passed
True
>>> result.annotators.round(3)
           items  judge_advantage  human_advantage  p_value  replaced
annotator                                                            
ann           36            0.917            1.000    0.022      True
bob           36            0.917            0.917    0.006      True
cat           36            0.917            0.917    0.006      True

```
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{JudgeOptions, judge::judge_check, ndarray::{Array1, Array2}};

fn main() -> Result<(), evalica::Error> {
    let annotators = ["ann", "bob", "cat"];
    // one row per annotator, one column per answer; NaN is a missing label
    let humans = [
        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(3),
        [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(3),
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(3),
    ];
    let humans = Array2::from_shape_vec((3, 36), humans.concat())?;
    let judge = Array1::from([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0].repeat(3));

    let result = judge_check(&judge.view(), &humans.view(), &JudgeOptions::default())?;

    println!("{}", result.passed);
    for test in &result.annotators {
        println!("{} {:.3} {}", annotators[test.annotator], test.p_value, test.replaced);
    }
    // true
    // ann 0.022 true
    // bob 0.006 true
    // cat 0.006 true

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { judgeCheck } = require("evalica");

const annotators = ["ann", "bob", "cat"];
const repeat = (labels) => [...labels, ...labels, ...labels];
// one row per annotator, one column per answer; null is a missing label
const humans = [
    repeat([1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1]),
    repeat([1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1]),
    repeat([1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1]),
];
const judge = repeat([1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]);

const result = judgeCheck(judge, humans.flat(), annotators.length);

console.log(result.passed);
result.annotators.forEach((annotator, i) =>
    console.log(annotators[annotator], result.pValue[i].toFixed(3), result.replaced[i] === 1));
// true
// ann 0.022 true
// bob 0.006 true
// cat 0.006 true
```
:::
::::

Each person is left out in turn. The judge matches the other two at least as well as this person does on 92% of the answers, so it can replace all three, and it passes when it can replace at least half of them.

Python compares any labels; in Rust and JavaScript, number them first, for example with [`indexing`](languages.md). For grades, such as 1 to 5, `scoring="neg_rmse"` counts how far a label is from the others, not only whether it is equal. The test still counts on how many items the judge is at least as close, so `epsilon` is a share of items there, too.

## What It Assumes

`judge_check` is the alternative annotator test of [Calderon et al. (2025)](https://aclanthology.org/2025.acl-long.782/). It leaves out one annotator at a time and asks whether the judge matches the remaining humans at least as often as this annotator does.

| Assumption | Reasonable when | Otherwise |
|---|---|---|
| The remaining humans are the truth to match | the annotators know the task and [agree beyond chance](agreement.md) | a judge that shares their mistakes passes; fix the guidelines first |
| The items are independent and like those the judge will label | they are a random sample of the data | the test says nothing about the rest; take one item per document, as there are no clusters here |
| Every tested annotator has enough items | 30 or more, which is the default `min_items`; the authors advise 50 to 100 | annotators with fewer are skipped and listed in `skipped` |
| `epsilon` was fixed before looking | 0.2 for experts and 0.1 for crowd workers, as the authors advise | some `epsilon` is large enough for any judge |

The question is asked once per annotator, so the p-values are corrected for the false discovery rate as in [Benjamini and Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998), which allows for any dependence between the tests. The annotators are compared with each other, so their tests do depend:

```pycon
>>> import numpy as np
>>> def benjamini_yekutieli(p_values, q=0.05):
...     m = len(p_values)
...     limits = q * np.arange(1, m + 1) / m / np.sum(1 / np.arange(1, m + 1))
...     passed = np.flatnonzero(np.sort(p_values) <= limits)
...     return int(passed[-1]) + 1 if len(passed) else 0  # how many annotators the judge replaces
>>> benjamini_yekutieli([0.001, 0.014, 0.017, 0.6])
3

```

So the expected share of wrong replacements among all is at most `q`. This is not the probability of passing by mistake, which can be larger with many annotators: [Can a Judge Replace a Person?](foundations.md#can-a-judge-replace-a-person) gives its limit.

## One More Win for Each Side

The test is a paired t-test, and Evalica departs from the paper in one place. When the annotator rarely wins, the difference between the two hardly varies, or not at all, and the plain t-test takes that for certainty. So we add one item that the judge wins and one that the annotator wins, as [Bonett and Price (2012)](https://doi.org/10.3102/1076998611411915) do for the difference of two paired proportions. Take 30 items where the annotator wins 10% and the judge none, so the judge is worse by exactly `epsilon=0.1` and must not pass more than 5% of the time:

```pycon
>>> from scipy.special import stdtr
>>> rng = np.random.default_rng(0)
>>> differences = (rng.random((20000, 30)) < 0.1).astype(float)  # 1 where the annotator wins
>>> def passes(differences):
...     n = differences.shape[1]
...     with np.errstate(divide="ignore", invalid="ignore"):
...         t = (differences.mean(axis=1) - 0.1) / (differences.std(axis=1, ddof=1) / np.sqrt(n))
...     return round(float(np.mean(stdtr(29, t) <= 0.05)), 3)
>>> extra = np.tile([1.0, -1.0], (20000, 1))
>>> passes(differences), passes(np.hstack([differences, extra]))
(0.18, 0.041)

```

This makes the test better, not exact. For a judge that never wins an item, the binomial distribution gives the exact probability of passing by mistake. This is its largest value for any number of items from 30 to 1,000, by `epsilon`:

```pycon
>>> from scipy.stats import binom
>>> def error(n, epsilon, extra):
...     wins, size = np.arange(n + 1), n + 2 * extra  # the number of items that the annotator wins
...     mean = wins / size
...     variance = ((wins + 2 * extra) / size - mean**2) / (size - 1)
...     with np.errstate(divide="ignore", invalid="ignore"):
...         p_values = stdtr(n - 1, (mean - epsilon) / np.sqrt(variance))
...     return binom.pmf(wins, n, epsilon)[p_values <= 0.05].sum()
>>> for epsilon in [0.05, 0.1, 0.2]:
...     plain, ours = (max(error(n, epsilon, extra) for n in range(30, 1001)) for extra in [0, 1])
...     print(f"epsilon {epsilon}: {plain:.2f} for the plain t-test, {ours:.2f} with the two items")
epsilon 0.05: 0.24 for the plain t-test, 0.10 with the two items
epsilon 0.1: 0.18 for the plain t-test, 0.10 with the two items
epsilon 0.2: 0.12 for the plain t-test, 0.09 with the two items

```

So if the judge wins no items, or almost none, take a p-value just below the limit as unclear.
