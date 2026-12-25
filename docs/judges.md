# Annotators and Judges

Three questions come up when people or models label data:

- Do the human annotators agree beyond chance? Use `alpha`, and `alpha_confidence_interval` for how certain it is, or Cohen's and Fleiss' kappa from statsmodels (`statsmodels.stats.inter_rater`).
- Can an LLM judge replace the annotators? Use `judge_check`. It needs items labelled by at least two humans.
- The judge labelled everything, but humans labelled only a random subset. What are the scores? Pass both to `leaderboard(judge_scores, human=human_scores)`. This works with one human label per item.

The reference lists every option of [`judge_check`](judge-check.md), [`alpha`](alpha.md) and [`leaderboard`](leaderboard.md). The examples without tabs are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options.

## Testing a Judge

Three people and a judge marked 120 answers as right, `1`, or wrong, `0`. The judge differs from the people about as often as they do from each other:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> import pandas as pd
>>> from evalica import judge_check
>>> humans = pd.DataFrame(
...     [
...         [1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1] * 10,
...         [1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1] * 10,
...         [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1] * 10,
...     ],
...     index=["ann", "bob", "cat"],
... )
>>> judge = pd.Series([1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1] * 10)
>>> result = judge_check(judge, humans, epsilon=0.1)
>>> result.passed
True
>>> result.annotators.round(3)
           items  judge_advantage  human_advantage  p_value  replaced
annotator                                                            
ann          120            0.917            1.000    0.256     False
bob          120            0.917            0.917    0.004      True
cat          120            0.917            0.917    0.004      True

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
        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(10),
        [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(10),
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0].repeat(10),
    ];
    let humans = Array2::from_shape_vec((3, 120), humans.concat())?;
    let judge = Array1::from([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0].repeat(10));

    let options = JudgeOptions { epsilon: 0.1, ..Default::default() };
    let result = judge_check(&judge.view(), &humans.view(), &options)?;

    println!("{}", result.passed);
    for test in &result.annotators {
        println!("{} {:.3} {}", annotators[test.annotator], test.p_value, test.replaced);
    }
    // true
    // ann 0.256 false
    // bob 0.004 true
    // cat 0.004 true

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { judgeCheck } = require("evalica");

const annotators = ["ann", "bob", "cat"];
const repeat = (labels) => Array(10).fill(labels).flat();
// one row per annotator, one column per answer; null is a missing label
const humans = [
    repeat([1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1]),
    repeat([1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1]),
    repeat([1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1]),
];
const judge = repeat([1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]);

const result = judgeCheck(judge, humans.flat(), annotators.length, { epsilon: 0.1 });

console.log(result.passed);
result.annotators.forEach((annotator, i) =>
    console.log(annotators[annotator], result.pValue[i].toFixed(3), result.replaced[i] === 1));
// true
// ann 0.256 false
// bob 0.004 true
// cat 0.004 true
```
:::
::::

Each person is left out in turn. The judge matches the other two at least as well as this person does on 92% of the answers. Bob and Cat match the others no more often than the judge does, so it can replace them. Ann matches the others at least as well as the judge on every answer. The judge is then 8% behind, too close to the allowed 10% to be sure, so it cannot replace Ann. The judge passes, as it can replace at least half of them.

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

## When the Two Rarely Differ

The test is the paired t-test of the paper, unchanged. It looks at the items where only one of the two, the judge or the annotator, does better. When there are few of them, the t-test is too certain, and when there are none, it is completely certain. Take a judge that never does better, and an annotator who does on a share of `epsilon` of the items. This judge is just bad enough that it must not pass, and the binomial distribution gives the exact probability that the test at 5% accepts it all the same. This is its largest value for any number of items from 30 to 1,000:

```pycon
>>> from scipy.special import stdtr
>>> from scipy.stats import binom
>>> def error(n, epsilon, fewest):
...     wins = np.arange(1, n + 1)  # the number of items where only the annotator does better
...     mean = wins / n
...     with np.errstate(divide="ignore"):
...         p_values = stdtr(n - 1, (mean - epsilon) / np.sqrt(mean * (1 - mean) / (n - 1)))
...     accepted = binom.pmf(wins, n, epsilon)[(p_values <= 0.05) & (wins >= fewest)].sum()
...     return accepted + (binom.pmf(0, n, epsilon) if fewest == 0 else 0)
>>> for epsilon in [0.05, 0.1, 0.2]:
...     every, enough = (max(error(n, epsilon, fewest) for n in range(30, 1001)) for fewest in [0, 10])
...     print(f"epsilon {epsilon}: {every:.2f}, and {enough:.2f} with ten such items or more")
epsilon 0.05: 0.24, and 0.09 with ten such items or more
epsilon 0.1: 0.18, and 0.09 with ten such items or more
epsilon 0.2: 0.12, and 0.08 with ten such items or more

```

So Evalica warns with a `FewDisagreementsWarning` when the judge replaces an annotator, but the two differ on fewer than ten items. Ten is a rule of thumb. Collect more items, or do not rely on this replacement. Even without the warning, take a p-value just below the limit as unclear.

The paper also advises another test, such as Wilcoxon's, for fewer than 30 items. Evalica does not have it, so keep `min_items` at 30 or more.
