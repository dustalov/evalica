# Building a Leaderboard

`leaderboard` ranks models by their scores on every item; the [guide](guide.md) shows it step by step. `covariance` and `bootstrap` measure how uncertain the scores of a [pairwise method](methods.md) are. [Reading a Leaderboard](uncertainty.md) explains the result and what it assumes. The reference lists every option of the [leaderboards](leaderboard.md), of [`covariance` and `bootstrap`](covariance.md), and of [`table_pairs`](pairs.md). The examples without tabs are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options, except `table_pairs`, which only Python has.

## Scores per Item

Three models answered twelve questions, and `leaderboard` ranks them by the share of correct answers:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> import warnings
>>> import pandas as pd
>>> from evalica import leaderboard
>>> warnings.simplefilter("ignore")  # twelve questions are few
>>> answers = {
...     "large": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1],
...     "medium": [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
...     "small": [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
... }
>>> table = pd.DataFrame(answers).rename_axis("item").reset_index()
>>> scores = table.melt("item", var_name="model", value_name="score")
>>> board = leaderboard(scores)
>>> board.to_frame()[["score", "low", "high", "rank_low", "rank_high"]].round(2)
        score   low  high  rank_low  rank_high
large    0.92  0.65  0.99         1          2
medium   0.75  0.47  0.91         1          2
small    0.17  0.05  0.45         3          3

```
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{ItemScores, ndarray::array, scores::leaderboard};

fn main() -> Result<(), evalica::Error> {
    let models = ["large", "medium", "small"];
    // one row per model, one column per question; NaN is a missing answer
    let answers = array![
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    ];

    // confidence_level, simultaneous
    let board = leaderboard(&ItemScores::new(&answers), 0.95, true)?;

    for (i, model) in models.iter().enumerate() {
        let (score, low, high) = (board.scores[i], board.low[i], board.high[i]);
        let (best, worst) = (1 + board.ranks.n_better[i], models.len() - board.ranks.n_worse[i]);
        println!("{model} {score:.2}, 95% CI [{low:.2}, {high:.2}], rank {best} to {worst}");
    }
    // large 0.92, 95% CI [0.65, 0.99], rank 1 to 2
    // medium 0.75, 95% CI [0.47, 0.91], rank 1 to 2
    // small 0.17, 95% CI [0.05, 0.45], rank 3 to 3

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { leaderboard } = require("evalica");

const models = ["large", "medium", "small"];
// one row per model, one column per question; null is a missing answer
const answers = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1],
    [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
    [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
];

const board = leaderboard(answers.flat(), models.length, 12);

models.forEach((model, i) => {
    const [score, low, high] = [board.scores[i], board.low[i], board.high[i]].map((value) => value.toFixed(2));
    console.log(`${model} ${score}, 95% CI [${low}, ${high}], rank ${board.rankLow[i]} to ${board.rankHigh[i]}`);
});
// large 0.92, 95% CI [0.65, 0.99], rank 1 to 2
// medium 0.75, 95% CI [0.47, 0.91], rank 1 to 2
// small 0.17, 95% CI [0.05, 0.45], rank 3 to 3
```
:::
::::

`large` and `medium` share the first place, whatever their scores: twelve questions cannot tell them apart. An interval need not be symmetric around its score ([Few Items](uncertainty.md#few-items-and-perfect-scores)); the [ranks](uncertainty.md), not the intervals, compare the models.

Python takes a table with one row per model and item, and averages the repeated runs in its `sample` column. Rust and JavaScript take one row per model and one column per item, so average the runs first. The options are the same: `human` scores that correct an [LLM judge](judges.md), the denominators of a ratio such as the word error rate, and the [clusters](uncertainty.md#dependent-items) of the items.

### Several Raters

When several people, or judges, rate every item, put their names in the `sample` column too: `leaderboard` averages their ratings. Its intervals tell how much the scores vary with other items, rated by *the same raters*. They say nothing about whether the raters agree. Here, Ann prefers one model, and Bob rates at random:

```pycon
>>> import numpy as np
>>> from evalica import alpha
>>> rng = np.random.default_rng(0)
>>> ratings = pd.DataFrame({"model": ["large"] * 300 + ["small"] * 300, "item": [*range(300)] * 2})
>>> ann = ratings.assign(sample="Ann", score=np.append(rng.integers(3, 6, 300), rng.integers(2, 5, 300)))
>>> bob = ratings.assign(sample="Bob", score=rng.integers(1, 6, 600))
>>> both = pd.concat([ann, bob])
>>> leaderboard(both).to_frame()[["score", "rank_low", "rank_high"]].round(2)
       score  rank_low  rank_high
large   3.55         1          1
small   3.00         2          2

```

The ranks look certain, but they are those of Ann. [Krippendorff's alpha](agreement.md) shows that the two agree no better than by chance, which is 0:

```pycon
>>> by_rater = both.pivot(index="sample", columns=["model", "item"], values="score")
>>> round(alpha(by_rater, distance="interval").alpha, 2)
-0.01

```

So look at the agreement before you average. When it is low, rank by each rater alone, and find out why they differ.

## Rank Intervals

`rank_intervals` turns the result of `covariance` or `bootstrap`, or any scores and their uncertainty, into a leaderboard:

```pycon
>>> import pandas as pd
>>> from evalica import rank_intervals
>>> scores = pd.Series({"model-a": 0.81, "model-b": 0.80, "model-c": 0.62})
>>> board = rank_intervals(scores, stderr=[0.01, 0.01, 0.02])
>>> board.to_frame()[["score", "rank_low", "rank_high", "tied_with_leader"]]
         score  rank_low  rank_high  tied_with_leader
model-a   0.81         1          2              True
model-b   0.80         1          2              True
model-c   0.62         3          3             False

```

`model-a` and `model-b` share the first place; `model-c` is clearly third.

## Several Benchmarks

`table_pairs` turns a table of models and benchmarks into comparisons: on every column, the higher score wins and equal scores tie, and a missing score gives no comparisons. Kendall's tau from SciPy checks whether another weighting changes the order:

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> from evalica import bradley_terry, table_pairs
>>> from scipy.stats import kendalltau
>>> table = pd.DataFrame(
...     {"math": [0.71, 0.64, np.nan], "code": [0.55, 0.61, 0.66], "chat": [0.80, 0.78, 0.69]},
...     index=["model-a", "model-b", "model-c"],
... )
>>> equal = bradley_terry(**table_pairs(table))
>>> equal.scores.round(3)
model-a    1.290
model-c    1.000
model-b    0.775
Name: bradley_terry, dtype: float64
>>> coding = bradley_terry(**table_pairs(table, weights={"math": 1, "code": 3, "chat": 1}))
>>> round(float(kendalltau(equal.scores, coding.scores[equal.scores.index]).statistic), 3)
-0.333

```

The columns can be benchmarks or items. Levtsov & Ustalov ([2025](https://aclanthology.org/2025.acl-srw.3)) compared such rankings with the global scores and found that:

- the ranking is reliable only when the scores of the models differ by more than a negligible amount;
- many ties need more comparisons to converge, but the ranking holds up to about half of the comparisons being ties;
- the scores of all the models must share a domain: a model that outputs only 0 and 1 beats the models that output probabilities;
- pairwise comparisons suit measures that are hard to define, such as for text generation, while global scores suit well-defined measures.

For intervals, use `leaderboard` on the scores of the items. The comparisons on one item are related: a model that solves a hard item beats all those that do not, at once. If you still want Bradley–Terry, pass the item of every comparison as its cluster. Here are five equal models with 100 items; how often is some model called clearly better than another?

```pycon
>>> import warnings
>>> from evalica import covariance, leaderboard
>>> rng = np.random.default_rng(0)
>>> claims = {"comparisons": 0, "clustered by item": 0, "leaderboard": 0}
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     for _ in range(100):
...         answers = pd.DataFrame((rng.random((5, 100)) < rng.random(100)).astype(float), index=list("abcde"))
...         votes = table_pairs(answers)
...         items = np.repeat(answers.columns, 10)  # ten pairs of models on every item
...         scores = answers.T.rename_axis("item").reset_index().melt("item", var_name="model", value_name="score")
...         boards = {
...             "comparisons": rank_intervals(covariance(bradley_terry, **votes)),
...             "clustered by item": rank_intervals(covariance(bradley_terry, **votes, clusters=items)),
...             "leaderboard": leaderboard(scores),
...         }
...         for name, board in boards.items():
...             claims[name] += int(board.better.any(axis=None))
>>> {name: count / 100 for name, count in claims.items()}
{'comparisons': 0.34, 'clustered by item': 0.06, 'leaderboard': 0.06}

```
