# Check Your Data

`evalica.lint` tells you why your data may not support a ranking, before you rank anything. It runs the checks of the methods without fitting them and returns every problem that it finds, while a method stops at the first error and only warns about the rest. The [reference](lint.md) lists every option. The examples without tabs are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options.

Pizza won all of its comparisons here, and one comparison is of pizza with itself:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> from evalica import Winner, lint
>>> xs = ["pizza", "burger", "burger", "pizza"]
>>> ys = ["burger", "sushi", "sushi", "pizza"]
>>> winners = [Winner.X, Winner.X, Winner.Y, Winner.X]
>>> for finding in lint.comparisons(xs, ys, winners):
...     print(type(finding.problem).__name__, *finding.affects)
SeparationError bradley_terry eigen newman
SelfComparisonWarning average_win_rate bradley_terry counting eigen elo newman pagerank
SmallSampleWarning bootstrap covariance
OneSidedPairsWarning bootstrap(average_win_rate)

```
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{Comparisons, Winner, lint};

fn main() -> Result<(), evalica::Error> {
    // pizza = 0, burger = 1, sushi = 2
    let winners = [Winner::X, Winner::X, Winner::Y, Winner::X];
    let comparisons = Comparisons::new(&[0, 1, 1, 0], &[1, 2, 2, 0], &winners, 3);

    for finding in lint::comparisons(&comparisons, None)? {
        println!("{} {}", finding.problem.name(), finding.affects.join(" "));
    }
    // SeparationError bradley_terry eigen newman
    // SelfComparisonWarning average_win_rate bradley_terry counting eigen elo newman pagerank
    // SmallSampleWarning bootstrap covariance
    // OneSidedPairsWarning bootstrap(average_win_rate)

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { Winner, lint } = require("evalica");

// pizza = 0, burger = 1, sushi = 2
const winners = [Winner.X, Winner.X, Winner.Y, Winner.X];

for (const { problem, affects } of lint.comparisons([0, 1, 1, 0], [1, 2, 2, 0], winners, 3)) {
    console.log(problem.name, affects.join(" "));
}
// SeparationError bradleyTerry eigen newman
// SelfComparisonWarning averageWinRate bradleyTerry counting eigen elo newman pagerank
// SmallSampleWarning bootstrap covariance
// OneSidedPairsWarning bootstrap(averageWinRate)
```
:::
::::

A finding has the `problem`, which is the same error or warning that the functions in `affects` give with their default options, and it prints as a sentence:

```pycon
>>> separation, *_ = lint.comparisons(xs, ys, winners)
>>> print(separation)  # doctest: +NORMALIZE_WHITESPACE
SeparationError: the scores do not exist because each group never lost to a later one:
['pizza'] > ['burger', 'sushi']; use bradley_terry with smoothing > 0 (affects bradley_terry, eigen, newman)
>>> [group.tolist() for group in separation.problem.groups]
[['pizza'], ['burger', 'sushi']]

```

There is one function per kind of data:

| Data | Python | Rust | JavaScript | Takes the same as |
|---|---|---|---|---|
| Pairwise comparisons | `lint.comparisons` | `lint::comparisons` | `lint.comparisons` | `bradley_terry`, with `clusters` |
| Scores per item | `lint.scores` | `lint::scores` | `lint.scores` | `leaderboard` |
| Ratings of the same units | `lint.ratings` | `lint::ratings` | `lint.ratings` | `alpha_confidence_interval` |

Malformed input, such as columns of different lengths, raises an error, as everywhere in Evalica.

## What It Finds

| Problem | What it means | What helps |
|---|---|---|
| `SeparationError` | Some elements never lost to the rest, so their scores are infinite. | More comparisons between the groups, or [smoothing](bradley-terry.md) |
| `ScoresUndefinedError` | Two groups are linked by a few comparisons of tiny weight, or almost all the results are ties. | More comparisons, or the method that the message names |
| `InsufficientDataError` | There is only one item, unit or cluster, so nothing tells how much the scores vary. | More data, or clusters that are not the whole data |
| `InsufficientRatingsError`, `NoVariationError` | No unit has two ratings, or all the ratings are the same. | More raters, or units on which they can differ |
| `SelfComparisonWarning` | An element was compared with itself. | Nothing, if you expected them: they are left out |
| `SmallSampleWarning` | An interval, or a difference between two models, rests on too few items, units, or [clusters](uncertainty.md#dependent-items). | More of them, not more votes per cluster |
| `FewDisagreementsWarning` | The raters disagree in too few units to tell how often they do, or a judge and an annotator on too few items. | More units or items |
| `ZeroWidthWarning` | The scores or ratings do not vary, so an interval would have no width. | More items; the interval does not mean certainty |
| `OneSidedPairsWarning` | One element won every comparison of a pair, so its win rate seems to have no variance. | `bradley_terry`, or more comparisons of these pairs |

`lint.ratings` takes the `distance` of `alpha`, which decides how much every unit counts.

[What the intervals assume](uncertainty.md#what-the-intervals-assume) gives the sources of the thresholds. [Enough Data?](case-studies/enough-data.ipynb) runs `lint` on three popular datasets.

## In a Pipeline

No findings are an empty result, so a script can stop when there are any:

```pycon
>>> import pandas as pd
>>> scores = pd.DataFrame(
...     [("small", item, item % 2) for item in range(40)] + [("large", item, 1) for item in range(40)],
...     columns=["model", "item", "score"],
... )
>>> findings = lint.scores(scores)
>>> if findings:
...     print(*findings, sep="\n")
SmallSampleWarning: only 40 items for ['large', 'small']; with fewer than 300, the intervals can be too narrow (affects leaderboard)

```

## What It Cannot Find

No findings do not mean that the data are good. The numbers alone cannot show that

- votes come from the same user, or items from the same source, unless you pass the `clusters`, which you can sometimes [find in the text](#finding-related-items);
- the prompts, items or voters are not those that you care about;
- the models saw the items in training, or someone manipulated the votes;
- the judge has a bias, for which you need [human labels](judges.md).

`lint` also leaves out what only a computation shows: a method that does not converge, too few bootstrap draws, or comparisons that all change a score equally. The functions still warn about these.

## Finding Related Items

When you have the text of the items but not what they share, such as the template or the document behind them, the text can show it. Compare the words of every two items, link those that share enough, and pass the groups as the `cluster`. NumPy and SciPy, which Evalica needs anyway, are enough:

```pycon
>>> import re
>>> import numpy as np
>>> from scipy.sparse.csgraph import connected_components
>>> texts = [
...     "Ann has 3 apples and buys 4 more. How many apples does she have?",
...     "Tom has 12 pears and buys 9 more. How many pears does he have?",
...     "A train leaves at noon and travels for 5 hours at 80 km/h. How far does it go?",
... ]
>>> words = [set(re.findall(r"\w+", text.lower())) for text in texts]
>>> resemblance = np.array([[len(a & b) / len(a | b) for a in words] for b in words])
>>> resemblance.round(2)
array([[1.  , 0.44, 0.11],
       [0.44, 1.  , 0.11],
       [0.11, 0.11, 1.  ]])
>>> n_clusters, clusters = connected_components(resemblance >= 0.4)
>>> clusters.tolist()
[0, 0, 1]

```

[GSM-Symbolic](case-studies/gsm-symbolic.ipynb) does this for 5,000 questions and compares the groups with the true ones. The threshold depends on the data, and one that is too low joins unrelated items, so read the pairs just above and just below it. Paraphrases share few words and stay apart. If the dataset names what the items share, use that instead.
