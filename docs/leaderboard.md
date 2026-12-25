# Leaderboards and Uncertainty

`leaderboard` ranks models by their scores on every item; the [guide](guide.md) shows it step by step. `covariance` and `bootstrap` measure how uncertain the scores of a [pairwise method](methods.md) are. [Reading a Leaderboard](uncertainty.md) explains the result and what it assumes.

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

## Reference

```{eval-rst}
.. autofunction:: evalica.leaderboard

.. autofunction:: evalica.rank_intervals

.. autoclass:: evalica.Leaderboard
   :members:

.. autofunction:: evalica.covariance

.. autoclass:: evalica.CovarianceResult
   :members:

.. autofunction:: evalica.bootstrap

.. autoclass:: evalica.BootstrapResult
   :members:

.. autofunction:: evalica.next_pairs

.. autofunction:: evalica.table_pairs

.. autoclass:: evalica.TablePairs
```
