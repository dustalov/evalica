# Annotators and Judges

Three questions come up when people or models label data:

- Do the human annotators agree beyond chance? Use `alpha`, and `alpha_confidence_interval` for how certain it is, or Cohen's and Fleiss' kappa from statsmodels (`statsmodels.stats.inter_rater`).
- Can an LLM judge replace the annotators? Use `judge_check`. It needs items labelled by at least two humans.
- The judge labelled everything, but humans labelled only a random subset. What are the scores? Pass both to `leaderboard(judge_scores, human=human_scores)`. This works with one human label per item.

## What It Assumes

`judge_check` is the alternative annotator test of [Calderon et al. (2025)](https://aclanthology.org/2025.acl-long.782/). It leaves out one annotator at a time and asks whether the judge matches the remaining humans at least as often as this annotator does.

| Assumption | Reasonable when | Otherwise |
|---|---|---|
| The remaining humans are the truth to match | the annotators know the task and [agree beyond chance](alpha.md) | a judge that shares their mistakes passes; fix the guidelines first |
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

```{eval-rst}
.. autofunction:: evalica.judge_check

.. autoclass:: evalica.JudgeCheck
   :members:
```
