# Annotators and Judges

Three questions come up when people or models label data:

- Do the human annotators agree beyond chance? Use `alpha`, and `alpha_confidence_interval` for how certain it is, or Cohen's and Fleiss' kappa from statsmodels (`statsmodels.stats.inter_rater`).
- Can an LLM judge replace the annotators? Use `judge_check`. It needs items labelled by at least two humans.
- The judge labelled everything, but humans labelled only a random subset. What are the scores? Pass both to `leaderboard(judge_scores, human=human_scores)`. This works with one human label per item.

```{eval-rst}
.. autofunction:: evalica.judge_check

.. autoclass:: evalica.JudgeCheck
   :members:
```
