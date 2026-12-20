# Leaderboard

`table_pairs` turns a table of scores into pairwise comparisons: on every column, the higher score wins and equal scores tie. The columns can be benchmarks or items. Levtsov & Ustalov ([2025](https://aclanthology.org/2025.acl-srw.3)) compared such rankings with the global scores and found that:

- the ranking is reliable only when the scores of the models differ by more than a negligible amount;
- many ties need more comparisons to converge, but the ranking holds up to about half of the comparisons being ties;
- the scores of all the models must share a domain: a model that outputs only 0 and 1 beats the models that output probabilities;
- pairwise comparisons suit measures that are hard to define, such as for text generation, while global scores suit well-defined measures.

```{eval-rst}
.. autofunction:: evalica.leaderboard

.. autofunction:: evalica.rank_intervals

.. autoclass:: evalica.Leaderboard
   :members:

.. autofunction:: evalica.table_pairs

.. autoclass:: evalica.TablePairs
```
