# Utilities

The examples are in the [tutorial](tutorial.ipynb), and [Rust and JavaScript](languages.md#names-instead-of-indices) shows `indexing`.

```{eval-rst}
.. autoclass:: evalica.Winner
   :members:

.. py:data:: evalica.WINNERS
   :type: list[Winner]

   Known values of Winner.

.. py:data:: evalica.PYO3_AVAILABLE
   :type: bool

   The Rust extension is available and can be used for performance-critical operations.
   Please set the environment variable EVALICA_NIJE_BRZO to disable it.

.. py:data:: evalica.SOLVER
   :type: SolverName

   The default solver.

.. autodata:: evalica.SolverName

.. autofunction:: evalica.indexing

.. autofunction:: evalica.matrices

.. autoclass:: evalica.MatricesResult
   :members:

.. autoclass:: evalica.Result

.. autoclass:: evalica.RankingMethod
   :special-members: __call__

.. autofunction:: evalica.pairwise_scores

.. autofunction:: evalica.pairwise_frame

.. autodata:: evalica.__version__
```
