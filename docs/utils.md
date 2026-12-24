# Utilities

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

.. autofunction:: evalica.covariance

.. autoclass:: evalica.CovarianceResult
   :members:

.. autofunction:: evalica.bootstrap

.. autoclass:: evalica.BootstrapResult
   :members:

.. autofunction:: evalica.pairwise_scores

.. autofunction:: evalica.pairwise_frame

.. autodata:: evalica.__version__
```
