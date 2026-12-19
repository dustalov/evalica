# Errors

Every check runs before the computation, so a method either fails up front with a named error or returns finite scores.
An iterative method that stops at its iteration limit before converging warns with `ConvergenceWarning`.

```{eval-rst}
.. autoclass:: evalica.ConvergenceWarning

.. autoclass:: evalica.InsufficientRatingsError

.. autoclass:: evalica.LengthMismatchError

.. autoclass:: evalica.NonNumericRatingsError

.. autoclass:: evalica.ScoreDimensionError

.. autoclass:: evalica.ScoresUndefinedError

.. autoclass:: evalica.ScoreRangeError

.. autoclass:: evalica.SeparationError

.. autoclass:: evalica.SolverError

.. autoclass:: evalica.RustExtensionWarning

.. autoclass:: evalica.UnknownDistanceError

.. autoclass:: evalica.UnknownWinnerError

.. autoclass:: evalica.WeightError
```
