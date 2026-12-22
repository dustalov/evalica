# Errors

Every check runs before the computation, so a method either fails up front with a named error or returns finite scores.
The WebAssembly functions throw a JavaScript `Error` whose `name` is the Python exception name below, and a `SeparationError` carries `groups`.
An iterative method that stops at its iteration limit before converging warns with `ConvergenceWarning` in Python and with `console.warn` in JavaScript.

```{eval-rst}
.. autoclass:: evalica.ConvergenceWarning

.. autoclass:: evalica.InsufficientRatingsError

.. autoclass:: evalica.IntervalUndefinedError

.. autoclass:: evalica.LengthMismatchError

.. autoclass:: evalica.NonNumericRatingsError

.. autoclass:: evalica.NoVariationError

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
