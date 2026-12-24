# Errors and Warnings

An error means that Evalica gives no answer. A warning means that it gives one that you should not take as it is.

## Errors

Every check runs before the computation, so a method either fails up front with a named error or returns finite scores.
The WebAssembly functions throw a JavaScript `Error` whose `name` is the Python exception name below, and a `SeparationError` carries `groups`.
In Rust, `Error::name` gives the same name.

```{eval-rst}
.. autoclass:: evalica.InsufficientDataError

.. autoclass:: evalica.InsufficientRatingsError

.. autoclass:: evalica.LengthMismatchError

.. autoclass:: evalica.NonNumericRatingsError

.. autoclass:: evalica.NoVariationError

.. autoclass:: evalica.ScoreDimensionError

.. autoclass:: evalica.ScoresUndefinedError

.. autoclass:: evalica.ScoreRangeError

.. autoclass:: evalica.SeparationError

.. autoclass:: evalica.SolverError

.. autoclass:: evalica.UnknownDistanceError

.. autoclass:: evalica.UnknownWinnerError

.. autoclass:: evalica.WeightError
```

## Warnings

Every warning is an `EvalicaWarning`, and its attributes hold the numbers of its message.
An `AssumptionWarning` is about your data, and the remedy is usually more data; the others are about the settings of the computation.
[`lint`](lint.md) finds these problems before you run a method. When a script must not go on with such data, turn the first kind into errors:

```pycon
>>> import warnings
>>> import evalica
>>> with warnings.catch_warnings():
...     warnings.simplefilter("error", evalica.AssumptionWarning)
...     evalica.alpha_confidence_interval([["yes", "no", "no"], ["yes", "no", "yes"]])
Traceback (most recent call last):
evalica._errors.SmallSampleWarning: only 3 units with two or more ratings; with fewer than 30, the intervals can be too narrow

```

JavaScript logs the warnings with `console.warn`, each starting with the name of its class. The Rust functions print nothing and return the numbers behind the warnings; `Warning` has their names and messages, and `lint` returns them.

```{eval-rst}
.. autoclass:: evalica.EvalicaWarning

.. autoclass:: evalica.AssumptionWarning

.. autoclass:: evalica.FewDisagreementsWarning

.. autoclass:: evalica.OneSidedPairsWarning

.. autoclass:: evalica.SelfComparisonWarning

.. autoclass:: evalica.SmallSampleWarning

.. autoclass:: evalica.ZeroWidthWarning

.. autoclass:: evalica.ConvergenceWarning

.. autoclass:: evalica.FewDrawsWarning

.. autoclass:: evalica.RustExtensionWarning

.. autoclass:: evalica.UndefinedResamplesWarning
```
