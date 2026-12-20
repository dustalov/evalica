# Alpha

`alpha` takes a matrix with one row per rater and one column per unit; a missing rating is `None` or NaN.

```pycon
>>> import pandas as pd
>>> from evalica import alpha
>>> data = pd.DataFrame(
...     [
...         [1, 1, None, 1],
...         [2, 2, 3, 2],
...         [3, 3, 3, 3],
...         [3, 3, 3, 3],
...         [2, 2, 2, 2],
...         [1, 2, 3, 4],
...         [4, 4, 4, 4],
...         [1, 1, 2, 1],
...         [2, 2, 2, 2],
...         [None, 5, 5, 5],
...         [None, None, 1, 1],
...     ]
... ).T
>>> result = alpha(data, distance="nominal")
>>> round(result.alpha, 3)
0.743

```

The distance is `nominal`, `ordinal`, `interval`, `ratio`, or a function. Strings are categorical labels, so `interval` and `ratio` need numbers; convert strings with `pd.to_numeric` first.

```{eval-rst}
.. autofunction:: evalica.alpha

.. autoclass:: evalica.AlphaResult
   :members:

.. autofunction:: evalica.alpha_bootstrap

.. autoclass:: evalica.AlphaBootstrapResult
   :members:

.. autodata:: evalica.DistanceName

.. autoclass:: evalica.DistanceFunc
   :special-members: __call__
```
