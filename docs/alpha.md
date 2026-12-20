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

The distance is `nominal`, `ordinal`, `interval`, `ratio`, or a function. Choose it by what the labels are: `nominal` for categories, `ordinal` for ranks, `interval` for scores with equal steps, and `ratio` for amounts with a true zero, such as counts or durations. These data are the example of [Krippendorff (2011)](https://repository.upenn.edu/asc_papers/43), which gives alpha with all four distances:

```pycon
>>> distances = ["nominal", "ordinal", "interval", "ratio"]
>>> {distance: round(alpha(data, distance=distance).alpha, 3) for distance in distances}
{'nominal': 0.743, 'ordinal': 0.815, 'interval': 0.849, 'ratio': 0.797}

```

Strings are categorical labels, so `interval` and `ratio` need numbers; convert strings with `pd.to_numeric` first.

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
