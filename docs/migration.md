# Migration

## Crowd-Kit

Users of the [Crowd-Kit](https://github.com/Toloka/crowd-kit) library can easily switch to Evalica by replacing their `label` item references with the corresponding `Winner` values.

```python
import pandas as pd
from crowdkit.aggregation import BradleyTerry

df = pd.DataFrame(
    [
        ["item1", "item2", "item1"],
        ["item3", "item2", "item2"],
        ["item3", "item1", "item3"],
        ["item1", "item3", "item1"],
    ],
    columns=["left", "right", "label"],
)
agg_bt = BradleyTerry(n_iter=100).fit_predict(df)
```

Evalica takes lists, NumPy arrays and pandas columns with any names, so no data frame is needed.

```pycon
>>> import pandas as pd
>>> from evalica import bradley_terry, Winner
>>> df = pd.DataFrame(
...     [
...         ["item1", "item2", Winner.X],
...         ["item3", "item2", Winner.Y],
...         ["item3", "item1", Winner.X],
...         ["item1", "item3", Winner.X],
...     ],
...     columns=["left", "right", "label"],
... )
>>> bradley_terry(df["left"], df["right"], df["label"], limit=100).scores.round(3)
item1    1.521
item2    1.000
item3    0.657
Name: bradley_terry, dtype: float64

```

Or simply:

```pycon
>>> scores = bradley_terry(
...     ["item1", "item3", "item3", "item1"],
...     ["item2", "item2", "item1", "item3"],
...     [Winner.X, Winner.Y, Winner.X, Winner.X],
...     limit=100,
... )

```

If one item never loses, its Bradley–Terry score does not exist, and Evalica raises `SeparationError` instead of returning a number that depends on when the iterations stopped. Pass `smoothing` to add a small prior.

## NLTK

Users of the [NLTK](https://www.nltk.org/) library computing Krippendorff's alpha via `AnnotationTask` can pass the same labels to `alpha` as a table of coders by items.

```python
from nltk.metrics import binary_distance
from nltk.metrics.agreement import AnnotationTask

data = [
    ("coder1", "item1", 1),
    ("coder1", "item2", 2),
    ("coder2", "item1", 1),
    ("coder2", "item2", 3),
    ("coder3", "item1", 2),
    ("coder3", "item2", 2),
]
task = AnnotationTask(data, distance=binary_distance)
task.alpha()
```

Evalica accepts a pandas DataFrame with observers as rows and units as columns, avoiding the need to construct `(coder, item, label)` triples manually. The built-in distance metrics are specified by name.

```pycon
>>> import pandas as pd
>>> from evalica import alpha
>>> df = pd.DataFrame(
...     [[1, 2], [1, 3], [2, 2]],
... )
>>> result = alpha(df, distance="nominal")
>>> round(result.alpha, 3)
0.091

```

NLTK's `binary_distance` corresponds to Evalica's `"nominal"` and `interval_distance` corresponds to `"interval"`.
