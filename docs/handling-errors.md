# Handling Errors and Warnings

An error means that Evalica gives no answer. A warning means that it gives one that you should not take as it is. The [reference](errors.md) lists all of them.

## Errors

What can be checked up front is checked before the computation, so a method either fails with a named error or returns finite scores. Three errors come later, because only the computation shows them: scores that do not fit in floating-point numbers, too few resamples with defined scores, and a BCa interval that is undefined.
The WebAssembly functions throw a JavaScript `Error` whose `name` is the Python exception name, and a `SeparationError` carries `groups`.
In Rust, `Error::name` gives the same name.

The attributes of an error hold what is wrong, so a script can act on it. Here, pizza has won every comparison, and no finite scores exist:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> from evalica import SeparationError, Winner, bradley_terry
>>> try:
...     bradley_terry(["pizza", "burger"], ["burger", "sushi"], [Winner.X, Winner.Draw])
... except SeparationError as error:
...     print([group.tolist() for group in error.groups])
[['pizza'], ['burger', 'sushi']]

```
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{BradleyTerry, Comparisons, Error, Method, Winner};

fn main() {
    let items = ["pizza", "burger", "sushi"];
    let winners = [Winner::X, Winner::Draw];
    let comparisons = Comparisons::new(&[0, 1], &[1, 2], &winners, items.len());

    if let Err(Error::Separated { groups, .. }) = Method::from(BradleyTerry::default()).fit(&comparisons) {
        for group in &groups {
            println!("{:?}", group.iter().map(|&i| items[i]).collect::<Vec<_>>());
        }
    }
    // ["pizza"]
    // ["burger", "sushi"]
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { Winner, bradleyTerry } = require("evalica");

const items = ["pizza", "burger", "sushi"];

try {
    bradleyTerry([0, 1], [1, 2], [Winner.X, Winner.Draw], items.length);
} catch (error) {
    console.log(error.name, error.groups.map((group) => group.map((i) => items[i])));
}
// SeparationError [ [ 'pizza' ], [ 'burger', 'sushi' ] ]
```
:::
::::

## Warnings

Every warning is an `EvalicaWarning`, and its attributes hold the numbers of its message.
An `AssumptionWarning` is about your data, and the remedy is usually more data; the others are about the settings of the computation.
[`lint`](check-data.md) finds these problems before you run a method. When a script must not go on with such data, turn the first kind into errors:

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
