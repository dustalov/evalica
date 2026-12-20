# Rust and JavaScript

Evalica's methods are written twice: in plain Python, as a reference that is easy to check, and in Rust, which is fast. Python calls the Rust core by default; set `EVALICA_NIJE_BRZO=1` to run the reference instead. JavaScript calls the same Rust core through WebAssembly. The test suite checks that the implementations give the same scores and raise the same errors.

## What Each Language Has

| Feature | Python | Rust | JavaScript |
|---|:---:|:---:|:---:|
| Counting, average win rate | ✓ | ✓ | ✓ |
| Bradley–Terry, Newman | ✓ | ✓ | ✓ |
| Elo | ✓ | ✓ | ✓ |
| Eigenvector, PageRank | ✓ | ✓ | ✓ |
| Krippendorff's alpha and its bootstrap | ✓ | ✓ | ✓ |
| Named errors, checked before the computation | ✓ | ✓ | ✓ |
| Any labels, not only indices | ✓ | | |
| Rank intervals from bootstrap draws | ✓ | ✓ | ✓ |
| Rank intervals from a covariance or standard errors | ✓ | ✓¹ | |
| Leaderboards of per-item scores | ✓ | | |
| Bradley–Terry covariance | ✓ | | |
| Bootstrap of pairwise rankings | ✓ | | |
| Tables to pairs | ✓ | | |
| Judge check | ✓ | | |
| Command line and web app | ✓ | | |

¹ `leaderboard::clearly_better` takes the normal draws and the variances of the differences; Python draws them with NumPy.

The features only in Python are thin statistical layers over the Rust core, built on NumPy, SciPy and pandas. The Rust crate and the WebAssembly module have the methods themselves.

## Rust

```console
$ cargo add evalica ndarray
```

Elements are indices from 0 to `total - 1`. `elo` takes the comparisons directly; the other methods take a matrix of wins built by `utils::matrices`:

```rust
use evalica::{Winner, bradley_terry::bradley_terry, utils::{matrices, weighted_matrix}};
use ndarray::array;

fn main() -> Result<(), evalica::error::Error> {
    let xs = array![0, 1, 0, 1];
    let ys = array![1, 2, 2, 0];
    let winners = array![Winner::X, Winner::Y, Winner::Draw, Winner::X];
    let weights = array![1.0, 1.0, 1.0, 1.0];

    let (wins, ties) = matrices(&xs.view(), &ys.view(), &winners.view(), &weights.view(), 3)?;
    let matrix = weighted_matrix(&wins.view(), &ties.view(), 1.0, 0.5);
    let (scores, convergence) = bradley_terry(&matrix.view(), 0.0, 1e-6, 100)?;

    assert!(convergence.converged);
    println!("{scores:.3}"); // [0.855, 0.558, 2.096]

    Ok(())
}
```

Every function returns `Result<_, evalica::error::Error>`. The crate runs the same examples as doctests. The full API is on [docs.rs](https://docs.rs/evalica).

## JavaScript

```console
$ npm install evalica
```

The package is the Rust core compiled to WebAssembly, with one build for Node.js and one for browsers and bundlers. The functions are named as in Python, in camel case: `counting`, `averageWinRate`, `bradleyTerry`, `newman`, `eigen`, `pagerank`, `elo`, `alpha`, `alphaBootstrap` and `rankIntervals`. They take arrays of indices and winners (`1` when X won, `2` when Y won, `0` for a draw); the options are optional and in the order of the Rust function.

```javascript
const { bradleyTerry } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const result = bradleyTerry([0, 1, 0, 1], [1, 2, 2, 0], [1, 2, 0, 1], items.length);

result.elements.forEach((element, i) => console.log(items[element], result.scores[i].toFixed(3)));
// pizza 0.855
// burger 0.558
// sushi 2.096
```

In a browser or with a bundler, load the module once before calling a function; [examples/wasm](https://github.com/dustalov/evalica/tree/master/examples/wasm) is a page that does this:

```javascript
import init, { bradleyTerry } from "evalica";

await init();
```

Python gives the same scores for `bradley_terry([0, 1, 0, 1], [1, 2, 2, 0], [Winner.X, Winner.Y, Winner.Draw, Winner.X])`.

`rankIntervals(scores, draws)` takes the scores and the bootstrap draws row by row, one row of all the elements per resample, with `NaN` for a missing draw, as `rank_intervals(scores, draws=draws)` in Python. It returns `rankLow`, `rankHigh`, `low`, `high`, `missing` and `better` in the order of the elements; `better[i * n + j]` is `1` when element `i` is clearly better than element `j`.

```javascript
const { rankIntervals } = require("evalica");

const draws = [3.1, 2.0, 0.0, 2.9, 2.1, NaN, 3.0, 1.9, 0.1, 3.05, 2.0, -0.1];
const result = rankIntervals([3.0, 2.0, 0.0], draws);

console.log(Array.from(result.rankLow), Array.from(result.rankHigh));
// [ 1, 2, 3 ] [ 1, 2, 3 ]
```

A ranking has `scores`, the `elements` they belong to, the `absent` elements that were never compared, and the `iterations` of an iterative method (8 here). Invalid input throws an `Error` whose `name` is the Python exception name, such as `LengthMismatchError`; see [Errors](errors.md). A method that stops at its iteration limit warns with `console.warn`.
