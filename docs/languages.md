# Rust and JavaScript

Evalica's methods are written twice: in plain Python, as a reference that is easy to check, and in Rust, which is fast. Python calls the Rust core by default; set `EVALICA_NIJE_BRZO=1` to run the reference instead. JavaScript calls the same Rust core through WebAssembly. The test suite checks that the implementations give the same scores and raise the same errors.

## What Each Language Has

| Feature | Python | Rust | JavaScript |
|---|:---:|:---:|:---:|
| Counting, average win rate | ✓ | ✓ | ✓ |
| Bradley–Terry, Newman | ✓ | ✓ | ✓ |
| Elo | ✓ | ✓ | ✓ |
| Eigenvector, PageRank | ✓ | ✓ | ✓ |
| Krippendorff's alpha, its confidence interval and its bootstrap | ✓ | ✓ | ✓ |
| Named errors, checked before the computation | ✓ | ✓ | ✓ |
| Any labels, not only indices | ✓ | | |
| Rank intervals from bootstrap draws | ✓ | ✓ | ✓ |
| Rank intervals from a covariance or standard errors | ✓ | ✓¹ | ✓¹ |
| Leaderboards of per-item scores | ✓ | | |
| Covariance of Bradley–Terry and Newman | ✓ | ✓ | ✓ |
| Bootstrap of pairwise rankings | ✓ | ✓ | ✓² |
| Tables to pairs | ✓ | | |
| Judge check | ✓ | | |
| Command line and web app | ✓ | | |

¹ The normal draws come from another generator than NumPy's, so the ranks agree with Python's in distribution, not draw for draw. Standard errors are a diagonal covariance.

² Percentile and basic intervals; BCa needs SciPy and is only in Python.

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

`method::Method` ranks the comparisons with any method as Python does, dropping the elements that were never compared, and `method::bootstrap` refits it on resamples. `covariance::covariance` gives the log-scores of Bradley–Terry or Newman with their covariance, and `leaderboard::rank_covariance` and `leaderboard::rank_draws` turn a covariance or bootstrap draws into rank intervals. Every function returns `Result<_, evalica::error::Error>`. The crate runs the same examples as doctests. The full API is on [docs.rs](https://docs.rs/evalica).

`alpha::alpha_confidence_interval_from_factorized` gives Krippendorff's alpha with its interval; [Alpha](alpha.md#confidence-interval) shows it in every language.

## JavaScript

```console
$ npm install evalica
```

The package is the Rust core compiled to WebAssembly, with one build for Node.js and one for browsers and bundlers. The functions are named as in Python, in camel case: `counting`, `averageWinRate`, `bradleyTerry`, `newman`, `eigen`, `pagerank`, `elo`, `alpha`, `alphaConfidenceInterval`, `alphaBootstrap`, `bootstrap`, `covariance`, `rankIntervals`, `rankIntervalsFromCovariance` and `nextPairs`. They take the elements as indices from 0, the winners as `Winner.X`, `Winner.Y` or `Winner.Draw` (`1`, `2` and `0`), and the options of Python as an object in camel case, such as `{ winWeight: 1, smoothing: 1 }`. An unknown option is an error. The package has TypeScript types, and the full API is on [jsDocs.io](https://www.jsdocs.io/package/evalica).

```javascript
const { Winner, bradleyTerry } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const result = bradleyTerry(
    [0, 1, 0, 1], [1, 2, 2, 0], [Winner.X, Winner.Y, Winner.Draw, Winner.X], items.length);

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

When your data has names rather than indices, number the names first:

```javascript
const { Winner, elo } = require("evalica");

const votes = [
    { a: "pizza", b: "burger", winner: "a" },
    { a: "burger", b: "sushi", winner: "b" },
    { a: "pizza", b: "sushi", winner: "tie" },
];
const outcome = { a: Winner.X, b: Winner.Y, tie: Winner.Draw };

const items = [...new Set(votes.flatMap((vote) => [vote.a, vote.b]))];
const index = new Map(items.map((item, i) => [item, i]));

const result = elo(
    votes.map((vote) => index.get(vote.a)),
    votes.map((vote) => index.get(vote.b)),
    votes.map((vote) => outcome[vote.winner]),
    items.length,
    { k: 32 },
);

result.elements.forEach((element, i) => console.log(items[element], result.scores[i].toFixed(1)));
// pizza 1016.0
// burger 968.7
// sushi 1015.3
```

`bootstrap(method, xs, ys, winners, total)` refits a method built by `Method` on resampled comparisons, as `bootstrap` in Python; its options are `weights`, `winWeight`, `tieWeight`, `clusters`, `nResamples`, `confidenceLevel`, `bootstrapMethod` and `randomState`. It returns the full fit with `low`, `high`, `stderr`, `missing` and the `distribution` of the draws, one row of the scored elements per resample. The resamples come from another generator than NumPy's, so the intervals agree with Python's in distribution, not digit for digit.

```javascript
const { Method, bootstrap } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const xs = [0, 1, 0, 1, 2, 0, 2, 1];
const ys = [1, 2, 2, 0, 0, 1, 1, 0];
const winners = [1, 2, 0, 1, 2, 1, 1, 2];
const result = bootstrap(Method.bradleyTerry({ smoothing: 1 }), xs, ys, winners, items.length, { randomState: 42 });

result.elements.forEach((element, i) =>
    console.log(items[element], result.scores[i].toFixed(3), result.low[i].toFixed(3), result.high[i].toFixed(3)));
// pizza 1.546 0.778 2.902
// burger 0.504 0.258 1.158
// sushi 1.284 0.682 2.027
```

The results of `bootstrap` and `covariance` rank themselves: `result.rankIntervals()` is `rank_intervals(result)` in Python. Its options are `confidenceLevel` and `simultaneous`, and for `covariance` also `nSimulations` and `randomState`. For your own scores, `rankIntervals(scores, draws)` takes the scores and the bootstrap draws row by row, one row of all the elements per resample, with `NaN` for a missing draw, as `rank_intervals(scores, draws=draws)` in Python; for Bradley–Terry and Newman, pass the [logarithms](methods.md#getting-intervals-for-any-method) of both. It returns `rankLow`, `rankHigh`, `low`, `high`, `missing` and `better` in the order of the elements; `better[i * n + j]` is `1` when element `i` is clearly better than element `j`.

```javascript
const { rankIntervals } = require("evalica");

const draws = [3.1, 2.0, 0.0, 2.9, 2.1, NaN, 3.0, 1.9, 0.1, 3.05, 2.0, -0.1];
const result = rankIntervals([3.0, 2.0, 0.0], draws);

console.log(Array.from(result.rankLow), Array.from(result.rankHigh));
// [ 1, 2, 3 ] [ 1, 2, 3 ]
```

`covariance(method, xs, ys, winners, total)` fits `Method.bradleyTerry()` or `Method.newman()` and returns the logarithms of its scores in `scores`, their `cov`, row-major, and `elements`, `absent`, `iterations` and `v`, as `covariance` in Python; its options are `weights`, `winWeight`, `tieWeight` and `clusters`. For your own scores, `rankIntervalsFromCovariance(scores, cov)` does what `rank_intervals(scores, cov=cov)` does in Python; its options are `confidenceLevel`, `simultaneous`, `nSimulations` and `randomState`.

```javascript
const { Method, covariance } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const xs = [0, 1, 0, 1, 2, 0, 2, 1];
const ys = [1, 2, 2, 0, 0, 1, 1, 0];
const winners = [1, 2, 0, 1, 2, 1, 1, 2];
const fit = covariance(Method.bradleyTerry(), xs, ys, winners, items.length);
const result = fit.rankIntervals({ randomState: 42 });

fit.elements.forEach((element, i) =>
    console.log(items[element], fit.scores[i].toFixed(3), result.rankLow[i], result.rankHigh[i]));
// pizza 0.646 1 3
// burger -1.049 1 3
// sushi 0.403 1 3
```

Eight votes are too few to separate three items, so every rank spans 1 to 3, as in Python.

`alphaConfidenceInterval(codes, values, units, raters)` gives Krippendorff's alpha with its interval, as `alpha_confidence_interval` in Python. It takes the ratings unit by unit, each as the index of its value or `-1` when it is missing; its options are `distance`, `clusters` and `confidenceLevel`. `alphaBootstrap` takes the same ratings and gives the interval by resampling; its options are `distance`, `clusters`, `nResamples`, `confidenceLevel` and `randomState`.

`nextPairs(elements, rankLow, rankHigh, total, top)` chooses the pairs to compare next from the rank intervals of the `elements` out of `total`, as `next_pairs` in Python; its options are `size` and `randomState`. It returns the indices `xs` and `ys`, which are empty when the top is found.

A ranking has `scores`, the `elements` they belong to, the `absent` elements that were never compared, and the `iterations` of an iterative method (8 here). Invalid input throws an `Error` whose `name` is the Python exception name, such as `LengthMismatchError`; see [Errors](errors.md). A method that stops at its iteration limit warns with `console.warn`.
