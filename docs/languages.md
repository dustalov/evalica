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
| Alpha with a distance function of your own | ✓ | ✓ | |
| Named errors, checked before the computation | ✓ | ✓ | ✓ |
| [Checks of the data](check-data.md) before a method runs | ✓ | ✓ | ✓ |
| Any labels as elements | ✓ | `indexing` | `indexing` |
| Rank intervals from bootstrap draws | ✓ | ✓ | ✓ |
| Rank intervals from a covariance or standard errors | ✓ | ✓¹ | ✓¹ |
| [Leaderboards of per-item scores](build-leaderboard.md#scores-per-item), also corrected by human scores | ✓ | ✓ | ✓ |
| Covariance of any method except the average win rate and Elo | ✓ | ✓ | ✓ |
| Bootstrap of pairwise rankings | ✓ | ✓ | ✓² |
| [Judge check](judges.md) | ✓ | ✓ | ✓ |
| Tables to pairs | ✓ | | |
| Command line and web app | ✓ | | |

¹ Standard errors are a diagonal covariance.

² Percentile and basic intervals; BCa needs SciPy and is only in Python.

The features only in Python prepare the data or are shells around the methods.

## Rust

```console
$ cargo add evalica
```

Elements are indices from 0 to `total - 1`, and `indexing` numbers names. `Method` ranks the comparisons with any method as Python does:

```rust
use evalica::{BradleyTerry, Comparisons, Method, Winner, utils::indexing};

fn main() -> Result<(), evalica::Error> {
    let (xs, ys, index) = indexing(
        &["pizza", "burger", "pizza", "burger"],
        &["burger", "sushi", "sushi", "pizza"],
        None,
    )?;
    let winners = [Winner::X, Winner::Y, Winner::Draw, Winner::X];
    let comparisons = Comparisons::new(&xs, &ys, &winners, index.len());
    let fit = Method::from(BradleyTerry::default()).fit(&comparisons)?;

    for (name, score) in index.iter().zip(fit.expanded()) {
        println!("{name} {score:.3}");
    }
    // pizza 0.855
    // burger 0.558
    // sushi 2.096

    Ok(())
}
```

`fit.scores` leaves out the elements that were never compared, and `fit.expanded()` gives them NaN. The options have the defaults of Python; set the others by name, as in `BradleyTerry { smoothing: 1.0, ..Default::default() }`. The weights of the comparisons, wins and ties are fields of `Comparisons`.

`method::bootstrap` refits a method on resamples, and `covariance::covariance` gives the scores of any method except the average win rate and Elo with their covariance; for Bradley–Terry and Newman, their logarithms. `leaderboard::rank_covariance` and `leaderboard::rank_draws` turn a covariance or bootstrap draws into rank intervals. Every function returns `Result<_, evalica::Error>`. The full API, with more examples, is on [docs.rs](https://docs.rs/evalica).

`scores::leaderboard` ranks models by their [scores on every item](build-leaderboard.md#scores-per-item), and `alpha::alpha_confidence_interval_from_factorized` gives [Krippendorff's alpha with its interval](agreement.md#confidence-interval). `judge::judge_check` tests whether an LLM judge can [replace the annotators](judges.md#testing-a-judge).

## JavaScript

```console
$ npm install evalica
```

The package is the Rust core compiled to WebAssembly, with one build for Node.js and one for browsers and bundlers. The functions are named as in Python, in camel case: `counting`, `averageWinRate`, `bradleyTerry`, `newman`, `eigen`, `pagerank`, `elo`, `alpha`, `alphaConfidenceInterval`, `alphaBootstrap`, `bootstrap`, `covariance`, `rankIntervals`, `rankIntervalsFromCovariance`, `leaderboard`, `judgeCheck`, `nextPairs`, `indexing`, `lint.comparisons`, `lint.scores` and `lint.ratings`. They take the elements as indices from 0, the winners as `Winner.X`, `Winner.Y` or `Winner.Draw` (`1`, `2` and `0`), and the options of Python as an object in camel case, such as `{ winWeight: 1, smoothing: 1 }`. An unknown option is an error. The package has TypeScript types, and the full API is on [jsDocs.io](https://www.jsdocs.io/package/evalica).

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

`import { bradleyTerry } from "evalica"` works in Node.js too. In a browser or with a bundler, load the module once before calling a function; [examples/wasm](https://github.com/dustalov/evalica/tree/master/examples/wasm) is a page that does this:

```javascript
import init, { bradleyTerry } from "evalica";

await init();
```

Python gives the same scores for `bradley_terry([0, 1, 0, 1], [1, 2, 2, 0], [Winner.X, Winner.Y, Winner.Draw, Winner.X])`.

### Names Instead of Indices

When your data has names rather than indices, number them with `indexing`, as in Python:

```javascript
const { Winner, elo, indexing } = require("evalica");

const votes = [
    { a: "pizza", b: "burger", winner: "a" },
    { a: "burger", b: "sushi", winner: "b" },
    { a: "pizza", b: "sushi", winner: "tie" },
];
const outcome = { a: Winner.X, b: Winner.Y, tie: Winner.Draw };

const { xs, ys, index } = indexing(votes.map((vote) => vote.a), votes.map((vote) => vote.b));
const winners = votes.map((vote) => outcome[vote.winner]);
const result = elo(xs, ys, winners, index.length, { k: 32 });

result.elements.forEach((element, i) => console.log(index[element], result.scores[i].toFixed(1)));
// pizza 1016.0
// burger 968.7
// sushi 1015.3
```

The scores are in the order of `elements`; Python sorts them from the best. The option `clusters` takes numbers too: `indexing(users, []).xs` numbers the names of the users.

### Intervals and Ranks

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

The results of `bootstrap` and `covariance` rank themselves: `result.rankIntervals()` is `rank_intervals(result)` in Python. Its options are `confidenceLevel` and `simultaneous`. For your own scores, `rankIntervals(scores, draws)` takes the scores and the bootstrap draws row by row, one row of all the elements per resample, with `NaN` for a missing draw, as `rank_intervals(scores, draws=draws)` in Python; for Bradley–Terry and Newman, pass the [logarithms](methods.md#getting-intervals-for-any-method) of both. Its option `nClusters` is the number of [clusters](uncertainty.md#dependent-items) behind the draws, one for all the elements, one per element, or `n * n` with one per difference, row by row and symmetric, as in `effectiveClusters`. It returns the `scores`, `rankLow`, `rankHigh`, `low`, `high`, `missing` and `better` in the order of the elements; `better[i * n + j]` is `1` when element `i` is clearly better than element `j`.

```javascript
const { rankIntervals } = require("evalica");

const draws = [3.1, 2.0, 0.0, 2.9, 2.1, NaN, 3.0, 1.9, 0.1, 3.05, 2.0, -0.1];
const result = rankIntervals([3.0, 2.0, 0.0], draws);

console.log(Array.from(result.rankLow), Array.from(result.rankHigh));
// [ 1, 2, 3 ] [ 1, 2, 3 ]
```

`covariance(method, xs, ys, winners, total)` fits any method except `Method.averageWinRate()` and `Method.elo()` and returns its `scores`, which are logarithms for `Method.bradleyTerry()` and `Method.newman()`, their `cov`, row-major, and `nClusters`, `effectiveClusters`, `elements`, `absent`, `iterations` and `v`, as `covariance` in Python; its options are `weights`, `winWeight`, `tieWeight` and `clusters`. For your own scores, `rankIntervalsFromCovariance(scores, cov)` does what `rank_intervals(scores, cov=cov)` does in Python; its options are `confidenceLevel`, `simultaneous` and `nClusters`, for which the results give `effectiveClusters`, row-major, one per [difference](uncertainty.md#dependent-items) of two scores. [What the intervals assume](uncertainty.md#what-the-intervals-assume) and the warnings are the same in every language.

```javascript
const { Method, covariance } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const xs = [0, 1, 0, 1, 2, 0, 2, 1];
const ys = [1, 2, 2, 0, 0, 1, 1, 0];
const winners = [1, 2, 0, 1, 2, 1, 1, 2];
const fit = covariance(Method.bradleyTerry(), xs, ys, winners, items.length);
const result = fit.rankIntervals();

fit.elements.forEach((element, i) =>
    console.log(items[element], fit.scores[i].toFixed(3), result.rankLow[i], result.rankHigh[i]));
// pizza 0.646 1 3
// burger -1.049 1 3
// sushi 0.403 1 3
```

Eight votes are too few to separate three items, so every rank spans 1 to 3, as in Python.

### Leaderboards

`leaderboard(scores, models, items)` ranks models by their [scores on every item](build-leaderboard.md#scores-per-item), as `leaderboard` in Python. It takes the scores model by model, with `null` or `NaN` for a missing one; its options are `denominators`, `human`, `clusters`, `confidenceLevel` and `simultaneous`. It returns what `rankIntervals` does.

### Agreement

`alphaConfidenceInterval(codes, values, units, raters)` gives Krippendorff's alpha with its interval, as `alpha_confidence_interval` in Python. It takes the ratings unit by unit, each as the index of its value or `-1` when it is missing; its options are `distance`, `clusters` and `confidenceLevel`. `alphaBootstrap` takes the same ratings and gives the interval by resampling; its options are `distance`, `clusters`, `nResamples`, `confidenceLevel` and `randomState`.

`judgeCheck(judge, humans, annotators)` tests whether an LLM judge can [replace the annotators](judges.md#testing-a-judge), as `judge_check` in Python. It takes the human labels annotator by annotator, with `null` or `NaN` for a missing one; its options are `scoring`, `epsilon`, `q` and `minItems`.

### Next Pairs

`nextPairs(elements, rankLow, rankHigh, total, top)` chooses the pairs to compare next from the rank intervals of the `elements` out of `total`, as `next_pairs` in Python; its options are `size` and `randomState`. It returns the indices `xs` and `ys`, which are empty when the top is found.

### Results, Errors and Warnings

A ranking has `scores`, the `elements` they belong to, the `absent` elements that were never compared, and the `iterations` of an iterative method. Invalid input throws an `Error` whose `name` is the Python exception name, such as `LengthMismatchError`; see [Errors](handling-errors.md). The warnings go to `console.warn` and start with the name of the Python class, such as `ConvergenceWarning`.
