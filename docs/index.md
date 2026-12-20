# Evalica

**Evalica** [&#x025b;&#x02c8;&#x028b;alit&#x0361;sa] (eh-vah-lee-tsah) turns evaluation results into rankings you can defend. It ranks models from pairwise votes or per-item scores, tells which ranks are settled and which are not, and checks whether human annotators and LLM judges can be trusted. The core is written in Rust and runs in Python, Rust and JavaScript.

[![Evalica](https://raw.githubusercontent.com/dustalov/evalica/master/Evalica.svg)](https://github.com/dustalov/evalica)

## Install

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```console
$ pip install evalica
```

or `conda install conda-forge::evalica`. Wheels are built for Linux, macOS and Windows; NumPy arrays and pandas objects go in and come out.
:::

:::{tab-item} Rust
:sync: rust

```console
$ cargo add evalica ndarray
```

The crate works on [ndarray](https://docs.rs/ndarray) arrays.
:::

:::{tab-item} JavaScript
:sync: javascript

```console
$ npm install evalica
```

The package runs in Node.js and in browsers; see [Rust and JavaScript](languages.md).
:::
::::

## Thirty Seconds

Three food experts compared pizza, burger and sushi: pizza beat burger, sushi beat burger, and pizza tied with sushi. Rank the three dishes with Elo.

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```pycon
>>> from evalica import elo, Winner
>>> result = elo(
...     ["pizza", "burger", "pizza"],
...     ["burger", "sushi", "sushi"],
...     [Winner.X, Winner.Y, Winner.Draw],
... )
>>> result.scores
pizza     1001.999934
sushi     1001.988553
burger     996.011513
Name: elo, dtype: float64

```
:::

:::{tab-item} Rust
:sync: rust

```rust
use evalica::{Winner, elo::elo};
use ndarray::array;

fn main() -> Result<(), evalica::error::Error> {
    // pizza = 0, burger = 1, sushi = 2
    let xs = array![0, 1, 0];
    let ys = array![1, 2, 2];
    let winners = array![Winner::X, Winner::Y, Winner::Draw];
    let weights = array![1.0, 1.0, 1.0];

    // initial, base, scale, k, win_weight, tie_weight
    let scores = elo(&xs.view(), &ys.view(), &winners.view(), &weights.view(), 3, 1000.0, 10.0, 400.0, 4.0, 1.0, 0.5)?;

    println!("{scores:.6}"); // [1001.999934, 996.011513, 1001.988553]

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { elo } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const xs = [0, 1, 0];
const ys = [1, 2, 2];
const winners = [1, 2, 0]; // 1 = X won, 2 = Y won, 0 = draw

const result = elo(xs, ys, winners, items.length);
result.elements.forEach((element, i) => console.log(items[element], result.scores[i].toFixed(6)));
// pizza 1001.999934
// burger 996.011513
// sushi 1001.988553
```
:::
::::

Every language gives the same numbers. Python takes any labels; Rust and JavaScript take indices from 0.

## What Evalica Answers

| Question | Function | Case Study |
|---|---|---|
| Which model wins the most votes? | `bradley_terry`, `elo`, `newman`, `eigen`, `pagerank`, `counting`, `average_win_rate` | [Chatbot Arena](case-studies/arena.ipynb) |
| Which ranks are settled, and which models are tied? | `leaderboard`, `rank_intervals`, `bradley_terry_covariance`, `bootstrap` | [SWE-bench](case-studies/swe-bench.ipynb), [Agent Arena](case-studies/agent-arena.ipynb), [AlpacaEval](case-studies/alpaca-eval.ipynb), [Chatbot Arena](case-studies/arena.ipynb) |
| How do I rank models across several benchmarks or signals? | `table_pairs` | [Agent Arena](case-studies/agent-arena.ipynb) |
| Do my annotators agree beyond chance? | `alpha`, `alpha_bootstrap` | [MT-Bench](case-studies/mt-bench.ipynb) |
| Can an LLM judge replace the annotators? | `judge_check` | [MT-Bench](case-studies/mt-bench.ipynb) |
| How do I correct a judge with a few human labels? | `leaderboard(..., human=...)` | [MT-Bench](case-studies/mt-bench.ipynb) |

Each case study downloads a public dataset, reproduces a published number, and then shows what Evalica adds. Evalica does not run models, store results or draw plots; it works alongside the tools that do.

## Citation

If you use Evalica in research, please cite [Ustalov (2025)](https://aclanthology.org/2025.coling-demos.6):

```bibtex
@inproceedings{Ustalov:25,
  author    = {Ustalov, Dmitry},
  title     = {{Reliable, Reproducible, and Really Fast Leaderboards with Evalica}},
  year      = {2025},
  booktitle = {Proceedings of the 31st International Conference on Computational Linguistics: System Demonstrations},
  pages     = {46--53},
  address   = {Abu Dhabi, UAE},
  publisher = {Association for Computational Linguistics},
  eprint    = {2412.11314},
  eprinttype = {arxiv},
  eprintclass = {cs.CL},
  url       = {https://aclanthology.org/2025.coling-demos.6},
  language  = {english},
}
```

```{toctree}
:hidden:

tutorial
```

```{toctree}
:hidden:
:caption: Case Studies

case-studies/arena
case-studies/swe-bench
case-studies/alpaca-eval
case-studies/mt-bench
case-studies/agent-arena
```

```{toctree}
:hidden:
:caption: How-to Guides

guide
languages
cli
migration
```

```{toctree}
:hidden:
:caption: Explanation

methods
uncertainty
alternatives
```

```{toctree}
:hidden:
:caption: Reference

counting
bradley-terry
elo
linalg
leaderboard
judges
alpha
utils
errors
```
