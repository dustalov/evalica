# Evalica

**Evalica** [&#x025b;&#x02c8;&#x028b;alit&#x0361;sa] (eh-vah-lee-tsah) turns evaluation results into rankings you can defend. It ranks models from pairwise votes or per-item scores, tells which ranks are settled and which are not, and checks whether human annotators and LLM judges can be trusted. The core is written in Rust and runs in Python, Rust and JavaScript.

[![Evalica](../Evalica-Social.svg)](https://github.com/dustalov/evalica)

## Install

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```console
$ pip install evalica
```

or `conda install conda-forge::evalica`. Wheels are built for Linux, macOS and Windows; NumPy arrays and pandas objects go in and come out.

Free-threaded Python works from version 3.15, where threads run the Rust core at the same time. Threads may share the data, but none may change an array while another one uses it.
:::

:::{tab-item} Rust
:sync: rust

```console
$ cargo add evalica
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
use evalica::{Comparisons, Elo, Method, Winner};

fn main() -> Result<(), evalica::Error> {
    // pizza = 0, burger = 1, sushi = 2
    let winners = [Winner::X, Winner::Y, Winner::Draw];
    let comparisons = Comparisons::new(&[0, 1, 0], &[1, 2, 2], &winners, 3);
    let fit = Method::from(Elo::default()).fit(&comparisons)?;

    println!("{:.6}", fit.scores); // [1001.999934, 996.011513, 1001.988553]

    Ok(())
}
```
:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const { Winner, elo } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const xs = [0, 1, 0];
const ys = [1, 2, 2];
const winners = [Winner.X, Winner.Y, Winner.Draw];

const result = elo(xs, ys, winners, items.length);
result.elements.forEach((element, i) => console.log(items[element], result.scores[i].toFixed(6)));
// pizza 1001.999934
// burger 996.011513
// sushi 1001.988553
```
:::
::::

Every language gives the same numbers. Python takes any labels; Rust and JavaScript take indices from 0, and [`indexing`](languages.md) turns names into them.

## What Evalica Answers

Every function and option is shown on public data. The case studies use data from 2026 where it shows the point; the others use older data, because we found no newer release that does. The year after each study is the year of its data.

| Question | Functions and options | Shown in | Why this data |
|---|---|---|---|
| Which model wins the most votes? | `bradley_terry`, `newman`, `eigen`, `pagerank` with `damping`, `counting`, `average_win_rate`, `pairwise_frame`; `solver` | [Tutorial](tutorial.ipynb), [WebDev Arena](case-studies/webdev-arena.ipynb) (2026) | real 2026 votes, where some models met only a few times |
| How should ties count? | `win_weight`, `tie_weight`, `newman`, also in `covariance` | [Tutorial](tutorial.ipynb), [Style Control](case-studies/style-control.ipynb) (2025) | most comparisons of SWE-bench results are ties, and more than a quarter of LMArena's votes |
| When is Elo right? | `elo` with `k`, `base` and `scale` | [WebDev Arena](case-studies/webdev-arena.ipynb) (2026) | the votes come in a known order, which we can shuffle |
| Which ranks are settled, and which models are tied? | `leaderboard`, `rank_intervals`, `covariance`, `bootstrap` | [SWE-bench](case-studies/swe-bench.ipynb) (2026), [WebDev Arena](case-studies/webdev-arena.ipynb) (2026), [Agent Arena](case-studies/agent-arena.ipynb) (2026) | per-item scores, votes, and votes from returning users |
| What if some results are missing? | the `missing` column of `leaderboard` | [SWE-bench](case-studies/swe-bench.ipynb) (2026), [Puzzling-Bench](case-studies/puzzling-bench.ipynb) (2026) | a model without results on some issues; calls that failed on the hardest puzzles |
| How much does scoring every model on the same items help? | `leaderboard` | [SWE-bench](case-studies/swe-bench.ipynb) (2026), [AlpacaEval 2.0](case-studies/alpaca-eval.ipynb) (2024) | every model answered the same items; AlpacaEval publishes the unpaired errors to compare with |
| What if the items or votes are related? | the `cluster` column, `clusters` | [SWE-bench](case-studies/swe-bench.ipynb) (2026), [Agent Arena](case-studies/agent-arena.ipynb) (2026), [Puzzling-Bench](case-studies/puzzling-bench.ipynb) (2026), [AlpacaEval 2.0](case-studies/alpaca-eval.ipynb) (2024) | 12 repositories, users with many votes, answers to the same puzzle, and 5 sources, too few for clustering |
| What if nobody says which items are related? | the `cluster` column, with clusters found from the text | [GSM-Symbolic](case-studies/gsm-symbolic.ipynb) (2026) | 5,000 questions made from 100, so we can compare the clusters with the true ones |
| How do I score a ratio of sums, such as a cost per solved issue? | the `numerator` and `denominator` columns | [SWE-bench](case-studies/swe-bench.ipynb) (2026) | the results include costs |
| How do I rank models across several benchmarks or signals? | `table_pairs` with `weights`, or an average with `rank_intervals` | [Agent Arena](case-studies/agent-arena.ipynb) (2026), [Open LLM Leaderboard](case-studies/open-llm-leaderboard.ipynb) (2025) | nine signals of one arena, by their wins and by their average; 435 models on six benchmarks, by their average and by their wins |
| Is it the model or the harness around it? | `leaderboard` | [SWE-bench](case-studies/swe-bench.ipynb) (2026) | five models in two harnesses on the same issues |
| Can my data support a ranking at all? | `lint`, `clusters` | [Enough Data?](case-studies/enough-data.ipynb) (2020–2025) | 30 problems answered four times each, 11,044 votes of 30 people, and a dataset that passes |
| Do my annotators agree beyond chance? | `alpha`, `alpha_confidence_interval`, `alpha_bootstrap`, the four distances | [Same Words](case-studies/same-words.ipynb) (2026), [Puzzling-Bench](case-studies/puzzling-bench.ipynb) (2026), [MT-Bench](case-studies/mt-bench.ipynb) (2023), [Measuring Agreement](agreement.md) | crowd workers and experts; three LLM judges and four people on the same answers; Krippendorff's own example gives all four distances |
| What if a rater can choose several labels? | `alpha` and `alpha_confidence_interval` with a distance function | [GoEmotions](case-studies/go-emotions.ipynb) (2020), [Measuring Agreement](agreement.md#a-distance-of-your-own) | 82 raters chose any of 27 emotions for 58,000 comments, and every rating is public |
| Can an LLM judge replace the annotators? | `judge_check` with `epsilon` | [Same Words](case-studies/same-words.ipynb) (2026), [Puzzling-Bench](case-studies/puzzling-bench.ipynb) (2026), [MT-Bench](case-studies/mt-bench.ipynb) (2023) | crowd workers, `epsilon=0.1`, and experts, `epsilon=0.2`; three judges tested on one human audit |
| How do I correct a judge with a few human labels? | `leaderboard(..., human=...)` | [Same Words](case-studies/same-words.ipynb) (2026), [MT-Bench](case-studies/mt-bench.ipynb) (2023) | one quantity with a biased judge; six models judged by GPT-4 and by people, where GPT-4 favours itself |
| How do I control for style? | `indexing`, `rank_intervals` with `cov` | [Style Control](case-studies/style-control.ipynb) (2025) | LMArena's votes with the length and markdown of every answer |
| Why are the methods right, and when are they not? | | [Statistical Foundations](foundations.md) | every method with its sources, its assumptions and its limits |
| What can no interval fix? | | [AlpacaEval 2.0](case-studies/alpaca-eval.ipynb) (2024), [Open LLM Leaderboard](case-studies/open-llm-leaderboard.ipynb) (2025) | the judge prefers longer answers and can be gamed; the scorer could not read the answers of the best models |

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

case-studies/webdev-arena
case-studies/swe-bench
case-studies/agent-arena
case-studies/puzzling-bench
case-studies/same-words
case-studies/mt-bench
case-studies/go-emotions
case-studies/alpaca-eval
case-studies/style-control
case-studies/enough-data
case-studies/gsm-symbolic
case-studies/open-llm-leaderboard
```

```{toctree}
:hidden:
:caption: How-to Guides

guide
build-leaderboard
judges
agreement
check-data
handling-errors
languages
cli
migration
```

```{toctree}
:hidden:
:caption: Explanation

foundations
methods
uncertainty
alternatives
```

```{toctree}
:hidden:
:caption: API Reference

leaderboard
covariance
bradley-terry
elo
counting
linalg
pairs
judge-check
alpha
lint
errors
utils
```
