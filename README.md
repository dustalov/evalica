# Evalica, your favourite evaluation toolkit

[![Evalica](https://raw.githubusercontent.com/dustalov/evalica/master/Evalica.svg)](https://github.com/dustalov/evalica)

[![Tests][github_tests_badge]][github_tests_link]
[![Read the Docs][rtfd_badge]][rtfd_link]
[![PyPI Version][pypi_badge]][pypi_link]
[![Anaconda.org][conda_badge]][conda_link]
[![crates.io][crates_badge]][crates_link]
[![Codecov][codecov_badge]][codecov_link]
[![CodSpeed Badge][codspeed_badge]][codspeed_link]

[github_tests_badge]: https://github.com/dustalov/evalica/actions/workflows/test.yml/badge.svg?branch=master
[github_tests_link]: https://github.com/dustalov/evalica/actions/workflows/test.yml
[rtfd_badge]: https://readthedocs.org/projects/evalica/badge/
[rtfd_link]: https://evalica.readthedocs.io/
[pypi_badge]: https://badge.fury.io/py/evalica.svg
[pypi_link]: https://pypi.python.org/pypi/evalica
[conda_badge]: https://anaconda.org/conda-forge/evalica/badges/version.svg
[conda_link]: https://anaconda.org/conda-forge/evalica
[crates_badge]: https://img.shields.io/crates/v/evalica
[crates_link]: https://crates.io/crates/evalica
[codecov_badge]: https://codecov.io/gh/dustalov/evalica/branch/master/graph/badge.svg
[codecov_link]: https://codecov.io/gh/dustalov/evalica
[codspeed_badge]: https://img.shields.io/endpoint?url=https://codspeed.io/badge.json
[codspeed_link]: https://codspeed.io/dustalov/evalica

**Evalica** [&#x025b;&#x02c8;&#x028b;alit&#x0361;sa] (eh-vah-lee-tsah) is an evaluation toolkit for statistical analysis, combining fast Rust implementations with Python APIs for ranking, reliability, and uncertainty estimation. Evalica is fully compatible with [NumPy](https://numpy.org/) arrays and [pandas](https://pandas.pydata.org/) data frames.

- [Tutorial](docs/tutorial.ipynb)
- [Chatbot-Arena.ipynb](Chatbot-Arena.ipynb) [![Open in Colab][colab_badge]][colab_link] [![Binder][binder_badge]][binder_link]
- [Evalica Demo](https://huggingface.co/spaces/dustalov/evalica)

[colab_badge]: https://colab.research.google.com/assets/colab-badge.svg
[colab_link]: https://colab.research.google.com/github/dustalov/evalica/blob/master/Chatbot-Arena.ipynb
[binder_badge]: https://mybinder.org/badge_logo.svg
[binder_link]: https://mybinder.org/v2/gh/dustalov/evalica/HEAD?labpath=Chatbot-Arena.ipynb

The logo was created using [Recraft](https://www.recraft.ai/).

## Installation

- [pip](https://pip.pypa.io/): `pip install evalica`
- [Anaconda](https://docs.conda.io/en/latest/): `conda install conda-forge::evalica`
- [Cargo](https://doc.rust-lang.org/cargo/): `cargo add evalica`

## Pairwise Comparisons

Imagine that we would like to rank the different meals and have the following dataset of three comparisons produced by food experts.

| **Item X**| **Item Y** | **Winner** |
|:---:|:---:|:---:|
| `pizza` | `burger` | `x` |
| `burger` | `sushi` | `y` |
| `pizza` | `sushi` | `tie` |

Given this hypothetical example, Evalica takes these three columns and computes the outcome of the given pairwise comparison according to the chosen model. Note that the first argument is the column `Item X`, the second argument is the column `Item Y`, and the third argument corresponds to the column `Winner`.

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

As a result, we obtain [Elo scores](https://en.wikipedia.org/wiki/Elo_rating_system) of our items. In this example, `pizza` was the most favoured item, `sushi` was the runner-up, and `burger` was the least preferred item.

| **Item**| **Score** |
|---|---:|
| `pizza` | 1002.00 |
| `sushi` | 1001.99 |
| `burger` | 996.01 |

### Leaderboards

A leaderboard should say which models are clearly apart and which are not. `leaderboard` takes per-item scores in a long table (columns `model`, `item`, and `score`, or `numerator` and `denominator` for ratios such as the word error rate; optional `cluster` and `sample`) and returns every model's score with its confidence interval and its range of plausible ranks (Mogstad et al., 2024). `rank_intervals` does the same for scores you already have, given their standard errors, covariance, or bootstrap draws.

```pycon
>>> import pandas as pd
>>> from evalica import rank_intervals
>>> scores = pd.Series({"model-a": 0.81, "model-b": 0.80, "model-c": 0.62})
>>> board = rank_intervals(scores, stderr=[0.01, 0.01, 0.02], random_state=0)
>>> board.to_frame()[["score", "rank_low", "rank_high", "tied_with_leader"]]
         score  rank_low  rank_high  tied_with_leader
model-a   0.81         1          2              True
model-b   0.80         1          2              True
model-c   0.62         3          3             False
```

Here, `model-a` and `model-b` share the first place, and `model-c` is clearly third. The ranks hold for all models at once with 95% confidence. For pairwise comparisons, pass the logarithms of the Bradley–Terry scores with `cov=bradley_terry_covariance(...)`, or the `distribution` of `bootstrap` with any method as `draws`. Both accept `clusters`, such as the prompt of every comparison.

### Across Benchmarks

`table_pairs` turns a table of models and benchmarks into pairwise comparisons for any method: on every benchmark, the higher score wins. Missing scores give no comparisons, so models run on fewer benchmarks are not penalised. Kendall's tau from SciPy checks whether another weighting changes the order.

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> from evalica import bradley_terry, table_pairs
>>> from scipy.stats import kendalltau
>>> table = pd.DataFrame(
...     {"math": [0.71, 0.64, np.nan], "code": [0.55, 0.61, 0.66], "chat": [0.80, 0.78, 0.69]},
...     index=["model-a", "model-b", "model-c"],
... )
>>> equal = bradley_terry(**table_pairs(table))
>>> equal.scores.round(3)
model-a    1.290
model-c    1.000
model-b    0.775
Name: bradley_terry, dtype: float64
>>> coding = bradley_terry(**table_pairs(table, weights={"math": 1, "code": 3, "chat": 1}))
>>> round(float(kendalltau(equal.scores, coding.scores[equal.scores.index]).statistic), 3)
-0.333
```

### Inter-Rater Reliability

Evalica also supports computing [Krippendorff's alpha](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha), a statistical measure of inter-rater reliability. Unlike pairwise comparisons, alpha accepts a matrix where rows represent raters (observers) and columns represent units (items being rated).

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
>>> from evalica import alpha_bootstrap
>>> bootstrap_result = alpha_bootstrap(data, distance="nominal", n_resamples=1000, random_state=42)
>>> (round(bootstrap_result.low, 3), round(bootstrap_result.high, 3))
(0.572, 0.85)
```

This example demonstrates computing alpha and its [bootstrap confidence intervals](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)) with nominal distance for categorical ratings. Evalica supports multiple distance metrics: `nominal`, `ordinal`, `interval`, `ratio`, or custom distance functions.

For Cohen's and Fleiss' kappa, use [statsmodels](https://www.statsmodels.org/stable/stats.html#interrater-reliability-and-agreement). Its `fleiss_kappa` needs every item rated by every rater, so keep the complete items:

```pycon
>>> from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
>>> counts, _ = aggregate_raters(data.dropna(axis="columns").T)
>>> float(fleiss_kappa(counts))
0.6414565826330533
```

### LLM Judges

`judge_check(judge, humans)` runs the alternative annotator test (Calderon et al., 2025): can the judge replace the human annotators? It needs items labelled by at least two humans. When humans labelled only a random subset of the items, `leaderboard(judge_scores, human=human_scores)` corrects the judge's scores with them (PPI++).

```pycon
>>> from evalica import judge_check
>>> rng = np.random.default_rng(0)
>>> truth = rng.integers(0, 3, 100)
>>> humans = pd.DataFrame(
...     [np.where(rng.random(100) < 0.8, truth, rng.integers(0, 3, 100)) for _ in range(3)],
...     index=["ann-1", "ann-2", "ann-3"],
... )
>>> judge = pd.Series(np.where(rng.random(100) < 0.85, truth, rng.integers(0, 3, 100)))
>>> result = judge_check(judge, humans)
>>> result.passed, result.winning_rate
(True, 1.0)
```

Here, the judge can replace every one of the three annotators, so it passes.

## Command-Line Interface

Evalica also provides a simple command-line interface, allowing the use of these methods in shell scripts and for prototyping.

### Pairwise Ranking

```console
$ evalica -i food.csv pairwise bradley-terry
item,score,rank
Tacos,2.509025136024378,1
Sushi,1.1011561298265815,2
Burger,0.8549063627182466,3
Pasta,0.7403814336665869,4
Pizza,0.5718366915548537,5
```

Refer to the [food.csv](food.csv) file as an input example.

### Krippendorff's Alpha

For Krippendorff's alpha, use a CSV file with ratings in a matrix format (no header):

```console
$ evalica -i codings.csv alpha --distance=nominal
metric,value
alpha,0.743421052631579
observed,7.999999999999999
expected,31.179487179487182
```

## Web Application

Evalica has a built-in [Gradio](https://www.gradio.app/) application that can be launched as `python3 -m evalica.gradio`. Please ensure that the library was installed as `pip install evalica[gradio]`.

## Implemented Methods

| **Method** | **In Python** | **In Rust** |
|---|:---:|:---:|
| Counting | &#x2705; | &#x2705; |
| Average Win Rate | &#x2705; | &#x2705; |
| [Bradley&ndash;Terry] | &#x2705; | &#x2705; |
| [Elo] | &#x2705; | &#x2705; |
| [Eigenvalue] | &#x2705; | &#x2705; |
| [PageRank] | &#x2705; | &#x2705; |
| [Newman] | &#x2705; | &#x2705; |
| [Krippendorff's Alpha] | &#x2705; | &#x2705; |

<!-- Present: &#x2705; / Absent: &#x274C; -->

[Bradley&ndash;Terry]: https://doi.org/10.2307/2334029
[Elo]: https://isbnsearch.org/isbn/9780923891275
[Eigenvalue]: https://doi.org/10.1086/228631
[PageRank]: https://doi.org/10.1016/S0169-7552(98)00110-X
[Newman]: https://jmlr.org/papers/v24/22-1086.html
[Krippendorff's Alpha]: https://en.wikipedia.org/wiki/Krippendorff%27s_alpha

## Contributing

Evalica is a mixed Rust/Python project that uses [PyO3](https://pyo3.rs/), so it requires setting up the [Maturin](https://www.maturin.rs/) build system.

To set up the environment, we recommend using the [uv](https://github.com/astral-sh/uv) package manager, as demonstrated in [our test suite](.github/workflows/test.yml):

```console
$ uv venv
$ uv pip install maturin
$ source .venv/bin/activate
$ maturin develop --uv --extras dev,docs,gradio
```

In case `uv` is not available, you can use the following workaround:

```console
$ python3 -m venv venv
$ source venv/bin/activate
$ pip install maturin
$ maturin develop --extras dev,docs,gradio
```

It is also possible to omit the Rust-accelerated routines via `pip install --no-binary evalica`.

We welcome pull requests on GitHub: <https://github.com/dustalov/evalica>. To contribute, fork the repository, create a separate branch for your changes, and submit a pull request.

## Citation

- Ustalov, D. [Reliable, Reproducible, and Really Fast Leaderboards with Evalica](https://aclanthology.org/2025.coling-demos.6). 2025. Proceedings of the 31st International Conference on Computational Linguistics: System Demonstrations. 46&ndash;53. arXiv: [2412.11314 [cs.CL]](https://arxiv.org/abs/2412.11314).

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

The code for replicating the experiments is available in the [`coling2025`](coling2025/) directory.

## Copyright

Copyright (c) 2024&ndash;2026 [Dmitry Ustalov](https://github.com/dustalov). See [LICENSE](LICENSE) for details.
