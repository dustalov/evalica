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

**Evalica** [&#x025b;&#x02c8;&#x028b;alit&#x0361;sa] (eh-vah-lee-tsah) ranks models from pairwise comparisons or per-item scores, tells which ranks are settled, and measures agreement between annotators. Its core is written in Rust and runs in Python, Rust and JavaScript.

## Installation

- Python: `pip install evalica` or `conda install conda-forge::evalica`
- Rust: `cargo add evalica`
- JavaScript: `npm install evalica` (see [Rust and JavaScript](https://evalica.readthedocs.io/en/latest/languages.html))

## Example

```pycon
>>> from evalica import bradley_terry, Winner
>>> result = bradley_terry(
...     ["pizza", "burger", "pizza", "sushi"],
...     ["burger", "sushi", "sushi", "burger"],
...     [Winner.X, Winner.Y, Winner.Draw, Winner.Y],
... )
>>> result.scores.round(3)
pizza     2.096
sushi     0.855
burger    0.558
Name: bradley_terry, dtype: float64

```

Evalica also computes Elo, eigenvector, PageRank and other ratings; leaderboards with confidence and rank intervals; Krippendorff's alpha; and checks of LLM judges against human annotators. The [documentation](https://evalica.readthedocs.io/) has a [tutorial](https://evalica.readthedocs.io/en/latest/tutorial.html), case studies on Chatbot Arena, SWE-bench, AlpacaEval, MT-Bench and the Open LLM Leaderboard, and the [command-line interface](https://evalica.readthedocs.io/en/latest/cli.html). Try it in the [web demo](https://huggingface.co/spaces/dustalov/evalica).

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

The code for replicating the experiments is in the [`coling2025`](https://github.com/dustalov/evalica/tree/master/coling2025) directory.

## Copyright

Copyright (c) 2024&ndash;2026 [Dmitry Ustalov](https://github.com/dustalov). See [LICENSE](https://github.com/dustalov/evalica/blob/master/LICENSE) for details. Contributions are welcome; see [CONTRIBUTING.md](https://github.com/dustalov/evalica/blob/master/CONTRIBUTING.md). The logo was created using [Recraft](https://www.recraft.ai/).
