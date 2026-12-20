# Contributing

Evalica is a mixed Rust and Python project built with [PyO3](https://pyo3.rs/) and [Maturin](https://www.maturin.rs/). Read [DESIGN.md](DESIGN.md) for the rules the code follows and [AGENTS.md](AGENTS.md) for what every change must update; both apply to people and coding agents alike.

## Setting Up

Install [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs/), then:

```console
$ uv sync --all-extras
$ uv run pytest
```

Without uv:

```console
$ python3 -m venv venv
$ source venv/bin/activate
$ pip install maturin
$ maturin develop --extras dev,docs,gradio
```

After changing anything in `src/`, rebuild the extension with `uv sync --all-extras --reinstall-package evalica`.

## Where Things Are

| Path | What it holds |
|---|---|
| `python/evalica/` | The Python package: the public API in `__init__.py`, the pure-Python reference of the methods in `_*.py`, and the tests in `test_*.py` |
| `src/` | The Rust core, one file per family of methods; `python.rs` binds it to Python and `wasm.rs` to JavaScript |
| `docs/` | The documentation on [Read the Docs](https://evalica.readthedocs.io/): reference pages in Markdown, the tutorial and the case studies as notebooks |
| `data/` | Small datasets for the tests and the command line, with the expected outputs in `*-golden.csv` |
| `js/` | The manifest and the README of the npm package |
| `examples/wasm/` | A web page that runs the WebAssembly build in a browser |
| `scripts/` | `check.sh` runs the checks, `stubs.sh` regenerates the type stubs of the Rust extension, `version.py` checks that all versions match |
| `coling2025/` | The code of the experiments in the COLING 2025 paper |

## Checking a Change

```console
$ scripts/check.sh
```

This runs the checks of the CI that need no network: formatting, Clippy, the Rust tests, the WebAssembly build, the Python linters, both Python implementations, the doctests and the documentation. It needs the WebAssembly target: `rustup target add wasm32-unknown-unknown`. The tests run twice, with the Rust extension and with `EVALICA_NIJE_BRZO=1` for the pure-Python reference; both must pass.

The case studies download data, so the script builds the documentation without running them. To run one:

```console
$ uv run jupyter nbconvert --to notebook --execute --output-dir /tmp docs/case-studies/arena.ipynb
```

## Sending a Change

Fork the repository, make your changes on a separate branch, and open a pull request at <https://github.com/dustalov/evalica>. Say what changed and why, and cite the source of every new formula or edge case, as DESIGN.md asks.
