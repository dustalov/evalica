# Contributing

Evalica is a mixed Rust and Python project built with [PyO3](https://pyo3.rs/) and [Maturin](https://www.maturin.rs/). Read [DESIGN.md](DESIGN.md) for the rules the code follows.

## Setting Up

Install [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs/), then:

```console
$ uv sync --all-extras
$ uv run pytest
```

`uv run` rebuilds the Rust extension whenever `src/` changes, so run every command through it.

Without uv:

```console
$ python3 -m venv venv
$ source venv/bin/activate
$ pip install maturin
$ maturin develop --extras dev,docs,gradio
```

## Where Things Are

| Path | What it holds |
|---|---|
| `python/evalica/` | The Python package: the public API in `__init__.py`, the pure-Python reference of the methods in `_*.py`, and the tests in `test_*.py` |
| `src/` | The Rust core, one file per family of methods; `python.rs` binds it to Python and `wasm.rs` to JavaScript |
| `docs/` | The documentation on [Read the Docs](https://evalica.readthedocs.io/): reference pages in Markdown, the tutorial and the case studies as notebooks |
| `data/` | Small datasets for the tests and the command line, with the expected outputs in `*-golden.csv` |
| `js/` | The manifest and the README of the npm package |
| `examples/wasm/` | A web page that runs the WebAssembly build in a browser |
| `scripts/` | `stubs.sh` regenerates the type stubs of the Rust extension, `version.py` checks that all versions match |
| `coling2025/` | The code of the experiments in the COLING 2025 paper |

## Checking a Change

```console
$ make check
```

This runs every check of the CI, which calls the same targets of the `Makefile`: formatting, Clippy and the Rust tests, the oldest supported Rust, the WebAssembly build and its tests, the linters and type checkers, the tests of both implementations, the command line, the documentation and the metadata. To run some of them, name them: `make rust coverage`; `make -k check` goes on past a failure. The Python tools run through `uv run`.

The `wasm` target needs the WebAssembly target, `rustup target add wasm32-unknown-unknown`, and the test runner of `wasm-bindgen-cli`; if the runner is missing, the target prints the command that installs the right version.

The `docs` target runs the case studies, which download their data, and `meta` downloads its tools; both need the network.

## Changing Evalica

Every method has a pure-Python reference in `python/evalica/` and a Rust core in `src/`, which Python and JavaScript both call. A change touches all of them:

- A check of the input goes into the Python reference and the Rust core, into the `ERRORS` table of `python/evalica/test_contracts.py`, which runs it against every implementation, and into `test_checks` in `src/wasm.rs`.
- A new error needs a variant in `src/error.rs`, a Python class in `python/evalica/__init__.py`, its mapping in `src/python.rs` and an entry in `docs/errors.md`.
- A new option on a method has the same default in Python, Rust and JavaScript (`src/wasm.rs`).
- After changing a function exposed to Python, regenerate the type stubs with `uv run scripts/stubs.sh`.
- The `data/*-golden.csv` files hold expected outputs. Change one only after checking it against its source, and name the source.

## Sending a Change

Fork the repository, make your changes on a separate branch, and open a pull request at <https://github.com/dustalov/evalica>. Say what changed and why, and cite the source of every new formula or edge case, as DESIGN.md asks.
