# Contributing

Evalica is a mixed Rust and Python project built with [PyO3](https://pyo3.rs/) and [Maturin](https://www.maturin.rs/). Read [DESIGN.md](DESIGN.md) for the rules the code follows and [AGENTS.md](AGENTS.md) for the checks every change must pass.

Set up the environment with [uv](https://docs.astral.sh/uv/):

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

Set `EVALICA_NIJE_BRZO=1` to run the pure-Python reference implementation instead of the Rust extension; the tests must pass both ways.

Fork the repository, make your changes on a separate branch, and open a pull request at <https://github.com/dustalov/evalica>.
