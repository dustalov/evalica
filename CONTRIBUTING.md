# Contributing

Evalica is a mixed Rust and Python project built with [PyO3](https://pyo3.rs/) and [Maturin](https://www.maturin.rs/). Read [DESIGN.md](DESIGN.md) for the rules the code follows.

## Setting Up

Install [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs/), then:

```console
$ git clone https://github.com/dustalov/evalica.git
$ cd evalica
$ uv sync --all-extras
$ make test
```

The first `uv sync` compiles the Rust core, which takes a minute or two. After that, `uv run` rebuilds it whenever `src/` changes, so run every Python command through it, such as `uv run pytest -k elo`. If a package of the documentation does not install on your machine, `uv sync --extra dev --extra gradio` is enough for all but `make docs` and `make types`.

Without uv:

```console
$ python3 -m venv venv
$ source venv/bin/activate
$ pip install maturin
$ maturin develop --extras dev,docs,gradio
$ make test RUN=
```

`maturin develop` rebuilds the core, so run it again after a change in `src/`.

## Where Things Are

| Path | What it holds |
|---|---|
| `python/evalica/` | The Python package; `__init__.py` lists the public names |
| `python/evalica/_rankings.py`, `_uncertainty.py`, `_agreement.py`, `_leaderboard.py`, `_judge.py`, `_tables.py` | The public functions, by the question they answer |
| `python/evalica/lint.py` | The checks of the data without running a method |
| `python/evalica/_pairwise.py`, `_alpha.py` | The pure-Python reference of the methods |
| `python/evalica/_errors.py`, `_inputs.py`, `_resampling.py`, `_solver.py` | The errors and warnings, the checks of the input, the draws of the bootstrap, and the choice between the reference and the Rust core |
| `python/evalica/test_*.py` | The tests; `test_contracts.py` compares the implementations |
| `src/` | The Rust core, one file per family of methods; `python.rs` binds it to Python and `wasm.rs` to JavaScript |
| `docs/` | The documentation on [Read the Docs](https://evalica.readthedocs.io/): the guides and the API reference on separate pages in Markdown, and the tutorial and the case studies as notebooks |
| `data/` | Small datasets for the tests and the command line, with the expected outputs in `*-golden.csv` |
| `js/` | The manifest and the README of the npm package, and the test of its types |
| `examples/wasm/` | A web page that runs the WebAssembly build in a browser; see [below](#checking-a-change) how to open it |
| `scripts/` | `stubs.sh` regenerates the type stubs of the Rust extension, `javascript.mjs` tests the npm package, `version.py` checks that all versions match |
| `coling2025/` | The code of the experiments in the COLING 2025 paper |

## Checking a Change

```console
$ make check
```

This runs every check of the CI, which calls the same targets of the `Makefile`; `make help` lists them. While you work, a few are enough:

| Change | Targets |
|---|---|
| Python | `make lint types coverage naive` |
| Rust | `make rust stubs coverage` |
| JavaScript | `make wasm js` |
| Documentation | `make lint js docs` |

`make -k check` goes on past a failure.

The `wasm` and `js` targets need Node.js, the WebAssembly target, `rustup target add wasm32-unknown-unknown`, and `wasm-bindgen-cli`; if it is missing, `make wasm` prints the command that installs the right version. `make npm` builds the npm package into `target/js/node_modules/evalica`. To try it in a browser:

```console
$ make npm
$ cp -r target/js/node_modules/evalica/web examples/wasm/pkg
$ python3 -m http.server --directory examples/wasm
```

The `docs` target runs the case studies, which download their data, and needs [pandoc](https://pandoc.org/). `oldest` and `meta` download their tools.

The workflows name the actions by version, and `.github/workflows/actions.lock` holds the commit of each. After changing an action, run `gh actions-lock`, an [extension](https://github.com/github/gh-actions-lock) of the GitHub CLI, and commit the updated file; Dependabot does it by itself.

## How the Code Fits Together

Every method is written twice: a pure-Python reference that is easy to check against its source, and the Rust core, which Python and JavaScript both call. Follow `newman` as an example:

1. `newman` in `python/evalica/_rankings.py` is the public function. It checks the options and the input, and calls one of the two implementations by `solver`.
2. `newman` in `python/evalica/_pairwise.py` is the reference.
3. `newman` in `src/bradley_terry.rs` is the core. `src/python.rs` exposes it to Python, and `src/method.rs` puts it behind `Method`, which the bootstrap, the covariance and `src/wasm.rs` use.
4. `python/evalica/test_contracts.py` runs every implementation on the same generated input and compares the results and the errors.

`leaderboard` and `judge_check` follow the same steps, with their cores in `src/scores.rs` and `src/judge.rs`. What prepares data for the methods, such as `table_pairs`, is only in Python.

## Changing Evalica

A change of a method touches all of these places:

- A check of the input goes into the Python reference and the Rust core, into the `ERRORS` table of `python/evalica/test_contracts.py`, which runs it against every implementation, and into the `_checks` tests of `src/wasm.rs`.
- A new error needs a variant in `src/error.rs`, a Python class in `python/evalica/_errors.py`, exported by `__init__.py`, its mapping in `src/python.rs` and an entry in `docs/errors.md`.
- A new warning needs a variant in `src/warning.rs` with the same message, a Python class in `python/evalica/_errors.py`, exported by `__init__.py`, and an entry in `docs/errors.md`. The check behind it is a function that returns the warning or nothing: the methods warn with it, and `lint` collects it, in Python and in Rust.
- A new option on a method has the same default in Python, Rust and JavaScript (`src/wasm.rs`).
- After changing a function exposed to Python, regenerate the type stubs with `uv run scripts/stubs.sh`.
- The `data/*-golden.csv` files hold expected outputs. Change one only after checking it against its source, and name the source.

## Releasing

Every platform gets two wheels, and the installers choose the right one: `abi3` for Python 3.10 and newer, and `abi3t`, built with the feature of the same name, for Python 3.15 and newer, regular and free-threaded. The feature is off by default: otherwise, a build with Python 3.15 would give `abi3t` alone, and Python 3.14 and older would get no wheel. The 32-bit platforms have only `abi3`.

1. Set the version in `Cargo.toml`, `pyproject.toml` and `python/evalica/__init__.py`; `cargo check` updates `Cargo.lock`, and `python3 scripts/version.py` checks that they agree. Cargo writes a release candidate as `1.2.0-rc.1`, and Python as `1.2.0rc1`. Before 1.0, a breaking change raises the middle number, as [Cargo expects](https://doc.rust-lang.org/cargo/reference/semver.html).
2. Open a pull request. As it changes the manifests, it also builds the packages for every platform.
3. After merging it, draft a GitHub release with `gh release create v1.2.0 --draft --generate-notes --notes-start-tag v1.1.0`, where the second tag is the last stable version, so that the notes also cover the release candidates. For a candidate, add `--prerelease`. The notes list the pull requests by their labels, as [release.yml](.github/release.yml) says.
4. Read the draft and publish it. The [Deploy](.github/workflows/deploy.yml) workflow then publishes to PyPI, crates.io and npm. The conda-forge package follows in [its own repository](https://github.com/conda-forge/evalica-feedstock).

## Sending a Change

Fork the repository, make your changes on a separate branch, and open a pull request at <https://github.com/dustalov/evalica>. Say what changed and why, and cite the source of every new formula or edge case, as DESIGN.md asks.

You are the author of what you send and responsible for all of it, whatever tools you used. Read and understand it first, and don't list a tool as an author or co-author.

If your change can break working code in Python, Rust or JavaScript, also say what breaks and what to write instead. Such a pull request gets the label `breaking` next to its other labels, and the release notes list it first, under Breaking Changes.
