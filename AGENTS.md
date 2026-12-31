# Agents

Read [DESIGN.md](DESIGN.md) first: it sets the rules. This file lists only what the code does not make obvious.

## Building and testing

- Run Python commands through `uv run`: it rebuilds the extension after a change in `src/`. A bare `pytest` runs the old binary.
- In a sandbox, give `cd` literal paths, not variables or globs, and run other Python tools with `uv run --with <tool> <tool>`, as `uvx` writes outside the project.
- `make check` runs every check of the CI, and the workflows call the same targets; every target must pass, not only the linters and tests you know. Run one with `make <target>`, all past a failure with `make -k`. The targets most often forgotten: `wasm`, `stubs`, `types`, `naive` (the pure-Python reference under `EVALICA_NIJE_BRZO=1`) and `coverage` (100%). `docs` and `meta` need the network.
- After changing a PyO3 function, regenerate `python/evalica/_brzo.pyi` with `uv run scripts/stubs.sh`; don't edit it by hand. Its arrays are `Incomplete`, as rust-numpy gives no type hints; don't add Python types to the Rust code.

## Checks and errors

- A check lives in both the Python reference (`python/evalica/`) and the Rust core (`src/checks.rs` or the method's file); the WebAssembly functions in `src/wasm.rs` rely on the core. Add every new check to the `ERRORS` table in `python/evalica/test_contracts.py`, which runs it against every solver, and to the `_checks` tests of `src/wasm.rs`.
- A new error needs a variant and `name()` in `src/error.rs`, a Python class in `python/evalica/_errors.py`, exported by `__init__.py` (and `__all__`), its mapping in `src/python.rs`, and an entry in `docs/errors.md`.
- A new warning needs a variant and `name()` in `src/warning.rs` with the message of Python, a class in `python/evalica/_errors.py`, exported by `__init__.py` (and `__all__`), a case in `PROBLEMS` of `test_contracts.py`, and an entry in `docs/errors.md`. Give it with `warn()` of `_inputs.py`, which points at the caller's line.
- A check behind a warning is a pure function that returns the warning or None. The methods warn with it and `lint` collects it, so a new check goes into `lint.py` and `src/lint.rs` too; `test_lint.py` compares both with what the methods do. What only a fit shows stays out of `lint`.
- A new option on a method must reach `src/wasm.rs` with the same default, both where the options are read and in the TypeScript interfaces above them.
- An array parameter in `src/wasm.rs` is a `&Numbers`, read with the name that its errors show. A `&[f64]` or a `Float64Array` would turn `null` into 0 without an error.

## Numerics

- The property tests generate weights near 1e308. An algebraically equal rewrite can overflow where the original does not, so keep the reference's order of operations in Rust.
- Tests fail on any `RuntimeWarning`; fix the cause, never silence it.
- The `data/*-golden.csv` files are expected outputs. When a test against them fails, the code is wrong until shown otherwise. Change an expected value only after checking it against its source, and say which source in the change.

## Documentation

- Every area has a reference page, named after its functions, such as `docs/lint.md`, with only the generated descriptions and a link to the examples. The examples and explanations are on a page of their own, such as `docs/check-data.md`, with a link back. A new public name goes into the reference.
- The case studies are notebooks in `docs/case-studies/`; Read the Docs runs them on every build, so the build needs the network. They download public data at a pinned revision, keep only the needed columns, and store nothing in git. Every number in their prose is printed by a cell above it; check the prose after a rerun.
- Code shown in several languages goes in a sphinx-design `tab-set` with the sync keys `python`, `rust` and `javascript`, on the same data with the same output.
- Rust examples are doctests in `src/lib.rs`; change those in `docs/` with them. `make js` runs the JavaScript examples, each of which ends with what it prints as comments. Check `pycon` blocks in Markdown with `python -m doctest docs/<page>.md`, with a blank line before the closing fence.
- In a notebook, don't format the text of a link as code: nbsphinx converts the notebooks to reStructuredText, which has no such links, and shows the markup instead.
- If a sandbox forbids the Jupyter kernel to open ports, run the notebooks in-process with IPython instead of skipping them.

## Commits, issues and pull requests

- Never credit yourself or your tool: no `Co-authored-by` or similar trailers in commits, and no "generated with" lines in commits, code, issues or pull requests. Only a human can be held responsible for a contribution, so the human who sends it is its only author.
- Follow `.github/pull_request_template.md` for the description, and the forms in `.github/ISSUE_TEMPLATE/` for issues, also when you use `gh`: keep it very short, with a runnable example and only the necessary details.
- Label every pull request when you open it, as the release notes are sorted by label: `bug`, `enhancement` or `documentation`, if one of them fits. Add `breaking` when it can break working code, and `python`, `rust` or `github_actions` for what it changes.
