# Agents

Read [DESIGN.md](DESIGN.md) first: it sets the rules. This file lists only what the code does not make obvious.

## Building and testing

- After changing `src/`, rebuild the extension with `uv sync --all-extras --reinstall-package evalica`; otherwise Python tests run the old binary.
- Run `pytest` twice: as is, and with `EVALICA_NIJE_BRZO=1` for the pure-Python reference. Both must pass.
- Every check in `.github/workflows/test.yml` must pass, not only the linters and tests you know. `scripts/check.sh` runs the ones that need no network. The ones most often forgotten: `cargo check --target wasm32-unknown-unknown --features wasm`, `python3 -m mypy.stubtest evalica._brzo`, `ty check`, `sphinx-build -W`, and 100% coverage under `pytest --cov`.
- After changing a PyO3 function, regenerate `python/evalica/_brzo.pyi` with `uv run scripts/stubs.sh`; don't edit it by hand. Its arrays are `Any`, as rust-numpy gives no type hints; don't add Python types to the Rust code.

## Checks and errors

- A check lives in both the Python reference (`python/evalica/`) and the Rust core (`src/checks.rs` or the method's file); the WebAssembly functions in `src/wasm.rs` rely on the core. Add every new check to the `ERRORS` table in `python/evalica/test_contracts.py`, which runs it against every solver, and to `test_checks` in `src/wasm.rs`.
- A new error needs a variant and `name()` in `src/error.rs`, a Python class in `python/evalica/__init__.py` (and `__all__`), its mapping in `src/python.rs`, and an entry in `docs/errors.md`.
- A new option on a method must reach `src/wasm.rs` with the same default.

## Numerics

- The property tests generate weights near 1e308. An algebraically equal rewrite can overflow where the original does not, so keep the reference's order of operations in Rust.
- Tests fail on any `RuntimeWarning`; fix the cause, never silence it.
- The `data/*-golden.csv` files are expected outputs. When a test against them fails, the code is wrong until shown otherwise. Change an expected value only after checking it against its source, and say which source in the change.

## Documentation

- The case studies are notebooks in `docs/case-studies/`; Read the Docs runs them on every build, so the build needs the network. They download public data at a pinned revision, keep only the needed columns, and store nothing in git. Every number in their prose is printed by a cell above it; check the prose after a rerun.
- Code shown in several languages goes in a sphinx-design `tab-set` with the sync keys `python`, `rust` and `javascript`, on the same data with the same output.
- Rust examples are doctests in `src/lib.rs`. Check JavaScript examples with Node against a `wasm-bindgen --target nodejs` build. Check `pycon` blocks in Markdown with `python -m doctest docs/<page>.md`, with a blank line before the closing fence.
- If a sandbox forbids the Jupyter kernel to open ports, run the notebooks in-process with IPython instead of skipping them.
