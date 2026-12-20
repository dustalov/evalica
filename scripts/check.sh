#!/bin/sh
# Run the checks of .github/workflows/test.yml that need no network: scripts/check.sh
set -eu

cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked
cargo check --locked --target wasm32-unknown-unknown --features wasm

uv sync --all-extras --reinstall-package evalica

uv run ruff check
uv run ruff format --check
uv run mypy .
uv run ty check
uv run python -m mypy.stubtest evalica._brzo
uv run nbqa mypy docs/*.ipynb docs/case-studies/*.ipynb

uv run pytest --cov
EVALICA_NIJE_BRZO=1 uv run pytest

for page in README.md docs/*.md; do
    uv run python -m doctest "$page"
done

uv run sphinx-build -W --keep-going -q -b html -D nbsphinx_execute=never docs "$(mktemp -d "${TMPDIR:-/tmp}/evalica-docs.XXXXXX")"
