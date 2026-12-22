#!/bin/sh
# Regenerate the type stubs of the Rust extension from the PyO3 introspection data: uv run scripts/stubs.sh
set -eu

STUBS=python/evalica/_brzo.pyi
OUT=$(mktemp -d "${TMPDIR:-/tmp}/evalica-stubs.XXXXXX")
trap 'rm -r "$OUT"' EXIT

uvx maturin@1.16.0 generate-stubs --quiet --features stubs --out "$OUT"
cp "$OUT/evalica/_brzo.pyi" "$STUBS"

# The generated stubs are unformatted; the second pass of the formatter explodes the lines that got trailing commas.
ruff format --quiet "$STUBS"
ruff check --quiet --fix --extend-select COM812 "$STUBS"
ruff format --quiet "$STUBS"
