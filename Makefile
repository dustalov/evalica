# The checks of the continuous integration, which calls the same targets: make check
# Python tools run through uv, which rebuilds the Rust extension after a change; CI sets RUN to nothing.
RUN ?= uv run
MSRV := $(shell sed -n 's/^rust-version = "\(.*\)"$$/\1/p' Cargo.toml)
WASM_BINDGEN := $(shell sed -n '/^name = "wasm-bindgen"$$/{n;s/^version = "\(.*\)"$$/\1/p;}' Cargo.lock)

.PHONY: check rust msrv wasm lint stubs types test coverage naive cli docs meta

check: rust msrv wasm lint stubs types coverage naive cli docs meta

rust:
	cargo fmt --check
	cargo clippy --locked --all-targets --all-features -- -D warnings
	cargo test --locked
	cargo doc --locked --no-deps

msrv:
	rustup toolchain install $(MSRV) --profile minimal
	cargo +$(MSRV) check --locked --all-features

wasm:
	@command -v wasm-bindgen-test-runner >/dev/null || \
		{ echo "wasm-bindgen-test-runner is missing: cargo install wasm-bindgen-cli --version $(WASM_BINDGEN)" >&2; exit 1; }
	cargo check --locked --target wasm32-unknown-unknown --features wasm
	CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
		cargo test --locked --target wasm32-unknown-unknown --features wasm

lint:
	$(RUN) ruff check
	$(RUN) ruff format --check
	$(RUN) nbqa mypy docs/*.ipynb docs/case-studies/*.ipynb
	for page in README.md docs/*.md; do $(RUN) python3 -m doctest "$$page" || exit 1; done

stubs:
	$(RUN) scripts/stubs.sh
	git diff --exit-code python/evalica/_brzo.pyi

types:
	$(RUN) mypy .
	$(RUN) ty check
	$(RUN) python3 -m mypy.stubtest evalica._brzo

test:
	$(RUN) pytest

coverage:
	$(RUN) pytest --cov

naive:
	EVALICA_NIJE_BRZO=1 $(RUN) pytest

cli:
	$(RUN) python3 -m evalica.gradio --version
	$(RUN) python3 -m evalica --input=data/food.csv pairwise counting >/dev/null
	$(RUN) python3 -m evalica --input=data/codings.csv alpha >/dev/null
	$(RUN) evalica --input=data/food.csv pairwise counting >/dev/null
	$(RUN) evalica --input=data/codings.csv alpha --distance=ordinal >/dev/null

docs:
	$(RUN) sphinx-build -W --keep-going -q -b html docs "$$(mktemp -d)"

meta:
	uvx cffconvert --validate
	python3 scripts/version.py
	uvx zizmor@1.33.1 --offline .github/workflows/
