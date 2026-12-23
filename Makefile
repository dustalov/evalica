# The checks of the continuous integration, which calls the same targets: make check
# Python tools run through uv, which rebuilds the Rust extension after a change; CI sets RUN to nothing.
RUN ?= uv run
PYTEST := pytest -n logical --dist worksteal
MSRV := $(shell sed -n 's/^rust-version = "\(.*\)"$$/\1/p' Cargo.toml)
WASM_BINDGEN := $(shell sed -n '/^name = "wasm-bindgen"$$/{n;s/^version = "\(.*\)"$$/\1/p;}' Cargo.lock)

.PHONY: check rust msrv wasm js lint stubs types test coverage naive cli docs meta

check: rust msrv wasm js lint stubs types coverage naive cli docs meta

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

js:
	cargo build --locked --release --target wasm32-unknown-unknown --features wasm
	wasm-bindgen target/wasm32-unknown-unknown/release/evalica.wasm --target nodejs --out-dir target/js/node_modules/evalica/node
	cp js/package.json target/js/node_modules/evalica
	node scripts/javascript.mjs target/js

lint:
	$(RUN) ruff check
	$(RUN) ruff format --check
	$(RUN) nbqa mypy docs/*.ipynb docs/case-studies/*.ipynb
	ls README.md docs/*.md | xargs -n 1 -P 4 $(RUN) python3 -m doctest

stubs:
	$(RUN) scripts/stubs.sh
	git diff --exit-code python/evalica/_brzo.pyi

types:
	$(RUN) mypy .
	$(RUN) ty check
	$(RUN) python3 -m mypy.stubtest evalica._brzo

test:
	$(RUN) $(PYTEST)

coverage:
	$(RUN) $(PYTEST) --cov

naive:
	EVALICA_NIJE_BRZO=1 $(RUN) $(PYTEST)

cli:
	$(RUN) python3 -m evalica.gradio --version
	$(RUN) python3 -m evalica --input=data/food.csv pairwise counting >/dev/null
	$(RUN) python3 -m evalica --input=data/codings.csv alpha >/dev/null
	$(RUN) evalica --input=data/food.csv pairwise counting >/dev/null
	$(RUN) evalica --input=data/codings.csv alpha --distance=ordinal >/dev/null

docs:
	$(RUN) sphinx-build -j auto -W --keep-going -q -b html docs "$$(mktemp -d)"

meta:
	uvx cffconvert --validate
	python3 scripts/version.py
	uvx zizmor@1.33.1 --offline .github/workflows/
