# The checks of the continuous integration, which calls the same targets: make check
# Python tools run through uv, which rebuilds the Rust extension after a change; CI sets RUN to nothing.
RUN ?= uv run
PYTEST := pytest -n logical --dist worksteal
MSRV := $(shell sed -n 's/^rust-version = "\(.*\)"$$/\1/p' Cargo.toml)
OLDEST_PYTHON := $(shell sed -n 's/^requires-python = ">=\([0-9.]*\).*$$/\1/p' pyproject.toml)
NPM_PACKAGE := target/js/node_modules/evalica
WASM_BINDGEN := $(shell sed -n '/^name = "wasm-bindgen"$$/{n;s/^version = "\(.*\)"$$/\1/p;}' Cargo.lock)

.PHONY: check help rust msrv wasm npm js lint stubs types test coverage naive oldest cli docs meta

check: rust msrv wasm js lint stubs types coverage naive oldest cli docs meta ## Run every check of the CI

help: ## List the targets
	@sed -n 's/^\([a-z]*\):.*## \(.*\)/\1: \2/p' Makefile

rust: ## Check the format of the Rust core, lint, test and document it
	cargo fmt --check
	cargo clippy --locked --all-targets --all-features -- -D warnings
	cargo test --locked
	cargo doc --locked --no-deps

msrv: ## Build the core with the oldest supported Rust
	rustup toolchain install $(MSRV) --profile minimal
	cargo +$(MSRV) check --locked --all-features

wasm: ## Test the WebAssembly functions
	@command -v wasm-bindgen-test-runner >/dev/null || \
		{ echo "wasm-bindgen-test-runner is missing: cargo install wasm-bindgen-cli --version $(WASM_BINDGEN)" >&2; exit 1; }
	cargo check --locked --target wasm32-unknown-unknown --features wasm
	CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
		cargo test --locked --target wasm32-unknown-unknown --features wasm

npm: ## Build the npm package as it is published
	rm -rf target/js
	cargo build --locked --release --target wasm32-unknown-unknown --features wasm
	wasm-bindgen target/wasm32-unknown-unknown/release/evalica.wasm --target nodejs --out-dir $(NPM_PACKAGE)/node \
		--remove-name-section --remove-producers-section
	wasm-bindgen target/wasm32-unknown-unknown/release/evalica.wasm --target web --out-dir $(NPM_PACKAGE)/web \
		--remove-name-section --remove-producers-section
	echo '{"type": "commonjs"}' > $(NPM_PACKAGE)/node/package.json
	echo '{"type": "module"}' > $(NPM_PACKAGE)/web/package.json
	cp js/package.json js/README.md LICENSE $(NPM_PACKAGE)

js: npm ## Test the npm package: the examples of the documentation, the web build and the types
	node scripts/javascript.mjs target/js
	cp js/types.ts target/js
	npx --yes --package typescript@5.9.3 tsc --noEmit --strict --module nodenext --target es2022 target/js/types.ts

lint: ## Lint the Python code and run the Python examples of the documentation
	$(RUN) ruff check
	$(RUN) ruff format --check
	$(RUN) nbqa mypy docs/*.ipynb docs/case-studies/*.ipynb
	ls README.md docs/*.md | xargs -n 1 -P 4 $(RUN) python3 -m doctest

stubs: ## Check that the type stubs of the Rust extension are up to date
	$(RUN) scripts/stubs.sh
	git diff --exit-code python/evalica/_brzo.pyi

types: ## Check the types
	$(RUN) mypy .
	$(RUN) ty check --python-version $$($(RUN) python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
	$(RUN) python3 -m mypy.stubtest evalica._brzo

test: ## Run the Python tests
	$(RUN) $(PYTEST)

coverage: ## Run the Python tests, which must cover every line
	$(RUN) $(PYTEST) --cov

naive: ## Run the Python tests without the Rust core
	EVALICA_NIJE_BRZO=1 $(RUN) $(PYTEST)

oldest: ## Run the Python tests with the oldest supported Python and dependencies
	$(RUN) true
	uv venv --quiet --allow-existing --python $(OLDEST_PYTHON) target/oldest
	uv pip compile --quiet --python-version $(OLDEST_PYTHON) --resolution lowest-direct --output-file target/oldest.txt pyproject.toml
	uv pip install --quiet --python target/oldest --requirements pyproject.toml --extra dev --constraints target/oldest.txt
	PYTHONPATH=python target/oldest/bin/$(PYTEST)

cli: ## Run the command line and the web app
	$(RUN) python3 -m evalica.gradio --version
	$(RUN) python3 -m evalica --input=data/food.csv pairwise counting >/dev/null
	$(RUN) python3 -m evalica --input=data/codings.csv alpha >/dev/null
	$(RUN) evalica --input=data/food.csv pairwise counting >/dev/null
	$(RUN) evalica --input=data/codings.csv alpha --distance=ordinal >/dev/null

docs: ## Build the documentation, which runs the case studies
	$(RUN) sphinx-build -j auto -W --keep-going -q -b html docs "$$(mktemp -d)"

meta: ## Check the versions, the citation and the workflows
	uvx cffconvert --validate
	python3 scripts/version.py
	uvx zizmor@1.33.1 --offline .github/workflows/
