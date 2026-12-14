.PHONY: notebook lint check test extract artifacts export serve-export clean paper

RESULTS   := $(wildcard results/*.json results/*/*.json)
TEMPLATES := $(wildcard templates/*.tex)
LIB       := $(wildcard lib/*.py)
NOTEBOOKS := $(filter-out notebook/__init__.py,$(wildcard notebook/*.py))

notebook:
	uv run marimo edit --watch ./notebook

lint:
	uv run ruff check .
	uv run mypy lib scripts tests

check:
	uv run marimo check $(NOTEBOOKS)

test:
	uv run pytest tests/

# Rebuild results/ from the raw reports of the two experiment repositories, which must be
# checked out next to this one (see README).
extract:
	uv run python -m scripts.extract --experiments ..

artifacts: artifacts/.stamp

artifacts/.stamp: Makefile $(LIB) $(RESULTS) $(TEMPLATES)
	uv run python -m notebook.overview --artifacts
	touch $@

# The notebooks as a static site (no code, no controls) and the per-query notebook as
# WebAssembly, whose controls need Python in the browser.
export: dist/.stamp

dist/.stamp: Makefile site/index.html $(NOTEBOOKS) $(LIB) $(RESULTS) $(TEMPLATES)
	rm -rf dist
	mkdir -p dist/overview dist/ablation
	cp site/index.html dist/
	STATIC_EXPORT=1 uv run marimo export html notebook/overview.py -o dist/overview/index.html --no-include-code
	STATIC_EXPORT=1 uv run marimo export html notebook/ablation.py -o dist/ablation/index.html --no-include-code
	touch $@

serve-export: export
	cd dist && python3 -m http.server 8080

clean:
	rm -rf artifacts dist

# Copy the tables and the figure into the paper, which \inputs them from generated/.
PAPER ?= ../paper/shape-federated-queries-paper
paper: artifacts
	mkdir -p $(PAPER)/generated
	cp artifacts/table_outcomes.tex artifacts/table_significance.tex artifacts/table_construction.tex artifacts/table_controlled.tex artifacts/ratios.pdf $(PAPER)/generated/
