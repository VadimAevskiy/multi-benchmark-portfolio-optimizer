.PHONY: help install run test lint clean

PYTHON ?= python3
VENV   := .venv

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: $(VENV)/bin/activate  ## Create venv and install all dependencies

$(VENV)/bin/activate:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -e ".[dev]"
	@echo "\n  Activate with:  source $(VENV)/bin/activate"

run: install  ## Run the full pipeline (download, optimise, backtest, report)
	$(VENV)/bin/python -m bro

test: install  ## Run unit tests
	$(VENV)/bin/pytest

lint: install  ## Lint and type-check
	$(VENV)/bin/ruff check src/ tests/
	$(VENV)/bin/mypy src/bro/

clean:  ## Remove generated outputs and caches
	rm -rf outputs/ $(VENV)/ *.egg-info build/ dist/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
