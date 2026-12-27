UV := uv
# Every `uv run` otherwise re-resolves and re-syncs, which fights the mutually
# exclusive PyTorch extras: a bare `uv run` picks its own flavor and undoes
# whichever one is installed.
export UV_NO_SYNC := 1

#: Everything whose Python this repository owns. Not `.`: see `lint`.
OWNED := src tests notebooks

#: The environment of `check-ci`, one for every checkout of this repository.
CHECK_ENV ?= $(HOME)/.cache/npcc/check-env

.PHONY: help lint check check-ci test test-cuda test-cov test-notebooks hooks

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | sort \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

lint: ## Lint, check formatting, and check prose
	$(UV) run ruff check $(OWNED)
	$(UV) run ruff format --check $(OWNED)
	$(UV) run numpydoc lint $$(git ls-files 'src/npcc/*.py' 'src/npcc/**/*.py')
# Tracked files, for two reasons: a shell glob would also read whatever
# untracked notes are in the working tree, so a local run could fail where CI
# passes; and `.claude/` holds agent definitions rather than project prose.
	git ls-files -z ':!:.claude/*' | xargs -0 $(UV) run codespell --
# The writing rules codespell cannot express. Without tests/conftest.py, which
# imports torch and npcc, and holds nothing they use.
	$(UV) run pytest -q --noconftest tests/test_prose.py

check: lint ## `lint` plus the type check
	$(UV) run ty check

# CI's lint job is this target, run on the branch merged into its base. The
# tools come from uv.lock, and ruff and `ty` are told which Python to check for,
# whichever one runs them. It has an environment of its own because a checkout's
# may hold a CUDA build or, in a new worktree, not exist. npcc stays out of it:
# the checks read `src`, and an editable install would tie it to one checkout.
# `--locked` stops at a uv.lock that no longer matches pyproject.toml, where uv
# would otherwise resolve newer versions and go on.
check-ci: export UV_PROJECT_ENVIRONMENT := $(CHECK_ENV)
check-ci: ## CI's lint job: `check`, in an environment of its own
	$(UV) sync --locked --no-install-project \
	  --extra cpu --extra experiments --extra backends
	$(MAKE) --no-print-directory check

test: ## Run the test suite in parallel
	$(UV) run pytest tests/ -v -n auto

test-cuda: ## Run the CUDA-only tests; needs a device
	$(UV) run pytest tests/ -v -m cuda

test-cov: ## Run the test suite with a coverage report
	$(UV) run pytest tests/ --cov=src/npcc --cov-report=term-missing -v -n auto

test-notebooks: ## Execute the notebooks; needs TABPFN_TOKEN
	$(UV) run pytest --nbmake notebooks/ -v

hooks: ## Install the pre-commit hooks
	$(UV) run pre-commit install
