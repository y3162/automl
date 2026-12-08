EXAMPLES_VENV ?= .venvs/examples
MLFLOW_VENV ?= .venvs/mlflow
VENV ?= $(EXAMPLES_VENV)
PYTHON ?= python3
VENV_PYTHON = $(VENV)/bin/python
JOBS ?= 4
export CORPUS JOBS

.PHONY: venv venv-examples venv-mlflow setup-data test test-cpu clean-mock
venv: venv-examples

venv-examples:
	"$(PYTHON)" -m venv "$(EXAMPLES_VENV)"
	"$(EXAMPLES_VENV)/bin/python" -m pip install -e '.[test]'

venv-mlflow:
	"$(PYTHON)" -m venv "$(MLFLOW_VENV)"
	"$(MLFLOW_VENV)/bin/python" -m pip install -e '.[test,mlflow]'

setup-data:
	@set -a; . ./.env && "$(VENV_PYTHON)" scripts/setup_data.py

test: test-cpu

test-cpu: export PYTHONDONTWRITEBYTECODE = 1
test-cpu:
	"$(EXAMPLES_VENV)/bin/python" tests/pytest_workspace.py pytest
	"$(MLFLOW_VENV)/bin/python" tests/pytest_workspace.py pytest mlflow sqlalchemy
	"$(EXAMPLES_VENV)/bin/python" -m pytest tests/automl tests/corpora tests/examples --ignore-glob='tests/automl/test_mlflow*.py'
	"$(MLFLOW_VENV)/bin/python" -m pytest tests/automl/test_mlflow*.py

clean-mock:
	rm -rfv data/mock
