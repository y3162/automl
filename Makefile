EXAMPLES_VENV ?= .venvs/examples
MLFLOW_VENV ?= .venvs/mlflow
SPEECH_CPU_VENV ?= .venvs/speech-cpu
SPEECH_VENV ?= .venvs/speech-v0
VENV ?= $(EXAMPLES_VENV)
PYTHON ?= python3
VENV_PYTHON = $(VENV)/bin/python
JOBS ?= 4
export CORPUS JOBS

.PHONY: venv venv-examples venv-mlflow venv-speech-cpu setup-data test test-cpu test-gpu clean-mock
venv: venv-examples

venv-examples:
	"$(PYTHON)" -m venv "$(EXAMPLES_VENV)"
	"$(EXAMPLES_VENV)/bin/python" -m pip install -e '.[test]'

venv-mlflow:
	"$(PYTHON)" -m venv "$(MLFLOW_VENV)"
	"$(MLFLOW_VENV)/bin/python" -m pip install -e '.[test,mlflow]'

venv-speech-cpu:
	test -x "$(SPEECH_CPU_VENV)/bin/python" || uv venv --python 3.12 "$(SPEECH_CPU_VENV)"
	uv pip install --python "$(SPEECH_CPU_VENV)/bin/python" --torch-backend cpu -e '.[speech-v0-cpu,test]'

setup-data:
	@set -a; . ./.env && "$(VENV_PYTHON)" scripts/setup_data.py

test: test-cpu

test-cpu test-gpu: export PYTHONDONTWRITEBYTECODE = 1
# Optional NeMo imports check for Numba CUDA. Disable that backend before importing them.
test-cpu: export NUMBA_DISABLE_CUDA = 1
test-cpu:
	"$(EXAMPLES_VENV)/bin/python" tests/pytest_workspace.py pytest
	"$(MLFLOW_VENV)/bin/python" tests/pytest_workspace.py pytest mlflow sqlalchemy
	"$(SPEECH_CPU_VENV)/bin/python" tests/pytest_workspace.py --cpu-torch pytest torchaudio nnAudio nemo.collections.asr.parts.submodules.subsampling nemo.collections.asr.parts.preprocessing.features
	"$(EXAMPLES_VENV)/bin/python" -m pytest tests/automl tests/corpora tests/examples --ignore-glob='tests/automl/test_mlflow*.py'
	"$(MLFLOW_VENV)/bin/python" -m pytest tests/automl/test_mlflow*.py
	"$(SPEECH_CPU_VENV)/bin/python" -m pytest tests/methods -m 'not gpu'

test-gpu:
	"$(SPEECH_VENV)/bin/python" -m pytest tests/methods -m gpu

clean-mock:
	rm -rfv data/mock
