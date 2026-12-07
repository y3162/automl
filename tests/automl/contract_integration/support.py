from contextlib import contextmanager
from pathlib import Path

import pytest

from automl.experiment import Error


def process_is_live(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state not in {"Z", "X"}


def component(name, role, class_name="Component", **settings):
    return {
        "name": name,
        "role": role,
        "class_name": f"fixture_components.{class_name}",
        "settings": {"label": name, **settings},
    }


def evaluator(name, **settings):
    return component(name, "evaluator", "Evaluator", **settings)


def training(trainer_settings=None, *others):
    return [
        component("trainer", "trainer", "Trainer", **(trainer_settings or {})),
        *others,
        component("model", "model"),
        component("data", "data"),
    ]


def inputs(kind, **values):
    return {
        "input_kind": kind,
        "input_checkpoint_id": None,
        "input_version_id": None,
        "input_measurement_evaluation_id": None,
        "input_measurement_version_id": None,
        "input_measurement_sample_id": None,
        "input_blob_evaluation_id": None,
        "input_blob_name": None,
        **values,
    }


@contextmanager
def rejected(code):
    with pytest.raises(Error) as raised:
        yield
    assert raised.value.code == code
    assert isinstance(raised.value.detail, str) and raised.value.detail
