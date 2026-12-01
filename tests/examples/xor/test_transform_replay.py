"""CPU acceptance tests for actual use, recorded Transform choices and continuation."""

import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest
import yaml

from automl.experiment import Experiment, ExperimentError, replay
from automl.experiment.state import decode_states
from examples.xor.components.data import InlineDataset


def _spec(implementation, **settings):
    return {"implementation": implementation, "settings": settings}


def _checkpoints(experiment, run):
    return [a for a in experiment.history(run)["artifacts"] if a["kind"] == "checkpoint"]


def _states(experiment, checkpoint):
    with experiment.store.transaction() as db:
        return decode_states(experiment.store.artifacts.read(db, checkpoint["id"], "states"))


def test_resume_restores_transform_choices_and_final_model(worker_workspace):
    root, source = worker_workspace
    config = {"plan": ["train"], "components": {
        "dataset": _spec("examples.xor.components.data.InlineDataset", splits={"train": [[1, 1, 0], [1, -1, 1]]}),
        "model": _spec("examples.xor.components.model.ProductLogistic"),
        "trainer": _spec("examples.xor.components.learning.FullBatch", rounds=3, save_every=1, rate=0.01),
        "transform": _spec("worker_cases.DrawScale", seed=17),
    }}
    (source / "draw.yaml").write_text(yaml.safe_dump(config))
    experiment = Experiment(root, source=source)
    branch = experiment.branch()
    run = experiment.start(branch, "draw.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "succeeded", status["stage_reasons"]
    initial, _, final = _checkpoints(experiment, run)
    assert _states(experiment, initial)["training"]["transform_states"]["transform"]["bit_generator"] == "PCG64"
    resumed = experiment.resume(branch, checkpoint=initial["id"], new_branch=True)["run_id"]
    resumed_status = experiment.wait(resumed, timeout=60)
    assert resumed_status["status"] == "succeeded", resumed_status["stage_reasons"]

    def scales(run_id):
        return [rec["details"]["transform_stages"][0]["reproduction"]["scale"]
                for rec in experiment.training_usage(run_id)["records"]]

    assert scales(run) == [7, 8, 1]
    assert scales(resumed) == [8, 1]
    assert _states(experiment, _checkpoints(experiment, resumed)[-1]) == _states(experiment, final)

    config["components"]["transform"] = _spec("worker_cases.IncompleteContinuation")
    (source / "broken.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ExperimentError, match="does not support stateful Transform continuation"):
        experiment.start(branch, "broken.yaml")


_REPLAYER = """
import json
import random
import sys
from pathlib import Path

import numpy as np

from automl.dataset import Dataset
from automl.experiment import Experiment, Components
from automl.transform import Transform, replay_stages

random.seed(503)
np.random.seed(3687)
store, run, checkpoint = sys.argv[1:]
experiment = Experiment(store, source=Path.cwd(), read_only=True)
status = experiment.status(run)
source_id = status["source_id"]
components = Components(status["config"], Path.cwd(), source_id=source_id)
catalog = components.create("dataset", Dataset)

def resolve(reference):
    if reference["source_id"] != source_id:
        raise ValueError("Component reference uses a different source")
    return components.create(reference["name"], Transform)

def original(ref):
    sample = catalog.open_version(ref["dataset_version"]).get_sample(ref["sample_id"])
    return [sample.data]

def generated(generated_ref):
    item = catalog.get_generated(generated_ref["generated_sample_id"])
    assert item["content"] is None
    recipe = item["recipe"]
    assert recipe["batched"]
    return replay_stages(recipe["stages"], get_input=original, resolve=resolve)[-1]

records = experiment.training_usage(run, checkpoint=checkpoint)["records"]
values = [replay_stages(record["details"]["transform_stages"], get_input=generated, resolve=resolve)[-1].tolist()
          for record in records]
print(json.dumps(values))
"""


def test_replay_actual_ordered_occurrences_from_store_in_another_process(worker_workspace, monkeypatch):
    root, source = worker_workspace
    config = {"plan": ["train"], "components": {
        "dataset": _spec("examples.xor.components.data.InlineDataset", splits={"train": [[2, 5, 0], [9, 10, 1], [7, 8, 1]]}),
        "model": _spec("worker_cases.RecordTrainingInputs"),
        "trainer": _spec("worker_cases.TransformedOccurrences"),
        "offset": _spec("worker_cases.AddOffset", offset=1),
        "scale": _spec("examples.xor.components.data.ScaleFeatures", scale=2),
        "crop": _spec("worker_cases.DrawWindow", seed=1),
    }}
    (source / "transforms.yaml").write_text(yaml.safe_dump(config))
    experiment = Experiment(root, source=source)
    run = experiment.start(experiment.branch(), "transforms.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "succeeded", status["stage_reasons"]
    monkeypatch.setenv("AUTOML_STORE", str(root))
    catalog = InlineDataset.build(status["config"]["components"]["dataset"]["settings"], root=source)
    used, prefetched, uncommitted = [catalog.registration_status(f"train/{i}")["sample_id"] for i in range(3)]
    assert len({used, prefetched, uncommitted}) == 3
    version = status["dataset_versions"]["dataset"]
    source_id = status["source_id"]
    checkpoint, = _checkpoints(experiment, run)
    all_records = experiment.training_usage(run)["records"]
    assert [(r["position"], r["sample_ids"], r["dataset_version"], r["committed"]) for r in all_records] == [
        (1, [used], version, True), (2, [used], version, True), (3, [uncommitted], version, False),
    ]
    history = experiment.training_usage(run, checkpoint=checkpoint["id"])
    assert history["records"] == all_records[:2]
    assert history["commits"] == [{"checkpoint_id": checkpoint["id"], "usage_range": {"0": 2}}]

    def stage(name, schema, input_ref, reproduction, applied=True):
        return {"component": {"name": name, **config["components"][name], "source_id": source_id,
                              "reproduction_schema": schema},
                "input": input_ref, "applied": applied, "reproduction": reproduction}

    recipe = catalog.get_generated(used)["recipe"]
    assert recipe["stages"] == [
        stage("offset", None, {"dataset_version": version, "sample_id": "train/0"}, {"offset": 1}),
        stage("scale", None, {"stage": 0}, {"scale": 2}),
    ]
    for index, record in enumerate(history["records"]):
        assert set(record["details"]) == {"generated", "transform_stages"}
        assert record["details"]["transform_stages"] == [
            stage("crop", "window-v1", {"dataset_version": version, "generated_sample_id": used},
                  {"start": index, "length": 1}),
            stage("offset", None, {"stage": 0}, {"offset": 1}),
            stage("scale", None, {"stage": 1}, {"scale": 2} if index else None, applied=bool(index)),
        ]

    def starts(minimum, maximum, **options):
        return [(r["position"], r["sample_id"], r["applied_value"]) for r in experiment.search_training_usage(
            run, condition="start", minimum=minimum, maximum=maximum, **options,
        )]

    assert starts(0, 1, checkpoint=checkpoint["id"]) == [(1, used, 0), (2, used, 1)]
    assert starts(0, 0) == [(1, used, 0)]
    assert starts(1, 1) == [(2, used, 1)]
    assert starts(0, 1, include_provisional=True) == [(1, used, 0), (2, used, 1), (3, uncommitted, 1)]
    def scales(**options):
        return [(r["position"], r["sample_id"], r["source"], r["stage_index"])
                for r in experiment.search_training_usage(run, condition="scale", minimum=2, maximum=2, **options)]

    expected_scales = [(1, used, "recipe", 1), (2, used, "recipe", 1), (2, used, "usage", 2)]
    assert scales() == expected_scales
    assert scales(include_provisional=True) == expected_scales + [(3, uncommitted, "usage", 2)]

    # Independent calculation for the two recorded uses of [2, 5] with label 0.
    # The fixed recipe is (x + 1)*2 -> [6, 12]; crop selects 6 then 12.
    # An offset is then applied both times, and only the second use is scaled.
    expected = [[[7]], [[26]]]
    trained = _states(experiment, checkpoint)["models"]["model"]["updates"]
    assert trained == [{"data": data, "labels": [0]} for data in expected]
    replica = root.with_name("replay")
    shutil.copytree(root, replica)
    (source / "worker_cases.py").write_text('raise RuntimeError("The live checkout was used for replay")\n')
    tree = replay.restore_source(replica, source_id)
    result = subprocess.run([sys.executable, "-S", "-P", "-c", _REPLAYER,
                             str(replica), run, checkpoint["id"]], cwd=tree,
                            env=replay.process_environment(tree, root=replica), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected

    assert experiment.verify(run)["ready"]
    with closing(sqlite3.connect(catalog.catalog)) as db, db:
        db.execute("DELETE FROM catalog_receipts WHERE kind='generated' AND key='train/0'")
    with pytest.raises(ExperimentError, match="Inconsistent generated usage reference") as exc:
        starts(0, 1)
    assert exc.value.code == "invalid_store"
    assert {i["usage_id"] for i in experiment.verify(run)["issues"] if i["item"] == "usage_provenance"} == {"1", "2"}
