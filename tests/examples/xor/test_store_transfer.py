"""Exercise fixed data and checkpoint evaluation after copying only the store."""

import hashlib
import shutil

import yaml

from automl.experiment import Experiment


def _assert_test_measurement(experiment, run, checkpoint, source_run, version):
    evaluations = experiment.list_evaluations(run, limit=10)["evaluations"]
    evaluation, = (row for row in evaluations if row["conditions"]["split"] == "test")
    assert evaluation["state"] == "succeeded"
    assert evaluation["target"]["checkpoint_id"] == checkpoint
    assert evaluation["target"]["source_run"] == source_run
    assert evaluation["conditions"]["versions"] == {"dataset": version}
    eid = evaluation["evaluation_id"]

    rows = experiment.read_results(run, eid, limit=10)["results"]
    # One balanced update gives a negative product weight and zero bias. The
    # held-out fixture includes one deliberate label mismatch for sample 107.
    expected = [("105", 1, 1), ("104", 0, 0), ("107", 1, 0), ("106", 1, 1)]
    assert [(row["result_id"], row["value"]["label"], row["value"]["prediction"]) for row in rows] == expected
    assert [row["target"] for row in rows] == [
        {"dataset_version": version, "split": "test", "sample_id": sample}
        for sample, _, _ in expected
    ]
    assert experiment.get_aggregate(run, eid, "accuracy")["value"] == 0.75
    inputs = experiment.read_aggregate_inputs(run, eid, "accuracy", limit=10)["inputs"]
    assert inputs == [
        {"kind": "result", "run_id": run, "evaluation_id": eid, "result_id": sample}
        for sample, _, _ in expected
    ]


def test_store_transfer_keeps_committed_usage_and_supports_reevaluation(workspace):
    root, source = workspace
    content = (b"sample_id,x1,x2,label\n"
               b"0,1,1,0\n1,1,-1,1\n2,-1,1,1\n3,-1,-1,0\n"
               b"80,1,1,0\n81,1,-1,1\n82,-1,1,1\n83,-1,-1,0\n"
               b"105,1,-3,1\n104,2,1,0\n107,-1,-1,1\n106,-2,1,1\n")
    (source / "fixture.csv").write_bytes(content)
    (source / "portable_model.py").write_text(
        "from examples.xor.components.model import ProductLogistic\n"
        "class PortableLogistic(ProductLogistic):\n"
        "    pass\n"
    )
    (source / "portable.yaml").write_text(yaml.safe_dump({
        "extends": "tests/examples/xor/legacy/full_batch.yaml",
        "components": {
            "dataset": {"settings": {"path": "fixture.csv"}},
            "model": {"implementation": "portable_model.PortableLogistic"},
            "trainer": {"settings": {"rounds": 1, "save_every": 1}},
        },
    }))
    original = Experiment(root, source=source)
    branch = original.branch()
    trained = original.start(branch, "portable.yaml")
    status = original.wait(trained, timeout=60)
    assert status["status"] == "succeeded" and status["state_confirmed"], status
    checkpoint, = (item["id"] for item in original.history(trained)["artifacts"] if item["kind"] == "checkpoint")
    version = hashlib.sha256(content).hexdigest()
    assert status["dataset_versions"] == {"dataset": version}

    transferred = root.with_name("transferred")
    shutil.copytree(root, transferred)
    root.rename(root.with_name("offline-original"))
    # The per-test work area holds both the project and all source extractions.
    shutil.rmtree(source.parent)
    deployment = source.with_name("deployment")
    deployment.mkdir(parents=True)
    restored = Experiment(transferred, source=deployment, existing=True)

    summary, = restored.history(summary=True)["runs"]
    assert (summary["id"], summary["branch"], summary["status"]) == (trained, branch, "succeeded")
    usage = restored.training_usage(trained, checkpoint=checkpoint)
    record, = usage["records"]
    assert record["committed"] and usage["committed_samples"] == 4
    assert (record["dataset_version"], record["sample_ids"], record["split"]) == (version, ["0", "1", "2", "3"], "train")
    _assert_test_measurement(restored, trained, checkpoint, trained, version)

    rescored = restored.start(restored.branch(), evaluate=checkpoint)
    status = restored.wait(rescored, timeout=60)
    assert status["status"] == "succeeded", status
    _assert_test_measurement(restored, rescored, checkpoint, trained, version)
    report = restored.verify(rescored)
    assert report["ready"], report
