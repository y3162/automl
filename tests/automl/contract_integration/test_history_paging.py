import json
import subprocess
import sys
from textwrap import dedent

import pytest

from automl.experiment import Store
from automl.experiment.database import Database

from .support import component, rejected, training


@pytest.fixture
def paging_project(workspace):
    source = workspace.project / "src" / "fixture_components.py"
    with source.open("a", encoding="utf-8") as file:
        file.write(dedent('''

            class PagingTrainer(Trainer):
                def run(self, components):
                    super().run(components)
                    runtime.record_usage(2, 2, VERSION_ID, "beta")
                    runtime.record_usage(0, 3, VERSION_ID, "beta")


            class PagingEvaluator(Component):
                def evaluate(self, components):
                    evaluation = runtime.record_evaluation(4)
                    runtime.record_measurement(evaluation, VERSION_ID, "beta", 2)
                    runtime.record_evaluation_blob(evaluation, "z", b"first output")
                    rendezvous("measurements")
                    runtime.record_measurement(evaluation, VERSION_ID, "alpha", 3)
                    runtime.record_evaluation_blob(evaluation, "a", b"second output")
                    runtime.record_aggregate(evaluation, -2, 5, [
                        {"version_id": VERSION_ID, "sample_id": "beta"},
                        {"version_id": VERSION_ID, "sample_id": "alpha"},
                    ])
        '''))
    return workspace


def _usage_positions(page):
    return [(row["process"], row["position"]) for row in page["usages"]]


def _receipt_ids(directory):
    with Database(directory, read_only=True).transaction() as db:
        return {row[0] for row in db.execute("SELECT request_id FROM requests")}


def test_usage_page_boundary_and_receipt_during_live_append(paging_project):
    workspace = paging_project
    components = training()
    components[0] = component("trainer", "trainer", "PagingTrainer", gate="usages")
    run_id = workspace.start(components=components)
    workspace.entered("usages", run_id=run_id)

    query = {"record": "usages", "run_id": run_id, "limit": 2, "through": 1000}
    before_reads = _receipt_ids(workspace.directory)
    command = [sys.executable, "-m", "automl", "--store", str(workspace.directory), "read",
               "--record", "usages", "--run-id", str(run_id), "--limit", "2", "--through", "1000"]
    with Database(workspace.directory).transaction(write=True) as writer:
        writer.execute("UPDATE runs SET finished_at = finished_at WHERE id = ?", (run_id,))
        observed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
    first = json.loads(observed.stdout)
    assert first == workspace.store.read(**query).payload
    assert _usage_positions(first) == [(2, 1), (0, 1)]
    assert first["page"] == {"through": 3, "next_after": 2}
    assert _receipt_ids(workspace.directory) == before_reads
    assert workspace.store.read(request_id="history-page-1", **query).payload == first

    # The other run uses the same sample IDs and creates gaps in this run's order.
    unrelated = workspace.start()
    workspace.wait(unrelated)
    workspace.release("usages")
    workspace.wait(run_id)

    reopened = Store(workspace.directory)
    remaining = {**query, "after": first["page"]["next_after"], "through": first["page"]["through"]}
    receipts_before = _receipt_ids(workspace.directory)
    second = reopened.read(request_id="history-page-2", **remaining).payload
    assert _usage_positions(second) == [(0, 2)]
    assert second["page"] == {"through": 3, "next_after": None}
    assert _receipt_ids(workspace.directory) == receipts_before | {"history-page-2"}
    replayed = subprocess.run([*command, "--request-id", "history-page-1"],
                              check=True, capture_output=True, text=True, timeout=10)
    assert json.loads(replayed.stdout) == first
    assert reopened.read(request_id="history-page-2", **remaining).payload == second
    with rejected("request_conflict"):
        reopened.read(request_id="history-page-1", **remaining)

    assert reopened.read(**query).payload["page"]["through"] > first["page"]["through"]
    tail = reopened.read(record="usages", run_id=run_id, after=first["page"]["through"], limit=3).payload
    assert _usage_positions(tail) == [(2, 2), (0, 3)]
    prefix = reopened.read(record="usages", run_id=run_id, process=0, through=2, limit=3).payload
    assert _usage_positions(prefix) == [(0, 1), (0, 2)]
    assert prefix["page"] == {"through": 2, "next_after": None}

    with Database(workspace.directory, read_only=True).transaction() as db:
        stored_pages = db.execute("SELECT result FROM requests WHERE operation='read' ORDER BY request_id")
        assert [json.loads(row[0]) for row in stored_pages] == [first, second]


def test_evaluation_pages_follow_registration_and_keep_observed_call(paging_project):
    workspace = paging_project
    components = training({"select": ["pager"]}, component("pager", "evaluator", "PagingEvaluator"))
    run_id = workspace.start(components=components, plan="train_then_evaluate")
    workspace.entered("measurements", run_id=run_id)
    [evaluation] = workspace.store.read(record="evaluations", run_id=run_id, limit=1).payload["evaluations"]
    evaluation_id = evaluation["evaluation_id"]
    call_selection = {"record": "evaluation_calls", "run_id": run_id, "limit": 1}
    observed = workspace.store.read(request_id="call-page", **call_selection).payload
    [call] = observed["evaluation_calls"]
    assert call["outcome"] == "unconfirmed"
    measurements = {"record": "measurements", "evaluation_id": evaluation_id, "limit": 1}
    first = workspace.store.read(**measurements).payload
    [beta] = first["measurements"]
    assert beta["sample_id"] == "beta"
    assert beta["evaluation_call_id"] == call["evaluation_call_id"]
    assert first["page"]["next_after"] is None

    workspace.release("measurements")
    workspace.wait(run_id)
    reader = Store(workspace.directory)
    assert reader.read(request_id="call-page", **call_selection).payload == observed
    [finished] = reader.read(**call_selection).payload["evaluation_calls"]
    assert finished["evaluation_call_id"] == call["evaluation_call_id"]
    assert finished["outcome"] == "returned"

    through = first["page"]["through"]
    assert reader.read(**measurements, through=through).payload == first
    assert [row["sample_id"] for row in reader.read(**measurements, after=through).payload["measurements"]] == [
        "alpha",
    ]
    outputs = reader.read(record="evaluation_blobs", evaluation_id=evaluation_id, limit=1)
    assert outputs.blobs == {}
    assert [row["name"] for row in outputs.payload["evaluation_blobs"]] == ["z"]
    inputs = reader.read(record="aggregate_inputs", evaluation_id=evaluation_id, ordinal=-2, limit=1).payload
    assert [row["measurement_evaluation_id"] for row in inputs["aggregate_inputs"]] == [evaluation_id]
    assert inputs["page"]["next_after"] is not None
    samples = reader.read(record="samples", version_id=beta["version_id"], limit=1).payload
    assert [row["sample_id"] for row in samples["samples"]] == ["alpha"]
    assert samples["page"]["next_after"] is not None
