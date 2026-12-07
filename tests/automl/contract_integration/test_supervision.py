import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from automl.experiment import Error

from .support import component, evaluator, inputs, process_is_live, rejected, training


def test_writer_and_child_outlive_the_accepting_process(workspace):
    start_script = """
import json
import sys
from automl.experiment import Store

result = Store(sys.argv[1]).start(project_root=sys.argv[2], request_id="detached",
                                 **json.loads(sys.argv[3]))
print(json.dumps(result.payload))
"""
    args = workspace.start_args(components=training({"gate": "child"}))
    command = [sys.executable, "-c", start_script, str(workspace.directory), str(workspace.project), json.dumps(args)]
    accepted = subprocess.run(command, cwd=workspace.project, capture_output=True, text=True,
                              check=True, timeout=20)
    run_id = json.loads(accepted.stdout)["run_id"]
    before = workspace.entered("child", run_id=run_id)
    assert process_is_live(before["pid"])
    assert process_is_live(before["ppid"])
    workspace.release("child")
    workspace.wait(run_id)
    assert workspace.log(run_id, "stdout") == b"training checkpoint recorded\n"


@pytest.mark.parametrize("cooperative", [True, False], ids=["cooperative", "forced"])
def test_stop_finishes_the_child_and_retains_committed_facts(workspace, cooperative):
    run_id = workspace.start(
        plan="train_then_evaluate",
        components=training({"gate": "train", "cooperative": cooperative, "verify": True},
                            evaluator("measure", measure=True)),
    )
    child = workspace.entered("train", run_id=run_id)
    for request in ("stop-first", "stop-again", "stop-first"):
        assert workspace.store.stop(request_id=request, run_id=run_id).payload == {"run_id": run_id}
    status = workspace.wait(run_id, state="interrupted")
    assert status["stop_request_id"] == "stop-first"
    assert [(row["kind"], row["state"]) for row in status["stages"]] == [
        ("train", "interrupted"), ("evaluate", "skipped"),
    ]
    assert not process_is_live(child["pid"])
    assert len(workspace.reader.read(record="usages", run_id=run_id).payload["usages"]) == 3
    assert len(workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]) == 1
    assert workspace.checkpoint(run_id) > 0
    names = {item["name"] for item in workspace.reader.read(record="logs", run_id=run_id).payload["logs"]}
    assert "stdout" in names and "stderr" in names
    if cooperative:
        assert workspace.log(run_id, "after_stop") == b"flushed before interruption"
    else:
        assert "after_stop" not in names


def test_stop_during_construction_skips_pending_stages(workspace):
    run_id = workspace.start(
        plan="train_then_evaluate",
        components=training({"construct_gate": "generating"}, evaluator("measure", measure=True)),
    )
    child = workspace.entered("generating", run_id=run_id)
    assert workspace.reader.status(run_id=run_id).payload["stages"] == [
        {"kind": "train", "state": "pending"}, {"kind": "evaluate", "state": "pending"},
    ]
    workspace.store.stop(request_id="stop", run_id=run_id)
    status = workspace.wait(run_id, state="interrupted")
    assert status["stages"] == [
        {"kind": "train", "state": "skipped"}, {"kind": "evaluate", "state": "skipped"},
    ]
    assert not process_is_live(child["pid"])
    assert workspace.reader.read(record="checkpoints", run_id=run_id).payload == {"checkpoints": []}


def test_stop_during_evaluation_keeps_successful_training_and_partial_evaluation(workspace):
    components = training(
        {"select": ["measure", "hold"]},
        evaluator("hold", gate="evaluation", cooperative=True),
        evaluator("measure", measure=True),
    )
    run_id = workspace.start(plan="train_then_evaluate", components=components)
    child = workspace.entered("evaluation", run_id=run_id)
    workspace.store.stop(request_id="stop", run_id=run_id)
    status = workspace.wait(run_id, state="interrupted")
    assert [(row["kind"], row["state"]) for row in status["stages"]] == [
        ("train", "succeeded"), ("evaluate", "interrupted"),
    ]
    assert not process_is_live(child["pid"])
    checkpoint_id = workspace.checkpoint(run_id)
    before_stop, = workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    assert before_stop["input_checkpoint_id"] == checkpoint_id
    result = workspace.reader.read(record="evaluation", evaluation_id=before_stop["evaluation_id"])
    assert len(result.payload["measurements"]) == 1
    assert [row["name"] for row in result.payload["evaluation_blobs"]] == ["echo/measure"]
    assert workspace.log(run_id, "after_stop") == b"flushed before interruption"


def test_stop_order_is_decided_before_normal_child_exit(workspace):
    run_id = workspace.start(components=training({"exit_gate": "exit"}))
    workspace.entered("exit", run_id=run_id)
    before = workspace.reader.status(run_id=run_id).payload
    assert before["state"] == "running"
    assert before["stages"] == [{"kind": "train", "state": "succeeded"}]
    workspace.store.stop(request_id="stop-before-exit", run_id=run_id)
    workspace.release("exit")
    after = workspace.wait(run_id, state="interrupted")
    assert after["stop_request_id"] == "stop-before-exit"
    assert after["stages"] == before["stages"]

    completed = workspace.start()
    final = workspace.wait(completed)
    assert workspace.store.stop(request_id="stop-after-exit", run_id=completed).payload == {"run_id": completed}
    assert workspace.reader.status(run_id=completed).payload == {
        key: value for key, value in final.items() if key not in {"observed_at", "deadline_reached"}
    }
    assert final["stop_request_id"] is None


@pytest.mark.parametrize("operation", ["status", "wait"])
def test_loss_of_writer_interrupts_only_on_writable_observation(workspace, operation):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    continuation = {
        "origin_run_id": origin,
        "link_kind": "continuation",
        "link_checkpoint_id": checkpoint,
    }
    run_id = workspace.start(components=training({"gate": "train", "verify": True}), **continuation)
    child = workspace.entered("train", run_id=run_id)
    assert child["ppid"] != os.getpid()
    assert process_is_live(child["pid"]) and process_is_live(child["ppid"])
    os.kill(child["ppid"], signal.SIGKILL)
    deadline = time.monotonic() + 10
    while any(process_is_live(child[key]) for key in ("pid", "ppid")) and time.monotonic() < deadline:
        time.sleep(.015)
    assert not process_is_live(child["pid"]), "Child outlived the writer"

    recorded = workspace.reader.wait(run_id=run_id, timeout=0).payload
    assert recorded["state"] == "running"
    assert recorded["finished_at"] is None
    if operation == "wait":
        reconciled = workspace.store.wait(request_id="reconcile", run_id=run_id, timeout=10).payload
        assert reconciled.pop("deadline_reached") is False
        assert reconciled.pop("observed_at") is not None
    else:
        reconciled = workspace.store.status(request_id="reconcile", run_id=run_id).payload
    assert reconciled["state"] == "interrupted"
    assert reconciled["finished_at"] is not None
    assert reconciled["stop_request_id"] is None
    assert reconciled["stages"][0]["state"] == "interrupted"
    assert workspace.reader.status(run_id=run_id).payload == reconciled
    assert {row["name"] for row in workspace.reader.read(record="logs", run_id=run_id).payload["logs"]} >= {
        "stdout", "stderr",
    }
    assert len(workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]) == 1

    retry = workspace.start(**continuation)
    workspace.wait(retry)
    assert workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint).payload == {
        "checkpoint_id": checkpoint,
    }


def test_one_continuation_can_overlap_initialization_and_evaluate(workspace):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    components = training({"gate": "continue"})
    relationship = {
        "origin_run_id": origin,
        "link_kind": "continuation",
        "link_checkpoint_id": checkpoint,
    }
    gate = Barrier(2)

    def submit(request_id):
        gate.wait(timeout=10)
        try:
            return workspace.start(request_id=request_id, components=components, **relationship)
        except Error as error:
            return error

    requests = ["continuation-a", "continuation-b"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(submit, requests))
    [(winner, continue_run)] = [(key, value) for key, value in zip(requests, outcomes)
                               if isinstance(value, int)]
    [refusal] = [value for value in outcomes if isinstance(value, Error)]
    assert refusal.code == "continuation_busy"
    workspace.entered("continue", run_id=continue_run)
    replay = workspace.store.start(
        request_id=winner,
        project_root=workspace.project / "unavailable-now",
        **workspace.start_args(components=list(reversed(components)), **relationship),
    )
    assert replay.payload == {"run_id": continue_run}

    initialization_inputs = [
        {"checkpoint_id": checkpoint, "component_name": name} for name in ("aux_model", "model")
    ]
    initialize = workspace.start(
        components=training({"gate": "initialize"}, component("aux_model", "model")),
        link_kind="initialization", initialization_inputs=initialization_inputs[::-1],
    )
    workspace.entered("initialize", run_id=initialize)
    evaluation_run = workspace.start(
        plan="evaluate",
        components=[evaluator("measure", construct_gate="eval-constructor", gate="measure", measure=True)],
        evaluation_input=inputs("checkpoint", input_checkpoint_id=checkpoint),
    )
    workspace.entered("eval-constructor", run_id=evaluation_run)
    assert workspace.reader.status(run_id=evaluation_run).payload["stages"] == [
        {"kind": "evaluate", "state": "pending"},
    ]
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)

    workspace.release("continue")
    workspace.wait(continue_run)
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)
    initialized = workspace.reader.read(record="run", run_id=initialize).payload
    assert initialized["origin_run_id"] is None
    assert initialized["initialization_inputs"] == [
        {"run_id": initialize, **item} for item in initialization_inputs
    ]
    assert json.loads(workspace.log(initialize, "link")) == {
        "link_kind": "initialization", "initialization_inputs": initialization_inputs,
    }
    for item in initialization_inputs:
        name = f"initialized/{item['component_name']}/{item['checkpoint_id']}"
        assert workspace.log(initialize, name) == b"checkpoint state"
    workspace.release("initialize")
    workspace.wait(initialize)
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)

    workspace.release("eval-constructor")
    workspace.entered("measure", run_id=evaluation_run)
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)
    workspace.release("measure")
    workspace.wait(evaluation_run)
    assert workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint).payload == {
        "checkpoint_id": checkpoint,
    }


@pytest.mark.parametrize("deletion_first", [True, False], ids=["deletion-first", "selection-first"])
def test_train_selection_and_state_deletion_use_the_same_boundary(workspace, deletion_first):
    run_id = workspace.start(
        plan="train_then_evaluate",
        components=training(
            {"gate": "ready-to-select", "select": ["measure"]},
            evaluator("measure", gate="measuring", measure=True),
        ),
    )
    workspace.entered("ready-to-select", run_id=run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    if deletion_first:
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
        workspace.release("ready-to-select")
        final = workspace.wait(run_id, state="failed")
        assert final["stages"][0]["state"] == "failed"
        assert final["stages"][1] == {"kind": "evaluate", "state": "skipped"}
        assert not (workspace.control / "measuring.entered").exists()
    else:
        workspace.release("ready-to-select")
        workspace.entered("measuring", run_id=run_id)
        with rejected("invalid_request"):
            workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
        stage = workspace.reader.read(record="run", run_id=run_id).payload["stages"][1]
        assert stage["state"] == "running" and stage["input_checkpoint_id"] == checkpoint_id
        assert json.loads(workspace.log(run_id, "evaluators")) == ["measure"]
        workspace.release("measuring")
        workspace.wait(run_id)
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
