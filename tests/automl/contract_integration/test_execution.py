import io
import json
import os
import signal
import zipfile
from hashlib import sha256

import pytest

from automl.experiment import Store

from .support import component, evaluator, inputs, training


def test_constructor_order_and_frozen_source_are_isolated_per_run(workspace):
    project = workspace.project
    (project / "src/frozen.txt").write_text("uncommitted data")
    (project / ".env").write_text("MACHINE_LOCAL=1")
    (project / "src/linked.txt").symlink_to(project / ".env")
    (project / "src/automl").mkdir()
    (project / "src/automl/__init__.py").write_text('raise AssertionError("used snapshot automl")\n')

    def components(gate):
        rows = training({"inspect_source": True, "construct_gate": gate},
                        component("augment", "transform"))
        for row in rows:
            row["settings"]["construction_trace"] = gate + ".trace"
        return rows

    first = workspace.start(components=components("first"))
    second = workspace.start(components=components("second"))
    first_child = workspace.entered("first", run_id=first)
    second_child = workspace.entered("second", run_id=second)
    assert first_child["cwd"] != second_child["cwd"]
    assert first_child["cwd"] != str(project)
    assert second_child["cwd"] != str(project)
    pending = workspace.reader.status(run_id=first).payload
    assert pending["state"] == "running"
    assert pending["stages"] == [{"kind": "train", "state": "pending"}]
    assert (workspace.control / "first.trace").read_text().splitlines() == [
        "augment", "data", "model", "trainer",
    ]
    assert (workspace.control / "second.trace").read_text() == (workspace.control / "first.trace").read_text()

    first_record = workspace.reader.read(record="run", run_id=first)
    second_record = workspace.reader.read(record="run", run_id=second)
    digest = first_record.payload["source_digest"]
    bundle = first_record.blobs[digest]
    assert second_record.payload["source_digest"] == digest == sha256(bundle).hexdigest()
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        assert archive.read("src/frozen.txt") == b"uncommitted data"
        assert {".env", "src/linked.txt", "data/control"}.isdisjoint(archive.namelist())

    (project / "src/frozen.txt").write_text("changed after acceptance")
    workspace.release("first")
    workspace.release("second")
    for run_id in (first, second):
        workspace.wait(run_id)
        observations = json.loads(workspace.log(run_id, "observations"))
        assert observations["captured"] == "uncommitted data"
        assert observations["external"] == "external sample"
        assert observations["module_from_snapshot"]
        assert not observations["environment_present"]
        record = workspace.reader.read(record="run", run_id=run_id).payload
        assert record["python_implementation"].casefold() == observations["python_implementation"].casefold()
        assert record["python_version"] == observations["python_version"]
        assert observations["packages"]
        assert {item["distribution"].casefold(): item["version"] for item in record["packages"]} == {
            name.casefold(): version for name, version in observations["packages"].items()
        }


def test_train_validation_and_selected_evaluators_share_one_record(workspace):
    components = training(
        {"verify": True, "select": ["z_measure", "a_measure"]},
        evaluator("a_measure", measure=True, trace="evaluations"),
        evaluator("not_selected", fail_in_eval=True, trace="evaluations"),
        evaluator("z_measure", measure=True, trace="evaluations"),
    )
    run_id = workspace.start(plan="train_then_evaluate", components=components)
    status = workspace.wait(run_id)
    assert status["stages"] == [
        {"kind": "train", "state": "succeeded"},
        {"kind": "evaluate", "state": "succeeded"},
    ]
    checkpoint_id = workspace.checkpoint(run_id)
    expected_input = inputs("checkpoint", input_checkpoint_id=checkpoint_id)
    assert (workspace.control / "evaluations").read_text().splitlines() == ["z_measure", "a_measure"]
    assert json.loads(workspace.log(run_id, "evaluators")) == ["z_measure", "a_measure"]
    assert json.loads(workspace.log(run_id, "input/a_measure")) == expected_input
    assert json.loads(workspace.log(run_id, "input/z_measure")) == expected_input
    stages = workspace.reader.read(record="run", run_id=run_id).payload["stages"]
    assert {key: stages[1][key] for key in expected_input} == expected_input

    record, = workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    assert record["ordinal"] == 1
    evaluation_id = record["evaluation_id"]
    entry = workspace.reader.read(record="evaluation", evaluation_id=evaluation_id)
    assert entry.blobs == {}
    assert [item["name"] for item in entry.payload["evaluation_blobs"]] == [
        "echo/a_measure", "echo/z_measure", "verification",
    ]
    assert [(row["sample_id"], row["value"]) for row in entry.payload["measurements"]] == [
        ("alpha", {"value": 1.0}), ("beta", {"size": len(b"checkpoint state")}),
    ]
    aggregate, = entry.payload["aggregates"]
    assert aggregate["value"] == len(b"checkpoint state")
    assert [row["sample_id"] for row in aggregate["aggregate_inputs"]] == ["beta"]
    validation_call, z_call, a_call = workspace.reader.read(record="evaluation_calls", run_id=run_id).payload[
        "evaluation_calls"
    ]
    assert [(row["stage"], row["component_name"], row["outcome"]) for row in (validation_call, z_call, a_call)] == [
        ("train", "trainer", "returned"), ("evaluate", "z_measure", "returned"),
        ("evaluate", "a_measure", "returned"),
    ]
    assert all(row["started_at"] and row["finished_at"] for row in (validation_call, z_call, a_call))
    assert [row["evaluation_call_id"] for row in entry.payload["measurements"]] == [
        validation_call["evaluation_call_id"], z_call["evaluation_call_id"],
    ]
    assert aggregate["evaluation_call_id"] == z_call["evaluation_call_id"]
    assert [row["evaluation_call_id"] for row in entry.payload["evaluation_blobs"]] == [
        a_call["evaluation_call_id"], z_call["evaluation_call_id"], validation_call["evaluation_call_id"],
    ]


def test_evaluate_runs_in_name_order_and_preserves_partial_work(workspace):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint_id = workspace.checkpoint(origin)
    expected_input = inputs("checkpoint", input_checkpoint_id=checkpoint_id)
    run_id = workspace.start(
        plan="evaluate", evaluation_input=expected_input, components=[
            evaluator("z_unreached", trace="evaluations"),
            evaluator("b_fails", measure=True, fail_after_measurement=True, trace="evaluations"),
            evaluator("a_records", measure=True, trace="evaluations"),
        ],
    )
    status = workspace.wait(run_id, state="failed")
    assert status["stages"] == [{"kind": "evaluate", "state": "failed", "reason": "evaluator failed"}]
    assert (workspace.control / "evaluations").read_text().splitlines() == ["a_records", "b_fails"]
    assert json.loads(workspace.log(run_id, "evaluators")) == ["a_records", "b_fails", "z_unreached"]
    evaluation, = workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    entry = workspace.reader.read(record="evaluation", evaluation_id=evaluation["evaluation_id"])
    assert entry.payload["measurements"][0]["value"] == {"size": len(b"checkpoint state")}
    echo = workspace.reader.read(record="evaluation_blob", evaluation_id=evaluation["evaluation_id"],
                                 name="echo/a_records")
    assert list(echo.blobs.values()) == [b"checkpoint state"]
    returned, raised = workspace.reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"]
    assert (returned["component_name"], returned["outcome"]) == ("a_records", "returned")
    assert (raised["component_name"], raised["outcome"]) == ("b_fails", "raised")
    assert returned["exception_type"] is returned["exception_message"] is None
    assert raised["exception_type"] == "builtins.ValueError"
    assert raised["exception_message"] == "evaluator failed"
    assert raised["finished_at"] is not None
    failure_output = workspace.reader.read(record="evaluation_blob", evaluation_id=evaluation["evaluation_id"],
                                           name="echo/b_fails")
    assert list(failure_output.blobs.values()) == [b"checkpoint state"]
    assert failure_output.payload["evaluation_call_id"] == raised["evaluation_call_id"]


@pytest.mark.parametrize("gate", ["before_call_gate", "after_measurement_gate"])
def test_evaluation_completion_stays_unconfirmed_after_killing_child(workspace, gate):
    origin = workspace.start()
    workspace.wait(origin)
    run_id = workspace.start(
        plan="evaluate", evaluation_input=inputs("checkpoint", input_checkpoint_id=workspace.checkpoint(origin)),
        components=[evaluator("a_measure", measure=True, **{gate: "evaluation-boundary"}), evaluator("z_next")],
    )
    process = workspace.entered("evaluation-boundary", run_id=run_id)
    (call,) = workspace.reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"]
    assert (call["component_name"], call["outcome"]) == ("a_measure", "unconfirmed")
    assert call["started_at"] is not None
    assert call["finished_at"] is call["exception_type"] is call["exception_message"] is None

    os.kill(process["pid"], signal.SIGKILL)
    workspace.wait(run_id, state="failed")
    assert json.loads(workspace.log(run_id, "evaluators")) == ["a_measure", "z_next"]
    reader = Store(workspace.directory, read_only=True)
    assert reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"] == [call]
    assert reader.read(record="evaluation_call", evaluation_call_id=call["evaluation_call_id"]).payload == call
    evaluations = reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    if gate == "before_call_gate":
        assert evaluations == []
        assert "input/a_measure" not in [row["name"] for row in reader.read(record="logs", run_id=run_id).payload["logs"]]
    else:
        (evaluation,) = evaluations
        result = reader.read(record="evaluation", evaluation_id=evaluation["evaluation_id"]).payload
        for name in ("measurements", "aggregates", "evaluation_blobs"):
            (registered,) = result[name]
            assert registered["evaluation_call_id"] == call["evaluation_call_id"]


@pytest.mark.parametrize("reply, state, evaluation_state, reason", [
    ({"skipped": None}, "succeeded", "skipped", None),
    ({"failed": {"policy": "validation"}}, "failed", "failed", {"policy": "validation"}),
])
def test_trainer_declines_evaluation_with_supplied_reason(workspace, reply, state, evaluation_state, reason):
    run_id = workspace.start(plan="train_then_evaluate",
                             components=training({"reply": reply}, evaluator("unused", fail_in_eval=True)))
    status = workspace.wait(run_id, state=state)
    assert status["stages"] == [
        {"kind": "train", "state": "succeeded"},
        {"kind": "evaluate", "state": evaluation_state, "reason": reason},
    ]
    assert {row["name"] for row in workspace.reader.read(record="logs", run_id=run_id).payload["logs"]} == {
        "stdout", "stderr",
    }
    assert workspace.reader.read(record="evaluations", run_id=run_id).payload == {"evaluations": []}


def test_empty_selection_still_records_evaluation_stage_input(workspace):
    run_id = workspace.start(plan="train_then_evaluate",
                             components=training({"select": []}, evaluator("unused", fail_in_eval=True)))
    workspace.wait(run_id)
    assert workspace.log(run_id, "evaluators") == b"[]"
    expected = inputs("checkpoint", input_checkpoint_id=workspace.checkpoint(run_id))
    evaluation_stage = workspace.reader.read(record="run", run_id=run_id).payload["stages"][1]
    assert {key: evaluation_stage[key] for key in expected} == expected
    assert workspace.reader.read(record="evaluations", run_id=run_id).payload == {"evaluations": []}


def test_evaluate_can_finish_without_recording_a_measurement(workspace):
    origin = workspace.start()
    workspace.wait(origin)
    expected = inputs("checkpoint", input_checkpoint_id=workspace.checkpoint(origin))
    run_id = workspace.start(plan="evaluate", components=[evaluator("observe")], evaluation_input=expected)
    status = workspace.wait(run_id)
    assert status["stages"] == [{"kind": "evaluate", "state": "succeeded"}]
    assert workspace.reader.read(record="evaluations", run_id=run_id).payload == {"evaluations": []}
    (call,) = workspace.reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"]
    assert (call["component_name"], call["outcome"]) == ("observe", "returned")
    stage, = workspace.reader.read(record="run", run_id=run_id).payload["stages"]
    assert {key: stage[key] for key in expected} == expected
    assert json.loads(workspace.log(run_id, "input/observe")) == expected


@pytest.mark.parametrize("trainer_settings", [
    {"select": ["missing"]},
    {"select": ["measure", "measure"]},
    {"select": ["model"]},
    {"reply": {"checkpoint_id": 1}},
    {"reply": {"skipped": "reason", "failed": None}},
    {"reply": {"checkpoint_id": 999, "evaluators": ["measure"]}},
])
def test_invalid_trainer_selection_fails_train_and_skips_evaluation(workspace, trainer_settings):
    run_id = workspace.start(plan="train_then_evaluate",
                             components=training(trainer_settings, evaluator("measure", measure=True)))
    status = workspace.wait(run_id, state="failed")
    assert status["stages"][0]["state"] == "failed"
    assert status["stages"][1] == {"kind": "evaluate", "state": "skipped"}
    assert workspace.checkpoint(run_id) >= 1
    assert workspace.reader.read(record="evaluations", run_id=run_id).payload == {"evaluations": []}


@pytest.mark.parametrize("settings, stage_state, reason", [
    ({"crash_in_constructor": True}, "skipped", None),
    ({"exit_in_constructor": True}, "skipped", None),
    ({"fail_in_train": True}, "failed", "trainer failed"),
    ({"exit_in_train": True}, "failed", "child exited"),
])
def test_constructor_and_train_failures_have_distinct_stage_outcomes(workspace, settings, stage_state, reason):
    run_id = workspace.start(plan="train_then_evaluate",
                             components=training(settings, evaluator("measure", measure=True)))
    status = workspace.wait(run_id, state="failed")
    expected = {"kind": "train", "state": stage_state}
    if reason is not None:
        expected["reason"] = reason
    assert status["stages"] == [expected, {"kind": "evaluate", "state": "skipped"}]
    assert isinstance(workspace.log(run_id, "stdout"), bytes)
    assert isinstance(workspace.log(run_id, "stderr"), bytes)
    if stage_state == "failed":
        assert b"training checkpoint recorded" in workspace.log(run_id, "stdout")
        assert b"trainer diagnostic" in workspace.log(run_id, "stderr")
        assert workspace.checkpoint(run_id) > 0
    else:
        assert workspace.reader.read(record="checkpoints", run_id=run_id).payload == {"checkpoints": []}


def test_child_must_exit_normally_even_after_training_succeeds(workspace):
    run_id = workspace.start(components=training({"exit_after_train": True}))
    result = workspace.wait(run_id, state="failed")
    assert result["stages"] == [{"kind": "train", "state": "succeeded"}]
    assert workspace.checkpoint(run_id) >= 1


def test_train_only_requires_a_none_return(workspace):
    run_id = workspace.start(components=training({"reply": {"skipped": "unexpected"}}))
    result = workspace.wait(run_id, state="failed")
    stage, = result["stages"]
    assert stage["kind"] == "train" and stage["state"] == "failed"
    assert workspace.checkpoint(run_id) >= 1
