"""Exercise the child-to-writer boundary and stage transaction invariants."""

from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from automl import runtime
from automl.experiment import transitions
from automl.experiment.database import Database
from automl.experiment.db_result import allocate_ids
from automl.experiment.manager import shutdown
from automl.experiment.measurement import checkpoint_input
from automl.experiment.values import Error, Result, json_text
from automl.paths import store_work_directory


def _create_run(db, plan, **relations):
    start_request_id = f"start-{uuid4().hex}"
    db.execute(
        "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, 'start', ?, '{}')",
        (start_request_id, json_text({"prediction": None, "evaluation_input": None, "external_corpora": []})),
    )
    run_id = allocate_ids(db, "runs")
    db.execute(
        """INSERT INTO runs (id, plan, state, source_digest, accepted_at, origin_run_id,
                             link_kind, link_checkpoint_id, launch_id, start_request_id)
           VALUES (?, ?, 'running', ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, plan, "0" * 64, "2026-12-03T00:00:00Z", relations.get("origin_run_id"),
         relations.get("link_kind"), relations.get("link_checkpoint_id"), uuid4().hex, start_request_id),
    )
    db.execute("UPDATE requests SET result = ? WHERE request_id = ?", (json_text({"run_id": run_id}), start_request_id))
    stages = ["train", "evaluate"] if plan == "train_then_evaluate" else [plan]
    db.executemany(
        "INSERT INTO stages (run_id, kind, state) VALUES (?, ?, 'pending')",
        [(run_id, stage) for stage in stages],
    )
    for name, role in [
        ("丙", "evaluator"), ("b", "evaluator"), ("a", "evaluator"),
        ("data", "data"), ("trainer", "trainer"), ("model", "model"),
    ]:
        db.execute(
            "INSERT INTO components VALUES (?, ?, ?, 'component.Task', '{\"quoted\":\"字\"}')",
            (run_id, name, role),
        )
    return run_id


@pytest.fixture
def database():
    root = Path(__file__).resolve().parents[3] / "data/mock/store"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix="stage-") as directory:
        database = Database(directory)
        work = store_work_directory(database.root)
        try:
            with database.transaction(write=True, create=True):
                pass
            yield database
        finally:
            shutdown(database.root)
            if work.exists():
                rmtree(work)


def _transition(database, run_id, operation, *, accepted_input=None, **kwargs):
    with database.transaction(write=operation not in {"link", "evaluation_input"}) as db:
        return transitions.handle_transition(database, db, run_id, operation, kwargs, accepted_input)


def _checkpoint(database, db, run_id):
    digest = database.put_blob(db, b"model state")
    checkpoint_id = allocate_ids(db, "checkpoints")
    db.execute(
        """INSERT INTO checkpoints (id, run_id, ordinal, original_state_digest, state_digest)
           VALUES (?, ?, 1, ?, ?)""",
        (checkpoint_id, run_id, digest, digest),
    )
    return checkpoint_id


def _stages(db, run_id):
    return {
        row["kind"]: (row["state"], row["reason"])
        for row in db.execute("SELECT * FROM stages WHERE run_id = ?", (run_id,))
    }


def test_initialize_records_interpreter_and_leaves_stages_pending(database):
    with database.transaction(write=True) as db:
        run_id = _create_run(db, "train_then_evaluate")

    metadata = {"python_implementation": "CPython", "python_version": "3.11.9",
                "packages": {"numpy": "2.0", "PyYAML": "6.0"},
                "execution_environment": {
                    "common": {"path": "/opt/automl/src/automl", "sha256": "a" * 64},
                    "python": {"path": "/opt/python3", "sha256": "b" * 64,
                               "cache_tag": "cpython-311", "optimization": 0},
                    "machine": "x86_64",
                }}
    config = _transition(database, run_id, "initialize", **metadata)
    assert config["plan"] == "train_then_evaluate"
    assert [row["name"] for row in config["components"]] == ["a", "b", "data", "model", "trainer", "丙"]
    assert config["components"][0]["settings"] == {"quoted": "字"}
    with pytest.raises(Error, match="already has interpreter metadata"):
        _transition(database, run_id, "initialize", **metadata)
    with database.transaction() as db:
        assert _stages(db, run_id) == {"train": ("pending", None), "evaluate": ("pending", None)}
        stored = db.execute(
            "SELECT python_implementation, python_version, execution_environment FROM runs",
        ).fetchone()
        assert tuple(stored) == (
            "CPython", "3.11.9", json_text(metadata["execution_environment"]),
        )
        assert [tuple(row) for row in db.execute("SELECT distribution, version FROM packages ORDER BY distribution")] == [
            ("PyYAML", "6.0"), ("numpy", "2.0"),
        ]
        assert [row["operation"] for row in db.execute("SELECT operation FROM requests")] == ["start"]
        with pytest.raises(Error, match="running training or evaluation"):
            transitions.require_active_stage(db, run_id)


def test_link_returns_only_attached_relationship_and_sorted_inputs(database):
    with database.transaction(write=True) as db:
        origin = _create_run(db, "train")
        checkpoint = _checkpoint(database, db, origin)
        other_point = _checkpoint(database, db, _create_run(db, "train"))
        run = _create_run(db, "train", link_kind="initialization")
        db.executemany(
            "INSERT INTO initialization_inputs (run_id, component_name, checkpoint_id) VALUES (?, ?, ?)",
            [(run, "model", other_point), (run, "data", other_point), (run, "data", checkpoint)],
        )
    assert _transition(database, origin, "link") is None
    assert _transition(database, run, "link") == {
        "link_kind": "initialization",
        "initialization_inputs": [
            {"component_name": "data", "checkpoint_id": checkpoint},
            {"component_name": "data", "checkpoint_id": other_point},
            {"component_name": "model", "checkpoint_id": other_point},
        ],
    }


def test_train_only_completion_requires_none_but_no_checkpoint(database):
    with database.transaction(write=True) as db:
        run = _create_run(db, "train")
    _transition(database, run, "begin")
    with pytest.raises(Error, match="must return None"):
        _transition(database, run, "finish_train", result={"skipped": None})
    assert _transition(database, run, "finish_train", result=None) is None
    with database.transaction() as db:
        assert _stages(db, run) == {"train": ("succeeded", None)}
        assert db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 0


@pytest.mark.parametrize("evaluators, content", [(["丙", "a"], '["丙","a"]'.encode()), ([], b"[]")])
def test_training_completion_commits_checkpoint_input_and_evaluator_log(database, evaluators, content):
    with database.transaction(write=True) as db:
        run = _create_run(db, "train_then_evaluate")
        checkpoint = _checkpoint(database, db, run)

    assert _transition(database, run, "begin") is None
    with pytest.raises(Error, match="available during the evaluation stage"):
        _transition(database, run, "evaluation_input")
    assert _transition(database, run, "finish_train", result={
        "checkpoint_id": checkpoint, "evaluators": evaluators,
    }) == evaluators
    assert _transition(database, run, "evaluation_input") == checkpoint_input(checkpoint)
    with database.transaction() as db:
        assert _stages(db, run) == {"train": ("succeeded", None), "evaluate": ("running", None)}
        names = db.execute("SELECT digest FROM logs WHERE run_id = ? AND name = 'evaluators'", (run,)).fetchone()
        assert database.read_blob(names["digest"]) == content
        assert db.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 0
    _transition(database, run, "finish_evaluation")
    with database.transaction() as db:
        assert _stages(db, run)["evaluate"] == ("succeeded", None)


def test_evaluate_uses_accepted_input_and_names_in_order(database):
    with database.transaction(write=True) as db:
        origin = _create_run(db, "train")
        checkpoint = _checkpoint(database, db, origin)
        run = _create_run(db, "evaluate")
    inputs = checkpoint_input(checkpoint)
    with pytest.raises(Error, match="running training or evaluation"):
        _transition(database, run, "evaluation_input")
    assert _transition(database, run, "begin", accepted_input=inputs) == ["a", "b", "丙"]
    assert _transition(database, run, "evaluation_input") == inputs


@pytest.mark.parametrize("disposition, reason", [("failed", {"why": "score threshold"}), ("skipped", None)])
def test_training_returns_explicit_evaluation_disposition(database, disposition, reason):
    with database.transaction(write=True) as db:
        run = _create_run(db, "train_then_evaluate")
    _transition(database, run, "begin")
    assert _transition(database, run, "finish_train", result={disposition: reason}) is None
    with database.transaction() as db:
        assert _stages(db, run) == {
            "train": ("succeeded", None),
            "evaluate": (disposition, '{"why":"score threshold"}' if disposition == "failed" else "null"),
        }
        assert db.execute("SELECT COUNT(*) FROM logs").fetchone()[0] == 0


@pytest.mark.parametrize("selection", ["foreign", "deleted", "duplicate", "non_evaluator", "unknown"])
def test_invalid_selection_preserves_rows_until_child_reports_failure(database, selection):
    with database.transaction(write=True) as db:
        run = _create_run(db, "train_then_evaluate")
        owner = _create_run(db, "train") if selection == "foreign" else run
        checkpoint = _checkpoint(database, db, owner)
        if selection == "deleted":
            db.execute("UPDATE checkpoints SET state_digest = NULL WHERE id = ?", (checkpoint,))
    names = {"duplicate": ["a", "a"], "non_evaluator": ["data"], "unknown": ["absent"]}
    _transition(database, run, "begin")
    with pytest.raises(Error) as error:
        _transition(database, run, "finish_train", result={
            "checkpoint_id": checkpoint, "evaluators": names.get(selection, ["a"]),
        })
    assert error.value.code == "invalid_request"
    with database.transaction() as db:
        assert _stages(db, run) == {"train": ("running", None), "evaluate": ("pending", None)}
    _transition(database, run, "fail_stage", kind="train", reason="invalid selection")
    with database.transaction() as db:
        assert _stages(db, run) == {"train": ("failed", '"invalid selection"'), "evaluate": ("skipped", None)}
        assert db.execute("SELECT COUNT(*) FROM logs").fetchone()[0] == 0


def test_evaluation_log_failure_rolls_back_both_stage_changes(database, monkeypatch):
    with database.transaction(write=True) as db:
        run = _create_run(db, "train_then_evaluate")
        checkpoint = _checkpoint(database, db, run)
    _transition(database, run, "begin")
    existing = transitions.record_log

    def fail_after_insert(*args, **kwargs):
        existing(*args, **kwargs)
        raise Error("invalid_store", "Injected log commit failure.")

    monkeypatch.setattr(transitions, "record_log", fail_after_insert)
    with pytest.raises(Error, match="Injected log commit failure"):
        _transition(database, run, "finish_train", result={"checkpoint_id": checkpoint, "evaluators": ["a"]})
    with database.transaction() as db:
        assert _stages(db, run) == {"train": ("running", None), "evaluate": ("pending", None)}
        assert db.execute("SELECT input_kind FROM stages WHERE kind = 'evaluate'").fetchone()[0] is None
        assert db.execute("SELECT COUNT(*) FROM logs").fetchone()[0] == 0


def test_runtime_forwarding_preserves_json_null_and_writer_results(monkeypatch):
    original_result = Result({"digest": "a" * 64}, {"a" * 64: b"bytes"})

    class TestConnection:
        def send(self, message):
            self.message = message

        def recv(self):
            op, args = self.message
            if op == "read":
                assert args == {"record": "log", "log_id": 4}
                return original_result, None
            if op == "evaluation_input":
                return None, ("invalid_request", "No evaluation is in progress.")
            return None, None

    connection = TestConnection()
    monkeypatch.setattr(runtime, "_connection", connection)
    runtime.record_usage(0, 1, "version", "test")
    assert connection.message == ("record_usage", {
        "process": 0, "position": 1, "version_id": "version", "sample_id": "test", "conditions": {},
    })
    runtime.record_usage(0, 2, "version", "test", conditions=None)
    assert connection.message[1]["conditions"] is None
    assert runtime.read("log", log_id=4) is original_result
    with pytest.raises(Error) as error:
        runtime.evaluation_input()
    assert error.value.as_dict() == {"code": "invalid_request", "detail": "No evaluation is in progress."}
