import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from automl.experiment.database import Database
from automl.experiment.db_result import allocate_ids
from automl.experiment.manager import shutdown
from automl.experiment.measurement import (
    INPUT_FIELDS,
    checkpoint_input,
    finish_evaluation_call,
    normalize_input,
    record_aggregate,
    record_evaluation,
    record_evaluation_blob,
    record_measurement,
    start_evaluation_call,
    validate_input,
)
from automl.experiment.values import Error, json_text
from automl.paths import store_work_directory


def _run(database, connection, *, plan="train", inputs=None):
    source = database.put_blob(connection, b"Fixture source")
    launch_id = uuid4().hex
    request_id = f"start-{launch_id}"
    arguments = {"external_corpora": [], "evaluation_input": inputs, "prediction": None}
    connection.execute(
        "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, 'start', ?, '{}')",
        (request_id, json_text(arguments)),
    )
    run_id = allocate_ids(connection, "runs")
    connection.execute(
        "INSERT INTO runs (id, launch_id, start_request_id, plan, state, accepted_at, source_digest) "
        "VALUES (?, ?, ?, ?, 'running', ?, ?)",
        (run_id, launch_id, request_id, plan, "2026-12-03T00:00:00Z", source),
    )
    connection.execute(
        "UPDATE requests SET result = ? WHERE request_id = ?", (json_text({"run_id": run_id}), request_id),
    )
    connection.execute(
        "INSERT INTO components VALUES (?, 'measure', 'evaluator', 'fixture.Evaluator', '{}')",
        (run_id,),
    )
    if plan in ("train", "train_then_evaluate"):
        connection.execute(
            "INSERT INTO stages (run_id, kind, state) VALUES (?, 'train', 'running')", (run_id,),
        )
    if plan == "train_then_evaluate":
        connection.execute(
            "INSERT INTO stages (run_id, kind, state) VALUES (?, 'evaluate', 'pending')", (run_id,),
        )
    if plan == "evaluate":
        connection.execute(
            "INSERT INTO stages (run_id, kind, state) VALUES (?, 'evaluate', 'pending')", (run_id,),
        )
        _start_evaluation(connection, run_id, inputs)
    return run_id


def _start_evaluation(connection, run_id, inputs):
    connection.execute(
        f"""UPDATE stages SET state = 'running', {', '.join(f'{field} = ?' for field in INPUT_FIELDS)}
            WHERE run_id = ? AND kind = 'evaluate'""",
        (*(inputs[field] for field in INPUT_FIELDS), run_id),
    )


def _checkpoint(database, connection, run_id, ordinal, content):
    digest = database.put_blob(connection, content)
    checkpoint_id = allocate_ids(connection, "checkpoints")
    connection.execute(
        """INSERT INTO checkpoints (id, run_id, ordinal, original_state_digest, state_digest)
           VALUES (?, ?, ?, ?, ?)""",
        (checkpoint_id, run_id, ordinal, digest, digest),
    )
    return checkpoint_id


@pytest.fixture
def project():
    parent = Path(__file__).resolve().parents[3] / "data/mock/store"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="measurements-") as store:
        database = Database(store)
        with database.transaction(write=True, create=True) as connection:
            run_id = _run(database, connection, plan="train_then_evaluate")
            checkpoint = _checkpoint(database, connection, run_id, 1, b"Weights")
            connection.execute(
                "INSERT INTO components VALUES (?, 'data', 'data', 'fixture.Data', '{}')",
                (run_id,),
            )
            version = (run_id, "data", "recipe", '{"seed":0}', "{}")
            first_version = allocate_ids(connection, "versions", 2)
            connection.executemany(
                """INSERT INTO versions (commit_order, version_id, run_id, component_name, kind, recipe, criteria)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [(first_version, "data-v1", *version), (first_version + 1, "data-v2", *version)],
            )
            samples = [("data-v1", "first"), ("data-v1", "second"), ("data-v2", "first")]
            first_sample = allocate_ids(connection, "samples", len(samples))
            connection.executemany(
                "INSERT INTO samples (commit_order, version_id, sample_id, split) VALUES (?, ?, ?, 'test')",
                [(order, *sample) for order, sample in enumerate(samples, first_sample)],
            )
        try:
            yield database, run_id, checkpoint
        finally:
            shutdown(store)
            shutil.rmtree(store_work_directory(store), ignore_errors=True)


@pytest.mark.parametrize("values", [
    {"input_kind": "checkpoint"},
    {"input_kind": "checkpoint", "input_checkpoint_id": 0},
    {"input_kind": "checkpoint", "input_checkpoint_id": True},
    {"input_kind": "checkpoint", "input_checkpoint_id": 1, "input_version_id": "v"},
    {"input_kind": "prediction", "input_version_id": ""},
    {"input_kind": "prediction", "input_version_id": "v", "extra": None},
    {"input_kind": "measurement", "input_measurement_evaluation_id": 1},
    {"input_kind": "evaluation_blob", "input_blob_evaluation_id": 1},
    {"input_kind": "evaluation_blob", "input_blob_evaluation_id": True, "input_blob_name": "a"},
    {"input_kind": "evaluation_blob", "input_blob_evaluation_id": 1, "input_blob_name": ""},
    {"input_kind": "checkpoint", "input_checkpoint_id": 1, "input_blob_name": "a"},
    {"input_kind": "new-kind"},
])
def test_evaluation_input_requires_exactly_one_complete_reference(values):
    with pytest.raises(Error) as caught:
        normalize_input(values)
    assert caught.value.code == "invalid_request"


@pytest.mark.parametrize("kind", ["checkpoint", "prediction", "measurement", "evaluation_blob"])
def test_evaluate_records_the_stage_input_fields(project, kind):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        if kind == "checkpoint":
            inputs = checkpoint_input(checkpoint)
        elif kind == "prediction":
            inputs = normalize_input({"input_kind": kind, "input_version_id": "data-v1"})
        elif kind == "measurement":
            validation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
            call = start_evaluation_call(connection, run_id, "measure")
            record_measurement(connection, run_id, validation, "data-v1", "first", {"score": 0.5},
                               evaluation_call_id=call)
            inputs = normalize_input({
                "input_kind": kind, "input_measurement_evaluation_id": validation,
                "input_measurement_version_id": "data-v1", "input_measurement_sample_id": "first",
            })
        else:
            validation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
            call = start_evaluation_call(connection, run_id, "measure")
            record_evaluation_blob(database, connection, run_id, validation, "result", b"source",
                                   evaluation_call_id=call)
            inputs = normalize_input({
                "input_kind": kind, "input_blob_evaluation_id": validation, "input_blob_name": "result",
            })
        validate_input(database, connection, inputs)
        evaluation_run = _run(database, connection, plan="evaluate", inputs=inputs)
        with pytest.raises(Error) as caught:
            record_evaluation(database, connection, evaluation_run, -1, checkpoint_id=checkpoint)
        assert caught.value.code == "invalid_request"
        evaluation_id = record_evaluation(database, connection, evaluation_run, -1)
        assert record_evaluation(database, connection, evaluation_run, -1) == evaluation_id
        row = connection.execute("SELECT * FROM evaluations WHERE id = ?", (evaluation_id,)).fetchone()
        assert row["ordinal"] == -1
        assert {field: row[field] for field in INPUT_FIELDS} == inputs
        call = start_evaluation_call(connection, evaluation_run, "measure")
        record_measurement(connection, evaluation_run, evaluation_id, "data-v1", "first", 0.5,
                           evaluation_call_id=call)
        record_aggregate(connection, evaluation_run, evaluation_id, 1, 0.5,
                         [{"version_id": "data-v1", "sample_id": "first"}], evaluation_call_id=call)
        record_evaluation_blob(database, connection, evaluation_run, evaluation_id, "result", b"",
                               evaluation_call_id=call)


@pytest.mark.parametrize("values", [
    {"input_kind": "checkpoint", "input_checkpoint_id": 1000},
    {"input_kind": "prediction", "input_version_id": "absent"},
    {
        "input_kind": "measurement", "input_measurement_evaluation_id": 1000,
        "input_measurement_version_id": "data-v1", "input_measurement_sample_id": "first",
    },
    {"input_kind": "evaluation_blob", "input_blob_evaluation_id": 1000, "input_blob_name": "absent"},
])
def test_selected_evaluation_input_must_exist(project, values):
    database, _, _ = project
    with database.transaction() as connection, pytest.raises(Error) as caught:
        validate_input(database, connection, normalize_input(values))
    assert caught.value.code == "not_found"


def test_training_and_evaluation_can_share_one_evaluation(project):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        validation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        assert record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint) == validation
        train_call = start_evaluation_call(connection, run_id, "measure")
        record_measurement(connection, run_id, validation, "data-v1", "first", None,
                           evaluation_call_id=train_call)
        finish_evaluation_call(connection, run_id, train_call)
        connection.execute(
            "UPDATE stages SET state = 'succeeded' WHERE run_id = ? AND kind = 'train'", (run_id,),
        )
        _start_evaluation(connection, run_id, checkpoint_input(checkpoint))
        assert record_evaluation(database, connection, run_id, 1) == validation
        evaluation_call = start_evaluation_call(connection, run_id, "measure")
        record_measurement(connection, run_id, validation, "data-v1", "second", {"score": 1},
                           evaluation_call_id=evaluation_call)
        assert connection.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1


def test_training_requires_its_own_checkpoint_with_retained_state(project):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        foreign_run = _run(database, connection)
        foreign_checkpoint = _checkpoint(database, connection, foreign_run, 1, b"Wrong weights")
        for candidate, code in (
            (None, "invalid_request"), (foreign_checkpoint, "invalid_request"), (1000, "not_found"),
        ):
            with pytest.raises(Error) as caught:
                record_evaluation(database, connection, run_id, 1, checkpoint_id=candidate)
            assert caught.value.code == code
        validation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        connection.execute("UPDATE checkpoints SET state_digest = NULL WHERE id = ?", (checkpoint,))
        with pytest.raises(Error) as caught:
            record_evaluation(database, connection, run_id, 2, checkpoint_id=checkpoint)
        assert caught.value.code == "invalid_request"
        assert record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint) == validation
        assert connection.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1


@pytest.mark.parametrize("bad_content", [None, b"Edited outside Store"])
def test_evaluation_checkpoint_state_is_verified(project, bad_content):
    database, run_id, checkpoint = project
    with database.transaction() as connection:
        digest = connection.execute("SELECT state_digest FROM checkpoints WHERE id = ?", (checkpoint,)).fetchone()[0]
    blob = database.root / "blobs" / digest
    if bad_content is None:
        blob.unlink()
    else:
        blob.write_bytes(bad_content)
    with pytest.raises(Error) as caught, database.transaction(write=True) as connection:
        record_evaluation(database, connection, run_id, 0, checkpoint_id=checkpoint)
    assert caught.value.code == "invalid_store"


def test_same_evaluation_ordinal_rejects_different_input(project):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        later = _checkpoint(database, connection, run_id, 2, b"Later weights")
        evaluation = record_evaluation(database, connection, run_id, 0, checkpoint_id=checkpoint)
        with pytest.raises(Error) as caught:
            record_evaluation(database, connection, run_id, 0, checkpoint_id=later)
        assert caught.value.code == "invalid_request"
        connection.execute(
            "UPDATE stages SET state = 'succeeded' WHERE run_id = ? AND kind = 'train'", (run_id,),
        )
        _start_evaluation(connection, run_id, checkpoint_input(later))
        with pytest.raises(Error) as caught:
            record_evaluation(database, connection, run_id, 0)
        assert caught.value.code == "invalid_request"
        assert record_evaluation(database, connection, run_id, 2) != evaluation


def test_measurements_compare_canonical_values_and_reference_existing_samples(project):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        evaluation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        call = start_evaluation_call(connection, run_id, "measure")
        record_measurement(connection, run_id, evaluation, "data-v1", "first", {"z": [None], "a": 1},
                           evaluation_call_id=call)
        record_measurement(connection, run_id, evaluation, "data-v1", "first", {"a": 1, "z": [None]},
                           evaluation_call_id=call)
        with pytest.raises(Error) as caught:
            record_measurement(connection, run_id, evaluation, "data-v1", "first", {"a": 1.0, "z": [None]},
                               evaluation_call_id=call)
        assert caught.value.code == "invalid_request"
        with pytest.raises(Error) as caught:
            record_measurement(connection, run_id, evaluation, "data-v1", "second", float("nan"),
                               evaluation_call_id=call)
        assert caught.value.code == "invalid_request"
        with pytest.raises(Error) as caught:
            record_measurement(connection, run_id, evaluation, "data-v1", "missing", None,
                               evaluation_call_id=call)
        assert caught.value.code == "not_found"
        assert [tuple(row) for row in connection.execute("SELECT sample_id, value FROM measurements")] == [
            ("first", '{"a":1,"z":[null]}'),
        ]


def test_aggregate_inputs_are_sorted_for_replay(project, monkeypatch):
    monkeypatch.setattr("automl.experiment.measurement._REFERENCE_BATCH_SIZE", 2)
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        evaluation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        call = start_evaluation_call(connection, run_id, "measure")
        references = [("data-v2", "first"), ("data-v1", "second"), ("data-v1", "first")]
        for version_id, sample_id in references:
            record_measurement(connection, run_id, evaluation, version_id, sample_id, 1,
                               evaluation_call_id=call)
        inputs = [{"version_id": version_id, "sample_id": sample_id} for version_id, sample_id in references]
        record_aggregate(connection, run_id, evaluation, -2, {"mean": 1}, inputs, evaluation_call_id=call)
        record_aggregate(connection, run_id, evaluation, -2, {"mean": 1}, inputs[::-1], evaluation_call_id=call)
        for value, changed in (({"mean": 1.0}, inputs), ({"mean": 1}, inputs[:2])):
            with pytest.raises(Error) as caught:
                record_aggregate(connection, run_id, evaluation, -2, value, changed, evaluation_call_id=call)
            assert caught.value.code == "invalid_request"
        record_aggregate(connection, run_id, evaluation, -1, None, [], evaluation_call_id=call)
        assert [
            tuple(row) for row in connection.execute(
                "SELECT version_id, sample_id FROM aggregate_inputs ORDER BY version_id, sample_id",
            )
        ] == sorted(references)
        assert [
            tuple(row) for row in connection.execute("SELECT ordinal, value FROM aggregates ORDER BY ordinal")
        ] == [(-2, '{"mean":1}'), (-1, "null")]


def test_aggregate_inputs_must_be_distinct_and_exist(project):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        source = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        evaluation = record_evaluation(database, connection, run_id, 2, checkpoint_id=checkpoint)
        call = start_evaluation_call(connection, run_id, "measure")
        record_measurement(connection, run_id, source, "data-v1", "first", 1, evaluation_call_id=call)
        reference = {"version_id": "data-v1", "sample_id": "first"}
        for inputs, code in (
            ([reference], "not_found"),
            ([reference, reference], "invalid_request"),
            ([dict(reference, evaluation_id=True)], "invalid_request"),
            ([dict(reference, evaluation_id=1000)], "not_found"),
            (reference, "invalid_request"),
        ):
            with pytest.raises(Error) as caught:
                record_aggregate(connection, run_id, evaluation, 2, None, inputs, evaluation_call_id=call)
            assert caught.value.code == code
        assert connection.execute("SELECT COUNT(*) FROM aggregates").fetchone()[0] == 0


def test_aggregate_checks_missing_inputs_in_reference_order(project):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        source = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        target = record_evaluation(database, connection, run_id, 2, checkpoint_id=checkpoint)
        call = start_evaluation_call(connection, run_id, "measure")
        record_measurement(connection, run_id, source, "data-v1", "first", 1, evaluation_call_id=call)
        inputs = [
            {"evaluation_id": target, "version_id": "data-v1", "sample_id": "first"},
            {"evaluation_id": source, "version_id": "data-v1", "sample_id": "first"},
            {"evaluation_id": source, "version_id": "data-v1", "sample_id": "second"},
        ]
        with pytest.raises(Error, match=f"Evaluation {source} has no measurement for sample 'second'") as caught:
            record_aggregate(connection, run_id, target, 1, None, inputs, evaluation_call_id=call)
        assert caught.value.code == "not_found"
        assert connection.execute("SELECT COUNT(*) FROM aggregates").fetchone()[0] == 0


def test_named_evaluation_blobs_retain_checkpoint_content(project):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        evaluation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        later = record_evaluation(database, connection, run_id, 2, checkpoint_id=checkpoint)
        call = start_evaluation_call(connection, run_id, "measure")
        digest = record_evaluation_blob(database, connection, run_id, evaluation, "weights", b"Weights",
                                        evaluation_call_id=call)
        assert record_evaluation_blob(database, connection, run_id, evaluation, "weights", b"Weights",
                                      evaluation_call_id=call) == digest
        assert record_evaluation_blob(database, connection, run_id, evaluation, "second name", b"Weights",
                                      evaluation_call_id=call) == digest
        assert record_evaluation_blob(database, connection, run_id, later, "weights", b"other evaluation",
                                      evaluation_call_id=call) != digest
        for name, value in (("weights", b"Different weights"), ("", b"bytes"), ("text", "not bytes")):
            with pytest.raises(Error) as caught:
                record_evaluation_blob(database, connection, run_id, evaluation, name, value,
                                       evaluation_call_id=call)
            assert caught.value.code == "invalid_request"
        assert connection.execute("SELECT COUNT(*) FROM evaluation_blobs").fetchone()[0] == 3
        connection.execute("UPDATE checkpoints SET state_digest = NULL WHERE id = ?", (checkpoint,))
    database.collect_blob(digest)
    assert database.read_blob(digest) == b"Weights"


@pytest.mark.parametrize("operation,arguments", [
    (record_measurement, ("data-v1", "first", None)),
    (record_aggregate, (1, None, [])),
    (record_evaluation_blob, ("blob", b"")),
])
def test_evaluation_callbacks_require_an_owned_evaluation_and_an_open_call(project, operation, arguments):
    database, run_id, checkpoint = project
    with database.transaction(write=True) as connection:
        evaluation = record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        foreign = _run(database, connection)
        call = start_evaluation_call(connection, run_id, "measure")
        foreign_call = start_evaluation_call(connection, foreign, "measure")
        connection_args = (database, connection) if operation is record_evaluation_blob else (connection,)
        for current_run, evaluation_id, call_id, code in (
            (foreign, evaluation, foreign_call, "invalid_request"),
            (run_id, evaluation, foreign_call, "invalid_request"),
            (run_id, evaluation, None, "invalid_request"),
            (run_id, 1000, call, "not_found"),
        ):
            with pytest.raises(Error) as caught:
                operation(*connection_args, current_run, evaluation_id, *arguments, evaluation_call_id=call_id)
            assert caught.value.code == code
        finish_evaluation_call(connection, run_id, call)
        with pytest.raises(Error) as caught:
            operation(*connection_args, run_id, evaluation, *arguments, evaluation_call_id=call)
        assert caught.value.code == "invalid_request"
        call = start_evaluation_call(connection, run_id, "measure")
        connection.execute("UPDATE stages SET state = 'succeeded' WHERE run_id = ?", (run_id,))
        with pytest.raises(Error) as caught:
            operation(*connection_args, run_id, evaluation, *arguments, evaluation_call_id=call)
        assert caught.value.code == "invalid_request"
        with pytest.raises(Error) as caught:
            record_evaluation(database, connection, run_id, 1, checkpoint_id=checkpoint)
        assert caught.value.code == "invalid_request"


_PREDICTION_EVALUATOR = """
from automl import runtime


class Data:
    def __init__(self, settings):
        pass


class Evaluator:
    def __init__(self, settings):
        self.weight = settings["weight"]

    def evaluate(self, components):
        source = runtime.evaluation_input()
        if source["input_kind"] == "prediction":
            version_id = source["input_version_id"]
            version = runtime.read("version", version_id=version_id)
            assert version.blobs == {}
            (row,) = version.payload["samples"]
            sample_id = row["sample_id"]
            sample = runtime.read("sample", version_id=version_id, sample_id=sample_id)
            score = int(sample.blobs[row["digest"]].decode("utf-8"))
        else:
            assert source["input_kind"] == "measurement"
            version_id = source["input_measurement_version_id"]
            sample_id = source["input_measurement_sample_id"]
            measurement = runtime.read(
                "measurement", evaluation_id=source["input_measurement_evaluation_id"],
                version_id=version_id, sample_id=sample_id,
            )
            score = measurement.payload["value"]["score"]
        score *= self.weight
        evaluation_id = runtime.record_evaluation(-1)
        assert runtime.record_evaluation(-1) == evaluation_id
        runtime.record_measurement(evaluation_id, version_id, sample_id, {"score": score})
        runtime.record_aggregate(
            evaluation_id, 1, score, [{"version_id": version_id, "sample_id": sample_id}],
        )
        runtime.record_evaluation_blob(evaluation_id, "report", str(score).encode("ascii"))
"""


@pytest.fixture
def prediction_project():
    mock = Path(__file__).resolve().parents[3] / "data/mock"
    for area in ("store", "work"):
        (mock / area).mkdir(parents=True, exist_ok=True)
    with (TemporaryDirectory(dir=mock / "store", prefix="prediction-flow-") as store,
          TemporaryDirectory(dir=mock / "work", prefix="prediction-flow-") as workspace):
        root = Path(workspace)
        (root / "src").mkdir()
        (root / "src/prediction_flow.py").write_text(_PREDICTION_EVALUATOR, encoding="utf-8")
        try:
            yield Path(store), root
        finally:
            shutdown(store)
            work = store_work_directory(store)
            if work.exists():
                shutil.rmtree(work)


def test_external_prediction_can_be_measured_then_used_as_a_measurement_input(prediction_project):
    from automl.experiment import Store

    store, root = prediction_project
    writer = Store(store)
    reader = Store(store, read_only=True)
    prediction = {
        "component_name": "data", "version_id": "predictions", "sample_id": "one",
        "split": "test", "content": b"21",
    }
    prediction_input = normalize_input({"input_kind": "prediction", "input_version_id": "predictions"})
    reference = {"version_id": "predictions", "sample_id": "one"}

    def evaluate(request, weight, expected_input, expected_score, **fields):
        run_id = writer.start(
            request_id=request, project_root=root, plan="evaluate",
            components=[
                {"name": "data", "role": "data", "class_name": "prediction_flow.Data", "settings": {}},
                {
                    "name": "measure", "role": "evaluator", "class_name": "prediction_flow.Evaluator",
                    "settings": {"weight": weight},
                },
            ],
            **fields,
        ).payload["run_id"]
        status = writer.wait(request_id=request + "-wait", run_id=run_id, timeout=15).payload
        assert status["state"] == "succeeded", status
        (stage,) = reader.read(record="run", run_id=run_id).payload["stages"]
        assert {field: stage[field] for field in INPUT_FIELDS} == expected_input
        evaluations = reader.read(record="evaluations", run_id=run_id)
        assert evaluations.blobs == {}
        (row,) = evaluations.payload["evaluations"]
        assert row["ordinal"] == -1
        assert {field: row[field] for field in INPUT_FIELDS} == expected_input
        evaluation_id = row["evaluation_id"]
        (call,) = reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"]
        assert (call["component_name"], call["outcome"]) == ("measure", "returned")
        registered = {"evaluation_id": evaluation_id, "evaluation_call_id": call["evaluation_call_id"]}
        result = reader.read(record="evaluation", evaluation_id=evaluation_id)
        assert result.blobs == {}
        assert result.payload["measurements"] == [{
            **registered, **reference, "value": {"score": expected_score},
        }]
        assert result.payload["aggregates"] == [{
            **registered, "ordinal": 1, "value": expected_score,
            "aggregate_inputs": [{
                "evaluation_id": evaluation_id, "ordinal": 1,
                "measurement_evaluation_id": evaluation_id, **reference,
            }],
        }]
        content = str(expected_score).encode("ascii")
        digest = sha256(content).hexdigest()
        assert result.payload["evaluation_blobs"] == [{
            **registered, "name": "report", "digest": digest,
        }]
        blob = reader.read(record="evaluation_blob", evaluation_id=evaluation_id, name="report")
        assert blob.blobs == {digest: content}
        return evaluation_id

    first = evaluate("import-and-score", 1, prediction_input, 21, prediction=prediction)
    measurement_input = normalize_input({
        "input_kind": "measurement", "input_measurement_evaluation_id": first,
        "input_measurement_version_id": "predictions", "input_measurement_sample_id": "one",
    })
    second = evaluate("derive-score", 2, measurement_input, 42, evaluation_input=measurement_input)
    assert second > first
    version = reader.read(record="version", version_id="predictions")
    assert version.payload["kind"] == "bytes"
    assert version.blobs == {}
    assert len(version.payload["samples"]) == 1
    sample = reader.read(record="sample", **reference)
    assert sample.blobs == {sha256(b"21").hexdigest(): b"21"}
