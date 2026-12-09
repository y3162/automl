"""Exercise the Store read contract over independently seeded fact records."""

from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Error, Store
from automl.experiment.database import Database
from automl.experiment.db_result import allocate_ids
from automl.experiment.manager import shutdown
from automl.experiment.records import normalize_read
from automl.experiment.values import digest_bytes, json_text
from automl.paths import store_work_directory


_AT = "2026-12-03T00:00:00Z"
_BODY = "判断  α\n\n { \"value\": 1.0 }\n"
_SOURCE = b"source archive"
_STATE = b"checkpoint bytes"
_SHARED = b"checkpoint and sample bytes"
_WAVEFORM = b"\x00\xff\x01"
_EXTERNAL_CORPORA = [{"corpus_id": "source", "path": "data/source"}]


def _insert(conn, table, **fields):
    columns = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    return conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", tuple(fields.values()))


def _append(conn, table, **fields):
    _insert(conn, table, commit_order=allocate_ids(conn, table), **fields)


def _seed_run(conn, source):
    arguments = {"prediction": None, "evaluation_input": None, "external_corpora": _EXTERNAL_CORPORA}
    for run_id in (1, 2, 3):
        _insert(conn, "requests", request_id=f"start-{run_id}", operation="start",
                arguments=json_text(arguments), result=json_text({"run_id": run_id}))
    _insert(conn, "runs", id=1, launch_id="1" * 32, start_request_id="start-1",
            plan="train_then_evaluate", state="failed", accepted_at=_AT, finished_at=_AT, source_digest=source)
    _insert(conn, "runs", id=2, launch_id="2" * 32, start_request_id="start-2",
            plan="future_plan", state="future_state", accepted_at=_AT, origin_run_id=1, source_digest=source)
    _insert(conn, "runs", id=3, launch_id="3" * 32, start_request_id="start-3",
            plan="train", state="succeeded", accepted_at=_AT, finished_at=_AT, source_digest=source,
            link_kind="initialization")
    for name, role in [("Ω", "model"), ("data", "data"), ("alpha", "model"), ("score", "evaluator")]:
        _insert(conn, "components", run_id=1, name=name, role=role,
                class_name="fixture:Component", settings="{}")
    for name in ("Ω", "alpha"):
        _insert(conn, "components", run_id=3, name=name, role="model",
                class_name="fixture:Component", settings="{}")
    for distribution in ("Ωtools", "alpha"):
        _insert(conn, "packages", run_id=1, distribution=distribution, version="1")
    for kind, state, reason in [
        ("prepare", "future_state", None),
        ("evaluate", "failed", "null"),
        ("inspect", "succeeded", None),
        ("train", "succeeded", None),
    ]:
        _insert(conn, "stages", run_id=1, kind=kind, state=state, reason=reason)


def _seed_versions(conn, shared):
    _append(conn, "versions", version_id="z-bytes", run_id=1, component_name="data", kind="bytes")
    for sample_id, digest in [("zeta", shared), ("b", shared)]:
        _append(conn, "samples", version_id="z-bytes", sample_id=sample_id, split="test", digest=digest)
    _append(conn, "versions", version_id="a-recipe", run_id=1, component_name="data", kind="recipe",
            recipe=json_text({"seed": 3, "rule": "synth"}), criteria="null")
    _insert(conn, "version_inputs", version_id="a-recipe", ordinal=5,
            kind="corpus", corpus_id="source", corpus_digest="0" * 64)
    _insert(conn, "version_inputs", version_id="a-recipe", ordinal=-3,
            kind="version", input_version_id="z-bytes")
    for sample_id in ("β", "z", "a"):
        _append(conn, "samples", version_id="a-recipe", sample_id=sample_id, split="test")
    for ordinal, source_sample in [(5, "β"), (5, "a"), (-3, "b")]:
        _append(conn, "sample_inputs", version_id="a-recipe", sample_id="a",
                input_ordinal=ordinal, external_sample_id=source_sample)


def _seed_checkpoints(conn, state, shared):
    _insert(conn, "checkpoints", id=1, run_id=1, ordinal=8, progress="null",
            original_state_digest=state, state_digest=state)
    _insert(conn, "checkpoints", id=2, run_id=1, ordinal=-1,
            original_state_digest=shared, state_digest=shared)
    for name, checkpoint in [("Ω", 2), ("alpha", 2), ("alpha", 1)]:
        _insert(conn, "initialization_inputs", run_id=3, component_name=name, checkpoint_id=checkpoint)
    for process in (2, 0):
        _insert(conn, "checkpoint_extents", checkpoint_id=1, process=process, end_position=1)
    for process, position in [(2, 1), (0, 1), (2, 2), (0, 2)]:
        _append(conn, "usages", run_id=1, process=process, position=position, version_id="a-recipe",
                sample_id="a", conditions=json_text({"position": position}))


def _seed_evaluations(conn, waveform):
    _insert(conn, "evaluation_calls", id=1, run_id=1, stage="evaluate", component_name="score",
            started_at=_AT, finished_at=_AT, outcome="returned")
    _insert(conn, "evaluations", id=1, run_id=1, ordinal=8, input_kind="checkpoint",
            input_checkpoint_id=1)
    for version_id, sample_id, value in [
        ("z-bytes", "b", "[1,1.0]"),
        ("a-recipe", "z", "null"),
        ("a-recipe", "a", "42"),
    ]:
        _append(conn, "measurements", evaluation_id=1, version_id=version_id,
                sample_id=sample_id, value=value, evaluation_call_id=1)
    _insert(conn, "evaluations", id=2, run_id=1, ordinal=-2, input_kind="measurement",
            input_measurement_evaluation_id=1, input_measurement_version_id="z-bytes",
            input_measurement_sample_id="b")
    for ordinal in (11, -2):
        _append(conn, "aggregates", evaluation_id=1, ordinal=ordinal, value="null", evaluation_call_id=1)
    for version_id, sample_id in [("z-bytes", "b"), ("a-recipe", "z"), ("a-recipe", "a")]:
        _append(conn, "aggregate_inputs", evaluation_id=1, ordinal=11, measurement_evaluation_id=1,
                version_id=version_id, sample_id=sample_id)
    for name in ("β/audio", "a/audio"):
        _append(conn, "evaluation_blobs", evaluation_id=1, name=name, digest=waveform, evaluation_call_id=1)
    conn.execute("UPDATE stages SET input_kind='checkpoint', input_checkpoint_id=1 "
                 "WHERE run_id=1 AND kind='evaluate'")


def _seed_judgments(conn):
    for judgment_id, body, corrects_id in [(1, _BODY, None), (2, "訂正", 1)]:
        request_id = f"judge-{judgment_id}"
        _insert(conn, "requests", request_id=request_id, operation="judge", arguments="{}",
                result=json_text({"judgment_id": judgment_id}))
        _insert(conn, "judgments", id=judgment_id, body=body,
                corrects_id=corrects_id, request_id=request_id)
    for kind, target in [("run", 2), ("future_kind", 7), ("run", 1), ("checkpoint", 1)]:
        _insert(conn, "judgment_evidence", judgment_id=1, kind=kind, target_id=target)


@pytest.fixture
def fact_store():
    store_parent = Path(__file__).resolve().parents[3] / "data/mock/store"
    store_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=store_parent, prefix="read-contract-") as directory:
        database = Database(directory)
        try:
            with database.transaction(write=True, create=True) as conn:
                source = database.put_blob(conn, _SOURCE)
                state = database.put_blob(conn, _STATE)
                shared = database.put_blob(conn, _SHARED)
                empty = database.put_blob(conn, b"")
                waveform = database.put_blob(conn, _WAVEFORM)
                _seed_run(conn, source)
                _seed_versions(conn, shared)
                _seed_checkpoints(conn, state, shared)
                _seed_evaluations(conn, waveform)
                _insert(conn, "logs", id=1, run_id=1, name="stdout", digest=waveform)
                _insert(conn, "logs", id=2, run_id=1, name="stderr", digest=empty)
                _seed_judgments(conn)
            yield database
        finally:
            shutdown(database.root)
            rmtree(store_work_directory(database.root), ignore_errors=True)


@pytest.fixture
def reader(fact_store):
    return Store(fact_store.root, read_only=True)


def test_read_run_has_source_and_ordered_children(reader):
    result = reader.read(record="run", run_id=1)
    assert result.blobs == {digest_bytes(_SOURCE): _SOURCE}
    run = result.payload
    assert run["run_id"] == 1
    assert run["source_digest"] == digest_bytes(_SOURCE)
    assert run["origin_run_id"] is None
    assert run["finished_at"] == _AT
    assert [row["kind"] for row in run["stages"]] == ["train", "evaluate", "inspect", "prepare"]
    train, evaluation, _, future = run["stages"]
    assert "reason" not in train
    assert train["input_kind"] is None
    assert future["state"] == "future_state"
    assert evaluation == {
        "run_id": 1, "kind": "evaluate", "state": "failed", "reason": None,
        "input_kind": "checkpoint", "input_checkpoint_id": 1, "input_version_id": None,
        "input_measurement_evaluation_id": None, "input_measurement_version_id": None,
        "input_measurement_sample_id": None,
        "input_blob_evaluation_id": None, "input_blob_name": None,
    }
    assert [row["name"] for row in run["components"]] == ["alpha", "data", "score", "Ω"]
    assert run["components"][0]["settings"] == {}
    assert run["initialization_inputs"] == []
    assert run["external_corpora"] == _EXTERNAL_CORPORA
    assert run["accepted_evaluation_input"] is None
    initialized = reader.read(record="run", run_id=3).payload
    assert initialized["initialization_inputs"] == [
        {"run_id": 3, "component_name": "alpha", "checkpoint_id": 1},
        {"run_id": 3, "component_name": "alpha", "checkpoint_id": 2},
        {"run_id": 3, "component_name": "Ω", "checkpoint_id": 2},
    ]
    assert [row["distribution"] for row in run["packages"]] == ["alpha", "Ωtools"]
    runs = reader.read(record="runs")
    assert runs.blobs == {}
    assert set(runs.payload) == {"runs"}
    assert [row["run_id"] for row in runs.payload["runs"]] == [1, 2, 3]
    first, second, _ = runs.payload["runs"]
    detail_fields = {"stages", "components", "initialization_inputs", "packages", "external_corpora",
                     "accepted_evaluation_input", "environment_observations"}
    assert first == {name: value for name, value in run.items() if name not in detail_fields}
    assert second["state"] == "future_state"
    assert second["plan"] == "future_plan"
    assert second["finished_at"] is None


def test_read_checkpoint_and_usage_lists_follow_commit_order(reader):
    stored = reader.read(record="checkpoint", checkpoint_id=1)
    state = digest_bytes(_STATE)
    assert stored.blobs == {state: _STATE}
    assert stored.payload == {
        "checkpoint_id": 1, "run_id": 1, "ordinal": 8, "progress": None,
        "original_state_digest": state, "state_digest": state,
        "checkpoint_extents": [
            {"checkpoint_id": 1, "process": 0, "end_position": 1},
            {"checkpoint_id": 1, "process": 2, "end_position": 1},
        ],
    }
    checkpoints = reader.read(record="checkpoints", run_id=1)
    assert checkpoints.blobs == {}
    first, second = checkpoints.payload["checkpoints"]
    assert first == {name: value for name, value in stored.payload.items() if name != "checkpoint_extents"}
    assert second["ordinal"] == -1
    assert "progress" not in second
    usages = reader.read(record="usages", run_id=1)
    assert usages.blobs == {}
    assert [(row["process"], row["position"]) for row in usages.payload["usages"]] == [
        (2, 1), (0, 1), (2, 2), (0, 2),
    ]
    use = reader.read(record="usage", run_id=1, process=2, position=2)
    assert use.payload == {
        "run_id": 1, "process": 2, "position": 2, "version_id": "a-recipe",
        "sample_id": "a", "conditions": {"position": 2},
    }
    assert use.blobs == {}


def test_read_version_and_sample_distinguish_metadata_and_bytes(reader):
    versions = reader.read(record="versions")
    assert versions.blobs == {}
    assert [row["version_id"] for row in versions.payload["versions"]] == ["z-bytes", "a-recipe"]
    byte_row, recipe_row = versions.payload["versions"]
    assert "recipe" not in byte_row
    assert "criteria" not in byte_row
    assert recipe_row["recipe"] == {"seed": 3, "rule": "synth"}
    assert recipe_row["criteria"] is None
    version = reader.read(record="version", version_id="a-recipe")
    assert version.blobs == {}
    assert version.payload["version_inputs"] == [
        {"version_id": "a-recipe", "ordinal": -3, "kind": "version",
         "input_version_id": "z-bytes", "corpus_id": None, "corpus_digest": None},
        {"version_id": "a-recipe", "ordinal": 5, "kind": "corpus", "input_version_id": None,
         "corpus_id": "source", "corpus_digest": "0" * 64},
    ]
    first, second, third = version.payload["samples"]
    assert [row["sample_id"] for row in (first, second, third)] == ["a", "z", "β"]
    assert second["sample_inputs"] == third["sample_inputs"] == []
    assert [(row["input_ordinal"], row["external_sample_id"]) for row in first["sample_inputs"]] == [
        (-3, "b"), (5, "a"), (5, "β"),
    ]
    sample = reader.read(record="sample", version_id="a-recipe", sample_id="a")
    assert sample.payload == first
    assert sample.payload["digest"] is None
    assert sample.blobs == {}
    byte_version = reader.read(record="version", version_id="z-bytes")
    assert byte_version.blobs == {}
    assert byte_version.payload["version_inputs"] == []
    byte_sample = reader.read(record="sample", version_id="z-bytes", sample_id="b")
    assert byte_sample.payload == byte_version.payload["samples"][0]
    assert byte_sample.blobs == {digest_bytes(_SHARED): _SHARED}


def test_read_evaluations_keep_measurement_references_and_named_bytes(reader):
    entries = reader.read(record="evaluations", run_id=1)
    assert entries.blobs == {}
    first, second = entries.payload["evaluations"]
    assert first["evaluation_id"] == 1 and first["ordinal"] == 8
    assert second["evaluation_id"] == 2 and second["ordinal"] == -2
    assert second["input_kind"] == "measurement"
    assert second["input_measurement_evaluation_id"] == 1
    assert second["input_measurement_version_id"] == "z-bytes"
    assert second["input_measurement_sample_id"] == "b"
    evaluation = reader.read(record="evaluation", evaluation_id=1)
    assert evaluation.blobs == {}
    assert [(row["version_id"], row["sample_id"]) for row in evaluation.payload["measurements"]] == [
        ("a-recipe", "a"), ("a-recipe", "z"), ("z-bytes", "b"),
    ]
    assert evaluation.payload["measurements"][1]["value"] is None
    measurement = reader.read(record="measurement", evaluation_id=1, version_id="z-bytes", sample_id="b")
    assert measurement.blobs == {}
    assert measurement.payload == evaluation.payload["measurements"][2]
    assert [type(item) for item in measurement.payload["value"]] == [int, float]
    assert measurement.payload["evaluation_call_id"] == 1
    lower, higher = evaluation.payload["aggregates"]
    assert lower["ordinal"] == -2
    assert lower["value"] is None
    assert lower["aggregate_inputs"] == []
    assert higher["evaluation_call_id"] == 1
    assert [(row["measurement_evaluation_id"], row["version_id"], row["sample_id"])
            for row in higher["aggregate_inputs"]] == [
        (1, "a-recipe", "a"), (1, "a-recipe", "z"), (1, "z-bytes", "b"),
    ]
    assert [row["name"] for row in evaluation.payload["evaluation_blobs"]] == ["a/audio", "β/audio"]
    blob = reader.read(record="evaluation_blob", evaluation_id=1, name="β/audio")
    assert blob.payload == evaluation.payload["evaluation_blobs"][1]
    assert blob.blobs == {digest_bytes(_WAVEFORM): _WAVEFORM}
    assert blob.payload["evaluation_call_id"] == 1


def test_read_logs_and_judgments_have_distinct_id_ordered_lists(reader):
    logs = reader.read(record="logs", run_id=1)
    assert logs.blobs == {}
    assert [row["name"] for row in logs.payload["logs"]] == ["stdout", "stderr"]
    item = reader.read(record="log", log_id=2)
    assert item.payload == logs.payload["logs"][1]
    assert item.blobs == {digest_bytes(b""): b""}
    judgments = reader.read(record="judgments")
    assert judgments.blobs == {}
    assert judgments.payload["judgments"] == [
        {"judgment_id": 1, "body": _BODY, "corrects_id": None, "request_id": "judge-1"},
        {"judgment_id": 2, "body": "訂正", "corrects_id": 1, "request_id": "judge-2"},
    ]
    first = reader.read(record="judgment", judgment_id=1)
    assert first.blobs == {}
    assert first.payload == {
        **judgments.payload["judgments"][0],
        "judgment_evidence": [
            {"judgment_id": 1, "kind": "checkpoint", "target_id": 1},
            {"judgment_id": 1, "kind": "future_kind", "target_id": 7},
            {"judgment_id": 1, "kind": "run", "target_id": 1},
            {"judgment_id": 1, "kind": "run", "target_id": 2},
        ],
    }


@pytest.mark.parametrize("record", ["checkpoints", "usages", "evaluations", "logs"])
def test_read_empty_list_belongs_to_an_existing_run(reader, record):
    result = reader.read(record=record, run_id=2)
    assert result.payload == {record: []}
    assert result.blobs == {}
    with pytest.raises(Error) as missing:
        reader.read(record=record, run_id=99)
    assert missing.value.code == "not_found"


@pytest.mark.parametrize(("record", "selectors"), [
    ("run", {"run_id": 99}),
    ("checkpoint", {"checkpoint_id": 99}),
    ("version", {"version_id": "missing"}),
    ("sample", {"version_id": "a-recipe", "sample_id": "missing"}),
    ("evaluation", {"evaluation_id": 99}),
    ("evaluation_blob", {"evaluation_id": 1, "name": "missing"}),
    ("measurement", {"evaluation_id": 1, "version_id": "a-recipe", "sample_id": "β"}),
    ("usage", {"run_id": 1, "process": 2, "position": 3}),
    ("log", {"log_id": 99}),
    ("judgment", {"judgment_id": 99}),
])
def test_read_missing_record_has_not_found_code(reader, record, selectors):
    with pytest.raises(Error) as missing:
        reader.read(record=record, **selectors)
    assert missing.value.code == "not_found"


@pytest.mark.parametrize("fields", [
    {},
    {"record": "events"},
    {"record": []},
    {"record": "runs", "run_id": 1},
    {"record": "checkpoints"},
    {"record": "run", "run_id": 2 ** 63},
    {"record": "run", "run_id": True},
    {"record": "run", "run_id": 1.0},
    {"record": "checkpoint", "checkpoint_id": 0},
    {"record": "version", "version_id": ""},
    {"record": "sample", "version_id": "a", "sample_id": None},
    {"record": "log", "run_id": 1, "name": "stdout"},
    {"record": "evaluation_blob", "evaluation_id": 1, "name": ""},
    {"record": "usage", "run_id": 1, "process": -1, "position": 1},
    {"record": "usage", "run_id": 1, "process": 0, "position": 0},
])
def test_read_rejects_unknown_or_malformed_selectors(fields):
    with pytest.raises(Error) as rejected:
        normalize_read(**fields)
    assert rejected.value.code == "invalid_request"


@pytest.mark.parametrize(("checkpoint_id", "state", "shared"), [(1, _STATE, False), (2, _SHARED, True)])
def test_read_replay_keeps_receipt_but_checks_current_blob_retention(fact_store, reader,
                                                               checkpoint_id, state, shared):
    writer = Store(fact_store.root)
    query = {"record": "checkpoint", "checkpoint_id": checkpoint_id}
    request = writer.read(request_id="saved-read", **query)
    digest = digest_bytes(state)
    assert request.blobs == {digest: state}
    writer.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)

    replay = writer.read(request_id="saved-read", **query)
    assert replay.payload == request.payload
    assert replay.blobs == {digest: state if shared else None}
    assert (fact_store.root / "blobs" / digest).is_file() == shared

    # The observer uses the current record even when given the persisted read's ID.
    current = reader.read(request_id="saved-read", **query)
    assert current.payload == {**request.payload, "state_digest": None}
    assert current.blobs == {}
    fresh = writer.read(request_id="fresh-read", **query)
    assert fresh.payload == current.payload
    assert fresh.blobs == current.blobs
    with fact_store.transaction() as conn:
        receipt = conn.execute("SELECT arguments, result FROM requests WHERE request_id='saved-read'").fetchone()
    assert receipt["arguments"] == json_text(query)
    assert receipt["result"] == json_text(request.payload)


@pytest.mark.parametrize("corruption", ["missing", "different"])
def test_read_verifies_blobs_on_initial_request_and_replay(fact_store, reader, corruption):
    writer = Store(fact_store.root)
    query = {"record": "evaluation_blob", "evaluation_id": 1, "name": "a/audio"}
    result = writer.read(request_id="original", **query)
    assert result.blobs == {digest_bytes(_WAVEFORM): _WAVEFORM}
    path = fact_store.root / "blobs" / digest_bytes(_WAVEFORM)
    if corruption == "missing":
        path.unlink()
    else:
        path.write_bytes(b"changed")
    for request_id in ("original", "rejected"):
        with pytest.raises(Error) as rejected:
            writer.read(request_id=request_id, **query)
        assert rejected.value.code == "invalid_store"
    assert reader.read(record="evaluation", evaluation_id=1).blobs == {}
    assert reader.read(record="logs", run_id=1).blobs == {}
    with fact_store.transaction() as conn:
        assert conn.execute("SELECT 1 FROM requests WHERE request_id='rejected'").fetchone() is None
