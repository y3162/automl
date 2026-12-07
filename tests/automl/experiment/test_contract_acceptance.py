"""Start acceptance through the public API and its detached writer."""

import fcntl
import hashlib
import json
import shutil
import sqlite3
import time
import zipfile
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Error, Store, lifecycle
from automl.experiment.database import Database
from automl.paths import store_work_directory


_COMPONENT_SOURCE = """
from hashlib import sha256
import time
from automl import runtime


def hold():
    deadline = time.monotonic() + 30
    while not runtime.stop_requested() and time.monotonic() < deadline:
        time.sleep(0.01)
    if runtime.stop_requested():
        raise runtime.Interrupted()
    raise RuntimeError("test did not stop the run")


class Object:
    def __init__(self, settings):
        pass


class InvalidConstructor:
    def __init__(self):
        pass


class Train:
    def __init__(self, settings):
        self.settings = settings

    def run(self, components):
        link = runtime.link()
        if link:
            if link["link_kind"] == "initialization":
                checkpoints = {item["checkpoint_id"] for item in link["initialization_inputs"]}
            else:
                checkpoints = {link["link_checkpoint_id"]}
            for checkpoint in checkpoints:
                saved = runtime.read("checkpoint", checkpoint_id=checkpoint)
                assert saved.blobs[saved.payload["state_digest"]] == b"checkpoint"
        if corpus_id := self.settings.get("corpus_id"):
            content = runtime.external_corpus(corpus_id).read_bytes()
            runtime.record_log("corpus", content)
            runtime.register_version("data", {
                "version_id": "retained-external",
                "kind": "bytes",
                "version_inputs": [{"ordinal": 0, "kind": "corpus", "corpus_id": corpus_id,
                                    "corpus_digest": sha256(content).hexdigest()}],
                "samples": [{"sample_id": "file", "split": "test", "content": content,
                             "sample_inputs": [{"input_ordinal": 0, "external_sample_id": "file"}]}],
            })
        runtime.record_checkpoint(1, {"step": 1}, b"checkpoint", [])
        if self.settings.get("hold"):
            hold()


class Evaluate:
    def __init__(self, settings):
        pass

    def evaluate(self, components):
        pass


class RetainedPrediction(Evaluate):
    def evaluate(self, components):
        version_id = runtime.evaluation_input()["input_version_id"]
        sample = runtime.read("sample", version_id=version_id, sample_id="file")
        runtime.record_log("prediction", sample.blobs[sample.payload["digest"]])
"""


def _component(name, role, class_name, settings=None):
    spec = {"name": name, "role": role, "class_name": f"start_case.{class_name}"}
    if settings is not None:
        spec["settings"] = settings
    return spec


def _training(**settings):
    return [
        _component("trainer", "trainer", "Train", settings),
        _component("model", "model", "Object"),
        _component("data", "data", "Object"),
    ]


def _evaluators():
    return [
        _component("measure", "evaluator", "Evaluate"),
        _component("predictions", "data", "Object"),
    ]


def _prediction(content=b"payload", **overrides):
    return {"component_name": "predictions", "version_id": "v", "sample_id": "s",
            "split": "test", "content": content, **overrides}


def _run_workspace(root, run_id):
    with Database(root, read_only=True).transaction() as db:
        launch_id = db.execute("SELECT launch_id FROM runs WHERE id = ?", (run_id,)).fetchone()[0]
    return lifecycle.launch_workspace(root, run_id, launch_id)


def _await_writer_exit(root, run_id):
    workspace = _run_workspace(root, run_id)
    try:
        live = (workspace / "writer.json").open("r+b")
    except FileNotFoundError:
        return
    with live:
        deadline = time.monotonic() + 10
        while True:
            try:
                fcntl.flock(live, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail(f"Writer for run {run_id} did not exit.")
                time.sleep(.02)


@pytest.fixture
def project_store(tmp_path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "src" / "start_case.py").write_text(_COMPONENT_SOURCE, encoding="utf-8")
    stores = Path(__file__).resolve().parents[3] / "data" / "mock" / "store"
    stores.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stores, prefix="contract-start-") as directory:
        root = Path(directory)
        writer, reader = Store(root), Store(root, read_only=True)
        try:
            yield project, root, writer, reader
        finally:
            if (root / "store.sqlite").is_file():
                for row in reader.read(record="runs").payload["runs"]:
                    run_id = row["run_id"]
                    if row["state"] in ("accepted", "running"):
                        writer.stop(run_id=run_id, request_id=f"cleanup-stop-{run_id}")
                        writer.wait(run_id=run_id, request_id=f"cleanup-wait-{run_id}", timeout=15)
                    _await_writer_exit(root, run_id)
            shutil.rmtree(store_work_directory(root), ignore_errors=True)


def _start(project_store, request_id, **fields):
    project, _, writer, _ = project_store
    return writer.start(request_id=request_id, **{
        "project_root": project, "plan": "train", "components": _training(), **fields,
    }).payload["run_id"]


def _wait(project_store, run_id, state):
    _, _, _, reader = project_store
    result = reader.wait(run_id=run_id, timeout=15).payload
    assert result["state"] == state, result
    return result


def _run(project_store, run_id):
    return project_store[3].read(record="run", run_id=run_id).payload


def _checkpoint(project_store, run_id):
    return project_store[3].read(record="checkpoints", run_id=run_id).payload["checkpoints"][0]


def _receipt(root, request_id):
    uri = (root / "store.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute(
            "SELECT arguments FROM requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None


@pytest.mark.parametrize(("fields", "code"), [
    ({"plan": "unknown"}, "invalid_request"),
    ({"components": _training()[1:]}, "invalid_config"),
    ({"components": _training()[:2]}, "invalid_config"),
    ({"components": _training()[::2]}, "invalid_config"),
    ({"components": [*_training(), _component("second", "trainer", "Train")]}, "invalid_config"),
    ({"components": [*_training(), _component("data", "model", "Object")]}, "invalid_config"),
    ({"components": [*_training(), _component("unknown", "unknown", "Object")]}, "invalid_request"),
    ({"components": [*_training(), _component("aux", "model", "Missing")]}, "invalid_config"),
    ({"components": [*_training(), _component("aux", "model", "InvalidConstructor")]}, "invalid_config"),
    ({"components": [*_training(), _component("aux", "model", "Object", [])]}, "invalid_request"),
    ({"components": [*_training(), _component("aux", "model", "Object", {"nan": float("nan")})]},
     "invalid_request"),
    ({"plan": "train_then_evaluate"}, "invalid_config"),
    ({"plan": "evaluate"}, "invalid_config"),
    ({"plan": "evaluate", "components": _evaluators()}, "invalid_request"),
    ({"plan": "evaluate", "components": _evaluators(), "origin_run_id": 1, "prediction": _prediction()},
     "invalid_request"),
    ({"plan": "evaluate", "components": _evaluators(), "prediction": _prediction(),
      "link_kind": "initialization", "initialization_inputs": [{"checkpoint_id": 1, "component_name": "predictions"}]},
     "invalid_request"),
    ({"plan": "evaluate", "components": _evaluators(), "prediction": _prediction(component_name="measure")},
     "invalid_request"),
    ({"plan": "evaluate", "components": _evaluators(), "prediction": _prediction(b"x", digest="unexpected")},
     "invalid_request"),
    ({"plan": "evaluate", "components": _evaluators(), "prediction": _prediction(),
      "evaluation_input": {"input_kind": "prediction", "input_version_id": "v"}}, "invalid_request"),
    ({"prediction": _prediction()}, "invalid_request"),
    ({"evaluation_input": {"input_kind": "checkpoint", "input_checkpoint_id": 1}}, "invalid_request"),
    ({"link_kind": "continuation"}, "invalid_request"),
    ({"link_checkpoint_id": 1}, "invalid_request"),
    ({"link_kind": "unknown", "link_checkpoint_id": 1}, "invalid_request"),
    ({"link_kind": "continuation", "link_checkpoint_id": 1}, "invalid_request"),
    ({"initialization_inputs": [{"checkpoint_id": 1, "component_name": "model"}]}, "invalid_request"),
    ({"link_kind": "initialization"}, "invalid_request"),
    ({"link_kind": "initialization", "initialization_inputs": [
        {"checkpoint_id": 1, "component_name": "model"}, {"checkpoint_id": 1, "component_name": "model"},
    ]}, "invalid_request"),
    ({"link_kind": "initialization", "initialization_inputs": [{"checkpoint_id": 1, "component_name": "missing"}]},
     "invalid_request"),
    ({"link_kind": "initialization", "origin_run_id": 1,
      "initialization_inputs": [{"checkpoint_id": 1, "component_name": "model"}]}, "invalid_request"),
    ({"external_corpora": [{"corpus_id": "external", "path": "/absolute"}]}, "invalid_request"),
    ({"origin_run_id": 1}, "not_found"),
    ({"origin_run_id": True}, "invalid_request"),
])
def test_start_rejection_leaves_no_store(project_store, fields, code):
    with pytest.raises(Error) as failure:
        _start(project_store, "rejected", **fields)
    assert failure.value.code == code
    assert not (project_store[1] / "store.sqlite").exists()


def test_first_start_with_store_inside_src_excludes_its_staging_database():
    stores = Path(__file__).resolve().parents[3] / "data/mock/store"
    stores.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stores, prefix="contract-embedded-store-") as directory:
        project = Path(directory) / "project"
        source = project / "src"
        ordinary = source / ".initializing-source"
        ordinary.mkdir(parents=True)
        (ordinary / "helper.py").write_text("answer = 1\n", encoding="utf-8")
        (source / "start_case.py").write_text(_COMPONENT_SOURCE, encoding="utf-8")
        root = source / "history"
        writer, reader = Store(root), Store(root, read_only=True)
        runs = []
        try:
            for request in ("first", "second"):
                run_id = writer.start(
                    request_id=request, project_root=project, plan="train", components=_training(),
                ).payload["run_id"]
                runs.append(run_id)
                assert reader.wait(run_id=run_id, timeout=15).payload["state"] == "succeeded"
            first, second = (reader.read(record="run", run_id=run_id) for run_id in runs)
            digest = first.payload["source_digest"]
            assert digest == second.payload["source_digest"]
            with zipfile.ZipFile(BytesIO(first.blobs[digest])) as archive:
                assert archive.namelist() == ["src/.initializing-source/helper.py", "src/start_case.py"]
        finally:
            for run_id in runs:
                writer.stop(request_id=f"cleanup-stop-{run_id}", run_id=run_id)
                writer.wait(request_id=f"cleanup-wait-{run_id}", run_id=run_id, timeout=15)
                _await_writer_exit(root, run_id)
            shutil.rmtree(store_work_directory(Path(directory)), ignore_errors=True)


def test_corpus_resolution_retry_and_start_receipt(project_store):
    project, root, _, reader = project_store
    fields = {
        "components": _training(corpus_id="z-label"),
        "external_corpora": [
            {"corpus_id": "z-label", "path": "data/a"},
            {"corpus_id": "a-label", "path": "data/z"},
        ],
    }
    with pytest.raises(Error, match="must have one declared path") as ambiguous:
        _start(project_store, "corpus", **fields | {"external_corpora": [
            *fields["external_corpora"], {"corpus_id": "z-label", "path": "data/z"},
        ]})
    assert ambiguous.value.code == "invalid_request"
    assert not (root / "store.sqlite").exists()
    with pytest.raises(Error) as missing:
        _start(project_store, "corpus", **fields)
    assert missing.value.code == "invalid_config"
    assert not (root / "store.sqlite").exists()

    corpus = project.parent / "original"
    corpus.write_bytes(b"external bytes")
    other = project.parent / "other"
    other.write_bytes(b"unrelated bytes")
    (project / "data").mkdir()
    (project / "data/a").symlink_to(corpus)
    (project / "data/z").symlink_to(other)
    run_id = _start(project_store, "corpus", **fields)
    _wait(project_store, run_id, "succeeded")
    log = next(row for row in reader.read(record="logs", run_id=run_id).payload["logs"]
               if row["name"] == "corpus")
    assert reader.read(record="log", log_id=log["log_id"]).blobs == {log["digest"]: b"external bytes"}

    receipt = _receipt(root, "corpus")
    assert receipt == {
        "plan": "train", "origin_run_id": None, "link_kind": None, "link_checkpoint_id": None,
        "initialization_inputs": [], "evaluation_input": None, "prediction": None,
        "components": [
            {**component, "settings": component.get("settings", {})}
            for component in reversed(fields["components"])
        ],
        "external_corpora": list(reversed(fields["external_corpora"])),
    }
    record = reader.read(record="run", run_id=run_id).payload
    assert record["start_request_id"] == "corpus"
    assert record["external_corpora"] == receipt["external_corpora"]
    assert record["accepted_evaluation_input"] is None
    again = _start(project_store, "corpus", project_root=project / "no-source", **{
        field: list(reversed(entries)) for field, entries in fields.items()
    })
    assert again == run_id
    assert [row["run_id"] for row in reader.read(record="runs").payload["runs"]] == [run_id]

    # The retained sample remains usable after the original external mount is removed.
    (project / "data/a").unlink()
    corpus.unlink()
    evaluation_id = _start(
        project_store, "retained-read", plan="evaluate",
        components=[_component("read_prediction", "evaluator", "RetainedPrediction")],
        evaluation_input={"input_kind": "prediction", "input_version_id": "retained-external"},
    )
    _wait(project_store, evaluation_id, "succeeded")
    log = next(row for row in reader.read(record="logs", run_id=evaluation_id).payload["logs"]
               if row["name"] == "prediction")
    assert reader.read(record="log", log_id=log["log_id"]).blobs == {log["digest"]: b"external bytes"}
    assert reader.read(record="run", run_id=evaluation_id).payload["external_corpora"] == []


def test_writer_readiness_failure_rolls_back_prediction_and_receipt(project_store, monkeypatch):
    _, root, writer, reader = project_store
    fields = {"plan": "evaluate", "components": _evaluators(), "prediction": _prediction()}

    def unavailable(database, run_id, request_id, corpora, launch_id):
        raise Error("invalid_config", "The detached writer did not record its liveness.")

    with monkeypatch.context() as changed:
        changed.setattr(lifecycle, "launch_writer", unavailable)
        with pytest.raises(Error) as failure:
            _start(project_store, "writer-refused", **fields)
        assert failure.value.code == "invalid_config"
        assert not (root / "store.sqlite").exists()

        # The same rollback covers records tentatively inserted into an existing store.
        writer.judge(request_id="initialize-store", body="Initialize the project.")
        with pytest.raises(Error) as failure:
            _start(project_store, "writer-refused", **fields)
        assert failure.value.code == "invalid_config"
        assert reader.read(record="runs").payload == {"runs": []}
        assert reader.read(record="versions").payload == {"versions": []}
        assert _receipt(root, "writer-refused") is None

    retry = _start(project_store, "writer-refused", **fields)
    _wait(project_store, retry, "succeeded")
    assert reader.read(record="version", version_id="v").payload["run_id"] == retry


def test_start_accepts_python_current_directory(project_store, monkeypatch):
    monkeypatch.chdir(project_store[0])
    run_id = _start(project_store, "cwd", project_root=None)
    _wait(project_store, run_id, "succeeded")


def test_initialization_records_checkpoint_to_component_inputs(project_store):
    _, root, writer, _ = project_store
    first = _start(project_store, "first")
    _wait(project_store, first, "succeeded")
    checkpoint_id = _checkpoint(project_store, first)["checkpoint_id"]
    inputs = [{"checkpoint_id": checkpoint_id, "component_name": name} for name in ("model", "data")]
    initialized = _start(project_store, "initialization", link_kind="initialization", initialization_inputs=inputs)
    _wait(project_store, initialized, "succeeded")
    record = _run(project_store, initialized)
    assert (record["origin_run_id"], record["link_kind"], record["link_checkpoint_id"]) == (
        None, "initialization", None,
    )
    ordered = inputs[::-1]
    relationship = [{"run_id": initialized, **item} for item in ordered]
    assert record["initialization_inputs"] == relationship
    assert _receipt(root, "initialization")["initialization_inputs"] == ordered
    assert _start(project_store, "initialization", link_kind="initialization",
                  initialization_inputs=ordered) == initialized
    writer.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
    assert _run(project_store, initialized)["initialization_inputs"] == relationship
    assert _start(project_store, "initialization", link_kind="initialization",
                  initialization_inputs=ordered) == initialized


def test_retry_without_checkpoint_requires_active_origin_to_finish(project_store):
    _, _, writer, _ = project_store
    held = _start(project_store, "held", components=_training(hold=True))
    with pytest.raises(Error) as active:
        _start(project_store, "retry-held", origin_run_id=held)
    assert active.value.code == "invalid_request"
    writer.stop(run_id=held, request_id="stop-held")
    _wait(project_store, held, "interrupted")
    retry_held = _start(project_store, "retry-held", origin_run_id=held)
    _wait(project_store, retry_held, "succeeded")


def test_continuation_keeps_occupancy_until_liveness_can_be_confirmed(project_store, monkeypatch):
    _, root, _, reader = project_store
    parent = _start(project_store, "parent")
    _wait(project_store, parent, "succeeded")
    checkpoint_id = _checkpoint(project_store, parent)["checkpoint_id"]
    fields = {"origin_run_id": parent, "link_kind": "continuation", "link_checkpoint_id": checkpoint_id}
    with monkeypatch.context() as changed:
        # Model an accepted run which lost its writer before creating a child.
        # The marker is withheld briefly, then locked to model missing or
        # inconclusive evidence while another continuation is requested.
        changed.setattr(lifecycle, "launch_writer", lambda *args: None)
        interrupted = _start(project_store, "lost-writer", **fields)
    workspace = _run_workspace(root, interrupted)
    workspace.mkdir(parents=True)
    live = workspace / "writer.json"
    with pytest.raises(Error) as missing:
        _start(project_store, "retry", **fields)
    assert missing.value.code == "continuation_busy"

    live.touch()
    with pytest.raises(Error) as incomplete:
        _start(project_store, "retry", **fields)
    assert incomplete.value.code == "continuation_busy"
    with live.open("r+b") as lock, lifecycle.open_workspace(workspace) as directory_fd:
        fcntl.flock(lock, fcntl.LOCK_SH)
        identity = lifecycle.liveness_identity(root, interrupted, workspace.name, directory_fd, lock)
        lock.write(json.dumps({**identity, "pid": 123}).encode("ascii"))
        lock.flush()
        with pytest.raises(Error) as held:
            _start(project_store, "retry", **fields)
        assert held.value.code == "continuation_busy"
        assert _receipt(root, "retry") is None
        assert reader.status(run_id=interrupted).payload["state"] == "accepted"

    retry = _start(project_store, "retry", **fields)
    _wait(project_store, retry, "succeeded")
    assert reader.status(run_id=interrupted).payload["stages"] == [{"kind": "train", "state": "skipped"}]
    assert reader.status(run_id=interrupted).payload["state"] == "interrupted"
    logs = reader.read(record="logs", run_id=interrupted).payload["logs"]
    assert [log["name"] for log in logs] == ["stdout", "stderr"]
    for log in logs:
        assert reader.read(record="log", log_id=log["log_id"]).blobs == {log["digest"]: b""}


def test_start_cannot_classify_unknown_continuation_state(project_store):
    _, root, _, reader = project_store
    parent = _start(project_store, "parent")
    _wait(project_store, parent, "succeeded")
    checkpoint = _checkpoint(project_store, parent)
    checkpoint_id = checkpoint["checkpoint_id"]
    fields = {"origin_run_id": parent, "link_kind": "continuation", "link_checkpoint_id": checkpoint_id}
    with pytest.raises(Error) as missing:
        _start(project_store, "former-continuation", **(fields | {"link_checkpoint_id": checkpoint_id + 1}))
    assert missing.value.code == "not_found"
    assert _receipt(root, "former-continuation") is None
    completed = _start(project_store, "former-continuation", **fields)
    _wait(project_store, completed, "succeeded")
    with closing(sqlite3.connect(root / "store.sqlite")) as db, db:
        db.execute("UPDATE runs SET state = 'future' WHERE id = ?", (completed,))
    assert reader.status(run_id=completed).payload["state"] == "future"
    before = reader.read(record="runs").payload
    with pytest.raises(Error) as failure:
        _start(project_store, "unusable", **fields)
    assert failure.value.code == "invalid_request"
    assert _receipt(root, "unusable") is None
    assert reader.read(record="runs").payload == before


def test_prediction_import_replay_and_conflicts(project_store):
    _, root, _, reader = project_store
    fields = {"plan": "evaluate", "components": _evaluators()}
    original = _prediction()
    first = _start(project_store, "import", prediction=original, **fields)
    _wait(project_store, first, "succeeded")
    version = reader.read(record="version", version_id="v")
    assert version.payload["run_id"] == first
    assert version.payload["kind"] == "bytes"
    assert version.payload["component_name"] == "predictions"
    digest = hashlib.sha256(original["content"]).hexdigest()
    assert reader.read(record="sample", version_id="v", sample_id="s").blobs == {digest: original["content"]}
    assert _receipt(root, "import")["prediction"] == {
        **{key: value for key, value in original.items() if key != "content"}, "digest": digest,
    }
    assert _start(project_store, "import", prediction=original, **fields) == first
    with pytest.raises(Error) as conflict:
        _start(project_store, "import", prediction=_prediction(b"other"), **fields)
    assert conflict.value.code == "request_conflict"
    with pytest.raises(Error) as version_conflict:
        _start(project_store, "again", prediction=_prediction(b"other"), **fields)
    assert version_conflict.value.code == "invalid_request"
    assert _receipt(root, "again") is None
    second = _start(project_store, "again", prediction=original, **fields)
    _wait(project_store, second, "succeeded")
    assert reader.read(record="version", version_id="v").payload["run_id"] == first

    with pytest.raises(Error) as missing:
        _start(project_store, "use-version", evaluation_input={
            "input_kind": "prediction", "input_version_id": "missing",
        }, **fields)
    assert missing.value.code == "not_found"
    expected = {
        "input_kind": "prediction", "input_checkpoint_id": None, "input_version_id": "v",
        "input_measurement_evaluation_id": None, "input_measurement_version_id": None,
        "input_measurement_sample_id": None,
        "input_blob_evaluation_id": None, "input_blob_name": None,
    }
    assert _receipt(root, "use-version") is None
    explicit = _start(project_store, "use-version", evaluation_input={
        "input_kind": "prediction", "input_version_id": "v",
    }, **fields)
    _wait(project_store, explicit, "succeeded")
    assert _receipt(root, "use-version")["evaluation_input"] == expected
    stage = _run(project_store, explicit)["stages"][0]
    assert {key: stage[key] for key in expected} == expected


@pytest.mark.parametrize("record", ["run", "log"])
def test_first_read_rejects_a_corrupt_source_or_log(project_store, record):
    _, root, writer, reader = project_store
    run_id = _start(project_store, "parent")
    _wait(project_store, run_id, "succeeded")
    if record == "run":
        fields = {"run_id": run_id}
        digest = _run(project_store, run_id)["source_digest"]
    else:
        log = reader.read(record="logs", run_id=run_id).payload["logs"][0]
        fields = {"log_id": log["log_id"]}
        digest = log["digest"]
    (root / "blobs" / digest).write_bytes(b"damaged")
    with pytest.raises(Error) as first_read:
        writer.read(record=record, request_id="first-read", **fields)
    assert first_read.value.code == "invalid_store"
    assert _receipt(root, "first-read") is None
    if record == "run":
        with pytest.raises(Error) as another_start:
            _start(project_store, "same-source")
        assert another_start.value.code == "invalid_store"
        assert _receipt(root, "same-source") is None
