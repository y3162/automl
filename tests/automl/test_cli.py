import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
import yaml

from automl import cli
from automl.experiment import Error, Result
from automl.experiment.database import Database
from automl.experiment.manager import shutdown
from automl.paths import store_work_directory


def invoke(capsys, *arguments):
    code = cli.main(arguments)
    stdout, stderr = capsys.readouterr()
    return code, json.loads(stdout) if stdout else None, json.loads(stderr) if stderr else None


def rejected(capsys, *arguments, code="invalid_request"):
    exit_code, payload, error = invoke(capsys, *arguments)
    assert (exit_code, payload) == (1, None)
    assert error.keys() == {"code", "detail"}
    assert error["code"] == code and error["detail"]
    return error["detail"]


@pytest.fixture
def factory(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(cli, "Store", factory)
    return factory


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["history", "--request-id", "history"],
        ["start", "config.yaml", "--request-id", "start"],
        ["start", "--config", "unread.yaml", "--plan", "train", "--request-id", "start"],
        ["start", "--request-id", "start"],
        ["start", "--plan", "train", "--components", '[{"name":"a","name":"b"}]', "--request-id", "start"],
        ["start", "--plan", "train", "--components", '[{"settings":{"lr":1e999}}]', "--request-id", "start"],
        ["status", "--run-id", "R1", "--request-id", "status"],
        ["status", "--run-id", "1"],
        ["stop", "--run-id", "1", "--read-only"],
        ["wait", "--run-id", "1", "--timeout", "-0.1", "--request-id", "wait"],
        ["wait", "--run-id", "1", "--timeout", "NaN", "--request-id", "wait"],
        ["wait", "--run-id", "1", "--timeout", "true", "--request-id", "wait"],
        ["read", "--record", "event", "--read-only"],
        ["read", "--rec", "runs", "--read-only"],
        ["judge", "--body", "result", "--evidence", '[{"kind":"run",}]', "--request-id", "judge"],
        ["delete-checkpoint-state", "--request-id", "delete"],
    ],
)
def test_cli_errors_without_opening_store(factory, capsys, arguments):
    rejected(capsys, *arguments)
    factory.assert_not_called()


@pytest.mark.parametrize(
    "document",
    [
        "plan: [\n",
        "plan: train\ncomponents: []\nplan: evaluate\n",
        "plan: train\ncomponents: [{name: first, settings: {lr: 1, lr: 2}}]\n",
        "plan: train\ncomponents: [{name: first, settings: {lr: .nan}}]\n",
        "plan: train\ncomponents: [{name: first, settings: {lr: 1e999}}]\n",
        "plan: train\ncomponents: [{name: first, settings: &a {again: *a}}]\n",
        "plan: train\ncomponents: []\nrequest_id: in-file\n",
        "plan: train\ncomponents: []\nproject_root: other\n",
        "plan: train\n",
        "[]\n",
        None,
    ],
)
def test_invalid_yaml_config(factory, capsys, tmp_path, document):
    config = tmp_path / "settings.yaml"
    if document is not None:
        config.write_text(document, encoding="utf-8")
    rejected(capsys, "start", "--request-id", "start", "--config", str(config))
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("arguments", "method", "fields"),
    [
        (["status", "--run-id", "7"], "status", {"run_id": 7}),
        (["wait", "--run-id", "7"], "wait", {"run_id": 7}),
        (["wait", "--run-id", "7", "--timeout", "null"], "wait", {"run_id": 7, "timeout": None}),
        (["wait", "--run-id", "7", "--timeout", "0"], "wait", {"run_id": 7, "timeout": 0}),
        (["wait", "--run-id", "7", "--timeout", "0.025"], "wait", {"run_id": 7, "timeout": 0.025}),
        (["stop", "--run-id", "7"], "stop", {"run_id": 7}),
        (["read", "--record", "usages", "--run-id", "7"], "read", {"record": "usages", "run_id": 7}),
        (
            ["read", "--record", "usage", "--run-id", "7", "--process", "0", "--position", "3"],
            "read",
            {"record": "usage", "run_id": 7, "process": 0, "position": 3},
        ),
        (
            ["read", "--record", "measurement", "--evaluation-id", "1", "--version-id", "2", "--sample-id", "3"],
            "read",
            {"record": "measurement", "evaluation_id": 1, "version_id": "2", "sample_id": "3"},
        ),
        (
            ["read", "--record", "evaluation_blob", "--evaluation-id", "1", "--name", "test output"],
            "read",
            {"record": "evaluation_blob", "evaluation_id": 1, "name": "test output"},
        ),
        (
            ["judge", "--body", "判断\n根拠", "--corrects-id", "5", "--evidence", '[{"kind":"run","target_id":7}]'],
            "judge",
            {"body": "判断\n根拠", "corrects_id": 5, "evidence": [{"kind": "run", "target_id": 7}]},
        ),
        (["delete-checkpoint-state", "--checkpoint-id", "13"], "delete_checkpoint_state", {"checkpoint_id": 13}),
    ],
)
def test_commands_forward_keyword_fields_to_store(factory, capsys, arguments, method, fields):
    operation = getattr(factory.return_value, method)
    payload = {"command": method}
    operation.return_value = Result(payload)
    assert invoke(capsys, "--store", "selected/store", *arguments, "--request-id", "R") == (0, payload, None)
    factory.assert_called_once_with("selected/store", read_only=False)
    operation.assert_called_once_with(request_id="R", **fields)


def test_start_accepts_individual_json_fields(factory, capsys):
    components = [{"name": "encoder", "role": "model", "class_name": "example.Model"}]
    corpora = [{"corpus_id": "images", "path": "data/images"}]
    inputs = [{"checkpoint_id": 3, "component_name": "encoder"}]
    factory.return_value.start.return_value = Result({"run_id": 7})
    assert invoke(capsys, "start", "--request-id", "init", "--plan", "train",
                  "--components", json.dumps(components), "--link-kind", "initialization",
                  "--initialization-inputs", json.dumps(inputs),
                  "--external-corpora", json.dumps(corpora)) == (0, {"run_id": 7}, None)
    factory.return_value.start.assert_called_once_with(
        request_id="init", project_root=Path.cwd(), plan="train", components=components,
        link_kind="initialization", initialization_inputs=inputs, external_corpora=corpora,
    )


@pytest.mark.parametrize("state", ["accepted", "running", "succeeded", "failed", "interrupted"])
@pytest.mark.parametrize("operation", ["status", "wait"])
def test_status_and_wait_use_success_exit_code_for_run_states(factory, capsys, operation, state):
    payload = {"run_id": 1, "state": state, "finished_at": None, "stop_request_id": None, "stages": []}
    getattr(factory.return_value, operation).return_value = Result(payload)
    assert invoke(capsys, operation, "--run-id", "1", "--request-id", "check") == (0, payload, None)


@pytest.mark.parametrize("code", [
    "not_found", "invalid_request", "request_conflict", "continuation_busy",
    "invalid_config", "invalid_store", "unsupported_store",
])
def test_store_refusals_have_code_and_detail(factory, capsys, code):
    detail = "The store rejected the operation."
    factory.return_value.status.side_effect = Error(code, detail)
    assert rejected(capsys, "status", "--run-id", "1", "--request-id", "check", code=code) == detail


@pytest.mark.parametrize("operation, fields", [
    ("status", ["--run-id", "1"]),
    ("wait", ["--run-id", "1", "--timeout", "0"]),
    ("read", ["--record", "runs"]),
])
@pytest.mark.parametrize("request_options", [[], ["--request-id", "R"]], ids=["omitted", "specified"])
def test_read_only_requests_are_optional(factory, capsys, operation, fields, request_options):
    getattr(factory.return_value, operation).return_value = Result({})
    assert invoke(capsys, "--read-only", operation, *fields, *request_options) == (0, {}, None)
    factory.assert_called_once_with("data/store", read_only=True)


@pytest.mark.parametrize("content", [b"", b"state\x00bytes", None])
def test_blob_export_keeps_stdout_to_payload(factory, capsys, tmp_path, content):
    digest = hashlib.sha256(content or b"").hexdigest()
    payload = {"checkpoint_id": 1, "state_digest": digest}
    directory = tmp_path / "export" / "nested"
    factory.return_value.read.return_value = Result(payload, {digest: content})
    assert invoke(capsys, "read", "--request-id", "read", "--record", "checkpoint", "--checkpoint-id", "1",
                  "--blob-dir", str(directory)) == (0, payload, None)
    if content is None:
        assert not directory.exists()
    else:
        assert list(directory.iterdir()) == [directory / digest]
        assert (directory / digest).read_bytes() == content


def test_cannot_export_to_a_file(factory, capsys, tmp_path):
    directory = tmp_path / "file"
    directory.write_bytes(b"existing data")
    digest = hashlib.sha256(b"checkpoint state").hexdigest()
    result = {"state_digest": digest}
    factory.return_value.read.return_value = Result(result, {digest: b"checkpoint state"})
    code, payload, error = invoke(
        capsys, "read", "--read-only", "--record", "checkpoint", "--checkpoint-id", "1",
        "--blob-dir", str(directory),
    )
    assert (code, payload) == (1, None)
    assert "write blobs" in error.pop("detail")
    assert error == {"code": "output_error", "acceptance": "unrecorded", "operation": "read", "result": result}
    assert directory.read_bytes() == b"existing data"


@pytest.mark.parametrize("prediction", [
    {"content": "prediction.bin"},
    {"path": "does-not-exist.bin"},
    {"path": 3},
    {"path": ""},
    {"path": "prediction.bin", "digest": "unexpected"},
])
def test_reject_invalid_cli_prediction_without_opening_store(factory, capsys, tmp_path, monkeypatch, prediction):
    monkeypatch.chdir(tmp_path)
    prediction = dict(component_name="data", version_id="v", sample_id="s", split="test", **prediction)
    rejected(capsys, "start", "--request-id", "predict", "--plan", "evaluate", "--components", "[]",
             "--prediction", json.dumps(prediction))
    factory.assert_not_called()


@pytest.fixture
def project(tmp_path, monkeypatch):
    base = Path("data/mock/store").resolve()
    base.mkdir(parents=True, exist_ok=True)
    project = tmp_path / "project"
    source = project / "src"
    source.mkdir(parents=True)
    (source / "cli_components.py").write_text(
        """
from automl.runtime import record_checkpoint

class Plain:
    def __init__(self, settings):
        pass

class Trainer(Plain):
    def __init__(self, settings):
        self.rate = settings["rate"] * settings["scale"]

    def run(self, components):
        record_checkpoint(1, {"step": 1, "rate": self.rate}, b"training state", [])
        raise RuntimeError("failed intentionally")

class Evaluator(Plain):
    def evaluate(self, components):
        pass
""",
        encoding="utf-8",
    )
    with TemporaryDirectory(dir=base, prefix="cli-") as directory:
        monkeypatch.chdir(project)
        try:
            yield project, ["--store", directory]
        finally:
            shutdown(directory)
            shutil.rmtree(store_work_directory(directory), ignore_errors=True)


def component(name, role, class_name="Plain"):
    return {"name": name, "role": role, "class_name": f"cli_components.{class_name}", "settings": {}}


def test_yaml_and_json_start_share_the_same_receipt_and_failed_runs_keep_state(project, capsys):
    project, store = project
    components = [component("x", "data"), component("w", "model"), component("train", "trainer", "Trainer")]
    settings = {"rate": 0.001, "label": "1e-3", "steps": 1, "scale": 1.0}
    components[-1]["settings"] = settings
    config = project / "train.yaml"
    document = json.dumps(dict(plan="train", components=components)).replace('"rate": 0.001', '"rate": 1e-3')
    config.write_text(document, encoding="utf-8")
    started = subprocess.run(
        [sys.executable, "-P", "-m", "automl", *store, "start", "--config", str(config), "--request-id", "train"],
        capture_output=True, text=True, timeout=45,
    )
    assert (started.returncode, started.stderr) == (0, "")
    run = json.loads(started.stdout)
    assert set(run) == {"run_id"}
    run_id = str(run["run_id"])
    assert invoke(capsys, *store, "start", "--plan", "train", "--components", json.dumps(components[::-1]),
                  "--request-id", "train") == (0, run, None)
    changed = [*components[:-1], {**components[-1], "settings": {**settings, "scale": 1}}]
    code, payload, error = invoke(capsys, *store, "start", "--plan", "train", "--components",
                                  json.dumps(changed), "--request-id", "train")
    assert (code, payload, error["code"]) == (1, None, "request_conflict")

    code, record, error = invoke(capsys, *store, "read", "--read-only", "--record", "run", "--run-id", run_id)
    assert (code, error) == (0, None)
    saved = next(item["settings"] for item in record["components"] if item["name"] == "train")
    assert saved == settings
    assert {name: type(value) for name, value in saved.items()} == {
        name: type(value) for name, value in settings.items()
    }

    code, status, error = invoke(capsys, *store, "wait", "--run-id", run_id, "--timeout", "15",
                                 "--request-id", "await")
    assert (code, error, status["state"]) == (0, None, "failed")
    assert status["stages"] == [{"kind": "train", "state": "failed", "reason": "failed intentionally"}]
    code, records, error = invoke(capsys, *store, "read", "--record", "checkpoints", "--run-id", run_id,
                                  "--read-only", "--request-id", "observe-checkpoints")
    assert (code, error) == (0, None)
    checkpoint, = records["checkpoints"]
    assert checkpoint["progress"] == {"step": 1, "rate": 0.001}
    digest = checkpoint["state_digest"]
    blob_dir = project / "export"
    code, record, error = invoke(capsys, *store, "read", "--record", "checkpoint",
                                 "--checkpoint-id", str(checkpoint["checkpoint_id"]), "--request-id", "read-state",
                                 "--blob-dir", str(blob_dir))
    assert (code, error, record["state_digest"]) == (0, None, digest)
    assert (blob_dir / digest).read_bytes() == b"training state"

    with Database(store[1], read_only=True).transaction() as connection:
        rows = connection.execute("SELECT request_id, arguments FROM requests")
        receipts = {request_id: json.loads(arguments) for request_id, arguments in rows}
    assert set(receipts) == {"train", "await", "read-state"}
    assert "config" not in receipts["train"] and "project_root" not in receipts["train"]
    assert "blob_dir" not in receipts["read-state"]


def test_prediction_path_is_relative_to_cwd_and_receipt_has_digest(project, capsys):
    project, store = project
    data = b"predicted labels"
    (project / "prediction.bin").write_bytes(data)
    components = [component("data", "data"), component("eval", "evaluator", "Evaluator")]
    prediction = dict(component_name="data", version_id="pred", sample_id="001", split="test", path="prediction.bin")
    config = project / "configs" / "ast.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(dict(plan="evaluate", components=components, prediction=prediction)),
                      encoding="utf-8")
    code, run, error = invoke(capsys, "start", *store, "--config", str(config), "--request-id", "predict")
    assert (code, error) == (0, None)
    assert invoke(capsys, *store, "start", "--request-id", "predict", "--plan", "evaluate",
                  "--components", json.dumps(components), "--prediction", json.dumps(prediction)) == (0, run, None)
    run_id = str(run["run_id"])
    code, status, error = invoke(capsys, *store, "wait", "--run-id", run_id, "--timeout", "15", "--read-only")
    assert (code, error, status["state"]) == (0, None, "succeeded")
    digest = hashlib.sha256(data).hexdigest()
    blob_dir = project / "export"
    code, sample, error = invoke(capsys, *store, "read", "--record", "sample", "--version-id", "pred",
                                 "--sample-id", "001", "--request-id", "read-prediction", "--blob-dir", str(blob_dir))
    assert (code, error, sample["digest"]) == (0, None, digest)
    assert (blob_dir / digest).read_bytes() == data
    with Database(store[1], read_only=True).transaction() as connection:
        arguments, = connection.execute("SELECT arguments FROM requests WHERE request_id='predict'").fetchone()
    assert json.loads(arguments)["prediction"] == {
        "component_name": "data", "version_id": "pred", "sample_id": "001", "split": "test", "digest": digest,
    }

def test_cli_outputs_utf8_independently_of_console_encoding(factory, monkeypatch):
    factory.return_value.read.return_value = Result({"body": "判定"})
    output = io.BytesIO()
    with io.TextIOWrapper(output, encoding="ascii") as console:
        monkeypatch.setattr(sys, "stdout", console)
        assert cli.main(["read", "--read-only", "--record", "judgment", "--judgment-id", "1"]) == 0
        assert output.getvalue() == '{"body":"判定"}\n'.encode("utf-8")
