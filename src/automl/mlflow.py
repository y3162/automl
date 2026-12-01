"""Project the local experiment history into MLflow Tracking."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import re
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from automl.experiment.store import TRACKING_DIAGNOSTIC_EVENTS, TRACKING_LINEAGE_EVENTS
from automl.paths import work_directory


_EXPORT_VERSION = "4"
_FORMAT_TAG = "automl.export_version"
_HISTORY_TAG = "automl.history_head"
_COMPLETED_TAG = "automl.completed_head"
_CURSOR_TAG = "automl.sync_cursor"
_STATE_TAG = "automl.sync_state"
_DATA_TAGS = (
    "automl.run_id", "automl.project_id", "automl.branch", "automl.status", "automl.state_confirmed", "mlflow.runName",
)
_JSON_ARTIFACTS = ("automl/config.json", "automl/lineage.json")
_METRIC_BATCH_SIZE = 64
_KEY_LIMIT = 250  # Portable across MLflow's SQL and file stores.
_REBUILD = "Rebuild the projection from the canonical store in a fresh tracking destination."
_TERMINAL = {"succeeded": "FINISHED", "failed": "FAILED", "interrupted": "KILLED"}


def _timestamp(date):
    return int(datetime.fromisoformat(date).timestamp() * 1000)


def _field(value):
    if value is None:
        return "-"
    if not isinstance(value, str):
        raise ValueError("MLflow series labels must be strings or null")
    return "".join(
        chr(byte) if byte in b"abcdefghijklmnopqrstuvwxyz0123456789_" else f"-{byte:02x}"
        for byte in value.encode("utf-8")
    )


def _decode_field(value):
    if value == "-":
        return None
    if not re.fullmatch(r"(?:[a-z0-9_]|-[0-9a-f]{2})*", value):
        raise ValueError("Invalid AutoML metric key field")
    parts = re.findall(r"[a-z0-9_]|-[0-9a-f]{2}", value)
    return bytes(int(part[1:], 16) if part.startswith("-") else ord(part) for part in parts).decode("utf-8")


def _bounded_key(parts):
    key = ".".join(parts)
    if len(key) > _KEY_LIMIT:
        raise ValueError(f"MLflow key exceeds {_KEY_LIMIT} characters after lossless encoding: {key!r}")
    return key


def _metric_key(kind, name, *, split=None, component=None):
    if kind == "train":
        return _bounded_key((kind, _field(name)))
    parts = [kind, _field(split), _field(name)]
    if component is not None:
        parts.append(_field(component))
    return _bounded_key(parts)


def decode_metric_key(key):
    """Return metric kind and name, plus split and component for an evaluation series."""
    kind, *parts = key.split(".")
    if kind == "train" and len(parts) == 1:
        fields = {"kind": kind, "name": _decode_field(parts[0])}
    elif kind in {"eval", "provisional"} and len(parts) in {2, 3}:
        split, name, *component = map(_decode_field, parts)
        fields = {"kind": kind, "name": name, "split": split, "component": next(iter(component), None)}
    else:
        raise ValueError(f"Invalid AutoML metric key: {key!r}")
    if fields["name"] is None or _metric_key(**fields) != key:
        raise ValueError(f"Invalid AutoML metric key: {key!r}")
    return fields


def _step(progress, event_id):
    if type(progress) is int:
        return progress
    if not isinstance(progress, dict):
        return event_id
    for key in ("step", "rounds", "epoch"):
        value = progress.get(key)
        if type(value) is int:
            return value
    return event_id


def _metrics(events, after):
    targets = {}
    for event in events:
        kind, data, event_id = event["kind"], event["payload"], event["id"]
        if kind == "evaluation_started":
            target = data["target"]
            targets[data["evaluation_id"]] = target if isinstance(target, dict) else {}
        elif kind == "evaluation_input_prepared":
            targets[data["evaluation_id"]] = targets[data["evaluation_id"]] | data["target"]
        if event_id <= after:
            continue
        if kind == "training_progress":
            step = _step(data.get("progress", data), event_id)
            for name, value in data.get("metrics", data).items():
                if name not in {"rounds", "step", "epoch"} and type(value) in (int, float) and math.isfinite(value):
                    yield _metric_key("train", name), float(value), _timestamp(event["created_at"]), step
        elif kind == "aggregate_published":
            target = targets[data["evaluation_id"]]
            step = _step(target.get("progress"), event_id)
            conditions = data["conditions"]
            split = conditions.get("split") if isinstance(conditions, dict) else None
            value = data["value"]
            if type(value) in (int, float) and math.isfinite(value):
                prefix = "provisional" if data["provisional"] else "eval"
                key = _metric_key(prefix, data["aggregate_id"], split=split, component=target.get("component"))
                yield key, float(value), _timestamp(event["created_at"]), step


def _lineage(history):
    from automl.experiment.evaluations import _DATA_MESSAGES

    record = history["runs"][0]
    events = [e for e in history["events"] if e["kind"] in TRACKING_LINEAGE_EVENTS]
    diagnostics = [e for e in history["events"] if e["kind"] in TRACKING_DIAGNOSTIC_EVENTS
                   or (e["kind"] == "evaluation_log" and e["payload"]["message"] not in _DATA_MESSAGES)]
    return {
        "export_version": _EXPORT_VERSION, "run_id": record["id"], "stages": record["stages"],
        "stage_reasons": record["stage_reasons"], "error": record.get("error"), "diagnostics": diagnostics,
        "closure": {key: record[key] for key in ("termination", "termination_confirmed", "released_at") if key in record},
        "initial_checkpoint": record.get("initial_checkpoint"), "fixed_versions": record.get("versions", {}),
        "opened_versions": record.get("dataset_versions", {}), "evaluations": history["evaluations"],
        "prediction_origin": history.get("prediction_origin") or (
            {"external_path": record["predictions"]} if record.get("predictions") else None),
        "events": events, "artifacts": history["artifacts"],
    }


def _parameters(config):
    selected = {}
    for name, spec in config.get("components", {}).items():
        component = _field(name)
        selected[_bounded_key((component, "implementation"))] = str(spec["implementation"])
        for key, value in spec.get("settings", {}).items():
            if isinstance(value, (str, int, float, bool)) and len(str(value)) <= 500:
                selected[_bounded_key((component, "settings", _field(key)))] = str(value)
    return selected


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data):
    return hashlib.sha256(_json(data).encode()).hexdigest()


def _point_value(value):
    """MLflow stores numeric points as doubles and treats both zero signs alike."""
    return 0.0 if value == 0 else float(value)


def _expected(history, project_id, confirmed, after, prefix):
    record = history["runs"][0]
    metrics = {key: set(points) for key, points in prefix.items()}
    for key, value, timestamp, step in _metrics(history["events"], after):
        metrics.setdefault(key, set()).add((step, timestamp, _point_value(value)))
    points = {key: sorted(series) for key, series in metrics.items()}
    config = record["config"]
    closed_at = record.get("ended_at") or record.get("released_at")
    return {
        "tags": {"automl.run_id": record["id"], "automl.project_id": project_id,
                 "automl.branch": record["branch"], "automl.status": record["status"],
                 "automl.state_confirmed": str(confirmed).lower(), "mlflow.runName": record["id"]},
        "status": _TERMINAL.get(record["status"], "RUNNING"),
        "start_time": _timestamp(record["created_at"]),
        "end_time": _timestamp(closed_at) if closed_at else None,
        "parameters": _parameters(config),
        "history": points,
        "latest": {key: series[-1][2] for key, series in points.items()},
        "artifacts": {"automl/config.json": config, "automl/lineage.json": _lineage(history)},
    }


def _read_artifacts(client, run_id):
    files = {entry.path for entry in client.list_artifacts(run_id, "automl") if not entry.is_dir}
    records = {}
    for name in _JSON_ARTIFACTS:
        if name in files:
            with TemporaryDirectory(prefix="automl-mlflow-") as temp:
                path = client.download_artifacts(run_id, name, dst_path=temp)
                try:
                    content = json.loads(Path(path).read_bytes())
                    _json(content)  # Canonical JSON can replace invalid artifacts, including non-finite numbers.
                except ValueError:
                    continue
                records[name] = content
    return records


def _read_projection(client, mlrun, *, expected_keys=()):
    """Read the actual history, comparison values, metadata and artifacts."""
    run_id = mlrun.info.run_id
    points = {}
    for key in sorted(set(mlrun.data.metrics).union(expected_keys)):
        series = client.get_metric_history(run_id, key)
        if series:
            points[key] = sorted((m.step, m.timestamp, _point_value(m.value)) for m in series)
    return {
        "tags": {key: mlrun.data.tags.get(key) for key in _DATA_TAGS},
        "status": mlrun.info.status, "start_time": mlrun.info.start_time, "end_time": mlrun.info.end_time,
        "parameters": mlrun.data.params, "history": points,
        "latest": {key: _point_value(value) for key, value in mlrun.data.metrics.items()},
        "artifacts": _read_artifacts(client, run_id),
    }


def _missing_metrics(previous, expected, run_id):
    existing = {key: set(series) for key, series in previous.items()}
    for key, series in existing.items():
        if len(series) != len(previous[key]) or not series.issubset(expected.get(key, ())):
            raise ValueError(f"unexpected metric history for {key!r} on MLflow run {run_id}. {_REBUILD}")
    for key, points in sorted(expected.items()):
        present = existing.get(key, ())
        yield from ((key, value, time, step) for step, time, value in points if (step, time, value) not in present)


def _batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def _publish(client, mlrun, expected, receipt, *, newly_created):
    from mlflow.entities import Metric, Param, RunTag

    run_id = mlrun.info.run_id
    client.set_tag(run_id, _STATE_TAG, "syncing", synchronous=True)
    try:
        previous = ({"history": {}, "artifacts": {}} if newly_created else
                    _read_projection(client, mlrun, expected_keys=expected["history"]))
        if expected["status"] == "RUNNING" and mlrun.info.status != "RUNNING":
            raise ValueError(f"MLflow run {run_id} ended before the recorded AutoML run. {_REBUILD}")
        params = expected["parameters"]
        for key, value in mlrun.data.params.items():
            if params.get(key) != value:
                raise ValueError(f"unexpected MLflow parameter {key!r} on {run_id}. {_REBUILD}")
        metrics = _missing_metrics(previous["history"], expected["history"], run_id)
        for batch in _batches((Metric(*point) for point in metrics), _METRIC_BATCH_SIZE):
            client.log_batch(run_id, metrics=batch, synchronous=True)
        additions = (Param(k, v) for k, v in params.items() if k not in mlrun.data.params)
        for batch in _batches(additions, _METRIC_BATCH_SIZE):
            client.log_batch(run_id, params=batch, synchronous=True)
        for path, content in expected["artifacts"].items():
            if _json(previous["artifacts"].get(path)) != _json(content):
                client.log_dict(run_id, content, path)
        if expected["status"] != "RUNNING" and (mlrun.info.status, mlrun.info.end_time) != (
                expected["status"], expected["end_time"]):
            client.set_terminated(run_id, expected["status"], end_time=expected["end_time"])
        tags = [RunTag(k, v) for k, v in expected["tags"].items() if mlrun.data.tags.get(k) != v]
        if tags:
            client.log_batch(run_id, tags=tags, synchronous=True)

        published = _read_projection(client, client.get_run(run_id), expected_keys=expected["history"])
        for field, value in expected.items():
            if _json(published[field]) != _json(value):
                raise ValueError(f"MLflow {field} does not match canonical snapshot for run {run_id}. {_REBUILD}")
        client.set_tag(run_id, _CURSOR_TAG, _json(receipt | {"projection": _digest(expected)}), synchronous=True)
        client.set_tag(run_id, _STATE_TAG, "synced", synchronous=True)
    except Exception:
        # If the connection has gone away the durable "syncing" intent is sufficient.
        with suppress(Exception):
            client.set_tag(run_id, _STATE_TAG, "error", synchronous=True)
        raise


def _tracking_directory(root: Path) -> Path:
    return work_directory(root, fallback=root.parent / "work") / "mlflow"


@contextmanager
def _destination_lock(uri, lock_path):
    """Serialize all exporters to this destination, including restored local copies."""
    parsed = urlsplit(uri)
    local_lock = None
    if parsed.scheme.split("+")[0] == "sqlite":
        from sqlalchemy.engine import make_url

        url = make_url(uri)
        if not url.database or url.database == ":memory:" or url.query.get("mode") == "memory":
            raise ValueError("MLflow sync needs a persistent tracking database")
        if not url.database.startswith("file:"):
            database = Path(url.database).resolve()
            local_lock = database.with_name(database.name + ".automl-sync.lock")
    elif not parsed.scheme or (parsed.scheme == "file" and parsed.netloc in ("", "localhost")):
        directory = Path(unquote(parsed.path) if parsed.scheme else uri).resolve()
        local_lock = directory / ".automl-sync.lock"

    if local_lock is not None:
        if lock_path is not None and Path(lock_path).resolve() != local_lock:
            raise ValueError(f"This local tracking destination uses the shared lock {local_lock}")
        lock_path = local_lock
    if lock_path is None:
        raise ValueError("This tracking URI requires a lock_path shared by every exporter to the destination")
    path = Path(lock_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _previous_head(tracker):
    try:
        head = json.loads(tracker.tags[_HISTORY_TAG])
        if type(head["revision"]) is not int or not isinstance(head["token"], str):
            raise ValueError("invalid revision or token")
        return head
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Cannot establish the MLflow project's source history") from exc


def _check_continuation(store, previous, incoming):
    """A larger counter alone cannot distinguish an extension from a copied fork."""
    if incoming["revision"] < previous["revision"]:
        raise ValueError("stale or diverged source: MLflow has observed a later project revision")
    if store.tracking_project_token(previous["revision"]) != previous["token"]:
        raise ValueError("diverged source: MLflow's project history is not an ancestor of this copy")


def _read_receipt(mlrun):
    """Read the last completely verified run cut, including after a failed attempt."""
    try:
        receipt = json.loads(mlrun.data.tags[_CURSOR_TAG])
        if (receipt["version"] == _EXPORT_VERSION and type(receipt["revision"]) is int
                and type(receipt["last_event"]) is int and receipt["last_event"] >= 0
                and isinstance(receipt["token"], str) and isinstance(receipt["dependencies"], dict)
                and isinstance(receipt["projection"], str)):
            return receipt
    except (KeyError, TypeError, ValueError):
        return None


def _existing_runs(client, tracker, project_id):
    runs = {}
    if tracker is None:
        return runs
    page_token = None
    while True:
        page = client.search_runs([tracker.experiment_id], max_results=100, page_token=page_token)
        for mlrun in page:
            tags = mlrun.data.tags
            run = tags.get("automl.run_id")
            if run is None or tags.get("automl.project_id") != project_id:
                raise ValueError(f"Unexpected run {mlrun.info.run_id} in the AutoML projection. {_REBUILD}")
            if run in runs:
                raise ValueError(f"multiple MLflow runs reference {run}. {_REBUILD}")
            runs[run] = mlrun
        page_token = page.token
        if not page_token:
            return runs


def _verified_prefix(client, mlrun, receipt):
    if mlrun.data.tags.get(_STATE_TAG) == "synced":
        actual = _read_projection(client, mlrun)
        try:
            if _digest(actual) == receipt["projection"]:
                return actual
        except ValueError:
            # Invalid numeric values cannot match a canonical projection.
            pass


@dataclass
class _Publication:
    run: str
    previous: object | None
    expected: dict | None = None
    receipt: dict | None = None


def _plan_sync(experiment, client, tracker, project_id, full):
    existing = _existing_runs(client, tracker, project_id)
    receipts = {run: receipt for run, mlrun in existing.items() if (receipt := _read_receipt(mlrun))}
    prefixes = {}
    if not full:
        for run, receipt in receipts.items():
            if prefix := _verified_prefix(client, existing[run], receipt):
                prefixes[run] = prefix

    observations = {run: experiment.tracking_boundary(run) for run in experiment.tracking_revisions()}
    store = experiment.store
    plans = []
    # Construct all desired rows at one project cut. Release the source read lock
    # before uploading to the destination, including while a worker is still writing.
    with store.transaction() as db:
        fence = store._project_head(db)
        runs = [row[0] for row in db.execute("SELECT id FROM runs ORDER BY rowid")]
        if missing := set(existing).difference(runs):
            raise ValueError(f"MLflow references runs absent from the canonical store: {sorted(missing)}. {_REBUILD}")
        for run in runs:
            head = store._tracking_head(db, run)
            receipt = receipts.get(run)
            if receipt is not None:
                same = (receipt["revision"], receipt["token"]) == (head["revision"], head["token"])
                if not same and not store._tracking_contains(db, run, receipt["revision"], receipt["token"]):
                    raise ValueError(f"diverged source: cannot prove continuation of MLflow run {run}")
            observed = observations.get(run, {})
            confirmed = head["status"] in _TERMINAL or (
                observed.get("token") == head["token"] and observed["state_confirmed"])
            prefix = prefixes.get(run)
            if prefix is not None and receipt["token"] == head["token"] and (
                    receipt["dependencies"] == head["dependencies"] and
                    prefix["tags"]["automl.state_confirmed"] == str(confirmed).lower()):
                plans.append(_Publication(run, existing[run]))
                continue
            after = receipt["last_event"] if prefix is not None else 0
            history = store._tracking_snapshot(db, run, after=after)
            expected = _expected(history, project_id, confirmed, after, prefix["history"] if prefix else {})
            new_receipt = {"version": _EXPORT_VERSION, "last_event": history["last_event"],
                           **{key: head[key] for key in ("revision", "token", "dependencies")}}
            plans.append(_Publication(run, existing.get(run), expected, new_receipt))
    return fence, plans


def _sync_locked(experiment, client, experiment_name, artifact_location, full):
    store = experiment.store
    project_id = store.project_id
    tracker = client.get_experiment_by_name(experiment_name)
    if tracker:
        if tracker.tags.get("automl.project_id") != project_id:
            raise ValueError(f"MLflow experiment {experiment_name!r} is not bound to this AutoML project")
        previous = _previous_head(tracker)
        # An obsolete backup must not gain authority by reconciling a dead worker.
        _check_continuation(store, previous, store.tracking_project_head())
        if tracker.tags.get(_FORMAT_TAG) != _EXPORT_VERSION:
            raise ValueError(f"Unsupported MLflow projection format. {_REBUILD}")
        full = full or tracker.tags.get("automl.full_sync") == "pending"
    fence, plans = _plan_sync(experiment, client, tracker, project_id, full)
    head = _json(fence)
    if tracker:
        eid = tracker.experiment_id
        _check_continuation(store, previous, fence)
        if previous != fence:
            client.set_experiment_tag(eid, _HISTORY_TAG, head)
    else:
        eid = client.create_experiment(experiment_name, artifact_location=artifact_location,
                                       tags={"automl.project_id": project_id,
                                             _FORMAT_TAG: _EXPORT_VERSION, _HISTORY_TAG: head})
    if full:
        client.set_experiment_tag(eid, "automl.full_sync", "pending")

    result = {}
    for plan in plans:
        mlrun = plan.previous
        if plan.expected is not None:
            new = mlrun is None
            if new:
                mlrun = client.create_run(eid, start_time=plan.expected["start_time"], run_name=plan.run,
                                          tags={"automl.run_id": plan.run, "automl.project_id": project_id})
            _publish(client, mlrun, plan.expected, plan.receipt, newly_created=new)
        result[plan.run] = mlrun.info.run_id
    if tracker is None or tracker.tags.get(_COMPLETED_TAG) != head:
        client.set_experiment_tag(eid, _COMPLETED_TAG, head)
    if full:
        client.set_experiment_tag(eid, "automl.full_sync", "complete")
    return result


def sync(experiment, client, *, experiment_name="AutoML", artifact_location=None, full=False, lock_path=None):
    """Project one portable store and return its AutoML-to-MLflow run-ID mapping.

    Use full=True to reconcile all exported metric histories, display values, parameters and provenance.
    A remote URI needs a filesystem lock shared by all exporters to that tracker.
    """
    with _destination_lock(client.tracking_uri, lock_path):
        return _sync_locked(experiment, client, experiment_name, artifact_location, full)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/store"))
    parser.add_argument("--tracking-uri", help="default: SQLite under data/work/mlflow")
    parser.add_argument("--experiment", default="AutoML")
    parser.add_argument("--full", action="store_true", help="verify the complete projection against a canonical snapshot")
    parser.add_argument("--lock-path", type=Path, help="shared exporter lock for a remote tracking URI")
    args = parser.parse_args(argv)
    from automl.experiment import Experiment, ExperimentError

    try:
        experiment = Experiment(args.root, existing=True)
    except ExperimentError as exc:
        parser.error(str(exc))
    try:
        from mlflow import MlflowClient
    except ImportError:
        parser.error("install the mlflow optional dependency to export tracking data")
    work = _tracking_directory(experiment.root)
    uri = args.tracking_uri or f"sqlite:///{work}/tracking.db"
    artifacts = (work / "artifacts").as_uri() if args.tracking_uri is None else None
    # First-time MlflowClient construction can initialize the SQLite schema.
    with _destination_lock(uri, args.lock_path):
        client = MlflowClient(tracking_uri=uri)
        try:
            result = _sync_locked(experiment, client, args.experiment, artifacts, args.full)
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
