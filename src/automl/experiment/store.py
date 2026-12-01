"""SQLite transactions for experiment admission, process state, and portable history."""

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from automl.dataset import usage
from automl.dataset.usage import USAGE_SCHEMA, read_usage, verify_commits
from automl.paths import sync_path
from . import checkpoint_writes
from .artifacts import ARTIFACT_SCHEMA, Artifacts
from .errors import ExperimentError
from .evaluations import (EVALUATION_SCHEMA, evaluation_input_issues, evaluation_summary,
                          fail_open_evaluations, planned_stage_problem)


ACTIVE = ("accepted", "running")
TERMINAL = ("succeeded", "failed", "interrupted")
_APPLICATION_ID = 0x414D4C31  # SQLite file header identifier for AutoML history
_STORE_VERSION = 3
TRACKING_LINEAGE_EVENTS = (
    "evaluation_started", "evaluation_input_prepared", "evaluation_measurement_started",
    "decision_recorded", "dataset_opened", "dataset_split",
)
TRACKING_DIAGNOSTIC_EVENTS = (
    "diagnostics_saved", "diagnostics_save_failed", "logs_saved", "logs_save_failed",
    "execution_environment_recorded", "disaster_recovery",
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS store_identity (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    project_id TEXT NOT NULL
);
INSERT OR IGNORE INTO store_identity VALUES(1,lower(hex(randomblob(16))));
CREATE TABLE IF NOT EXISTS branches (
    id TEXT PRIMARY KEY,
    origin_run TEXT REFERENCES runs(id),
    origin_checkpoint TEXT REFERENCES artifacts(id),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    branch TEXT NOT NULL REFERENCES branches(id),
    sequence INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('accepted','running','succeeded','failed','interrupted')),
    record TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    UNIQUE(branch, sequence)
);
CREATE UNIQUE INDEX IF NOT EXISTS occupied_branch ON runs(branch)
    WHERE status IN ('accepted','running');
-- A copied prefix keeps exactly these tokens. New writes in either copy receive
-- fresh identities, even if revision numbers, payloads or timestamps coincide.
CREATE TABLE IF NOT EXISTS history_revisions (
    sequence INTEGER PRIMARY KEY,
    run_id TEXT REFERENCES runs(id),
    revision INTEGER,
    token TEXT NOT NULL DEFAULT (lower(hex(randomblob(16)))),
    UNIQUE(run_id, revision),
    CHECK ((run_id IS NULL) = (revision IS NULL))
);
INSERT OR IGNORE INTO history_revisions(sequence,token) SELECT 0,project_id FROM store_identity;
CREATE INDEX IF NOT EXISTS history_by_run ON history_revisions(run_id,sequence);
CREATE TRIGGER IF NOT EXISTS branch_revision AFTER INSERT ON branches
BEGIN INSERT INTO history_revisions (run_id) VALUES (NULL); END;
CREATE TRIGGER IF NOT EXISTS start_run_revision AFTER INSERT ON runs
BEGIN INSERT INTO history_revisions (run_id,revision) VALUES (NEW.id,NEW.revision); END;
CREATE TRIGGER IF NOT EXISTS advance_run_revision AFTER UPDATE OF revision ON runs
WHEN NEW.revision != OLD.revision
BEGIN INSERT INTO history_revisions (run_id,revision) VALUES (NEW.id,NEW.revision); END;
CREATE TABLE IF NOT EXISTS requests (
    scope TEXT NOT NULL,
    request_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    args TEXT NOT NULL,
    result TEXT NOT NULL,
    PRIMARY KEY(scope, request_id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS run_events ON events(run_id,id);
CREATE INDEX IF NOT EXISTS events_by_run_kind ON events(run_id,kind,id);
"""

_USAGE_REVISIONS = """
CREATE TRIGGER IF NOT EXISTS usage_revision AFTER INSERT ON dataset_usage
BEGIN UPDATE runs SET revision=revision+1 WHERE id=NEW.run_id; END;
CREATE TRIGGER IF NOT EXISTS usage_commit_revision AFTER INSERT ON dataset_usage_commits
BEGIN UPDATE runs SET revision=revision+1 WHERE id=NEW.run_id; END;
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    # A path and its string representation identify the same API argument.
    def default(item):
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"Cannot store an object of type {type(item).__name__}")

    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=default, allow_nan=False)


class _Connection(sqlite3.Connection):
    """Keep cleanup actions private to the transaction that created its files."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rollback_callbacks = []


def sqlite_busy(exc):
    code = getattr(exc, "sqlite_errorcode", 0) & 0xff
    return code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


class Store:
    def __init__(self, root, *, read_only=False, existing=False, deferred=False):
        self.root = Path(root).resolve()
        self.read_only = read_only
        self.path = self.root / "history.sqlite3"
        self.artifacts = Artifacts(self)
        self._validated = False
        if deferred and not (existing or read_only):
            return
        if existing or read_only:
            with self.transaction():
                pass
        else:
            self.initialize()

    def initialize(self):
        if self.read_only:
            raise ExperimentError("invalid_request", "The experiment was opened read-only")
        if self.path.exists():
            with self.transaction():
                pass
            return
        # Dataset catalogs can exist before the first experiment. These paths
        # specifically identify an experiment history that must not be replaced.
        for name in ("runs", ".history-created", "history.sqlite3-wal", "history.sqlite3-journal"):
            if (self.root / name).exists():
                if self.path.is_file():
                    with self.transaction():
                        pass
                    return
                raise ExperimentError("invalid_store", "Existing experiment history database is missing",
                                      root=str(self.root), evidence=name)
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".initializing-", dir=self.root) as staged:
            history = Path(staged) / self.path.name
            db = sqlite3.connect(history)
            try:
                db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + ARTIFACT_SCHEMA
                                 + USAGE_SCHEMA + EVALUATION_SCHEMA + _USAGE_REVISIONS
                                 + f"PRAGMA application_id={_APPLICATION_ID}; "
                                 + f"PRAGMA user_version={_STORE_VERSION}; COMMIT;")
            finally:
                db.close()
            try:
                os.link(history, self.path)
            except FileExistsError:
                pass  # A concurrent initializer published a complete database.
            else:
                (self.root / ".history-created").touch()
                sync_path(self.root)
        with self.transaction():
            pass

    @staticmethod
    def _header(db):
        return db.execute(
            "SELECT application_id,user_version,EXISTS(SELECT 1 FROM sqlite_schema) "
            "FROM pragma_application_id,pragma_user_version"
        ).fetchone()

    def _validate(self, db):
        try:
            # Inspect a single SQLite snapshot, including for racing first-time writers.
            application, version, has_schema = self._header(db)
            if not (application or version or has_schema):
                raise ExperimentError("invalid_store", "Empty experiment history database", root=str(self.root))
            if (application, version) != (_APPLICATION_ID, _STORE_VERSION):
                raise ExperimentError("unsupported_store", "Unsupported AutoML history database format",
                                      root=str(self.root), application_id=application, version=version,
                                      expected_version=_STORE_VERSION)
            objects = dict(db.execute("SELECT name,type FROM sqlite_schema"))
            required = dict.fromkeys((
                "store_identity", "branches", "runs", "history_revisions", "requests", "events",
                "artifacts", "checkpoint_labels", "checkpoint_numbers", "checkpoint_users",
                "dataset_usage", "dataset_usage_batches", "dataset_usage_commits", "evaluations",
                "evaluation_sources", "evaluation_objects", "aggregate_inputs", "decision_inputs",
            ), "table")
            required.update(dict.fromkeys(("branch_revision", "start_run_revision", "advance_run_revision",
                                           "usage_revision", "usage_commit_revision"), "trigger"))
            missing = [name for name, kind in required.items() if objects.get(name) != kind]
            if missing:
                raise ExperimentError("invalid_store", "AutoML history revision schema is incomplete",
                                      root=str(self.root), missing=missing)
            identity = db.execute("SELECT project_id FROM store_identity WHERE singleton=1").fetchone()
            if not identity or not identity[0]:
                raise ExperimentError("invalid_store", "AutoML history is missing its project identity",
                                      root=str(self.root))
        except sqlite3.DatabaseError as exc:
            if sqlite_busy(exc):
                raise
            raise ExperimentError("invalid_store", f"Cannot open AutoML history database: {exc}",
                                  root=str(self.root)) from exc

    def _connect(self, *, deadline=None):
        mode = "ro" if self.read_only else "rw"
        uri = f"{self.path.as_uri()}?mode={mode}"
        timeout = 60 if deadline is None else max(0, min(60, deadline - time.monotonic()))
        db = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=timeout, factory=_Connection)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @property
    def project_id(self):
        with self.transaction() as db:
            return db.execute("SELECT project_id FROM store_identity").fetchone()[0]

    @staticmethod
    def on_rollback(db, callback):
        db.rollback_callbacks.append(callback)

    @contextmanager
    def transaction(self, write=False, *, deadline=None):
        if write and self.read_only:
            raise ExperimentError("invalid_request", "The experiment was opened read-only")
        if not self.path.is_file():
            raise ExperimentError("not_found", "History database does not exist", root=str(self.root))
        db = self._connect() if deadline is None else self._connect(deadline=deadline)
        try:
            if not write:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if not self._validated:
                self._validate(db)
                self._validated = True
            yield db
            try:
                if deadline is not None:
                    busy_ms = max(0, min(60000, int((deadline - time.monotonic()) * 1000)))
                    db.execute(f"PRAGMA busy_timeout={busy_ms}")
                db.commit()
            except BaseException:
                # A driver may report an error after SQLite durably committed.
                # Only a still-open transaction can safely discard its files.
                if not db.in_transaction:
                    db.rollback_callbacks.clear()
                raise
        except BaseException:
            db.rollback()
            for callback in reversed(db.rollback_callbacks):
                callback()
            raise
        finally:
            db.close()

    @staticmethod
    def request(db, request_id, operation, args, *, scope="project"):
        if request_id is None:
            return None
        if not isinstance(request_id, str) or not request_id:
            raise ExperimentError("invalid_request", "Request ID must be a nonempty string")
        row = db.execute("SELECT operation,args,result FROM requests WHERE scope=? AND request_id=?",
                         (scope, request_id)).fetchone()
        if row is None:
            return None
        if (operation, _json(args)) != (row["operation"], row["args"]):
            raise ExperimentError("invalid_request", "Request ID already used with different arguments",
                                  request_id=request_id, original_operation=row["operation"],
                                  original_args=json.loads(row["args"]), operation=operation, args=args)
        return json.loads(row["result"])

    @staticmethod
    def receipt(db, request_id, operation, args, result, *, scope="project"):
        if request_id is not None:
            db.execute("INSERT INTO requests(scope,request_id,operation,args,result) VALUES(?,?,?,?,?)",
                       (scope, request_id, operation, _json(args), _json(result)))

    def create_branch(self, db, *, origin_run=None, origin_checkpoint=None, resolved=False):
        if origin_checkpoint is not None:
            checkpoint = (self.artifacts.get(db, origin_checkpoint) if resolved else
                          self.artifacts.resolve(db, origin_checkpoint))
            if origin_run is not None and checkpoint["run_id"] != origin_run:
                raise ExperimentError("invalid_request", "Checkpoint belongs to a different run",
                                      origin_run=origin_run, checkpoint_id=checkpoint["id"])
            origin_run, origin_checkpoint = checkpoint["run_id"], checkpoint["id"]
        if origin_run is not None:
            self.run(db, origin_run)
        branch_id = "B" + uuid4().hex
        db.execute("INSERT INTO branches(id,origin_run,origin_checkpoint,created_at) VALUES(?,?,?,?)",
                   (branch_id, origin_run, origin_checkpoint, _now()))
        return branch_id

    @staticmethod
    def branch(db, branch_id):
        row = db.execute("SELECT b.*,r.branch AS origin_branch FROM branches b "
                         "LEFT JOIN runs r ON b.origin_run=r.id WHERE b.id=?", (branch_id,)).fetchone()
        if row is None:
            raise ExperimentError("not_found", "Branch not found", branch_id=branch_id)
        return dict(row)

    @staticmethod
    def active_run(db, branch):
        row = db.execute("SELECT id FROM runs WHERE branch=? AND status IN ('accepted','running')",
                         (branch,)).fetchone()
        return row["id"] if row else None

    @staticmethod
    def last_training(db, branch):
        row = db.execute("SELECT record FROM runs WHERE branch=? "
                         "AND json_extract(record,'$.training_started')=1 ORDER BY sequence DESC LIMIT 1",
                         (branch,)).fetchone()
        return json.loads(row["record"]) if row else None

    def create_run(self, db, branch, config, *, run_id=None, **fields):
        parent = self.branch(db, branch)
        active = self.active_run(db, branch)
        if active:
            raise ExperimentError("branch_busy", "There is already an active run on this branch",
                                  branch=branch, active_run_id=active)
        run_id = run_id or "R" + uuid4().hex
        sequence = db.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM runs WHERE branch=?",
                              (branch,)).fetchone()[0]
        record = {
            "origin_run": parent["origin_run"], "origin_checkpoint": parent["origin_checkpoint"],
            **fields, "id": run_id, "branch": branch, "sequence": sequence,
            "config": config, "created_at": _now(), "started_at": None, "ended_at": None,
            "status": "accepted", "state_confirmed": True, "training_started": False,
            "stop_requested": False, "stages": dict.fromkeys(config["plan"], "pending"),
            "stage_reasons": {},
        }
        db.execute("INSERT INTO runs(id,branch,sequence,status,record) VALUES(?,?,?,?,?)",
                   (run_id, branch, sequence, "accepted", _json(record)))
        self.event(db, run_id, "run_accepted", {"sequence": sequence})
        return run_id

    @staticmethod
    def run(db, run_id):
        row = db.execute("SELECT record FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise ExperimentError("not_found", "Run not found", run_id=run_id)
        return json.loads(row["record"])

    @staticmethod
    def touch(db, run_id):
        db.execute("UPDATE runs SET revision=revision+1 WHERE id=?", (run_id,))

    def event(self, db, run_id, kind, payload):
        result = db.execute("INSERT INTO events(run_id,kind,payload,created_at) VALUES(?,?,?,?)",
                            (run_id, kind, _json(payload), _now()))
        self.touch(db, run_id)
        return result.lastrowid

    def update_run(self, db, run_id, **fields):
        record = self.run(db, run_id)
        if "status" in fields and record["status"] in TERMINAL and fields["status"] != record["status"]:
            raise ExperimentError("invalid_request", "Run is already final", run_id=run_id)
        if record["status"] == "accepted" and fields.get("status") == "running":
            fields.setdefault("started_at", _now())
        record.update(fields)
        db.execute("UPDATE runs SET status=?,record=?,revision=revision+1 WHERE id=?",
                   (record["status"], _json(record), run_id))
        return record

    def stage(self, db, run_id, stage, status, reason=None):
        record = self.run(db, run_id)
        if stage not in record["stages"]:
            raise ExperimentError("invalid_request", "Stage is not in the execution plan",
                                  run_id=run_id, stage=stage)
        previous = record["stages"][stage]
        if previous == status:
            return
        if previous in (*TERMINAL, "skipped"):
            raise ExperimentError("invalid_request", "Stage is already final",
                                  run_id=run_id, stage=stage, status=previous)
        if stage == "evaluate" and status == "succeeded":
            if previous != "running":
                raise ExperimentError("invalid_request", "Evaluation stage has not started", run_id=run_id)
            problem = planned_stage_problem(db, run_id)
            if problem:
                raise ExperimentError("invalid_request", problem, run_id=run_id)
        record["stages"][stage] = status
        if reason is not None:
            record["stage_reasons"][stage] = reason
        fields = {"stages": record["stages"], "stage_reasons": record["stage_reasons"]}
        if stage == "train" and status == "running":
            fields["training_started"] = True
        self.update_run(db, run_id, **fields)
        self.event(db, run_id, "stage_changed", {"stage": stage, "status": status, "reason": reason})

    def finish(self, db, run_id, status, *, error=None):
        record = self.run(db, run_id)
        if record["status"] in TERMINAL:
            return record
        if status not in TERMINAL:
            raise ValueError(f"Unknown terminal status {status!r}")
        checkpoint_writes.abandon(self, db, record)
        # A trainer may continue after an optional validation failed to
        # publish its report. Its worker can no longer produce any results.
        if status == "interrupted":
            reason = "Run interrupted"
            evaluation_state = "interrupted"
        else:
            reason = (error or {}).get("message", "Worker exited before reporting evaluation completion")
            evaluation_state = "failed"
        fail_open_evaluations(self, db, run_id, reason, state=evaluation_state)
        self.artifacts.release_run(db, run_id)
        fields = {"status": status, "ended_at": _now(), "state_confirmed": True, "error": error}
        self.event(db, run_id, "run_finished", {"status": status, "error": error})
        return self.update_run(db, run_id, **fields)

    def status(self, run_id):
        with self.transaction() as db:
            return self.run(db, run_id)

    @staticmethod
    def _events(db, run_id=None, *, kinds=()):
        where = "" if run_id is None else " WHERE run_id=?"
        args = () if run_id is None else (run_id,)
        if kinds:
            where += (" AND " if where else " WHERE ") + "kind IN (" + ",".join("?" for _ in kinds) + ")"
            args += tuple(kinds)
        rows = db.execute("SELECT * FROM events" + where + " ORDER BY id", args)
        return [dict(row) | {"payload": json.loads(row["payload"])} for row in rows]

    def _history(self, db, run_id, summary):
        if summary:
            json_fields = ("origin_run", "origin_checkpoint", "resume_from", "resume_checkpoint",
                           "initial_checkpoint", "stages", "stage_reasons")
            projection = ", ".join(f"record -> '$.{field}' AS {field}" for field in json_fields)
            sql = "SELECT id, branch, sequence, status, " + projection + " FROM runs"
            if run_id is None:
                rows = db.execute(sql + " ORDER BY rowid").fetchall()
                branches = [dict(row) for row in db.execute(
                    "SELECT b.*,r.branch AS origin_branch FROM branches b "
                    "LEFT JOIN runs r ON b.origin_run=r.id ORDER BY b.rowid")]
            else:
                row = db.execute(sql + " WHERE id=?", (run_id,)).fetchone()
                if row is None:
                    raise ExperimentError("not_found", "Run not found", run_id=run_id)
                rows = [row]
                branches = [self.branch(db, row["branch"])]
            runs = []
            for row in rows:
                run = dict(row)
                for field in json_fields:
                    run[field] = json.loads(run[field]) if run[field] is not None else None
                run["evaluations"] = evaluation_summary(db, run["id"])
                runs.append(run)
            return {"branches": branches, "runs": runs}
        if run_id is None:
            runs = [json.loads(row[0]) for row in db.execute("SELECT record FROM runs ORDER BY rowid")]
            branches = [dict(row) for row in db.execute(
                "SELECT b.*,r.branch AS origin_branch FROM branches b "
                "LEFT JOIN runs r ON b.origin_run=r.id ORDER BY b.rowid")]
        else:
            runs = [self.run(db, run_id)]
            branches = [self.branch(db, runs[0]["branch"])]
        result = {"branches": branches, "runs": runs, "events": self._events(db, run_id),
                  "artifacts": self.artifacts.list(db, run_id)}
        if run_id is not None:
            result["usage"] = read_usage(db, run_id)
        return result

    def history(self, run=None, *, summary=False):
        with self.transaction() as db:
            return self._history(db, run, summary)

    def tracking_revisions(self):
        with self.transaction() as db:
            return dict(db.execute("SELECT id,revision FROM runs ORDER BY rowid"))

    @staticmethod
    def _project_head(db):
        row = db.execute("SELECT sequence AS revision, token FROM history_revisions "
                         "ORDER BY sequence DESC LIMIT 1").fetchone()
        if row is None:
            raise ExperimentError("invalid_request", "Missing project history identity")
        return dict(row)

    def tracking_project_head(self):
        with self.transaction() as db:
            return self._project_head(db)

    def tracking_project_token(self, revision):
        with self.transaction() as db:
            row = db.execute("SELECT token FROM history_revisions WHERE sequence=?", (revision,)).fetchone()
            return row["token"] if row else None

    def tracking_contains(self, run, revision, token):
        with self.transaction() as db:
            return self._tracking_contains(db, run, revision, token)

    @staticmethod
    def _tracking_contains(db, run, revision, token):
        return db.execute("SELECT 1 FROM history_revisions WHERE run_id=? AND revision=? AND token=?",
                          (run, revision, token)).fetchone() is not None

    @staticmethod
    def _tracking_head(db, run):
        row = db.execute(
            """SELECT r.revision, h.token, r.status, json_extract(r.record,'$.created_at') AS created_at,
                      json_extract(r.record,'$.prediction_artifact') AS artifact, a.run_id AS producer,
                      first.sequence AS admitted
               FROM runs r
               LEFT JOIN history_revisions h ON h.run_id=r.id AND h.revision=r.revision
               LEFT JOIN history_revisions first ON first.run_id=r.id AND first.revision=1
               LEFT JOIN artifacts a ON a.id=json_extract(r.record,'$.prediction_artifact')
               WHERE r.id=?""", (run,),
        ).fetchone()
        if row is None:
            raise ExperimentError("not_found", "Run not found", run_id=run)
        if row["token"] is None or row["admitted"] is None:
            raise ExperimentError("invalid_request", "Missing run history identity", run_id=run)
        dependencies = {}
        if row["artifact"] is not None:
            # The input artifact and its producer provenance were selected at
            # admission. Later producer logs cannot affect this projection.
            origin = db.execute("SELECT revision, token FROM history_revisions "
                                "WHERE run_id=? AND sequence<=? ORDER BY sequence DESC LIMIT 1",
                                (row["producer"], row["admitted"])).fetchone()
            if origin is None:
                raise ExperimentError("invalid_request", "Missing prediction input history at admission",
                                      run_id=run, artifact_id=row["artifact"])
            dependencies[row["producer"]] = dict(origin)
        return {key: row[key] for key in ("revision", "token", "status", "created_at")} | {
            "dependencies": dependencies,
        }

    def tracking_head(self, run):
        with self.transaction() as db:
            return self._tracking_head(db, run)

    @staticmethod
    def _projection_events(db, run, after):
        # Lineage is a complete replaceable artifact; metric history is append-only.
        # Include evaluation targets even when their reservations precede 'after'.
        events = TRACKING_LINEAGE_EVENTS + TRACKING_DIAGNOSTIC_EVENTS + ("evaluation_log",)
        placeholders = ",".join("?" for _ in events)
        rows = db.execute(
            f"""SELECT * FROM events WHERE run_id=? AND kind IN ({placeholders})
               UNION ALL
               SELECT * FROM events WHERE run_id=? AND id>? AND kind IN
                   ('training_progress','aggregate_published')
               ORDER BY id""", (run, *events, run, after),
        )
        return [dict(row) | {"payload": json.loads(row["payload"])} for row in rows]

    def tracking_snapshot(self, run, *, after=None):
        with self.transaction() as db:
            return self._tracking_snapshot(db, run, after=after)

    def _tracking_snapshot(self, db, run, *, after=None):
        from .evaluations import prediction_lineage, tracking_evaluations

        head = self._tracking_head(db, run)
        record = self.run(db, run)
        events = self._events(db, run) if after is None else self._projection_events(db, run, after)
        history = {
            "runs": [record], "branches": [self.branch(db, record["branch"])],
            "head": head, "project_head": self._project_head(db), "revision": head["revision"],
            "last_event": db.execute("SELECT COALESCE(MAX(id),0) FROM events WHERE run_id=?",
                                     (run,)).fetchone()[0],
            "events": events, "artifacts": self.artifacts.list(db, run),
            "evaluations": tracking_evaluations(db, run),
        }
        if record.get("prediction_artifact"):
            artifact = self.artifacts.get(db, record["prediction_artifact"])
            history["prediction_origin"] = prediction_lineage(db, artifact, consumer_run=run)
        if after is None:
            from .engine import _observed
            observed = _observed(self, record)
            history["state_confirmed"] = observed["state_confirmed"] and observed["status"] == record["status"]
        return history

    def _verify_run(self, db, record, report, *, verify_source_files):
        from .training import verify_evaluation_progress

        run_id = record["id"]
        report["issues"].extend(verify_evaluation_progress(db, run_id))

        def issue(reason, **fields):
            report["issues"].append({"run_id": run_id, "reason": reason, **fields})

        def artifact_reference(field, artifact_id, *, kind=None, owner=None):
            if not artifact_id:
                return
            report["checked"] += 1
            row = db.execute("SELECT kind,run_id FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
            if row is None:
                issue("Referenced artifact has no record", item=field, artifact_id=artifact_id)
            elif ((kind is not None and row["kind"] != kind)
                  or (owner is not None and row["run_id"] != owner)):
                issue("Referenced artifact has a different kind or owner", item=field,
                      artifact_id=artifact_id, expected_kind=kind, expected_run=owner,
                      actual_kind=row["kind"], actual_run=row["run_id"])

        branch = db.execute("SELECT * FROM branches WHERE id=?", (record["branch"],)).fetchone()
        if branch is None:
            issue("Branch has no record", branch=record["branch"])
        else:
            for key in ("origin_run", "origin_checkpoint"):
                if record.get(key) != branch[key]:
                    issue("Run origin disagrees with the branch", item=key)
        for key in ("origin_run", "resume_from", "prediction_run"):
            target = record.get(key)
            if target and not db.execute("SELECT 1 FROM runs WHERE id=?", (target,)).fetchone():
                issue("Source run has no record", item=key, source_run=target)
        artifact_reference("origin_checkpoint", record.get("origin_checkpoint"), kind="checkpoint",
                           owner=record.get("origin_run"))
        # A branch's origin and the actual producer of a new run's inputs
        # are independent. A producer's immutable index survives deletion.
        checks = (
            ("input_checkpoint_artifact", self.artifacts.checkpoint_input,
             record.get("initial_checkpoint") or record.get("initial_checkpoint_run") or record.get("resume_checkpoint")),
            ("input_predictions_artifact", self.artifacts.prediction_input,
             record.get("prediction_artifact") or record.get("predictions") or record.get("prediction_run")),
        )
        for field, check, required in checks:
            if not (required or record.get(field)):
                continue
            report["checked"] += 1
            try:
                check(db, record, verify_source_file=verify_source_files)
            except (ExperimentError, KeyError, TypeError, ValueError) as exc:
                issue(f"Invalid accepted input: {exc}", item=field, artifact_id=record.get(field))
        for row in db.execute("SELECT id FROM artifacts WHERE run_id=? AND kind='input_checkpoint'", (run_id,)):
            if row["id"] != record.get("input_checkpoint_artifact"):
                issue("Run has an unaccounted checkpoint input copy", item="input_checkpoint_artifact", artifact_id=row["id"])
        if record.get("mode") == "resume":
            from .recovery import validate_lineage
            try:
                validate_lineage(self, db, record)
            except (ExperimentError, KeyError, TypeError, ValueError) as exc:
                issue(f"Invalid resume lineage: {exc}", item="resume_checkpoint")

        # Source files may have been intentionally deleted. The independent
        # start state and the order of its publication are what this run needs.
        saved, started, checkpoints = set(), set(), set()
        publications = {"logs_saved": "logs", "diagnostics_saved": "diagnostics", "artifact_saved": "output"}
        published_artifacts = set()
        for row in db.execute("SELECT id FROM events WHERE run_id=? AND NOT json_valid(payload)", (run_id,)):
            issue("Event payload is unreadable", event_id=row["id"])
        rows = db.execute("SELECT id,kind,payload FROM events WHERE run_id=? AND json_valid(payload) AND "
                          "kind IN ('stage_changed','start_state_saved','checkpoint',"
                          "'logs_saved','diagnostics_saved','artifact_saved','decision_recorded') ORDER BY id", (run_id,))
        for row in rows:
            data = json.loads(row["payload"])
            if not isinstance(data, dict):
                issue("Invalid history event", event_id=row["id"], item=row["kind"])
                continue
            kind = row["kind"]
            if kind in publications:
                artifact_id = data.get("artifact_id")
                report["checked"] += 1
                try:
                    artifact = self.artifacts.get(db, artifact_id)
                    if (artifact["run_id"] != run_id or artifact["kind"] != publications[kind]
                            or artifact_id in published_artifacts):
                        raise ValueError("Artifact publication has a different owner, kind or duplicate event")
                    names = data.get("files")
                    if "file" in data:
                        names = [data["file"]]
                    elif kind == "artifact_saved":
                        names = [data.get("name")]
                    if names is not None and sorted(artifact["files"]) != sorted(names):
                        raise ValueError("Published artifact files disagree with the index")
                    if kind == "artifact_saved" and data.get("evaluation_id") != artifact["details"].get("evaluation_id"):
                        raise ValueError("Published output disagrees with its evaluation")
                except (ExperimentError, TypeError, ValueError) as exc:
                    issue(f"Invalid artifact publication: {exc}", item=kind, event_id=row["id"], artifact_id=artifact_id)
                else:
                    published_artifacts.add(artifact_id)
                continue
            if kind == "decision_recorded":
                from .evaluations import verify_decision

                try:
                    verify_decision(self, db, run_id, row["id"], data)
                except (ExperimentError, TypeError, ValueError, KeyError) as exc:
                    issue(f"Invalid decision: {exc}", item=kind, event_id=row["id"], decision_id=data.get("decision_id"))
                continue
            if row["kind"] == "checkpoint":
                point_id = data.get("checkpoint_id")
                report["checked"] += 1
                try:
                    point = self.artifacts.get(db, point_id)
                    if point["kind"] != "checkpoint" or point["run_id"] != run_id or point_id in checkpoints:
                        raise ValueError("Invalid checkpoint publication")
                    self.artifacts.dataset_bindings(point, record, data)
                    checkpoint_writes.verify_publication(self, db, point, data)
                except (ExperimentError, KeyError, OSError, TypeError, ValueError) as exc:
                    issue(str(exc), item="checkpoint", artifact_id=point_id)
                checkpoints.add(point_id)
                continue
            if row["kind"] == "start_state_saved":
                stage = data.get("stage")
                artifact_id = data.get("artifact_id")
                if not artifact_id:
                    issue("Start state publication has no artifact ID", stage=stage)
                else:
                    report["checked"] += 1
                    try:
                        self.artifacts.check_start(db, record, data)
                    except (ExperimentError, KeyError, TypeError, ValueError) as exc:
                        issue(f"Invalid published start state: {exc}", item="start_state_saved",
                              stage=stage, artifact_id=artifact_id)
                    else:
                        saved.add(stage)
            elif data.get("status") == "running":
                stage = data["stage"]
                started.add(stage)
                if stage == "train" and stage not in saved:
                    issue("Stage started before publication of its start state", stage=stage)
        if record.get("training_started"):
            for (point_id,) in db.execute("SELECT id FROM artifacts WHERE run_id=? AND kind='checkpoint'", (run_id,)):
                if point_id not in checkpoints:
                    issue("Missing checkpoint publication", item="checkpoint", artifact_id=point_id)
        if "evaluate" in record["stages"]:
            success = record["stages"]["evaluate"] == "succeeded"
            problem = planned_stage_problem(db, run_id, require_success=success)
            if problem or success and "evaluate" not in started:
                issue(problem or "Successful evaluation stage has no start record", stage="evaluate")
        report["issues"].extend(evaluation_input_issues(db, run_id))
        for row in db.execute("SELECT payload FROM events WHERE run_id=? AND kind='training_succeeded' "
                              "AND json_valid(payload)", (run_id,)):
            result = json.loads(row[0])["result"]
            if not isinstance(result, dict):
                issue("Invalid final training result", item="training_succeeded")
                continue
            artifact_reference("required_checkpoint", result.get("required_checkpoint"), kind="checkpoint", owner=run_id)
            artifact_reference("selected_checkpoint", result.get("checkpoint"), kind="checkpoint")
            try:
                gaps = usage.missing(db, run_id, result.get("usage_range"), final=True)
                if gaps:
                    issue("Incomplete final training usage", missing=gaps)
            except ExperimentError as exc:
                issue(exc.message, **exc.details)
        if record.get("training_started") != ("train" in started):
            issue("Training start flag disagrees with history", item="training_started")
        if (record["status"] == "succeeded" and record["stages"].get("train") == "succeeded"
                and "train" not in started):
            issue("Successful training has no start record", stage="train")
        from .disaster import verify_release

        try:
            verify_release(self, db, record)
        except (ExperimentError, KeyError, TypeError, ValueError) as exc:
            issue(f"Invalid administrative recovery: {exc}", item="disaster_recovery")

    def verify(self, run=None):
        with self.transaction() as db:
            if run is not None and not db.execute("SELECT 1 FROM runs WHERE id=?", (run,)).fetchone():
                raise ExperimentError("not_found", "Run not found", run_id=run)
            records = (db.execute("SELECT * FROM runs ORDER BY rowid") if run is None else
                       db.execute("SELECT * FROM runs WHERE id=?", (run,)))
            report = self.artifacts.verify(db, run)
            for row in records:
                report["checked"] += 1
                report["issues"].extend(verify_commits(db, row["id"]))
                try:
                    record = json.loads(row["record"])
                    for key in ("id", "branch", "sequence", "status"):
                        if record[key] != row[key]:
                            raise ValueError(f"{key} disagrees with the indexed run")
                    if not isinstance(record["config"], dict):
                        raise ValueError("Invalid run configuration")
                    if not isinstance(record["stages"], dict):
                        raise ValueError("Invalid stages")
                    report["issues"].extend(usage.verify_generated_uses(db, record, self.root))
                    self._verify_run(db, record, report, verify_source_files=run is not None)
                except (TypeError, ValueError, KeyError, sqlite3.ProgrammingError) as exc:
                    report["issues"].append({"item": "run_record", "run_id": row["id"],
                                             "reason": f"Invalid run record: {exc}"})
            if run is None:
                # Detect broken references even in tables without a public ID
                # (for example an aggregate whose input record was removed).
                for table, rowid, parent, _ in db.execute("PRAGMA foreign_key_check"):
                    report["issues"].append({"table": table, "row": rowid,
                                             "reason": f"Missing reference to {parent}"})
            else:
                report["ready"] = not report["issues"]
            return report
