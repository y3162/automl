"""Experiment admission, lineage and public project operations."""
from __future__ import annotations

import json
import hashlib
import logging
import math
import sqlite3
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import yaml

from automl.dataset import usage
from automl.dataset.catalog import verify_catalogs
from automl.paths import sync_path

from . import checkpoint_writes, engine, replay
from .admission import prepare_run
from .config import load_config, validate_config
from .errors import ExperimentError
from .evaluations import EvaluationHistory
from .recovery import recovery_point, with_branch_release
from .state import decode_states
from .store import Store, sqlite_busy


@dataclass
class _Inputs:
    checkpoint: dict | None
    parent: dict | None
    prediction: dict | None

    excluded: list

    def checkpoint_reference(self, args, resume):
        if resume:
            return args.get("checkpoint") or self.parent["id"]
        return args.get("initialize") or args.get("fork") or args.get("evaluate")

    def check_destination(self, store, db, args, resume):
        if args.get("new_branch") or args["branch"] is None:
            return
        branch = args["branch"]
        active = store.active_run(db, branch)
        if active:
            raise ExperimentError("branch_busy", "Branch already has an active run", active_run_id=active)
        if resume:
            last = store.last_training(db, branch)
            _require(last and last["id"] == self.parent["id"],
                     "The last training run changed during admission", branch=branch)
            current = with_branch_release(store, db, last)
            _require(current.get("admin_recovery") == self.parent.get("admin_recovery"),
                     "The branch recovery choice changed during admission", branch=branch)



@dataclass
class _RunPlan:
    config: dict
    manifest: dict
    tree: Path
    versions: dict
    warnings: list
    checkpoint_input: dict | None


def _require(condition, message, **details):
    if not condition:
        raise ExperimentError("invalid_request", message, **details)


def _next_resume_candidate(error, parent, checkpoint, *, fixed=False):
    return (not fixed and not parent.get("admin_recovery") and checkpoint["kind"] == "checkpoint"
            and error.details.get("restore_error") is True)


class Experiment(EvaluationHistory):
    """Run and inspect experiments in a transferable store rooted at `root`.

    The project at `source` supplies new code and resolves relative data paths.
    Workers use a frozen copy of the code that was validated at admission.
    """

    def __init__(self, root, *, source=None, read_only=False, existing=False):
        self.root = Path(root).resolve()
        self.source = Path.cwd() if source is None else Path(source).resolve()
        self._can_initialize = not (existing or read_only)
        super().__init__(Store(self.root, read_only=read_only, existing=existing, deferred=True))

    def branch(self, origin_run=None, *, checkpoint=None, request_id=None):
        """Create a branch and optionally record its originating run and checkpoint."""
        _require(request_id is None or isinstance(request_id, str) and request_id,
                 "Request ID must be a nonempty string")
        args = {"origin_run": origin_run, "checkpoint": checkpoint}
        if self._can_initialize and origin_run is None and checkpoint is None and not self.store.path.exists():
            self.store.initialize()
        with self.store.transaction(write=True) as db:
            previous = self.store.request(db, request_id, "branch", args)
            if previous is not None:
                return previous
            branch = self.store.create_branch(db, origin_run=origin_run, origin_checkpoint=checkpoint)
            self.store.receipt(db, request_id, "branch", args, branch)
            return branch

    def start(self, branch=None, config=None, *, initialize=None, evaluate=None,
              predictions=None, prediction_artifact=None, retain=None, fork=None,
              current_source=False, request_id=None):
        """Accept a run and launch it in the background.

        An existing branch returns a run ID. A fork returns both IDs.
        Supply a request ID to retrieve the same result on a retry.
        """
        if retain is not None:
            _require(isinstance(retain, (list, tuple)) and all(isinstance(n, str) and n for n in retain),
                     "retain requires a sequence of model parameter names")
        args = dict(branch=branch, config=str(config) if config is not None else None,
                    initialize=initialize, evaluate=evaluate,
                    predictions=str(predictions) if predictions is not None else None,
                    prediction_artifact=prediction_artifact, retain=None if retain is None else list(retain),
                    fork=fork, current_source=current_source)
        return self._submit("start", args, request_id)

    def label_checkpoint(self, run, label, checkpoint):
        """Attach or move a name in this run. Existing consumers keep their concrete input."""
        with self.store.transaction(write=True) as db:
            return self.store.artifacts.set_label(db, run, label, checkpoint)

    def resume(self, branch, *, checkpoint=None, new_branch=False, request_id=None):
        """Recover the source branch, or continue a named checkpoint in full on a new branch."""
        _require(isinstance(branch, str) and branch, "A source branch ID is required")
        _require(checkpoint is None or isinstance(checkpoint, str) and checkpoint, "Expected a concrete checkpoint ID")
        _require(type(new_branch) is bool, "new_branch requires a boolean")
        _require(not new_branch or checkpoint is not None, "A new branch requires a concrete checkpoint ID")
        args = {"branch": branch, "new_branch": new_branch}
        if checkpoint is not None:
            args["checkpoint"] = checkpoint
        return self._submit("resume", args, request_id)

    def _select(self, db, args, resume, rejected=None):
        branch = args["branch"]
        ref = args.get("fork") or args.get("initialize") or args.get("evaluate")
        parent = prediction = origin = None
        if branch is not None:
            origin = self.store.branch(db, branch)["origin_run"]
            active = self.store.active_run(db, branch)
            if active and not args.get("new_branch"):
                raise ExperimentError("branch_busy", "Branch already has an active run", active_run_id=active)
        if resume:
            if args.get("new_branch"):
                point = self.store.artifacts.get(db, args["checkpoint"])
                parent = self.store.run(db, point["run_id"])
                _require(parent["branch"] == branch and parent["training_started"],
                         "Checkpoint does not belong to a training run of the source branch", branch=branch)
            else:
                parent = self.store.last_training(db, branch)
                _require(parent, "This branch has no run that started training", branch=branch)
                parent = with_branch_release(self.store, db, parent)
            ref = parent["id"]
        excluded = []
        if resume and rejected:
            excluded = list(rejected.get(parent["id"], ()))
        checkpoint = None
        if ref is not None:
            if resume:
                checkpoint = recovery_point(self.store, db, parent, explicit=args.get("checkpoint"),
                                            new_branch=args.get("new_branch", False), excluded=excluded)
            else:
                checkpoint = self.store.artifacts.resolve(db, ref, excluded=excluded)
        if checkpoint:
            if not (resume and checkpoint["run_id"] == parent["id"]):
                parent = self.store.run(db, checkpoint["run_id"])
            if args.get("evaluate") and origin:
                prior = self.store.run(db, origin)
                if prior.get("mode") == "evaluate" and prior.get("initial_checkpoint") == checkpoint["id"]:
                    parent = prior
        if args.get("prediction_artifact") is not None:
            prediction = self.store.artifacts.get(db, args["prediction_artifact"])
            _require(prediction["kind"] in {"predictions", "prediction", "input_predictions", "artifact", "output"}
                     and len(prediction["files"]) == 1, "Expected a prediction file",
                     artifact_id=prediction["id"])
        return _Inputs(checkpoint, parent, prediction, excluded)

    def _submit(self, op, args, request_id):
        try:
            return self._prepare_submission(op, args, request_id)
        except (ExperimentError, OSError, sqlite3.Error, ValueError):
            if request_id is not None:
                with self.store.transaction() as db:
                    previous = self.store.request(db, request_id, op, args)
                if previous is not None:
                    return previous
            raise

    def _prepare_submission(self, op, args, request_id):
        resume = op == "resume"
        _require(not self.store.read_only, "Experiment was opened read-only")
        with self.store.transaction() as db:
            previous = self.store.request(db, request_id, op, args)
            if previous is None and not resume:
                self._check_arguments(args)
            active = None if args.get("new_branch") else self.store.active_run(db, args["branch"])
        if previous is not None:
            self.status(previous["run_id"] if isinstance(previous, dict) else previous, reconcile=True)
            return previous
        if active:
            self.status(active, reconcile=True)

        # Keep the selected concrete ID while slow plugin checks run outside
        # the write lock. Only a task-specific restore failure can advance a
        # same-branch recovery to the next candidate.
        rejected = {}
        recovery_owner = None
        while True:
            with self.store.transaction() as db:
                previous = self.store.request(db, request_id, op, args)
                if previous is not None:
                    return previous
                inputs = self._select(db, args, resume, rejected)
                if resume:
                    _require(recovery_owner is None or inputs.parent["id"] == recovery_owner,
                             "The last training run changed during recovery", branch=args["branch"])
                    recovery_owner = inputs.parent["id"]
            with prepare_run(self.store) as (run, directory), ExitStack() as stack:
                cp = inputs.checkpoint
                if cp and cp["kind"] == "checkpoint":
                    with self.store.transaction(write=True) as db:
                        previous = self.store.request(db, request_id, op, args)
                        if previous is not None:
                            return previous
                        inputs.check_destination(self.store, db, args, resume)
                        self.store.artifacts.acquire(db, cp["id"], "prepare:" + run)
                try:
                    plan = self._prepare(args, inputs, resume, directory)
                except KeyboardInterrupt as exc:
                    if not resume:
                        raise
                    raise ExperimentError("search_incomplete", "Resume checkpoint search was interrupted",
                                          run_id=recovery_owner, excluded=inputs.excluded) from exc
                except ExperimentError as exc:
                    if resume and exc.details.get("validation_incomplete"):
                        raise ExperimentError("search_incomplete", exc.message, run_id=recovery_owner,
                                              excluded=inputs.excluded, checkpoint_id=cp["id"]) from exc
                    fixed = args.get("new_branch") or (cp is not None and cp["id"] == args.get("checkpoint"))
                    if not resume or not _next_resume_candidate(exc, inputs.parent, cp, fixed=fixed):
                        raise
                    rejected[recovery_owner] = [*inputs.excluded, {"checkpoint_id": cp["id"], "reason": str(exc)}]
                    continue
                if resume and args.get("checkpoint"):
                    _require(cp["id"] == args["checkpoint"],
                             "Use a new branch to continue from an earlier checkpoint",
                             selected=cp["id"], requested=args["checkpoint"])
                predictions = self._prediction_bytes(args, inputs.prediction)
                replay.write_manifest(self.root, run, plan.manifest)
                config_file = directory / "config.yaml"
                config_file.write_text(yaml.safe_dump(plan.config, sort_keys=False), encoding="utf-8")
                sync_path(config_file)
                staged = {}
                if cp:
                    data = self.store.artifacts._checked_file(cp, "states", load=True)
                    staged["input_checkpoint_artifact"] = stack.enter_context(self.store.artifacts.stage(
                        run, "input_checkpoint", {"states": data}, details=plan.checkpoint_input))
                if predictions is not None:
                    staged["input_predictions_artifact"] = stack.enter_context(self.store.artifacts.stage(
                        run, "input_predictions", {"predictions": predictions}, details={
                            "external_path": args.get("predictions"), "artifact_id": args.get("prediction_artifact"),
                            "run_id": inputs.prediction["run_id"] if inputs.prediction else None,
                            "source_kind": inputs.prediction["kind"] if inputs.prediction else None,
                            "source_name": next(iter(inputs.prediction["files"])) if inputs.prediction else None,
                            "predictions_sha256": hashlib.sha256(predictions).hexdigest(),
                            "predictions_size": len(predictions)}))
                for path in (directory, directory.parent, self.root):
                    sync_path(path)
                try:
                    with self.store.transaction(write=True) as db:
                        previous = self.store.request(db, request_id, op, args)
                        if previous is not None:
                            return previous
                        inputs.check_destination(self.store, db, args, resume)
                        branch = self._reserve(db, run, args, inputs, resume, plan)
                        for field, publish in staged.items():
                            self.store.update_run(db, run, **{field: publish(db)})
                        result = {"run_id": run, "branch_id": branch} if args.get("fork") or args.get("new_branch") else run
                        self.store.artifacts.release(db, "prepare:" + run)
                        self.store.receipt(db, request_id, op, args, result)
                except Exception:
                    # A driver may lose the commit response. Only this submitter owns this ID.
                    with self.store.transaction() as db:
                        if not db.execute("SELECT 1 FROM runs WHERE id=?", (run,)).fetchone():
                            raise
                    result = {"run_id": run, "branch_id": branch} if args.get("fork") or args.get("new_branch") else run
                break
        for warning in plan.warnings:
            logging.getLogger(__name__).warning("Resuming %s with dependency change: %s", run, warning)
        self._launch(run, plan)
        return result

    @staticmethod
    def _check_arguments(args):
        _require((args["branch"] is None) != (args["fork"] is None), "Specify exactly one of branch and fork")
        targets = ("evaluate", "prediction_artifact", "predictions", "initialize", "fork")
        _require(sum(args[key] is not None for key in targets) <= 1,
                 "Specify a single initialization or evaluation input")
        for key in targets:
            if args[key] is not None:
                _require(isinstance(args[key], str) and args[key], f"Expected a nonempty {key} reference")
        _require(args["retain"] is None or args["initialize"] or args["fork"],
                 "retain requires a checkpoint for initialization")
        _require(not args["current_source"] or args["evaluate"], "current_source requires checkpoint evaluation")
        _require(args["config"] is not None or args["evaluate"], "A configuration file is required")

    def _checkpoint_versions(self, point, parent):
        """Check the immutable bindings recorded at this particular training boundary."""
        field = "checkpoint_id" if point["kind"] == "checkpoint" else "artifact_id"
        event = "checkpoint" if point["kind"] == "checkpoint" else "start_state_saved"
        with self.store.transaction() as db:
            publications = db.execute(
                "SELECT payload FROM events "
                "WHERE run_id=? AND kind=? AND json_valid(payload) AND json_extract(payload,?)=?",
                (parent["id"], event, "$." + field, point["id"]),
            ).fetchall()
            _require(len(publications) == 1, "Missing or ambiguous dataset bindings at recovery point",
                     checkpoint_id=point["id"])
            published = json.loads(publications[0][0])
            if point["kind"] == "checkpoint":
                try:
                    checkpoint_writes.verify_publication(self.store, db, point, published)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise ExperimentError("invalid_request", f"Invalid checkpoint save attempt: {exc}",
                                          checkpoint_id=point["id"], restore_error=True) from exc
        return self.store.artifacts.dataset_bindings(point, parent, published)

    def _prepare(self, args, inputs, resume, directory):
        parent = inputs.parent
        evaluate = args.get("evaluate") is not None
        inherit = resume or evaluate
        parent_manifest = base = None
        producer_models = {}
        checkpoint_input = None
        if inputs.checkpoint:
            owner = inputs.checkpoint["run_id"]
            with self.store.transaction() as db:
                producer = self.store.run(db, owner)
            replay.require_source_execution(producer)
            producer_manifest, producer_config = replay.accepted_replay(self.root, producer)
            checkpoint_input = self.store.artifacts.input_identity(inputs.checkpoint, inputs.checkpoint_reference(args, resume),
                                                                  producer)
            if inherit:
                parent_manifest, base = ((producer_manifest, producer_config) if owner == parent["id"]
                                         else replay.accepted_replay(self.root, parent))
            if evaluate:
                names = inputs.checkpoint["details"]["model_names"]
                producer_models = {name: producer_config["components"][name] for name in names}
                if not args["current_source"]:
                    base = {**base, "components": {**base["components"], **producer_models}}
            if not inherit or args.get("current_source") or owner != parent["id"]:
                replay.restore_source(self.root, producer_manifest["source_id"])
        parent_specs = base["components"] if base else (parent["config"]["components"] if parent else {})
        warnings = []
        if evaluate:
            base = {**base, "plan": ["evaluate"]}
        raw = load_config(args.get("config"), self.source, base=base)
        if not resume and raw.get("plan") in (["train"], ["evaluate"], ["train", "evaluate"]):
            training = "train" in raw["plan"]
            has_target = any(args.get(key) is not None for key in ("evaluate", "predictions", "prediction_artifact"))
            _require(not training or not has_target, "An evaluation input requires an evaluation-only plan")
            _require(training or not (args.get("initialize") or args.get("fork")),
                     "Model initialization requires a training plan")
        if parent_manifest and not args.get("current_source"):
            source_id = parent_manifest["source_id"]
        else:
            source_id = replay.capture_source(self.root, self.source, staging_directory=directory)
        tree = replay.restore_source(self.root, source_id)
        if resume:
            checkpoint_versions = self._checkpoint_versions(inputs.checkpoint, parent)
            issues = replay.verify_replay(self.root, parent["id"], self.source,
                                          versions=checkpoint_versions,
                                          expected_manifest=parent.get("manifest_sha256"),
                                          execution_environment=parent.get("execution_environment"))
            warnings = [issue for issue in issues if issue.get("severity") == "warning"]
            issues = [issue for issue in issues if issue.get("severity") != "warning"]
            _require(not issues, "Cannot reproduce the training conditions", issues=issues)

        options = {}
        if inherit:
            with self.store.transaction() as db:
                data = self.store.artifacts.read(db, inputs.checkpoint["id"], "states")
            states = decode_states(data)
            if resume:
                options["resume_state"] = states
                options["models"] = states["models"]
            elif isinstance(raw.get("components"), dict):
                options["models"] = {
                    name: state for name, state in states["models"].items()
                    if args["current_source"] or raw["components"].get(name) != base["components"].get(name)
                }
        if (raw.get("plan") == ["evaluate"] and not evaluate and
                args.get("prediction_artifact") is None and args.get("predictions") is None):
            options["evaluation_input"] = "measurements"
        dependencies = parent_manifest["environment"] if resume else ()
        config, files, environment = validate_config(raw, self.source, code_source=tree, store_root=self.root,
                                                     required_dependencies=dependencies, **options)
        if evaluate and not args["current_source"]:
            _require(all(config["components"].get(name) == spec for name, spec in producer_models.items()),
                     "Evaluation configuration changes the checkpoint model. Use current_source for an explicit comparison.")
        if resume:
            _require(replay.manifest_digest(config) == replay.manifest_digest(base),
                     "Component validation changed accepted resume settings", run_id=parent["id"])
            config = base
        manifest = (parent_manifest if resume and directory is None else
                    replay.build_manifest(source_id, config, files, root=self.root, source=self.source,
                                          environment=environment, staging_directory=directory))
        versions = {}
        if resume:
            versions = checkpoint_versions
        elif parent:
            inherited = {**parent.get("versions", {}), **parent.get("dataset_versions", {})}
            versions = {name: version for name, version in inherited.items()
                        if name in config["components"] and config["components"][name] == parent_specs.get(name)}
        return _RunPlan(config, manifest, tree, versions, warnings, checkpoint_input)

    def _prediction_bytes(self, args, prediction):
        if prediction:
            with self.store.transaction() as db:
                return self.store.artifacts.read(db, prediction["id"], next(iter(prediction["files"])))
        if args.get("predictions") is not None:
            try:
                return (self.source / args["predictions"]).read_bytes()
            except OSError as exc:
                raise ExperimentError("invalid_request", f"Cannot read predictions: {exc}",
                                      path=args["predictions"]) from exc
        return None

    def _reserve(self, db, run, args, inputs, resume, plan):
        checkpoint, parent, prediction = inputs.checkpoint, inputs.parent, inputs.prediction
        config = plan.config
        branch = args["branch"]
        checkpoint_id = checkpoint["id"] if checkpoint else None
        if args.get("fork") or args.get("new_branch"):
            branch = self.store.create_branch(db, origin_run=parent["id"], origin_checkpoint=checkpoint_id, resolved=True)
        training = "train" in config["plan"]
        if training and not resume:
            _require(self.store.last_training(db, branch) is None,
                     "Training has already started on this branch. Resume it or create a new branch.", branch=branch)
        reference = inputs.checkpoint_reference(args, resume)
        fields = {
            "admission_version": 2, "initial_checkpoint": checkpoint_id, "initial_state_kind": checkpoint["kind"] if checkpoint else None,
            "initial_checkpoint_run": checkpoint["run_id"] if checkpoint else None,
            "checkpoint_reference": reference, "new_branch": bool(args.get("new_branch")), "current_source": bool(args.get("current_source")),
            "resume_from": parent["id"] if resume else None,
            "resume_checkpoint": checkpoint_id if resume else None,
            "mode": "resume" if resume else "train" if training else "evaluate",
            "retain": args.get("retain"), "versions": plan.versions,
            "manifest_sha256": replay.manifest_digest(plan.manifest),
            "source_id": plan.manifest["source_id"], "prediction_artifact": args.get("prediction_artifact"),
            "prediction_run": prediction["run_id"] if prediction else None,
            "predictions": args.get("predictions"), **engine.launch_owner(),
            "execution_environment_expected": any(
                (plan.tree / prefix / "automl/experiment/dependencies.py").is_file()
                for prefix in ("src", "")
            ),
        }
        self.store.create_run(db, branch, config, run_id=run, **fields)
        if inputs.excluded or (checkpoint and checkpoint["kind"] == "start_state"):
            self.store.event(db, run, "recovery_selected", {"selected": checkpoint_id, "kind": checkpoint["kind"],
                                                            "excluded": inputs.excluded, "reference": reference})
        for warning in plan.warnings:
            self.store.event(db, run, "dependency_warning", warning)
        if args.get("evaluate"):
            previous = parent["config"]["components"]
            changed = {key: spec for key, spec in config["components"].items() if previous.get(key) != spec}
            self.store.event(db, run, "evaluation_conditions", {
                "origin_run": parent["id"], "checkpoint": checkpoint_id, "changes": changed,
                "previous_source": parent.get("source_id"), "source": plan.manifest["source_id"]})
        return branch

    def _launch(self, run, plan):
        try:
            engine.launch(self.store, run, tree=plan.tree, source=self.source)
        except Exception as exc:
            with self.store.transaction(write=True) as db:
                engine.fail_launch(self.store, db, run, str(exc))

    def stop(self, run):
        engine.stop(self.store, run)

    def status(self, run, *, reconcile=False, verify_resume=False):
        """Inspect the run, optionally exercising the recorded restore path."""
        record = engine.status(self.store, run, reconcile=reconcile and not self.store.read_only)
        if not verify_resume or record.get("resume_availability", {}).get("state") != "candidate_unverified":
            return record
        return self._verified_resume_status(record)

    def _verify_resume_checkpoint(self, record, checkpoint):
        self._prepare({}, _Inputs(checkpoint, record, None, []), True, None)

    def _verified_resume_status(self, record):
        checked = []
        run = record["id"]
        try:
            while True:
                with self.store.transaction() as db:
                    owner = with_branch_release(self.store, db, record)
                    checkpoint = recovery_point(self.store, db, owner, excluded=checked)
                try:
                    self._verify_resume_checkpoint(owner, checkpoint)
                    if checkpoint["kind"] == "checkpoint":
                        with self.store.transaction() as db:
                            current = self.store.artifacts.get(db, checkpoint["id"])
                        if current != checkpoint:
                            raise ExperimentError("invalid_request", "Checkpoint changed during restore verification",
                                                  restore_error=True)
                except ExperimentError as exc:
                    if not _next_resume_candidate(exc, owner, checkpoint):
                        raise
                    checked.append({"checkpoint_id": checkpoint["id"], "reason": exc.message})
                else:
                    return {**record, "resume_checkpoint_available": checkpoint["id"],
                            "resume_availability": {"state": "restore_verified", "checkpoint_id": checkpoint["id"],
                                                    "excluded": checked}}
        except KeyboardInterrupt:
            return {**record, "resume_availability": {"state": "search_incomplete", "excluded": checked,
                                                     "reason": "Resume checkpoint search was interrupted"}}
        except ExperimentError as exc:
            state = "search_incomplete" if exc.details.get("validation_incomplete") else "unusable"
            return {**record, "resume_reason": exc.message,
                    "resume_availability": {"state": state, "reason": exc.message,
                                            "excluded": checked, "issue": exc.as_dict()}}

    def wait(self, run, *, timeout=None):
        if timeout is not None:
            _require(isinstance(timeout, (int, float)) and math.isfinite(timeout) and timeout >= 0,
                     "timeout must be a finite, nonnegative number of seconds")
        deadline = None if timeout is None else time.monotonic() + timeout
        record = None
        while True:
            if record is not None and deadline is not None and time.monotonic() >= deadline:
                return record
            try:
                record = engine.status(self.store, run, reconcile=True, deadline=deadline)
            except sqlite3.OperationalError as exc:
                if deadline is None or not sqlite_busy(exc):
                    raise
                if record is not None:
                    return record
                raise ExperimentError("deadline_exceeded", "Could not read run state within the deadline",
                                      operation="wait", run_id=run) from exc
            if record["status"] not in ("accepted", "running"):
                return record
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return record
            time.sleep(0.1 if remaining is None else min(remaining, 0.1))

    def delete_checkpoint(self, checkpoint_id):
        return self.store.artifacts.delete(checkpoint_id)

    def cleanup_checkpoint_writes(self, run):
        """Collect unreferenced staging files from settled checkpoint failures."""
        with self.store.transaction(write=True) as db:
            return checkpoint_writes.cleanup(self.store, db, self.store.run(db, run))

    def gc_sources(self, *, quiescent=False, apply=False):
        """Inspect or collect source archives after stopping canonical writers."""
        from .source_gc import collect

        return collect(self.store, quiescent=quiescent, apply=apply)

    def backup(self, destination, *, quiescent=False):
        """Make a paired backup after all canonical writers have been stopped."""
        from .backup import backup

        return backup(self, destination, quiescent=quiescent)

    @staticmethod
    def check_backup(bundle, *, expected=None):
        """Check the backup and optionally compare an independent expected point."""
        from .backup import check_backup

        return check_backup(bundle, expected=expected)

    @staticmethod
    def restore_backup(bundle, destination, *, expected=None):
        """Restore a checked backup into a new or empty canonical directory."""
        from .backup import restore_backup

        return restore_backup(bundle, destination, expected=expected)

    def recover(self, run, *, checkpoint, reason, verify_isolation, request_id=None):
        """Administratively release an unconfirmed run after an external fence."""
        from .disaster import recover

        return recover(self, run, checkpoint=checkpoint, reason=reason,
                       verify_isolation=verify_isolation, request_id=request_id)

    def history(self, run=None, *, summary=False):
        return self.store.history(run, summary=summary)

    def training_usage(self, run, *, checkpoint=None, process=None, batch_id=None):
        """Read received inputs, or only the committed inputs at the named checkpoint."""
        with self.store.transaction() as db:
            self.store.run(db, run)
            return usage.read_usage(db, run, checkpoint=checkpoint, process=process, batch_id=batch_id)

    def search_training_usage(self, run, *, condition, minimum=None, maximum=None, checkpoint=None,
                              include_provisional=False):
        """Find occurrences with a recorded numeric condition in the inclusive range."""
        with self.store.transaction() as db:
            self.store.run(db, run)
            return list(usage.search(db, run, condition=condition, minimum=minimum, maximum=maximum,
                                     checkpoint=checkpoint, include_provisional=include_provisional,
                                     store=self.root))

    def tracking_revisions(self):
        return self.store.tracking_revisions()

    def tracking_boundary(self, run):
        """Confirm an active run when possible before projecting the persisted state."""
        return engine.tracking_boundary(self.store, run)

    def tracking_snapshot(self, run, *, after=None):
        return self.store.tracking_snapshot(run, after=after)

    def verify(self, run=None):
        report = self.store.verify(run)
        report["warnings"] = []
        records = []
        ids = [run] if run is not None else self.tracking_revisions()
        unreadable = {issue["run_id"] for issue in report["issues"] if issue.get("item") == "run_record"}
        for run_id in ids:
            if run_id in unreadable:
                continue
            with self.store.transaction() as db:
                record = self.store.run(db, run_id)
                ledger_issues = replay.verify_worker_environment(db, record, warn_legacy=run is not None)
            records.append(record)
            if not record.get("source_id") or not record.get("manifest_sha256"):
                report["issues"].append({"run_id": run_id, "item": "replay",
                                         "reason": "Missing accepted source or replay manifest identity"})
                continue
            issues = replay.verify_replay(self.root, run_id, self.source, check_environment=run is not None,
                                          versions=record.get("dataset_versions", {}),
                                          expected_manifest=record.get("manifest_sha256"),
                                          expected_source=record.get("source_id"), database_config=record["config"],
                                          execution_environment=record.get("execution_environment"))
            issues.extend(ledger_issues)
            failure = record.get("worker_error") or {}
            if failure.get("code") == "source_inconsistency":
                issues.append({"run_id": run_id, "item": "source_execution", "source_id": record["source_id"],
                               "reason": failure["message"]})
            for issue in issues:
                report["warnings" if issue.get("severity") == "warning" else "issues"].append(issue)
            if run is not None and not any(i.get("severity") != "warning" for i in issues):
                try:
                    self._verify_execution(record)
                except (ExperimentError, KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
                    report["issues"].append({"run_id": run, "item": "execution", "reason": str(exc)})
                try:
                    report["issues"].extend(self._verify_evaluation_inputs(record))
                except (ExperimentError, KeyError, ValueError, TypeError) as exc:
                    report["issues"].append({"run_id": run, "item": "evaluation_input", "reason": str(exc)})
        if run is None:
            checked, issues = verify_catalogs(self.root, records)
            report["checked"] += checked
            report["issues"].extend(issues)
        report["ready"] = not report["issues"]
        return report

    def _verify_execution(self, record):
        """Exercise component validation and, when available, the selected restore path."""
        run = record["id"]
        manifest = replay.read_manifest(self.root, run)
        config = replay.accepted_config(self.root, run, manifest, record["config"])
        options = {}
        with self.store.transaction() as db:
            point = None
            if record.get("training_started") and record.get("trainer_supports_resume"):
                if db.execute("SELECT 1 FROM artifacts WHERE run_id=? AND kind='checkpoint' "
                              "AND checkpoint_state='retained'", (run,)).fetchone():
                    point = recovery_point(self.store, db, record)
                elif record.get("mode") == "resume" and record["status"] in {"failed", "interrupted"}:
                    if not db.execute("SELECT 1 FROM artifacts WHERE run_id=? AND kind='checkpoint'",
                                      (run,)).fetchone():
                        point = recovery_point(self.store, db, record)
            if point:
                states = decode_states(self.store.artifacts.read(db, point["id"], "states"))
                options.update(models=states["models"], resume_state=states)
        tree = replay.restore_source(self.root, manifest["source_id"])
        validate_config(config, self.source, code_source=tree, store_root=self.root, **options)

    def _verify_evaluation_inputs(self, record):
        """Check retained predictions or construct the model that a measurement used."""
        from .checkpoint_model import checkpoint_model_input, evaluation_checkpoint, evaluation_models

        run = record["id"]
        issues = []
        cursor = None
        while True:
            page = self.list_evaluations(run, limit=100, cursor=cursor)
            for evaluation in page["evaluations"]:
                eid = evaluation["evaluation_id"]
                error = evaluation.get("error") or {}
                if error.get("code") == "source_inconsistency":
                    issues.append({**error["details"], "run_id": run, "evaluation_id": eid,
                                   "item": "source_execution", "reason": error["message"]})
                    continue
                target = evaluation["target"] or {}
                measurement = evaluation["measurement"] or {}
                kind = measurement.get("input_kind")
                checkpoint = target.get("checkpoint_id")
                try:
                    if kind == "predictions":
                        self.read_evaluation_predictions(run, eid)
                    elif kind == "model" or checkpoint:
                        with self.store.transaction() as db:
                            original = None
                            if checkpoint:
                                components = evaluation["conditions"].get("components", record["config"]["components"])
                                original, resolved = checkpoint_model_input(self.store, db, record, target, components)
                                if any(field in target and target[field] != resolved[field]
                                       for field in ("model_definitions", "model_source_id", "source_run")):
                                    raise ValueError("Evaluation Model definitions or source disagree with its input")
                                target = {**target, **resolved}
                            definitions = target["model_definitions"]
                            source_id = target.get("model_source_id")
                            if not source_id or not definitions or any(spec is None for spec in definitions.values()):
                                raise ValueError("Evaluation has no recorded restore definition for every model")
                            copy_id = target.get("input_checkpoint_artifact")
                            if copy_id or original and original["checkpoint_state"] == "retained":
                                snapshot = evaluation_checkpoint(self.store, db, record, checkpoint, copy_id)
                            else:
                                artifact = measurement.get("input_artifact")
                                if artifact is None:
                                    raise ValueError("Evaluation did not retain its actual Model state")
                                snapshot = self.store.artifacts.read(db, artifact, "states")
                        with evaluation_models(snapshot, definitions, source_id=source_id, root=self.source,
                                               store=self.root, identities=target.get("model_identities")):
                            pass
                except (ExperimentError, KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
                    issues.append({"run_id": run, "evaluation_id": eid, "item": "evaluation_input",
                                   "reason": str(exc)})
            cursor = page["next_cursor"]
            if cursor is None:
                return issues
