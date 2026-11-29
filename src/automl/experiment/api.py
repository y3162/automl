"""Experiment admission, lineage and public project operations."""
from __future__ import annotations

import logging
import math
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import yaml

from automl.dataset import usage
from automl.dataset.catalog import verify_catalogs
from automl.paths import sync_path

from . import engine, replay
from .admission import prepare_run
from .config import load_config, validate_config
from .errors import ExperimentError
from .evaluations import EvaluationHistory
from .recovery import recovery_point
from .state import decode_states
from .store import Store


@dataclass
class _Inputs:
    checkpoint: dict | None
    parent: dict | None
    prediction: dict | None

    excluded: list
    revisions: dict

    def current(self, store, db, args, resume):
        if store.active_run(db, args["branch"]):
            return False
        if resume and store.last_training(db, args["branch"])["id"] != self.parent["id"]:
            return False
        return all(db.execute("SELECT revision FROM runs WHERE id=?", (run,)).fetchone()[0] == revision
                   for run, revision in self.revisions.items())


@dataclass
class _RunPlan:
    config: dict
    manifest: dict
    tree: Path
    versions: dict
    warnings: list


def _require(condition, message, **details):
    if not condition:
        raise ExperimentError("invalid_request", message, **details)


class Experiment(EvaluationHistory):
    """Run and inspect experiments in a transferable store rooted at `root`.

    The project at `source` supplies new code and resolves relative data paths.
    Workers use a frozen copy of the code that was validated at admission.
    """

    def __init__(self, root, *, source=None, read_only=False):
        self.root = Path(root).resolve()
        self.source = Path.cwd() if source is None else Path(source).resolve()
        super().__init__(Store(self.root, read_only=read_only))

    def branch(self, origin_run=None, *, checkpoint=None, request_id=None):
        """Create a branch and optionally record its originating run and checkpoint."""
        args = {"origin_run": origin_run, "checkpoint": checkpoint}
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

    def resume(self, branch, *, checkpoint=None, request_id=None):
        """Continue from the latest usable checkpoint of the last run that trained."""
        args = {"branch": branch}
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
            if active:
                raise ExperimentError("branch_busy", "Branch already has an active run", active_run_id=active)
        if resume:
            parent = self.store.last_training(db, branch)
            _require(parent, "This branch has no run that started training", branch=branch)
            ref = parent["id"]
        excluded = []
        if resume and rejected:
            revision = db.execute("SELECT revision FROM runs WHERE id=?", (parent["id"],)).fetchone()[0]
            excluded = list(rejected.get((parent["id"], revision), ()))
        checkpoint = None
        if ref is not None:
            if resume:
                checkpoint = recovery_point(self.store, db, parent, explicit=args.get("checkpoint"), excluded=excluded)
            else:
                checkpoint = self.store.artifacts.resolve(db, ref, excluded=excluded)
        if checkpoint:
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
        owners = {item["run_id"] for item in (checkpoint, prediction) if item}
        if parent:
            owners.add(parent["id"])
        revisions = {run: db.execute("SELECT revision FROM runs WHERE id=?", (run,)).fetchone()[0] for run in owners}
        return _Inputs(checkpoint, parent, prediction, excluded, revisions)

    def _submit(self, op, args, request_id):
        resume = op == "resume"
        _require(not self.store.read_only, "Experiment was opened read-only")
        with self.store.transaction() as db:
            previous = self.store.request(db, request_id, op, args)
            if previous is None and not resume:
                self._check_arguments(args)
            active = self.store.active_run(db, args["branch"])
        if previous is not None:
            self.status(previous["run_id"] if isinstance(previous, dict) else previous, reconcile=True)
            return previous
        if active:
            self.status(active, reconcile=True)

        # Plugins can be slow. Validate outside the write lock and resolve
        # mutable references again in the transaction reserving the run.
        rejected = {}
        while True:
            with self.store.transaction() as db:
                previous = self.store.request(db, request_id, op, args)
                if previous is not None:
                    return previous
                inputs = self._select(db, args, resume, rejected)
            with prepare_run(self.store) as (run, directory), ExitStack() as stack:
                cp = inputs.checkpoint
                if cp and cp["kind"] == "checkpoint":
                    with self.store.transaction(write=True) as db:
                        if not inputs.current(self.store, db, args, resume):
                            continue
                        self.store.artifacts.acquire(db, cp["id"], "prepare:" + run)
                try:
                    plan = self._prepare(args, inputs, resume, directory)
                except ExperimentError as exc:
                    if (not resume or args.get("checkpoint") or not exc.details.get("restore_error")
                            or inputs.checkpoint["kind"] != "checkpoint"):
                        raise
                    key = (inputs.parent["id"], inputs.revisions[inputs.parent["id"]])
                    rejected[key] = [*inputs.excluded, {"checkpoint_id": inputs.checkpoint["id"], "reason": str(exc)}]
                    continue
                predictions = self._prediction_bytes(args, inputs.prediction)
                replay.write_manifest(self.root, run, plan.manifest)
                config_file = directory / "config.yaml"
                config_file.write_text(yaml.safe_dump(plan.config, sort_keys=False), encoding="utf-8")
                sync_path(config_file)
                staged = {}
                if cp:
                    data = self.store.artifacts._checked_file(cp, "states", load=True)
                    staged["input_checkpoint_artifact"] = stack.enter_context(self.store.artifacts.stage(
                        run, "input_checkpoint", {"states": data}, details={"checkpoint_id": cp["id"]}))
                if predictions is not None:
                    staged["input_predictions_artifact"] = stack.enter_context(self.store.artifacts.stage(
                        run, "input_predictions", {"predictions": predictions}, details={
                            "external_path": args.get("predictions"), "artifact_id": args.get("prediction_artifact"),
                            "run_id": inputs.prediction["run_id"] if inputs.prediction else None}))
                for path in (directory, directory.parent, self.root):
                    sync_path(path)
                try:
                    with self.store.transaction(write=True) as db:
                        previous = self.store.request(db, request_id, op, args)
                        if previous is not None:
                            return previous
                        if not inputs.current(self.store, db, args, resume):
                            continue
                        branch = self._reserve(db, run, args, inputs, resume, plan)
                        for field, publish in staged.items():
                            self.store.update_run(db, run, **{field: publish(db)})
                        result = {"run_id": run, "branch_id": branch} if args.get("fork") else run
                        self.store.artifacts.release(db, "prepare:" + run)
                        self.store.receipt(db, request_id, op, args, result)
                except Exception:
                    # A driver may lose the commit response. Only this submitter owns this ID.
                    with self.store.transaction() as db:
                        if not db.execute("SELECT 1 FROM runs WHERE id=?", (run,)).fetchone():
                            raise
                    result = {"run_id": run, "branch_id": branch} if args.get("fork") else run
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

    def _prepare(self, args, inputs, resume, directory):
        parent = inputs.parent
        evaluate = args.get("evaluate") is not None
        inherit = resume or evaluate
        parent_manifest = replay.read_manifest(self.root, parent["id"]) if inherit else None
        if resume:
            _require(parent_manifest is not None, "Cannot verify the accepted resume config without its replay manifest",
                     run_id=parent["id"])
        if evaluate and not parent_manifest:
            _require(args.get("current_source"), "Checkpoint has no recorded model source. Select current_source explicitly.",
                     run_id=parent["id"])
        if inherit and (parent.get("source_id") or parent.get("manifest_sha256")):
            _require(parent_manifest is not None, "The recorded replay manifest is missing", run_id=parent["id"])
            expected = parent.get("manifest_sha256")
            _require(parent_manifest.get("source_id") == parent["source_id"]
                     and (expected is None or replay.manifest_digest(parent_manifest) == expected),
                     "The recorded replay manifest has changed", run_id=parent["id"])
        base = None
        if inherit:
            base = (replay.accepted_config(self.root, parent["id"], parent_manifest, parent["config"])
                    if parent_manifest else parent["config"])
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
        if resume and parent_manifest:
            issues = replay.verify_replay(self.root, parent["id"], self.source,
                                          versions=parent.get("dataset_versions", {}),
                                          expected_manifest=parent.get("manifest_sha256"))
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
        dependencies = set(parent_manifest.get("environment", ())) if resume and parent_manifest else set()
        config, files = validate_config(raw, self.source, code_source=tree, store_root=self.root,
                                        dependencies=dependencies, **options)
        if resume:
            _require(replay.manifest_digest(config) == replay.manifest_digest(base),
                     "Component validation changed accepted resume settings", run_id=parent["id"])
            config = base
        manifest = replay.build_manifest(source_id, config, files, root=self.root, source=self.source,
                                         dependencies=dependencies, staging_directory=directory)
        if inherit and not parent_manifest:
            manifest["unrecorded_parent_source"] = parent["id"]
        versions = {}
        if parent:
            inherited = {**parent.get("versions", {}), **parent.get("dataset_versions", {})}
            versions = {name: version for name, version in inherited.items()
                        if name in config["components"] and config["components"][name] == parent_specs.get(name)}
        return _RunPlan(config, manifest, tree, versions, warnings)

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
        if args.get("fork"):
            branch = self.store.create_branch(db, origin_run=parent["id"], origin_checkpoint=checkpoint_id, resolved=True)
        training = "train" in config["plan"]
        if training and not resume:
            _require(self.store.last_training(db, branch) is None,
                     "Training has already started on this branch. Resume it or create a new branch.", branch=branch)
        reference = (args.get("checkpoint") or parent["id"]) if resume else args.get("initialize") or args.get("fork") or args.get("evaluate")
        fields = {
            "admission_version": 2, "initial_checkpoint": checkpoint_id, "initial_state_kind": checkpoint["kind"] if checkpoint else None,
            "checkpoint_reference": reference,
            "resume_from": parent["id"] if resume else None,
            "resume_checkpoint": checkpoint_id if resume else None,
            "mode": "resume" if resume else "train" if training else "evaluate",
            "retain": args.get("retain"), "versions": plan.versions,
            "manifest_sha256": replay.manifest_digest(plan.manifest),
            "source_id": plan.manifest["source_id"], "prediction_artifact": args.get("prediction_artifact"),
            "prediction_run": prediction["run_id"] if prediction else None,
            "predictions": args.get("predictions"), **engine.launch_owner(),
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

    def status(self, run, *, reconcile=False):
        return engine.status(self.store, run, reconcile=reconcile and not self.store.read_only)

    def wait(self, run, *, timeout=None):
        if timeout is not None:
            _require(isinstance(timeout, (int, float)) and math.isfinite(timeout) and timeout >= 0,
                     "timeout must be a finite, nonnegative number of seconds")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            record = self.status(run, reconcile=True)
            if record["status"] not in ("accepted", "running"):
                return record
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return record
            time.sleep(0.1 if remaining is None else min(remaining, 0.1))

    def delete_checkpoint(self, checkpoint_id):
        return self.store.artifacts.delete(checkpoint_id)

    def history(self, run=None, *, summary=False):
        return self.store.history(run, summary=summary)

    def training_usage(self, run, *, checkpoint=None, process=None, batch_id=None):
        """Read received inputs, or only the committed inputs at the named checkpoint."""
        with self.store.transaction() as db:
            self.store.run(db, run)
            return usage.read_usage(db, run, checkpoint=checkpoint, process=process, batch_id=batch_id)

    def tracking_revisions(self):
        return self.store.tracking_revisions()

    def tracking_snapshot(self, run):
        return self.store.tracking_snapshot(run)

    def verify(self, run=None):
        report = self.store.verify(run)
        report["warnings"] = []
        records = []
        ids = [run] if run is not None else self.tracking_revisions()
        unreadable = {issue["run_id"] for issue in report["issues"] if issue.get("item") == "run_record"}
        for run_id in ids:
            if run_id in unreadable:
                continue
            record = self.store.status(run_id)
            records.append(record)
            if run is not None or record.get("source_id"):
                issues = replay.verify_replay(self.root, run_id, self.source, check_environment=run is not None,
                                              versions=record.get("dataset_versions", {}),
                                              expected_manifest=record.get("manifest_sha256"),
                                              expected_source=record.get("source_id"), database_config=record["config"])
                for issue in issues:
                    report["warnings" if issue.get("severity") == "warning" else "issues"].append(issue)
                if run is not None and not any(i.get("severity") != "warning" for i in issues):
                    try:
                        self._verify_execution(record)
                    except (ExperimentError, KeyError, ValueError, TypeError, OSError) as exc:
                        report["issues"].append({"run_id": run, "item": "execution", "reason": str(exc)})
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
