"""Exercise Model identity and envelope consumption through frozen workers."""

import yaml

from automl.experiment import Experiment
from automl.experiment.state import decode_states


def _experiment(tmp_path, trainer, models, *, evaluator=False):
    project = tmp_path / "project"
    project.mkdir()
    (project / "model_cases.py").write_text("""
import sys
from automl.evaluator import Evaluator
from automl.experiment import ExperimentError
from automl.experiment.artifacts import Artifacts
from automl.experiment.training import decode_states
from automl.model import Model
from automl.trainer import Trainer


class Scalar(Model):
    def __init__(self, multiplier=2, value=3):
        self.value = value
        self.multiplier = multiplier
        self.serializations = 0

    def state_dict(self):
        self.serializations += 1
        return {"weight": [self.value], "serialization": self.serializations}

    def load_state_dict(self, state):
        # A loader may consume its input. Other consumers still need the
        # original state from the envelope.
        self.value = state["weight"].pop()

    def model_identity(self):
        return {**super().model_identity(), "state_schema": "scalar"}

    def state_fingerprint(self, state):
        return f"scalar:{state['weight'][0]}"


class Measure(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        value = model.value * model.multiplier
        context.record_result("score", "value", value)
        return {"complete": True, "score": value}


class LiveModels(Trainer):
    def train(self, components, context, *, start_method):
        # These instances bypass Components.create.
        first = Scalar.build({}, root=components.root, mode="new")
        second = Scalar.build({"multiplier": 7}, root=components.root, mode="new")
        context.start_training(first.state_dict(), {}, {"step": 0})
        first.serializations = 0
        same_weights = {"model": first.state_fingerprint({"weight": [3]})}
        first_request = {"request_id": "first", "model_input_fingerprints": same_weights}
        initial = context.evaluate(components, first, **first_request)
        assert context.evaluate(components, first, **first_request) == initial
        assert first.serializations == 1, "Accepted retry reread Model state"
        try:
            context.evaluate(components, second, **first_request)
        except ExperimentError as exc:
            assert exc.code == "invalid_request" and exc.details["fields"] == ["target"]
        else:
            raise AssertionError("a change to Model identity reused an earlier result")
        changed = context.evaluate(components, second, request_id="second", model_input_fingerprints=same_weights)
        assert initial["evaluation_id"] != changed["evaluation_id"]
        first.value = 4
        try:
            context.evaluate(components, first, request_id="first",
                             model_input_fingerprints={"model": first.state_fingerprint({"weight": [4]})})
        except ExperimentError as exc:
            assert exc.code == "invalid_request"
        else:
            raise AssertionError("a change to Model state reused an earlier result")
        try:
            context.evaluate(components, first, request_id="wrong", model_input_fingerprints=same_weights)
        except ExperimentError as exc:
            assert exc.code == "invalid_request" and exc.details["fields"] == ["model_input_fingerprints"]
        else:
            raise AssertionError("measurement was accepted with different actual state")
        return {"usage_range": 0}


class NamedRestore(Trainer):
    supports_resume = True

    def train(self, components, context, *, start_method):
        names = ("left", "right")
        reads, decodes = [], []

        def count(frame, event, value):
            if event == "return" and frame.f_code is Artifacts.read.__code__:
                reads.append([frame.f_locals["artifact_id"], frame.f_locals["name"]])
            if event == "return" and frame.f_code is decode_states.__code__:
                decodes.append(1)

        previous = sys.getprofile()
        sys.setprofile(count)
        try:
            if start_method == "resume":
                exposed = context.initial_states()
                exposed["models"]["left"]["weight"][0] = -99
                exposed["training"]["updates"][0] = -99
            models = {name: context.prepare_model(components, name) for name in names}
            initial = context.initial_states()
        finally:
            sys.setprofile(previous)
        captured = {name: model.value for name, model in models.items()}
        step = 0 if initial is None else initial["training"]["updates"][0]
        if initial is not None:
            context.log("restore_probe", reads=reads, decodes=len(decodes), models=captured,
                        states={name: state["weight"] for name, state in initial["models"].items()},
                        training=initial["training"], progress=initial["progress"])

        def states():
            return {name: model.state_dict() for name, model in models.items()}

        context.start_training(model_states=states(), training_state={"updates": [step]},
                               progress={"step": step})
        models["left"].value += 6
        models["right"].value += 4
        point = context.save_checkpoint(model_states=states(), training_state={"updates": [step + 1]},
                                        progress={"step": step + 1}, usage_range=0)
        return {"checkpoint": point, "usage_range": 0}


class CoupledState(Trainer):
    supports_resume = True

    def validate_restored_checkpoint(self, models, training_state, progress):
        if models["model"].value != training_state["owner"]:
            raise ValueError("Trainer state belongs to a different Model state")

    def train(self, components, context, *, start_method):
        model = context.prepare_model(components)
        context.start_training(model.state_dict(), {"owner": 3}, {"step": 0})
        model.value = 5
        context.save_checkpoint(model_state=model.state_dict(), training_state={"owner": 5},
                                progress={"step": 1}, usage_range=0)
        model.value = 7
        try:
            context.save_checkpoint(model_state=model.state_dict(), training_state={"owner": 5},
                                    progress={"step": 2}, usage_range=0)
        except ExperimentError as exc:
            assert exc.code == "invalid_checkpoint" and exc.details["component"] == "trainer"
        else:
            raise AssertionError("incompatible continuation state was published")
        model.value = 9
        point = context.save_checkpoint(model_state=model.state_dict(), training_state={"owner": 9},
                                        progress={"step": 3}, usage_range=0)
        return {"required_checkpoint": point, "usage_range": 0}
""")
    components = {name: {"implementation": "model_cases.Scalar", "settings": settings}
                  for name, settings in models.items()}
    components["trainer"] = {"implementation": f"model_cases.{trainer}"}
    if evaluator:
        components["evaluator"] = {"implementation": "model_cases.Measure"}
    (project / "test.yaml").write_text(yaml.safe_dump({"plan": ["train"], "components": components}))
    return Experiment(project / "data/mock/store", source=project)


def test_model_build_identity_and_semantic_state_are_used_for_evaluation_retries(tmp_path):
    exp = _experiment(tmp_path, "LiveModels", {"model": {}}, evaluator=True)
    run = exp.start(exp.branch(), "test.yaml")
    status = exp.wait(run, timeout=60)
    assert status["status"] == "succeeded", status
    first, second, wrong = (exp.get_evaluation(run, item["evaluation_id"])
                            for item in exp.list_evaluations(run, limit=5)["evaluations"])
    assert wrong["state"] == "failed" and wrong["result_count"] == 0
    for evaluation, multiplier, value in ((first, 2, 6), (second, 7, 21)):
        assert evaluation["result"]["score"] == value
        assert evaluation["state"] == "succeeded" and evaluation["result_count"] == 1
        target = evaluation["target"]
        assert target["model_source_id"] == status["source_id"]
        definition = {"implementation": "model_cases.Scalar", "settings": {"multiplier": multiplier, "value": 3}}
        assert target["model_definitions"] == {"model": definition}
        assert target["model_identities"] == {"model": {**definition, "state_schema": "scalar"}}
        assert target["model_input_fingerprints"] == {"model": "scalar:3"}
        assert target["model_fingerprints"] == {"model": "scalar:3"}


def test_resume_reads_a_single_envelope_for_named_models_and_trainer(tmp_path):
    exp = _experiment(tmp_path, "NamedRestore", {"left": {"value": 5}, "right": {"value": 13}})
    branch = exp.branch()
    run = exp.start(branch, "test.yaml")
    result = exp.wait(run, timeout=60)
    assert result["status"] == "succeeded", result
    checkpoint, = (a for a in exp.history(run)["artifacts"] if a["kind"] == "checkpoint")
    copies = []
    for _ in range(2):
        child = exp.resume(branch, checkpoint=checkpoint["id"], new_branch=True)["run_id"]
        status = exp.wait(child, timeout=60)
        assert status["status"] == "succeeded", status
        assert status["resume_checkpoint"] == checkpoint["id"]
        copied = status["input_checkpoint_artifact"]
        copies.append(copied)
        proof, = (e["payload"] for e in exp.history(child)["events"] if e["kind"] == "restore_probe")
        assert proof == {"reads": [[copied, "states"]], "decodes": 1, "models": {"left": 11, "right": 17},
                         "states": {"left": [11], "right": [17]}, "training": {"updates": [1]},
                         "progress": {"step": 1}}
    assert len(set(copies)) == 2


def test_model_coupled_trainer_validation_preserves_prior_checkpoint_on_optional_failure(tmp_path):
    exp = _experiment(tmp_path, "CoupledState", {"model": {}})
    run = exp.start(exp.branch(), "test.yaml")
    status = exp.wait(run, timeout=60)
    assert status["status"] == "succeeded", status
    history = exp.history(run)
    accepted = [item for item in history["artifacts"] if item["kind"] == "checkpoint"]
    assert [p["order"] for p in accepted] == [1, 3]
    for point, value in zip(accepted, (5, 9), strict=True):
        states = decode_states((exp.root / point["files"]["states"]["path"]).read_bytes())
        assert states["models"]["model"]["weight"] == [value]
        assert states["training"] == {"owner": value}
    failure, = (e["payload"] for e in history["events"] if e["kind"] == "checkpoint_failed")
    assert failure["progress"] == {"step": 2}
    assert "different Model state" in failure["reason"]
    assert [commit["checkpoint_id"] for commit in history["usage"]["commits"]] == [p["id"] for p in accepted]
