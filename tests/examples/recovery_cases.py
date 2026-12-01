"""Worker components for exercising checkpoint failures and deterministic stop requests."""

import errno
import json
from unittest.mock import patch

from automl.experiment import Experiment, artifacts
from examples.mnist.classifier.evaluation import Accuracy
from examples.mnist.classifier.trainer import MiniBatchSGD
from examples.mnist.gan.experiment import AdversarialEvaluation, AdversarialTrainer
from examples.xor.components.learning import MiniBatch


class BatchEvent:
    def train(self, components, context, *, start_method):
        if start_method == "new":
            event = json.loads((components.root / "batch-event.json").read_text())
            start = context.start_training
            add = context.add
            save = context.save_checkpoint

            def save_without_space(**snapshot):
                error = OSError(errno.ENOSPC, "test checkpoint device is full")
                with patch.object(artifacts, "_copy_content", side_effect=error):
                    return save(**snapshot)

            def apply_event():
                if event["stop"]:
                    Experiment(context.store.root, source=components.root).stop(context.run_id)
                if event["fail_save"]:
                    context.save_checkpoint = save_without_space

            def start_then_check(*args, **kwargs):
                start(*args, **kwargs)
                if event["after"] == 0:
                    apply_event()

            def add_then_check(**record):
                add(**record)
                if record["position"] == event["after"]:
                    apply_event()

            context.start_training = start_then_check
            context.add = add_then_check
        return super().train(components, context, start_method=start_method)


class ControlledXor(BatchEvent, MiniBatch):
    pass


class ControlledClassifier(BatchEvent, MiniBatchSGD):
    pass


class ControlledGAN(BatchEvent, AdversarialTrainer):
    pass


class StopAfterTwoImages:
    def evaluate(self, components, context, model, *, predictions=None):
        record = context.record_result

        def record_then_stop(result_id, target, value, **provenance):
            record(result_id, target, value, **provenance)
            if result_id == "test/1":
                Experiment(context.store.root, source=components.root).stop(context.run_id)

        context.record_result = record_then_stop
        return super().evaluate(components, context, model, predictions=predictions)


class StoppingAccuracy(StopAfterTwoImages, Accuracy):
    pass


class StoppingAdversarialEvaluation(StopAfterTwoImages, AdversarialEvaluation):
    pass


class InvalidFinalCheckpoint:
    """Offer an incompatible training state at the required final checkpoint."""

    def train(self, components, context, *, start_method):
        if start_method == "new":
            save = context.save_checkpoint

            def save_training_state(**snapshot):
                self.change_final_state(snapshot)
                return save(**snapshot)

            context.save_checkpoint = save_training_state
        return super().train(components, context, start_method=start_method)


class PendingBeforeFirstEpoch(InvalidFinalCheckpoint, MiniBatchSGD):
    def change_final_state(self, snapshot):
        if snapshot["progress"]["epoch"] == self.epochs:
            snapshot["order"] = self.epochs
            snapshot["progress"] = {"epoch": 0}
            snapshot["training_state"] = {"pending_validation": True}


class MissingGANNoiseState(InvalidFinalCheckpoint, AdversarialTrainer):
    def change_final_state(self, snapshot):
        if snapshot["progress"]["step"] == self.steps:
            del snapshot["training_state"]["rng"]


class LegacyCheckpointWriter:
    """Exercise recovery of an old checkpoint accepted without semantic validation."""

    def validate_checkpoint(self, training_state, progress):
        pass


class LegacyPendingBeforeFirstEpoch(LegacyCheckpointWriter, PendingBeforeFirstEpoch):
    pass


class LegacyMissingGANNoiseState(LegacyCheckpointWriter, MissingGANNoiseState):
    pass
