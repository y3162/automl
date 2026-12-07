"""Train and evaluate both GAN models through the Store runtime."""

from itertools import islice
from pathlib import Path

import numpy as np

from automl import runtime
from automl.experiment.state import json_bytes

from ..store_components import (
    checkpoint_dataset_version, final_evaluators, read_checkpoint, restore_models, save_checkpoint, starting_state,
)
from .experiment import (
    AdversarialEvaluation, AdversarialTrainer, _measure_pair, _sample_grid, adversarial_update, mean_image_mae,
)
from .model import Discriminator, Generator


class StoreGenerator(Generator):
    def __init__(self, settings):
        super().__init__(**Generator.resolve_settings(settings, Path.cwd()))


class StoreDiscriminator(Discriminator):
    def __init__(self, settings):
        super().__init__(**Discriminator.resolve_settings(settings, Path.cwd()))


class StoreAdversarialTrainer(AdversarialTrainer):
    def __init__(self, settings):
        self.final_evaluators = final_evaluators(settings)
        values = {name: value for name, value in settings.items() if name != "final_evaluators"}
        super().__init__(**AdversarialTrainer.resolve_settings(values, Path.cwd()))

    def validate_resume(self, training_state, progress):
        super().validate_resume(training_state, progress)
        checkpoint_dataset_version(training_state)

    def run(self, components):
        generator, discriminator = components["generator"], components["discriminator"]
        models = {"generator": generator, "discriminator": discriminator}
        previous = starting_state(models)
        rng = np.random.default_rng(self.seed)
        step, position, version_id = 0, 0, None
        if previous is not None:
            self.validate_resume(previous["training"], previous["progress"])
            step = previous["progress"]["step"]
            rng.bit_generator.state = previous["training"]["rng"]
            version_id = previous["training"]["dataset_version"]

        with components["dataset"].open(version_id) as (version_id, dataset):
            samples = list(islice(dataset.iter_samples(split="train"), self.train_limit))
            if not samples:
                raise ValueError("MNIST training split is empty")
            images = np.stack([sample.data.reshape(784) for sample in samples])

            def save():
                progress = {"step": step}
                training = {"step": step, "rng": rng.bit_generator.state, "dataset_version": version_id}
                self.validate_resume(training, progress)
                return save_checkpoint(step, progress, models, training, position)

            checkpoint, last_saved = None, None
            if step == 0:
                checkpoint, last_saved = save(), step
            while step < self.steps:
                if runtime.stop_requested():
                    if step != last_saved:
                        save()
                    raise runtime.Interrupted("GAN stopped between updates")
                indices = rng.integers(len(samples), size=self.batch_size)
                noise_seed = int(rng.integers(2**63, dtype=np.uint64))
                noise = np.random.default_rng(noise_seed).standard_normal(
                    (self.batch_size, generator.latent_dim), dtype=np.float32,
                )
                discriminator_loss, generator_loss = adversarial_update(
                    generator, discriminator, images[indices], noise, self.rate,
                )
                step += 1
                for index in indices:
                    position += 1
                    runtime.record_usage(0, position, version_id, samples[index].sample_id, {
                        "step": step, "noise_seed": noise_seed,
                    })
                runtime.record_log(f"training/step/{step}", json_bytes({
                    "step": step, "rate": self.rate, "discriminator_loss": discriminator_loss,
                    "generator_loss": generator_loss,
                }))
                if step % self.save_every == 0:
                    checkpoint, last_saved = save(), step
            if last_saved != step:
                checkpoint = save()
            if runtime.stop_requested():
                raise runtime.Interrupted("GAN stopped between updates")
            if "validation" in components:
                evaluation = runtime.record_evaluation(step, checkpoint_id=checkpoint)
                runtime.call_evaluator(
                    "validation", components["validation"].measure,
                    evaluation, version_id, dataset, generator, discriminator,
                )

        if self.final_evaluators is None:
            return None
        return {"checkpoint_id": checkpoint, "evaluators": self.final_evaluators}


class StoreAdversarialEvaluation(AdversarialEvaluation):
    def __init__(self, settings):
        self.ordinal = settings.get("ordinal", 0)
        if type(self.ordinal) is not int:
            raise ValueError("ordinal must be an integer")
        values = {name: value for name, value in settings.items() if name != "ordinal"}
        super().__init__(**AdversarialEvaluation.resolve_settings(values, Path.cwd()))

    def evaluate(self, components):
        incoming = runtime.evaluation_input()
        if incoming["input_kind"] != "checkpoint":
            raise ValueError("GAN evaluation requires a generator and discriminator checkpoint")
        generator, discriminator = components["generator"], components["discriminator"]
        state = read_checkpoint(incoming["input_checkpoint_id"])
        restore_models({"generator": generator, "discriminator": discriminator}, state)
        evaluation_id = runtime.record_evaluation(self.ordinal)
        source_version = checkpoint_dataset_version(state["training"])
        with components["dataset"].open(source_version) as (version_id, dataset):
            self.measure(evaluation_id, version_id, dataset, generator, discriminator)

    def measure(self, evaluation_id, version_id, dataset, generator, discriminator):
        rng = np.random.default_rng(self.seed)
        generated, losses, inputs = [], [], []
        real_sum = np.zeros((28, 28), dtype=np.float64)
        for index, sample in enumerate(islice(dataset.iter_samples(split=self.split), self.count)):
            if runtime.stop_requested():
                raise runtime.Interrupted("GAN evaluation stopped between samples")
            noise = rng.standard_normal((1, generator.latent_dim), dtype=np.float32)
            fake, real_logit, fake_logit, loss = _measure_pair(
                generator, discriminator, sample.data.reshape(1, 784), noise,
            )
            runtime.record_measurement(evaluation_id, version_id, sample.sample_id, {
                "generation_seed": self.seed, "generation_index": index,
                "real_logit": real_logit, "generated_logit": fake_logit, "loss": loss,
            })
            inputs.append({"version_id": version_id, "sample_id": sample.sample_id})
            real_sum += sample.data.reshape(28, 28)
            generated.append(fake)
            losses.append(loss)

        count = len(losses)
        conditions = {"split": self.split, "seed": self.seed, "required": self.count, "count": count}
        runtime.record_aggregate(evaluation_id, 0, {
            "metric": "discriminator_loss",
            "value": float(np.mean(losses)) if losses else None,
            "provisional": count != self.count,
            **conditions,
        }, inputs)
        grid_digest, mae = None, None
        if generated:
            pgm = _sample_grid(generated)
            grid_digest = runtime.record_evaluation_blob(evaluation_id, "generated.pgm", pgm)
            mae = mean_image_mae(real_sum / count, pgm, count)
        runtime.record_aggregate(evaluation_id, 1, {
            "metric": "mean_image_mae", "value": mae, "provisional": count != self.count,
            **conditions, "grid_digest": grid_digest,
            "method": "mean_image_mae_pgm_v1", "tile_shape": [28, 28], "tile_order": "row-major",
            "pixel_scale": 255, "latent_dim": generator.latent_dim,
            "rng": type(rng.bit_generator).__name__, "numpy_version": np.__version__,
            "draw": "standard_normal", "draw_shape": [1, generator.latent_dim], "draw_dtype": "float32",
            "draw_order": "one call per measurement in generation_index order",
        }, inputs)
        if count != self.count:
            raise ValueError(f"required {self.count} samples, got {count}")
