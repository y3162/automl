"""Run the two MNIST GAN training conditions and score their final states."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import yaml

from automl.experiment import Store
from automl.experiment.state import decode_states


CONFIGS = Path("configs/examples/mnist/gan")
TRAINING = ((24, "train.yaml"), (384, "384_steps.yaml"))
EVALUATIONS = (("validation", 16, 11), ("test", 64, 12))
DRAW_FIELDS = ("latent_dim", "rng", "draw", "draw_shape", "draw_dtype", "draw_order", "numpy_version")


def _run(store, project, config, **inputs):
    arguments = yaml.safe_load((project / CONFIGS / config).read_text(encoding="utf-8"))
    run = store.start(request_id=uuid4().hex, project_root=project, **arguments, **inputs).payload["run_id"]
    status = store.wait(request_id=uuid4().hex, run_id=run).payload
    if status["state"] != "succeeded":
        raise RuntimeError(f"Run {run} ended as {status['state']}: {status['stages']}")
    return run


def compare(store, *, project_root=Path.cwd()):
    comparison_inputs = {}
    for steps, config in TRAINING:
        trained = _run(store, project_root, config)
        producer = store.read(request_id=uuid4().hex, record="run", run_id=trained).payload
        rate = next(part["settings"]["rate"] for part in producer["components"] if part["name"] == "trainer")
        checkpoints = store.read(request_id=uuid4().hex, record="checkpoints", run_id=trained).payload["checkpoints"]
        point, = [row for row in checkpoints if row.get("progress") == {"step": steps} and row["state_digest"]]
        saved = store.read(request_id=uuid4().hex, record="checkpoint", checkpoint_id=point["checkpoint_id"])
        state = decode_states(saved.blobs[point["state_digest"]])
        version_id = state["training"]["dataset_version"]
        for split, count, seed in EVALUATIONS:
            run = _run(store, project_root, f"comparison_{split}.yaml", evaluation_input={
                "input_kind": "checkpoint", "input_checkpoint_id": point["checkpoint_id"],
                "input_version_id": None, "input_measurement_evaluation_id": None,
                "input_measurement_version_id": None, "input_measurement_sample_id": None,
            })
            consumer = store.read(request_id=uuid4().hex, record="run", run_id=run).payload
            evaluation, = store.read(request_id=uuid4().hex, record="evaluations", run_id=run).payload["evaluations"]
            evaluation_id = evaluation["evaluation_id"]
            details = store.read(request_id=uuid4().hex, record="evaluation", evaluation_id=evaluation_id).payload
            aggregates = {row["value"]["metric"]: row["value"] for row in details["aggregates"]}
            mae, loss = aggregates["mean_image_mae"], aggregates["discriminator_loss"]
            rows = sorted(details["measurements"], key=lambda row: row["value"]["generation_index"])
            grid = store.read(request_id=uuid4().hex, record="evaluation_blob",
                              evaluation_id=evaluation_id, name="generated.pgm").payload
            if not (
                producer["source_digest"] == consumer["source_digest"]
                and details["input_checkpoint_id"] == point["checkpoint_id"]
                and len(rows) == mae["count"] == count and mae["split"] == split and mae["seed"] == seed
                and not mae["provisional"] and not loss["provisional"]
                and all(row["version_id"] == version_id for row in rows)
                and grid["digest"] == mae["grid_digest"]
            ):
                raise ValueError(f"Incomplete or mismatched GAN comparison in {run}/{evaluation_id}")
            inputs = (
                version_id,
                [(row["sample_id"], row["value"]["generation_index"], row["value"]["generation_seed"]) for row in rows],
                {name: mae[name] for name in DRAW_FIELDS},
            )
            if inputs != comparison_inputs.setdefault(split, inputs):
                raise ValueError(f"GAN comparisons used different {split} inputs")
            print(json.dumps({
                "training_run": trained, "step": steps, "rate": rate, "checkpoint": point["checkpoint_id"],
                "evaluation_run": run, "evaluation_id": evaluation_id, "dataset_version": version_id,
                "split": split, "count": count, "seed": seed, "grid_digest": grid["digest"],
                "mean_image_mae": mae["value"], "discriminator_loss": loss["value"],
            }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/store"))
    compare(Store(parser.parse_args().root))
