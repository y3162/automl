"""Run the two MNIST GAN training conditions and score their final states."""

import argparse
import json
from pathlib import Path

from automl.experiment import Experiment


CONFIGS = Path("configs/examples/mnist/gan")


def _succeeded(experiment, run):
    status = experiment.wait(run)
    if status["status"] != "succeeded":
        raise RuntimeError(f"{run} ended as {status['status']}: {status.get('error')}")
    return status


def compare(experiment):
    comparison_inputs = {}
    for steps, config in ((24, "train.yaml"), (384, "384_steps.yaml")):
        train = experiment.start(experiment.branch(), CONFIGS / config)
        trained = _succeeded(experiment, train)
        point, = [
            item for item in experiment.history(train)["artifacts"]
            if item["kind"] == "checkpoint" and item["details"]["progress"] == {"step": steps}
            and item["checkpoint_state"] == "retained"
        ]
        for split, count, seed in (("validation", 16, 11), ("test", 64, 12)):
            run = experiment.start(experiment.branch(), CONFIGS / f"comparison_{split}.yaml", evaluate=point["id"])
            _succeeded(experiment, run)
            evaluation, = experiment.list_evaluations(run, limit=2)["evaluations"]
            eid = evaluation["evaluation_id"]
            target = evaluation["target"]
            result = evaluation["result"]
            mae = experiment.get_aggregate(run, eid, "mean_image_mae")
            conditions = mae["conditions"]
            rows = experiment.read_results(run, eid, limit=count + 1)["results"]
            if not (evaluation["complete"] and not mae["provisional"] and len(rows) == result["count"] == count
                    and conditions["split"] == split and conditions["seed"] == seed
                    and target["checkpoint_id"] == point["id"] and target["source_run"] == train
                    and target["model_source_id"] == trained["source_id"]
                    and conditions["dataset_version"] == trained["dataset_versions"]["dataset"]):
                raise ValueError(f"Incomplete or mismatched GAN comparison in {run}/{eid}")
            # Match the ordered real samples and the draw performed for each paired image.
            inputs = (conditions["dataset_version"], [row["target"] for row in rows],
                      {name: conditions[name] for name in ("latent_dim", "rng", "draw", "draw_shape", "draw_dtype",
                                                           "draw_order", "numpy_version")})
            if inputs != comparison_inputs.setdefault(split, inputs):
                raise ValueError(f"GAN comparisons used different {split} inputs")
            print(json.dumps({
                "training_run": train, "step": steps, "rate": trained["config"]["components"]["trainer"]["settings"]["rate"],
                "checkpoint": point["id"], "evaluation_run": run, "evaluation_id": eid,
                "dataset_version": conditions["dataset_version"], "split": split, "count": count, "seed": seed,
                "grid_artifact": result["sample_grid"], "mean_image_mae": mae["value"],
                "discriminator_loss": result["discriminator_loss"],
            }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/store"))
    compare(Experiment(parser.parse_args().root))
