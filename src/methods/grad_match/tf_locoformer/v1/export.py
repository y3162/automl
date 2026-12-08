"""Export the DNS recipe's best or validation-loss-averaged network weights."""

import argparse
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from automl.experiment import Store

from ._checkpoint import decode_checkpoint
from ._selection import rank_by_loss, run_record, validation_history, validation_metrics


def selected_checkpoints(store, run_id, nbest):
    """Select the best checkpoints on the run's comparable continuation path."""
    if nbest < 1:
        raise ValueError("nbest must be positive")
    run = run_record(store.read, run_id)
    if run["plan"] == "evaluate":
        # An independent evaluation has one fixed input and no training lineage.
        checkpoints = [row["input_checkpoint_id"] for row, _ in validation_metrics(store.read, run_id, "evaluate")]
        if checkpoints:
            return checkpoints[:1]
    ranked = rank_by_loss(validation_history(store.read, run_id).values())
    if not ranked:
        raise ValueError(f"run {run_id} has no completed TF-Locoformer validation")
    # ESPnet exports the single best epoch until the requested n epochs exist.
    count = nbest if len(ranked) >= nbest else 1
    return [row["checkpoint_id"] for row in ranked[:count]]


def averaged_weights(store, checkpoints):
    result = None
    for checkpoint in checkpoints:
        record = store.read(record="checkpoint", checkpoint_id=checkpoint)
        model = decode_checkpoint(record)["models"]["model"]
        state = torch.load(io.BytesIO(model), weights_only=True, map_location="cpu")
        if result is None:
            # clone separately: RoPE frequencies can share storage across blocks.
            result = {name: weight.clone() for name, weight in state.items()}
            continue
        if result.keys() != state.keys():
            raise ValueError(f"checkpoint {checkpoint} has different parameter names")
        for name, tensor in result.items():
            other = state[name]
            if tensor.shape != other.shape or tensor.dtype != other.dtype:
                raise ValueError(f"checkpoint {checkpoint} has an incompatible tensor {name!r}")
            tensor.add_(other)
    if result is None:
        raise ValueError("no model weights were selected")
    for tensor in result.values():
        if tensor.is_floating_point():
            tensor.div_(len(checkpoints))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default="data/store")
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--nbest", type=int, default=5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    store = Store(args.store, read_only=True)
    ids = selected_checkpoints(store, args.run_id, args.nbest)
    weights = averaged_weights(store, ids)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        pending = Path(staging) / "weights.pt"
        torch.save(weights, pending)
        pending.replace(args.output)
    print(f"Exported run {args.run_id}, checkpoints {ids} to {args.output}")


if __name__ == "__main__":
    main()
