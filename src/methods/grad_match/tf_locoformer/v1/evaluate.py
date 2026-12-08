"""Measure the fixed DNS validation split for a TF-Locoformer checkpoint."""

import math
import warnings
from collections import defaultdict
from itertools import zip_longest
from time import monotonic

import torch

from automl import runtime

from ._checkpoint import (
    VALIDATION_PROTOCOL,
    load_training,
    read_checkpoint,
    replay_component_settings,
    validate_replay_components,
)
from ._execution import configure_device, micro_batches, reduce_rank_metrics, store_scores
from .objective import MultiResolutionL1Loss, per_sample_si_snr
from .transform import configured_transform, transform_batch


_METRICS = ("loss", "si_snr")


@torch.no_grad()
def measure_chunks(network, refs, load_waveforms, objective):
    """Score one micro-batch and retain each waveform's Transform conditions."""
    noisy, clean, reproductions = load_waveforms(refs)
    with torch.autocast(noisy.device.type, enabled=False):
        estimate = network(noisy)
        scores = per_sample_si_snr(estimate, clean)
        # ESPnet includes the zero-weight SI-SNR term in the reported total loss.
        losses = objective.per_sample(estimate, clean) + (-scores) * 0.0
    return list(zip(refs, reproductions, losses.tolist(), scores.tolist(), strict=True))


def validation_report(chunk_values):
    """Reduce float32 [step, logical rank, chunk, metric] in ESPnet order."""
    steps, ranks, rank_weight, metric_count = chunk_values.shape
    if not steps or not ranks or not rank_weight or metric_count != len(_METRICS):
        raise ValueError("empty or malformed TF-Locoformer validation groups")
    weight = ranks * rank_weight
    rank_means = chunk_values.mean(dim=2)
    reduced = reduce_rank_metrics(rank_means, rank_weight)

    means, invalid_steps = {}, {}
    for name, column in zip(_METRICS, reduced.T.tolist(), strict=True):
        finite = [value for value in column if math.isfinite(value)]
        invalid_steps[name] = steps - len(finite)
        if finite:
            # Match the Reporter float sum in the published Python 3.10 run.
            total = 0.0
            for value in finite:
                total += value * weight
            means[name] = total / (len(finite) * weight)
        else:
            warnings.warn(f"No valid TF-Locoformer validation statistics for {name}", stacklevel=2)
            means[name] = math.nan
    return {
        **means, "count": steps * weight, "split": "valid",
        "reporter": {"protocol": VALIDATION_PROTOCOL, "steps": steps, "invalid_steps": invalid_steps},
    }


def _case_means(chunks):
    """Summarize the finite chunk values retained in one case measurement."""
    means = {}
    for name in _METRICS:
        values = [chunk[name] for chunk in chunks if chunk[name] is not None]
        means[name] = math.fsum(values) / len(values) if values else None
    return {**means, "count": len(chunks), "chunks": chunks}


def record_validation(evaluation_id, version_id, rank_rows, logical_batches, device, *,
                      transform_name=None, recording_progress=None):
    """Reassemble the logical steps and publish measurements plus the Reporter result."""
    measurements = defaultdict(list)
    ordered_rows = (
        (rank, row)
        for batches in zip_longest(*rank_rows, fillvalue=())
        for rank, batch in enumerate(batches)
        for row in batch
    )
    chunk_values = []
    for step, batches in enumerate(zip(*logical_batches, strict=True), 1):
        for logical_rank, batch in enumerate(batches):
            for ref in batch:
                item = next(ordered_rows, None)
                if item is None or item[1][0] != ref:
                    raise ValueError("TF-Locoformer validation rows disagree with the logical plan")
                rank, (_, reproduction, loss, score) = item
                chunk_values.append((loss, score))
                chunk = {
                    "rank": rank, "logical_rank": logical_rank, "step": step,
                    "start": ref.start, "stop": ref.stop,
                    **store_scores({"loss": loss, "si_snr": score}),
                }
                if transform_name is not None:
                    chunk["transform"] = {"component_name": transform_name, "conditions": reproduction}
                measurements[ref.sample_id].append(chunk)
    if not measurements or next(ordered_rows, None) is not None:
        raise ValueError("TF-Locoformer validation rows disagree with the logical plan")

    rank_count = len(logical_batches)
    steps = len(logical_batches[0])
    values = torch.tensor(chunk_values, dtype=torch.float32, device=device)
    metrics = validation_report(values.reshape(steps, rank_count, -1, len(_METRICS)))

    references = []
    next_progress = 0.
    for sample_id, spans in measurements.items():
        if runtime.stop_requested():
            raise runtime.Interrupted("TF-Locoformer stopped while recording validation results")
        if recording_progress is not None and monotonic() >= next_progress:
            recording_progress()
            next_progress = monotonic() + 30
        runtime.record_measurement(evaluation_id, version_id, sample_id, _case_means(spans))
        references.append({"version_id": version_id, "sample_id": sample_id})
    persisted = {**metrics, **store_scores({name: metrics[name] for name in _METRICS})}
    runtime.record_aggregate(evaluation_id, 0, persisted, references)
    return metrics


class TFLocoformerEvaluator:
    """Replay a checkpoint's validation sampling and micro-batches on one device."""

    def __init__(self, settings):
        unknown = settings.keys() - {"device", "ordinal"}
        if unknown:
            raise ValueError(f"unknown TF-Locoformer evaluator settings: {sorted(unknown)}")
        self.device = settings.get("device")
        if self.device not in (None, "cpu", "cuda"):
            raise ValueError("TF-Locoformer evaluator device must be cpu or cuda")
        # Epoch validations use positive ordinals; standalone scoring defaults to zero.
        self.ordinal = settings.get("ordinal", 0)
        if type(self.ordinal) is not int:
            raise ValueError("TF-Locoformer evaluation ordinal must be an integer")

    def evaluate(self, components):
        incoming = runtime.evaluation_input()
        if incoming["input_kind"] != "checkpoint":
            raise ValueError("TF-Locoformer validation requires a checkpoint input")
        state = read_checkpoint(incoming["input_checkpoint_id"])
        training = load_training(state["training"])
        settings = training["settings"]

        model, dataset = components["model"], components["dataset"]
        transform, transform_name, transform_config = configured_transform(components)
        validate_replay_components(settings, replay_component_settings(model, dataset, transform_config))
        model.load_state_dict(state["models"]["model"])
        trainer = settings["trainer"]
        device_type = self.device or trainer["device"]
        if device_type == "cuda" and not torch.cuda.is_available():
            raise ValueError("TF-Locoformer validation requires a visible CUDA device")
        device = configure_device(device_type, 0, trainer["deterministic"])
        network = model.network.to(device=device, dtype=torch.float32).eval()
        objective = MultiResolutionL1Loss()

        with dataset.open(training["dataset_version"]) as (version_id, data):
            world_size = trainer["world_size"]
            batch_size = trainer["global_batch_size"] // world_size
            logical, planned = data.validation_plans(state["progress"]["epoch"], world_size, batch_size)

            def load_waveforms(refs):
                noisy, clean, reproductions = transform_batch(data, refs, transform)
                return (noisy.to(device=device, dtype=torch.float32),
                        clean.to(device=device, dtype=torch.float32), reproductions)

            evaluation_id = runtime.record_evaluation(self.ordinal)
            rank_rows = []
            micro_batch_size = trainer["micro_batch_size"]
            for batches in planned:
                rank_batches = []
                for batch in batches:
                    if runtime.stop_requested():
                        raise runtime.Interrupted("TF-Locoformer stopped during validation")
                    rows = []
                    for micro, _ in micro_batches(batch, micro_batch_size):
                        rows.extend(measure_chunks(network, micro, load_waveforms, objective))
                    rank_batches.append(rows)
                rank_rows.append(rank_batches)
            record_validation(evaluation_id, version_id, rank_rows, logical, device, transform_name=transform_name)
