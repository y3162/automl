"""TF-Locoformer DNS training and epoch validation in the AutoML Store."""

from __future__ import annotations

import io
import math
import os
import pickle
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from automl import runtime
from automl.experiment.state import encode_states, json_bytes

from ._checkpoint import (
    decode_checkpoint, load_training, read_checkpoint, replay_component_settings, validate_replay_components,
)
from ._execution import configure_device, micro_batches, reduce_rank_metrics, store_scores
from ._selection import REPLAY_LOG, rank_by_loss, rank_by_si_snr, replay_identity, validation_history
from .evaluate import measure_chunks, record_validation
from .objective import MultiResolutionL1Loss, WarmupReduceLROnPlateau, per_sample_si_snr
from .transform import configured_transform, transform_batch


@dataclass(frozen=True)
class _Settings:
    device: str = "cuda"
    world_size: int = 1
    global_batch_size: int = 4
    micro_batch_size: int = 1
    max_epochs: int = 150
    max_steps: int | None = None
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    warmup_steps: int = 4000
    grad_clip: float = 5.0
    early_stopping_patience: int | None = 10
    seed: int = 0
    deterministic: bool = True
    final_evaluators: list[str] | None = None

    def __post_init__(self):
        for name in ("world_size", "global_batch_size", "micro_batch_size", "max_epochs", "max_steps",
                     "warmup_steps", "early_stopping_patience", "seed"):
            value = getattr(self, name)
            if value is None and name in ("max_steps", "early_stopping_patience"):
                continue
            minimum = 0 if name in ("warmup_steps", "early_stopping_patience", "seed") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("learning_rate", "weight_decay", "grad_clip"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a nonnegative finite number")
        if self.learning_rate == 0 or self.grad_clip == 0:
            raise ValueError("learning_rate and grad_clip must be positive")
        if self.global_batch_size % (self.world_size * self.micro_batch_size):
            raise ValueError("global_batch_size must be divisible by world_size * micro_batch_size")
        if self.seed + self.world_size > 2 ** 64:
            raise ValueError("seed and rank must fit in a 64-bit unsigned integer")
        if self.device not in ("cpu", "cuda") or type(self.deterministic) is not bool:
            raise ValueError("device must be cpu or cuda and deterministic must be a boolean")
        names = self.final_evaluators
        if names is not None and (
            not isinstance(names, list) or any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("final_evaluators must contain distinct evaluator names")

    @property
    def rank_batch_size(self):
        return self.global_batch_size // self.world_size

    def replay_settings(self):
        values = asdict(self)
        for name in ("max_steps", "max_epochs", "final_evaluators"):
            del values[name]
        return values


class TFLocoformerTrainer:
    """Run with one process per selected device and keep Store writes in rank zero."""

    def __init__(self, settings):
        self.settings = _Settings(**settings)

    def run(self, components):
        model, dataset = components["model"], components["dataset"]
        transform, transform_name, transform_config = configured_transform(components)
        replay_settings = {
            **replay_component_settings(model, dataset, transform_config),
            "trainer": self.settings.replay_settings(),
        }
        progress = {"epoch": 1, "batch": 0, "step": 0, "phase": "train"}
        training = None
        version_id = None
        resume_point = None
        link = runtime.link()
        if link is not None:
            if link["link_kind"] == "initialization":
                inputs = link["initialization_inputs"]
                if len(inputs) != 1 or inputs[0]["component_name"] != "model":
                    raise ValueError("TF-Locoformer initialization requires a checkpoint for model")
                initial_model_state = read_checkpoint(inputs[0]["checkpoint_id"])["models"]["model"]
            else:
                response = runtime.read("checkpoint", checkpoint_id=link["link_checkpoint_id"])
                resume_point = response.payload
                state = decode_checkpoint(response)
                del response
                initial_model_state = state["models"]["model"]
                training, progress = state["training"], state["progress"]
                replay = load_training(training)
                validate_replay_components(replay["settings"], replay_settings)
                if json_bytes(replay["settings"]["trainer"]) != json_bytes(replay_settings["trainer"]):
                    raise ValueError("continuation requires matching TF-Locoformer Trainer settings")
                version_id = replay["dataset_version"]
            model.load_state_dict(initial_model_state)
        if self.settings.device == "cuda" and torch.cuda.device_count() < self.settings.world_size:
            raise ValueError(f"TF-Locoformer requires {self.settings.world_size} visible CUDA device(s)")
        with dataset.open(version_id) as (version_id, data):
            component_name = next(name for name, instance in components.items() if instance is self)
            identity = replay_identity(replay_settings, version_id)
            runtime.record_log(REPLAY_LOG, json_bytes(identity))
            previous_validations = None
            if resume_point is not None:
                previous_validations = validation_history(
                    runtime.read, resume_point["run_id"], checkpoint_id=resume_point["checkpoint_id"], identity=identity,
                )
            return _launch(model, data, version_id, transform, transform_name, component_name,
                           self.settings, progress, training, replay_settings, previous_validations)


# A rank can be waiting while rank zero publishes a checkpoint or validation results.
_DIST_TIMEOUT = timedelta(minutes=10)


def _init_group(settings, rank, store):
    backend = "nccl" if settings.device == "cuda" else "gloo"
    dist.init_process_group(backend, store=store, rank=rank, world_size=settings.world_size,
                            timeout=_DIST_TIMEOUT)


def _distributed_worker(index, parent_pid, port, model_bytes, data, version_id, transform, transform_name,
                        component_name, settings, progress, training):
    if os.getppid() != parent_pid:
        raise RuntimeError("TF-Locoformer rank zero exited before worker startup")
    rank = index + 1
    device = configure_device(settings.device, rank, settings.deterministic)
    model = pickle.loads(model_bytes)
    store = dist.TCPStore("127.0.0.1", port, settings.world_size, False, _DIST_TIMEOUT)
    _init_group(settings, rank, store)
    try:
        _Fit(model, data, version_id, transform, transform_name, component_name, settings,
             rank, device, training).run(progress)
    except runtime.Interrupted:
        pass
    finally:
        dist.destroy_process_group()


def _launch(model, data, version_id, transform, transform_name, component_name, settings, progress,
            training, replay_settings, previous_validations=None):
    device = configure_device(settings.device, 0, settings.deterministic)
    if settings.world_size == 1:
        return _Fit(model, data, version_id, transform, transform_name, component_name, settings,
                    0, device, training).run(progress, replay_settings, previous_validations)

    # Serialize the selected CPU model with ordinary pickle so spawned ranks get independent storages.
    model_bytes = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    store = dist.TCPStore("127.0.0.1", 0, settings.world_size, True, _DIST_TIMEOUT, wait_for_workers=False)
    workers = torch.multiprocessing.spawn(
        _distributed_worker,
        args=(os.getpid(), store.port, model_bytes, data, version_id, transform, transform_name,
              component_name, settings, progress, training),
        nprocs=settings.world_size - 1, join=False,
    )
    try:
        _init_group(settings, 0, store)
        result = _Fit(model, data, version_id, transform, transform_name, component_name, settings,
                      0, device, training).run(progress, replay_settings, previous_validations)
    except BaseException:
        try:
            if any(process.exitcode not in (None, 0) for process in workers.processes):
                workers.join(timeout=0)
        finally:
            for process in workers.processes:
                if process.is_alive():
                    process.kill()
                process.join()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    while not workers.join():
        pass
    return result


class _Fit:
    def __init__(self, model, data, version_id, transform, transform_name, component_name, settings,
                 rank, device, training):
        self.model, self.data, self.version_id = model, data, version_id
        self.transform, self.transform_name = transform, transform_name
        self.settings, self.component_name, self.rank, self.device = settings, component_name, rank, device
        self.distributed = settings.world_size > 1
        self.network = model.network.to(device=device, dtype=torch.float32)
        self.module = self.network
        self.checkpoint_buffers = ()
        if self.distributed:
            self.module = DistributedDataParallel(
                self.network, device_ids=[rank] if device.type == "cuda" else None, broadcast_buffers=False,
            )
            state_names = self.network.state_dict().keys()
            self.checkpoint_buffers = tuple(
                name for name, buffer in self.network.named_buffers(remove_duplicate=False)
                if name in state_names and buffer.numel()
            )
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay,
        )
        self.scheduler = WarmupReduceLROnPlateau(self.optimizer, warmup_steps=settings.warmup_steps)
        self.objective = MultiResolutionL1Loss()
        self.positions = [0] * settings.world_size
        self.last_progress = self.last_checkpoint = None
        self.ordinal = 0
        self.validation_losses = []
        self.epoch_skipped_batches = 0
        self.validated = []
        self.stop_flag = torch.zeros((), dtype=torch.int32, device=device) if self.distributed else None
        if training is None:
            torch.manual_seed(settings.seed + rank)
        else:
            state = load_training(training)
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            self.validation_losses = state["validation_losses"]
            self.epoch_skipped_batches = state["epoch_skipped_batches"]
            rng = state["rng"][rank]
            torch.random.set_rng_state(rng["cpu"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(rng["cuda"], device)

    def run(self, progress, replay_settings=None, previous_validations=None):
        if (
            progress.get("phase") not in ("train", "validation", "epoch_end")
            or any(type(progress.get(key)) is not int or progress[key] < minimum
                   for key, minimum in (("epoch", 1), ("batch", 0), ("step", 0)))
        ):
            raise ValueError("invalid TF-Locoformer checkpoint progress")
        if self.scheduler.step_num != progress["step"]:
            raise ValueError("TF-Locoformer checkpoint scheduler and update progress disagree")
        ended_epoch = progress["phase"] == "epoch_end"
        if (len(self.validation_losses) != progress["epoch"] - int(not ended_epoch)
                or type(self.epoch_skipped_batches) is not int
                or not 0 <= self.epoch_skipped_batches <= progress["batch"]):
            raise ValueError("TF-Locoformer checkpoint epoch history and progress disagree")
        if self._stopping():
            raise runtime.Interrupted("TF-Locoformer stopped before training")
        self.replay_settings = replay_settings
        self.previous_validations = previous_validations or {}
        self._save(progress)
        step = progress["step"]
        epoch = progress["epoch"] + int(ended_epoch)
        batch = 0 if ended_epoch else progress["batch"]
        if ended_epoch:
            # ESPnet resumes at the next epoch, checking stop conditions after that epoch.
            self.epoch_skipped_batches = 0
        pending = progress["phase"] == "validation"
        while pending or (epoch <= self.settings.max_epochs and self._has_step(step)):
            planned = self.data.training_batches(epoch, self.settings.world_size, self.settings.rank_batch_size)
            batches = len(planned[self.rank])
            if not batches or batch > batches or (pending and batch != batches):
                raise ValueError(f"TF-Locoformer epoch {epoch} has no matching training batch plan")
            if any(len(rank_batches) != batches for rank_batches in planned):
                raise ValueError(f"TF-Locoformer epoch {epoch} has different update counts across ranks")
            self.module.train()
            while batch < batches and self._has_step(step):
                if self._stopping():
                    self._save(self._progress(epoch, batch, step, "train"))
                    raise runtime.Interrupted("TF-Locoformer stopped between updates")
                loss, si_sdr_loss, used_lr, used, grad_norm = self._update(planned[self.rank][batch])
                used_by_rank = self._gather(used)
                batch += 1
                if math.isfinite(grad_norm):
                    step += 1
                else:
                    self.epoch_skipped_batches += 1
                if self.rank == 0:
                    self._record_update(used_by_rank, epoch, batch, step, loss, si_sdr_loss, used_lr, grad_norm)
            if batch < batches:
                self._save(self._progress(epoch, batch, step, "train"))
                break
            checkpoint = self._save(self._progress(epoch, batch, step, "validation"))
            metrics = self._validate(epoch, checkpoint)
            self.scheduler.step_validation(metrics["loss"])
            self.validation_losses.append(metrics["loss"])
            self._save(self._progress(epoch, batch, step, "epoch_end"))
            stop_reason = self._epoch_stop_reason(epoch, batch)
            if self.rank == 0:
                self._record_validation(epoch, checkpoint, metrics)
                runtime.record_log(f"train_epoch/{epoch}", json_bytes({
                    "epoch": epoch, "batches": batch, "updates": batch - self.epoch_skipped_batches,
                    "skipped_updates": self.epoch_skipped_batches, "stop_reason": stop_reason,
                }))
            if stop_reason is not None:
                break
            epoch, batch, pending = epoch + 1, 0, False
            self.epoch_skipped_batches = 0
        if self.rank == 0 and self.settings.final_evaluators is not None:
            if not self.validated:
                return {"skipped": "TF-Locoformer has no validated checkpoint in this run"}
            # The Store's train_then_evaluate input must belong to this run.
            best = rank_by_loss(self.validated)[0]
            return {"checkpoint_id": best["checkpoint_id"], "evaluators": self.settings.final_evaluators}
        return None

    def _has_step(self, step):
        return self.settings.max_steps is None or step < self.settings.max_steps

    def _epoch_stop_reason(self, epoch, batch):
        if self.epoch_skipped_batches == batch:
            return "all_gradient_norms_nonfinite"
        patience = self.settings.early_stopping_patience
        if patience is not None:
            # Reporter sorts chronologically registered losses directly, including NaN.
            best = sorted(range(epoch), key=self.validation_losses.__getitem__)[0] + 1
            if epoch - best > patience:
                return "early_stopping"
        return None

    def _stopping(self):
        if not self.distributed:
            return runtime.stop_requested()
        if self.rank == 0:
            self.stop_flag.fill_(runtime.stop_requested())
        dist.broadcast(self.stop_flag, src=0)
        return bool(self.stop_flag.item())

    @staticmethod
    def _progress(epoch, batch, step, phase):
        return {"epoch": epoch, "batch": batch, "step": step, "phase": phase}

    def _save(self, progress):
        if progress == self.last_progress:
            return self.last_checkpoint
        self._sync_model_buffers()
        rng = {"cpu": torch.random.get_rng_state()}
        if self.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(self.device)
        states = self._gather(rng)
        if self.rank == 0:
            buffer = io.BytesIO()
            torch.save({
                "format": "tf_locoformer_dns_v1", "dataset_version": self.version_id,
                "settings": self.replay_settings,
                "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                "validation_losses": self.validation_losses,
                "epoch_skipped_batches": self.epoch_skipped_batches, "rng": states,
            }, buffer)
            state = encode_states({"model": self.model.state_dict()}, buffer.getvalue(), progress)
            extents = [
                {"process": process, "end_position": position}
                for process, position in enumerate(self.positions) if position
            ]
            self.last_checkpoint = runtime.record_checkpoint(self.ordinal, progress, state, extents)
            self.ordinal += 1
        self.last_progress = progress
        return self.last_checkpoint

    def _gather(self, value):
        if not self.distributed:
            return [value]
        gathered = [None] * self.settings.world_size if self.rank == 0 else None
        dist.gather_object(value, gathered, dst=0)
        return gathered

    @torch.no_grad()
    def _sync_model_buffers(self):
        # Match the running statistics in the rank-zero model saved for continuation and validation.
        for name in self.checkpoint_buffers:
            buffer = self.network.get_buffer(name)
            contiguous = buffer.contiguous()
            dist.broadcast(contiguous, src=0)
            if contiguous is not buffer:
                buffer.copy_(contiguous)

    def _waveforms(self, refs):
        noisy, clean, reproductions = transform_batch(self.data, refs, self.transform)
        return (noisy.to(device=self.device, dtype=torch.float32),
                clean.to(device=self.device, dtype=torch.float32), reproductions)

    def _update(self, refs):
        used_lr = self.optimizer.param_groups[0]["lr"]
        metric_rows = []
        used = []
        for micro, last in micro_batches(refs, self.settings.micro_batch_size):
            with self.module.no_sync() if self.distributed and not last else nullcontext():
                noisy, clean, reproductions = self._waveforms(micro)
                with torch.autocast(self.device.type, enabled=False):
                    estimate = self.module(noisy)
                    reconstruction_loss = self.objective.per_sample(estimate, clean)
                    with torch.no_grad():
                        si_sdr_loss = -per_sample_si_snr(estimate, clean)
                    # The public zero-weight criterion still contributes to the loss value.
                    loss = (reconstruction_loss.sum() + si_sdr_loss.sum() * 0.0) / len(refs)
                loss.backward()
            metric_rows.append(torch.stack((reconstruction_loss.detach(), si_sdr_loss), dim=-1))
            used.extend(zip(micro, reproductions, strict=True))

        values = torch.cat(metric_rows)
        if self.distributed:
            by_rank = [torch.empty_like(values) for _ in range(self.settings.world_size)]
            dist.all_gather(by_rank, values)
            values = torch.cat(by_rank)
        # Training inputs are redistributed in the original logical-rank order.
        logical_ranks = getattr(self.data, "recipe_world_size", None) or self.settings.world_size
        rank_rows = values.reshape(logical_ranks, -1, 2)
        reconstruction, monitor = rank_rows.mean(dim=1).unbind(dim=-1)
        rank_metrics = torch.stack((reconstruction + monitor * 0.0, monitor), dim=-1)
        scores = reduce_rank_metrics(rank_metrics, rank_rows.shape[1])

        grad_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.settings.grad_clip)
        loss, si_sdr_loss, grad_norm = torch.cat((scores, grad_norm.reshape(1))).tolist()
        if math.isfinite(grad_norm):
            self.optimizer.step()
            self.scheduler.step_batch()
        self.optimizer.zero_grad(set_to_none=True)
        self._sync_model_buffers()
        return loss, si_sdr_loss, used_lr, used, grad_norm

    def _record_update(self, used_by_rank, epoch, batch, step, loss, si_sdr_loss, used_lr, grad_norm):
        updated = math.isfinite(grad_norm)
        for rank, used in enumerate(used_by_rank):
            for offset, (ref, reproduction) in enumerate(used):
                conditions = {
                    "stage": "train", "epoch": epoch, "batch": batch, "step": step,
                    "micro_batch": offset // self.settings.micro_batch_size + 1,
                    "start": ref.start, "stop": ref.stop,
                }
                if not updated:
                    conditions["update_applied"] = False
                if self.transform_name is not None:
                    conditions["transform"] = {"component_name": self.transform_name, "conditions": reproduction}
                self.positions[rank] += 1
                runtime.record_usage(rank, self.positions[rank], self.version_id, ref.sample_id, conditions)
        log = {
            "epoch": epoch, "batch": batch, "step": step, "update_applied": updated,
            **store_scores({"loss": loss, "si_sdr_loss": si_sdr_loss, "grad_norm": grad_norm}),
            "learning_rate": used_lr, "scheduled_learning_rate": self.optimizer.param_groups[0]["lr"],
        }
        if updated:
            name = f"train/{step}"
        else:
            name = f"train_skipped/{epoch}/{batch}"
            log["skip_reason"] = "nonfinite_gradient_norm"
            log["skipped_updates_in_epoch"] = self.epoch_skipped_batches
        runtime.record_log(name, json_bytes(log))

    def _validate(self, epoch, checkpoint):
        if self.rank == 0:
            evaluation_id = runtime.record_evaluation(epoch, checkpoint_id=checkpoint)
            metrics = runtime.call_evaluator(self.component_name, self._measure, epoch, evaluation_id)
        else:
            metrics = self._measure(epoch, None)
        if self.distributed:
            if self.rank == 0:
                self.stop_flag.fill_(1)
                dist.broadcast(self.stop_flag, src=0)
            else:
                # Rank zero may write many measurements before sharing the result.
                while True:
                    dist.broadcast(self.stop_flag, src=0)
                    if self.stop_flag.item():
                        break
            shared = [metrics]
            dist.broadcast_object_list(shared, src=0)
            metrics = shared[0]
        return metrics

    def _validation_recording_progress(self):
        self.stop_flag.zero_()
        dist.broadcast(self.stop_flag, src=0)

    def _measure(self, epoch, evaluation_id):
        self.network.eval()
        logical, planned = self.data.validation_plans(epoch, self.settings.world_size,
                                                      self.settings.rank_batch_size)
        local = planned[self.rank]
        rank_batches = []
        for index in range(max(map(len, planned))):
            if self._stopping():
                raise runtime.Interrupted("TF-Locoformer stopped during validation")
            if index >= len(local):
                continue
            rows = []
            for micro, _ in micro_batches(local[index], self.settings.micro_batch_size):
                rows.extend(measure_chunks(self.network, micro, self._waveforms, self.objective))
            rank_batches.append(rows)
        gathered = self._gather(rank_batches)
        if self.rank != 0:
            return None
        return record_validation(
            evaluation_id, self.version_id, gathered, logical, self.device,
            transform_name=self.transform_name,
            recording_progress=self._validation_recording_progress if self.distributed else None,
        )

    def _record_validation(self, epoch, checkpoint, metrics):
        metrics = {**metrics, **store_scores({name: metrics[name] for name in ("loss", "si_snr")})}
        self.validated.append({"epoch": epoch, "checkpoint_id": checkpoint, **metrics})
        history = self.previous_validations | {row["epoch"]: row for row in self.validated}
        chronological = [history[key] for key in sorted(history)]
        runtime.record_log(f"validation/{epoch}", json_bytes({
            "epoch": epoch, "checkpoint_id": checkpoint, **metrics,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "best_by_loss": rank_by_loss(chronological)[:5], "best_by_si_snr": rank_by_si_snr(chronological)[:5],
        }))
