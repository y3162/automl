"""Logical-batch FP32 SEMamba++ training with ASR-guided objectives."""

import math
import random
from itertools import chain
from contextlib import nullcontext

import numpy as np
import torch

from automl.experiment.runtime import Interrupted
from automl.trainer import Trainer

from .data import VoiceBankPairs, WaveBatch, crop_batch
from .loss import discriminator_loss, frame_denominators, generator_loss, guidance_labels
from .model import SpeechEnhancementModel, load_tensors, save_tensors
from .random import mix_seed, seed_training_stream, set_determinism


class GANUpdate:
    def __init__(self, model, *, learning_rate=0.0002, gamma=0.99, valid_frame_aggregation=False, grad_clip=None, replicas=()):
        self.model = model
        self.valid_frame_aggregation = valid_frame_aggregation
        self.grad_clip = grad_clip
        self.models = (model, *replicas)
        self.by_device = {next(m.generator.parameters()).device: m for m in self.models}
        self.recognizers = {}
        for replica in self.models:
            if replica.guidance.uses_asr:
                asr = replica.generator.recognizer()
                if replica.guidance.tdt_loss_enabled:
                    asr.enable_tdt_loss()
                self.recognizers[next(replica.generator.parameters()).device] = asr
        self._broadcast(("generator", "mrd", "cqt"))
        adamw = dict(lr=learning_rate, betas=(0.8, 0.99), weight_decay=0.01)
        self.optim_g = torch.optim.AdamW(model.generator.parameters(), **adamw)
        self.optim_d = torch.optim.AdamW(chain(model.mrd.parameters(), model.cqt.parameters()), **adamw)
        self.scheduler_g = torch.optim.lr_scheduler.ExponentialLR(self.optim_g, gamma)
        self.scheduler_d = torch.optim.lr_scheduler.ExponentialLR(self.optim_d, gamma)

    def _broadcast(self, names):
        for replica in self.models[1:]:
            for name in names:
                getattr(replica, name).load_state_dict(getattr(self.model, name).state_dict())

    def _accumulate_gradients(self, replica, names):
        # Reduce in utterance order, including when a short tail changes device.
        if replica is self.model:
            return
        for name in names:
            master = getattr(self.model, name)
            for target, local in zip(master.parameters(), getattr(replica, name).parameters(), strict=True):
                if local.grad is not None:
                    gradient = local.grad.detach().to(target.device)
                    if target.grad is None:
                        target.grad = gradient
                    else:
                        target.grad.add_(gradient)
                    local.grad = None

    def _update(self, names, optimizer):
        if self.grad_clip is not None:
            for name in names:
                torch.nn.utils.clip_grad_norm_(getattr(self.model, name).parameters(), self.grad_clip)
        optimizer.step()
        self._broadcast(names)

    @torch.no_grad()
    def _labels(self, model, batch, audio):
        if not (model.guidance.uses_asr or self.valid_frame_aggregation):
            return None, None, []
        asr = self.recognizers.get(audio.device)

        def recognize(waveform, kind):
            wave = waveform.detach().to(audio.device)
            return asr.recognize(wave[None], wave.new_tensor([wave.numel()], dtype=torch.long))[0]

        return guidance_labels(model.guidance, audio, batch.spans, full_references=batch.references,
                               recognize=recognize, asr=asr)

    @staticmethod
    def _tdt(asr, audio, lengths, targets, branch_state):
        # NeMo samples the RNNT/TDT mixture once per call with Python random.
        # Reuse the logical batch draw; per-utterance decoder RNG is independent
        # of device placement. All streams outside the call are checkpointable.
        values = []
        for row, ids in enumerate(targets):
            seed = torch.randint(2**62, (), device="cpu").item()
            following = random.getstate()
            devices = [audio.device] if audio.is_cuda else []
            try:
                random.setstate(branch_state)
                with torch.random.fork_rng(devices=devices):
                    torch.random.default_generator.manual_seed(seed)
                    if audio.is_cuda:
                        torch.cuda.manual_seed(seed)
                    value = asr.loss_from_ids(audio[row:row+1], lengths[row:row+1], [ids], deterministic_tdt=False)
            finally:
                random.setstate(following)
            values.append(value.reshape(()))
        return torch.stack(values).mean()

    def step(self, batches, accumulation=1):
        """Apply one complete logical batch. Legacy accumulation counts do not weight individual terms."""
        counts = [len(batch.clean) for batch in batches]
        if not counts or min(counts) < 1 or accumulation < 1:
            raise ValueError("Expected nonempty microbatches for one optimizer update")
        windows = {batch.clean.shape[1] for batch in batches}
        if len(windows) != 1:
            raise ValueError("All crops in a logical batch must have the configured window")
        count = sum(counts)
        # Batch-shaped CUDA reductions can leave different rounding residuals
        # in the nominally zero gradients of biases preceding instance norm.
        # AdamW amplifies these residuals. Keep the numerical kernel shape fixed
        # independently of how the caller loads and assigns microbatches.
        batches = [WaveBatch(batch.clean[i:i+1], batch.noisy[i:i+1], batch.references[i:i+1],
                             batch.spans[i:i+1]) for batch in batches for i in range(len(batch.clean))]
        for model in self.models:
            for module in (model.generator, model.mrd, model.cqt):
                module.train().zero_grad(set_to_none=True)
        labels = []
        metrics = {}

        def accumulate(name, loss):
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError(f"Non-finite SEMamba++ {name} loss")
            metrics[name] = metrics.get(name, 0.) + loss.detach().item()

        def device_scope(batch):
            return torch.cuda.device(batch.clean.device) if batch.clean.is_cuda else nullcontext()

        for batch in batches:
            model = self.by_device[batch.clean.device]
            with device_scope(batch):
                with torch.no_grad():
                    parts = model.generator(batch.clean, batch.noisy, batch.lengths)
                    labels.append(self._labels(model, batch, parts["audio"]))
                loss = discriminator_loss(model.cqt, model.mrd, batch.clean, parts["audio"]) * (len(batch.clean) / count)
                accumulate("discriminator", loss)
                loss.backward()
                self._accumulate_gradients(model, ("mrd", "cqt"))
        self._update(("mrd", "cqt"), self.optim_d)

        guidance = self.model.guidance
        alpha = guidance.error_weight_alpha if guidance.error_weight_enabled else 0.
        totals = frame_denominators(labels, windows.pop(), self.model.generator.hop, alpha)
        branch_state = random.getstate()
        if guidance.tdt_loss_enabled:
            random.random()
        try:
            for model in self.models:
                model.mrd.requires_grad_(False)
                model.cqt.requires_grad_(False)
            for batch, (mask, content, targets) in zip(batches, labels, strict=True):
                model = self.by_device[batch.clean.device]
                with device_scope(batch):
                    parts = model.generator(batch.clean, batch.noisy, batch.lengths)
                    audio = parts["audio"]
                    tdt = self._tdt(self.recognizers[audio.device], audio, content, targets, branch_state) if targets else None
                    loss, terms = generator_loss(model.cqt(batch.clean, audio), model.mrd(batch.clean, audio),
                                                 batch.clean, parts, guidance=guidance, sample_error=mask, content=content,
                                                 tdt=tdt, hop=model.generator.hop, frame_totals=totals,
                                                 utterance_fraction=len(batch.clean) / count)
                    for name, value in dict(generator=loss, **terms).items():
                        accumulate(name, value)
                    loss.backward()
                    self._accumulate_gradients(model, ("generator",))
        finally:
            for model in self.models:
                model.mrd.requires_grad_(True)
                model.cqt.requires_grad_(True)
        self._update(("generator",), self.optim_g)
        return metrics

    def end_epoch(self):
        self.scheduler_g.step()
        self.scheduler_d.step()

    def training_state(self, device):
        numpy_rng = np.random.get_state()
        return save_tensors({
            "optim_g": self.optim_g.state_dict(), "optim_d": self.optim_d.state_dict(),
            "scheduler_g": self.scheduler_g.state_dict(), "scheduler_d": self.scheduler_d.state_dict(),
            "python": random.getstate(), "numpy": (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })

    def restore_training(self, state, device):
        for key in ("optim_g", "optim_d", "scheduler_g", "scheduler_d"):
            getattr(self, key).load_state_dict(state[key])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device)


class GuidedSEMambaPPTrainer(Trainer):
    supports_resume = True

    checks_legacy_environment = True

    def __init__(self, epochs=100, max_steps=None, batch_size=8, micro_batch_size=8, window=48000,
                 seed=42, device="cuda", learning_rate=0.0002, gamma=0.99, grad_clip=None,
                 valid_frame_aggregation=False, save_every=None, selection_metric=None):
        self.epochs, self.max_steps = epochs, max_steps
        self.batch_size, self.micro_batch_size, self.window = batch_size, micro_batch_size, window
        self.devices = [torch.device(d) for d in (device if isinstance(device, list) else [device])]
        self.seed, self.device = seed, self.devices[0]
        self.learning_rate, self.gamma, self.grad_clip = learning_rate, gamma, grad_clip
        self.valid_frame_aggregation = valid_frame_aggregation
        self.save_every, self.selection_metric = save_every, selection_metric

    @classmethod
    def resolve_settings(cls, settings, root):
        values = super().resolve_settings(settings, root)
        for key in ("epochs", "batch_size", "micro_batch_size", "window", "max_steps", "save_every"):
            if values[key] is None and key in {"max_steps", "save_every"}:
                continue
            if type(values[key]) is not int or values[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if values["window"] <= 1024:
            raise ValueError("The longest mel window needs more than 1024 waveform samples")
        for key in ("learning_rate", "gamma", "grad_clip"):
            if key == "grad_clip" and values[key] is None:
                continue
            if type(values[key]) not in {float, int} or not math.isfinite(values[key]) or values[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if type(values["valid_frame_aggregation"]) is not bool or type(values["seed"]) is not int:
            raise ValueError("Expected a boolean valid_frame_aggregation and an integer seed")
        devices = values["device"] if isinstance(values["device"], list) else [values["device"]]
        devices = [torch.device(d) for d in devices]
        if len(devices) > 1 and (len(set(devices)) != len(devices) or
                                 any(d.type != "cuda" or d.index is None for d in devices)):
            raise ValueError("multi-GPU training needs distinct explicit CUDA devices")
        if not devices or any(d.type not in {"cuda", "cpu"} for d in devices):
            raise ValueError("device must be cpu or cuda")
        if values["selection_metric"] not in {None, "wer"}:
            raise ValueError("selection_metric must be wer or null")
        return values

    @classmethod
    def validate_components(cls, implementations):
        for key, cls_ in (("model", SpeechEnhancementModel), ("dataset", VoiceBankPairs)):
            if key not in implementations or not issubclass(implementations[key], cls_):
                raise ValueError(f"{key} must implement {cls_.__name__}")

    @classmethod
    def validate_execution(cls, name, components, plan):
        settings = components[name]["settings"]
        guidance = components["model"]["settings"]["guidance"]
        devices = settings["device"] if isinstance(settings["device"], list) else [settings["device"]]
        for name in devices:
            device = torch.device(name)
            if guidance["tdt_loss_enabled"] and device.type != "cuda":
                raise ValueError("NeMo warprnnt_numba TDT training requires a CUDA device")
            if device.type == "cuda" and (not torch.cuda.is_available() or
                                          device.index is not None and device.index >= torch.cuda.device_count()):
                raise ValueError(f"Unavailable CUDA device for speech training: {name}")

    def validate_resume(self, training_state, progress):
        if set(progress) != {"step", "epoch", "offset"} or any(type(n) is not int or n < 0 for n in progress.values()):
            raise ValueError("Invalid step, epoch or sample offset in speech checkpoint")
        state = load_tensors(training_state)
        if set(state) != {"optim_g", "optim_d", "scheduler_g", "scheduler_d", "python", "numpy", "torch", "cuda"}:
            raise ValueError("Missing optimizer, scheduler or random state in speech checkpoint")
        if self.device.type == "cuda" and state["cuda"] is None:
            raise ValueError("The checkpoint has no CUDA random state")

    def train(self, components, context, *, start_method):
        cuda = self.device.type == "cuda"
        set_determinism(True, cuda=cuda)
        if cuda and self.device.index is not None:
            torch.cuda.set_device(self.device)
        version, dataset = context.open_dataset(components)
        ids = dataset.sample_ids("train")
        if not ids:
            raise ValueError("The training split is empty")
        model = context.prepare_model(components).to(self.device)
        replicas = [components.create("model", SpeechEnhancementModel, mode="new").to(d) for d in self.devices[1:]]
        update = GANUpdate(model, replicas=replicas, learning_rate=self.learning_rate, gamma=self.gamma, grad_clip=self.grad_clip,
                           valid_frame_aggregation=self.valid_frame_aggregation)
        seed_training_stream(self.seed, cuda=cuda)
        step = epoch = offset = position = 0
        if start_method == "resume":
            initial = context.initial_states()
            self.validate_resume(initial["training"], initial["progress"])
            update.restore_training(load_tensors(initial["training"]), self.device)
            step, epoch, offset = (initial["progress"][k] for k in ("step", "epoch", "offset"))
            if offset > len(ids):
                raise ValueError("Checkpoint sample offset exceeds training split size")

        def states():
            return dict(model_state=model.state_dict(), training_state=update.training_state(self.device),
                        progress=dict(step=step, epoch=epoch, offset=offset))

        context.start_training(**states())
        latest = None
        generator = torch.Generator().manual_seed(mix_seed("per_rank", self.seed, 0))
        base_order = torch.randperm(len(ids), generator=generator).tolist()
        while epoch < self.epochs:
            order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(epoch)).tolist()
            while offset < len(ids) and (self.max_steps is None or step < self.max_steps):
                if context.stop_requested():
                    context.save_checkpoint(**states(), usage_range=position, reuse_identical=True)
                    raise Interrupted("Speech training stopped between optimizer updates")
                batch_ids = [ids[base_order[i]] for i in order[offset:offset + self.batch_size]]
                # Assign disjoint slices of the one shuffled logical batch. A short
                # last batch never repeats a sample to fill a device.
                chunk = min(self.micro_batch_size, math.ceil(len(batch_ids) / len(self.devices)))
                batches = [crop_batch([dataset.get_sample(i) for i in batch_ids[j:j + chunk]],
                                      self.window, self.seed, epoch, self.devices[(j // chunk) % len(self.devices)])
                           for j in range(0, len(batch_ids), chunk)]
                metrics = update.step(batches, accumulation=len(batches))
                step += 1
                position += 1
                offset += len(batch_ids)
                context.add(usage_id=str(step), position=position, batch_id=step, dataset_version=version,
                            split="train", sample_ids=batch_ids,
                            details={"epoch": epoch, "spans": [s for batch in batches for s in batch.spans]})
                context.log("training_progress", step=step, epoch=epoch, **metrics)
                latest = None
                if self.save_every and step % self.save_every == 0 and offset < len(ids):
                    latest = context.save_checkpoint(**states(), usage_range=position)
            if offset < len(ids):
                break
            metric = score = None
            if "validation" in components:
                try:
                    report = context.evaluate(components, model, component="validation", progress={"step": step})
                except Interrupted:
                    context.save_checkpoint(**states(), usage_range=position, reuse_identical=True)
                    raise
                if not report["complete"]:
                    raise ValueError("Speech validation did not complete")
                if self.selection_metric:
                    score = report[self.selection_metric]
                    split = report.get("split")
                    metric = dict(name=self.selection_metric, direction="min", evaluation_id=context.last_evaluation,
                                  split=split, dataset_version=report.get("dataset_version"),
                                  selection_uses_test=split == "test", independent=False)
            update.end_epoch()
            epoch += 1
            offset = 0
            latest = context.save_checkpoint(**states(), usage_range=position, score=score, metric=metric)
            if self.max_steps is not None and step >= self.max_steps:
                break
        if latest is None:
            latest = context.save_checkpoint(**states(), usage_range=position, reuse_identical=True)
        if self.selection_metric and epoch and "validation" in components:
            latest, _ = context.best_checkpoint(direction="min")
        return {"checkpoint": latest, "step": step, "epoch": epoch, "usage_range": position}
