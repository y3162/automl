"""Logical-batch FP32 SEMamba++ training with ASR-guided objectives."""

import json
import math
import random
from contextlib import nullcontext

import numpy as np
import torch

from automl import runtime
from automl.experiment import Error
from automl.experiment.config import Components
from automl.experiment.errors import TrainingUsageError
from automl.experiment.runtime import Interrupted
from automl.trainer import Trainer, optional_stop_checkpoint

from .data import VoiceBankPairs, WaveBatch, WaveCrop
from .loss import discriminator_loss, frame_denominators, generator_loss, guidance_labels
from .model import SpeechEnhancementModel, load_tensors, read_checkpoint, require_finite_state, save_tensors
from .random import mix_seed, seed_training_stream, set_determinism


class GANUpdate:
    def __init__(self, model, *, learning_rate=0.0002, gamma=0.99, valid_frame_aggregation=False, grad_clip=None,
                 replicas=(), prepare_recognizers=True):
        self.model = model
        self.valid_frame_aggregation = valid_frame_aggregation
        self.grad_clip = grad_clip
        self.models = (model, *replicas)
        self.by_device = {next(m.generator.parameters()).device: m for m in self.models}
        self.recognizers = {}
        if prepare_recognizers:
            for replica in self.models:
                if replica.guidance.uses_asr:
                    asr = replica.generator.recognizer()
                    if replica.guidance.tdt_loss_enabled:
                        asr.enable_tdt_loss()
                    self.recognizers[next(replica.generator.parameters()).device] = asr
        self._broadcast(("generator", "mrd", "cqt"))
        adamw = dict(lr=learning_rate, betas=(0.8, 0.99), weight_decay=0.01)

        def optimizer(named_parameters):
            names, parameters = zip(*named_parameters, strict=True)
            return torch.optim.AdamW([{"params": list(parameters), "param_names": list(names)}], **adamw)

        self.optim_g = optimizer(model.generator.named_parameters())
        self.optim_d = optimizer(
            (f"{module_name}.{name}", parameter)
            for module_name in ("mrd", "cqt")
            for name, parameter in getattr(model, module_name).named_parameters()
        )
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

    def _update(self, names, optimizer, optimizer_name):
        if self.grad_clip is not None:
            for name in names:
                torch.nn.utils.clip_grad_norm_(getattr(self.model, name).parameters(), self.grad_clip,
                                               error_if_nonfinite=True)
        optimizer.step()
        require_finite_state({name: getattr(self.model, name).state_dict() for name in names}, "model")
        require_finite_state(optimizer.state_dict(), f"training.{optimizer_name}")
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
            total = metrics.get(name, 0.) + loss.detach().item()
            if not math.isfinite(total):
                raise FloatingPointError(f"Non-finite SEMamba++ {name} loss")
            metrics[name] = total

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
        self._update(("mrd", "cqt"), self.optim_d, "optim_d")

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
        self._update(("generator",), self.optim_g, "optim_g")
        return metrics

    def end_epoch(self):
        self.scheduler_g.step()
        self.scheduler_d.step()
        self._validate_schedulers()

    def learning_conditions(self):
        return {
            name: {"learning_rates": [group["lr"] for group in scheduler.optimizer.param_groups],
                   "gamma": scheduler.gamma}
            for name, scheduler in (("generator", self.scheduler_g), ("discriminators", self.scheduler_d))
        }

    def override_learning_rates(self, learning_rate, gamma):
        for scheduler in (self.scheduler_g, self.scheduler_d):
            groups = scheduler.optimizer.param_groups
            for group in groups:
                group["lr"] = group["initial_lr"] = learning_rate
            scheduler.base_lrs = [learning_rate] * len(groups)
            scheduler._last_lr = list(scheduler.base_lrs)
            scheduler.gamma = gamma
        self._validate_schedulers()

    def _validate_schedulers(self):
        for name in ("scheduler_g", "scheduler_d"):
            scheduler = getattr(self, name)
            state = scheduler.state_dict()
            require_finite_state(state, f"training.{name}")
            for field in ("last_epoch", "_step_count"):
                if type(state[field]) is not int or state[field] < 0:
                    raise ValueError(f"{name} {field} must be a nonnegative integer")
            groups = scheduler.optimizer.param_groups
            rates = [group["lr"] for group in groups]
            base_rates = [group["initial_lr"] for group in groups]
            if (type(scheduler.gamma) not in (int, float) or scheduler.gamma <= 0
                    or any(type(rate) not in (int, float) or rate < 0 for rate in rates)
                    or any(type(rate) not in (int, float) or rate <= 0 for rate in base_rates)
                    or rates != state["_last_lr"] or base_rates != state["base_lrs"]):
                raise ValueError(f"{name} learning rate state is inconsistent with its optimizer")

    @staticmethod
    def _validate_optimizer(optimizer, name):
        parameters = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        negative_moments = {}
        for parameter, moments in optimizer.state.items():
            if id(parameter) not in parameters:
                raise ValueError(f"{name} has state for an unknown parameter")
            for field in ("exp_avg", "exp_avg_sq"):
                moment = moments.get(field)
                if not isinstance(moment, torch.Tensor) or moment.shape != parameter.shape:
                    raise ValueError(f"{name} {field} shape does not match its parameter")
            variance = moments["exp_avg_sq"]
            if variance.is_complex():
                variance = torch.view_as_real(variance)
            negative_moments.setdefault(variance.device, []).append((variance < 0).any())
            step = moments.get("step")
            count = step.item() if isinstance(step, torch.Tensor) and step.numel() == 1 else None
            if type(count) not in (int, float) or not math.isfinite(count) or count < 0 or int(count) != count:
                raise ValueError(f"{name} step must be a finite nonnegative integer")
        require_finite_state(optimizer.state_dict(), f"training.{name}")
        if any(torch.stack(flags).any().item() for flags in negative_moments.values()):
            raise ValueError(f"{name} exp_avg_sq must be nonnegative")

    def training_state(self, device):
        for name in ("optim_g", "optim_d"):
            self._validate_optimizer(getattr(self, name), name)
        self._validate_schedulers()
        numpy_rng = np.random.get_state()
        return {
            "optim_g": self.optim_g.state_dict(), "optim_d": self.optim_d.state_dict(),
            "scheduler_g": self.scheduler_g.state_dict(), "scheduler_d": self.scheduler_d.state_dict(),
            "python": random.getstate(), "numpy": (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }

    def restore_training(self, state, device):
        for key in ("optim_g", "optim_d"):
            optimizer = getattr(self, key)
            saved = state[key]
            groups = []
            for source, target in zip(saved["param_groups"], optimizer.param_groups, strict=True):
                names = target["param_names"]
                group = {**source, "param_names": names}
                if "param_names" in source:
                    ids = dict(zip(source["param_names"], source["params"], strict=True))
                    if (ids.keys() != set(names) or len(ids) != len(source["params"])
                            or len(set(ids.values())) != len(ids)):
                        raise ValueError(f"{key} parameters do not match the saved parameter names")
                    group["params"] = [ids[name] for name in names]
                # Older snapshots rely on the model's original parameter order.
                groups.append(group)
            optimizer.load_state_dict({**saved, "param_groups": groups})
            self._validate_optimizer(optimizer, key)
        for key in ("scheduler_g", "scheduler_d"):
            scheduler = getattr(self, key)
            saved = state[key]
            if any(field not in saved for field in ("gamma", "base_lrs", "last_epoch", "_step_count", "_last_lr")):
                raise ValueError(f"{key} is missing continuation fields")
            scheduler.load_state_dict(saved)
        self._validate_schedulers()
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device)


_TRAINER_DEFAULTS = {
    "epochs": 100, "max_steps": None, "batch_size": 8, "micro_batch_size": 8, "window": 48000,
    "seed": 42, "device": "cuda", "learning_rate": 0.0002, "gamma": 0.99, "grad_clip": None,
    "valid_frame_aggregation": False, "save_every": None, "selection_metric": None, "train_split": "train",
    "evaluators": None, "resume_lr": "restore",
}

class GuidedSEMambaPPTrainer(Trainer):
    supports_resume = True

    def __init__(self, settings=None, /, **overrides):
        values = self.resolve_settings(overrides if settings is None else settings, None)
        self.epochs, self.max_steps = values["epochs"], values["max_steps"]
        self.batch_size = values["batch_size"]
        self.micro_batch_size = values["micro_batch_size"]
        self.window = values["window"]
        device = values["device"]
        self.devices = [torch.device(d) for d in (device if isinstance(device, list) else [device])]
        self.seed, self.device = values["seed"], self.devices[0]
        self.learning_rate, self.gamma, self.grad_clip = (values[key] for key in ("learning_rate", "gamma", "grad_clip"))
        self.resume_lr = values["resume_lr"]
        self.valid_frame_aggregation = values["valid_frame_aggregation"]
        self.save_every, self.selection_metric = values["save_every"], values["selection_metric"]
        self.train_split = values["train_split"]
        self.evaluators = values["evaluators"]

    @classmethod
    def resolve_settings(cls, settings, root):
        unknown = settings.keys() - _TRAINER_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Unknown speech trainer settings {sorted(unknown)}")
        values = _TRAINER_DEFAULTS | settings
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
        if values["resume_lr"] not in ("restore", "override"):
            raise ValueError("resume_lr must be restore or override")
        if type(values["valid_frame_aggregation"]) is not bool or type(values["seed"]) is not int:
            raise ValueError("Expected a boolean valid_frame_aggregation and an integer seed")
        devices = values["device"] if isinstance(values["device"], list) else [values["device"]]
        devices = [torch.device(d) for d in devices]
        if len(devices) > 1 and (len(set(devices)) != len(devices) or
                                 any(d.type != "cuda" or d.index is None for d in devices)):
            raise ValueError("multi-GPU training needs distinct explicit CUDA devices")
        if not devices or any(d.type not in {"cuda", "cpu"} for d in devices):
            raise ValueError("device must be cpu or cuda")
        if not isinstance(values["train_split"], str) or not values["train_split"].strip():
            raise ValueError("train_split must be a nonempty string")
        if values["selection_metric"] not in {None, "wer"}:
            raise ValueError("selection_metric must be wer or null")
        evaluators = values["evaluators"]
        if evaluators is not None and (
            not isinstance(evaluators, list) or any(not isinstance(name, str) or not name for name in evaluators)
        ):
            raise ValueError("evaluators must be an array of evaluator names or null")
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
        cls._validate_devices(settings["device"], tdt=guidance["tdt_loss_enabled"])

    @staticmethod
    def _validate_devices(devices, *, tdt):
        devices = devices if isinstance(devices, list) else [devices]
        for name in devices:
            device = torch.device(name)
            if tdt and device.type != "cuda":
                raise ValueError("NeMo warprnnt_numba TDT training requires a CUDA device")
            if device.type == "cuda" and (not torch.cuda.is_available() or
                                          device.index is not None and device.index >= torch.cuda.device_count()):
                raise ValueError(f"Unavailable CUDA device for speech training: {name}")

    def _resume_state(self, training_state, progress, sample_ids=None):
        if set(progress) != {"step", "epoch", "offset"} or any(type(n) is not int or n < 0 for n in progress.values()):
            raise ValueError("Invalid step, epoch or sample offset in speech checkpoint")
        state = load_tensors(training_state)
        keys = {"optim_g", "optim_d", "scheduler_g", "scheduler_d", "python", "numpy", "torch", "cuda", "epoch_order"}
        if not isinstance(state, dict) or state.keys() - {"transform_states"} != keys:
            raise ValueError("Incomplete training state in speech checkpoint")
        order = state.pop("epoch_order")
        offset = progress["offset"]
        if offset:
            if (not isinstance(order, list) or len(order) < offset
                    or any(not isinstance(uid, str) or not uid for uid in order) or len(set(order)) != len(order)):
                raise ValueError("Invalid partial epoch order in speech checkpoint")
            if sample_ids is not None and set(order) != set(sample_ids):
                raise ValueError("Speech checkpoint order does not match the training split")
        elif order is not None:
            raise ValueError("An epoch boundary must have no saved sample order")
        if self.device.type == "cuda" and state["cuda"] is None:
            raise ValueError("The checkpoint has no CUDA random state")
        require_finite_state(state, "training")
        return state, order

    def validate_resume(self, training_state, progress):
        self._resume_state(training_state, progress)

    def _restore_update(self, update, state):
        update.restore_training(state, self.device)
        if self.resume_lr == "override":
            update.override_learning_rates(self.learning_rate, self.gamma)

    def _training_state(self, update, order, offset, *, wave_crop=None):
        state = {**update.training_state(self.device), "epoch_order": order if offset else None}
        state = self.checkpoint_transform_states(state, wave_crop=wave_crop)
        if "transform_states" in state:
            transform_states = state["transform_states"]
            require_finite_state(transform_states, "training.transform_states")
            # Check the format accepted by the restricted checkpoint reader.
            load_tensors(save_tensors(transform_states))
        return save_tensors(state)

    @staticmethod
    def _permute(ids, seed):
        generator = torch.Generator().manual_seed(seed)
        return [ids[index] for index in torch.randperm(len(ids), generator=generator).tolist()]

    def _build_update(self, model, replicas=(), *, prepare_recognizers=True):
        return GANUpdate(model, replicas=replicas, learning_rate=self.learning_rate, gamma=self.gamma,
                         grad_clip=self.grad_clip, valid_frame_aggregation=self.valid_frame_aggregation,
                         prepare_recognizers=prepare_recognizers)

    def _step(self, cropped, update):
        # Assign disjoint slices of the one shuffled logical batch.
        chunk = min(self.micro_batch_size, math.ceil(len(cropped.clean) / len(self.devices)))
        batches = []
        for start in range(0, len(cropped.clean), chunk):
            cut = slice(start, start + chunk)
            device = self.devices[(start // chunk) % len(self.devices)]
            batches.append(WaveBatch(cropped.clean[cut].to(device), cropped.noisy[cut].to(device),
                                     cropped.references[cut], cropped.spans[cut]))
        return update.step(batches, accumulation=len(batches))

    def _measure_saved_model(self, components, model, checkpoint_id, ordinal):
        evaluation_id = runtime.record_evaluation(ordinal, checkpoint_id=checkpoint_id)
        numpy_rng, python_rng = np.random.get_state(), random.getstate()
        validation = components["validation"]
        device = torch.device(validation.device)

        def concrete(device):
            if device.type == "cuda" and device.index is None:
                return torch.device("cuda", torch.cuda.current_device())
            return device

        train_device, evaluation_device = concrete(self.device), concrete(device)
        devices = sorted({device.index for device in (train_device, evaluation_device) if device.type == "cuda"})
        with torch.random.fork_rng(devices=devices):
            try:
                evaluation_model = model
                if train_device != evaluation_device:
                    evaluation_model = model.replica()
                    evaluation_model.load_state_dict(model.state_dict())
                report = runtime.call_evaluator(
                    "validation", validation.measure, components, evaluation_model, evaluation_id,
                )
                return evaluation_id, report
            finally:
                np.random.set_state(numpy_rng)
                random.setstate(python_rng)

    @staticmethod
    def _log(name, **fields):
        runtime.record_log(name, json.dumps(fields, ensure_ascii=False, sort_keys=True, allow_nan=False).encode())

    def run(self, components):
        """Train in a Store child and choose a saved state for any planned evaluation."""
        model = components["model"]
        self._validate_devices(self.devices, tdt=model.guidance.tdt_loss_enabled)
        cuda = self.device.type == "cuda"
        set_determinism(True, cuda=cuda)
        if cuda and self.device.index is not None:
            torch.cuda.set_device(self.device)
        version, dataset = components["dataset"].open_for_run("dataset")
        ids = dataset.sample_ids(self.train_split)
        if not ids:
            raise ValueError("The training split is empty")
        crop = components["wave_crop"]
        stateful_crop = crop if getattr(crop, "stateful", False) else None
        if stateful_crop is not None:
            stateful_crop.require_continuation()
        step = epoch = offset = position = 0
        relation = runtime.link()
        order = restored_update = None
        if relation is not None:
            if relation["link_kind"] == "continuation":
                progress, state = read_checkpoint(relation["link_checkpoint_id"])
                if state["version_id"] != version or state["train_split"] != self.train_split:
                    raise ValueError("Speech continuation requires the saved data version and training split")
                restored_update, order = self._resume_state(state["training"], progress, ids)
                self.restore_transform_states(restored_update, wave_crop=stateful_crop)
                step, epoch, offset = (progress[key] for key in ("step", "epoch", "offset"))
            else:
                inputs = relation["initialization_inputs"]
                if len(inputs) != 1 or inputs[0]["component_name"] != "model":
                    raise ValueError("Speech initialization expects one input for the model component")
                _, state = read_checkpoint(inputs[0]["checkpoint_id"])
            model.load_state_dict(state["model"])
        model.to(self.device)
        replicas = [model.replica().to(device) for device in self.devices[1:]]
        update = self._build_update(model, replicas)
        seed_training_stream(self.seed, cuda=cuda)
        restored_conditions = {}
        if restored_update is not None:
            self._restore_update(update, restored_update)
            restored_conditions["optimizer_parameter_matching"] = {
                key: ["name" if "param_names" in group else "position" for group in restored_update[key]["param_groups"]]
                for key in ("optim_g", "optim_d")
            }
        self._log("training_conditions", resume_lr=self.resume_lr if restored_update is not None else None,
                  optimizer_settings=update.learning_conditions(), **restored_conditions)

        ordinal = 0
        latest = None
        scored = []
        validation_ordinal = 0
        reserved_ordinals = {
            value for name in self.evaluators or ()
            if type(value := getattr(components.get(name), "ordinal", None)) is int
        }

        def save():
            nonlocal ordinal, latest
            progress = {"step": step, "epoch": epoch, "offset": offset}
            snapshot = save_tensors({
                "model": model.state_dict(),
                "training": self._training_state(update, order, offset, wave_crop=stateful_crop),
                "version_id": version, "train_split": self.train_split,
            })
            extents = [{"process": 0, "end_position": position}] if position else []
            latest = runtime.record_checkpoint(ordinal, progress, snapshot, extents)
            ordinal += 1
            return latest

        def check_stop():
            if not runtime.stop_requested():
                return
            if latest is None:
                try:
                    save()
                except (OSError, Error) as error:
                    if isinstance(error, Error) and error.code != "invalid_store":
                        raise
                    self._log("interruption_checkpoint_failed", step=step, epoch=epoch, offset=offset,
                              reason=str(error))
            raise runtime.Interrupted("Speech training stopped between optimizer updates")

        base_order = self._permute(ids, mix_seed("per_rank", self.seed, 0))
        while epoch < self.epochs:
            if order is None:
                order = self._permute(base_order, epoch)
            while offset < len(ids) and (self.max_steps is None or step < self.max_steps):
                check_stop()
                batch_ids = order[offset:offset + self.batch_size]
                samples = [dataset.get_sample(sample_id) for sample_id in batch_ids]
                transformed = crop.apply((samples, epoch))
                metrics = self._step(transformed.data, update)
                step += 1
                offset += len(batch_ids)
                latest = None
                for uid, reproduction in zip(batch_ids, transformed.reproduction, strict=True):
                    position += 1
                    runtime.record_usage(0, position, version, uid, {
                        "epoch": epoch, "step": step, "split": self.train_split, "transform": "wave_crop",
                        "reproduction_schema": crop.reproduction_schema, "crop": reproduction,
                    })
                self._log(f"training_progress-{step}", step=step, epoch=epoch,
                          optimizer_settings=update.learning_conditions(), **metrics)
                if self.save_every and step % self.save_every == 0 and offset < len(ids):
                    try:
                        save()
                    except (OSError, Error) as error:
                        if isinstance(error, Error) and error.code != "invalid_store":
                            raise
                        self._log(f"intermediate_checkpoint_save_error-{step}", step=step, epoch=epoch,
                                  reason=str(error))
            check_stop()
            if offset < len(ids):
                break
            update.end_epoch()
            epoch += 1
            offset = 0
            order = None
            checkpoint_id = save()
            if "validation" in components:
                validation_ordinal = max(validation_ordinal + 1, step + 1)
                while validation_ordinal in reserved_ordinals:
                    validation_ordinal += 1
                try:
                    evaluation_id, report = self._measure_saved_model(
                        components, model, checkpoint_id, validation_ordinal,
                    )
                except runtime.Interrupted:
                    raise
                except Exception as error:
                    self._log(f"validation_unavailable-{step}", step=step, reason=str(error),
                              checkpoint_id=checkpoint_id)
                else:
                    score = report.get(self.selection_metric)
                    if report["complete"] and type(score) in (int, float) and math.isfinite(score):
                        scored.append((score, checkpoint_id, evaluation_id))
            if self.max_steps is not None and step >= self.max_steps:
                break

        if latest is None:
            save()
        if self.selection_metric is None:
            return None if self.evaluators is None else {"checkpoint_id": latest, "evaluators": self.evaluators}
        for score, checkpoint_id, evaluation_id in sorted(scored):
            checkpoint = runtime.read("checkpoint", checkpoint_id=checkpoint_id).payload
            if checkpoint["state_digest"] is not None:
                self._log("checkpoint_selection", checkpoint_id=checkpoint_id, evaluation_id=evaluation_id,
                          metric=self.selection_metric, direction="min", score=score)
                return None if self.evaluators is None else {
                    "checkpoint_id": checkpoint_id, "evaluators": self.evaluators,
                }
        reason = f"No retained checkpoint received a completed {self.selection_metric} score"
        self._log("checkpoint_selection", checkpoint_id=None, reason=reason)
        return None if self.evaluators is None else {"skipped": reason}

    def validate_restored_checkpoint(self, models, training_state, progress):
        state, _ = self._resume_state(training_state, progress)
        # Model parameters stay on CPU during validation, including saves from an active CUDA run.
        # Only the configured device's RNG needs to exercise its native state loader.
        devices = [self.device] if self.device.type == "cuda" else []
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        with torch.random.fork_rng(devices=devices):
            try:
                update = self._build_update(models["model"], prepare_recognizers=False)
                update.restore_training(state, self.device)
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)

    def _validation_score(self, context, components, model, step):
        if "validation" not in components:
            return None, None
        previous_evaluation = context.last_evaluation
        try:
            report = context.evaluate(components, model, component="validation", progress={"step": step})
        except Interrupted:
            raise
        except Exception as exc:
            evaluation_id = context.last_evaluation
            context.log("validation_unavailable", step=step, reason=str(exc) or type(exc).__name__,
                        evaluation_id=evaluation_id if evaluation_id != previous_evaluation else None)
            return None, None
        if not report["complete"]:
            context.log("validation_unavailable", step=step, reason="Validation did not complete",
                        evaluation_id=context.last_evaluation)
            return None, None
        if self.selection_metric is None:
            return None, None
        score = report.get(self.selection_metric)
        if type(score) not in (int, float) or not math.isfinite(score):
            context.log("validation_unavailable", step=step, reason=f"Missing finite {self.selection_metric} score",
                        evaluation_id=context.last_evaluation)
            return None, None
        metric = dict(name=self.selection_metric, direction="min", evaluation_id=context.last_evaluation,
                      split=report.get("split"), dataset_version=report.get("dataset_version"),
                      selection_uses_test=report.get("test_material"), independent=False)
        if report.get("inference_mode") is not None:
            metric["inference_mode"] = report["inference_mode"]
        return score, metric

    def train(self, components, context, *, start_method):
        cuda = self.device.type == "cuda"
        set_determinism(True, cuda=cuda)
        if cuda and self.device.index is not None:
            torch.cuda.set_device(self.device)
        version, dataset = context.open_dataset(components)
        ids = dataset.sample_ids(self.train_split)
        if not ids:
            raise ValueError("The training split is empty")
        crop_config = {"components": {"wave_crop": {
            "implementation": f"{WaveCrop.__module__}.{WaveCrop.__qualname__}",
            "settings": WaveCrop.resolve_settings({"window": self.window, "seed": self.seed}, components.root),
        }}}
        crop = Components(crop_config, components.root, source_id=components.source_id).create("wave_crop", WaveCrop)
        model = context.prepare_model(components).to(self.device)
        replicas = [components.create("model", SpeechEnhancementModel, mode="new").to(d) for d in self.devices[1:]]
        update = self._build_update(model, replicas)
        seed_training_stream(self.seed, cuda=cuda)
        step = epoch = offset = position = 0
        order = None
        if start_method == "resume":
            initial = context.initial_states()
            state, order = self._resume_state(initial["training"], initial["progress"], ids)
            self._restore_update(update, state)
            step, epoch, offset = (initial["progress"][k] for k in ("step", "epoch", "offset"))

        def states():
            return dict(model_state=model.state_dict(), training_state=self._training_state(update, order, offset),
                        progress=dict(step=step, epoch=epoch, offset=offset))

        def save_at_stop():
            with optional_stop_checkpoint(context, usage_range=position, step=step, epoch=epoch, offset=offset):
                context.save_checkpoint(**states(), usage_range=position, reuse_identical=True)

        context.start_training(**states())
        latest = None
        base_order = self._permute(ids, mix_seed("per_rank", self.seed, 0))
        while epoch < self.epochs:
            if order is None:
                order = self._permute(base_order, epoch)
            while offset < len(ids) and (self.max_steps is None or step < self.max_steps):
                if context.stop_requested():
                    save_at_stop()
                    raise Interrupted("Speech training stopped between optimizer updates")
                batch_ids = order[offset:offset + self.batch_size]
                samples = [dataset.get_sample(sample_id) for sample_id in batch_ids]
                cropped, stage = crop.apply_stage((samples, epoch), input={
                    "dataset_version": version, "sample_ids": batch_ids,
                })
                metrics = self._step(cropped, update)
                step += 1
                position += 1
                offset += len(batch_ids)
                context.add(usage_id=str(step), position=position, batch_id=step, dataset_version=version,
                            split=self.train_split, sample_ids=batch_ids,
                            details={"epoch": epoch, "transform_stages": [stage]})
                context.log("training_progress", step=step, epoch=epoch, **metrics)
                latest = None
                if self.save_every and step % self.save_every == 0 and offset < len(ids):
                    try:
                        latest = context.save_checkpoint(**states(), usage_range=position)
                    except TrainingUsageError:
                        raise
                    except Exception as exc:
                        context.log("intermediate_checkpoint_save_error", step=step, epoch=epoch,
                                    reason=str(exc) or type(exc).__name__)
            if offset < len(ids):
                break
            try:
                score, metric = self._validation_score(context, components, model, step)
            except Interrupted:
                save_at_stop()
                raise
            update.end_epoch()
            epoch += 1
            offset = 0
            order = None
            latest = context.save_checkpoint(**states(), usage_range=position, score=score, metric=metric)
            if self.max_steps is not None and step >= self.max_steps:
                break
        if latest is None:
            latest = context.save_checkpoint(**states(), usage_range=position, reuse_identical=True)
        result = {"step": step, "epoch": epoch, "usage_range": position, "required_checkpoint": latest}
        if self.selection_metric is None:
            return {**result, "checkpoint": latest}
        best = context.best_checkpoint(direction="min", metric=self.selection_metric)
        if best is None:
            return {**result, "checkpoint": None, "evaluation_disposition": "skipped",
                    "evaluation_reason": f"No retained checkpoint received a completed {self.selection_metric} score"}
        selected, _ = best
        return {**result, "checkpoint": selected}
