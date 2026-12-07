"""Full-utterance VoiceBank evaluation and corpus WER checkpoint selection."""

import json

import kaldialign
import torch

from automl import runtime
from automl.evaluator import Evaluator
from automl.experiment.runtime import Interrupted

from .model import read_checkpoint
from .waveform import require_mono
from .wer_normalization.normalizer import EnglishTextNormalizer


class WordErrorRate(Evaluator):

    def __init__(self, settings=None, /, *, split="test", device="cuda", limit=None, test_material=None, ordinal=0):
        if settings is not None:
            values = self.resolve_settings(settings, None)
            split, device = values["split"], values["device"]
            limit, test_material, ordinal = values["limit"], values["test_material"], values["ordinal"]
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("limit must be a positive integer or null")
        if not isinstance(split, str) or not split.strip():
            raise ValueError("split must be a nonempty name")
        if test_material is not None and type(test_material) is not bool:
            raise ValueError("test_material must be a boolean or null")
        if type(ordinal) is not int:
            raise ValueError("ordinal must be an integer")
        self.split, self.device, self.limit = split, device, limit
        self.test_material = test_material
        self.ordinal = ordinal

    @classmethod
    def resolve_settings(cls, settings, root):
        values = super().resolve_settings(settings, root)
        cls(**values)
        return values

    @classmethod
    def dependencies(cls, name, components, plan):
        return ("torch", "nemo_toolkit", "kaldialign")

    @classmethod
    def selection_metrics(cls, settings):
        return ("wer",)

    @torch.no_grad()
    def evaluate(self, components, context=None, model=None, *, predictions=None):
        if context is None:
            evaluation_input = runtime.evaluation_input()
            if evaluation_input["input_kind"] != "checkpoint":
                raise ValueError("WER evaluation requires a speech checkpoint")
            model = components["model"]
            _, state = read_checkpoint(evaluation_input["input_checkpoint_id"])
            model.load_state_dict(state["model"])
            evaluation_id = runtime.record_evaluation(self.ordinal)
            return self.measure(components, model, evaluation_id)
        if model is None or predictions is not None:
            raise ValueError("WER evaluation requires the speech enhancement model")
        version, pairs = context.open_dataset(components)
        report, inputs = self._measure(
            version, pairs, model, log=context.log, stop_requested=context.stop_requested, interrupted=Interrupted,
            record=lambda uid, value: context.record_result(uid, {"dataset_version": version, "split": self.split}, value),
        )
        conditions = {key: report[key] for key in (
            "dataset_version", "split", "test_material", "limit", "target_count", "inference_mode",
        )}
        inputs = [dict(kind="result", result_id=uid, run_id=context.run_id,
                       evaluation_id=context.evaluation_id) for uid in inputs]
        context.publish_aggregate("wer", report["wer"], conditions, not report["complete"], inputs)
        return {**report, "aggregate_ids": ["wer"]}

    @torch.no_grad()
    def measure(self, components, model, evaluation_id):
        """Measure the same saved state from training or a dedicated evaluation stage."""
        version, pairs = components["dataset"].open_for_run("dataset")

        def log(name, **fields):
            runtime.record_log(f"{name}-{evaluation_id}", json.dumps(fields, ensure_ascii=False).encode())

        def record(uid, value):
            runtime.record_measurement(evaluation_id, version, uid,
                                       {**value, "split": self.split, "inference_mode": "enhance"})

        report, inputs = self._measure(
            version, pairs, model, log=log, record=record, stop_requested=runtime.stop_requested,
            interrupted=runtime.Interrupted,
        )
        if not report["complete"]:
            raise ValueError(f"WER requires at least one utterance in split {self.split!r}")
        runtime.record_aggregate(evaluation_id, 0, {**report, "name": "wer"}, [
            {"version_id": version, "sample_id": uid} for uid in inputs
        ])
        return report

    def _measure(self, version, pairs, model, *, log, record, stop_requested, interrupted):
        target_ids = pairs.sample_ids(self.split)[:self.limit]
        conditions = {"dataset_version": version, "split": self.split, "test_material": self.test_material,
                      "limit": self.limit, "target_count": len(target_ids), "inference_mode": "enhance"}
        log("evaluation_targets", **conditions, sample_ids=target_ids)
        normalize = EnglishTextNormalizer()
        apostrophes = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
        errors = words = 0
        inputs = []
        try:
            if target_ids:
                asr = model.recognizer(device=self.device)
            for uid in target_ids:
                if stop_requested():
                    raise interrupted("WER evaluation stopped between utterances")
                try:
                    sample = pairs.get_sample(uid)
                except (FloatingPointError, ValueError) as exc:
                    raise ValueError(f"Cannot read WER utterance {uid}: {exc}") from exc
                if sample.sample_id != uid:
                    raise ValueError(f"Requested WER target {uid}, received {sample.sample_id}")
                reference = normalize((sample.metadata.get("transcript") or "").translate(apostrophes)).split()
                if not reference:
                    raise ValueError(f"Missing reference words for {uid}")
                _, noisy = sample.data
                try:
                    require_mono(noisy, "WER noisy waveform")
                    enhanced = model.enhance(noisy.to(self.device))
                    require_mono(enhanced, "WER enhanced waveform")
                    if enhanced.shape != noisy.shape:
                        raise ValueError("Enhancement changed the number of samples")
                    lengths = enhanced.new_tensor([enhanced.numel()], dtype=torch.long)
                    recognition, = asr.recognize(enhanced.unsqueeze(0), lengths)
                    text = recognition.text
                    if not isinstance(text, str):
                        raise ValueError("The recognizer must return text")
                except (FloatingPointError, ValueError) as exc:
                    raise ValueError(f"Cannot evaluate WER utterance {uid}: {exc}") from exc
                counts = kaldialign.edit_distance(reference, normalize(text.translate(apostrophes)).split())
                edits = counts["total"]
                record(sample.sample_id, {"hypothesis": text, "errors": edits, "words": len(reference)})
                inputs.append(sample.sample_id)
                errors += edits
                words += len(reference)
        finally:
            log("wer_processed", utterances=len(inputs))
        complete = bool(target_ids) and len(inputs) == len(target_ids)
        wer = errors / words if words else None
        return {**conditions, "complete": complete, "wer": wer, "errors": errors,
                "utterances": len(inputs), "reference_words": words}, inputs
