"""Full-utterance VoiceBank evaluation and corpus WER checkpoint selection."""

import kaldialign
import torch

from automl.evaluator import Evaluator
from automl.experiment.runtime import Interrupted

from .wer_normalization.normalizer import EnglishTextNormalizer


class WordErrorRate(Evaluator):

    def __init__(self, split="test", device="cuda", limit=None, test_material=None):
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("limit must be a positive integer or null")
        if not isinstance(split, str) or not split.strip():
            raise ValueError("split must be a nonempty name")
        if test_material is not None and type(test_material) is not bool:
            raise ValueError("test_material must be a boolean or null")
        self.split, self.device, self.limit = split, device, limit
        self.test_material = test_material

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
    def evaluate(self, components, context, model, *, predictions=None):
        if model is None or predictions is not None:
            raise ValueError("WER evaluation requires the speech enhancement model")
        version, pairs = context.open_dataset(components)
        target_ids = pairs.sample_ids(self.split)[:self.limit]
        conditions = {"dataset_version": version, "split": self.split, "test_material": self.test_material,
                      "limit": self.limit, "target_count": len(target_ids), "inference_mode": "enhance"}
        context.log("evaluation_targets", **conditions, sample_ids=target_ids)
        normalize = EnglishTextNormalizer()
        apostrophes = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
        errors = words = 0
        inputs = []
        try:
            if target_ids:
                asr = model.recognizer(device=self.device)
            for uid in target_ids:
                if context.stop_requested():
                    raise Interrupted("WER evaluation stopped between utterances")
                sample = pairs.get_sample(uid)
                if sample.sample_id != uid:
                    raise ValueError(f"Requested WER target {uid}, received {sample.sample_id}")
                reference = normalize((sample.metadata.get("transcript") or "").translate(apostrophes)).split()
                if not reference:
                    raise ValueError(f"Missing reference words for {uid}")
                _, noisy = sample.data
                enhanced = model.enhance(noisy.to(self.device))
                lengths = enhanced.new_tensor([enhanced.numel()], dtype=torch.long)
                text = asr.recognize(enhanced.unsqueeze(0), lengths)[0].text
                counts = kaldialign.edit_distance(reference, normalize(text.translate(apostrophes)).split())
                edits = counts["total"]
                context.record_result(sample.sample_id, {"dataset_version": version, "split": self.split},
                                      {"hypothesis": text, "errors": edits, "words": len(reference)})
                inputs.append(dict(kind="result", result_id=sample.sample_id, run_id=context.run_id,
                                   evaluation_id=context.evaluation_id))
                errors += edits
                words += len(reference)
        finally:
            context.log("wer_processed", utterances=len(inputs))
        complete = bool(target_ids) and len(inputs) == len(target_ids)
        wer = errors / words if words else None
        context.publish_aggregate("wer", wer, conditions, not complete, inputs)
        return {**conditions, "complete": complete, "wer": wer, "errors": errors,
                "utterances": len(inputs), "reference_words": words, "aggregate_ids": ["wer"]}
