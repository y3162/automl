import json
from unittest.mock import Mock

import pytest
import torch

from speech_numeric_assertions import assert_finite_close

from automl import runtime
from automl.dataset import Sample
from automl.experiment.runtime import Interrupted
from methods.asr_guided_se.v1.evaluation import WordErrorRate
from methods.asr_guided_se.v1.model import SpeechEnhancementModel


def evaluation_inputs(ids, references):
    context = Mock(run_id="run", evaluation_id="eval")
    context.stop_requested.return_value = False
    pairs = Mock()
    pairs.sample_ids.return_value = ids
    context.open_dataset.return_value = "v1", pairs

    def load(uid):
        # Even a run interrupted on the first read has a durable selection.
        assert context.log.call_args_list[0].args == ("evaluation_targets",)
        assert uid in context.log.call_args_list[0].kwargs["sample_ids"]
        clean = noisy = torch.zeros(16)
        return Sample(uid, (clean, noisy), {"transcript": references[uid]})

    pairs.get_sample.side_effect = load
    return context, pairs


@pytest.mark.parametrize(("ids", "limit", "selected", "errors", "words"), [
    ([], None, [], 0, 0),
    (["b"], 2, ["b"], 0, 1),
    (["b", "a"], 1, ["b"], 0, 1),
    (["b", "a"], None, ["b", "a"], 3, 5),
])
def test_wer_pins_ordered_targets_and_aggregates_words(ids, limit, selected, errors, words, fixed_speech_model):
    context, pairs = evaluation_inputs(ids, {"b": "cat", "a": "the black cat sleeps"})
    evaluator = WordErrorRate(split="holdout", limit=limit, device="cpu", test_material=True)
    result = evaluator.evaluate(None, context, fixed_speech_model)
    pairs.sample_ids.assert_called_once_with("holdout")
    conditions = dict(dataset_version="v1", split="holdout", test_material=True,
                      limit=limit, target_count=len(selected), inference_mode="enhance")
    assert context.log.call_args_list[0].kwargs == {**conditions, "sample_ids": selected}
    assert [call.args[0] for call in pairs.get_sample.call_args_list] == selected
    assert [call.args[0] for call in context.record_result.call_args_list] == selected
    wer = errors / words if words else None
    assert result == {**conditions, "utterances": len(selected), "complete": bool(selected),
                      "reference_words": words, "errors": errors, "wer": wer, "aggregate_ids": ["wer"]}
    aggregate, value, metadata, provisional, inputs = context.publish_aggregate.call_args.args
    assert (aggregate, value, metadata, provisional) == ("wer", wer, conditions, not selected)
    assert [item["result_id"] for item in inputs] == selected
    assert fixed_speech_model.generator.training


@pytest.mark.parametrize("failure", ["missing", "empty-reference", "interrupt"])
def test_partial_wer_cannot_complete(failure, fixed_speech_model):
    references = {"first": "cat"}
    if failure == "empty-reference":
        references["second"] = "(noise)"
    context, _ = evaluation_inputs(["first", "second"], references)
    if failure == "interrupt":
        context.stop_requested.side_effect = [False, True]
    exception = {"interrupt": Interrupted, "empty-reference": ValueError, "missing": KeyError}[failure]
    with pytest.raises(exception, match="stopped" if failure == "interrupt" else "second"):
        WordErrorRate(device="cpu").evaluate(None, context, fixed_speech_model)
    assert context.log.call_args_list[0].kwargs["sample_ids"] == ["first", "second"]
    assert context.log.call_args.args == ("wer_processed",)
    assert context.log.call_args.kwargs == {"utterances": 1}
    assert context.record_result.call_count == 1
    context.publish_aggregate.assert_not_called()
    assert fixed_speech_model.generator.training


@pytest.mark.parametrize("interrupted", [False, True])
def test_store_wer_confirms_each_measurement_before_later_failure(interrupted, fixed_speech_model, monkeypatch):
    wave = torch.zeros(16)
    pairs = Mock()
    pairs.sample_ids.return_value = ["first", "second"]
    pairs.get_sample.side_effect = [
        Sample("first", (wave, wave), {"transcript": "cat"}),
        FileNotFoundError("second"),
    ]
    components = {"dataset": Mock(open_for_run=Mock(return_value=("v1", pairs)))}
    stop = Mock(side_effect=[False, interrupted])
    log, record, aggregate = Mock(), Mock(), Mock()
    monkeypatch.setattr(runtime, "stop_requested", stop)
    monkeypatch.setattr(runtime, "record_log", log)
    monkeypatch.setattr(runtime, "record_measurement", record)
    monkeypatch.setattr(runtime, "record_aggregate", aggregate)
    evaluator = WordErrorRate({"device": "cpu"})
    with pytest.raises(runtime.Interrupted if interrupted else FileNotFoundError):
        evaluator.measure(components, fixed_speech_model, 9)
    first, last = log.call_args_list
    assert first.args[0] == "evaluation_targets-9"
    assert json.loads(first.args[1])["sample_ids"] == ["first", "second"]
    assert last.args[0] == "wer_processed-9"
    assert json.loads(last.args[1]) == {"utterances": 1}
    record.assert_called_once_with(9, "v1", "first", {
        "hypothesis": "cat", "errors": 0, "words": 1, "split": "test", "inference_mode": "enhance",
    })
    aggregate.assert_not_called()


@pytest.mark.parametrize("limit", [False, True, 0, -1, 1.5, "2"])
def test_wer_limit_rejected_during_resolution_and_direct_construction(limit, tmp_path):
    with pytest.raises(ValueError, match="limit"):
        WordErrorRate.resolve_settings({"limit": limit}, tmp_path)
    with pytest.raises(ValueError, match="limit"):
        WordErrorRate(limit=limit)


def test_wer_recognizes_actual_public_inference_for_silent_input(monkeypatch):
    model = SpeechEnhancementModel(architecture={"hid_feature": 4, "num_tfmamba": 0, "mrd_channels": 3,
                                                 "cqt_channels": 4, "cqt_hops": [128], "cqt_octaves": [2],
                                                 "cqt_bins_per_octave": [12]})
    context, pairs = evaluation_inputs(["silence"], {"silence": "cat"})
    noisy = torch.zeros(2048)
    # The clean data cannot be used to build the recognizer's input or its length.
    pairs.get_sample.side_effect = lambda uid: Sample(uid, (torch.ones(9), noisy), {"transcript": "cat"})
    recognize = Mock(return_value=[Mock(text="cat")])
    monkeypatch.setattr(model.generator, "recognizer", lambda: Mock(recognize=recognize))

    result = WordErrorRate(device="cpu").evaluate(None, context, model)

    recognize.assert_called_once()
    waveform, lengths = recognize.call_args.args
    assert_finite_close(waveform, torch.zeros(1, 2048), atol=0, rtol=0)
    assert lengths.tolist() == [2048]
    assert result["complete"] and result["wer"] == 0.0 and result["inference_mode"] == "enhance"
    assert model.generator.training


@pytest.mark.parametrize("test_material", [True, False, None])
def test_speech_selection_records_split_and_test_provenance(speech_training, test_material):
    from automl.experiment.worker import _train

    context, components, _ = speech_training(test_material=test_material)
    result = _train(context, components)
    history = context.store.history(context.run_id)
    record, = history["usage"]["records"]
    assert (record["split"], record["dataset_version"], record["sample_ids"]) == ("adapt", "speech-fixture-v1", ["train-1"])
    checkpoint, = (a for a in history["artifacts"] if a["kind"] == "checkpoint")
    assert result["checkpoint"] == checkpoint["id"]
    metric = checkpoint["details"]["metric"]
    assert metric == dict(name="wer", direction="min", evaluation_id=context.last_evaluation, split="holdout",
                          dataset_version="speech-fixture-v1", selection_uses_test=test_material, independent=False,
                          inference_mode="enhance")
    measured = context.history.get_evaluation(context.run_id, metric["evaluation_id"])
    assert measured["state"] == "succeeded"
    assert measured["result"]["test_material"] is test_material
    assert measured["result"]["utterances"] == 1


@pytest.mark.parametrize("max_steps, validation_ids", [(1, ("eval-1",)), (None, ())])
def test_learning_without_wer_score_retains_checkpoint_and_skips_selection(speech_training, max_steps, validation_ids):
    from automl.experiment.worker import _evaluate_stage, _train

    context, components, _ = speech_training(train_ids=("first", "second"), evaluation_ids=validation_ids,
                                             plan=("train", "evaluate"), max_steps=max_steps)
    result = _train(context, components)
    assert result["usage_range"] == (1 if max_steps else 2)
    assert result["checkpoint"] is None
    _evaluate_stage(context, components, result, parallel=False)

    history = context.store.history(context.run_id)
    run, = history["runs"]
    assert run["stages"] == {"train": "succeeded", "evaluate": "skipped"}
    assert "completed wer score" in run["stage_reasons"]["evaluate"]
    saved, = [item for item in history["artifacts"] if item["kind"] == "checkpoint"]
    assert result["required_checkpoint"] == saved["id"]
    assert saved["checkpoint_state"] == "retained"
    assert saved["details"]["score"] is None and saved["details"]["metric"] is None
    assert all(record["committed"] for record in history["usage"]["records"])
    if validation_ids:
        assert context.last_evaluation is None
    else:
        unavailable, = [event["payload"] for event in history["events"] if event["kind"] == "validation_unavailable"]
        measurement = context.history.get_evaluation(context.run_id, unavailable["evaluation_id"])
        assert measurement["state"] == "failed"


def test_wer_selection_uses_scored_checkpoint_before_unscored_tail(speech_training):
    from automl.experiment.worker import _train

    context, components, _ = speech_training(train_ids=("first", "second"), epochs=2, max_steps=3)
    result = _train(context, components)
    history = context.store.history(context.run_id)
    scored, tail = [item for item in history["artifacts"] if item["kind"] == "checkpoint"]
    assert scored["details"]["progress"] == {"step": 2, "epoch": 1, "offset": 0}
    assert scored["details"]["score"] == 0.0
    assert tail["details"]["progress"] == {"step": 3, "epoch": 1, "offset": 1}
    assert tail["details"]["score"] is None
    assert result["checkpoint"] == scored["id"]
    assert result["required_checkpoint"] == tail["id"]
