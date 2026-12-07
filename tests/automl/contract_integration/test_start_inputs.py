"""Accepted evaluation inputs survive failed component construction."""

import pytest

from automl.experiment import Store

from .support import component, evaluator, inputs


@pytest.mark.parametrize("kind", ["checkpoint", "prediction"])
def test_read_run_keeps_accepted_input_before_evaluation_begins(workspace, kind):
    components = [evaluator("fails_to_construct", crash_in_constructor=True)]
    if kind == "checkpoint":
        origin = workspace.start()
        workspace.wait(origin)
        expected = inputs(kind, input_checkpoint_id=workspace.checkpoint(origin))
        fields = {"evaluation_input": expected}
    else:
        expected = inputs(kind, input_version_id="accepted-predictions")
        components.append(component("data", "data"))
        fields = {"prediction": {
            "component_name": "data", "version_id": "accepted-predictions",
            "sample_id": "only", "split": "test", "content": b"prediction bytes",
        }}

    run_id = workspace.start(request_id="accepted", plan="evaluate", components=components, **fields)
    workspace.wait(run_id, state="failed")
    reader = Store(workspace.directory, read_only=True)
    saved = reader.read(record="run", run_id=run_id).payload
    assert saved["start_request_id"] == "accepted"
    assert saved["accepted_evaluation_input"] == expected
    assert saved["external_corpora"] == [{"corpus_id": "control", "path": "data/control"}]
    stage, = saved["stages"]
    assert stage["kind"] == "evaluate" and stage["state"] == "skipped"
    assert all(stage[field] is None for field in expected)
    assert reader.read(record="evaluations", run_id=run_id).payload["evaluations"] == []
