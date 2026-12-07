from hashlib import sha256
from textwrap import dedent

import pytest

from .support import component, inputs, rejected


def test_aggregate_references_two_prior_evaluations_and_names_the_output_source(workspace):
    training = workspace.start()
    workspace.wait(training)
    checkpoint = workspace.checkpoint(training)

    def evaluation_for(run):
        row, = workspace.reader.read(record="evaluations", run_id=run).payload["evaluations"]
        return row["evaluation_id"]

    sources = []
    for score in (1, 20):
        run = workspace.start(
            plan="evaluate",
            evaluation_input=inputs("checkpoint", input_checkpoint_id=checkpoint),
            components=[component("measure", "evaluator", "ReuseEvaluator", score=score)],
        )
        workspace.wait(run)
        sources.append(evaluation_for(run))

    first_output = workspace.reader.read(record="evaluation_blob", evaluation_id=sources[0], name="original")
    second_output = workspace.reader.read(record="evaluation_blob", evaluation_id=sources[1], name="alternate")
    assert first_output.payload["digest"] == second_output.payload["digest"]
    workspace.store.delete_checkpoint_state(checkpoint_id=checkpoint, request_id="release-source-state")

    args = {
        "request_id": "reuse",
        "plan": "evaluate",
        "external_corpora": [],
        "components": [component("reuse", "evaluator", "ReuseEvaluator", sources=sources)],
    }
    selected = inputs(
        "evaluation_blob", input_blob_evaluation_id=sources[1], input_blob_name="alternate",
    )
    with rejected("not_found"):
        workspace.start(evaluation_input={**selected, "input_blob_name": "absent"}, **args)
    run = workspace.start(evaluation_input=selected, **args)
    workspace.wait(run)

    history = workspace.reader.read(record="run", run_id=run).payload
    assert history["accepted_evaluation_input"] == selected
    reused = workspace.reader.read(record="evaluation", evaluation_id=evaluation_for(run)).payload
    assert reused["input_kind"] == "evaluation_blob"
    assert reused["input_blob_evaluation_id"] == sources[1]
    assert reused["input_blob_name"] == "alternate"
    assert reused["measurements"] == []
    aggregate, = reused["aggregates"]
    assert aggregate["value"] == {"score": 21, "output": "named output"}
    references = aggregate["aggregate_inputs"]
    assert [ref["measurement_evaluation_id"] for ref in references] == sources
    assert [ref["sample_id"] for ref in references] == ["beta", "beta"]
    values = [
        workspace.reader.read(
            record="measurement", evaluation_id=ref["measurement_evaluation_id"],
            version_id=ref["version_id"], sample_id=ref["sample_id"],
        ).payload["value"]
        for ref in references
    ]
    assert values == [1, 20]
    assert len(workspace.reader.read(record="versions").payload["versions"]) == 1


@pytest.mark.parametrize("damage", [None, "missing", "corrupt"])
def test_named_output_retry_validates_retained_bytes(workspace, damage):
    source = workspace.project / "src/fixture_components.py"
    with source.open("a", encoding="utf-8") as file:
        file.write(dedent("""

            class RepeatOutput(Evaluator):
                def evaluate(self, components):
                    evaluation = runtime.record_evaluation(1)
                    if self.settings["label"] == "z_retry":
                        rendezvous("before-output-retry")
                    try:
                        runtime.record_evaluation_blob(evaluation, "shared", b"permanent output")
                    except Error as error:
                        runtime.record_log("output-retry-error", error.code.encode("ascii"))
                        raise
            """))

    origin = workspace.start()
    workspace.wait(origin)
    run_id = workspace.start(
        plan="evaluate",
        evaluation_input=inputs("checkpoint", input_checkpoint_id=workspace.checkpoint(origin)),
        components=[
            component("a_publish", "evaluator", "RepeatOutput"),
            component("z_retry", "evaluator", "RepeatOutput"),
        ],
    )
    workspace.entered("before-output-retry", run_id=run_id)
    evaluation, = workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    evaluation_id = evaluation["evaluation_id"]
    lookup = {"record": "evaluation_blob", "evaluation_id": evaluation_id, "name": "shared"}
    saved = workspace.reader.read(**lookup)
    digest = sha256(b"permanent output").hexdigest()
    assert saved.blobs == {digest: b"permanent output"}
    blob_path = workspace.directory / "blobs" / digest
    if damage == "missing":
        blob_path.unlink()
    elif damage == "corrupt":
        blob_path.write_bytes(b"wrong output")

    workspace.release("before-output-retry")
    workspace.wait(run_id, state="failed" if damage else "succeeded")
    first, retry = workspace.reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"]
    assert first["outcome"] == "returned"
    assert first["evaluation_call_id"] == saved.payload["evaluation_call_id"]
    recorded, = workspace.reader.read(record="evaluation", evaluation_id=evaluation_id).payload["evaluation_blobs"]
    assert recorded == saved.payload
    if damage:
        assert retry["outcome"] == "raised"
        assert workspace.log(run_id, "output-retry-error") == b"invalid_store"
        with rejected("invalid_store"):
            workspace.reader.read(**lookup)
        if damage == "missing":
            assert not blob_path.exists()
        else:
            assert blob_path.read_bytes() == b"wrong output"
    else:
        assert retry["outcome"] == "returned"
        assert workspace.reader.read(**lookup) == saved
