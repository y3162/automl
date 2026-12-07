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
