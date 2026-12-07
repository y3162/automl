"""Read the training and validation uses associated with a saved state."""

import json

from .support import training


def test_checkpoint_extent_keeps_mixed_use_purposes_and_its_inclusive_end(workspace):
    (workspace.project / "src/usage_example.py").write_text(
        """import json

from automl import runtime
from fixture_components import Component


class Trainer(Component):
    def run(self, components):
        samples = {"alpha": 2, "beta": 5}
        version = runtime.register_version("data", {
            "version_id": "scalars",
            "kind": "recipe",
            "recipe": {"rule": "literal scalars", "values": samples},
            "criteria": {"compare": "exact"},
            "version_inputs": [],
            "samples": [
                {"sample_id": "alpha", "split": "train", "sample_inputs": []},
                {"sample_id": "beta", "split": "validation", "sample_inputs": []},
            ],
        })
        weight = samples["alpha"]
        runtime.record_usage(0, 1, version, "alpha", {"purpose": "update"})
        validation_error = abs(weight - samples["beta"])
        runtime.record_usage(0, 2, version, "beta", {"purpose": "validation", "error": validation_error})
        state = json.dumps({"weight": weight}).encode()
        runtime.record_checkpoint(1, {"updates": 1}, state, [{"process": 0, "end_position": 2}])
        runtime.record_usage(0, 3, version, "alpha", {"purpose": "inspection"})
""",
        encoding="utf-8",
    )
    components = training()
    components[0]["class_name"] = "usage_example.Trainer"
    run_id = workspace.start(components=components)
    workspace.wait(run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    checkpoint = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    assert json.loads(checkpoint.blobs[checkpoint.payload["state_digest"]]) == {"weight": 2}
    extent, = checkpoint.payload["checkpoint_extents"]
    scope = {
        "record": "usages", "run_id": checkpoint.payload["run_id"],
        "process": extent["process"], "through": extent["end_position"], "limit": 10,
    }
    saved = workspace.reader.read(**scope).payload["usages"]
    assert [(r["position"], r["sample_id"], r["conditions"]) for r in saved] == [
        (1, "alpha", {"purpose": "update"}),
        (2, "beta", {"purpose": "validation", "error": 3}),
    ]
    latest = workspace.reader.read(record="usage", run_id=run_id, process=0, position=3).payload
    assert latest["conditions"] == {"purpose": "inspection"}

    workspace.store.delete_checkpoint_state(checkpoint_id=checkpoint_id, request_id="delete")
    after = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    assert after.payload["state_digest"] is None
    assert after.payload["checkpoint_extents"] == [extent]
    assert workspace.reader.read(**scope).payload["usages"] == saved
