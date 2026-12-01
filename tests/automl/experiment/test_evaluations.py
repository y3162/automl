from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import pytest

from automl.experiment.errors import ExperimentError
from automl.experiment.evaluations import EvaluationHistory
from automl.experiment.store import Store


@pytest.fixture
def journal():
    mock = Path(__file__).resolve().parents[3] / "data/mock/store"
    mock.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=mock, prefix="evaluations-") as root:
        store = Store(Path(root) / "history")
        with store.transaction(write=True) as db:
            run = store.create_run(db, store.create_branch(db), {"plan": ["evaluate"]})
        yield EvaluationHistory(store), run, Path(root)


def test_concurrent_retry_and_evaluation_close(journal):
    history, run, root = journal

    def acquire(db, eid):
        history.store.event(db, run, "lease_acquired", {"evaluation_id": eid})

    def begin(_):
        return history.begin_evaluation(run, {"step": 12}, {"version": 1},
                                        request_id="val-12", on_create=acquire)

    with ThreadPoolExecutor(max_workers=4) as pool:
        starts = list(pool.map(begin, range(4)))
    eid = starts[0][0]
    assert {start[0] for start in starts} == {eid}
    assert sum(created for _, created in starts) == 1
    with history.store.transaction() as db:
        assert db.execute("SELECT count(*) FROM events WHERE kind='lease_acquired'").fetchone()[0] == 1
    with pytest.raises(ExperimentError) as conflict:
        history.begin_evaluation(run, {"step": 13}, {"version": 1}, request_id="val-12")
    assert conflict.value.details["fields"] == ["target"]

    result = history.record_result(run, eid, "r1", {"sample_id": "s"}, 0.8)
    with pytest.raises(ExperimentError) as early:
        history.finish_evaluation(run, eid, "succeeded", complete=True, aggregate_ids=["mean"])
    assert early.value.details["missing_aggregate_ids"] == ["mean"]
    assert history.get_evaluation(run, eid)["complete"] is None

    ref = {"kind": "result", "run_id": run, "evaluation_id": eid, "result_id": "r1"}
    with pytest.raises(ExperimentError):
        history.publish_aggregate(run, eid, "mean", 0.8, {}, False, [ref, {**ref, "result_id": "r2"}])
    assert not history.list_aggregates(run, eid, limit=10)["aggregates"]
    aggregate = history.publish_aggregate(run, eid, "mean", 0.8, {}, False, [ref])
    end = history.finish_evaluation(run, eid, "succeeded", complete=True, aggregate_ids=["mean"])
    assert history.finish_evaluation(run, eid, "succeeded", complete=True, aggregate_ids=["mean"]) == end
    assert history.publish_aggregate(run, eid, "mean", 0.8, {}, False, [ref]) == aggregate
    assert history.record_result(run, eid, "r1", {"sample_id": "s"}, 0.8) == result
    assert history.get_evaluation(run, eid)["result_count"] == 1
    with pytest.raises(ExperimentError, match="closed"):
        history.record_result(run, eid, "r2", {}, 0.9)
    for field, target, value in (("target", {"sample_id": "other"}, 0.8),
                                 ("value", {"sample_id": "s"}, 0.9)):
        with pytest.raises(ExperimentError, match="Conflicting") as conflicting:
            history.record_result(run, eid, "r1", target, value)
        assert conflicting.value.code == "invalid_request"
        assert conflicting.value.details == {"fields": [field], "evaluation_id": eid, "result_id": "r1"}
        reopened = EvaluationHistory(Store(root / "history", read_only=True))
        assert reopened.get_evaluation(run, eid)["result_count"] == 1
        assert reopened.get_result(run, eid, "r1") == result
    with pytest.raises(ExperimentError, match="Conflicting"):
        history.publish_aggregate(run, eid, "mean", 0.8, {}, False, [{**ref, "weight": 0.5}])
    with pytest.raises(ExperimentError, match="Conflicting"):
        history.finish_evaluation(run, eid, "interrupted", reason="stop")


def test_history_summary_projects_latest_start_without_detailed_provenance(journal, monkeypatch):
    from automl.experiment import evaluations

    history, run, _ = journal
    first, _ = history.begin_evaluation(run, {"progress": {"step": 1}}, {"component": "validation"})
    latest, _ = history.begin_evaluation(run, {"progress": None, "checkpoint_id": "C2"},
                                         {"component": "validation", "split": "review", "selection": "requested"})
    history.prepare_input(run, latest, {"progress": {"step": 2}, "metric": "score"})
    history.log_evaluation(run, latest, "evaluation_targets", sample_ids=[f"sample-{i}" for i in range(4096)])
    running, _ = history.begin_evaluation(run, {"component": "evaluator"}, {})
    history.publish_aggregate(run, latest, "partial", 0.2, {"notes": "large detail"}, True, [])
    history.finish_evaluation(run, latest, "failed", complete=False, reason="missing measurement",
                              result={"selection": "reported"})
    # Completion order intentionally differs from start order.
    history.finish_evaluation(run, first, "succeeded", complete=True)

    def no_detail(*args, **kwargs):
        raise AssertionError("summary called the detailed provenance decoder")

    monkeypatch.setattr(evaluations, "_describe", no_detail)
    summary = history.store.history(run, summary=True)["runs"][0]["evaluations"]
    assert summary == [
        {"component": "validation", "evaluation_id": latest, "state": "failed", "complete": False,
         "checkpoint_id": "C2", "progress": {"step": 2}, "split": "review", "metric": "score",
         "selection": "reported", "aggregates": [{"aggregate_id": "partial", "value": 0.2, "provisional": True}]},
        {"component": "evaluator", "evaluation_id": running, "state": "running", "complete": None,
         "checkpoint_id": None, "progress": None, "split": None, "aggregates": []},
    ]


def test_pages_keep_scope_state_and_boundary_after_copy(journal):
    history, run, root = journal
    first, _ = history.begin_evaluation(run, "C1", {})
    second, _ = history.begin_evaluation(run, "C2", {})
    for sample in ("x", "y", "z"):
        history.record_result(run, first, sample, sample, 0)
    cursor = history.read_results(run, first, limit=1)["next_cursor"]
    eval_cursor = history.list_evaluations(run, limit=1)["next_cursor"]
    history.record_result(run, first, "later", "more", 1)
    history.finish_evaluation(run, first, "succeeded", complete=True)
    history.finish_evaluation(run, second, "failed", complete=False, reason="no predictions")
    history.begin_evaluation(run, "C3", {})

    copytree(root / "history", root / "moved")
    (root / "history").rename(root / "offline")
    restored = EvaluationHistory(Store(root / "moved", read_only=True))
    page = restored.read_results(run, first, cursor=cursor, limit=5)
    assert [item["result_id"] for item in page["results"]] == ["y", "z"]
    assert page["evaluation_state"] == "running" and page["next_cursor"] is None
    assert page == restored.read_results(run, first, cursor=cursor, limit=5)
    appended = restored.read_results(run, first, after="z", limit=5)
    assert [item["result_id"] for item in appended["results"]] == ["later"]
    assert appended["evaluation_state"] == "succeeded"
    evals = restored.list_evaluations(run, limit=5, cursor=eval_cursor)
    assert [(e["evaluation_id"], e["state"]) for e in evals["evaluations"]] == [(second, "running")]
    with pytest.raises(ExperimentError):
        restored.read_results(run, second, cursor=cursor, limit=2)
    with pytest.raises(ExperimentError):
        restored.read_results(run, first, cursor=cursor, after="y", limit=2)
    with pytest.raises(ExperimentError) as invalid:
        restored.read_results(run, first, cursor=cursor, limit=True)
    assert invalid.value.code == "invalid_request"


def test_evaluation_versions_include_only_opens_visible_at_the_cursor(journal):
    history, run, _ = journal
    conditions = {"versions": {"reference": "pinned"}}
    first, _ = history.begin_evaluation(run, "C1", conditions)
    second, _ = history.begin_evaluation(run, "C2", conditions, request_id="score")
    history.log_evaluation(run, first, "dataset_opened", component="first_only", version="v1")
    cursor = history.list_evaluations(run, limit=1)["next_cursor"]
    history.log_evaluation(run, second, "dataset_opened", component="dataset", version="v2")
    history.finish_evaluation(run, second, "succeeded", complete=True)

    frozen, = history.list_evaluations(run, limit=1, cursor=cursor)["evaluations"]
    assert frozen["conditions"] == conditions
    assert history.get_evaluation(run, second)["conditions"]["versions"] == {
        "reference": "pinned", "dataset": "v2",
    }
    assert history.begin_evaluation(run, "C2", conditions, request_id="score") == (second, False)


def test_cross_run_sources_and_direct_uses(journal):
    history, original_run, _ = journal
    old, _ = history.begin_evaluation(original_run, "C1", {})
    history.record_result(original_run, old, "previous", {"version": "v1", "sample": 2}, 3)
    base = {"kind": "result", "run_id": original_run, "evaluation_id": old, "result_id": "previous"}
    history.publish_aggregate(original_run, old, "old-metric", 3, {}, False, [base])
    with history.store.transaction(write=True) as db:
        new_run = history.store.create_run(db, history.store.create_branch(db), {"plan": ["evaluate"]})
    new, _ = history.begin_evaluation(
        new_run, "C1", {"version": "v2"}, relation="correction",
        source_evaluations=[(original_run, old)], reason="updated labels",
    )
    input_aggregate = {"kind": "aggregate", "run_id": original_run, "evaluation_id": old,
                       "aggregate_id": "old-metric"}
    weighted = [{**input_aggregate, "role": role} for role in ("baseline", "reference")]
    history.publish_aggregate(new_run, new, "compared", 3, {"unit": "score"}, False, weighted)
    decision = history.record_decision(new_run, new, "continue", aggregate_id="compared", request_id="d")
    assert decision == history.record_decision(new_run, new, "continue", aggregate_id="compared",
                                               request_id="d")
    assert history.get_evaluation(new_run, new)["result_count"] == 0
    assert history.get_evaluation(new_run, new)["source_evaluations"][0]["reason"] == "updated labels"
    derived = history.list_derived_evaluations(original_run, old, relation="correction", limit=5)
    assert [(e["run_id"], e["evaluation_id"]) for e in derived["evaluations"]] == [(new_run, new)]
    inputs = history.read_aggregate_inputs(new_run, new, "compared", limit=5)
    assert inputs["inputs"] == weighted
    uses = history.list_uses(original_run, old, aggregate_id="old-metric", limit=5)
    assert uses["uses"] == [{"kind": "aggregate", "run_id": new_run, "evaluation_id": new,
                             "aggregate_id": "compared"}]
    uses = history.list_uses(new_run, new, aggregate_id="compared", limit=5)
    assert uses["uses"] == [{"kind": "decision", "run_id": new_run, "evaluation_id": new,
                             "decision_id": decision}]


def test_decision_evidence_reverse_paths_conflicts_and_correction(journal):
    history, run, _ = journal
    first, _ = history.begin_evaluation(run, {"data": "v1"}, {})
    history.publish_aggregate(run, first, "baseline", 4, {}, False, [])
    with history.store.transaction(write=True) as db:
        other = history.store.create_run(db, history.store.create_branch(db), {"plan": ["evaluate"]})
        notes = history.store.create_run(db, history.store.create_branch(db), {"plan": ["evaluate"]})
    second, _ = history.begin_evaluation(other, {"data": "v2"}, {})
    history.publish_aggregate(other, second, "candidate", 5, {}, False, [])
    evidence = [
        {"role": "comparison", "run_id": other, "evaluation_id": second, "aggregate_id": "candidate"},
        {"role": "test conditions", "run_id": notes},
    ]
    kwargs = {"aggregate_id": "baseline", "evidence": evidence, "request_id": "decision"}
    decision = history.record_decision(run, first, "Continue", **kwargs)
    assert history.record_decision(run, first, "Continue", **kwargs) == decision
    for replacement in (list(reversed(evidence)), [{**evidence[0], "role": "control"}, evidence[1]]):
        with pytest.raises(ExperimentError) as error:
            history.record_decision(run, first, "Continue", **{**kwargs, "evidence": replacement})
        assert error.value.code == "invalid_request"
    with pytest.raises(ExperimentError):
        history.record_decision(run, first, "Rejected", evidence=[{**evidence[0], "aggregate_id": "absent"}])
    for reference, fields in [((run, first), {"aggregate_id": "baseline"}),
                              ((other, second), {"aggregate_id": "candidate"}),
                              ((other, second), {}), ((notes,), {})]:
        found, = history.list_decisions(*reference, **fields, limit=10)["decisions"]
        assert found["decision_id"] == decision and found["evidence"] == evidence
    uses = history.list_uses(other, second, aggregate_id="candidate", limit=10)["uses"]
    assert uses == [{"kind": "decision", "run_id": run, "evaluation_id": first, "decision_id": decision}]
    corrected = history.record_decision(other, None, "Stop", evidence=evidence, corrects=decision)
    old, new = history.list_decisions(notes, limit=10)["decisions"]
    assert old["decision_id"] == decision and old["decision"] == "Continue"
    assert (new["decision_id"], new["decision"], new["corrects"]) == (corrected, "Stop", decision)
    assert not history.store.verify()["issues"]


@pytest.mark.parametrize("terminal", ["succeeded", "interrupted", "failed"])
def test_closed_provenance_allows_only_replays_and_diagnostics(journal, terminal):
    history, run, _ = journal
    fixed = {"reference": "v1"}
    eid, _ = history.begin_evaluation(run, {}, {"versions": fixed})
    for component, version in (("reference", "v1"), ("features", "v2")):
        history.log_evaluation(run, eid, "dataset_opened", component=component, version=version)
    split = {"request_id": "split-features", "component": "features", "version": "v2", "split": "held-out"}
    receipt = history.log_evaluation(run, eid, "dataset_split", **split)
    history.record_result(run, eid, "s1", {"version": "v2", "sample_id": "s1"}, 0)
    history.finish_evaluation(run, eid, terminal, complete=terminal == "succeeded")
    frozen = history.get_evaluation(run, eid)
    assert frozen["fixed_versions"] == fixed
    assert frozen["opened_versions"] == {"reference": "v1", "features": "v2"}
    assert frozen["dataset_events"][-1]["split"] == "held-out"
    assert frozen["result_count"] == 1
    assert history.log_evaluation(run, eid, "dataset_split", **split) == receipt
    with pytest.raises(ExperimentError):
        history.log_evaluation(run, eid, "dataset_split", **{**split, "split": "other"})
    with pytest.raises(ExperimentError, match="already closed"):
        history.log_evaluation(run, eid, "dataset_opened", component="reference", version="late")
    with pytest.raises(ExperimentError, match="already closed"):
        history.log_evaluation(run, eid, "evaluation_targets", sample_ids=["late"])
    history.log_evaluation(run, eid, "diagnostic", version="late")
    assert history.record_decision(run, eid, "repeat separately")
    assert history.get_evaluation(run, eid) == frozen
