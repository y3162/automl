"""CPU acceptance cases for continued, corrected and compared measurements."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Experiment


@pytest.fixture
def experiment():
    mock = Path(__file__).resolve().parents[3] / "data/mock/store"
    mock.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=mock, prefix="evaluation-acceptance-") as directory:
        yield Experiment(Path(directory) / "store")


def _begin_evaluation(experiment, version, *, relation=None, sources=(), reason=None):
    """Create an active run for synthetic observations in the real history store."""
    branch = experiment.branch()
    with experiment.store.transaction(write=True) as db:
        run = experiment.store.create_run(db, branch, {"plan": ["evaluate"]})
    evaluation, created = experiment.begin_evaluation(
        run, {"split": "held-out"}, {"versions": {"dataset": version}},
        relation=relation, source_evaluations=sources, reason=reason,
    )
    assert created
    return run, evaluation


def _sample_id(index):
    return f"sample-{index:03d}"


def _measure(experiment, evaluation, version, index, value):
    result_id = _sample_id(index)
    experiment.record_result(*evaluation, result_id, {
        "dataset_version": version, "sample_id": result_id, "split": "held-out",
    }, value)


def _pages(query, key, *args, **kwargs):
    cursor = None
    while True:
        page = query(*args, **kwargs, limit=17, cursor=cursor)
        yield from page[key]
        cursor = page["next_cursor"]
        if cursor is None:
            break


def _result_key(row):
    return row["run_id"], row["evaluation_id"], row["result_id"]


def _measurement_refs(experiment, evaluation):
    return [
        {"kind": "result", "run_id": row["run_id"], "evaluation_id": row["evaluation_id"],
         "result_id": row["result_id"]}
        for row in _pages(experiment.read_results, "results", *evaluation)
    ]


def _publish_total(experiment, evaluation, version, refs):
    total = sum(experiment.get_result(*_result_key(ref))["value"] for ref in refs)
    experiment.publish_aggregate(*evaluation, "total", total, {"dataset_version": version}, False, refs)
    experiment.finish_evaluation(*evaluation, "succeeded", complete=True, aggregate_ids=["total"])


def _compare_confirmed_pairs(experiment, evaluation, before, after, confirmed):
    # The comparison task receives a confirmed map from outside the history API.
    # Sample IDs identify targets only within each source version.
    def measurements(source):
        result = {}
        for ref in _pages(experiment.read_aggregate_inputs, "inputs", *source, "total"):
            row = experiment.get_result(*_result_key(ref))
            result[row["target"]["sample_id"]] = (ref, row["value"])
        return result

    old, new = measurements(before), measurements(after)
    refs = []
    delta = 0
    for pair, (old_id, new_id) in enumerate(confirmed, 1):
        old_ref, old_value = old[old_id]
        new_ref, new_value = new[new_id]
        refs.extend([dict(old_ref, pair=pair, role="before"), dict(new_ref, pair=pair, role="after")])
        delta += abs(old_value - new_value)
    conditions = {
        "correspondence": "confirmed crosswalk",
        "before_unknown": sorted(old.keys() - {a for a, _ in confirmed}),
        "after_unknown": sorted(new.keys() - {b for _, b in confirmed}),
    }
    experiment.publish_aggregate(*evaluation, "absolute_delta", delta, conditions, False, refs)
    experiment.finish_evaluation(*evaluation, "succeeded", complete=True, aggregate_ids=["absolute_delta"])


def _assert_measurement(row, key, version, value):
    assert _result_key(row) == key
    assert row["target"] == {"dataset_version": version, "sample_id": key[2], "split": "held-out"}
    assert row["value"] == value


def _uses(experiment, evaluation, **identifier):
    return [(row["kind"], row["run_id"], row["evaluation_id"], row[row["kind"] + "_id"])
            for row in _pages(experiment.list_uses, "uses", *evaluation, **identifier)]


def test_continued_and_corrected_measurements_with_confirmed_cross_version_pairs(experiment):
    old_version, new_version = "version-before", "version-after"
    initial = _begin_evaluation(experiment, old_version)
    for i in range(1, 61):
        _measure(experiment, initial, old_version, i, i)
    experiment.finish_evaluation(*initial, "interrupted", reason="paused after 60 measurements")

    continued = _begin_evaluation(experiment, old_version, relation="continuation", sources=[initial])
    _measure(experiment, continued, old_version, 60, 160)
    for i in range(61, 101):
        _measure(experiment, continued, old_version, i, i)
    # Keep the original measurement of sample 60 even though it was remeasured.
    old_inputs = _measurement_refs(experiment, initial) + _measurement_refs(experiment, continued)[1:]
    _publish_total(experiment, continued, old_version, old_inputs)

    followup_branch = experiment.branch(origin_run=continued[0])
    with experiment.store.transaction(write=True) as db:
        followup_run = experiment.store.create_run(db, followup_branch, {"plan": ["evaluate"]})
    decision_text = {"action": "continue from the accepted measurements"}
    decision = experiment.record_decision(*continued, decision_text, aggregate_id="total", followup_run=followup_run)

    reason = "The reference label for sample-001 was corrected"
    corrected = _begin_evaluation(experiment, old_version, relation="correction", sources=[continued], reason=reason)
    _measure(experiment, corrected, old_version, 1, -1)
    previous = list(_pages(experiment.read_aggregate_inputs, "inputs", *continued, "total"))
    _publish_total(experiment, corrected, old_version, _measurement_refs(experiment, corrected) + previous[1:])

    newer = _begin_evaluation(experiment, new_version)
    for i in range(1, 91):
        _measure(experiment, newer, new_version, i, 2 * i)
    _publish_total(experiment, newer, new_version, _measurement_refs(experiment, newer))

    compared = _begin_evaluation(experiment, "comparison", relation="reaggregation", sources=[corrected, newer])
    reader = Experiment(experiment.root, read_only=True)
    registered = reader.get_evaluation(*compared)
    assert registered["state"] == "running"
    assert registered["source_evaluations"] == [
        {"run_id": run, "evaluation_id": evaluation, "relation": "reaggregation"}
        for run, evaluation in (corrected, newer)
    ]
    crosswalk = [(_sample_id(i), _sample_id(i + 1)) for i in range(1, 81)]
    _compare_confirmed_pairs(experiment, compared, corrected, newer, crosswalk)

    reader = Experiment(experiment.root, read_only=True)
    assert [reader.get_evaluation(*key)["result_count"] for key in (initial, continued, corrected, newer, compared)] == [
        60, 41, 1, 90, 0,
    ]
    assert reader.get_evaluation(*initial)["state"] == "interrupted"
    assert reader.get_evaluation(*compared)["state"] == "succeeded"
    for key, version in ((initial, old_version), (continued, old_version), (corrected, old_version), (newer, new_version)):
        assert reader.get_evaluation(*key)["fixed_versions"] == {"dataset": version}

    original_measurement = (*initial, "sample-060")
    repeat_measurement = (*continued, "sample-060")
    _assert_measurement(reader.get_result(*original_measurement), original_measurement, old_version, 60)
    _assert_measurement(reader.get_result(*repeat_measurement), repeat_measurement, old_version, 160)
    assert _uses(reader, continued, result_id="sample-060") == []

    expected_old = [(*initial, _sample_id(i)) for i in range(1, 61)]
    expected_old += [(*continued, _sample_id(i)) for i in range(61, 101)]
    expected_corrected = [(*corrected, "sample-001"), *expected_old[1:]]
    for evaluation, expected, total in ((continued, expected_old, 5050), (corrected, expected_corrected, 5048)):
        aggregate = reader.get_aggregate(*evaluation, "total")
        assert aggregate["value"] == total
        assert aggregate["conditions"] == {"dataset_version": old_version}
        inputs = list(_pages(reader.read_aggregate_inputs, "inputs", *evaluation, "total"))
        assert [_result_key(ref) for ref in inputs] == expected
        for i, ref in enumerate(inputs, 1):
            value = -1 if evaluation == corrected and i == 1 else i
            _assert_measurement(reader.get_result(*_result_key(ref)), expected[i - 1], old_version, value)
    assert reader.get_aggregate(*newer, "total")["value"] == 8190

    old_aggregate_uses = _uses(reader, continued, aggregate_id="total")
    assert old_aggregate_uses == [("decision", *continued, decision)]
    decision_event, = (event["payload"] for event in reader.history(continued[0])["events"]
                       if event["kind"] == "decision_recorded")
    assert decision_event["decision_id"] == decision
    assert decision_event["decision"] == decision_text
    assert decision_event["followup_run"] == followup_run
    branch, = reader.history(followup_run)["branches"]
    assert (branch["id"], branch["origin_run"]) == (followup_branch, continued[0])
    assert branch["origin_branch"] == reader.history(continued[0])["branches"][0]["id"]

    continuation, = _pages(reader.list_derived_evaluations, "evaluations", *initial, relation="continuation")
    assert (continuation["run_id"], continuation["evaluation_id"]) == continued
    correction, = _pages(reader.list_derived_evaluations, "evaluations", *continued, relation="correction")
    assert (correction["run_id"], correction["evaluation_id"]) == corrected
    assert correction["source_evaluations"] == [{
        "run_id": continued[0], "evaluation_id": continued[1], "relation": "correction", "reason": reason,
    }]
    for source in (corrected, newer):
        use, = _pages(reader.list_derived_evaluations, "evaluations", *source, relation="reaggregation")
        assert (use["run_id"], use["evaluation_id"]) == compared

    comparison = reader.get_aggregate(*compared, "absolute_delta")
    # For pair i the difference is i + 2. The correction adds another 2 to pair 1.
    assert comparison["value"] == 3402
    assert comparison["conditions"] == {
        "correspondence": "confirmed crosswalk",
        "before_unknown": [_sample_id(i) for i in range(81, 101)],
        "after_unknown": ["sample-001", *(_sample_id(i) for i in range(82, 91))],
    }
    refs = list(_pages(reader.read_aggregate_inputs, "inputs", *compared, "absolute_delta"))
    assert len(refs) == 160
    for i in range(1, 81):
        before, after = refs[2 * i - 2:2 * i]
        assert [ref["kind"] for ref in (before, after)] == ["result", "result"]
        assert [(ref["pair"], ref["role"]) for ref in (before, after)] == [(i, "before"), (i, "after")]
        _assert_measurement(reader.get_result(*_result_key(before)), expected_corrected[i - 1], old_version,
                            -1 if i == 1 else i)
        _assert_measurement(reader.get_result(*_result_key(after)), (*newer, _sample_id(i + 1)), new_version, 2 * (i + 1))

    assert _uses(reader, initial, result_id="sample-001") == [("aggregate", *continued, "total")]
    assert _uses(reader, initial, result_id="sample-060") == [
        ("aggregate", *continued, "total"), ("aggregate", *corrected, "total"),
        ("aggregate", *compared, "absolute_delta"),
    ]
    assert _uses(reader, corrected, result_id="sample-001") == [
        ("aggregate", *corrected, "total"), ("aggregate", *compared, "absolute_delta"),
    ]
    assert _uses(reader, newer, result_id="sample-001") == [("aggregate", *newer, "total")]
    assert _uses(reader, newer, result_id="sample-002") == [
        ("aggregate", *newer, "total"), ("aggregate", *compared, "absolute_delta"),
    ]
    assert _uses(reader, continued, result_id="sample-082") == [
        ("aggregate", *continued, "total"), ("aggregate", *corrected, "total"),
    ]
