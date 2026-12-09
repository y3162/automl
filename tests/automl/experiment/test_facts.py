from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Barrier
from uuid import uuid4

import pytest

from automl.experiment.database import Database
from automl.experiment.db_result import allocate_ids
from automl.experiment.facts import record_checkpoint, record_log, record_usage, register_version
from automl.experiment.manager import shutdown
from automl.experiment.records import read_payload, result_blobs
from automl.experiment.values import Error, digest_bytes, json_text
from automl.experiment.writer import _AcceptedLaunch, _dispatch
from automl.paths import store_work_directory


def _run(database, *, corpora=(), origin=None, checkpoint=None):
    with database.transaction(write=True, create=True) as db:
        digest = database.put_blob(db, b"test source")
        launch_id = uuid4().hex
        request_id = f"start-{launch_id}"
        arguments = {
            "external_corpora": [{"corpus_id": corpus, "path": f"data/{corpus}"} for corpus in corpora],
            "evaluation_input": None,
            "prediction": None,
        }
        db.execute(
            "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, 'start', ?, '{}')",
            (request_id, json_text(arguments)),
        )
        run = allocate_ids(db, "runs")
        db.execute(
            "INSERT INTO runs (id, launch_id, start_request_id, plan, state, accepted_at, source_digest, "
            "origin_run_id, link_kind, link_checkpoint_id) "
            "VALUES (?, ?, ?, 'train', 'running', '2026-12-03T00:00:00Z', ?, ?, ?, ?)",
            (run, launch_id, request_id, digest, origin, "continuation" if checkpoint else None, checkpoint),
        )
        db.executemany(
            "INSERT INTO components (run_id, name, role, class_name, settings) VALUES (?, ?, ?, ?, '{}')",
            [(run, "data", "data", "cases.Data"), (run, "trainer", "trainer", "cases.Trainer")],
        )
        db.execute(
            "UPDATE requests SET result = ? WHERE request_id = ?", (json_text({"run_id": run}), request_id),
        )
    return run


@pytest.fixture
def store_run():
    mock = Path(__file__).resolve().parents[3] / "data/mock/store"
    mock.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=mock, prefix="facts-") as root:
        database = Database(root)
        try:
            yield database, _run(database, corpora=("音源",))
        finally:
            shutdown(root)
            rmtree(store_work_directory(root), ignore_errors=True)


def _sample(sample_id="test", *, split="train", refs=(), **fields):
    return {"sample_id": sample_id, "split": split, "sample_inputs": list(refs), **fields}


def _recipe(version_id="recipe", *, inputs=(), samples=None, **fields):
    return {
        "version_id": version_id,
        "kind": "recipe",
        "version_inputs": list(inputs),
        "samples": [_sample()] if samples is None else samples,
        "recipe": {"rule": "increasing", "seed": 42, "count": 1},
        "criteria": {"threshold": 1.0, "ordering": ["train", "test"]},
        **fields,
    }


def _bytes(version_id="bytes", *, samples=None, **fields):
    return {
        "version_id": version_id,
        "kind": "bytes",
        "version_inputs": [],
        "samples": [_sample(content=b"\xe0\x00")] if samples is None else samples,
        **fields,
    }


def _register(database, run, version, component="data"):
    with database.transaction(write=True) as db:
        return register_version(database, db, run, component, version)


def _accepted_launch(database, run):
    with database.transaction() as db:
        launch_id = db.execute("SELECT launch_id FROM runs WHERE id=?", (run,)).fetchone()[0]
        return _AcceptedLaunch(run, launch_id, db.database_identity, db.project_id)


def _read(database, record, **keys):
    with database.transaction() as db:
        selectors = {"record": record, **keys}
        payload = read_payload(db, selectors)
        return payload, result_blobs(database, db, selectors, payload)


def test_inputless_recipe_round_trips_and_keeps_original_registrar(store_run):
    database, run = store_run
    version = _recipe(
        "合成", samples=[_sample("雪", split="検証"), _sample("α")], criteria=None,
        recipe={"rule": "増加", "seed": 4, "length": 2, "growth": 0.1},
    )
    assert _register(database, run, version) == "合成"
    saved, blobs = _read(database, "version", version_id="合成")
    assert not blobs
    assert saved["run_id"] == run
    assert saved["component_name"] == "data"
    assert saved["criteria"] is None
    assert saved["recipe"] == version["recipe"]
    assert saved["version_inputs"] == []
    assert saved["samples"] == [
        {**sample, "version_id": "合成", "digest": None}
        for sample in reversed(version["samples"])
    ]
    # The complete version from read is accepted after removing registration metadata.
    repeat = {key: value for key, value in saved.items() if key not in {"run_id", "component_name", "commit_order"}}
    repeat["samples"].reverse()
    assert _register(database, _run(database), repeat) == "合成"
    reread, _ = _read(database, "version", version_id="合成")
    assert reread["run_id"] == run and reread["commit_order"] == saved["commit_order"]


def test_byte_versions_share_digest_and_only_sample_reads_return_content(store_run):
    database, run = store_run
    raw = b"\xe0\x00"
    version = _bytes(samples=[_sample("B", content=raw), _sample("a", content=raw), _sample("x", content=b"")])
    assert _register(database, run, version) == "bytes"
    assert _register(database, run, deepcopy(version)) == "bytes"
    assert _register(database, run, _bytes("other")) == "other"
    saved, blobs = _read(database, "version", version_id="bytes")
    assert blobs == {}
    assert "recipe" not in saved and "criteria" not in saved
    assert saved["samples"][0]["digest"] == saved["samples"][1]["digest"] == digest_bytes(raw)
    for sample in ("B", "a", "x"):
        payload, blobs = _read(database, "sample", version_id="bytes", sample_id=sample)
        assert blobs == {payload["digest"]: raw if sample != "x" else b""}
    other, blobs = _read(database, "sample", version_id="other", sample_id="test")
    assert other["digest"] == digest_bytes(raw)
    assert blobs == {other["digest"]: raw}
    all_versions, blobs = _read(database, "versions")
    assert [version["version_id"] for version in all_versions["versions"]] == ["bytes", "other"]
    assert blobs == {}
    assert "samples" not in all_versions["versions"][0]


def test_concurrent_registration_commits_one_registrar_and_reuses_the_version_id(store_run):
    database, run = store_run
    other = _run(database)
    barrier = Barrier(2)

    def register(run_id):
        barrier.wait(timeout=5)
        return _register(database, run_id, _bytes())

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(register, (run, other))) == ["bytes", "bytes"]
    versions, _ = _read(database, "versions")
    assert len(versions["versions"]) == 1
    assert versions["versions"][0]["run_id"] in (run, other)


def test_sample_and_input_reads_scope_reused_sample_id_by_version(store_run):
    database, run = store_run
    for version_id, split, inputs in (("v1", "train", ("a", "b")), ("v2", "test", ("c", "d"))):
        sample = _sample("shared", split=split, refs=[
            {"input_ordinal": 8, "external_sample_id": name} for name in inputs
        ])
        _register(database, run, _recipe(version_id, inputs=_version_inputs()[:1], samples=[sample]))

    for version_id, split, inputs in (("v1", "train", ("a", "b")), ("v2", "test", ("c", "d"))):
        selectors = {"version_id": version_id, "sample_id": "shared"}
        sample, _ = _read(database, "sample", **selectors)
        assert sample["split"] == split
        assert [reference["external_sample_id"] for reference in sample["sample_inputs"]] == list(inputs)
        first, _ = _read(database, "sample_inputs", **selectors, limit=1, after=0, through=None)
        assert [reference["external_sample_id"] for reference in first["sample_inputs"]] == [inputs[0]]
        second, _ = _read(
            database, "sample_inputs", **selectors, limit=1, after=first["page"]["next_after"],
            through=first["page"]["through"],
        )
        assert [reference["external_sample_id"] for reference in second["sample_inputs"]] == [inputs[1]]
        assert second["page"] == {"through": first["page"]["through"], "next_after": None}


def _version_inputs():
    return [
        {"ordinal": 8, "kind": "corpus", "corpus_id": "音源", "corpus_digest": "c" * 64},
        {"ordinal": -2, "kind": "version", "input_version_id": "bytes"},
    ]


def test_recipe_version_preserves_corpus_and_version_sample_references(store_run):
    database, run = store_run
    _register(database, run, _bytes())
    refs = [
        {"input_ordinal": 8, "external_sample_id": "y"},
        {"input_ordinal": 8, "external_sample_id": "x"},
        {"input_ordinal": -2, "external_sample_id": "test"},
    ]
    version = _recipe(inputs=_version_inputs(), samples=[_sample(refs=refs)])
    assert _register(database, run, version) == "recipe"
    version["version_inputs"].reverse()
    version["samples"][0]["sample_inputs"].reverse()
    assert _register(database, run, version) == "recipe"
    saved, _ = _read(database, "version", version_id="recipe")
    assert saved["version_inputs"] == [
        {
            "version_id": "recipe", "kind": "version", "ordinal": -2, "input_version_id": "bytes",
            "corpus_id": None, "corpus_digest": None,
        },
        {
            "version_id": "recipe", "kind": "corpus", "ordinal": 8, "input_version_id": None,
            "corpus_id": "音源", "corpus_digest": "c" * 64,
        },
    ]
    assert saved["samples"][0]["sample_inputs"] == [
        {**ref, "version_id": "recipe", "sample_id": "test"} for ref in reversed(refs)
    ]


def test_identical_recipe_registration_checks_the_current_run_declaration(store_run):
    database, run = store_run
    _register(database, run, _bytes())
    version = _recipe(inputs=_version_inputs())
    _register(database, run, version)
    undeclared = _run(database)
    with pytest.raises(Error, match="must declare corpora"):
        _register(database, undeclared, version)
    saved, _ = _read(database, "version", version_id="recipe")
    assert saved["run_id"] == run


def test_identical_byte_version_can_be_resubmitted_without_its_original_mount(store_run):
    database, first = store_run
    version = _bytes() | {"version_inputs": [_version_inputs()[0]]}
    assert _register(database, first, version) == "bytes"
    later = _run(database)
    assert _register(database, later, version) == "bytes"
    saved, _ = _read(database, "version", version_id="bytes")
    assert saved["run_id"] == first


@pytest.mark.parametrize("change", ["recipe", "criteria", "input", "sample ref", "split", "kind", "sample"])
def test_version_id_rejects_changes_without_changing_facts(store_run, change):
    database, run = store_run
    _register(database, run, _bytes())
    version = _recipe(inputs=_version_inputs(), samples=[
        _sample(refs=[{"input_ordinal": 8, "external_sample_id": "before"}]),
    ])
    _register(database, run, version)
    before = _read(database, "version", version_id="recipe")
    changed = deepcopy(version)
    if change == "recipe":
        changed["recipe"]["seed"] = 43
    elif change == "criteria":
        changed["criteria"]["threshold"] = 1
    elif change == "input":
        changed["version_inputs"][0]["corpus_digest"] = "a" * 64
    elif change == "sample ref":
        changed["samples"][0]["sample_inputs"][0]["external_sample_id"] = "after"
    elif change == "split":
        changed["samples"][0]["split"] = "dev"
    elif change == "sample":
        changed["samples"][0]["sample_id"] = "other"
    else:
        changed = _bytes(version_id="recipe")
    with pytest.raises(Error, match="already has different content") as error:
        _register(database, run, changed)
    assert error.value.code == "invalid_request"
    assert _read(database, "version", version_id="recipe") == before


def test_bytes_version_retry_rejects_changed_content(store_run):
    database, run = store_run
    _register(database, run, _bytes())
    with pytest.raises(Error, match="different content") as error:
        _register(database, run, _bytes(samples=[_sample(content=b"changed")]))
    assert error.value.code == "invalid_request"
    assert not (database.root / "blobs" / digest_bytes(b"changed")).exists()


@pytest.mark.parametrize(("version", "component", "pattern"), [
    (_recipe(), "trainer", "data component"),
    (_recipe(), "missing", "data component"),
    (_recipe(version_id=""), "data", "Version ID"),
    (_recipe(kind="other"), "data", "Version kind"),
    (_recipe(unexpected=True), "data", "unknown fields"),
    (_recipe(criteria=float("nan")), "data", "finite"),
    (_recipe(samples=[_sample(""), _sample("x")]), "data", "Sample ID"),
    (_recipe(samples=[_sample("x", split="")]), "data", "Sample split"),
    (_recipe(samples=[_sample("x"), _sample("x")]), "data", "unique sample_id"),
    (_recipe(samples=[_sample(version_id="another")]), "data", "enclosing record"),
    (_recipe(samples=[_sample(digest="a" * 64)]), "data", "cannot retain"),
    (_recipe(samples=[_sample(content=b"x")]), "data", "unknown fields"),
    (_bytes(recipe=None), "data", "cannot have a recipe"),
    (_bytes(samples=[_sample(content="text")]), "data", "must be bytes"),
    (_bytes(samples=[_sample(digest="a" * 64)]), "data", "missing required"),
])
def test_rejected_version_shape_leaves_no_version(store_run, version, component, pattern):
    database, run = store_run
    with pytest.raises(Error, match=pattern) as error:
        _register(database, run, version, component=component)
    assert error.value.code == "invalid_request"
    assert _read(database, "versions") == ({"versions": []}, {})


@pytest.mark.parametrize("missing", ["recipe", "criteria"])
def test_recipe_requires_reproduction_and_verification_values(store_run, missing):
    database, run = store_run
    version = _recipe()
    del version[missing]
    with pytest.raises(Error, match=missing) as error:
        _register(database, run, version)
    assert error.value.code == "invalid_request"
    assert _read(database, "versions") == ({"versions": []}, {})


@pytest.mark.parametrize(("inputs", "refs", "code", "pattern"), [
    ([], [{"input_ordinal": 3, "external_sample_id": "s"}], "invalid_request", "same version"),
    (_version_inputs(), [{"input_ordinal": 8, "external_sample_id": "s"}] * 2, "invalid_request", "unique"),
    (_version_inputs(), [{"input_ordinal": 8, "external_sample_id": ""}], "invalid_request", "External sample ID"),
    (_version_inputs(), [{"input_ordinal": -2, "external_sample_id": "missing"}], "not_found", "Sample"),
    (_version_inputs(), [{"input_ordinal": -2, "external_sample_id": "missing"},
                         {"input_ordinal": 3, "external_sample_id": "other"}], "not_found", "Sample"),
    (_version_inputs(), [{"input_ordinal": -2, "external_sample_id": "test", "sample_id": "other"}],
     "invalid_request", "enclosing record"),
    ([_version_inputs()[0]] * 2, [], "invalid_request", "unique ordinal"),
    ([{**_version_inputs()[0], "kind": "other"}], [], "invalid_request", "Version input kind"),
    ([{**_version_inputs()[0], "corpus_digest": "bad"}], [], "invalid_request", "SHA-256"),
    ([{**_version_inputs()[0], "corpus_id": "missing"}], [], "invalid_request", "start request must declare"),
    ([{**_version_inputs()[0], "input_version_id": "bytes"}], [], "invalid_request", "corpus input"),
    ([{**_version_inputs()[1], "corpus_id": "音源"}], [], "invalid_request", "version input"),
    ([{**_version_inputs()[1], "input_version_id": "missing"}], [], "not_found", "Input version"),
])
def test_version_rejects_invalid_input_references(store_run, inputs, refs, code, pattern):
    database, run = store_run
    _register(database, run, _bytes())
    with pytest.raises(Error, match=pattern) as error:
        _register(database, run, _recipe(inputs=inputs, samples=[_sample(refs=refs)]))
    assert error.value.code == code
    versions, _ = _read(database, "versions")
    assert [version["version_id"] for version in versions["versions"]] == ["bytes"]


def test_usage_is_contiguous_per_process_and_run_with_ordered_reads(store_run):
    database, run = store_run
    _register(database, run, _bytes())
    with database.transaction(write=True) as db:
        assert record_usage(database, db, run, 2, 1, "bytes", "test", {"z": 1.0, "a": "雪"}) is None
        assert record_usage(database, db, run, 0, 1, "bytes", "test") is None
        assert record_usage(database, db, run, 2, 2, "bytes", "test", None) is None
        assert record_usage(database, db, run, 2, 1, "bytes", "test", {"a": "雪", "z": 1.0}) is None
        assert record_usage(database, db, run, 0, 1, "bytes", "test", {}) is None
        assert record_usage(database, db, run, 2, 2, "bytes", "test", None) is None
        checkpoint = record_checkpoint(database, db, run, 1, None, b"state", [{"process": 0, "end_position": 1}])
    continued = _run(database, origin=run, checkpoint=checkpoint)
    with database.transaction(write=True) as db:
        record_usage(database, db, continued, 2, 1, "bytes", "test")
    usages, _ = _read(database, "usages", run_id=run)
    assert [(row["process"], row["position"], row["conditions"]) for row in usages["usages"]] == [
        (2, 1, {"a": "雪", "z": 1.0}), (0, 1, {}), (2, 2, None),
    ]
    other, _ = _read(database, "usages", run_id=continued)
    assert [(row["process"], row["position"]) for row in other["usages"]] == [(2, 1)]


@pytest.mark.parametrize(("process", "position", "version", "sample", "conditions", "code", "pattern"), [
    (-1, 1, "bytes", "test", {}, "invalid_request", "Usage process"),
    (True, 1, "bytes", "test", {}, "invalid_request", "Usage process"),
    (0, 0, "bytes", "test", {}, "invalid_request", "Usage position"),
    (0, 2, "bytes", "test", {}, "invalid_request", "immediately follow"),
    (0, 1, "missing", "test", {}, "not_found", "does not exist"),
    (0, 1, "bytes", "missing", {}, "not_found", "does not exist"),
    (0, 1, "bytes", "", {}, "invalid_request", "Usage sample ID"),
    (0, 1, "bytes", "test", {"x": float("inf")}, "invalid_request", "finite"),
])
def test_usage_rejects_missing_positions_and_invalid_references(
    store_run, process, position, version, sample, conditions, code, pattern,
):
    database, run = store_run
    _register(database, run, _bytes())
    with pytest.raises(Error, match=pattern) as error:
        with database.transaction(write=True) as db:
            record_usage(database, db, run, process, position, version, sample, conditions)
    assert error.value.code == code
    assert _read(database, "usages", run_id=run) == ({"usages": []}, {})


@pytest.mark.parametrize(("sample", "conditions"), [("other", 1.0), ("test", 1)])
def test_usage_retry_rejects_changed_sample_or_number_type(store_run, sample, conditions):
    database, run = store_run
    _register(database, run, _bytes(samples=[_sample(content=b"x"), _sample("other", content=b"y")]))
    with database.transaction(write=True) as db:
        record_usage(database, db, run, 0, 1, "bytes", "test", 1.0)
    with pytest.raises(Error, match="different content") as error:
        with database.transaction(write=True) as db:
            record_usage(database, db, run, 0, 1, "bytes", sample, conditions)
    assert error.value.code == "invalid_request"
    original, _ = _read(database, "usage", run_id=run, process=0, position=1)
    assert original["sample_id"] == "test" and type(original["conditions"]) is float


def test_usage_cannot_repair_an_older_gap_and_checkpoint_detects_it(store_run):
    database, run = store_run
    _register(database, run, _bytes())
    with database.transaction(write=True) as db:
        for position in (1, 2, 3):
            record_usage(database, db, run, 0, position, "bytes", "test")
        db.execute("DELETE FROM usages WHERE run_id=? AND process=0 AND position=2", (run,))

    with database.transaction(write=True) as db:
        with pytest.raises(Error, match="immediately follow"):
            record_usage(database, db, run, 0, 2, "bytes", "test")
        record_usage(database, db, run, 0, 3, "bytes", "test")
        record_usage(database, db, run, 0, 4, "bytes", "test")
        with pytest.raises(Error, match="through position 4"):
            record_checkpoint(database, db, run, 1, None, b"state", [{"process": 0, "end_position": 4}])

    usages, _ = _read(database, "usages", run_id=run)
    assert [row["position"] for row in usages["usages"]] == [1, 3, 4]
    assert _read(database, "checkpoints", run_id=run) == ({"checkpoints": []}, {})


def test_usage_head_and_order_rollback_with_appended_row(store_run):
    database, run = store_run
    _register(database, run, _bytes())
    with database.transaction(write=True) as db:
        record_usage(database, db, run, 0, 1, "bytes", "test")

    with pytest.raises(RuntimeError, match="abandon append"), database.transaction(write=True) as db:
        record_usage(database, db, run, 0, 2, "bytes", "test", {"abandoned": True})
        assert db.execute("SELECT position FROM usage_heads WHERE run_id = ?", (run,)).fetchone()[0] == 2
        raise RuntimeError("abandon append")

    with database.transaction() as db:
        assert db.execute("SELECT position FROM usage_heads WHERE run_id = ?", (run,)).fetchone()[0] == 1
        assert [tuple(row) for row in db.execute("SELECT commit_order, position FROM usages")] == [(1, 1)]

    with database.transaction(write=True) as db:
        record_usage(database, db, run, 0, 2, "bytes", "test", {"abandoned": False})
        assert [
            tuple(row) for row in db.execute("SELECT commit_order, position FROM usages ORDER BY commit_order")
        ] == [(1, 1), (2, 2)]


def test_checkpoint_keeps_usage_prefixes_sorted_and_retries_empty_extent(store_run):
    database, run = store_run
    _register(database, run, _bytes())
    with database.transaction(write=True) as db:
        first = record_checkpoint(database, db, run, 2, None, b"before", [])
        record_usage(database, db, run, 2, 1, "bytes", "test")
        record_usage(database, db, run, 2, 2, "bytes", "test")
        record_usage(database, db, run, 0, 1, "bytes", "test")
        extents = [{"process": 2, "end_position": 1}, {"process": 0, "end_position": 1}]
        second = record_checkpoint(database, db, run, -2, {"step": 1}, b"state", extents)
        assert second > first
        assert record_checkpoint(database, db, run, -2, {"step": 1}, b"state", extents[::-1]) == second
        assert record_checkpoint(database, db, run, 2, None, b"before", []) == first
    checkpoints, _ = _read(database, "checkpoints", run_id=run)
    assert [row["ordinal"] for row in checkpoints["checkpoints"]] == [2, -2]
    before, blobs = _read(database, "checkpoint", checkpoint_id=first)
    assert before["checkpoint_extents"] == []
    assert before["progress"] is None
    assert blobs == {before["state_digest"]: b"before"}
    saved, blobs = _read(database, "checkpoint", checkpoint_id=second)
    assert saved["checkpoint_extents"] == [
        {**extent, "checkpoint_id": second} for extent in extents[::-1]
    ]
    assert blobs == {saved["state_digest"]: b"state"}
    usage, _ = _read(database, "usage", run_id=run, process=2, position=2)
    assert usage["sample_id"] == "test"


@pytest.mark.parametrize(("extents", "pattern"), [
    ([{"process": 0, "end_position": 2}], "through position 2"),
    ([{"process": 1, "end_position": 1}], "for process 1"),
    ([{"process": 0, "end_position": 0}], "end position"),
    ([{"process": -1, "end_position": 1}], "extent process"),
    ([{"process": 0, "end_position": 1}] * 2, "unique process"),
    ([{"process": 0, "end_position": 1, "other": 0}], "unknown fields"),
])
def test_checkpoint_requires_valid_extents_with_complete_usage(store_run, extents, pattern):
    database, run = store_run
    _register(database, run, _bytes())
    with database.transaction(write=True) as db:
        record_usage(database, db, run, 0, 1, "bytes", "test")
    with pytest.raises(Error, match=pattern) as error:
        with database.transaction(write=True) as db:
            record_checkpoint(database, db, run, 1, None, b"invalid", extents)
    assert error.value.code == "invalid_request"
    assert _read(database, "checkpoints", run_id=run) == ({"checkpoints": []}, {})
    assert not (database.root / "blobs" / digest_bytes(b"invalid")).exists()


@pytest.mark.parametrize(("progress", "state", "extents"), [
    (1, b"state", []), (1.0, b"different", []), (1.0, b"state", [{"process": 0, "end_position": 1}]),
])
def test_checkpoint_ordinal_rejects_different_progress_state_or_extent(store_run, progress, state, extents):
    database, run = store_run
    with database.transaction(write=True) as db:
        checkpoint = record_checkpoint(database, db, run, 1, 1.0, b"state", [])
    with pytest.raises(Error, match="different content") as error:
        with database.transaction(write=True) as db:
            record_checkpoint(database, db, run, 1, progress, state, extents)
    assert error.value.code == "invalid_request"
    payload, blobs = _read(database, "checkpoint", checkpoint_id=checkpoint)
    assert type(payload["progress"]) is float and payload["checkpoint_extents"] == []
    assert blobs == {payload["state_digest"]: b"state"}


def test_checkpoint_retry_compares_original_digest_without_restoring_deleted_state(store_run):
    database, run = store_run
    with database.transaction(write=True) as db:
        checkpoint = record_checkpoint(database, db, run, 1, 1.0, b"state", [])
        db.execute("UPDATE checkpoints SET state_digest = NULL WHERE id = ?", (checkpoint,))
    digest = digest_bytes(b"state")
    database.collect_blob(digest)
    with database.transaction(write=True) as db:
        assert record_checkpoint(database, db, run, 1, 1.0, b"state", []) == checkpoint
    payload, blobs = _read(database, "checkpoint", checkpoint_id=checkpoint)
    assert payload["state_digest"] is None and payload["original_state_digest"] == digest
    assert blobs == {}
    assert not (database.root / "blobs" / digest).exists()


@pytest.mark.parametrize("name", ["stdout", "stderr", "evaluators"])
def test_reserved_log_names_are_rejected_for_children(store_run, name):
    database, run = store_run
    with pytest.raises(Error, match="reserved") as error:
        with database.transaction(write=True) as db:
            record_log(database, db, run, name, b"custom")
    assert error.value.code == "invalid_request"
    assert _read(database, "logs", run_id=run) == ({"logs": []}, {})


def test_log_retry_matches_content_and_same_name_can_exist_in_another_run(store_run):
    database, run = store_run
    other = _run(database)
    with database.transaction(write=True) as db:
        first = record_log(database, db, run, "手順", b"trace")
        assert record_log(database, db, run, "手順", b"trace") == first
        second = record_log(database, db, other, "手順", b"other")
        assert second > first
    with pytest.raises(Error, match="different content") as error:
        with database.transaction(write=True) as db:
            record_log(database, db, run, "手順", b"replacement")
    assert error.value.code == "invalid_request"
    log, blobs = _read(database, "log", log_id=first)
    assert (log["name"], log["digest"], blobs) == ("手順", digest_bytes(b"trace"), {digest_bytes(b"trace"): b"trace"})


@pytest.mark.parametrize("operation", ["log", "version"])
@pytest.mark.parametrize("replacement", [None, b"corrupt"])
def test_retry_checks_retained_bytes(store_run, operation, replacement):
    database, run = store_run
    content = b"keep this content"

    def record(db):
        if operation == "log":
            return record_log(database, db, run, "trace", content)
        version = _bytes(samples=[_sample(content=content)])
        return register_version(database, db, run, "data", version)

    with database.transaction(write=True) as db:
        record(db)
    target = database.blobs / digest_bytes(content)
    if replacement is None:
        target.unlink()
    else:
        target.write_bytes(replacement)

    with pytest.raises(Error) as raised, database.transaction(write=True) as db:
        record(db)
    assert raised.value.code == "invalid_store"
    if replacement is None:
        assert not target.exists()
    else:
        assert target.read_bytes() == replacement


def _running_train_stage(database, run):
    with database.transaction(write=True) as db:
        db.execute("INSERT INTO stages (run_id, kind, state) VALUES (?, 'train', 'running')", (run,))


def test_byte_version_replay_observes_all_retained_digests_in_one_pass(store_run, monkeypatch):
    database, run = store_run
    _running_train_stage(database, run)
    contents = [b"first", b"second", b"third", b"fourth", b"fifth", b"first"]
    version = _bytes(samples=[_sample(str(i), content=content) for i, content in enumerate(contents)])
    with database.transaction(write=True) as db:
        version_id = register_version(database, db, run, "data", version)

    observations, attempts = [], []
    observe = database.observe_blob
    transaction = database.transaction

    def count_observation(digest):
        observations.append(digest)
        return observe(digest)

    def count_transaction(write=False, **kwargs):
        if write:
            attempts.append(write)
        return transaction(write=write, **kwargs)

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("Identical retained bytes should not need temporary files.")

    monkeypatch.setattr(database, "observe_blob", count_observation)
    monkeypatch.setattr(database, "transaction", count_transaction)
    monkeypatch.setattr(database, "prepare_blob", unexpected_preparation)
    launch = _accepted_launch(database, run)
    actual = _dispatch(database, launch, None, "register_version", {"component_name": "data", "version": version})
    assert actual == version_id
    assert sorted(observations) == sorted({digest_bytes(content) for content in contents})
    assert 1 <= len(attempts) <= 2


def test_preparation_cleanup_failure_rolls_back_checkpoint_record(store_run, monkeypatch):
    database, run = store_run
    _running_train_stage(database, run)
    prepare = database.prepare_blob

    @contextmanager
    def fail_cleanup(*args, **kwargs):
        with prepare(*args, **kwargs) as staged:
            yield staged
        raise OSError("test preparation cleanup failure")

    request = {"ordinal": 1, "progress": {}, "state": b"new state", "extents": []}
    launch = _accepted_launch(database, run)
    with monkeypatch.context() as fault:
        fault.setattr(database, "prepare_blob", fail_cleanup)
        with pytest.raises(Error, match="preparation cleanup failure") as raised:
            _dispatch(database, launch, None, "record_checkpoint", request)
        assert raised.value.code == "invalid_store"
        assert _read(database, "checkpoints", run_id=run) == ({"checkpoints": []}, {})
    checkpoint_id = _dispatch(database, launch, None, "record_checkpoint", request)
    assert _read(database, "checkpoint", checkpoint_id=checkpoint_id)[1] == {digest_bytes(b"new state"): b"new state"}
