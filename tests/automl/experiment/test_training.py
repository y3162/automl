"""Checkpoint retries, data-use boundaries and binary state round trips."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest

from automl.experiment import artifacts, checkpoint_writes
from automl.experiment.errors import ExperimentError
from automl.experiment.runtime import RunContext
from automl.experiment.state import decode_states, encode_states
from automl.experiment.store import Store


@pytest.fixture
def training():
    mock_store = Path(__file__).resolve().parents[3] / 'data/mock/store'
    mock_store.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=mock_store, prefix='training-') as root:
        store = Store(root)
        with store.transaction(write=True) as db:
            run = store.create_run(db, store.create_branch(db), {'plan': ['train']}, mode='train')
            store.update_run(db, run, status="running")
        context = RunContext(store, run)
        context.start_training(model_states={'left': b'initial', 'right': {'w': 0}},
                               training_state=b'new', progress={'step': 0})
        yield context


def test_state_roundtrip_is_deterministic_and_preserves_opaque_states():
    left = {'a': {'b': 1}, 'right': b'\xff\x00'}
    right = dict(reversed(left.items()))
    first = encode_states(left, b'\xff', {'epoch': 7})
    assert first == encode_states(right, b'\xff', {'epoch': 7})
    assert decode_states(first) == {'models': left, 'training': b'\xff', 'progress': {'epoch': 7}}
    with pytest.raises(ValueError):
        decode_states(first[:100])


def test_missing_usage_and_concurrent_retries_publish_once(training):
    options = dict(model_states={'left': b'new', 'right': {'w': 2}}, training_state=b'shuffled',
                   progress={'step': 7}, usage_range={'0': 1, '1': 1}, request_id='save-7')
    training.add(process=1, position=1, usage_id='p1', sample_ids=['b'], dataset_version='v1')
    with pytest.raises(ExperimentError) as failure:
        training.save_checkpoint(**options)
    assert failure.value.details['missing'] == [{'process': 0, 'start': 1, 'end': 1}]
    assert all(item['kind'] != 'checkpoint' for item in training.store.history(training.run_id)['artifacts'])
    with pytest.raises(ExperimentError) as conflict:
        training.save_checkpoint(**{**options, 'usage_range': {'1': 1}})
    assert conflict.value.details['fields'] == ['usage_range']

    training.add(position=1, usage_id='p0', sample_ids=['a'], dataset_version='v1')
    training.add(position=2, usage_id='p0-next', sample_ids=['c'], dataset_version='v1')
    with ThreadPoolExecutor(max_workers=2) as executor:
        published = [executor.submit(training.save_checkpoint, **options) for _ in range(2)]
    ids = {future.result() for future in published}
    assert len(ids) == 1
    assert training.save_checkpoint(**options) in ids
    history = training.store.history(training.run_id)
    assert len(history['usage']['commits']) == 1
    assert len(history['usage']['records']) == 3
    checkpoint, = (item for item in history['artifacts'] if item['kind'] == 'checkpoint')
    assert checkpoint['id'] in ids
    assert checkpoint['details']['usage_range'] == {'0': 1, '1': 1}
    failed, = (event for event in history['events'] if event['kind'] == 'checkpoint_failed')
    assert failed['payload']['checkpoint_id'] == checkpoint['id']


@pytest.mark.parametrize(('field', 'changed'), [
    ('model_state', {'w': 8}),
    ('training_state', {'counter': 8}),
    ('progress', {'step': 8}),
    ('usage_range', 0),
])
def test_checkpoint_request_conflicts_report_exact_field(training, field, changed):
    options = dict(model_state={'w': 7}, training_state={'counter': 7},
                   progress={'step': 7}, order=7, usage_range=1, request_id='fixed-save')
    training.add(usage_id='u1', position=1, sample_ids=['sample'], dataset_version='v1')
    checkpoint = training.save_checkpoint(**options)
    assert training.save_checkpoint(**options) == checkpoint
    before = training.store.history(training.run_id)

    with pytest.raises(ExperimentError) as conflict:
        training.save_checkpoint(**{**options, field: changed})
    assert conflict.value.code == 'invalid_request'
    assert conflict.value.details['fields'] == [field]

    reopened = Store(training.store.root, read_only=True)
    after = reopened.history(training.run_id)
    retained, = (item for item in after['artifacts'] if item['kind'] == 'checkpoint')
    assert (retained['id'], retained['order']) == (checkpoint, 7)
    assert after['artifacts'] == before['artifacts']
    assert after['usage'] == before['usage']
    assert len(after['usage']['commits']) == 1
    with reopened.transaction() as db:
        assert decode_states(reopened.artifacts.read(db, checkpoint, 'states')) == {
            'models': {'model': {'w': 7}}, 'training': {'counter': 7}, 'progress': {'step': 7},
        }


def test_temporary_failure_preserves_request_and_reuse_checks_bytes(training, monkeypatch):
    options = dict(model_state=b'weights', training_state={'s': 1}, progress={'rounds': 0},
                   usage_range=0, score=0.5, reuse_identical=True)
    def no_space(*args, **kwargs):
        raise OSError('disk full')

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, '_copy_content', no_space)
        with pytest.raises(OSError, match='disk full'):
            training.save_checkpoint(**options, request_id='save')
    checkpoint = training.save_checkpoint(**options, request_id='save')
    assert training.save_checkpoint(**options) == checkpoint
    with training.store.transaction() as db:
        path = training.store.artifacts.path(db, checkpoint, 'states')
    path.write_bytes(b'corrupt')
    replacement = training.save_checkpoint(**options)
    assert replacement != checkpoint
    assert training.best_checkpoint() == (replacement, 0.5)

    # A different component can open before the retry of another accepted
    # save. Its version belongs to later snapshots.
    from types import SimpleNamespace
    other = {**options, "progress": {"rounds": 1}, "request_id": "retry-after-open"}
    with monkeypatch.context() as patch:
        patch.setattr(artifacts, '_copy_content', no_space)
        with pytest.raises(OSError, match="disk full"):
            training.save_checkpoint(**other)
    dataset = SimpleNamespace(open_version=lambda version: object())
    components = SimpleNamespace(create=lambda *_: dataset, versions={"later": "second-version"})
    training.open_dataset(components, name="later")
    fixed = training.save_checkpoint(**other)
    with training.store.transaction() as db:
        assert training.store.artifacts.get(db, fixed)["details"]["dataset_versions"] == {}


def test_checkpoint_cleanup_keeps_a_publication_after_lost_commit_response(training, monkeypatch):
    from automl.experiment import Experiment
    from automl.experiment.store import _Connection

    options = dict(model_state={'w': 3}, training_state={}, progress={'step': 1}, usage_range=0,
                   request_id='lost-reply')
    commit = _Connection.commit
    lost_replies = 0

    def lose_response(db):
        nonlocal lost_replies
        result = db.execute("SELECT 1 FROM requests WHERE scope=? AND request_id=?",
                            ('checkpoint-result:' + training.run_id, options['request_id'])).fetchone()
        commit(db)
        if result is not None and lost_replies < 2:
            lost_replies += 1
            raise OSError('checkpoint commit outcome unavailable')

    with monkeypatch.context() as interrupted:
        interrupted.setattr(_Connection, 'commit', lose_response)
        with pytest.raises(OSError, match='checkpoint commit outcome unavailable'):
            training.save_checkpoint(**options)
    assert lost_replies == 2
    store, run = training.store, training.run_id
    history = store.history(run)
    point, = [item for item in history['artifacts'] if item['kind'] == 'checkpoint']
    assert training.save_checkpoint(**options) == point['id']
    experiment = Experiment(store.root, existing=True)
    assert experiment.cleanup_checkpoint_writes(run)['cleaned_attempts'] == []
    with store.transaction() as db:
        state = decode_states(store.artifacts.read(db, point['id'], 'states'))
    assert state == {'models': {'model': {'w': 3}}, 'training': {}, 'progress': {'step': 1}}
    assert store.history(run) == history



def test_new_usage_can_arrive_during_checkpoint_write(training, monkeypatch):
    writing, release = Event(), Event()
    copy = artifacts._copy_content

    def slow_copy(content, destination):
        writing.set()
        assert release.wait(10)
        return copy(content, destination)

    monkeypatch.setattr(artifacts, '_copy_content', slow_copy)
    training.add(position=1, usage_id='first', sample_ids=['a'], dataset_version='v1')
    with ThreadPoolExecutor(max_workers=2) as executor:
        save = executor.submit(training.save_checkpoint, model_state=b'step1', training_state={},
                               progress={'step': 1}, usage_range=1)
        try:
            assert writing.wait(10)
            add = executor.submit(training.add, position=2, usage_id='next',
                                  sample_ids=['b'], dataset_version='v1')
            add.result(timeout=5)
            training.verify_usage(2)
        finally:
            release.set()
        checkpoint = save.result()
    with training.store.transaction() as db:
        assert training.store.artifacts.get(db, checkpoint)['details']['usage_range'] == 1

def test_rank_omitted_from_final_report_fails_without_advancing_committed_usage(training):
    from automl.experiment.worker import _train
    from types import SimpleNamespace

    training.add(position=1, process=0, batch_id=1, processes=[0], usage_id="first", sample_ids=["a"],
                 dataset_version="v")
    checkpoint = training.save_checkpoint(model_state={}, training_state={}, progress={"step": 1}, usage_range=1)
    training.add(position=2, process=0, batch_id=2, processes=[0, 1], usage_id="tail", sample_ids=["b"],
                 dataset_version="v")
    incomplete = {"usage_range": {"0": 2}, "checkpoint": checkpoint}
    with pytest.raises(ExperimentError) as rejected:
        training.save_checkpoint(model_state={}, training_state={}, progress={"step": 2},
                                 usage_range=incomplete["usage_range"])
    assert rejected.value.details["missing"][0]["missing_processes"] == [1]
    fake = SimpleNamespace(create=lambda *_: SimpleNamespace(train=lambda *a, **kw: incomplete))
    assert _train(training, fake) is None
    history = training.store.history(training.run_id)
    assert history["runs"][0]["stages"]["train"] == "failed"
    assert history["usage"]["committed_samples"] == 1
    assert any(e["kind"] == "training_usage_incomplete" for e in history["events"])
    with training.store.transaction() as db:
        assert training.store.artifacts.resolve(db, training.run_id)["id"] == checkpoint


@pytest.mark.parametrize(('fault', 'reason'), [
    ('missing', 'Artifact not found'),
    ('deleted', 'Checkpoint is unavailable'),
    ('file', 'Artifact SHA-256 mismatch'),
    ('publication', 'Checkpoint has no matching publication'),
])
def test_training_cannot_succeed_with_invalid_required_checkpoint(training, fault, reason):
    from types import SimpleNamespace

    from automl.experiment.worker import _train

    healthy = training.save_checkpoint(model_state={'weight': 10}, training_state={}, progress={'step': 1},
                                       usage_range=0)
    required = training.save_checkpoint(model_state={'weight': 20}, training_state={}, progress={'step': 2},
                                        usage_range=0)
    if fault == 'missing':
        required = 'missing-checkpoint'
    elif fault == 'deleted':
        assert training.store.artifacts.delete(required)['result'] == 'deleted'
    elif fault == 'file':
        with training.store.transaction() as db:
            path = training.store.artifacts.path(db, required, 'states')
        path.write_bytes(b'invalid')
    elif fault == 'publication':
        with training.store.transaction(write=True) as db:
            db.execute("DELETE FROM events WHERE kind='checkpoint' AND run_id=? "
                       "AND json_extract(payload,'$.checkpoint_id')=?", (training.run_id, required))

    result = {'usage_range': 0, 'required_checkpoint': required, 'checkpoint': healthy}
    trainer = SimpleNamespace(train=lambda *args, **kwargs: result)
    assert _train(training, SimpleNamespace(create=lambda *_: trainer)) is None

    store = Store(training.store.root, read_only=True)
    failed = store.status(training.run_id)
    assert failed['stages']['train'] == 'failed' and reason in failed['stage_reasons']['train']
    assert not any(e['kind'] == 'training_succeeded' for e in store.history(training.run_id)['events'])
    with store.transaction() as db:
        assert store.artifacts.read(db, healthy, 'states') == encode_states({'model': {'weight': 10}}, {}, {'step': 1})


def test_trainer_joins_all_durable_usage_before_declaring_success(training):
    from types import SimpleNamespace

    from automl.experiment.worker import _train

    inputs = ('a', 'z', 'x', 'b')
    records = [dict(process=rank, position=1, usage_id=f'p{rank}', sample_ids=[sample],
                    dataset_version='fixed', batch_id='update-1', processes=4)
               for rank, sample in enumerate(inputs)]

    def train(components, context, *, start_method):
        with ThreadPoolExecutor(max_workers=4) as participants:
            writes = [participants.submit(context.add, **record) for record in reversed(records)]
            assert [write.result(timeout=10)['usage_id'] for write in reversed(writes)] == ['p0', 'p1', 'p2', 'p3']
        return {'usage_range': {rank: 1 for rank in range(4)}}

    components = SimpleNamespace(create=lambda *_: SimpleNamespace(train=train))
    assert _train(training, components) == {'usage_range': {0: 1, 1: 1, 2: 1, 3: 1}}
    reopened = Store(training.store.root, read_only=True)
    assert reopened.status(training.run_id)['stages']['train'] == 'succeeded'
    reported = reopened.history(training.run_id)['usage']['records']
    assert [(row['process'], row['position'], row['sample_ids']) for row in reported] == [
        (0, 1, ['a']), (1, 1, ['z']), (2, 1, ['x']), (3, 1, ['b']),
    ]
    with reopened.transaction() as db:
        # Compatibility for frozen workers leaves the old prefix table empty
        # for records produced by the current usage ledger.
        assert db.execute('SELECT COUNT(*) FROM dataset_usage_prefixes').fetchone()[0] == 0
    assert training.add(**records[-1])['usage_id'] == 'p3'
    with pytest.raises(ExperimentError, match='not accepting new writes'):
        training.add(**{**records[-1], 'usage_id': 'late', 'position': 2, 'batch_id': 'update-2'})
    assert reopened.history(training.run_id)['usage']['records'] == reported


def test_trainer_selects_scored_points_using_the_concrete_fork_boundary(training):
    from automl.trainer import Trainer

    def save(order, score):
        return training.save_checkpoint(model_state={'w': score}, training_state={}, progress={'step': order},
                                        usage_range=0, score=score, metric={'name': 'score'})

    earlier = save(2, .4)
    boundary = save(3, .6)
    sibling = save(3, .9)
    later = save(4, .7)
    store, parent = training.store, training.run_id
    with store.transaction(write=True) as db:
        branch = store.create_branch(db, origin_run=parent, origin_checkpoint=boundary)
        child = store.create_run(db, branch, {'plan': ['train']}, mode='resume', resume_from=parent,
                                 resume_checkpoint=boundary, initial_checkpoint=boundary)
        other_branch = store.create_branch(db, origin_run=parent, origin_checkpoint=earlier)
        other_run = store.create_run(db, other_branch, {'plan': ['train']}, mode='resume', resume_from=parent,
                                     resume_checkpoint=earlier, initial_checkpoint=earlier)
    other = RunContext(store, other_run)
    other.start_training(model_state={'w': .4}, training_state={}, progress={'step': 2})
    related = other.save_checkpoint(model_state={'w': .95}, training_state={}, progress={'step': 2},
                                    usage_range=0, score=.95, metric={'name': 'score'})
    context = RunContext(store, child)
    child_segment, parent_segment = context.checkpoint_lineage()
    assert child_segment['resume_checkpoint'] == boundary
    assert parent_segment['boundary']['id'] == boundary
    assert [item['id'] for item in parent_segment['checkpoints']] == [earlier, boundary, sibling, later]
    assert context.best_checkpoint(metric='score') == (boundary, .6)
    assert context.best_checkpoint(metric='unmeasured') is None

    class SiblingAware(Trainer):
        def train(self, *args, **kwargs):
            raise AssertionError('Only the selection policy is exercised')

        def rank_checkpoint_candidates(self, lineage, *, direction, metric):
            ancestor = next(part for part in lineage if part['run_id'] == parent)
            cutoff = ancestor['boundary']['order']
            candidates = [point for part in lineage if part['run_id'] == parent or part['resume_from'] == parent
                          for point in part['checkpoints'] if point['order'] <= cutoff]
            return sorted(candidates,
                          key=lambda point: point['details']['score'], reverse=direction == 'max')

    context.bind_trainer(SiblingAware(), None)
    assert context.best_checkpoint(metric='score') == (sibling, .9)
    facts = context.checkpoint_lineage(include_siblings=True)
    off_path, = [part for part in facts if not part['on_resume_path']]
    assert (off_path['run_id'], off_path['resume_from'], off_path['resume_checkpoint']) == (other_run, parent, earlier)
    assert context.best_checkpoint(metric='score', include_siblings=True) == (related, .95)


def test_closed_training_accepts_only_exact_replays(training):
    store, run = training.store, training.run_id
    used = dict(position=1, usage_id="u", sample_ids=["one"], dataset_version="v")
    saved = dict(model_state=b"weights", training_state={}, progress={"step": 1}, usage_range=1,
                 request_id="before-finish", reuse_identical=True)
    original = training.add(**used)
    point = training.save_checkpoint(**saved)
    # This binds the candidate identity; missing usage prevents acceptance.
    proposal = {**saved, "request_id": "proposal", "usage_range": 2}
    with pytest.raises(ExperimentError, match="missing training usage"):
        training.save_checkpoint(**proposal)

    training.stage("train", "succeeded")
    for terminal in (False, True):
        if terminal:
            with store.transaction(write=True) as db:
                store.finish(db, run, "succeeded")
        assert training.add(**used) == original
        assert training.save_checkpoint(**saved) == point
        with pytest.raises(ExperimentError, match="conflicting usage"):
            training.add(**{**used, "sample_ids": ["changed"]})
        with pytest.raises(ExperimentError, match="different arguments"):
            training.save_checkpoint(**{**saved, "model_state": b"changed"})
        with pytest.raises(ExperimentError, match="not accepting new writes"):
            training.add(**{**used, "usage_id": "late", "position": 2})
        for request in [proposal, {**saved, "request_id": "late"}, {**saved, "request_id": None}]:
            with pytest.raises(ExperimentError, match="not accepting new writes"):
                training.save_checkpoint(**request)
    history = store.history(run)
    assert len(history["usage"]["records"]) == len(history["usage"]["commits"]) == 1
    assert [a["id"] for a in history["artifacts"] if a["kind"] == "checkpoint"] == [point]


@pytest.mark.parametrize("fail", [False, True], ids=["publishes", "reports-optional-failure"])
def test_stage_can_finish_while_accepted_checkpoint_is_writing(training, monkeypatch, fail):
    from automl.experiment import engine

    store, run = training.store, training.run_id
    writing, release = Event(), Event()
    copy = artifacts._copy_content
    options = dict(model_state=b"weights", training_state={}, progress={"step": 1}, usage_range=1,
                   request_id="one")
    training.add(usage_id="u", position=1, sample_ids=["a"], dataset_version="v")

    def slow_copy(content, destination):
        writing.set()
        assert release.wait(10)
        if fail:
            raise OSError("checkpoint disk full")
        return copy(content, destination)

    monkeypatch.setattr(artifacts, "_copy_content", slow_copy)
    waiting = Event()
    check_writers = checkpoint_writes.in_progress

    def observe_writer(root, record, *, wait=False):
        if wait:
            waiting.set()
        return check_writers(root, record, wait=wait)

    monkeypatch.setattr(checkpoint_writes, "in_progress", observe_writer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        save = pool.submit(training.save_checkpoint, **options)
        try:
            assert writing.wait(10)
            training.stage("train", "succeeded")
            # The trainer has exited; a separate writer still owns this attempt.
            (store.root / "runs" / run / "worker.exit").write_text("0")
            assert engine.status(store, run, reconcile=True)["status"] == "running"
            replay = pool.submit(training.save_checkpoint, **options)
            assert waiting.wait(10)
            with pytest.raises(ExperimentError, match="not accepting new writes"):
                training.save_checkpoint(**{**options, "request_id": "late"})
        finally:
            release.set()
        if fail:
            for future in (save, replay):
                with pytest.raises(OSError, match="disk full"):
                    future.result()
        else:
            assert replay.result() == save.result()

    assert engine.status(store, run, reconcile=True)["status"] == "succeeded"
    history = store.history(run)
    events = [e["kind"] for e in history["events"]]
    resolved = "checkpoint_failed" if fail else "checkpoint"
    assert events.index("stage_changed", events.index("stage_changed") + 1) < events.index(resolved)
    assert events.index(resolved) < events.index("run_finished")
    assert len(history["usage"]["commits"]) == (0 if fail else 1)
    assert len(history["usage"]["records"]) == 1
    if fail:
        with pytest.raises(OSError, match="disk full"):
            training.save_checkpoint(**options)


def test_abandoned_accepted_save_does_not_block_run_or_commit_usage(training, monkeypatch):
    import json
    import multiprocessing
    import os

    from automl.dataset import usage
    from automl.experiment import Experiment
    from automl.experiment import engine

    store, run = training.store, training.run_id
    first_options = dict(model_state={'w': 1}, training_state={'s': 1}, progress={'step': 1}, usage_range=1)
    training.add(usage_id='u', position=1, sample_ids=['a'], dataset_version='v')
    first = training.save_checkpoint(**first_options)
    training.add(usage_id='tail', position=2, sample_ids=['b'], dataset_version='v')
    with store.transaction() as db:
        first_path = store.artifacts.path(db, first, 'states')
    first_data = first_path.read_bytes()

    def exit_in_write(*_):
        os._exit(23)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(usage, 'commit', exit_in_write)
        child = multiprocessing.get_context('fork').Process(target=training.save_checkpoint, kwargs={
            'model_state': {'w': 2}, 'training_state': {'s': 2}, 'progress': {'step': 2},
            'usage_range': 2, 'request_id': 'abandoned',
        })
        child.start()
        child.join(10)
    assert child.exitcode == 23
    attempt, = store.status(run)['pending_checkpoints'].values()
    staged = first_path.parent.parent / f"{attempt['checkpoint_id']}-{attempt['attempt_id']}" / 'step_2_states'
    assert decode_states(staged.read_bytes()) == {'models': {'model': {'w': 2}}, 'training': {'s': 2},
                                                  'progress': {'step': 2}}
    experiment = Experiment(store.root, existing=True)
    assert experiment.cleanup_checkpoint_writes(run)['cleaned_attempts'] == [] and staged.is_file()

    training.stage('train', 'succeeded')
    (store.root / 'runs' / run / 'worker.exit').write_text('0')
    assert engine.status(store, run, reconcile=True)['status'] == 'succeeded'
    history = store.history(run)
    failure, = [e['payload'] for e in history['events'] if e['kind'] == 'checkpoint_failed']
    assert failure['request_id'] == 'abandoned' and 'exited' in failure['reason']
    assert failure['attempt_id'] == attempt['attempt_id']
    assert history['usage']['commits'] == [{'checkpoint_id': first, 'usage_range': {'0': 1}}]
    assert [(u['usage_id'], u['committed']) for u in history['usage']['records']] == [('u', True), ('tail', False)]

    # A reference discovered in a fresh snapshot blocks cleanup even when
    # the attempt itself is recorded as failed.
    with store.transaction(write=True) as db:
        db.execute("INSERT INTO artifacts(id,run_id,kind,details,files) VALUES(?,?,?,?,?)",
                   ('reference', run, 'output', '{}', json.dumps({'extra': {'path': staged.relative_to(store.root).as_posix()}})))
    retained = experiment.cleanup_checkpoint_writes(run)
    assert retained['cleaned_attempts'] == [] and 'referenced by reference' in retained['issues'][0]['reason']
    assert staged.is_file()
    with store.transaction(write=True) as db:
        db.execute("DELETE FROM artifacts WHERE id='reference'")

    def cannot_remove(_):
        raise OSError('test cleanup interrupted')

    with monkeypatch.context() as interrupted:
        interrupted.setattr(checkpoint_writes.shutil, 'rmtree', cannot_remove)
        deferred = experiment.cleanup_checkpoint_writes(run)
        assert deferred['cleaned_attempts'] == [] and 'test cleanup interrupted' in deferred['issues'][0]['reason']
    assert staged.is_file()
    assert experiment.cleanup_checkpoint_writes(run) == {
        'run_id': run, 'cleaned_attempts': [attempt['attempt_id']], 'issues': [],
    }
    assert not staged.parent.exists() and first_path.read_bytes() == first_data
    assert experiment.cleanup_checkpoint_writes(run) == {'run_id': run, 'cleaned_attempts': [], 'issues': []}
    assert store.history(run) == history
