"""Run-scoped training, data use and checkpoint operations."""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import ExitStack
from copy import deepcopy

from automl.dataset import Dataset, usage
from automl.dataset.catalog import CatalogDataset
from automl.model import Model
from automl.trainer import Trainer
from automl.trainer import Trainer

from . import checkpoint_writes
from .errors import ExperimentError, TrainingUsageError
from .state import decode_states, encode_states, json_bytes


def _training_open(record):
    return record['status'] in ('accepted', 'running') and record['stages'].get('train') == 'running'


def _require_training_open(record):
    if not _training_open(record):
        raise ExperimentError('invalid_request', 'Training is not accepting new writes',
                              run_id=record['id'], training_stage=record['stages'].get('train'))


def _digest(state):
    if isinstance(state, bytes):
        return 'bytes:' + hashlib.sha256(state).hexdigest()
    return 'json:' + hashlib.sha256(json_bytes(state)).hexdigest()


def _training_order(progress, order):
    if order is not None:
        if type(order) is not int:
            raise ValueError('checkpoint order must be an integer')
        return order
    for key in ('step', 'update', 'rounds', 'round', 'epoch'):
        if type(progress.get(key)) is int:
            return progress[key]
    counters = [value for value in progress.values() if type(value) is int]
    if len(counters) == 1:
        return counters[0]
    raise ValueError('specify an integer order for checkpoints with task-specific progress')


def _evaluation_completion(db, source, evaluation):
    if not all(isinstance(value, str) and value for value in (source, evaluation)):
        raise ExperimentError('invalid_request', 'A concrete evaluation reference is required')
    row = db.execute(
        "SELECT e.id,e.payload FROM evaluations v JOIN events e ON e.id=v.finished "
        "WHERE v.run_id=? AND v.evaluation_id=? AND e.run_id=v.run_id AND e.kind='evaluation_finished'",
        (source, evaluation),
    ).fetchone()
    if row is not None:
        data = json.loads(row['payload'])
        if (data.get('run_id') == source and data.get('evaluation_id') == evaluation
                and data.get('state') in ('succeeded', 'failed', 'interrupted')):
            return row['id']
    raise ExperimentError('invalid_request', 'Evaluation has no matching completion event',
                          source_run=source, evaluation_id=evaluation)


def _evaluation_progress(db, run, kind, source, evaluation):
    return db.execute(
        "SELECT id,payload FROM events WHERE run_id=? AND kind=? AND json_valid(payload) "
        "AND json_extract(payload,'$.source_run')=? AND json_extract(payload,'$.evaluation_id')=?",
        (run, kind, source, evaluation),
    ).fetchone()


def verify_evaluation_progress(db, run):
    received, applied = set(), set()
    rows = db.execute(
        "SELECT id,kind,payload FROM events WHERE run_id=? AND "
        "kind IN ('trainer_evaluation_received','trainer_evaluation_applied') ORDER BY id", (run,),
    )
    for row in rows:
        try:
            data = json.loads(row['payload'])
            reference = (data['source_run'], data['evaluation_id'])
            event = _evaluation_completion(db, *reference)
            if event != data['completion_event'] or event >= row['id'] or not isinstance(data['progress'], dict):
                raise ValueError('Trainer evaluation progress disagrees with the completion event')
            if row['kind'] == 'trainer_evaluation_received' and reference not in received:
                received.add(reference)
            elif row['kind'] == 'trainer_evaluation_applied' and reference in received and reference not in applied:
                applied.add(reference)
            else:
                raise ValueError('Duplicate Trainer evaluation progress or application without a receipt')
        except (AttributeError, ExperimentError, KeyError, ValueError, TypeError) as exc:
            yield {'item': row['kind'], 'run_id': run, 'event_id': row['id'], 'reason': str(exc)}


class TrainingContext:
    """Training methods shared by run and evaluation contexts."""

    def bind_trainer(self, trainer, components):
        self._trainer = trainer
        self._training_components = components

    def open_dataset(self, components, name='dataset'):
        evaluation = getattr(self, 'evaluation_id', None)
        with self.store.transaction() as db:
            if evaluation is not None:
                self.history.require_open(db, self.run_id, evaluation)
            record = self.store.run(db, self.run_id)
        fixed = {**record.get('versions', {}), **record.get('dataset_versions', {})}
        requested = components.versions.get(name)
        if name in fixed and requested is not None and requested != fixed[name]:
            raise ExperimentError('invalid_request', 'Dataset version changed during a run', component=name)
        if record.get('mode') == 'resume' and name not in fixed:
            raise ExperimentError('invalid_request', 'Resume point has no version for this Dataset', component=name)
        dataset = components.create(name, Dataset)
        version = fixed.get(name, requested)
        if version is None:
            version = dataset.create_version(f'{self.run_id}:{name}')
        opened = dataset.open_version(version)
        catalog = None
        if isinstance(dataset, CatalogDataset):
            catalog = dataset.catalog.resolve().relative_to(self.store.root).as_posix()
        details = {'component': name, 'version': version, 'catalog_path': catalog}
        with self.store.transaction(write=True) as db:
            record = self.store.run(db, self.run_id)
            versions = dict(record.get('dataset_versions', {}))
            catalogs = dict(record.get('dataset_catalogs', {}))
            if name in catalogs and catalogs[name] != catalog:
                raise ExperimentError('invalid_request', 'Dataset catalog changed during a run', component=name)
            if name in versions and versions[name] != version:
                raise ExperimentError('invalid_request', 'Dataset version changed during a run', component=name)
            if evaluation is None:
                self.store.event(db, self.run_id, 'dataset_opened', details)
            else:
                self.history.log_in_transaction(db, self.run_id, evaluation, 'dataset_opened', details)
            if name not in versions:
                versions[name] = version
                catalogs[name] = catalog
                self.store.update_run(db, self.run_id, dataset_versions=versions, dataset_catalogs=catalogs)
        components.versions[name] = version
        return version, opened

    def _dataset_versions(self):
        record = self.store.status(self.run_id)
        return {**record.get('versions', {}), **record.get('dataset_versions', {})}

    def _read_initial_states(self):
        if self.record.get('initial_checkpoint') is None:
            return None
        with self._initial_state_lock:
            if self._initial_state_cache is not None:
                return self._initial_state_cache
            with self.store.transaction() as db:
                copied, origin = self.store.artifacts.checkpoint_input(db, self.record)
                data = self.store.artifacts.read(db, copied['id'], 'states')
            states = decode_states(data)
            details = origin['details']
            if sorted(states['models']) != details['model_names'] or states['progress'] != details.get('progress'):
                raise ExperimentError('invalid_request', 'Checkpoint input disagrees with its model names or progress',
                                      run_id=self.run_id, checkpoint_id=origin['id'])
            if self._initial_restore_open:
                self._initial_state_cache = states
            return states

    def initial_states(self):
        """Return independent state from this training initialization's fixed input."""
        return deepcopy(self._read_initial_states())

    def prepare_model(self, components, name='model'):
        states = self._read_initial_states()
        if states is None:
            model = components.create(name, Model, mode='new')
        else:
            mode = 'initialize' if self.record['mode'] == 'train' else 'restore'
            models = states['models']
            if name in models:
                state = models[name]
            elif mode == 'initialize' and len(models) == 1:
                state = next(iter(models.values()))
            else:
                raise ValueError(f'Checkpoint contains no state for model {name!r}')
            retain = self.record.get('retain') if mode == 'initialize' else None
            model = components.create(name, Model, mode=mode, state=deepcopy(state), retain=retain)
            if model.initialization_report is not None:
                self.log('model_initialized', component=name, **model.initialization_report)
        self._model_name = name
        return model

    def _models(self, model_state, model_states, model_name):
        if model_state is not None and model_states is None:
            name = model_name if model_name is not None else getattr(self, '_model_name', 'model')
            return {name: model_state}
        if model_states is not None and model_state is None and model_name is None:
            return model_states
        raise ValueError('supply model_state (optionally model_name) or a named model_states mapping')

    def _validate_training_state(self, states):
        trainer = getattr(self, '_trainer', None)
        if not isinstance(trainer, Trainer):
            return
        components = self._training_components
        joint_check = type(trainer).validate_restored_checkpoint is not Trainer.validate_restored_checkpoint
        models = {}
        for name, state in states['models'].items():
            try:
                model = components.validate_model_state(name, deepcopy(state) if joint_check else state)
                if joint_check:
                    if model is None:
                        model = components.create(name, Model, mode='restore', state=state)
                    models[name] = model
            except Exception as exc:
                raise ExperimentError('invalid_checkpoint', f'Cannot publish model {name!r}: {exc}',
                                      component=name) from exc
        try:
            trainer.validate_checkpoint(states['training'], states['progress'])
            if joint_check:
                trainer.validate_restored_checkpoint(models, states['training'], states['progress'])
            if trainer.supports_resume:
                trainer.validate_transform_resume(components, states['training'])
        except Exception as exc:
            raise ExperimentError('invalid_checkpoint', f'Cannot publish Trainer state: {exc}',
                                  component='trainer') from exc

    def start_training(self, model_state=None, training_state=None, progress=None, *,
                       model_name=None, model_states=None):
        models = self._models(model_state, model_states, model_name)
        data = encode_states(models, training_state, progress)
        states = decode_states(data)
        details = {'stage': 'train', 'progress': deepcopy(states['progress']), 'model_names': sorted(states['models']),
                   'source_artifact': self.record.get('input_checkpoint_artifact'),
                   'dataset_versions': self._dataset_versions(),
                   'states_sha256': hashlib.sha256(data).hexdigest(), 'states_size': len(data)}
        self._validate_training_state(states)
        with self.store.artifacts.stage(self.run_id, 'start_state', {'states': data}, details=details) as publish, \
                self.store.transaction(write=True) as db:
            record = self.store.run(db, self.run_id)
            if record['stages'].get('train') != 'pending':
                raise ExperimentError('invalid_request', 'Training is not awaiting its start state', run_id=self.run_id)
            artifact = publish(db)
            self.store.event(db, self.run_id, 'start_state_saved', {'artifact_id': artifact, **details})
            self.store.stage(db, self.run_id, 'train', 'running')
            self.store.artifacts.release(db, self.run_id)
        with self._initial_state_lock:
            self._initial_state_cache = None
            self._initial_restore_open = False

    def add(self, *, generated=None, **record):
        """Durably record one process's actual use of input data."""
        with self.store.transaction(write=True) as db:
            run = self.store.run(db, self.run_id)
            existing = None
            if generated is not None or not _training_open(run):
                existing = db.execute('SELECT * FROM dataset_usage WHERE run_id=? AND usage_id=?',
                                      (self.run_id, record.get('usage_id'))).fetchone()
                if existing is None and not _training_open(run):
                    _require_training_open(run)
            references = None if generated is None else usage.generated_references(
                self.store.root, run, record.get('dataset_version'), record.get('sample_ids'), generated,
                previous=existing,
            )
            return usage.add(db, self.run_id, generated_references=references, **record)

    def verify_usage(self, usage_range, *, db=None):
        """Confirm all process positions required by the task are durably present."""
        if usage_range is None:
            raise TrainingUsageError('invalid_request', 'Training result is missing its actual usage range')
        if db is None:
            with self.store.transaction() as connection:
                return self.verify_usage(usage_range, db=connection)
        missing = usage.missing(db, self.run_id, usage_range, final=True)
        if missing:
            raise TrainingUsageError('invalid_request', 'Incomplete training usage', missing=missing, usage_range=usage_range)

    def verified_training_checkpoints(self, result):
        """Validate concrete publications declared in a successful Trainer report."""
        verified = {}
        for field in ('required_checkpoint', 'checkpoint'):
            checkpoint = result.get(field)
            if checkpoint is None:
                continue
            if not isinstance(checkpoint, str) or not checkpoint:
                raise ExperimentError('invalid_checkpoint', 'Trainer must report a concrete checkpoint ID', field=field)
            if checkpoint in verified:
                continue
            with self.store.transaction() as db:
                item = self.store.artifacts.get(db, checkpoint)
                if field == 'required_checkpoint' and item['run_id'] != self.run_id:
                    raise ExperimentError('invalid_checkpoint', 'Required checkpoint belongs to a different run',
                                          checkpoint_id=checkpoint, run_id=self.run_id)
                events = db.execute(
                    "SELECT payload FROM events WHERE run_id=? AND kind='checkpoint' AND json_valid(payload) "
                    "AND json_extract(payload,'$.checkpoint_id')=?", (item['run_id'], checkpoint),
                ).fetchall()
                publication = json.loads(events[0]['payload']) if len(events) == 1 else {}
                expected = {'checkpoint_id': checkpoint, **item['details']}
                if json_bytes({key: publication[key] for key in expected if key in publication}) != json_bytes(expected):
                    raise ExperimentError('invalid_checkpoint', 'Checkpoint has no matching publication',
                                          checkpoint_id=checkpoint)
                states = self.store.artifacts.validate(db, item)
                producer = self.store.run(db, item['run_id']) if item['run_id'] != self.run_id else None
            if producer is None:
                self._validate_training_state(states)
            else:
                self._validate_selected_model_state(producer, states['models'])
            verified[checkpoint] = item
        return verified

    def _validate_selected_model_state(self, producer, states):
        from . import replay
        from .checkpoint_model import restored_models
        from .config import Components

        manifest, config = replay.accepted_replay(self.store.root, producer)
        root = self._training_components.root
        source_id = manifest['source_id']
        if self._worker_tree is not None and replay.source_id_for_tree(self.store.root, self._worker_tree) == source_id:
            components = Components(config, root, source_id=source_id)
            for name, state in states.items():
                components.validate_model_state(name, state)
        else:
            tree = replay.restore_source(self.store.root, source_id)
            definitions = {name: config['components'][name] for name in states}
            with restored_models(tree, source_id, definitions, states, root=root, store=self.store.root):
                pass

    def evaluation_received(self, evaluation_id, *, progress, source_run=None):
        """Report when the Trainer observed a completed evaluation."""
        return self._record_evaluation_progress('trainer_evaluation_received', evaluation_id, progress, source_run)

    def evaluation_applied(self, evaluation_id, *, progress, source_run=None):
        """Report when the Trainer used a previously received evaluation."""
        return self._record_evaluation_progress('trainer_evaluation_applied', evaluation_id, progress, source_run)

    def _record_evaluation_progress(self, kind, evaluation_id, progress, source_run):
        source = self.run_id if source_run is None else source_run
        if not isinstance(progress, dict):
            raise ExperimentError('invalid_request', 'Trainer progress must be a mapping', field='progress')
        progress = json.loads(json_bytes(progress))
        with self.store.transaction(write=True) as db:
            completed = _evaluation_completion(db, source, evaluation_id)
            prior = _evaluation_progress(db, self.run_id, kind, source, evaluation_id)
            data = {'source_run': source, 'evaluation_id': evaluation_id,
                    'completion_event': completed, 'progress': progress}
            if prior is not None:
                stored = json.loads(prior['payload'])
                fields = [key for key, value in data.items() if json_bytes(stored.get(key)) != json_bytes(value)]
                if fields:
                    raise ExperimentError('invalid_request', 'Conflicting Trainer evaluation progress',
                                          evaluation_id=evaluation_id, fields=fields)
                return prior['id']
            _require_training_open(self.store.run(db, self.run_id))
            if kind == 'trainer_evaluation_applied' and _evaluation_progress(
                    db, self.run_id, 'trainer_evaluation_received', source, evaluation_id) is None:
                raise ExperimentError('invalid_request', 'Trainer has not reported receiving this evaluation',
                                      source_run=source, evaluation_id=evaluation_id)
            return self.store.event(db, self.run_id, kind, data)

    def _candidate(self, db, run, request_id, args):
        # Reserve an ID even when the requested usage range is still incomplete.
        scope = 'checkpoint-proposal:' + self.run_id
        try:
            candidate = self.store.request(db, request_id, 'save', args, scope=scope)
        except ExperimentError as exc:
            original = exc.details.get('original_args')
            if original is not None:
                exc.details['fields'] = [key for key in sorted(args.keys() | original.keys())
                                         if key not in args or key not in original
                                         or json_bytes(args[key]) != json_bytes(original[key])]
            raise
        if candidate is None:
            _require_training_open(run)
            candidate = self.store.artifacts.allocate_checkpoint_id(db, self.run_id)
            self.store.receipt(db, request_id, 'save', args, candidate, scope=scope)
        return candidate

    def _failed_checkpoint(self, db, info):
        failure = db.execute(
            "SELECT payload FROM events WHERE run_id=? AND kind='checkpoint_failed' "
            "AND json_extract(payload,'$.checkpoint_id')=? AND json_extract(payload,'$.accepted')=1 "
            "ORDER BY id DESC LIMIT 1", (self.run_id, info['checkpoint_id']),
        ).fetchone()
        if failure:
            failure = json.loads(failure[0])
            if failure.get('usage_error'):
                return TrainingUsageError(**failure['usage_error'])
            if 'os_error' in failure:
                error = failure['os_error']
                if isinstance(error['errno'], int) and error['message'] is not None:
                    return OSError(error['errno'], error['message'], error['filename'])
                return OSError(failure['reason'])
            if 'state_error' in failure:
                error = failure['state_error']
                return ExperimentError(error['code'], error['message'], **error['details'], **info)
            return ExperimentError('checkpoint_failed', failure['reason'], **info)
        return None

    def _join_checkpoint(self, attempts, info, args, scope):
        # Wait without holding SQLite. A live caller returns only after committing
        # its receipt or failure. A dead caller leaves its accepted attempt here.
        try:
            checkpoint_writes.in_progress(self.store.root, {'id': self.run_id, 'pending_checkpoints': attempts}, wait=True)
        except OSError:
            # A settled owner may already have removed its marker. Check the
            # persisted outcome before deciding whether liveness is unknown.
            pass
        with self.store.transaction(write=True) as db:
            result = self.store.request(db, info['request_id'], 'save', args, scope=scope)
            if result is not None:
                return result
            checkpoint_writes.abandon(self.store, db, self.store.run(db, self.run_id), attempts=attempts)
            failure = self._failed_checkpoint(db, info)
        if failure is None:
            raise ExperimentError('invalid_request', 'Accepted checkpoint has no recorded outcome', **info)
        raise failure

    def _previous_identical(self, db, data, details, order):
        previous = self.store.artifacts.last_checkpoint(db, self.run_id)
        if not previous or previous['checkpoint_state'] != 'retained' or previous['order'] != order:
            return None
        if previous['details'] != details or previous['files']['states']['sha256'] != hashlib.sha256(data).hexdigest():
            return None
        try:
            self.store.artifacts.validate(db, previous)
        except (ExperimentError, ValueError, TypeError):
            return None
        return previous['id']

    def save_checkpoint(self, *, training_state, progress, usage_range, model_state=None, model_states=None,
                        model_name=None, order=None, request_id=None, score=None, metric=None, reuse_identical=False):
        """Publish the state and its exact usage boundary in one transaction."""
        if score is not None and (isinstance(score, bool) or not math.isfinite(score)):
            raise ValueError('checkpoint score must be a finite number')
        models = self._models(model_state, model_states, model_name)
        data = encode_states(models, training_state, progress)
        states = decode_states(data)
        order = _training_order(states['progress'], order)
        # Freeze metadata now. Later updates by a trainer must not enlarge the
        # usage range while this request waits for a concurrent writer.
        details = json.loads(json_bytes({'progress': states['progress'], 'usage_range': usage_range, 'score': score,
                                         'metric': metric, 'model_names': sorted(states['models'])}))
        args = None
        if request_id is not None:
            args = {'model_state': {name: _digest(value) for name, value in states['models'].items()},
                    'training_state': _digest(states['training']), 'order': order,
                    'reuse_identical': reuse_identical, **details}
        scope = 'checkpoint-result:' + self.run_id
        versions_scope = 'checkpoint-versions:' + self.run_id

        def identical(db):
            if reuse_identical:
                previous = self._previous_identical(db, data, details, order)
                if previous is not None:
                    self.store.receipt(db, request_id, 'save', args, previous, scope=scope)
                return previous
            return None

        with ExitStack() as locks:
            with self.store.transaction(write=True) as db:
                run = self.store.run(db, self.run_id)
                candidate = self._candidate(db, run, request_id, args)
                info = {'checkpoint_id': candidate, 'request_id': request_id, 'progress': details['progress']}
                published = self.store.request(db, request_id, 'save', args, scope=scope)
                if published is not None:
                    return published
                pending = run.get('pending_checkpoints', {})
                same = {key: value for key, value in pending.items() if value['checkpoint_id'] == candidate}
                if not same:
                    if not _training_open(run):
                        failure = self._failed_checkpoint(db, info)
                        if failure is not None:
                            raise failure
                        _require_training_open(run)
                    # A retry must keep the original run bindings even if a
                    # different Dataset component has opened since acceptance.
                    versions = self.store.request(db, request_id, 'save', args, scope=versions_scope)
                    details['dataset_versions'] = (versions if versions is not None else
                                                   {**run.get('versions', {}), **run.get('dataset_versions', {})})
                    published = identical(db)
                    if published is not None:
                        return published
                    missing = usage.missing(db, self.run_id, details['usage_range'])
                    if missing:
                        error = TrainingUsageError('invalid_request', 'Checkpoint is missing training usage',
                                                   missing=missing, usage_range=details['usage_range'])
                        self.store.event(db, self.run_id, 'checkpoint_failed',
                                         {**info, 'reason': str(error), 'accepted': False})
                    else:
                        writer = locks.enter_context(checkpoint_writes.writer(self.store.root, self.run_id))
                        self.store.on_rollback(db, writer.finish)
                        attempt = writer.id
                        info.update(attempt_id=attempt, writer=writer.owner)
                        pending[attempt] = info
                        if versions is None:
                            self.store.receipt(db, request_id, 'save', args, details['dataset_versions'],
                                               scope=versions_scope)
                        self.store.update_run(db, self.run_id, pending_checkpoints=pending)
                        self.store.event(db, self.run_id, 'checkpoint_save_accepted', info)
            if same:
                return self._join_checkpoint(same, info, args, scope)
            if missing:
                raise error

            # This accepted attempt can finish even after training stops. Other
            # processes can report usage during file I/O and stage finalization.
            try:
                self._validate_training_state(states)
                with self.store.artifacts.stage(self.run_id, 'checkpoint', {'states': data}, details=details,
                                                order=order, artifact_id=candidate, checkpoint_attempt=attempt) as publish, \
                        self.store.transaction(write=True) as db:
                    checkpoint = self.store.request(db, request_id, 'save', args, scope=scope) or identical(db)
                    if checkpoint is None:
                        checkpoint = publish(db)
                        usage.commit(db, self.run_id, checkpoint, details['usage_range'])
                        self.store.event(db, self.run_id, 'checkpoint',
                                         {'checkpoint_id': checkpoint, 'attempt_id': attempt, **details})
                        self.store.receipt(db, request_id, 'save', args, checkpoint, scope=scope)
                    if not self._settle_checkpoint(db, attempt):
                        raise ExperimentError('checkpoint_outcome_unknown', 'Checkpoint attempt no longer owns its publication',
                                              checkpoint_id=candidate, attempt_id=attempt)
                writer.finish()
                return checkpoint
            except Exception as exc:
                with self.store.transaction(write=True) as db:
                    committed = self.store.request(db, request_id, 'save', args, scope=scope)
                    if committed is None and self._settle_checkpoint(db, attempt):
                        failure = {**info, 'accepted': True, 'reason': str(exc)}
                        if isinstance(exc, OSError):
                            failure['os_error'] = {
                                'errno': exc.errno if isinstance(exc.errno, int) else None,
                                'message': str(exc.strerror) if exc.strerror is not None else None,
                                'filename': str(exc.filename) if exc.filename is not None else None,
                            }
                        elif isinstance(exc, TrainingUsageError):
                            failure['usage_error'] = dict(code=exc.code, message=exc.message, **exc.details)
                        elif isinstance(exc, ExperimentError) and exc.code == 'invalid_checkpoint':
                            failure['state_error'] = exc.as_dict()
                        self.store.event(db, self.run_id, 'checkpoint_failed', failure)
                writer.finish()
                if committed is not None:
                    return committed
                raise

    def _settle_checkpoint(self, db, attempt):
        pending = self.store.run(db, self.run_id).get('pending_checkpoints', {})
        if pending.pop(attempt, None) is None:
            return False
        self.store.update_run(db, self.run_id, pending_checkpoints=pending)
        return True

    def checkpoint_lineage(self, *, run=None, include_siblings=False):
        """Return checkpoint facts with concrete full-state resume relations."""
        path = []
        boundary = None
        seen = set()
        with self.store.transaction() as db:
            def segment(record, boundary, on_path):
                owner = record['id']
                items = [item for item in self.store.artifacts.list(db, owner) if item['kind'] == 'checkpoint']
                return {'run_id': owner, 'branch': record['branch'], 'boundary': boundary,
                        'on_resume_path': on_path, 'resume_from': record.get('resume_from'),
                        'resume_checkpoint': record.get('resume_checkpoint'), 'checkpoints': items}

            owner = run or self.run_id
            while owner:
                if owner in seen:
                    raise ExperimentError('invalid_request', 'Cycle in checkpoint lineage', run_id=owner)
                seen.add(owner)
                record = self.store.run(db, owner)
                if boundary and boundary['run_id'] != owner:
                    raise ExperimentError('invalid_request', 'Checkpoint lineage has a different owner', run_id=owner)
                path.append(segment(record, boundary, True))
                owner = record.get('resume_from')
                if owner:
                    point = record.get('resume_checkpoint') or record['initial_checkpoint']
                    boundary = self.store.artifacts.get(db, point)
                    if boundary['kind'] not in ('checkpoint', 'start_state'):
                        raise ExperimentError('invalid_request', 'Invalid checkpoint lineage boundary', artifact_id=point)
            if include_siblings:
                # Follow explicit continuation links from the earliest ancestor.
                # A Trainer decides whether any off-path run shares useful history.
                related = db.execute('''
                    WITH RECURSIVE family(id) AS (
                        SELECT ?
                        UNION
                        SELECT r.id FROM runs r JOIN family f
                          ON json_valid(r.record) AND json_extract(r.record,'$.resume_from')=f.id
                         AND json_extract(r.record,'$.mode')='resume'
                    )
                    SELECT r.id FROM runs r JOIN family USING(id) ORDER BY r.rowid
                ''', (path[-1]['run_id'],))
                path.extend(segment(self.store.run(db, row[0]), None, False)
                            for row in related if row[0] not in seen)
        return path

    def best_checkpoint(self, *, direction='max', run=None, metric=None, include_siblings=False):
        """Return the first retained, usable point in the Trainer's ranking."""
        path = self.checkpoint_lineage(run=run, include_siblings=include_siblings)
        rank = getattr(getattr(self, '_trainer', None), 'rank_checkpoint_candidates',
                       Trainer.rank_checkpoint_candidates)
        ranked = rank(path, direction=direction, metric=metric)
        available = {point['id'] for segment in path for point in segment['checkpoints']}
        with self.store.transaction() as db:
            for candidate in ranked:
                if candidate['id'] not in available:
                    raise ExperimentError('invalid_request', 'Trainer selected an unrelated checkpoint',
                                          checkpoint_id=candidate['id'])
                try:
                    item = self.store.artifacts.resolve(db, candidate['id'])
                except ExperimentError:
                    continue
                return item['id'], item['details']['score']
        return None
