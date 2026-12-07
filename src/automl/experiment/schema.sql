PRAGMA foreign_keys = ON;
PRAGMA encoding = 'UTF-8';

CREATE TABLE project (
  singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
  project_id TEXT NOT NULL UNIQUE
) STRICT;

CREATE TABLE requests (
  request_id TEXT PRIMARY KEY,
  operation TEXT NOT NULL,
  arguments TEXT NOT NULL,
  result TEXT NOT NULL
) STRICT;

CREATE TABLE runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id >= 1),
  launch_id TEXT NOT NULL UNIQUE,
  start_request_id TEXT NOT NULL UNIQUE REFERENCES requests(request_id) ON DELETE RESTRICT,
  plan TEXT NOT NULL,
  state TEXT NOT NULL,
  accepted_at TEXT NOT NULL,
  finished_at TEXT,
  origin_run_id INTEGER REFERENCES runs(id) ON DELETE RESTRICT,
  link_kind TEXT,
  link_checkpoint_id INTEGER REFERENCES checkpoints(id) ON DELETE RESTRICT,
  source_digest TEXT NOT NULL,
  python_implementation TEXT,
  python_version TEXT,
  execution_environment TEXT,
  stop_request_id TEXT REFERENCES requests(request_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE stages (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  kind TEXT NOT NULL,
  state TEXT NOT NULL,
  reason TEXT,
  input_kind TEXT,
  input_checkpoint_id INTEGER REFERENCES checkpoints(id) ON DELETE RESTRICT,
  input_version_id TEXT REFERENCES versions(version_id) ON DELETE RESTRICT,
  input_measurement_evaluation_id INTEGER,
  input_measurement_version_id TEXT,
  input_measurement_sample_id TEXT,
  input_blob_evaluation_id INTEGER,
  input_blob_name TEXT,
  PRIMARY KEY (run_id, kind),
  FOREIGN KEY (
    input_measurement_evaluation_id,
    input_measurement_version_id,
    input_measurement_sample_id
  ) REFERENCES measurements(evaluation_id, version_id, sample_id) ON DELETE RESTRICT,
  FOREIGN KEY (input_blob_evaluation_id, input_blob_name)
    REFERENCES evaluation_blobs(evaluation_id, name) ON DELETE RESTRICT
) STRICT;

CREATE TABLE components (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  name TEXT NOT NULL,
  role TEXT NOT NULL,
  class_name TEXT NOT NULL,
  settings TEXT NOT NULL,
  PRIMARY KEY (run_id, name)
) STRICT;

CREATE TABLE initialization_inputs (
  run_id INTEGER NOT NULL,
  component_name TEXT NOT NULL,
  checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id) ON DELETE RESTRICT,
  PRIMARY KEY (run_id, component_name, checkpoint_id),
  FOREIGN KEY (run_id, component_name)
    REFERENCES components(run_id, name) ON DELETE RESTRICT
) STRICT;

CREATE TABLE packages (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  distribution TEXT NOT NULL,
  version TEXT NOT NULL,
  PRIMARY KEY (run_id, distribution)
) STRICT;

CREATE TABLE environment_observations (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  ordinal INTEGER NOT NULL,
  files TEXT NOT NULL,
  PRIMARY KEY (run_id, ordinal)
) STRICT;

CREATE TABLE logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id >= 1),
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  name TEXT NOT NULL,
  digest TEXT NOT NULL,
  UNIQUE (run_id, name)
) STRICT;

CREATE TABLE checkpoints (
  id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id >= 1),
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  ordinal INTEGER NOT NULL,
  original_state_digest TEXT NOT NULL,
  state_digest TEXT,
  progress TEXT,
  UNIQUE (run_id, ordinal)
) STRICT;

CREATE TABLE checkpoint_extents (
  checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id) ON DELETE RESTRICT,
  process INTEGER NOT NULL CHECK (process >= 0),
  end_position INTEGER NOT NULL CHECK (end_position >= 1),
  PRIMARY KEY (checkpoint_id, process)
) STRICT;

CREATE TABLE blob_collection_queue (
  digest TEXT PRIMARY KEY
) STRICT;

CREATE TABLE versions (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  version_id TEXT NOT NULL UNIQUE,
  run_id INTEGER NOT NULL,
  component_name TEXT NOT NULL,
  kind TEXT NOT NULL,
  recipe TEXT,
  criteria TEXT,
  FOREIGN KEY (run_id, component_name)
    REFERENCES components(run_id, name) ON DELETE RESTRICT
) STRICT;

CREATE TABLE version_inputs (
  version_id TEXT NOT NULL REFERENCES versions(version_id) ON DELETE RESTRICT,
  ordinal INTEGER NOT NULL,
  kind TEXT NOT NULL,
  input_version_id TEXT REFERENCES versions(version_id) ON DELETE RESTRICT,
  corpus_id TEXT,
  corpus_digest TEXT,
  PRIMARY KEY (version_id, ordinal)
) STRICT;

CREATE TABLE samples (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  version_id TEXT NOT NULL REFERENCES versions(version_id) ON DELETE RESTRICT,
  sample_id TEXT NOT NULL,
  split TEXT NOT NULL,
  digest TEXT,
  UNIQUE (version_id, sample_id)
) STRICT;

CREATE TABLE sample_inputs (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  input_ordinal INTEGER NOT NULL,
  external_sample_id TEXT NOT NULL,
  UNIQUE (version_id, sample_id, input_ordinal, external_sample_id),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id) ON DELETE RESTRICT,
  FOREIGN KEY (version_id, input_ordinal)
    REFERENCES version_inputs(version_id, ordinal) ON DELETE RESTRICT
) STRICT;

CREATE TABLE usages (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  process INTEGER NOT NULL CHECK (process >= 0),
  position INTEGER NOT NULL CHECK (position >= 1),
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  conditions TEXT NOT NULL,
  UNIQUE (run_id, process, position),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE evaluations (
  id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id >= 1),
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  ordinal INTEGER NOT NULL,
  input_kind TEXT NOT NULL,
  input_checkpoint_id INTEGER REFERENCES checkpoints(id) ON DELETE RESTRICT,
  input_version_id TEXT REFERENCES versions(version_id) ON DELETE RESTRICT,
  input_measurement_evaluation_id INTEGER,
  input_measurement_version_id TEXT,
  input_measurement_sample_id TEXT,
  input_blob_evaluation_id INTEGER,
  input_blob_name TEXT,
  UNIQUE (run_id, ordinal),
  FOREIGN KEY (
    input_measurement_evaluation_id,
    input_measurement_version_id,
    input_measurement_sample_id
  ) REFERENCES measurements(evaluation_id, version_id, sample_id) ON DELETE RESTRICT,
  FOREIGN KEY (input_blob_evaluation_id, input_blob_name)
    REFERENCES evaluation_blobs(evaluation_id, name) ON DELETE RESTRICT
) STRICT;

CREATE TABLE evaluation_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id >= 1),
  run_id INTEGER NOT NULL,
  stage TEXT NOT NULL CHECK (stage IN ('train', 'evaluate')),
  component_name TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  outcome TEXT NOT NULL,
  exception_type TEXT,
  exception_message TEXT,
  FOREIGN KEY (run_id, stage) REFERENCES stages(run_id, kind) ON DELETE RESTRICT,
  FOREIGN KEY (run_id, component_name) REFERENCES components(run_id, name) ON DELETE RESTRICT,
  CHECK (
    (outcome = 'unconfirmed' AND finished_at IS NULL AND exception_type IS NULL AND exception_message IS NULL)
    OR (outcome = 'returned' AND finished_at IS NOT NULL AND exception_type IS NULL AND exception_message IS NULL)
    OR (outcome = 'raised' AND finished_at IS NOT NULL AND exception_type IS NOT NULL AND exception_message IS NOT NULL)
  )
) STRICT;

CREATE INDEX evaluation_calls_by_run ON evaluation_calls (run_id, id);

CREATE TABLE measurements (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  evaluation_id INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE RESTRICT,
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  value TEXT NOT NULL,
  evaluation_call_id INTEGER NOT NULL REFERENCES evaluation_calls(id) ON DELETE RESTRICT,
  UNIQUE (evaluation_id, version_id, sample_id),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE aggregates (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  evaluation_id INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE RESTRICT,
  ordinal INTEGER NOT NULL,
  value TEXT NOT NULL,
  evaluation_call_id INTEGER NOT NULL REFERENCES evaluation_calls(id) ON DELETE RESTRICT,
  UNIQUE (evaluation_id, ordinal)
) STRICT;

CREATE TABLE aggregate_inputs (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  evaluation_id INTEGER NOT NULL,
  ordinal INTEGER NOT NULL,
  measurement_evaluation_id INTEGER NOT NULL,
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  UNIQUE (evaluation_id, ordinal, measurement_evaluation_id, version_id, sample_id),
  FOREIGN KEY (evaluation_id, ordinal)
    REFERENCES aggregates(evaluation_id, ordinal) ON DELETE RESTRICT,
  FOREIGN KEY (measurement_evaluation_id, version_id, sample_id)
    REFERENCES measurements(evaluation_id, version_id, sample_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE evaluation_blobs (
  commit_order INTEGER PRIMARY KEY AUTOINCREMENT CHECK (commit_order >= 1),
  evaluation_id INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE RESTRICT,
  name TEXT NOT NULL,
  digest TEXT NOT NULL,
  evaluation_call_id INTEGER NOT NULL REFERENCES evaluation_calls(id) ON DELETE RESTRICT,
  UNIQUE (evaluation_id, name)
) STRICT;

CREATE TABLE judgments (
  id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id >= 1),
  body TEXT NOT NULL,
  corrects_id INTEGER REFERENCES judgments(id) ON DELETE RESTRICT,
  request_id TEXT NOT NULL UNIQUE REFERENCES requests(request_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE judgment_evidence (
  judgment_id INTEGER NOT NULL REFERENCES judgments(id) ON DELETE RESTRICT,
  kind TEXT NOT NULL,
  target_id INTEGER NOT NULL,
  PRIMARY KEY (judgment_id, kind, target_id)
) STRICT;

CREATE INDEX checkpoints_by_run ON checkpoints (run_id, id);
CREATE INDEX evaluations_by_run ON evaluations (run_id, id);
CREATE INDEX logs_by_run ON logs (run_id, id);
CREATE INDEX usages_by_run ON usages (run_id, commit_order);
CREATE INDEX samples_by_version ON samples (version_id, commit_order);
CREATE INDEX sample_inputs_by_sample ON sample_inputs (version_id, sample_id, commit_order);
CREATE INDEX measurements_by_evaluation ON measurements (evaluation_id, commit_order);
CREATE INDEX aggregates_by_evaluation ON aggregates (evaluation_id, commit_order);
CREATE INDEX aggregate_inputs_by_aggregate ON aggregate_inputs (evaluation_id, ordinal, commit_order);
CREATE INDEX evaluation_blobs_by_evaluation ON evaluation_blobs (evaluation_id, commit_order);

PRAGMA application_id = 1095584817;
PRAGMA user_version = 2;
