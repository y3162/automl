CREATE TABLE store_metadata (
  singleton BIGINT PRIMARY KEY CHECK (singleton = 1),
  application_id BIGINT NOT NULL,
  schema_version BIGINT NOT NULL
);

CREATE TABLE store_ids (
  table_name VARCHAR PRIMARY KEY,
  last_value BIGINT NOT NULL CHECK (last_value >= 0)
);

INSERT INTO store_ids VALUES
  ('runs', 0),
  ('logs', 0),
  ('checkpoints', 0),
  ('versions', 0),
  ('samples', 0),
  ('sample_inputs', 0),
  ('usages', 0),
  ('evaluations', 0),
  ('evaluation_calls', 0),
  ('measurements', 0),
  ('aggregates', 0),
  ('aggregate_inputs', 0),
  ('evaluation_blobs', 0),
  ('judgments', 0);

CREATE TABLE project (
  singleton BIGINT PRIMARY KEY CHECK (singleton = 1),
  project_id VARCHAR NOT NULL UNIQUE
);

CREATE TABLE requests (
  request_id VARCHAR PRIMARY KEY,
  operation VARCHAR NOT NULL,
  arguments VARCHAR NOT NULL,
  result VARCHAR NOT NULL
);

-- Self references, continuation checkpoints, and stop receipts are checked by the manager.
CREATE TABLE runs (
  id BIGINT PRIMARY KEY CHECK (id >= 1),
  launch_id VARCHAR NOT NULL UNIQUE,
  start_request_id VARCHAR NOT NULL UNIQUE REFERENCES requests(request_id),
  plan VARCHAR NOT NULL,
  state VARCHAR NOT NULL,
  accepted_at VARCHAR NOT NULL,
  finished_at VARCHAR,
  origin_run_id BIGINT,
  link_kind VARCHAR,
  link_checkpoint_id BIGINT,
  source_digest VARCHAR NOT NULL,
  python_implementation VARCHAR,
  python_version VARCHAR,
  execution_environment VARCHAR,
  stop_request_id VARCHAR
);

CREATE TABLE components (
  run_id BIGINT NOT NULL REFERENCES runs(id),
  name VARCHAR NOT NULL,
  role VARCHAR NOT NULL,
  class_name VARCHAR NOT NULL,
  settings VARCHAR NOT NULL,
  PRIMARY KEY (run_id, name)
);

CREATE TABLE packages (
  run_id BIGINT NOT NULL REFERENCES runs(id),
  distribution VARCHAR NOT NULL,
  version VARCHAR NOT NULL,
  PRIMARY KEY (run_id, distribution)
);

CREATE TABLE environment_observations (
  run_id BIGINT NOT NULL REFERENCES runs(id),
  ordinal BIGINT NOT NULL,
  files VARCHAR NOT NULL,
  PRIMARY KEY (run_id, ordinal)
);

CREATE TABLE logs (
  id BIGINT PRIMARY KEY CHECK (id >= 1),
  run_id BIGINT NOT NULL REFERENCES runs(id),
  name VARCHAR NOT NULL,
  digest VARCHAR NOT NULL,
  UNIQUE (run_id, name)
);

CREATE TABLE checkpoints (
  id BIGINT PRIMARY KEY CHECK (id >= 1),
  run_id BIGINT NOT NULL REFERENCES runs(id),
  ordinal BIGINT NOT NULL,
  original_state_digest VARCHAR NOT NULL,
  state_digest VARCHAR,
  progress VARCHAR,
  UNIQUE (run_id, ordinal)
);

CREATE TABLE checkpoint_extents (
  checkpoint_id BIGINT NOT NULL REFERENCES checkpoints(id),
  process BIGINT NOT NULL CHECK (process >= 0),
  end_position BIGINT NOT NULL CHECK (end_position >= 1),
  PRIMARY KEY (checkpoint_id, process)
);

CREATE TABLE blob_collection_queue (
  digest VARCHAR PRIMARY KEY
);

CREATE TABLE versions (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  version_id VARCHAR NOT NULL UNIQUE,
  run_id BIGINT NOT NULL,
  component_name VARCHAR NOT NULL,
  kind VARCHAR NOT NULL,
  recipe VARCHAR,
  criteria VARCHAR,
  FOREIGN KEY (run_id, component_name)
    REFERENCES components(run_id, name)
);

CREATE TABLE version_inputs (
  version_id VARCHAR NOT NULL REFERENCES versions(version_id),
  ordinal BIGINT NOT NULL,
  kind VARCHAR NOT NULL,
  input_version_id VARCHAR REFERENCES versions(version_id),
  corpus_id VARCHAR,
  corpus_digest VARCHAR,
  PRIMARY KEY (version_id, ordinal)
);

CREATE TABLE samples (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  version_id VARCHAR NOT NULL REFERENCES versions(version_id),
  sample_id VARCHAR NOT NULL,
  split VARCHAR NOT NULL,
  digest VARCHAR,
  UNIQUE (version_id, sample_id)
);

CREATE TABLE sample_inputs (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  version_id VARCHAR NOT NULL,
  sample_id VARCHAR NOT NULL,
  input_ordinal BIGINT NOT NULL,
  external_sample_id VARCHAR NOT NULL,
  UNIQUE (version_id, sample_id, input_ordinal, external_sample_id),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id),
  FOREIGN KEY (version_id, input_ordinal)
    REFERENCES version_inputs(version_id, ordinal)
);

CREATE INDEX samples_by_sample_id ON samples (sample_id);
CREATE INDEX sample_inputs_by_sample_id ON sample_inputs (sample_id);

CREATE TABLE usages (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  run_id BIGINT NOT NULL REFERENCES runs(id),
  process BIGINT NOT NULL CHECK (process >= 0),
  position BIGINT NOT NULL CHECK (position >= 1),
  version_id VARCHAR NOT NULL,
  sample_id VARCHAR NOT NULL,
  conditions VARCHAR NOT NULL,
  UNIQUE (run_id, process, position),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id)
);

-- Transactionally maintained from the last use in each process.
CREATE TABLE usage_heads (
  run_id BIGINT NOT NULL,
  process BIGINT NOT NULL,
  position BIGINT NOT NULL,
  PRIMARY KEY (run_id, process),
  FOREIGN KEY (run_id, process, position)
    REFERENCES usages(run_id, process, position)
);

-- The manager checks input references when the stage begins.
CREATE TABLE stages (
  run_id BIGINT NOT NULL REFERENCES runs(id),
  kind VARCHAR NOT NULL,
  state VARCHAR NOT NULL,
  reason VARCHAR,
  input_kind VARCHAR,
  input_checkpoint_id BIGINT,
  input_version_id VARCHAR,
  input_measurement_evaluation_id BIGINT,
  input_measurement_version_id VARCHAR,
  input_measurement_sample_id VARCHAR,
  input_blob_evaluation_id BIGINT,
  input_blob_name VARCHAR,
  PRIMARY KEY (run_id, kind)
);

CREATE TABLE initialization_inputs (
  run_id BIGINT NOT NULL,
  component_name VARCHAR NOT NULL,
  checkpoint_id BIGINT NOT NULL REFERENCES checkpoints(id),
  PRIMARY KEY (run_id, component_name, checkpoint_id),
  FOREIGN KEY (run_id, component_name)
    REFERENCES components(run_id, name)
);

-- The manager checks references to earlier measurements and evaluation blobs.
CREATE TABLE evaluations (
  id BIGINT PRIMARY KEY CHECK (id >= 1),
  run_id BIGINT NOT NULL REFERENCES runs(id),
  ordinal BIGINT NOT NULL,
  input_kind VARCHAR NOT NULL,
  input_checkpoint_id BIGINT REFERENCES checkpoints(id),
  input_version_id VARCHAR REFERENCES versions(version_id),
  input_measurement_evaluation_id BIGINT,
  input_measurement_version_id VARCHAR,
  input_measurement_sample_id VARCHAR,
  input_blob_evaluation_id BIGINT,
  input_blob_name VARCHAR,
  UNIQUE (run_id, ordinal)
);

CREATE TABLE evaluation_calls (
  id BIGINT PRIMARY KEY CHECK (id >= 1),
  run_id BIGINT NOT NULL,
  stage VARCHAR NOT NULL CHECK (stage IN ('train', 'evaluate')),
  component_name VARCHAR NOT NULL,
  started_at VARCHAR NOT NULL,
  finished_at VARCHAR,
  outcome VARCHAR NOT NULL,
  exception_type VARCHAR,
  exception_message VARCHAR,
  FOREIGN KEY (run_id, stage) REFERENCES stages(run_id, kind),
  FOREIGN KEY (run_id, component_name) REFERENCES components(run_id, name),
  CHECK (
    (outcome = 'unconfirmed' AND finished_at IS NULL AND exception_type IS NULL AND exception_message IS NULL)
    OR (outcome = 'returned' AND finished_at IS NOT NULL AND exception_type IS NULL AND exception_message IS NULL)
    OR (outcome = 'raised' AND finished_at IS NOT NULL AND exception_type IS NOT NULL AND exception_message IS NOT NULL)
  )
);

CREATE TABLE measurements (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  evaluation_id BIGINT NOT NULL REFERENCES evaluations(id),
  version_id VARCHAR NOT NULL,
  sample_id VARCHAR NOT NULL,
  value VARCHAR NOT NULL,
  evaluation_call_id BIGINT NOT NULL REFERENCES evaluation_calls(id),
  UNIQUE (evaluation_id, version_id, sample_id),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id)
);

CREATE TABLE aggregates (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  evaluation_id BIGINT NOT NULL REFERENCES evaluations(id),
  ordinal BIGINT NOT NULL,
  value VARCHAR NOT NULL,
  evaluation_call_id BIGINT NOT NULL REFERENCES evaluation_calls(id),
  UNIQUE (evaluation_id, ordinal)
);

CREATE TABLE aggregate_inputs (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  evaluation_id BIGINT NOT NULL,
  ordinal BIGINT NOT NULL,
  measurement_evaluation_id BIGINT NOT NULL,
  version_id VARCHAR NOT NULL,
  sample_id VARCHAR NOT NULL,
  UNIQUE (evaluation_id, ordinal, measurement_evaluation_id, version_id, sample_id),
  FOREIGN KEY (evaluation_id, ordinal)
    REFERENCES aggregates(evaluation_id, ordinal),
  FOREIGN KEY (measurement_evaluation_id, version_id, sample_id)
    REFERENCES measurements(evaluation_id, version_id, sample_id)
);

CREATE TABLE evaluation_blobs (
  commit_order BIGINT PRIMARY KEY CHECK (commit_order >= 1),
  evaluation_id BIGINT NOT NULL REFERENCES evaluations(id),
  name VARCHAR NOT NULL,
  digest VARCHAR NOT NULL,
  evaluation_call_id BIGINT NOT NULL REFERENCES evaluation_calls(id),
  UNIQUE (evaluation_id, name)
);

-- The manager checks the previous judgment for a correction.
CREATE TABLE judgments (
  id BIGINT PRIMARY KEY CHECK (id >= 1),
  body VARCHAR NOT NULL,
  corrects_id BIGINT,
  request_id VARCHAR NOT NULL UNIQUE REFERENCES requests(request_id)
);

CREATE TABLE judgment_evidence (
  judgment_id BIGINT NOT NULL REFERENCES judgments(id),
  kind VARCHAR NOT NULL,
  target_id BIGINT NOT NULL,
  PRIMARY KEY (judgment_id, kind, target_id)
);
