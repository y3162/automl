CREATE TABLE run_control_operations (
  id INTEGER PRIMARY KEY AUTOINCREMENT CHECK (id >= 1),
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  request_id TEXT NOT NULL UNIQUE REFERENCES requests(request_id) ON DELETE RESTRICT,
  operation TEXT NOT NULL CHECK (operation IN ('recover_run', 'protect_checkpoints', 'release_protection'))
) STRICT;

CREATE TABLE checkpoint_protections (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id) ON DELETE RESTRICT,
  operation_id INTEGER NOT NULL REFERENCES run_control_operations(id) ON DELETE RESTRICT,
  PRIMARY KEY (run_id, checkpoint_id)
) STRICT;

CREATE TABLE continuation_reservations (
  run_id INTEGER PRIMARY KEY REFERENCES runs(id) ON DELETE RESTRICT,
  checkpoint_id INTEGER NOT NULL UNIQUE REFERENCES checkpoints(id) ON DELETE RESTRICT,
  operation_id INTEGER NOT NULL REFERENCES run_control_operations(id) ON DELETE RESTRICT
) STRICT;

CREATE INDEX run_control_by_run ON run_control_operations (run_id, id);
CREATE INDEX checkpoint_protections_by_checkpoint ON checkpoint_protections (checkpoint_id, run_id);
