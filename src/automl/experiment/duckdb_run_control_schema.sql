CREATE TABLE run_control_operations (
  id BIGINT PRIMARY KEY CHECK (id >= 1),
  run_id BIGINT NOT NULL REFERENCES runs(id),
  request_id VARCHAR NOT NULL UNIQUE REFERENCES requests(request_id),
  operation VARCHAR NOT NULL CHECK (operation IN ('recover_run', 'protect_checkpoints', 'release_protection'))
);

CREATE TABLE checkpoint_protections (
  run_id BIGINT NOT NULL REFERENCES runs(id),
  checkpoint_id BIGINT NOT NULL REFERENCES checkpoints(id),
  operation_id BIGINT NOT NULL REFERENCES run_control_operations(id),
  PRIMARY KEY (run_id, checkpoint_id)
);

CREATE TABLE continuation_reservations (
  run_id BIGINT PRIMARY KEY REFERENCES runs(id),
  checkpoint_id BIGINT NOT NULL UNIQUE REFERENCES checkpoints(id),
  operation_id BIGINT NOT NULL REFERENCES run_control_operations(id)
);

INSERT INTO store_ids VALUES ('run_control_operations', 0);
