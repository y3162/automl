# store.sqlite の表定義

## 表定義

`store.sqlite` の `user_version` は初回公開時は 2、管理操作の受理後は 3 である。`application_id` は `1095584817`（文字 `AML1`）である。符号化は UTF-8 にする。接続ごとに `PRAGMA foreign_keys = ON` を先に実行する。新しいファイルでは、表を作る前に符号化を定め、作成トランザクションで `application_id`、`user_version`、`project` の一行を書く。

version 3 では、管理操作を初めて受理するトランザクションで [管理操作の DDL](../../src/automl/experiment/run_control_schema.sql) を追加する。`run_control_operations` は実行、操作、要求 ID を追記順の整数で結び付ける。監査に使う応答と引数は `requests` に保持する。`checkpoint_protections` と `continuation_reservations` は管理操作が設定した保護または占有を指し、対応する解除の受理時に現在の行を取り除く。受理済みの管理操作と元の実行・保存点は履歴に残る。

表は `STRICT` とし、参照整合性、呼び出しの観測結果、ページ取得に使う索引を以下の DDL で定める。外部キーは即時に検査し、`ON DELETE RESTRICT` にする。store が割り当てる整数 ID と版の `commit_order` は `INTEGER PRIMARY KEY AUTOINCREMENT` であり、1 以上である。確定済みの番号は再利用せず、ロールバックした番号は再利用できる。

文字列の語彙、空文字、ダイジェストの形、時刻の形、JSON の形は実装が検査する。この版が書く閉集合の符号以外は `invalid_request` で拒否し、そのトランザクションの行は残さない。`detail` は英語で、対象と規則が分かる一文である。既に保存されている未知の符号は、読み取りではそのまま返す。その符号を分類しないと進めない操作は `invalid_request` で拒否し、行は変えない。`wait` は、終端かどうか判断できない状態では待たずに拒否する。分割、部品名、版 ID、サンプル ID、要求 ID、ログ名は、空でない任意の文字列である。

欠席は SQL の `NULL` で表し、空文字は使わない。JSON 列の省略と、渡された JSON の `null` は区別する。公開結果では、省略された JSON 列はキーごと省き、明示の JSON `null` はキーに `null` を入れる。要求の引数と結果、部品の設定、使用の再現条件、測定の値、集計の値は `NULL` にしない。設定と再現条件が無ければ `{}` にする。引数、結果、部品の設定は JSON オブジェクトである。それ以外の JSON 列は任意の JSON 値でよい。

JSON は UTF-8 で、オブジェクトのキーを Unicode のコードポイント順に並べ、配列の順序を保つ。構文に空白を加えない。文字列の二重引用符とバックスラッシュはエスケープする。制御文字 U+0000〜U+001F には `\b`、`\t`、`\n`、`\f`、`\r` のうち対応するものを使い、残りは小文字の十六進数字で `\u00xx` とする。その他の文字は UTF-8 のまま記録する。整数は先頭のゼロを省いた十進数とし、負の値にだけ負号を付ける。

有限の非零の浮動小数は、絶対値を表す十進数のうち、最近接偶数丸めで元の倍精度値に戻る最小有効桁数の候補を使う。その中で元の値との絶対差が最小の候補を採用し、差が等しければ係数の末尾が偶数の候補を採用する。この十進数を、末尾にゼロのない正の整数係数と 10 の整数乗で表す。

表記は、その十進数の固定小数点表記と、整数係数に小文字の `e` と指数を連結した表記の短い方とする。固定小数点表記には小数点前が空なら `0`、整数値なら末尾に `.0` を補う。指数は先頭のゼロを省き、負の場合だけ負号を付ける。同じ長さでは固定小数点表記を選ぶ。元の浮動小数が負なら全体の先頭に負号を付ける。例えば `1.2e-99` は `12e-100` となり、`1e0` は `1.0` となる。ゼロの浮動小数は符号を保って `0.0` または `-0.0` とする。再読込と照合では整数の `1` と浮動小数の `1.0` を区別する。

`NaN`、無限大、重複キーは `invalid_request` にする。判断の本文は別のテキスト列に保持する。

実行と段階は進行に応じて更新し、評価呼び出しは結果を確定する。保存点の保持参照 `state_digest` は削除の受理時に解除する。実行の終端時刻、処理系、`execution_environment`、停止要求、段階の理由は空から一度だけ埋める。環境観測は `environment_observations` に追記する。評価段階の入力は `running` への遷移と同じトランザクションで一度だけ埋める。評価呼び出しの `outcome` は、正常復帰か例外を記録する際に `unconfirmed` から一度だけ変更し、`finished_at` と該当する例外の欄を同時に確定する。保存点は、確定時に `original_state_digest` と `state_digest` に同じ値を設定し、削除時に `state_digest` を `NULL` にする。要求の結果 JSON は、その要求を確定するトランザクションの中で完成させてよい。確定後の要求・応答と履歴行は保持する。管理用の保護・占有と回収待ちの現在値は、対応する操作で更新する。

`runs` と `checkpoints`、評価の測定入力と `measurements` は互いに外部キーを持つ。段階と評価の入力は、既に確定した行を指す。測定入力の三列は、一列でも `NULL` だと SQLite は外部キーを検査しない。三列がすべて埋まるかすべて空であるかは実装が検査する。根拠の対象に外部キーは無い。

`blob_collection_queue` は削除を受理した後に処理する回収候補である。保存点の保持参照解除と同じトランザクションでダイジェストを登録する。実体の削除とディレクトリの同期を確認するか、保持参照が残っていると確認したら候補の行を削除する。回収待ちの候補は履歴の参照元や blob の保持参照に含まれない。

```sql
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
```

符号は計画が `train`、`evaluate`、`train_then_evaluate`、段階の種類が `train` と `evaluate`、役割が `data`、`transform`、`model`、`trainer`、`evaluator` である。実行の状態は `accepted`、`running`、`succeeded`、`failed`、`interrupted` である。段階の状態は `pending`、`running`、`succeeded`、`failed`、`interrupted`、`skipped` である。操作名は `start`、`status`、`wait`、`stop`、`read`、`judge`、`delete_checkpoint_state` があり、管理操作では `recover_run`、`protect_checkpoints`、`release_protection` を使う。版の種類は `recipe` と `bytes`、評価入力の種類は `checkpoint`、`prediction`、`measurement`、`evaluation_blob`、版入力の種類は `version` と `corpus`、判断の根拠の種類は `run`、`evaluation`、`checkpoint` である。関係の種類は `continuation` と `initialization` である。

JSON の公開結果では、store が割り当てる ID を `run_id`、`checkpoint_id`、`evaluation_id`、`evaluation_call_id`、`judgment_id`、`log_id`、管理操作の `operation_id` と呼ぶ。順序整数に範囲の `CHECK` は付けない。サンプル参照は、版 ID、サンプル ID、入力番号、入力の中のサンプル ID の四つで一意である。入力の種類が `version` のときだけ、実装はそのサンプルの存在を確認する。

実装で実行する DDL は SQL ファイルに置く。 [schema.sql](../../src/automl/experiment/schema.sql)
