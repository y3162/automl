# store.sqlite の表定義

## 表定義

`store.sqlite` の `user_version` は 1、`application_id` は `1095584817`（文字 `AML1`）である。符号化は UTF-8 にする。接続ごとに `PRAGMA foreign_keys = ON` を先に実行する。新しいファイルでは、表を作る前に符号化を定め、作成トランザクションで `application_id`、`user_version`、`project` の一行を書く。

列の `DEFAULT`、ビュー、トリガ、検索用の索引は置かない。語彙を並べた `CHECK`、語彙表、状態名を条件にした部分索引は作らない。外部キーは即時に検査し、`ON DELETE RESTRICT` にする。store が割り当てる整数 ID と版の `commit_order` は `INTEGER PRIMARY KEY AUTOINCREMENT` であり、1 以上である。確定済みの番号は再利用せず、ロールバックした番号は再利用できる。

文字列の語彙、空文字、ダイジェストの形、時刻の形、JSON の形は実装が検査する。この版が書く閉集合の符号以外は `invalid_request` で拒否し、そのトランザクションの行は残さない。`detail` は英語で、対象と規則が分かる一文である。既に保存されている未知の符号は、読み取りではそのまま返す。その符号を分類しないと進めない操作は `invalid_request` で拒否し、行は変えない。`wait` は、終端かどうか判断できない状態では待たずに拒否する。分割、部品名、版 ID、サンプル ID、要求 ID、ログ名は、空でない任意の文字列である。

欠席は SQL の `NULL` で表し、空文字は使わない。JSON 列の省略と、渡された JSON の `null` は区別する。公開結果では、省略された JSON 列はキーごと省き、明示の JSON `null` はキーに `null` を入れる。要求の引数と結果、部品の設定、使用の再現条件、測定の値、集計の値は `NULL` にしない。設定と再現条件が無ければ `{}` にする。引数、結果、部品の設定は JSON オブジェクトである。それ以外の JSON 列は任意の JSON 値でよい。

JSON は UTF-8 で、オブジェクトのキーを Unicode 符号順に並べ、余分な空白を入れず、文字列は生の UTF-8 にする。整数に小数点と指数は付けない。有限の浮動小数は、小数点か指数を含み、倍精度で同じ値に戻る最短の十進表記にする。同じ長さなら指数の無い表記を優先する。例えば浮動小数の `1.0` と整数の `1` は、再読込と再送の照合で区別する。配列の順序は保つ。`NaN`、無限大、重複キーは `invalid_request` にする。判断の本文はこの直列化を通さない。

確定後に更新してよいのは、実行の状態、終端時刻、処理系の実装名と版、最初の停止要求、段階の状態、段階の理由、評価段階の入力、保存点の保持参照 `state_digest` だけである。終端時刻、処理系、停止要求、段階の理由は空から一度だけ埋める。評価段階の入力は `running` への遷移と同じトランザクションで一度だけ埋める。保存点は、確定時に `original_state_digest` と `state_digest` に同じ値を設定し、削除時に `state_digest` を `NULL` にする。要求の結果 JSON は、その要求を確定するトランザクションの中で完成させてよい。確定後の結果と、それ以外の列と行は置き換えも削除もしない。

`runs` と `checkpoints`、評価の測定入力と `measurements` は互いに外部キーを持つ。段階と評価の入力は、既に確定した行を指す。測定入力の三列は、一列でも `NULL` だと SQLite は外部キーを検査しない。三列がすべて埋まるかすべて空であるかは実装が検査する。根拠の対象に外部キーは無い。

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
  PRIMARY KEY (run_id, kind),
  FOREIGN KEY (
    input_measurement_evaluation_id,
    input_measurement_version_id,
    input_measurement_sample_id
  ) REFERENCES measurements(evaluation_id, version_id, sample_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE components (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  name TEXT NOT NULL,
  role TEXT NOT NULL,
  class_name TEXT NOT NULL,
  settings TEXT NOT NULL,
  PRIMARY KEY (run_id, name)
) STRICT;

CREATE TABLE initial_components (
  run_id INTEGER NOT NULL,
  component_name TEXT NOT NULL,
  PRIMARY KEY (run_id, component_name),
  FOREIGN KEY (run_id, component_name)
    REFERENCES components(run_id, name) ON DELETE RESTRICT
) STRICT;

CREATE TABLE packages (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  distribution TEXT NOT NULL,
  version TEXT NOT NULL,
  PRIMARY KEY (run_id, distribution)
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
  version_id TEXT NOT NULL REFERENCES versions(version_id) ON DELETE RESTRICT,
  sample_id TEXT NOT NULL,
  split TEXT NOT NULL,
  digest TEXT,
  PRIMARY KEY (version_id, sample_id)
) STRICT;

CREATE TABLE sample_inputs (
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  input_ordinal INTEGER NOT NULL,
  external_sample_id TEXT NOT NULL,
  PRIMARY KEY (version_id, sample_id, input_ordinal, external_sample_id),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id) ON DELETE RESTRICT,
  FOREIGN KEY (version_id, input_ordinal)
    REFERENCES version_inputs(version_id, ordinal) ON DELETE RESTRICT
) STRICT;

CREATE TABLE usages (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
  process INTEGER NOT NULL CHECK (process >= 0),
  position INTEGER NOT NULL CHECK (position >= 1),
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  conditions TEXT NOT NULL,
  PRIMARY KEY (run_id, process, position),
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
  UNIQUE (run_id, ordinal),
  FOREIGN KEY (
    input_measurement_evaluation_id,
    input_measurement_version_id,
    input_measurement_sample_id
  ) REFERENCES measurements(evaluation_id, version_id, sample_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE measurements (
  evaluation_id INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE RESTRICT,
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  value TEXT NOT NULL,
  PRIMARY KEY (evaluation_id, version_id, sample_id),
  FOREIGN KEY (version_id, sample_id)
    REFERENCES samples(version_id, sample_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE aggregates (
  evaluation_id INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE RESTRICT,
  ordinal INTEGER NOT NULL,
  value TEXT NOT NULL,
  PRIMARY KEY (evaluation_id, ordinal)
) STRICT;

CREATE TABLE aggregate_inputs (
  evaluation_id INTEGER NOT NULL,
  ordinal INTEGER NOT NULL,
  version_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  PRIMARY KEY (evaluation_id, ordinal, version_id, sample_id),
  FOREIGN KEY (evaluation_id, ordinal)
    REFERENCES aggregates(evaluation_id, ordinal) ON DELETE RESTRICT,
  FOREIGN KEY (evaluation_id, version_id, sample_id)
    REFERENCES measurements(evaluation_id, version_id, sample_id) ON DELETE RESTRICT
) STRICT;

CREATE TABLE evaluation_blobs (
  evaluation_id INTEGER NOT NULL REFERENCES evaluations(id) ON DELETE RESTRICT,
  name TEXT NOT NULL,
  digest TEXT NOT NULL,
  PRIMARY KEY (evaluation_id, name)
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

PRAGMA application_id = 1095584817;
PRAGMA user_version = 1;
```

符号は計画が `train`、`evaluate`、`train_then_evaluate`、段階の種類が `train` と `evaluate`、役割が `data`、`transform`、`model`、`trainer`、`evaluator` である。実行の状態は `accepted`、`running`、`succeeded`、`failed`、`interrupted` である。段階の状態は `pending`、`running`、`succeeded`、`failed`、`interrupted`、`skipped` である。操作名は `start`、`status`、`wait`、`stop`、`read`、`judge`、`delete_checkpoint_state` である。版の種類は `recipe` と `bytes`、評価入力の種類は `checkpoint`、`prediction`、`measurement`、版入力の種類は `version` と `corpus`、判断の根拠の種類は `run`、`evaluation`、`checkpoint` である。関係の種類は `continuation` と `initialization` である。

JSON の公開結果では、store が割り当てる ID を `run_id`、`checkpoint_id`、`evaluation_id`、`judgment_id`、`log_id` と呼ぶ。順序整数に範囲の `CHECK` は付けない。サンプル参照は、版 ID、サンプル ID、入力番号、入力の中のサンプル ID の四つで一意である。入力の種類が `version` のときだけ、実装はそのサンプルの存在を確認する。

実装で実行する DDL は SQL ファイルに置く。 [schema.sql](../../src/automl/experiment/schema.sql)
