# store.duckdb の表定義

## 表定義

Store の管理プロセスが `store_metadata` の `application_id` と `schema_version` を検査する。アプリケーション ID は `1095584817`（文字 `AML1`）、論理スキーマ版は初回公開時に 2 とする。初回公開のトランザクションでこれらの値と `project` の一行を書く。[DuckDB の DDL](../../src/automl/experiment/duckdb_schema.sql)

DuckDB のファイル互換版は `v1.4.0` を指定する。新規ファイルのブロックは 16 KiB とし、小さい表と索引が多数ある Store の未使用領域を抑える。運用に使う DuckDB は 2.0.1 以上、3 未満とする。DuckDB 1.4.0 では、チェックポイントを経た表の空欄を更新した後、主キーでの読み取りに古い `NULL` が返る事例を再現した。WAL 回復後の索引にも旧版で報告された不具合がある。実行環境を切り替えるときは、切り替え前の環境で WAL を本体へ反映して接続を閉じる。[WAL 回復後の索引に関する DuckDB の報告](https://github.com/duckdb/duckdb/issues/26106)・[バックアップ](../90_operations_and_maintenance/01_data_and_backup.md#バックアップ)

管理操作を初めて受理するトランザクションで版を 3 に進め、管理操作の表を追加する。`run_control_operations` は実行、操作、要求 ID を追記順の整数で結び付ける。監査に使う応答と引数は `requests` に保持する。`checkpoint_protections` と `continuation_reservations` は管理操作が設定した保護または占有を指し、対応する解除の受理時に現在の行を取り除く。受理済みの管理操作と元の実行・保存点は履歴に残る。[管理操作の DDL](../../src/automl/experiment/duckdb_run_control_schema.sql)

Store が割り当てる整数 ID と `commit_order` は、1 以上の `BIGINT` である。表ごとの採番位置を、採番した行と同じトランザクションで進める。確定済みの番号は再利用せず、ロールバックした番号は再利用できる。一覧の順序とページ境界には、記録の種類ごとに定めた ID、`commit_order`、使用のプロセス番号と位置を使う。[記録の読み取り](10_evaluation_history_api.md)

| 記録 | 主な表と関係 |
| --- | --- |
| 実行と要求 | `runs` が `requests` の開始受領を参照し、`stages`、`components`、`initialization_inputs`、`packages`、`environment_observations`、`logs` が実行に結び付く。 |
| 版と使用 | `versions`、`version_inputs`、`samples`、`sample_inputs` が版・サンプルと来歴を結び付ける。`usages` は実行、プロセス番号、使用位置で一意となり、使用した版とサンプルを参照する。`usage_heads` は、実行とプロセスごとの最新位置として、その追加と同時に更新する。 |
| 保存点 | `checkpoints` は実行内の順序と状態ダイジェストを持つ。`checkpoint_extents` はその保存点に実際に反映されたプロセスごとの包含終端を持つ。 |
| 評価 | `evaluations` が評価入力を、`evaluation_calls` が手順の開始と終了の観測を記録する。`measurements`、`aggregates`、`evaluation_blobs` は評価と呼び出しを参照し、`aggregate_inputs` は集計の入力を指す。 |
| 判断 | `judgments` に本文と訂正元と受領を、`judgment_evidence` に根拠の参照を記録する。 |

## 値と更新の規則

文字列の語彙、空文字、ダイジェストの形、時刻の形、JSON の形は実装が検査する。この版が書く閉集合の符号以外は `invalid_request` で拒否し、そのトランザクションの行は残さない。`detail` は英語で、対象と規則が分かる一文である。既に保存されている未知の符号は、読み取りではそのまま返す。その符号を分類しないと進めない操作は `invalid_request` で拒否し、行は変えない。`wait` は、終端かどうか判断できない状態では待たずに拒否する。分割、部品名、版 ID、サンプル ID、要求 ID、ログ名は、空でない任意の文字列である。

欠席は SQL の `NULL` で表し、空文字は使わない。JSON 列の省略と、渡された JSON の `null` は区別する。公開結果では、省略された JSON 列はキーごと省き、明示の JSON `null` はキーに `null` を入れる。要求の引数と結果、部品の設定、使用の再現条件、測定の値、集計の値は `NULL` にしない。設定と再現条件が無ければ `{}` にする。引数、結果、部品の設定は JSON オブジェクトである。それ以外の JSON 列は任意の JSON 値でよい。

JSON 列は正準化したテキストを `VARCHAR` に保存する。これにより、変換した SQLite Store の既存の受領も同じ文字列で照合できる。JSON は UTF-8 で、オブジェクトのキーを Unicode のコードポイント順に並べ、配列の順序を保つ。構文に空白を加えない。文字列の二重引用符とバックスラッシュはエスケープする。制御文字 U+0000〜U+001F には `\b`、`\t`、`\n`、`\f`、`\r` のうち対応するものを使い、残りは小文字の十六進数字で `\u00xx` とする。その他の文字は UTF-8 のまま記録する。整数は先頭のゼロを省いた十進数とし、負の値にだけ負号を付ける。

有限の非零の浮動小数は、絶対値を表す十進数のうち、最近接偶数丸めで元の倍精度値に戻る最小有効桁数の候補を使う。その中で元の値との絶対差が最小の候補を採用し、差が等しければ係数の末尾が偶数の候補を採用する。この十進数を、末尾にゼロのない正の整数係数と 10 の整数乗で表す。

表記は、その十進数の固定小数点表記と、整数係数に小文字の `e` と指数を連結した表記の短い方とする。固定小数点表記には小数点前が空なら `0`、整数値なら末尾に `.0` を補う。指数は先頭のゼロを省き、負の場合だけ負号を付ける。同じ長さでは固定小数点表記を選ぶ。元の浮動小数が負なら全体の先頭に負号を付ける。例えば `1.2e-99` は `12e-100` となり、`1e0` は `1.0` となる。ゼロの浮動小数は符号を保って `0.0` または `-0.0` とする。再読込と照合では整数の `1` と浮動小数の `1.0` を区別する。

`NaN`、無限大、重複キーは `invalid_request` にする。判断の本文は別のテキスト列に保持する。

実行と段階は進行に応じて更新し、評価呼び出しは結果を確定する。保存点の保持参照 `state_digest` は削除の受理時に解除する。実行の終端時刻、処理系、`execution_environment`、停止要求、段階の理由は空から一度だけ埋める。環境観測は `environment_observations` に追記する。評価段階の入力は `running` への遷移と同じトランザクションで一度だけ埋める。評価呼び出しの `outcome` は、正常復帰か例外を記録する際に `unconfirmed` から一度だけ変更し、`finished_at` と該当する例外の欄を同時に確定する。保存点は、確定時に `original_state_digest` と `state_digest` に同じ値を設定し、削除時に `state_digest` を `NULL` にする。要求の結果 JSON は、その要求を確定するトランザクションの中で完成させてよい。確定後の要求・応答と履歴行は保持する。管理用の保護・占有と回収待ちの現在値は、対応する操作で更新する。

`runs` と `checkpoints`、評価の測定入力と `measurements` の間には双方向の参照がある。Store は主キー、一意制約と外部キーを使い、循環する参照や更新を伴う参照は管理プロセスが同じトランザクションで検査する。段階と評価の入力は、既に確定した行を指す。測定入力の三列がすべて埋まるかすべて空であるかも検査する。判断の根拠は種類に対応する対象の存在を確認する。

`blob_collection_queue` は削除を受理した後に処理する回収候補である。保存点の保持参照解除と同じトランザクションでダイジェストを登録する。実体の削除とディレクトリの同期を確認するか、保持参照が残っていると確認したら候補の行を削除する。回収待ちの候補は履歴の参照元や blob の保持参照に含まれない。

符号は計画が `train`、`evaluate`、`train_then_evaluate`、段階の種類が `train` と `evaluate`、役割が `data`、`transform`、`model`、`trainer`、`evaluator` である。実行の状態は `accepted`、`running`、`succeeded`、`failed`、`interrupted` である。段階の状態は `pending`、`running`、`succeeded`、`failed`、`interrupted`、`skipped` である。操作名は `start`、`status`、`wait`、`stop`、`read`、`judge`、`delete_checkpoint_state` があり、管理操作では `recover_run`、`protect_checkpoints`、`release_protection` を使う。版の種類は `recipe` と `bytes`、評価入力の種類は `checkpoint`、`prediction`、`measurement`、`evaluation_blob`、版入力の種類は `version` と `corpus`、判断の根拠の種類は `run`、`evaluation`、`checkpoint` である。関係の種類は `continuation` と `initialization` である。

JSON の公開結果では、store が割り当てる ID を `run_id`、`checkpoint_id`、`evaluation_id`、`evaluation_call_id`、`judgment_id`、`log_id`、管理操作の `operation_id` と呼ぶ。順序整数に範囲の `CHECK` は付けない。サンプル参照は、版 ID、サンプル ID、入力番号、入力の中のサンプル ID の四つで一意である。入力の種類が `version` のときだけ、実装はそのサンプルの存在を確認する。

旧 SQLite Store の表定義は変換元を検査するために使用する。[SQLite の DDL](../../src/automl/experiment/schema.sql)・[SQLite の管理操作の DDL](../../src/automl/experiment/run_control_schema.sql)・[移行手順](../90_operations_and_maintenance/01_data_and_backup.md#sqlite-store-からの移行)
