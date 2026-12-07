# Store の公開 API

## 公開 API

Python の入口は `automl.experiment.Store(store_dir, *, read_only=False)` である。`store_dir` は `store.sqlite` と `blobs/` があるディレクトリである。書き込み可能な `Store` では `start`、`status`、`wait`、`stop`、`read`、`judge`、`delete_checkpoint_state` を使える。`read` は `request_id` を省略すると SQLite の読み取り接続を使い、指定すると応答を要求 ID に対応付けて保存する。ほかの操作では `request_id` は必須である。`read_only=True` では、SQLite の読み取り接続で `status`、`wait`、`read` を使える。この場合は `request_id` を指定しても受領記録を作らない。`start` だけが `project_root` を受け、ソースの採取と `data/` の解決に使う。`project_root` を省略した Python の呼び出しはカレントディレクトリを使う。CLI のプロジェクトルートはカレントディレクトリ、store は `--store` で、省略時は `data/store` である。正本の SQLite が未公開の Store は `start` または `judge` の初回受理で公開できる。ほかの操作は `not_found` となる。

各メソッドはフィールドをキーワード引数で受け、CLI の長いオプション名はキーのアンダースコアをハイフンにしたものである。CLI で個別に渡す配列とオブジェクトは JSON とする。保存する引数では、その操作のキーが過不足なく揃うよう、省略された関係を `null`、省略された配列を `[]` で補う。`components` は名前の昇順、`initialization_inputs` は `component_name` の次に `checkpoint_id` の昇順、`external_corpora` は `corpus_id` の昇順、`evidence` は `kind` の次に `target_id` の昇順に並べる。基盤が決めるオブジェクトは、ここに挙げるキーだけを受け付ける。設定、測定値、レシピ、照合基準、再現条件などの渡された JSON は、中のキーを制限しない。

store が割り当てる ID、順序整数、プロセス番号、使用位置は JSON の数値である。呼び出し元の識別子、ダイジェスト、時刻、符号は文字列とする。JSON 列以外の SQL の `NULL` は、キーを残して `null` で返す。保存する引数に store のパスとプロジェクトルートは含めない。

Python の戻り値は `Result` であり、`payload` と `blobs` を持つ。`payload` は公開結果の JSON であり、受領記録を作るときは同じ結果を保存する。`blobs` はダイジェストから照合済みのバイト列、または欠席の `None` への対応で、再送のたびに現在の保持参照とファイルから作り直す。CLI の標準出力は `payload` だけである。`--blob-dir` を渡したときは、残っているバイト列をそのディレクトリへダイジェストのファイル名で書く。CLI では成功を終了コード 0、操作または出力の障害を終了コード 1 で示す。Python のエラーは `automl.experiment.Error` であり、CLI は同じエラー情報を JSON で返す。

### 開始の設定と入力

`start` の引数は、`plan`、`components`、`origin_run_id`、`link_kind`、`link_checkpoint_id`、`initialization_inputs`、`external_corpora`、`evaluation_input`、`prediction` である。`components` の要素は `name`、`role`、`class_name`、`settings` を持つ。`external_corpora` は `corpus_id` と `data/` 配下のプロジェクト相対 `path` を持つ要素の配列である。各 `corpus_id` は一度指定できる。省略時は `[]` とする。

学習の続きには `link_kind="continuation"`、その保存点を作った `origin_run_id` と `link_checkpoint_id` を指定する。初期化には `link_kind="initialization"` と一件以上の `initialization_inputs` を指定し、`origin_run_id` と `link_checkpoint_id` は省略する。初期化入力の各要素には `checkpoint_id` と初期化先の `component_name` を指定する。同じ保存点と部品の組は一度指定できる。初期化の記録と全入力の削除保護は受理と同時に確定する。 [保存点の関係と使用範囲](04_checkpoint_management.md)

`plan` が `evaluate` のときは、登録済みの対象を参照する `evaluation_input` か、外部の予測を取り込む `prediction` のどちらか一つを渡す。`evaluation_input` には入力種別とそれに対応する参照フィールドを指定する。評価だけの実行に起源や続き、初期化が付いていれば `invalid_request` である。学習を含む計画では、開始引数の `evaluation_input` と `prediction` は `null` にする。 [評価入力の種別](09_evaluator.md#評価)

Python の `prediction` は `component_name`、`version_id`、`sample_id`、`split`、`content` を持ち、`content` が予測のバイト列である。`component_name` は実行の `data` 部品を指す。`start` はこれを一つのサンプルを持つバイト版として受付時に確定し、評価入力の `input_kind` を `prediction`、`input_version_id` をその版 ID にする。保存する開始引数の `prediction` は `content` の箇所を SHA-256 の `digest` に換える。CLI では `prediction` の `content` の箇所にファイルの `path` を指定し、読み取ったファイルのバイト列を渡す。相対パスの基準は CLI のカレントディレクトリである。保存するのはダイジェストと版の情報である。

CLI は個別フィールドと同じ構成の YAML を `--config` で受けられる。そのパスは保存しない。`--config` と個別フィールドの同時指定、ファイル内の `request_id` は `invalid_request` である。結果は `run_id` だけである。

### 状態、停止、判断と削除の引数

`status` と `stop` の引数は `run_id` だけである。`status` の結果は `run_id`、`state`、`finished_at`、`stop_request_id`、`stages` である。段階は `kind`、`state` と、記録されていれば `reason` を持ち、`train`、`evaluate`、それ以外の符号順に並べる。

`wait` の引数は `run_id` と `timeout` である。`timeout` は非負の有限の秒数で、省略または `null` は終端まで待つ。0 は SQLite のロックを待たずに一回の観測を試みる。`wait` は期限までに得た最新の状態と段階を `status` と同じフィールドで返し、UTC の `observed_at` と真偽値の `deadline_reached` を加える。終端を観測した場合は `deadline_reached` が `false` になる。期限に達した場合、および 0 で終端を観測できなかった場合は `true` になる。まったく観測できなかった場合は `run_id` と `deadline_reached` 以外のフィールドを `null` にする。書き込み可能な `wait` は選んだ応答を一件の受領に保存する。 [観測と受領の順序](03_execution_state_and_processes.md#状態)

`judge` の引数は `body`、`corrects_id`、`evidence` である。`evidence` の要素は `kind` と `target_id` を持つ。`delete_checkpoint_state` の引数は `checkpoint_id` だけである。`start`、`stop` の結果は `run_id`、`judge` の結果は `judgment_id`、`delete_checkpoint_state` の結果は `checkpoint_id` だけである。削除済みの保存点への新しい要求も受け付け、行は変えない。存在しない保存点は `not_found` である。すでに終端している実行への `stop` も受け付けるが、状態も `stop_request_id` も変えない。二度目以降の `stop` も要求行は残し、実行の列が指すのは最初の停止要求のままである。

`delete_checkpoint_state` の受理後は、同じ要求 ID の再送を含め、Store 内の回収待ちを処理する。回収障害の `Error` は `code` に `blob_collection_failed`、`acceptance` に `accepted` を持ち、受理した要求 ID と結果を添える。回収できていない候補は同じ Store に残り、削除要求を再送すると回収を再試行する。 [バイト列の保持と回収](../20_basic_design/02_history_and_artifacts.md#ディレクトリとバイト列)

### 記録の読み取りとバイト列

`read` は `record` と識別子で一件または一覧を指定する。一件は応答の直下に公開フィールドを持つ。一覧はその種類名の配列を持ち、`limit`、`after`、`through` のいずれかを指定すると `page` に継続用の境界も返す。書き込み可能な `Store` に `request_id` を渡すと、その一件またはページの応答 JSON を保存して同じ要求の再送に使う。 [識別子とページの境界](10_evaluation_history_api.md)

`blobs` にバイト列を載せるのは、実行、保存点、ログ、サンプル、評価の名前付きバイト列の一件取得である。版と評価の一件はダイジェストを JSON に含め、バイト列はサンプルまたは `evaluation_blob` の取得で読む。

実行の一件は、開始受領を指す `start_request_id` と、受理した `external_corpora`、`accepted_evaluation_input` を返す。`accepted_evaluation_input` は評価だけの実行に対し、受理時に選んだ入力を示す。外部予測を取り込んだ場合は、取り込み時に確定したバイト版への参照となる。開始時に評価入力を受け取らない学習計画では `null` となる。 [評価の履歴](10_evaluation_history_api.md#評価結果をたどる)

実行の一件は公開の実行列に加え、`stages`、`components`、`initialization_inputs`、`packages`、`environment_observations` を持つ。`execution_environment` は子による初期記録から取得できる。環境の観測は `ordinal` 順に返す。評価段階の要素は、その段階を開始した際に確定した評価入力の参照を含む。保存点の一件は `checkpoint_extents` を持ち、`state_digest` が有効な場合に保持している状態のバイト列を返す。版の一件には `version_inputs` と `samples`、サンプルには `sample_inputs` が付く。評価の一件は入力フィールドと `measurements`、`aggregates`、`evaluation_blobs` を返す。集計の一件と評価に含まれる集計には `aggregate_inputs` が付く。判断の一件は `judgment_evidence` を持つ。個別の子配列は、段階が `train`、`evaluate`、その他の符号順、名前と配布名とサンプル ID は符号順、順序整数とプロセス番号は数値順、根拠は `kind` の次に `target_id` である。

## CLI の起動

`automl` または `python -m automl` で七つの公開操作を呼ぶ。`--store`、`--request-id`、`--blob-dir`、`--read-only` は操作名の前後に置ける。`--read-only` は `status`、`wait`、`read` で使う。`read` で `--request-id` を省略した場合も読み取り専用になる。成功時の JSON は標準出力、エラーの JSON は標準エラーへ出る。

```sh
automl --store data/store --read-only status --run-id 1
automl read --record checkpoint --checkpoint-id 1 --blob-dir data/work/export
automl read --record usages --run-id 1 --process 0 --through 1000 --limit 100
```

読み取る記録と識別子の対応は履歴の参照を参照する。 [記録の指定](10_evaluation_history_api.md)

### CLI の出力障害

`--blob-dir` の出力先は CLI で指定し、Store の要求の同一性には含めない。Store の読み取り後にバイト列の書き出しが失敗した場合、CLI は終了コード 1 とし、標準エラーに `code` が `output_error` の JSON を出す。受領記録がある場合は `acceptance` が `accepted` となり、`request_id` に要求 ID を返す。受領記録のない読み取りは `acceptance` が `unrecorded` となる。標準出力への JSON の書き込みが失敗した場合も、CLI は終了コード 1 とし、標準エラーに同じ形式で受理状態を返す。どちらの出力障害でも `operation` は実行した操作、`result` は Store が返した結果の JSON、`detail` は出力障害の詳細である。受領済みの操作は、出力先を直して同じ要求 ID と同じ条件で再送できる。

受領済みの読み取りは、出力先を変更して同じ要求 ID と取得条件で再試行できる。再送の JSON には受領時の結果を返す。出力するバイト列は再取得時の保持参照で決まり、最後の保持参照を失ったダイジェストは書き出しの対象から外れる。保持中の実体が壊れている場合、再送は `invalid_store` と受理済みの結果を返す。

## 受理状況と障害

`start` の要求確認と準備に失敗した場合や、受領を保存するトランザクションの確定・初回公開で障害が起きた場合は、別の接続で要求 ID、操作、正準化した引数を照合する。`Error` は `code` と `detail` を持ち、受理状況を報告するときは `acceptance`、`operation`、`request_id` も返す。

| `acceptance` | 確認できたこと |
|---|---|
| `rejected` | この操作と引数の受領が無い。原因は元のエラー符号で示す。要求 ID が別の操作や引数に使われていれば `request_conflict` となる |
| `accepted` | 対応する受領が確定している。`result` に保存済みの応答を添える。確定・同期障害の符号は `durability_error`、開始準備や終端ログ準備の後片付けの障害は `preparation_cleanup_error` となる |
| `unknown` | 受領の有無を照合できない。符号は `acceptance_unknown` となる |

受理済みまたは確認不能の場合は、同じ要求 ID と同じ引数で再送できる。受領が存在すれば保存済みの応答を使い、`start` はその実行を重複して起動しない。受領の再送は正本の SQLite ファイルとディレクトリを同期してから成功を返す。同期が失敗した場合は、受理済みの応答を添えた `durability_error` を返す。

### 拒否の符号

操作の拒否は、次の符号のいずれかで返す。どの規則に反したかは、符号に添える詳細で示す。

| 符号 | 使うとき |
|---|---|
| `not_found` | 指定した ID や store が無い |
| `invalid_request` | 受領済みの要求と別内容である場合を除き、決めた規則に反する |
| `request_conflict` | 受け付け済みの要求 ID に対し、操作または引数が違う |
| `continuation_busy` | 同じ保存点を続きに使う未終了の実行がすでにある |
| `invalid_config` | 計画と部品の設定が解決できない |
| `invalid_store` | 有効な blob 参照の実体が欠けているか、内容がダイジェストと一致しないなど、store が不正である |
| `unsupported_store` | SQLite のスキーマ版が、この読み手の知っている版でない |

受付前の拒否は実行を作らない。
