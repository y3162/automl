# Store の公開 API

## 公開 API

Python の入口は `automl.experiment.Store(store_dir, *, read_only=False)` である。`store_dir` は `store.sqlite` と `blobs/` があるディレクトリである。書き込み可能な `Store` のメソッドは `start`、`status`、`wait`、`stop`、`read`、`judge`、`delete_checkpoint_state` で、`request_id` を必須の別引数にする。読み取り専用では SQLite の読み取り接続で `status`、`wait`、`read` を使える。この三操作は `request_id` を省略でき、指定された場合も受領記録を作らず、その時点で記録されている内容を読み取る。`start` だけが `project_root` を受け、ソースの採取と `data/` の解決に使う。`project_root` を省略した Python の呼び出しはカレントディレクトリを使う。CLI のプロジェクトルートはカレントディレクトリ、store は `--store` で、省略時は `data/store` である。store が無いとき、ファイルを作るのは受け付けた `start` と `judge` だけで、ほかの操作は `not_found` である。

各メソッドはフィールドをキーワード引数で受け、CLI の長いオプション名はキーのアンダースコアをハイフンにしたものである。CLI で個別に渡す配列とオブジェクトは JSON とする。保存する引数では、その操作のキーが過不足なく揃うよう、省略された関係を `null`、省略された配列を `[]` で補う。`components` と `initial_components` は名前の昇順、`external_corpora` は `corpus_id` の次に `path` の昇順、`evidence` は `kind` の次に `target_id` の昇順に並べる。基盤が決めるオブジェクトは、ここに挙げるキーだけを受け付ける。設定、測定値、レシピ、照合基準、再現条件などの渡された JSON は、中のキーを制限しない。

store が割り当てる ID、順序整数、プロセス番号、使用位置は JSON の数値である。呼び出し元の識別子、ダイジェスト、時刻、符号は文字列とする。JSON 列以外の SQL の `NULL` は、キーを残して `null` で返す。`wait` の `timeout` は秒の数値で、省略または `null` は終端まで待つ。0 は待たずにその時点の状態を返す。負の数は `invalid_request` である。`wait` の内部で行う状態取得はその都度現在の状態を読み、個別の要求行を作らない。保存する引数に store のパスとプロジェクトルートは含めない。

Python の戻り値は `Result` であり、`payload` と `blobs` を持つ。`payload` は公開結果の JSON であり、受領記録を作るときは同じ結果を保存する。`blobs` はダイジェストから照合済みのバイト列、または欠席の `None` への対応で、再送のたびに現在の保持参照とファイルから作り直す。CLI の標準出力は `payload` だけである。`--blob-dir` を渡したときは、残っているバイト列をそのディレクトリへダイジェストのファイル名で書く。成功の終了コードは 0、拒否は 1 である。拒否の JSON は `code` と `detail` だけである。Python の拒否は `automl.experiment.Error` である。

### 開始の設定と入力

`start` の引数は、`plan`、`components`、`origin_run_id`、`link_kind`、`link_checkpoint_id`、`initial_components`、`external_corpora`、`evaluation_input`、`prediction` である。`components` の要素は `name`、`role`、`class_name`、`settings` を持つ。`initial_components` は部品名の配列である。`external_corpora` は `corpus_id` と `data/` 配下のプロジェクト相対 `path` を持つ要素の配列である。省略時は `[]` とする。

`plan` が `evaluate` のときは、登録済みの対象を参照する `evaluation_input` か、外部の予測を取り込む `prediction` のどちらか一つを渡す。`evaluation_input` は評価の入力六項目を持つオブジェクトである。評価だけの実行に起源や続き、初期化が付いていれば `invalid_request` である。学習を含む計画では、開始引数の `evaluation_input` と `prediction` は `null` にする。

Python の `prediction` は `component_name`、`version_id`、`sample_id`、`split`、`content` を持ち、`content` が予測のバイト列である。`component_name` は実行の `data` 部品を指す。`start` はこれを一つのサンプルを持つバイト版として受付時に確定し、評価入力の `input_kind` を `prediction`、`input_version_id` をその版 ID にする。保存する開始引数の `prediction` は `content` の箇所を SHA-256 の `digest` に換える。CLI では `prediction` の `content` の箇所にファイルの `path` を指定し、読み取ったファイルのバイト列を渡す。相対パスの基準は CLI のカレントディレクトリである。保存するのはダイジェストと版の情報である。

CLI は個別フィールドと同じ構成の YAML を `--config` で受けられる。そのパスは保存しない。`--config` と個別フィールドの同時指定、ファイル内の `request_id` は `invalid_request` である。結果は `run_id` だけである。

### 状態、停止、判断と削除の引数

`status` と `stop` の引数は `run_id` だけである。`wait` は `run_id` と `timeout` である。`judge` は `body`、`corrects_id`、`evidence` である。`evidence` の要素は `kind` と `target_id` を持つ。`delete_checkpoint_state` の引数は `checkpoint_id` だけである。`status` と `wait` の結果は `run_id`、`state`、`finished_at`、`stop_request_id`、`stages` だけである。段階は `kind`、`state` と、記録されていれば `reason` を持ち、`train`、`evaluate`、それ以外の符号順に並べる。`timeout` は結果にコピーしない。`start`、`stop` の結果は `run_id`、`judge` の結果は `judgment_id`、`delete_checkpoint_state` の結果は `checkpoint_id` だけである。削除済みの保存点への新しい要求も受け付け、行は変えない。存在しない保存点は `not_found` である。すでに終端している実行への `stop` も受け付けるが、状態も `stop_request_id` も変えない。二度目以降の `stop` も要求行は残し、実行の列が指すのは最初の停止要求のままである。

### 記録の読み取りとバイト列

`read` の引数は `record` で対象を分ける。一件は `run`、`checkpoint`、`version`、`sample`、`evaluation`、`evaluation_blob`、`measurement`、`usage`、`log`、`judgment` である。一覧は `runs`、`versions`、`judgments`、`checkpoints`、`usages`、`evaluations`、`logs` で、実行に属するものは `run_id` を持つ。一件の結果はフィールドを直下に持ち、一覧の結果はその種類名の配列を一つだけ持つ。一覧の要素はその表の列だけ、一件はその行と、専用の一覧を持たない子を含む。子のキーは `stages`、`components`、`initial_components`、`packages`、`version_inputs`、`samples`、`sample_inputs`、`checkpoint_extents`、`measurements`、`aggregates`、`aggregate_inputs`、`evaluation_blobs`、`judgment_evidence` である。サンプルの入力参照はサンプルの中、集計の測定参照は集計の中に置く。列の欠席は公開結果の `NULL` の規則に従う。

一覧の配列は、ID を持つ記録は ID の昇順、版は `commit_order` の昇順、使用は挿入順である。子配列は、段階が `train`、`evaluate`、その他の符号順、名前と配布名とサンプル ID は符号順、順序整数とプロセス番号は数値順、根拠は `kind` の次に `target_id` である。`blobs` にバイト列を載せるのは、実行、保存点、ログ、サンプル、評価の名前付きバイト列の一件取得だけである。版と評価の一件はダイジェストを JSON に含め、バイト列はサンプルまたは `evaluation_blob` の取得で読む。一覧はバイト列を載せない。

実行の一件は、実行の列に加え、`stages`、`components`、`initial_components`、`packages` を持つ。`stages` の各要素は評価入力の六項目も含む。保存点の一件は `checkpoint_id`、`run_id`、`ordinal`、`original_state_digest`、`state_digest`、`progress` と `checkpoint_extents` を持つ。保存点の一件の `blobs` に載せるのは、保持参照 `state_digest` が有効な状態のバイト列である。版の一件は `commit_order`、`version_id`、`run_id`、`component_name`、`kind`、`recipe`、`criteria`、`version_inputs`、`samples` を持つ。サンプルの一件は `version_id`、`sample_id`、`split`、`digest`、`sample_inputs` を持つ。評価の一件は `evaluation_id`、`run_id`、`ordinal`、入力の六項目と `measurements`、`aggregates`、`evaluation_blobs` を持つ。使用は `run_id`、`process`、`position`、`version_id`、`sample_id`、`conditions` である。ログは `log_id`、`run_id`、`name`、`digest` である。判断の一覧要素は `judgment_id`、`body`、`corrects_id`、`request_id` で、一件は `judgment_evidence` を加える。

## CLI の起動

`automl` または `python -m automl` で七つの公開操作を呼ぶ。`--store`、`--request-id`、`--blob-dir`、`--read-only` は操作名の前後に置ける。`--read-only` は `status`、`wait`、`read` で使う。JSON の結果は標準出力、拒否は標準エラーへ出る。

```sh
automl --store data/store --read-only status --run-id 1
automl read --read-only --record checkpoint --checkpoint-id 1 --blob-dir data/work/export
```

読み取る記録と識別子の対応は履歴の参照を参照する。 [記録の指定](10_evaluation_history_api.md)

## 拒否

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
