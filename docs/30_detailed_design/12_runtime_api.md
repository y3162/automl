# 子プロセスのランタイム API

## 子プロセス

子プロセスは、設定 JSON を単一の引数として `Class(settings)` で全部品を名前の昇順に生成する。子からの記録、`read`、`link`、`evaluation_input`、`stop_requested` は `automl.runtime` に置き、要求行を作らない。`read` は呼び出し元の `read` と同じ対象と結果を、`request_id` 無しで書き手に尋ねる。書き手は、Store の管理プロセスを通じて子の読み取りと記録を処理する。`evaluation_input()` は評価段階のあいだだけ、段階に確定した評価入力の参照フィールドを返す。学習段階で呼べば `invalid_request` である。`stop_requested()` は、子が書き手から停止通知を受けたあとは `True`、受け取るまでは `False` を返す。停止を確認した手順は、必要な記録を確定してから `automl.runtime.Interrupted` で中断を知らせる。

同じキーと内容の再送では、保持中のバイト列がある場合に照合した上で同じ結果を返す。保持中の実体が欠損または破損していれば `invalid_store` を返す。状態を正規に削除した保存点は保存時のダイジェストで照合し、状態を再作成せず同じ ID を返す。違う内容は `invalid_request` である。

`link()` は続きの場合は `link_kind` と `link_checkpoint_id`、初期化の場合は `link_kind` と `initialization_inputs` を返す。初期化入力の要素は、受け側の `component_name` と `checkpoint_id` を持つ。続きや初期化を指定しなかった実行では `None` を返す。

外部素材の読み取りに使う `external_corpus(corpus_id)` は、その実行で受理した相対パスを実行領域に結び付けた `Path` を返す。未宣言の ID は `invalid_request` になる。版を再利用する場合も、外部素材を読む部品はこの呼び出しで取得したパスを用いる。呼び出し自体で使用記録は増えない。素材が期待した版と一致するかはデータ部品が検査する。 [外部データと固定ソース](../20_basic_design/06_execution_and_replay.md#パス外部データソース)

### 事実の記録

記録 API の成功は、その操作に含まれる全行と必要な実体への参照が確定したことを示す。版の登録では、版、入力、サンプルの行を一つのトランザクションで確定する。使用記録の確定後も、保存点に対応する範囲は `record_checkpoint` に渡した包含終端で決まる。[保存点と使用](04_checkpoint_management.md#保存点と使用)

`register_version(component_name, version)` の `version` は、版の一件から `commit_order`、`run_id`、`component_name` を除いた内容である。`component_name` はその実行の `data` 部品であり、書き手が登録元として版の行に記録する。バイト版のサンプルは `digest` の位置に `content` のバイト列を持ち、書き手が SHA-256 を計算して保存する。`record_usage` の `conditions` の省略は `{}` である。

`record_checkpoint(ordinal, progress, state, extents)` は状態のバイト列と、対応付ける使用記録の範囲を受け、`checkpoint_id` を返す。`extents` の要素は `process` と包含終端の `end_position` を持つ。対応付ける記録が無ければ `[]` を渡す。再送は実行と順序整数で保存点を特定し、進捗、プロセス番号順の終端、保存時の状態ダイジェストで内容を照合する。`record_log` は予約名以外のログを記録する。標準出力と標準エラーは書き手がパイプから取る。 [保存点と使用](04_checkpoint_management.md#保存点と使用)

`record_evaluation(ordinal, *, checkpoint_id=None)` は評価 ID を返す。学習段階で検証を記録するときは、その実行で作った検証対象の保存点 ID を `checkpoint_id` に渡す。書き手は保存点の状態が残っていることを確認し、入力を `checkpoint` として登録する。状態の確認、入力の登録、実行終端までの削除保護は同じトランザクションで確定する。評価段階では `checkpoint_id` を省略し、書き手が段階に確定した評価入力を使う。同じ実行内で順序整数とすべての評価入力フィールドが一致すれば、手順をまたいで既存の `evaluation_id` を返す。同じ整数で入力が異なれば `invalid_request` とする。

`record_measurement`、`record_aggregate`、`record_evaluation_blob` は、両方の段階の評価呼び出し内で、その実行の評価に対して呼べる。`record_checkpoint` は学習段階だけ、`register_version` と `record_usage` と `record_log` は両方の段階で呼べる。評価の入力は、呼び出し前にも `record_evaluation` で登録できる。

### 学習と評価の手順

基盤が呼ぶメソッドは、学習手順の `run(self, components)` と、選ばれた評価手順の `evaluate(self, components)` だけである。`components` は自分を含む全部品を名前で引ける辞書である。データ、変換、モデルのメソッドは基盤が呼ばない。学習手順は `link()` と `read` で受理済みの入力を読み、各保存点から採用する状態とその部品への適用を扱う。

`plan` が `train` のとき、`run` が正常に `None` を返すと学習段階は `succeeded` になる。`train_then_evaluate` の正常な戻り値は、`{"checkpoint_id": N, "evaluators": [...]}`、`{"skipped": reason}`、`{"failed": reason}` のいずれかである。`reason` は JSON 値である。`checkpoint_id` と `evaluators` が返ったときは、保存点がこの実行のもので状態のバイト列を持ち、`evaluators` の各名前が重複の無い評価手順であることを確認する。状態の存在確認とともに、学習段階の `succeeded`、評価入力、削除保護、評価段階の `running` を一つのトランザクションで確定する。そのあとで `evaluators` の順に呼ぶ。確認に失敗したときは、学習段階を `failed`、評価を `skipped` にする。`skipped` または `failed` が返ったときは、学習段階を `succeeded` とし、評価段階に返された状態と理由を記録する。実行の終端は [状態](03_execution_state_and_processes.md#状態) の規則に従う。

停止による中断は [状態](03_execution_state_and_processes.md#状態) の規則で扱う。学習手順がほかの例外で戻ったときは、学習段階を `failed` にし、理由を例外メッセージの JSON 文字列にする。後続の評価が計画されていれば `skipped` にする。

`plan` が `evaluate` のときは、生成のあと、受付で選んだ入力の確定とともに評価段階を `running` にし、評価手順を名前の昇順に呼ぶ。評価を一つも記録せずに戻っても、評価段階は `succeeded` になる。評価手順が例外で戻ったときは、停止による中断を [状態](03_execution_state_and_processes.md#状態) の規則で扱い、ほかの例外ではそのメッセージの JSON 文字列を理由に評価段階を `failed` にする。確定済みの測定とバイト列は残し、後続の評価手順の呼び出しは打ち切る。

### 評価の呼び出し

子は `runtime.call_evaluator(component_name, procedure, /, *args, **kwargs)` で、評価段階の各手順を呼ぶ。Trainer は内部検証を実施するときも同じ関数を使う。`component_name` は構成された評価手順の名前であり、学習中に Trainer 自身が検証手順を実装する場合はその Trainer の名前を使える。

書き手は、同期呼び出し `procedure(*args, **kwargs)` の直前に開始を確定する。戻り値が得られた場合は正常復帰を記録した上でその値を返し、例外で戻った場合は例外を記録した上で再送出する。開始は関数本体に入る前に記録するため、開始だけが確定した呼び出しの完了は `unconfirmed` となる。実行や段階の終端は、その呼び出しの結果を補完する根拠にしない。

評価段階では、選択した `evaluate` を同期の手順として呼ぶ。実際に呼ぶ関数がコルーチン関数、ジェネレーター関数、非同期ジェネレーター関数の場合は、呼び出しの開始前に評価段階を `failed` にし、手順名を理由に記録して評価段階を終了する。呼び出し可能なオブジェクトでは `__call__` を同じ規則で扱う。同期の手順は、評価に必要な計算と結果の登録を呼び出しの中で完了させる。

呼び出しの例外メッセージと段階の例外理由は UTF-8 の文字列で記録する。UTF-8 で表せないコードポイントはエスケープ表記を用い、例外の文字列化が失敗した場合は `<exception message unavailable>` を記録する。

書き手は、呼び出し内で確定した測定、集計、名前付き出力に `evaluation_call_id` を記録する。登録には、現在の実行と段階の開始済みで結果の未確定な呼び出しを使う。別のスレッドで登録する場合は `contextvars.copy_context()` で呼び出しのコンテキストを明示的に引き継ぎ、手順から戻る前に登録の完了を待つ。同じ評価を複数の呼び出しで共有できる。同じキーと内容の再送では最初の登録元が残る。 [呼び出しの公開履歴](10_evaluation_history_api.md#評価結果をたどる)

## 記録関数の引数

| 関数 | 戻り値 |
| --- | --- |
| `register_version(component_name, version)` | 版 ID |
| `record_usage(process, position, version_id, sample_id, conditions=…)` | `None` |
| `record_checkpoint(ordinal, progress, state, extents)` | 保存点 ID |
| `record_log(name, content)` | ログ ID |
| `record_evaluation(ordinal, *, checkpoint_id=None)` | 評価 ID |
| `call_evaluator(component_name, procedure, /, *args, **kwargs)` | 評価手順の戻り値 |
| `record_measurement(evaluation_id, version_id, sample_id, value)` | `None` |
| `record_aggregate(evaluation_id, ordinal, value, inputs)` | `None` |
| `record_evaluation_blob(evaluation_id, name, content)` | ダイジェスト |

`record_aggregate` の `inputs` は測定参照の配列で、各参照に `evaluation_id`、`version_id`、`sample_id` を渡す。要素の `evaluation_id` を省略すると、集計を登録する評価 ID を使う。書き手はすべての測定の存在を確認し、評価 ID、版 ID、サンプル ID が同じ参照の重複を拒否する。再送の同一性は各参照の三項目で並べ替え、集計値と参照の集合を比較する。読取結果で各参照元を示すのは `measurement_evaluation_id`、`version_id`、`sample_id` である。

`evaluation_input()` が種別 `evaluation_blob` を返した場合、`input_blob_evaluation_id` と `input_blob_name` を `runtime.read("evaluation_blob", evaluation_id=..., name=...)` に渡すと、ダイジェストを照合済みのバイト列を取得できる。

状態とログ、名前付き評価結果の `state` または `content` にはバイト列を渡す。
