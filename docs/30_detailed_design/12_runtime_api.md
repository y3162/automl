# 子プロセスのランタイム API

## 子プロセス

子プロセスは、設定 JSON を単一の引数として `Class(settings)` で全部品を名前の昇順に生成する。子からの記録、`read`、`link`、`evaluation_input`、`stop_requested` は `automl.runtime` に置き、要求行を作らない。`read` は呼び出し元の `read` と同じ対象と結果を、`request_id` 無しで書き手に尋ねる。`link()` は、関係が無ければ `None`、あれば `link_kind`、`link_checkpoint_id`、`initial_components` を返す。`evaluation_input()` は評価段階のあいだだけ、段階に確定した六つの入力フィールドを返す。学習段階で呼べば `invalid_request` である。`stop_requested()` は、子が書き手から停止通知を受けたあとは `True`、受け取るまでは `False` を返す。停止を確認した手順は、必要な記録を確定してから `automl.runtime.Interrupted` で中断を知らせる。同じキーと内容の再送は同じ結果、違う内容は `invalid_request` である。

### 事実の記録

`register_version(component_name, version)` の `version` は、版の一件から `commit_order`、`run_id`、`component_name` を除いた内容である。`component_name` はその実行の `data` 部品であり、書き手が登録元として版の行に記録する。バイト版のサンプルは `digest` の位置に `content` のバイト列を持ち、書き手が SHA-256 を計算して保存する。`record_usage` の `conditions` の省略は `{}` である。

`record_checkpoint(ordinal, progress, state, extents)` は状態のバイト列と終端の一覧を受け、`checkpoint_id` を返す。`extents` の要素は `process` と `end_position` を持ち、使用記録を含まない保存点の `extents` は `[]` とする。再送は実行と順序整数で保存点を特定し、進捗、プロセス番号順の終端、保存時の状態ダイジェストで内容を照合する。`record_log` は予約名以外のログを記録する。標準出力と標準エラーは書き手がパイプから取る。

`record_evaluation(ordinal, *, checkpoint_id=None)` は評価 ID を返す。学習段階で検証を記録するときは、その実行で作った検証対象の保存点 ID を `checkpoint_id` に渡す。書き手は新しい記録の入力を `checkpoint` とし、保存点の状態が残っていることを確認する。評価段階では `checkpoint_id` を省略し、書き手が段階に確定した入力の六項目を使う。同じ実行内で順序整数と入力の六項目が一致すれば、手順をまたいで既存の `evaluation_id` を返す。同じ整数で入力が異なれば `invalid_request` とする。

`record_measurement`、`record_aggregate`、`record_evaluation_blob` は両方の段階で、その実行の評価に対して呼べる。集計の `inputs` は同じ評価の測定への参照で、書き手が `version_id` と `sample_id` の順に並べてから比較する。`record_checkpoint` は学習段階だけ、`register_version` と `record_usage` と `record_log` は両方の段階で呼べる。

### 学習と評価の手順

基盤が呼ぶメソッドは、学習手順の `run(self, components)` と、選ばれた評価手順の `evaluate(self, components)` だけである。`components` は自分を含む全部品を名前で引ける辞書である。データ、変換、モデルのメソッドは基盤が呼ばない。続きと初期化の状態バイト列を適用するのは学習手順であり、基盤は `link()` と `read` で材料を渡す。名前一覧が空の初期化は、学習手順がモデルの既定で適用する。

`plan` が `train` のとき、`run` が正常に `None` を返すと学習段階は `succeeded` になる。`train_then_evaluate` の正常な戻り値は、`{"checkpoint_id": N, "evaluators": [...]}`、`{"skipped": reason}`、`{"failed": reason}` のいずれかである。`reason` は JSON 値である。`checkpoint_id` と `evaluators` が返ったときは、保存点がこの実行のもので状態のバイト列を持ち、`evaluators` の各名前が重複の無い評価手順であることを確認する。状態の存在確認とともに、学習段階の `succeeded`、評価入力、削除保護、評価段階の `running` を一つのトランザクションで確定する。そのあとで `evaluators` の順に呼ぶ。確認に失敗したときは、学習段階を `failed`、評価を `skipped` にする。`skipped` または `failed` が返ったときは、学習段階を `succeeded` とし、評価段階に返された状態と理由を記録する。実行の終端は [状態](03_execution_state_and_processes.md#状態) の規則に従う。

停止による中断は [状態](03_execution_state_and_processes.md#状態) の規則で扱う。学習手順がほかの例外で戻ったときは、学習段階を `failed` にし、理由を例外メッセージの JSON 文字列にする。後続の評価が計画されていれば `skipped` にする。

`plan` が `evaluate` のときは、生成のあと、受付で選んだ入力の確定とともに評価段階を `running` にし、評価手順を名前の昇順に呼ぶ。評価を一つも記録せずに戻っても、評価段階は `succeeded` になる。評価手順が例外で戻ったときは、停止による中断を [状態](03_execution_state_and_processes.md#状態) の規則で扱い、ほかの例外ではそのメッセージの JSON 文字列を理由に評価段階を `failed` にする。確定済みの測定とバイト列は残し、後続の評価手順の呼び出しは打ち切る。

## 記録関数の引数

| 関数 | 戻り値 |
| --- | --- |
| `register_version(component_name, version)` | 版 ID |
| `record_usage(process, position, version_id, sample_id, conditions=…)` | `None` |
| `record_checkpoint(ordinal, progress, state, extents)` | 保存点 ID |
| `record_log(name, content)` | ログ ID |
| `record_evaluation(ordinal, *, checkpoint_id=None)` | 評価 ID |
| `record_measurement(evaluation_id, version_id, sample_id, value)` | `None` |
| `record_aggregate(evaluation_id, ordinal, value, inputs)` | `None` |
| `record_evaluation_blob(evaluation_id, name, content)` | ダイジェスト |

`inputs` に含める測定参照は、それぞれ `version_id` と `sample_id` を持つ。状態とログ、名前付き評価結果の `state` または `content` にはバイト列を渡す。
