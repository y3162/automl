# 記録の読み取り

`Store.read` または `automl read` で型と識別子を指定する。子プロセスは同じ種類の記録を `automl.runtime.read` で取得できる。 [要求と戻り値](01_experiment_api.md#公開-api)・[子プロセス](12_runtime_api.md#子プロセス)

| `record` | 識別子フィールド |
| --- | --- |
| `run`、`run_control`、`run_control_history` | `run_id` |
| `checkpoint` | `checkpoint_id` |
| `version` | `version_id` |
| `sample` | `version_id`、`sample_id` |
| `evaluation` | `evaluation_id` |
| `evaluation_call` | `evaluation_call_id` |
| `evaluation_blob` | `evaluation_id`、`name` |
| `measurement` | `evaluation_id`、`version_id`、`sample_id` |
| `aggregate` | `evaluation_id`、`ordinal` |
| `usage` | `run_id`、`process`、`position` |
| `log` | `log_id` |
| `launch_diagnostic` | `run_id` |
| `judgment` | `judgment_id` |
| `runs`、`versions`、`judgments` | 省略 |
| `checkpoints`、`evaluations`、`evaluation_calls`、`logs` | `run_id` |
| `usages` | `run_id`、任意で `process` |
| `samples` | `version_id` |
| `sample_inputs` | `version_id`、`sample_id` |
| `measurements`、`aggregates`、`evaluation_blobs` | `evaluation_id` |
| `aggregate_inputs` | `evaluation_id`、`ordinal` |

## 一覧の範囲と続き

一覧は履歴への登録順に返す。割り当てた整数 ID がある一覧はその ID、版は `commit_order`、ほかは表に保持する登録順の整数をキーとする。`usages` で `process` を指定した場合は、そのプロセス内の `position` をキーとする。同じ版または評価の一件取得では、子配列を使用目的に沿った順序で表示する。長い子配列は、対応する一覧を直接読むとページで取得できる。

一覧に `limit`、`after`、`through` のいずれかを指定すると、`after` より大きく `through` 以下のキーを昇順に最大 `limit` 件返す。`limit` の既定は 100、`after` の既定は 0 である。`through` を省略するか Python で `None` にすると、そのページと同じ読み取りトランザクションで対象の末尾を観測する。`through` に整数を指定した場合は指定値以下に絞って観測する。`limit` は正の 64 ビット符号付き整数、境界は 0 以上の同じ整数型とする。三項目をすべて省略すると、選択範囲の全件を返す。

応答の `page.through` は、選択した一覧のうち上限 `through` に収まる最大キーである。下限の `after` を適用する前に観測し、上限に収まる行がなければ 0 とする。`page.next_after` は続きがあるときの当ページの最後のキーで、続きがないときは `null` である。続きを読むには同じ Store と一覧、識別子を使い、`after` に `page.next_after`、`through` に `page.through` を渡す。この上限を使う間、初回の読み取り後に追加された行は次の閲覧範囲まで保留される。追記を読むには `after` に先の `page.through` を指定して、新たな上限を観測する。状態や保持参照など更新される値は、各ページで実際に観測した値を返す。

```python
from automl.experiment import Store

store = Store("data/store")
selection = {"record": "usages", "run_id": 1, "process": 0, "limit": 100}
page = store.read(**selection).payload
while page["page"]["next_after"] is not None:
    page = store.read(
        **selection, after=page["page"]["next_after"], through=page["page"]["through"],
    ).payload
```

固定した応答を再取得する場合は、ページごとに固有の `request_id` を渡す。同じ要求を再送すると、受領時の行と境界を返す。 [要求の同一性と再送](01_experiment_api.md#記録の読み取りとバイト列)

## 受理した入力を確認する

`read(record="run", run_id=...)` の `external_corpora` は、受理した論理コーパス ID と相対パスの対応である。外部素材を処理したサンプルや使用条件は版、使用記録、測定から確認できる。評価のみの実行の `accepted_evaluation_input` は、評価器の生成に失敗した場合も取得できる。評価段階の入力は段階が開始した時点で記録される。 [開始時の入力](01_experiment_api.md#開始の設定と入力)

## 起動診断を読む

`Store.read(record="launch_diagnostic", run_id=...)` で、子の生成前に書き手が捕捉して確定した診断を読む。応答には `run_id`、`launch_id`、`origin`、UTC の `observed_at`、`exception_type`、`exception_message` がある。発生箇所 `phase` は `confirm_acceptance`、`read_source`、`extract_source`、`install_external_corpora`、`spawn_child` のいずれかである。最初の予定段階の `reason.launch_diagnostic` からも同じ情報を読める。診断が確定していなければ `not_found` を返す。旧 Store の実行にもこの規則を使う。

| `traceback_status` | 読み取れる記録 |
| --- | --- |
| `saved` | `traceback_digest` で照合したバイト列を `Result.blobs` に含める。`traceback_log_id` は `writer.launch_traceback` のログを指す。 |
| `capture_failed` | traceback の取得に失敗した。取得時の理由は `traceback_error` にある。 |
| `storage_failed` | traceback の保存に失敗した。保存時の理由は `traceback_error` にある。 |

`stdout` と `stderr` は子プロセスから捕捉したログである。保持済みの traceback は作業ディレクトリを片付けた後も Store にある。Store の読み書きや終端処理そのものが完了できなかった場合は、未確定の診断を保存済みとして返さない。

```sh
automl read --store data/store --read-only --record launch_diagnostic --run-id 17 --blob-dir ./diagnostics
```

`--blob-dir` には `traceback_digest` を名前にしたファイルが出力される。

## 評価結果をたどる

`read(record="evaluations", run_id=...)` で実行の評価を列挙する。評価段階の予定順または選択順は、実行の `logs` 一覧から名前 `evaluators` のログ ID を選び、そのバイト列で確認する。 [評価手順の予定](02_configuration.md#部品)

`read(record="evaluation_calls", run_id=...)` で、学習中の検証と評価段階の呼び出しを開始記録順に列挙する。各行には `evaluation_call_id`、`run_id`、`stage`、`component_name` と UTC の `started_at` がある。`started_at` は呼び出し直前の記録時刻である。書き手が正常復帰を確定した場合、`outcome` は `returned` となる。例外を確定した場合は `raised` とし、`exception_type` と `exception_message` が入る。いずれも `finished_at` に観測を記録した時刻が入る。開始だけが確定した `unconfirmed` では、完了時刻と例外の欄は `null` である。実行の終端後も、呼び出しには確定済みの観測を保持する。 [呼び出しと結果の記録](12_runtime_api.md#評価の呼び出し)

`read(record="evaluation", evaluation_id=...)` で、評価入力、測定、集計とその入力、名前付きバイト列のダイジェストを読む。各測定、集計、名前付き出力の `evaluation_call_id` は、`read(record="evaluation_call", evaluation_call_id=...)` で登録した呼び出しへたどれる。同じキーと内容が再送された行は最初の登録元を保持する。

各測定のデータ版とサンプル ID から分割を、保存点の入力から学習経過をたどる。 [評価の入力](09_evaluator.md#評価)

名前付きバイト列が必要なときは `read(record="evaluation_blob", evaluation_id=..., name=...)` を使う。CLI の `--blob-dir` でダイジェストをファイル名として取り出せる。
