# 記録の読み取り

`Store.read` または `automl read` で型と識別子を指定する。子プロセスは同じ種類の記録を `automl.runtime.read` で取得できる。 [要求と戻り値](01_experiment_api.md#公開-api)・[子プロセス](12_runtime_api.md#子プロセス)

| `record` | 識別子フィールド |
| --- | --- |
| `run` | `run_id` |
| `checkpoint` | `checkpoint_id` |
| `version` | `version_id` |
| `sample` | `version_id`、`sample_id` |
| `evaluation` | `evaluation_id` |
| `evaluation_blob` | `evaluation_id`、`name` |
| `measurement` | `evaluation_id`、`version_id`、`sample_id` |
| `usage` | `run_id`、`process`、`position` |
| `log` | `log_id` |
| `judgment` | `judgment_id` |
| `runs`、`versions`、`judgments` | 省略 |
| `checkpoints`、`usages`、`evaluations`、`logs` | `run_id` |

## 評価結果をたどる

`read(record="evaluations", run_id=...)` で実行の評価を列挙する。実際に走った評価手順の名前と順序は、実行の `logs` 一覧から名前 `evaluators` のログ ID を選び、一件を取得して確認できる。 [評価手順の記録](02_configuration.md#部品)

`read(record="evaluation", evaluation_id=...)` で、評価入力、測定、集計とその入力、名前付きバイト列のダイジェストを読む。入力を表す六項目は評価段階にも記録されるため、測定に入る前に終わった評価段階では実行の一件から入力を確認する。各測定のデータ版とサンプル ID から分割を、保存点の入力から学習経過をたどる。 [評価の入力](09_evaluator.md#評価)

名前付きバイト列が必要なときは `read(record="evaluation_blob", evaluation_id=..., name=...)` を使う。CLI の `--blob-dir` でダイジェストをファイル名として取り出せる。
