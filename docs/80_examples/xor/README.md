# XOR のモデル比較

TinyMLP と、二つの入力の積を特徴にするロジスティック回帰を比較する。インライン設定には訓練、検証、テストそれぞれ四件のデータがある。配布 CSV は訓練 320 件、検証 96 件、テスト 96 件である。[インライン設定](../../../configs/examples/xor/inline.yaml)・[配布 CSV](../../../src/examples/xor/samples.csv)

## データ版と使用記録

`InlineDataset` は設定の各分割を行順に読み、`test/0` のように分割名と行番号からサンプル ID を付ける。生成規則と行の内容を入力の無いレシピ版に保存する。照合基準の SHA-256 は、分割の辞書を `json.dumps(splits, sort_keys=True, ensure_ascii=True, allow_nan=False)` で直列化し、終端の改行を付けたバイト列から求める。

`CsvDataset` は凍結した `src/` または `recipes/` の CSV を読み、各行をバイト版のサンプルとして保存する。`sha256` 設定を渡すと CSV 全体を指定のダイジェストと照合する。サンプル ID を 128 で割った余りが 0〜79 なら `train`、80〜103 なら `validation`、104〜127 なら `test` に入る。同じ版を再登録しても、最初の登録元を版の行に保持する。どちらのデータも `external_corpora: []` で実行できる。

学習手順はモデルに渡したサンプルごとに使用を記録する。再現条件の `round`、`batch`、`batch_index` はそれぞれ学習周回、バッチ、バッチ内の並びを示す。変換を使ったときは部品名と適用時の条件を保存する。保存点の `checkpoint_extents` から、その時点までの使用位置をたどれる。学習の続きではモデル、周回数、シャッフル、状態を持つ変換を復元し、使用位置は新しい実行の 1 から数える。

## 学習と保存点

`save_every` ごとの周回と最終周回で保存点を作り、`validation` 部品があればその保存点を参照する評価を記録する。`target_score` は完全な検証結果に適用される。`minimize: true` で小さい値を選び、省略時は大きい値を選ぶ。学習中に停止を受けた場合は、完了した周回の状態を保存して中断する。

`train_then_evaluate` では `final_evaluators` の名前順に学習後の評価を実行する。既定の `final_checkpoint: latest` は最後の保存点を使う。`final_checkpoint: best` はその実行の完全な検証結果から保存点を選ぶ。同点の場合は先に保存した点を使う。完全な検証が無ければ、学習後の評価段階は `skipped` になる。`plan: train` では `final_evaluators` を省略する。

重みで初期化して新しく学習するときは、`start` に `link_kind="initialization"` と `link_checkpoint_id` を渡す。`initial_components` を省略するとモデルの既定で初期化できる。明示する場合は `["model"]` を渡す。学習手順の設定に `retain_parameters` を指定すれば、その名前の状態を引き継ぐ。例えば積特徴モデルの `["weight"]` は重みを引き継ぎ、バイアスを新しいモデルの設定から取る。周回、シャッフル、変換は新しい学習の設定で始まる。

## 配布 CSV で再実行する

`make venv-examples` で環境を用意し、プロジェクトルートで実行する。`train.yaml` は TinyMLP を 100 周回学習する。`product_target.yaml` は各周回の検証 Accuracy が 1.0 に達した時点で終了する。`full_batch.yaml` と `minibatch.yaml` は TinyMLP を学習し、同じ実行でテストまで進む。[設定の一覧](../../../configs/examples/xor)

```sh
.venvs/examples/bin/python - data/store <<'PY'
import sys
from pathlib import Path
from uuid import uuid4

import yaml
from automl.experiment import Store

store = Store(sys.argv[1])
reader = Store(sys.argv[1], read_only=True)
configs = Path("configs/examples/xor")

def run(config):
    run_id = store.start(request_id=uuid4().hex, project_root=Path.cwd(), **config).payload["run_id"]
    status = store.wait(request_id=uuid4().hex, run_id=run_id).payload
    if status["state"] != "succeeded":
        raise RuntimeError(status)
    return run_id

first_targets = None
for filename in ("train.yaml", "product_target.yaml"):
    training = yaml.safe_load((configs / filename).read_text(encoding="utf-8"))
    training_run = run(training)
    checkpoints = reader.read(record="checkpoints", run_id=training_run).payload["checkpoints"]
    point = max(checkpoints, key=lambda row: row["ordinal"])

    model = next(part for part in training["components"] if part["role"] == "model")
    scoring = yaml.safe_load((configs / "evaluate.yaml").read_text(encoding="utf-8"))
    scoring["components"] = [
        model if part["role"] == "model" else part for part in scoring["components"]
    ]
    scoring["evaluation_input"] = {
        "input_kind": "checkpoint", "input_checkpoint_id": point["checkpoint_id"],
    }
    test_run = run(scoring)
    entry, = reader.read(record="evaluations", run_id=test_run).payload["evaluations"]
    evaluation = reader.read(record="evaluation", evaluation_id=entry["evaluation_id"]).payload
    summary = evaluation["aggregates"][0]["value"]
    targets = (summary["dataset_version"], summary["sample_ids"])
    if first_targets is None:
        first_targets = targets
    assert first_targets == targets and summary["count"] == 96 and summary["split"] == "test"
    assert evaluation["input_checkpoint_id"] == point["checkpoint_id"]
    print(model["class_name"], "train", training_run, "checkpoint", point["checkpoint_id"],
          "rounds", point["ordinal"])
    print("test run", test_run, "evaluation", entry["evaluation_id"], "dataset", targets[0],
          "test accuracy", summary["accuracy"], "correct", summary["correct"], "of", summary["count"])
PY
```

## 予測と測定から評価する

`Accuracy` と `ErrorRate` は一件ずつ測定を残し、集計に採用した ID、予定と測定の件数、正解数、失敗と除外を記録する。`save_predictions: true` を設定すると、採用した二値の予測を評価の `predictions.json` に残す。名前付きバイト列は `read(record="evaluation_blob", evaluation_id=..., name="predictions.json")` で取得できる。

外部予測は、キーをサンプル ID、値を二値の予測とする JSON ファイルで渡す。`evaluate.yaml` を使って CLI で取り込むときは、作業用にコピーした設定に以下の `prediction` を追加する。既存の評価 ID、版 ID、サンプル ID を指定した `measurement` 入力では、同じデータ版と分割に属する測定一件の予測を採点する。

```yaml
prediction:
  component_name: dataset
  version_id: xor-supplied-predictions-1
  sample_id: predictions.json
  split: test
  path: data/work/xor-predictions.json
```

構文の誤りや重複 ID は評価の失敗になる。対象外の ID は件数を残す。予測が欠けている ID は失敗理由と試行回数を記録する。`on_error: continue` では残りの ID を採点する。既定の必要件数は対象の全件数で、`min_count` で変更できる。測定件数が 0 なら指標は `null` になる。

例えば配布 CSV のテストで ID `104` が欠け、残りの 95 件がすべて正解した場合、Accuracy は 1.0 になる。必要件数が 96 なら集計に `provisional: true` が入り、評価段階は失敗する。`min_count: 95` なら評価が成功する。比較時は指標と合わせてデータ版、分割、採用 ID、件数を確認する。

## 過去の掲載値

旧形式の正本のバックアップ（`project_id=e8fcdc353848802363f92721a5b293c8`）では、TinyMLP は第 50 周回に初めて検証 96/96 に達し、第 100 周回で終了した。積特徴モデルは第 1 周回で検証 96/96 に達した。両方のデータ版は `93bb431703b44ab970222d7d12f795ed957d70bf36f4dc333acdc4df794ff526` で、テストの対象数と測定数は 96、失敗数と除外数は 0 だった。

| モデル | 学習 run | 保存点（周回） | テスト run / evaluation | テスト正解数 |
|---|---|---|---|---|
| TinyMLP | `R6e7327b7120a49b88cf31677a309476c` | `C3afde9b3bba945229c52a1c3c3560925`（100） | `R764eccd695eb4f6d9a0c27829973c77e` / `98b58c4e-60ca-43e4-9b8c-84f6b9774d81` | 96/96 |
| ProductLogistic | `Rf93440d1010249f19ed0eb5d50838b0f` | `C84efd164ba5e460281dc6ede35b63c46`（1） | `R6212d10d2ad744a19561b42701e17d4c` / `e16f3f57-4b11-48f5-b1ec-c4a971e1b36c` | 96/96 |
