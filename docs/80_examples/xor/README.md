# XOR のモデル比較

TinyMLP と、二つの入力の積を特徴にするロジスティック回帰を比較する。インライン設定には訓練、検証、テストそれぞれ四件のデータがある。配布 CSV は訓練 320 件、検証 96 件、テスト 96 件である。[インライン設定](../../../configs/examples/xor/inline.yaml)・[配布 CSV](../../../src/examples/xor/samples.csv)

## 同梱データで試す

実験用の仮想環境を有効にしたシェルで、リポジトリのルートから次を実行する。設定に含まれるデータを使って学習し、テスト用の 4 件で評価する。[セットアップ](../../../README.md#セットアップ)

```bash
request_prefix=$(python -c 'import uuid; print(uuid.uuid4())')
run_id=$(automl start --request-id "$request_prefix-start" \
    --config configs/examples/xor/inline.yaml |
    python -c 'import json, sys; print(json.load(sys.stdin)["run_id"])')
automl wait --request-id "$request_prefix-wait" --run-id "$run_id"
automl read --record evaluations --run-id "$run_id" --limit 10
automl read --record evaluation_calls --run-id "$run_id" --limit 10
```

`wait` の出力で `state` が `succeeded` なら、学習と評価が完了している。評価一覧の `evaluation_id` を使って `automl read --record evaluation --evaluation-id ID` を実行すると、個々の測定値と集計結果を確認できる。[評価履歴の読み方](../../30_detailed_design/10_evaluation_history_api.md)

## データ版と使用記録

`InlineDataset` は設定の各分割を行順に読み、`test/0` のように分割名と行番号からサンプル ID を付ける。生成規則と行の内容を入力の無いレシピ版に保存する。照合基準の SHA-256 は、分割の辞書を `json.dumps(splits, sort_keys=True, ensure_ascii=True, allow_nan=False)` で直列化し、終端の改行を付けたバイト列から求める。

`CsvDataset` は凍結した `src/` または `recipes/` の CSV を読み、各行をバイト版のサンプルとして保存する。`sha256` 設定を渡すと CSV 全体を指定のダイジェストと照合する。サンプル ID を 128 で割った余りが 0〜79 なら `train`、80〜103 なら `validation`、104〜127 なら `test` に入る。同じ版を再登録しても、最初の登録元を版の行に保持する。どちらのデータも `external_corpora: []` で実行できる。

学習手順はモデルの更新が返した損失を確認した後、更新に使ったサンプルごとに使用を記録する。再現条件の `round`、`batch`、`batch_index` はそれぞれ学習周回、バッチ、バッチ内の並びを示す。変換を使ったときは部品名と適用時の条件を保存する。保存点の `checkpoint_extents` から、その時点までの使用位置をたどれる。学習の続きではモデル、周回数、シャッフル、状態を持つ変換を復元し、使用位置は新しい実行の 1 から数える。

## 学習と保存点

`save_every` ごとの周回と最終周回で保存点を作り、`validation` 部品があればその保存点を参照する評価を記録する。`target_score` は完全な検証結果に適用される。`minimize: true` で小さい値を選び、省略時は大きい値を選ぶ。Trainer が周回境界で停止を受けた場合は、その時点の状態を保存して中断する。部品が周回の途中で中断を通知した場合は、すでに確定した保存点と、その後に確定した使用を読み取れる。続きに使う保存点の範囲は `checkpoint_extents` で確認できる。状態を持つ変換については、保存点に含める値を、同じ状態表現から復元できることを検査してから保存する。

保存点の進捗 `validation_scheduled` は、その周回に検証を予定していたかを表す。検証の最終集計は測定と指定された予測出力が記録された後に確定する。続きの実行では、予定外の停止点からは次の周回を更新し、予定点に最終集計がまだ無ければ次の更新前に検証する。途中までに記録した測定は元の評価に残る。最終集計が確定した予定点から続けるときはその結果で停止条件を判定する。続きの保存点の `validation_evaluation_id` から、判定に使った元の評価を読める。設定を変更したときは、検証部品がある場合に保存済みの結果へ今回の指標と閾値を適用し、後続の周回は今回の予定に従う。Accuracy と ErrorRate の間で指標を変更した場合は、保存済みの件数と正解数から新しい指標を計算する。検証結果の参照先は保存点の同じ周回の検証か、同じ周回で更新せずに保存した続きの関係からたどれる検証に限る。検証した保存点のモデル状態も照合する。正規削除後は保持した `model_state_digest` を使う。その欄を持たない旧保存点では、続きの状態と元の進捗から再構成した保存点が、元の保存時ダイジェストと一致する場合に検証結果を使う。以前の保存点を新しい条件で採点する場合は評価を別に実行できる。

`train_then_evaluate` では `final_evaluators` に列挙した順に学習後の評価を実行する。既定の `final_checkpoint: latest` は最後の保存点を使う。`final_checkpoint: best` はその実行の完全な検証結果から保存点を選ぶ。同点の場合は先に保存した点を使う。完全な検証が無ければ、学習後の評価段階は `skipped` になる。`plan: train` では `final_evaluators` を省略する。

重みから学習を初期化するときは、`start` に `link_kind="initialization"` と `initialization_inputs=[{"checkpoint_id": 12, "component_name": "model"}]` を渡す。`checkpoint_id` には実際に使う保存点 ID を指定する。Trainer は既定でモデル全体を読み込み、設定 `retain_parameters` があればその配列に指定した状態を読み込む。積特徴モデルで `["weight"]` を指定した場合、重みは保存点から、バイアスは新しいモデルの設定から取る。周回、シャッフル、変換は新しい学習の設定で始まる。

## 配布 CSV で再実行する

`make venv-examples` で環境を用意し、プロジェクトルートで実行する。`train.yaml` は TinyMLP を 100 周回学習する。`product_target.yaml` は各周回の検証 Accuracy が 1.0 に達した時点で終了する。`full_batch.yaml` と `minibatch.yaml` は TinyMLP を学習し、同じ実行でテストまで進む。[設定の一覧](../../../configs/examples/xor)

```sh
.venvs/examples/bin/python - data/store <<'PY'
import sys
from pathlib import Path
from uuid import uuid4

from automl.experiment import Store, load_start_config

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
    training = load_start_config(configs / filename)
    training_run = run(training)
    selection = {"record": "checkpoints", "run_id": training_run, "limit": 100}
    page = reader.read(**selection).payload
    point = max(page["checkpoints"], key=lambda row: row["ordinal"])
    while page["page"]["next_after"] is not None:
        page = reader.read(
            **selection, after=page["page"]["next_after"], through=page["page"]["through"],
        ).payload
        point = max([point, *page["checkpoints"]], key=lambda row: row["ordinal"])

    model = next(part for part in training["components"] if part["role"] == "model")
    scoring = load_start_config(configs / "evaluate.yaml")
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

同じ保存点でも、評価側で選んだモデル、変換、設定に従って予測する。XOR の検証と評価は、呼び出しごとに構成時の変換状態から始める。再測定では保存点の `run_id` と対象の実行をそれぞれ読み、部品設定と固定ソース、データ版と分割をそろえる。状態の適用が可能なモデルで意図して条件を変えた場合は、利用側の実行の設定・ソースと同じ保存点の参照から差を確認できる。祖先の保存点も比較する場合は、保持中の点を指定して同じ評価手順を実行する。

`Accuracy` と `ErrorRate` は一件ずつ測定を残し、集計に採用した ID、予定と測定の件数、正解数、失敗と除外を記録する。`save_predictions: true` を設定すると、採用した二値の予測を評価の `predictions.json` に残す。名前付きバイト列は `read(record="evaluation_blob", evaluation_id=..., name="predictions.json")` で取得できる。

保存済みの予測を再採点するときは、`evaluate.yaml` を作業用にコピーし、元の評価 ID を指定する。次の例では評価 7 が登録した `predictions.json` を採点し、その参照を新しい評価に記録する。元の評価とデータ版、分割、対象サンプルを揃えるかは、再採点の目的に応じて決める。

```yaml
evaluation_input:
  input_kind: evaluation_blob
  input_blob_evaluation_id: 7
  input_blob_name: predictions.json
```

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

配布モデルは有限の座標を受け取り、積特徴、隠れ層への入力、ロジットが使用する浮動小数表現で有限であることを確認する。数値異常が起きたサンプルには失敗理由を記録し、正常に採点したサンプルの測定を保持する。既定の必要件数を満たさない集計は暫定値になる。学習ではバッチの損失と更新後のパラメータも確認する。バッチと周回の平均損失は、有限な平均を得るために中間和の大きさを調整する。二値交差エントロピーの勾配は符号付きロジットから、TinyMLP の隠れ層に逆伝播する勾配は、活性化前の値から求めた sech の因子を二度掛けて計算する。続きでは、シャッフル乱数の保存値と復元結果が数値の型を含めて一致することを検査する。評価中に部品が中断の例外を送出した場合は採点を打ち切り、それまでの測定を保持する。

例えば配布 CSV のテストで ID `104` が欠け、残りの 95 件がすべて正解した場合、Accuracy は 1.0 になる。必要件数が 96 なら集計に `provisional: true` が入り、評価段階は失敗する。`min_count: 95` なら評価が成功する。比較時は指標と合わせてデータ版、分割、採用 ID、件数を確認する。

## 過去の掲載値

旧形式の正本のバックアップ（`project_id=e8fcdc353848802363f92721a5b293c8`）では、TinyMLP は第 50 周回に初めて検証 96/96 に達し、第 100 周回で終了した。積特徴モデルは第 1 周回で検証 96/96 に達した。両方のデータ版は `93bb431703b44ab970222d7d12f795ed957d70bf36f4dc333acdc4df794ff526` で、テストの対象数と測定数は 96、失敗数と除外数は 0 だった。

| モデル | 学習 run | 保存点（周回） | テスト run / evaluation | テスト正解数 |
|---|---|---|---|---|
| TinyMLP | `R6e7327b7120a49b88cf31677a309476c` | `C3afde9b3bba945229c52a1c3c3560925`（100） | `R764eccd695eb4f6d9a0c27829973c77e` / `98b58c4e-60ca-43e4-9b8c-84f6b9774d81` | 96/96 |
| ProductLogistic | `Rf93440d1010249f19ed0eb5d50838b0f` | `C84efd164ba5e460281dc6ede35b63c46`（1） | `R6212d10d2ad744a19561b42701e17d4c` / `e16f3f57-4b11-48f5-b1ec-c4a971e1b36c` | 96/96 |
