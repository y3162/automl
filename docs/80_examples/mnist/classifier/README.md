# MNIST の数字分類

[共通手順](../README.md)の分類設定は、訓練分割の先頭 256 枚をエポックごとにシャッフルし、32 枚ずつ 2 エポック学習する。画像を 784 次元に展開し、10 クラスのソフトマックス回帰をミニバッチ SGD で更新する。使用記録には画像 ID、エポック、ミニバッチ、変換の再現条件を残す。[学習設定](../../../../configs/examples/mnist/classifier/train.yaml)

学習の交差エントロピーでは、ロジットの差とバッチ平均を少なくとも `float64` で求める。正解クラスが最大ロジットの場合も他のクラスの確率を損失と勾配に反映する。更新後の状態を保存してから、各エポックで validation の 32 件を測る。現在の実行で最も高い正解率を記録した保存点を選び、同点の場合は先に測定した保存点を選ぶ。選んだ保存点を最後の評価段階で test の 64 件に適用し、`predictions.json` を評価に残す。各評価の `input_checkpoint_id` から測定対象を確認できる。 [評価設定](../../../../configs/examples/mnist/classifier/evaluate.yaml)

続き元の点を候補に加える場合は、保持中の保存点を選んで同じ版・分割・枚数・変換条件で評価し、保存点と測定を比較する。評価指標から何を主張するかに合わせて選択と比較の範囲を決める。

## 変換状態と測定条件

状態付き変換は `export_state` で JSON 値として状態を出力し、`import_state` で復元する。Trainer は更新後の変換状態を重みとともに保存する。学習中の検証、学習後の評価、単独評価は、既定で対象の保存点にある変換状態から測定を始める。評価で生じた変化をその呼び出し内に閉じるため、終了時には呼び出し前の状態に戻す。

Evaluator の settings で `transform_state: fresh` を指定すると、構成時の変換状態から測定を始める。学習中の検証では `validation`、学習後と単独の評価では対象の Evaluator に設定する。保存点から推論した測定には `transform` を含める。`component` で実行設定内の変換を参照し、`position` で適用順を、`reproduction` でその画像に適用した条件を確認できる。モデルの中間層または出力に数値異常があれば評価を失敗させ、それまでの測定を保持する。

## 保存した予測を再採点する

共通手順で表示された分類実行の ID を `RUN` に設定する。この例は評価 ID と出力名で `predictions.json` を参照し、同じサンプルを再採点する。再採点の履歴に元の評価 ID と出力名が残る。

```sh
python - "$RUN" <<'PY'
import sys
from pathlib import Path
from uuid import uuid4

from automl.experiment import Store, load_start_config

store = Store("data/store")
reader = Store("data/store", read_only=True)
run = int(sys.argv[1])
rows = reader.read(record="evaluations", run_id=run).payload["evaluations"]
test = next(row for row in rows if row["ordinal"] == 0)
evaluation_id = test["evaluation_id"]
details = reader.read(record="evaluation", evaluation_id=evaluation_id).payload
config = load_start_config(Path("configs/examples/mnist/classifier/evaluate.yaml"))
version_id = details["measurements"][0]["version_id"]
version = reader.read(record="version", version_id=version_id).payload
for component in config["components"]:
    if component["name"] == "dataset":
        component.setdefault("settings", {})["validation_size"] = version["recipe"]["validation_size"]
    if component["name"] == "evaluator":
        component["settings"]["limit"] = len(details["measurements"])
again = store.start(request_id=uuid4().hex, project_root=Path.cwd(), **config, evaluation_input={
    "input_kind": "evaluation_blob",
    "input_blob_evaluation_id": evaluation_id,
    "input_blob_name": "predictions.json",
}).payload["run_id"]
status = store.wait(request_id=uuid4().hex, run_id=again).payload
print(status)
assert status["state"] == "succeeded", status
PY
```

予測が途中の画像で欠けていると、評価は `failed` になり、それまでの測定は残る。数字の範囲外の値と重複キーは入力を読むときに検査する。元の評価と同じ条件で再採点できたかは、データ版、分割、画像 ID、画像ごとの予測、正解数を照合する。

## 停止した学習の続きを実行する

`automl stop --request-id mnist-stop-1 --run-id "$RUN"` を送った後、`wait` で `interrupted` を確認する。`automl read --read-only --record checkpoints --run-id "$RUN"` で保持されている保存点を確認する。その実行の ID を `origin_run_id`、選んだ保存点 ID を `link_checkpoint_id`、関係を `link_kind="continuation"` として、学習設定を新しい `start` に渡す。

続きでは保存点の画像版を開き、保存点のエポックの検証から再開する。既定で学習用の変換状態を保存点から復元する。Trainer の settings で `transform_state: fresh` を指定すると、重みと進捗を引き継ぎ、学習用の変換を構成時の状態から始める。次の更新順は今回のシードとエポックで決める。この例のミニバッチ SGD は、復元した重みから新しい実行の `learning_rate` で更新し、使用した学習率をエポックごとのログに記録する。続きの使用位置は 1 から始まる。[続きと初期化の規則](../../../20_basic_design/05_checkpoints_and_resume.md)

## 線形モデルと MLP の比較

以下は過去の正本で実行した比較である。各試行は独立した初期状態から学習した。モデルのシードを7、シャッフルのシードを17、学習率を0.25、バッチサイズを32に固定し、毎エポック、同じ検証分割の先頭128枚で正解率を測った。MLP は784次元の入力と10クラスの出力の間に、幅128の ReLU 隠れ層を持つ。

| モデル | 訓練枚数 | 学習エポック数 | 選ばれたエポック | 検証正解数 |
|---|---:|---:|---:|---:|
| 線形（基準） | 256 | 2 | 2 | 100/128 |
| 線形 | 2,048 | 2 | 1 | 111/128 |
| MLP | 2,048 | 2 | 1 | 112/128 |
| 線形 | 2,048 | 6 | 6 | 115/128 |
| MLP | 2,048 | 6 | 5 | 118/128 |

次は同じ5試行の履歴である。学習 run 内の評価 ID から、終了結果の `correct` と `count`、公開集計 `accuracy` を取得できる。各採用保存点の `metric.evaluation_id` と照合した。2,048枚・2エポックの両試行は、第1・第2エポックの正解数が同じで、第1エポックが次の判断の根拠として記録されている。[公表比較の正本](../README.md#公表比較の正本)

| モデル・訓練枚数・エポック数 | 学習 run ID | 採用保存点 ID | 選ばれた検証の評価 ID |
|---|---|---|---|
| 線形・256・2 | `R2cee50d55b6b4c66a73fffdddf9678e7` | `C2c3f149b2c2c48b49dbc1b4da3a54897` | `c5775ac1-b49c-434a-9350-e8a0b710bbd5` |
| 線形・2,048・2 | `R0ffd032ffec34de58ad5917559a8778b` | `Cdc8dfcfae24f447689626b7c002aabef` | `2f6526c3-acb8-4b33-b82a-ccae7841196b` |
| MLP・2,048・2 | `R537125e960764595833c0d89713c04a6` | `Ce7e380ffbc7a4b599408b188d563fd86` | `14bc8496-83cb-4e5f-92f4-020952ce5d94` |
| 線形・2,048・6 | `R25d26f2715134a0b9c13889f9d40d407` | `Ce5e9802923c94123b0afe30885f0d0d3` | `7e83c050-9715-482f-9325-b2b9d3774ec0` |
| MLP・2,048・6 | `R97ec7afee5fb414bb3e66929357a4be5` | `C92e3f59744b74406bdae5cc3fe0859aa` | `1cae4930-11e9-4ccc-bd53-0d5d18434783` |

6エポックの線形モデルと MLP では、使用履歴に記録した384バッチの画像 ID と順序がすべて一致した。MLP は第6エポックで117/128だったため、第5エポックの保存点を採用した。共通手順の学習設定を `configs/examples/mnist/classifier/mlp.yaml` に切り替えると、検証で選んだ保存点を公式テスト全件に適用できる。[MLP の学習・評価設定](../../../../configs/examples/mnist/classifier/mlp.yaml)

| 保存点 | 公式テスト正解数 | 正解率 | テストの run ID | 評価 ID |
|---|---:|---:|---|---|
| 基準の線形モデル・第2エポック | 7,199/10,000 | 71.99% | `Rdd732b6d76f34e5aafc56e575296b753` | `ce5f05d2-3eb6-4ac7-ad73-a83fc1c31691` |
| 2,048枚の線形モデル・第6エポック | 8,817/10,000 | 88.17% | `Rc4b8222b4ac447368f3c722ed1aece84` | `edc42314-e747-44cf-82d4-a36d8e459544` |
| 2,048枚の MLP・第5エポック | 8,987/10,000 | 89.87% | `Re9d0306e42ab4fe3b65f60f199763379` | `d74c8adb-55fa-4ffe-aa86-97bde006df80` |

同じ2,048枚で学習した2モデルの予測を画像 ID ごとに突き合わせると、線形モデルの誤りを MLP が正した画像は389枚、逆に MLP が誤った画像は219枚で、差し引き170枚の改善だった。MLP に残った誤りで最も多かったのは、数字の3を5と予測した122枚だった。この照合に使ったテスト評価の `predictions.json` は、線形が `A69352fff2ff047efaf1ec494d37cc400`、MLP が `A48aac44612064976a1b066da13726966`。
