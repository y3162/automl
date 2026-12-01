# MNIST の GAN

[共通手順](../README.md)の GAN 設定は、訓練分割の先頭 512 枚から毎回 32 枚を復元抽出して、識別器と生成器を交互に 24 回更新する。8 更新ごとに両モデルの重み・進捗・乱数状態を一緒に保存する。最終保存点の validation と test ではそれぞれ実画像 16 枚と、固定シードから生成した 16 枚の組を測定する。評価器は実画像・生成画像に対する識別器の二値交差エントロピーの平均と、保存画像を使う平均画像 MAE を記録する。[学習設定](../../../../configs/examples/mnist/gan/train.yaml)・[評価設定](../../../../configs/examples/mnist/gan/evaluate.yaml)

## テストの生成画像を開く

共通手順で表示された GAN の実行 ID をシェル変数 `RUN` に設定する。テスト評価の成果物 ID から、16 枚を並べたグレースケール画像のパスを取得できる。

```sh
python - "$RUN" <<'PY'
import sys
from automl.experiment import Experiment

ex = Experiment("data/store", read_only=True)
run = sys.argv[1]
evaluations = ex.list_evaluations(run, limit=100)["evaluations"]
test = next(e for e in evaluations if e["conditions"].get("split") == "test")
grid_id = test["result"]["sample_grid"]
artifact = next(a for a in ex.history(run)["artifacts"] if a["id"] == grid_id)
print(test["target"]["checkpoint_id"], ex.root / artifact["files"]["generated.pgm"]["path"])
PY
```

別の枝で同じ保存点から再生成するには、表示した保存点 ID を `CHECKPOINT` に、`automl branch` で得た枝 ID を `BRANCH` に設定し、`automl start --branch "$BRANCH" --evaluate "$CHECKPOINT"` を実行する。`automl wait` の後に同じ手順で結果を参照できる。

## 学習更新の数値回帰

CPU の NumPy で SGD 1 回を検査する。識別器は実画像と生成画像それぞれの平均損失を等重みで平均し、生成器は生成画像ごとの損失を平均する。バッチ 1 件と複数件の固定入力を使い、重みとバイアスの更新前後の差を学習率 `0.125` で割った値を、独立に計算した平均損失の `float64` 中心差分（刻み `1e-5`）と比較する。非有限値を拒否し、絶対差 `2e-6` 以下を要求する。同じバッチを 2 回連結しても平均損失とパラメータ更新が一致し、入力の勾配は同じ行の寄与を合計すると一致することを確認する。[回帰テスト](../../../../tests/examples/mnist/test_gan_gradients.py)

## 更新数と学習率の比較

初期化、訓練画像512枚、バッチサイズ32を固定した。生成器の比較には、実画像と生成画像をそれぞれ平均し、2枚の平均画像の対応する784画素について平均絶対誤差（MAE）を求めた。生成側は保存した PGM を28×28の画像に切り分け、画素値を255で割った。検証には先頭16枚と乱数シード11を使った。

| 更新数 | 学習率 | 保存間隔（更新） | 検証の識別器損失 | 検証の平均画像 MAE |
|---:|---:|---:|---:|---:|
| 24 | 0.05 | 8 | 0.08374 | 0.38124 |
| 96 | 0.05 | 32 | 0.02703 | 0.37880 |
| 96 | 0.2 | 32 | 0.01008 | 0.36453 |
| 384 | 0.2 | 96 | 0.01506 | 0.28210 |

検証の識別器損失は、各学習 run 内の評価が公開した `discriminator_loss`。次表の最終保存点と画像は、その評価の `target.checkpoint_id` と終了結果の `sample_grid` に一致する。[公表比較の正本](../README.md#公表比較の正本)

| 更新数・学習率 | 学習 run ID | 最終保存点 ID | 検証の評価 ID |
|---|---|---|---|
| 24・0.05 | `R8d889d243a1d4f51a6e50da8472caef7` | `C18c5739f7b9942c7be9f67d999332fd5` | `7ed566b5-6a13-4fb1-b93d-ca74f9a032d0` |
| 96・0.05 | `R0a33df06053c47f790cdfb76cc049efc` | `Cd8293478c45a4048874b5e689d68453c` | `452e2217-4d5a-4136-8395-b65d1189683b` |
| 96・0.2 | `R0a7f5c32c4c544febf20f9349da64e7a` | `C899449fbfb6d45219c048ae2259fa13f` | `c1899343-9931-4636-8615-82dfc6f32466` |
| 384・0.2 | `Re1b5514dba8b40de94bf13dba586212b` | `C14c2eb86046e43d7946e6620286b900c` | `0dc4e440-fc3b-4411-9fa2-6ce96b6e7a2a` |

平均画像 MAE の出典は次のとおり。履歴にある評価順の実画像 ID と保持された PGM を使って再計算すると、4行とも掲載桁まで一致する。

| 更新数・学習率 | 検証の PGM 成果物 ID | 再計算した MAE | 当時の MAE の記録 |
|---|---|---:|---|
| 24・0.05 | `A10ac975e528840588b56cabdb244420a` | 0.381238433 | 384更新の run の判断 `51002272-fc30-46fd-a5f2-c731088c3e84` に基準値として記載 |
| 96・0.05 | `Af0482168cfe640a680390410e80d345d` | 0.378796206 | 当時の計算値は正本の集計・判断に見つからず、保存画像から照合 |
| 96・0.2 | `A20f3f40f0a7a42c69448851cddf405b7` | 0.364531750 | この run の判断 `9bb3631f-82d5-40b1-9f0a-2d67157f9acd` に記載 |
| 384・0.2 | `A7895a5825ccd4fc0b13d641e3370571b` | 0.282095338 | この run の判断 `51002272-fc30-46fd-a5f2-c731088c3e84` に記載 |

検証の平均画像 MAE で384更新を選んだ。テストの先頭64枚とシード12では、基準の24更新と比べて MAE が 0.38398 から 0.29236 に下がった。生成画像では背景が暗くなり、中央に明るい領域が現れた。個々の数字の輪郭はまだ不鮮明だった。共通手順の学習設定を切り替えると、この比較で選んだ条件を実行できる。[384更新の設定](../../../../configs/examples/mnist/gan/384_steps.yaml)

テストは上の学習 run の最終保存点を使った追加評価である。各テスト run の `decision_recorded` にある MAE、64枚・シード12の条件、PGM 成果物 ID を評価の終了結果と照合した。

| 更新数 | テストの run ID | 評価 ID | PGM 成果物 ID | MAE を記録した判断 ID |
|---:|---|---|---|---|
| 24 | `R2abb00691a2948ceb1d9260e85d2723b` | `9099c368-93df-442a-b3b9-09cac9389b97` | `A93993f70c28649138c0ba1f7711a3601` | `9716c027-b8b4-4aed-af50-67f8b2e0992c` |
| 384 | `R59a2d1e53d204008bde2a3c841c596c2` | `b5f40de9-d897-4686-acaf-f1e729ddeb84` | `A989a53b263294041ac39c29a67a82aaf` | `31daf12d-6e7a-4841-80ea-37b7d850e9b0` |

## 新しい保存点で比較を実行する

共通の初回準備を済ませ、プロジェクトルートで次を実行する。各条件の学習が成功するまで待ち、24更新と384更新の学習終了時の具体保存点を取得する。両方の保存点に同じ追加評価を実行するため、24更新の初期設定で測る test 16枚に加え、比較用の test 64枚の結果が残る。

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venvs/examples/bin/python -m examples.mnist.gan.compare --root data/store
```

追加評価では評価器の split・件数・シードだけを指定し、保存点の2モデル・設定・固定ソース・Dataset 版を引き継ぐ。検証は validation の先頭16枚とシード11、テストは test の先頭64枚とシード12。各評価の先頭で NumPy の `default_rng(seed)` を作り、実画像1枚ごとに順番に `standard_normal((1, 16), dtype=np.float32)` を1回呼ぶ。比較手順は両条件で実画像の版・IDと順序、生成インデックス、潜在次元、NumPy 版、乱数生成器、形状、型、呼出順が一致することを確かめる。[比較コマンド](../../../../src/examples/mnist/gan/compare.py)・[検証条件](../../../../configs/examples/mnist/gan/comparison_validation.yaml)・[テスト条件](../../../../configs/examples/mnist/gan/comparison_test.yaml)

出力される4行は今回の測定で、各行に学習 run・更新数・学習率・保存点、評価 run・evaluation ID、データ版・分割・件数・シード、画像の成果物 ID、識別器損失と平均画像 MAE がある。評価結果の `sample_grid` は保存した `generated.pgm` を指す。`get_aggregate(run, evaluation_id, "mean_image_mae")` の `conditions` から画像 ID と計算条件を、`read_aggregate_inputs` から実画像に対応する測定 ID を順に取得できる。

平均画像 MAE には、保存した P5 PGM のバイト列を使う。28×28画素のタイルを左上から行優先で実画像数だけ取り出し、末尾の未使用タイルを除く。生成画像の uint8 画素を浮動小数で平均して255で割り、実画像も0〜1の尺度でサンプル方向に平均する。得られた2枚の平均画像の画素ごとの差の絶対値を784画素で平均する。識別器損失は個々の実・生成画像の logits から集計する。24更新・学習率0.05と384更新・学習率0.2では更新数と学習率の両方が変わる。この MAE が表すのは平均画像の近さで、個々の生成画像の品質や多様性は直接測れない。[算出実装](../../../../src/examples/mnist/gan/experiment.py)・[既知画像と保存画像による照合](../../../../tests/examples/mnist/test_gan.py)
