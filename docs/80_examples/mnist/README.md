# MNIST で AutoML の実行経路を試す

[数字分類](classifier/README.md) と [GAN](gan/README.md) は、同じ MNIST 版を共有する CPU 実験。少数サンプルで学習し、データ使用履歴、保存点、評価集計、予測・生成物が実際につながるかを確認する。

## 初回の準備

プロジェクトルートで `make venv-examples` を実行する。`.env` がなければ `.env.example` をコピーし、非圧縮の IDX ファイルを一つずつ指定する。各ファイルの名前とディレクトリは任意。相対パスはプロジェクトルートを基準に解決する。

```sh
MNIST_TRAIN_IMAGES=/datasets/mnist/train-images-idx3-ubyte
MNIST_TRAIN_LABELS=/datasets/mnist/train-labels-idx1-ubyte
MNIST_TEST_IMAGES=/datasets/mnist/t10k-images-idx3-ubyte
MNIST_TEST_LABELS=/datasets/mnist/t10k-labels-idx1-ubyte
```

```sh
make setup-data CORPUS=mnist
. .venvs/examples/bin/activate
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

`make setup-data` は各 IDX の形式、ファイル長、ラベル値、分割内の画像とラベルの件数を照合し、4 ファイルの配置を `data/work/mnist/idx_paths.json` に一括で反映する。配置は `.env` の指定から再生成できる。配布時の訓練データ 60,000 件のうち先頭 55,000 件が train、末尾 5,000 件が validation。公式テスト 10,000 件が test に対応する。設定の件数制限は各分割を開いた後に適用する。

版 ID は 4 ファイルの役割・件数・SHA-256 と `validation_size` で決まる。これらを保存する正本カタログは `data/store/datasets/mnist/idx.sqlite3` にある。ファイルを移動しても、同じ役割に同じバイト列を指定すれば同じ版になる。sample ID の行番号は各画像・ラベルのペアで 0 から始まる。版を開くと 4 ファイルの構造と識別情報を照合する。取得時には検証したラベルを使い、読み出した画素のバイト列を行ごとのハッシュで照合してから `float32` の 0〜1 に復号する。`automl verify` は外部ファイルがない環境でも正本の版 ID と登録を確認できる。`automl verify --run RUN` では、その実行で使った版を現在の 4 ファイルから読めることも検証する。

## 学習と検証

上の環境を有効にしたシェルで実行する。各タスクのモデル計算・乱数生成は NumPy を使う。実行 ID と段階ごとの状態が表示される。

```sh
python - <<'PY'
from automl.experiment import Experiment

experiment = Experiment("data/store")
for task in ("classifier", "gan"):
    config = f"configs/examples/mnist/{task}/train.yaml"
    run = experiment.start(experiment.branch(), config)
    status = experiment.wait(run)
    print(task, run, status["stages"])
    if status["status"] != "succeeded":
        raise SystemExit(f"{run} ended with {status['status']}: {status['error']}")
    check = experiment.verify(run)
    if not check["ready"]:
        raise SystemExit(check["issues"])
PY
```

`automl history --summary` で分岐元・評価に使った保存点・集計値を一覧できる。`automl verify` は正本全体の履歴と成果物を照合する。復元時は `data/store/` をコピーし、同じ版の外部 IDX を復元先の `.env` に設定して `make setup-data` を実行する。各実行の `automl verify --run RUN` が `ready: true` を返すことを確認する。

`datasets/mnist/catalog.sqlite3` に登録した旧版には、旧正本に紐づく Reader と、その Reader が要求する外部データの配置を使う。新しい登録は `datasets/mnist/idx.sqlite3` に記録する。[正本のバックアップと復元](../../90_operations_and_maintenance/01_data_and_backup.md)

MNIST ディレクトリ内の回帰試験は `.venvs/examples/bin/python -m pytest -q tests/examples/mnist` で実行する。共通の停止・保存・再開試験も含む examples 全体は `.venvs/examples/bin/python -m pytest -q tests/examples` を使う。[テスト手順](../../50_unit_testing/01_unit_test_design.md#実行方法)

正本を MLflow に同期してから、同じ表示用 DB で UI を起動する。分類では訓練損失と正解率、GAN では生成器・識別器それぞれの訓練損失と、検証・テストの識別器損失を比較できる。 [同期コマンドと UI の起動](../../90_operations_and_maintenance/02_make_and_scripts.md#mlflow-の同期と閲覧)

## 公表比較の正本

分類と GAN の比較表は、過去の正本のバックアップ（`project_id=e8fcdc353848802363f92721a5b293c8`）に属する。両タスクの Dataset 版は `9f53140433a2804dd6bcac35ee4b50ab929a4a570e26d3a7d2c7c7fb92b37e05`。各表に記した ID と値は、この正本の履歴・保持された実体との読み取り照合による。新しい実験ではそこで発行された ID を使う。[分類の比較](classifier/README.md#線形モデルと-mlp-の比較)・[GAN の比較](gan/README.md#更新数と学習率の比較)

## 次に追加したい機能

- **評価結果の一括登録**。全件評価すると、現在の `record_result` は画像ごとに書き込みトランザクションを開く。バッチ単位で登録でき、再送時も各測定 ID で重複を判定できれば、10,000 件の公式テストにも同じ履歴を残しやすい。
- **MLflow に表示する成果物の選択**。GAN は検証用とテスト用の生成画像を正本に保存する。設定で `generated.pgm` のような少数の出力を選んでプレビューできると、実行間で生成結果を比較しやすい。
