# MNIST の CPU 実験

非圧縮の IDX を使い、NumPy で [数字分類](classifier/README.md) と [GAN](gan/README.md) を学習する。保存点を指定して評価し、使った画像、測定、集計、予測や生成画像を実行 ID から参照できる。

## 初回の準備

プロジェクトルートで `make venv-examples` を実行する。`.env` がなければ `.env.example` をコピーし、次の 4 変数に展開済み IDX のパスを 1 件ずつ指定する。各ファイルのディレクトリと名前は個別に選べる。相対パスはプロジェクトルートを基準に解決する。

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

`make setup-data` は各 IDX の形式、ファイル長、ラベル値、画像とラベルの件数を照合する。検査に通った 4 ファイルを指すディレクトリへのリンクを `data/mnist` に反映する。学習と評価の `external_corpora` に `mnist` の相対パスを指定すると、データ部品はその宣言から読み取り先を取得する。実行中はその実行が参照する IDX と `data/work/mnist/` の配置を保持する。

公式訓練分割の先頭 55,000 件が `train`、末尾 5,000 件が `validation`、公式テスト 10,000 件が `test` に対応する。各分割を開いてから設定の件数制限を適用する。

データ部品は、4 ファイルの役割・件数・SHA-256 と分割サイズ、画像の変換規則をレシピ版として `store.duckdb` に登録する。サンプル ID の行番号は公式分割ごとに 0 から始まる。保存点からの続きと評価には保存点のデータ版 ID が必要で、その版の基準で 4 ファイルを照合する。再構築した分割とサンプル ID を、版に保存した所属、論理コーパスとサンプルの入力参照にも照合する。取得時には画素のバイト列を行ごとのハッシュで照合してから、0〜1 の `float32` に復号する。

## 学習と評価

プロジェクトルートで次を実行する。分類は `classifier/train.yaml`、GAN は `gan/train.yaml` を指定する。

```sh
automl start --request-id mnist-classifier-1 --config configs/examples/mnist/classifier/train.yaml
```

結果の `run_id` を `RUN` に設定する。新しく実行する場合は新しい要求 ID を使う。同じ要求 ID と引数の再送は、受領済みの実行 ID を返す。

```sh
automl wait --request-id mnist-classifier-1-wait --run-id "$RUN"
automl read --record checkpoints --run-id "$RUN" --limit 10
automl read --record evaluations --run-id "$RUN"
automl read --record evaluation_calls --run-id "$RUN"
```

`wait` の `state` と `stages` に実行と各段階の結果が入る。`evaluation_calls` では検証とテストの呼び出し記録を読める。`read --record usages` では各実行で使った画像を順に参照する。`--limit` を指定した一覧の続きは、応答の `page.next_after` と `page.through` をそれぞれ `--after` と `--through` に渡して取得する。評価 ID を `evaluation` の一件取得に渡すと、入力の保存点 ID、画像ごとの測定結果、測定を参照する集計、名前付きバイト列を確認できる。[公開 API](../../30_detailed_design/01_experiment_api.md)

分類と GAN は、更新後の全パラメータが保持型の `float32` で有限かを確認する。有限の損失を計算できても更新後の値が表現できないと、該当段階は対象パラメータを示して失敗する。失敗した更新の使用記録や学習ログは作らず、確定済みの保存点を保持する。 [分類とGANの回帰試験](../../../tests/examples/mnist/test_mnist_store.py)

## 別の場所で同じデータ版を使う

実行と API 操作を終え、バックアップ手順に従って `store.duckdb` と `blobs/` を一緒にコピーする。コピー先の `.env` に同じ 4 ファイルを設定し、`make setup-data CORPUS=mnist` でリンクを生成する。パスが変わっても同じ役割のファイルが同じバイト列なら元の版を使える。Store の記録は外部データの準備前でも読める。新規実行の受付には解決できるリンクが必要で、保存点を使う評価では IDX の照合も行う。[正本の移行手順](../../90_operations_and_maintenance/01_data_and_backup.md)

MNIST のテストは `.venvs/examples/bin/python -m pytest -q tests/examples/mnist` で実行する。テストは小さな IDX を作り、分類、GAN、停止と続き、データ版の照合、結果の読み出しを検査する。[テスト手順](../../50_unit_testing/01_unit_test_design.md#実行方法)

## 公表比較の正本

分類と GAN の比較表は、過去の正本のバックアップ（`project_id=e8fcdc353848802363f92721a5b293c8`）に属する。両タスクのデータ版は `9f53140433a2804dd6bcac35ee4b50ab929a4a570e26d3a7d2c7c7fb92b37e05`。各表の Run・評価・保存点 ID と値は当時の記録で参照した。Store で再実行した際は、今回の実行で発行された整数 ID を使う。[分類の比較](classifier/README.md#線形モデルと-mlp-の比較)・[GAN の比較](gan/README.md#更新数と学習率の比較)
