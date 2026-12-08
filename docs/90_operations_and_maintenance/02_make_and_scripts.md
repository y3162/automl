# Makefile と運用スクリプト

Makefile は、人がプロジェクトルートで定型作業を実行するための入口とする。通常の操作はターゲット名だけで完結し、その計算機の仮想環境と標準のデータ配置を使う。実験ごとの起動・再開や条件の指定には、Store の公開 CLI・Python API を使う。 [Store の公開 API](../30_detailed_design/01_experiment_api.md)

## Make ターゲット

プロジェクトルートで使うターゲットの用途を示す。

| 操作 | 内容 |
| --- | --- |
| `make venv` / `make venv-examples` | XOR・MNIST と共通基盤のテスト用に `.venvs/examples` を作る。 |
| `make venv-mlflow` | 旧形式の正本の MLflow 同期・閲覧・テスト用に `.venvs/mlflow` を作る。 |
| `make venv-speech-cpu` | `uv` で Python 3.12 と CPU 版 PyTorch を使う音声テスト環境 `.venvs/speech-cpu` を準備する。 |
| `make setup-data` | `.env` に実体パスを設定したコーパスの配置情報と、必要な作業用メタデータを作る。 |
| `make test` / `make test-cpu` | CPU で完結する試験を実行する。 |
| `make test-gpu` | `gpu` マーカー付きの試験を CUDA 環境で実行する。必要な GPU 台数を利用できないときは環境エラーを返す。 |
| `make clean-mock` | テスト用の `data/mock/` を削除する。 |

コーパスを準備する場合は `make venv-examples` を実行する。`.env.example` をひな形に `.env` を記入し、`make setup-data` を実行する。音声コーパスのディレクトリへのリンクは `data/corpora/` に作る。MNIST は 4 ファイルのパスを個別に指定する。`make setup-data CORPUS=mnist` はファイルを照合し、その組に対応する `data/mnist` のリンクを作る。実験では利用するコーパスへのリンクを `external_corpora` に指定する。再構築できる索引と配置情報は `data/work/` に置く。 [外部コーパスの指定](../20_basic_design/06_execution_and_replay.md#パス外部データソース)・[MNIST の準備](../80_examples/mnist/README.md)

`make setup-data` は既定で `.venvs/examples` を使い、`VENV` で変更できる。`make test-cpu` は共通基盤・コーパス・examples を `.venvs/examples`、MLflow を `.venvs/mlflow`、音声手法を `.venvs/speech-cpu` で実行する。初回は `make venv-examples venv-mlflow venv-speech-cpu` で準備する。試験開始前に3環境の依存と PyTorch のビルド種別を確認する。CPU プロファイルは NeMo の読み込み前から Numba の CUDA バックエンドを無効にする。CUDA ドライバ、GPU 可用性照会、Mamba 等の CUDA 拡張は不要。CPU の前処理試験で使う NeMo の配布メタデータに従い、`cuda-bindings` パッケージも仮想環境に入る。examples のみなら `make venv-examples` と `.venvs/examples/bin/python -m pytest -q tests/examples` で確認できる。`make venv` は `make venv-examples` の別名である。

GPU プロファイルは `scripts/setup_speech_v0.sh` で準備した `.venvs/speech-v0` を使う。現行3ケースのうち2ケースが GPU 2台を要求する。全ケースの実行には対応するネイティブホイールと GPU 2台を用意する。報告には CPU と GPU それぞれのコマンドと結果を記載し、実行できない GPU ケースは未検証とする。[CUDA 環境の準備](../80_examples/asr_guided_se/README.md#環境と音源の準備)・[試験の範囲](../50_unit_testing/01_unit_test_design.md#実行方法)

テストで使う小さな入力例は Git で管理する。`make test` は各環境の準備後、実データ用の `.env` を設定する前でも実行できる。pytest は一時ファイル、`tmp_path`、ライブラリのキャッシュに `data/mock/work/` の起動ごとに異なるディレクトリを使う。正本にはケース専用の `data/mock/store/` 配下、またはケース専用の一時プロジェクト配下を使う。 [テスト用の正本](01_data_and_backup.md#テスト用の正本)

## 旧形式の正本の MLflow 表示

旧形式の実験記録を表示するときは、その形式に対応する `automl.mlflow` に旧正本のパスを渡す。Store の履歴参照は `read` を使う。 [Store の公開 API](../30_detailed_design/01_experiment_api.md)

```sh
make venv-mlflow
.venvs/mlflow/bin/python -m automl.mlflow --root data/legacy/store
.venvs/mlflow/bin/mlflow server \
  --backend-store-uri sqlite:///data/legacy/work/mlflow/tracking.db \
  --host 127.0.0.1 --port 5000
```

同期に使った表示 DB を指定してサーバーを起動し、ブラウザーで `http://127.0.0.1:5000` の実験 `AutoML` を開く。

## 音声コーパスの準備

`make venv` を実行し、利用するコーパスの展開済みディレクトリを `.env` に記入する。空欄のコーパスはスキップする。相対パスはプロジェクトルートを基準に解決する。たとえば次の2件を設定できる。[設定のひな形](../../.env.example)

```sh
CORPUS_LIBRISPEECH="/datasets/LibriSpeech"
CORPUS_VOICEBANK_DEMAND="/datasets/VoiceBank+DEMAND"
```

| コマンド | 対象 |
| --- | --- |
| `make setup-data` | パスを設定した全コーパス。 |
| `make setup-data CORPUS=librispeech` | LibriSpeech のみ。[コーパスIDと環境変数の対応](../../src/corpora/catalog.py) |
| `make setup-data JOBS=2` | 音声コーパスを最大2件並列で構築する。既定は4件。 |

`data/work/corpus_index.duckdb` の `corpora.<corpus_id>` には、各コーパス内の相対パスと配布元に由来する属性が入る。LibriSpeech は発話単位、VCTK はマイク別の録音単位、VoiceBank+DEMAND は clean・noisy ペア単位で1行になる。メタデータの集計には直接 SQL を使える。次のクエリは LibriSpeech の公式サブセットごとの発話数を返す。

```sql
SELECT official_subset, count(*) AS utterances
FROM corpora.librispeech
GROUP BY official_subset
ORDER BY official_subset;
```

索引行と対応する音声を読むときは `corpora.index.open_corpus()` を使う。索引行の取得から実体の読取りまで、公開更新を排除する同じ `with` ブロック内で行う。

```python
from pathlib import Path
import soundfile as sf

from corpora.index import open_corpus

with open_corpus(Path.cwd(), "librispeech") as (db, source):
    row = db.execute(
        "SELECT relative_path FROM corpora.librispeech ORDER BY relative_path LIMIT 1"
    ).fetchone()
    if row is not None:
        samples, sample_rate = sf.read(source / row[0])
```

実行時は作業ディレクトリに用意したコーパスへのリンクから素材を取得し、データ部品が保存したレシピと照合基準を使って内容を確かめる。索引と音声を組み合わせる準備処理には `open_corpus()` を使う。 [外部コーパスの指定](../20_basic_design/06_execution_and_replay.md#パス外部データソース)

各コーパスを一時 DB に読み込み、完成したテーブルと検証した実体へのリンクを反映する。WAV のフレーム数は、ビット幅、チャンネル数、ブロック境界が一致する標準ヘッダから求める。ヘッダがその条件に合わないときはデコーダに照会する。公開前に素材の読取に失敗した場合は、従来のリンクとテーブルを保持する。公開中に中断した場合は未完了印が残り、そのコーパスを `open_corpus()` で開く操作が失敗する。`make setup-data CORPUS=<corpus_id>` で再構築し、索引とリンク先の照合が成功すると印を解除する。リンク先の変更にも同じコマンドを使う。

CHiME-3 の派生索引は `make setup-data CORPUS=chime_3` で再構築する。`embedded/F01_141107_020_CAF.CH0.wav` は話者 `F01`、録音 `141107_020`、環境 `caf`、マイク0である。embedded はファイル名の BUS・CAF・PED・STR と CH0〜6 を読み取る。例として `WHERE track='embedded' AND environment='caf'` で該当する録音を取得できる。規則に合わない名前、未知の環境、無効なマイク番号は警告で理由を示し、環境を NULL にする。背景録音は CH1〜6 で、`backgrounds/BGD_150203_010_CAF.CH1.wav` は話者 NULL、環境 `caf`、マイク1である。再構築後の検索結果からサンプルを選び直す場合は新しい Dataset 版を登録する。[CHiME-3 の配布データ](https://www.chimechallenge.org/challenges/chime3/data)・[公式背景雑音ファイル一覧](https://huggingface.co/datasets/chimechallenge/chime3-background-noise/tree/main)

## scripts/ と tools/

- `scripts/` には、このプロジェクトで繰り返す作業の手順を置く。たとえば `make setup-data` から呼ぶスクリプトが、設定されたコーパスを選んで各セットアップ処理を呼ぶ。Makefile の記述は作業の呼び出しに絞る。
- `tools/` には、入力を指定して単独で使う道具を置く。たとえば、二つの公式分割表から追加・除外されたサンプルを調べる道具が該当する。

両方のディレクトリのコードを Git で管理する。
