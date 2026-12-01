# Makefile と運用スクリプト

Makefile は、人がプロジェクトルートで定型作業を実行するための入口とする。通常の操作はターゲット名だけで完結し、その計算機の仮想環境と標準のデータ配置を使う。実験ごとの起動・再開や条件の指定には、Experiment の公開 CLI・Python API を使う。 [Experiment の公開インターフェース](../30_detailed_design/01_experiment_api.md)

## Make ターゲット

プロジェクトルートで使うターゲットの用途を示す。

| 操作 | 内容 |
| --- | --- |
| `make venv` / `make venv-examples` | XOR・MNIST と共通基盤のテスト用に `.venvs/examples` を作る。 |
| `make venv-mlflow` | MLflow の同期・閲覧・テスト用に `.venvs/mlflow` を作る。 |
| `make venv-speech-cpu` | `uv` で Python 3.12 と CPU 版 PyTorch を使う音声テスト環境 `.venvs/speech-cpu` を準備する。 |
| `make setup-data` | `.env` に実体パスを設定したコーパスの配置情報と、必要な作業用メタデータを作る。 |
| `make test` / `make test-cpu` | CPU で完結する試験を実行する。 |
| `make test-gpu` | `gpu` マーカー付きの試験を CUDA 環境で実行する。必要な GPU 台数を利用できないときは環境エラーを返す。 |
| `make clean-mock` | テスト用の `data/mock/` を削除する。 |

コーパスを準備する場合は `make venv-examples` を実行する。`.env.example` をひな形に `.env` を記入し、`make setup-data` を実行する。音声コーパスのディレクトリへのリンクは `data/corpora/` に作る。MNIST は 4 ファイルのパスを個別に指定し、`make setup-data CORPUS=mnist` で一つの配置情報として反映できる。再構築できる索引と配置情報は `data/work/` に置き、`data/store/` に確定したデータセット版、登録済みレシピ、人手による訂正を保持する。[MNIST のファイル設定と検証](../80_examples/mnist/README.md#初回の準備)

`make setup-data` は既定で `.venvs/examples` を使い、`VENV` で変更できる。`make test-cpu` は共通基盤・コーパス・examples を `.venvs/examples`、MLflow を `.venvs/mlflow`、音声手法を `.venvs/speech-cpu` で実行する。初回は `make venv-examples venv-mlflow venv-speech-cpu` で準備する。試験開始前に3環境の依存と PyTorch のビルド種別を確認する。CPU プロファイルは NeMo の読み込み前から Numba の CUDA バックエンドを無効にする。CUDA ドライバ、GPU 可用性照会、Mamba 等の CUDA 拡張は不要。CPU の前処理試験で使う NeMo の配布メタデータに従い、`cuda-bindings` パッケージも仮想環境に入る。examples のみなら `make venv-examples` と `.venvs/examples/bin/python -m pytest -q tests/examples` で確認できる。`make venv` は `make venv-examples` の別名である。

GPU プロファイルは `scripts/setup_speech_v0.sh` で準備した `.venvs/speech-v0` を使う。現行3ケースのうち2ケースが GPU 2台を要求する。全ケースの実行には対応するネイティブホイールと GPU 2台を用意する。報告には CPU と GPU それぞれのコマンドと結果を記載し、実行できない GPU ケースは未検証とする。[CUDA 環境の準備](../80_examples/asr_guided_se/README.md#環境と音源の準備)・[試験の範囲](../50_unit_testing/01_unit_test_design.md#実行方法)

テストで使う小さな入力例は Git で管理する。`make test` は各環境の準備後、実データ用の `.env` を設定する前でも実行できる。pytest は一時ファイル、`tmp_path`、ライブラリのキャッシュに `data/mock/work/` の起動ごとに異なるディレクトリを使う。正本にはケース専用の `data/mock/store/` 配下、またはケース専用の一時プロジェクト配下を使う。 [テスト用の正本](01_data_and_backup.md#テスト用の正本)

## MLflow の同期と閲覧

実験を実行済み、またはバックアップから `data/store/` を復元済みのプロジェクトルートで実行する。同期コマンドが成功したら、同じディレクトリでサーバーを起動する。

```sh
make venv-mlflow
.venvs/mlflow/bin/python -m automl.mlflow --root data/store
.venvs/mlflow/bin/mlflow server \
  --backend-store-uri sqlite:///data/work/mlflow/tracking.db \
  --host 127.0.0.1 --port 5000
```

サーバーを起動した計算機のブラウザーで `http://127.0.0.1:5000` を開き、実験 `AutoML` を選ぶ。別の計算機からはそのホストの画面またはポート転送を使う。標準配置では同期先の SQLite DB が `data/work/mlflow/tracking.db`、成果物のコピーが `data/work/mlflow/artifacts/` にできる。空の作業領域でも、復元した正本だけを指定すれば表示用の DB を構築できる。

同期は一度の反映で終了する。履歴を追加したら同期コマンドを再実行する。通常同期では同期先を確認し、完全反映済みの時点から正本の指標の追記を取り込む。`--full` は一つの正本スナップショットから指標履歴、MLflow に表示される最新値、設定と来歴を全件照合する。`--root` は対象とする一つの対応形式の正本を指す。別の SQLite DB を使う場合は同期の `--tracking-uri` と、UI 起動時の `--backend-store-uri` を同じ URI に揃える。別のディレクトリから起動する場合は SQLite の絶対パスを使う。稼働中のリモート Tracking サーバーを使う場合は、その URL を `--tracking-uri` で指定し、同じサーバーの UI を開く。リモート同期では、その同期先に書くすべてのコピーが共有するロックファイルを `--lock-path` で指定する。[同期の前後関係と診断](../20_basic_design/02_history_and_artifacts.md#mlflow-trackingへの記録)

`automl/lineage.json` には、固定したデータ版、各評価が開いた版・使用した分割、採点した予測の生成元、診断履歴が含まれる。指標キーは `automl.mlflow.decode_metric_key()` で元のフィールドに戻せる。

旧形式や指標履歴と表示値に矛盾がある同期先を再構築するには、同じ正本を指定し、新しい MLflow 実験名で同期する。同期が成功したら UI で新しい実験を開く。

```sh
.venvs/mlflow/bin/python -m automl.mlflow --root data/store --experiment AutoML-rebuilt --full
```

以前のバックアップの結果を閲覧する場合も、選んだ復元時点を新しい同期先へ同期する。表示 DB と表示用成果物は `work` の派生データである。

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

固定済みの Dataset 版から読む実装では、正本に記録した相対パスとハッシュを使う。`open_corpus(..., retained=True)` で実体パスを確定し、有効期間内に照合と読取を行う。派生索引の再構築前にもこの入口を使える。索引と音声を組み合わせる準備処理は通常の `open_corpus()` を使う。

各コーパスを一時 DB に読み込み、完成したテーブルと検証した実体へのリンクを反映する。公開前に素材の読取に失敗した場合は、従来のリンクとテーブルを保持する。公開中に中断した場合は未完了印が残り、そのコーパスを `open_corpus()` で開く操作が失敗する。`make setup-data CORPUS=<corpus_id>` で再構築し、索引とリンク先の照合が成功すると印を解除する。リンク先の変更にも同じコマンドを使う。

CHiME-3 の派生索引は `make setup-data CORPUS=chime_3` で再構築する。`embedded/F01_141107_020_CAF.CH0.wav` は話者 `F01`、録音 `141107_020`、環境 `caf`、マイク0である。embedded はファイル名の BUS・CAF・PED・STR と CH0〜6 を読み取る。例として `WHERE track='embedded' AND environment='caf'` で該当する録音を取得できる。規則に合わない名前、未知の環境、無効なマイク番号は警告で理由を示し、環境を NULL にする。背景録音は CH1〜6 で、`backgrounds/BGD_150203_010_CAF.CH1.wav` は話者 NULL、環境 `caf`、マイク1である。再構築後の検索結果からサンプルを選び直す場合は新しい Dataset 版を登録する。[CHiME-3 の配布データ](https://www.chimechallenge.org/challenges/chime3/data)・[公式背景雑音ファイル一覧](https://huggingface.co/datasets/chimechallenge/chime3-background-noise/tree/main)

## scripts/ と tools/

- `scripts/` には、このプロジェクトで繰り返す作業の手順を置く。たとえば `make setup-data` から呼ぶスクリプトが、設定されたコーパスを選んで各セットアップ処理を呼ぶ。Makefile の記述は作業の呼び出しに絞る。
- `tools/` には、入力を指定して単独で使う道具を置く。たとえば、二つの公式分割表から追加・除外されたサンプルを調べる道具が該当する。

両方のディレクトリのコードを Git で管理する。
