# CPU 監査40件の改修・検証記録

この記録は旧形式の実装と当時の実行結果を対象とする。当時のファイルの内容は Git の `ea93972` で確認できる。Store の契約の確認には現在のテスト設計を使う。 [テスト設計](01_unit_test_design.md)

監査対象と改修開始時の HEAD は `fbb790d316cca62428faf53b9226791f1b455df6`。開始時の `y3162/automl` の作業ツリーに差分はなかった。監査時点では高7件・中22件・低11件、CPU テスト256件成功・GPU 専用3件スキップだった。元の観測値と実行 ID は [監査 CSV](../../data/work/audits/fbb790d316cc-cpu-review.csv) にある。CSV の SHA-256 は `a17f88cad660d80e6f85d60a0e1d949333ee007e7fe27d5f5c64430360c5ef06`。

## CPU で実行した検証

プロジェクトルートで、試験用の一時領域を `data/mock/work/audit-integration-5NdZLDdQ/` に置いて次を実行した。各 pytest プロセスの DB・キャッシュ・コピー元と先はさらにケース別に分かれる。

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 make test
```

最終の `make test` は終了コード0。対象のソース、設定、テストは実行前後で一致した。[最終実行ログ](../../data/mock/work/audit-integration-5NdZLDdQ/make-test-verified.log)

| テスト環境と対象 | 成功 | スキップ | 失敗 |
|---|---:|---:|---:|
| examples（共通基盤・コーパス・examples） | 272 | 0 | 0 |
| MLflow | 10 | 0 | 0 |
| speech-v0 | 43 | 3 | 0 |
| **合計** | **325** | **3** | **0** |

スキップは CUDA デバイス2台を使う2件と CUDA fused scan を使う1件。依存環境不足によるスキップは0件。SQLAlchemy の非推奨警告1件、PyTorch の `weight_norm` に関する警告2件が出た。実 GPU での数値一致、Parakeet による VoiceBank 全824発話の再測定、速度・メモリ削減率の計測は実施していない。

開発途中の全体実行では、最初の試験グループでそれぞれ229件成功・32件失敗、240件成功・30件失敗となり、後続グループは開始されなかった。入力コピーの識別情報やデータ版の登録を変更中に、受付済みの親プロセスと実行時に捕捉したソースが異なる事例を含む。該当する復元・競合・データ検証を新しいプロセスで試験し、統合後に全グループを先頭から実行した。

- 既存の examples（Python 3.13.9）、MLflow（同 3.13.9、MLflow 3.18.0）、speech-v0（Python 3.12.13、torch / torchaudio 2.6.0+cu124、NeMo 3.0.0）の各環境で、Makefile の依存 import を確認した。`CUDA_VISIBLE_DEVICES=''` を使った。Linux x86_64 の構築済み環境で CPU 動作を確認した。
- `.venvs/examples/bin/python -m pytest -q --collect-only tests/examples` で、その時点の170件に `tests/examples/test_training_recovery.py` の19件が含まれることを確認した。Makefile と共通ハーネスは pytest の基準ディレクトリ、一時領域、ライブラリキャッシュをケースごとに `data/mock/` に置く。3環境の事前確認・収集のファイルアクセスを追跡し、speech の Lhotse、NumPy、Torch の書き込み先も確認した。

音声環境の初回構築には追加の条件がある。GPU を隠した状態で、セットアップ末尾のネイティブ Mamba import 相当を `.venvs/speech-v0/bin/python tests/pytest_workspace.py torch causal_conv1d_cuda selective_scan_cuda mamba_ssm.ops.selective_scan_interface` で別途試したところ、Triton の `0 active drivers` で終了コード1だった。CPU テストの事前確認とは別に実行した構築条件の確認である。

## 実コピーによる移行・復元

`.venvs/mlflow/bin/python -B -m pytest -q` で以下の3ケースを指定し、3件成功。試験用のコピー元・先と MLflow DB・成果物は、いずれもプロジェクトの `data/mock/` 配下に置いた。

- `tests/automl/test_mlflow.py::test_export_retry_and_projection_rebuild` は小さな XOR CSV で学習・評価の成功を待つ。停止した `original/data/store` を `restored/data/store` へ実コピーし、CSV・作業キャッシュを含む `original/` を退避した。コピー先の空の `data/work` から全履歴・project_id の一致、全体と run 別の verify を確認した。同期先に SQLite と成果物を再構築し、指標の値・step・時刻、設定、来歴を比較した。コピー先で具体保存点から新しく評価を実行し、固定ソース、データ版、test の対象と予測・正解も照合した。
- `tests/automl/experiment/test_evaluations.py::test_pages_keep_scope_state_and_boundary_after_copy` はコピー元退避後の履歴ページとカーソルを照合した。`tests/examples/xor/test_data.py::test_csv_version_reuse_and_backup_preserve_the_original_labels` はコピー先で固定 CSV の正解を確認した。
- VoiceBank の試験では登録済みの正本と小さな WAV をコピーし、元のディレクトリを退避した。コピー先で検索索引を再構築し、分割と標本の順序、波形、全体監査を確認した。
- No.35 の閲覧手順も別のケース `data/mock/work/mlflow-integrated.BjdL5s3C/` で実行した。コピー元を削除し、空の作業領域から `python -m automl.mlflow --root data/store` で再構築した。MLflow 3.18.0 の `mlflow server --backend-store-uri sqlite:///data/work/mlflow/tracking.db --host 127.0.0.1 --port 5000` を起動し、トップページと MLflow run `fd34e32a429d43e4964b63fd2d3e2299` の取得 API がともに HTTP 200 を返した。API が返した AutoML run は `R24f1c293c73d4eb4b75529bac27928da`、同期状態は `synced`。同じ移行先で全体 verify は14項目、run 別は13項目が `ready=True`（issues・warnings 各0）。53エントリの ZIP の SHA-256 と `source_id` が一致し、展開キャッシュを再構築できた。確認後に server を停止した。

古いコピー・分岐したコピーについては、`.venvs/mlflow/bin/python -m pytest -q tests/automl/test_mlflow.py` の10件が CPU で成功した。分岐した2つの実コピーから2プロセスで同じ SQLite へ初回同期すると1件だけが成功した。完了版の反映後と途中失敗後のいずれも、古い版・分岐版からの通常同期と full で既存の表示が保たれた。正常な再送後に指標・設定・来歴を照合した。

## 新規比較の実測値

以下の2ケースは、チェックアウトのソースと配布設定を各ケースの `project/` にコピーし、プロジェクトルートから始めて独立に実行した。比較は CPU で行い、一時ファイル・キャッシュと測定出力をそれぞれの試験領域に置いた。

### XOR

配布 CSV を入力に、文書の Python コードをケース内の `compare.py` に取り出して実行した。正本の `project_id` は `81e9bf8fd972c1cfb98c4a4026787ba8`。[XOR の比較手順](../80_examples/xor/README.md)

```sh
repo=$PWD
case_id=xor-comparison-8kdiz5v9
cd "$repo/data/mock/work/$case_id/project"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src" TMPDIR="$PWD/../tmp" XDG_CACHE_HOME="$PWD/../cache"
"$repo/.venvs/examples/bin/python" - "$repo/data/mock/store/$case_id" < ../compare.py | tee ../output.txt
"$repo/.venvs/examples/bin/python" - "$repo/data/mock/store/$case_id" < ../verify_runs.py | tee ../verify.json
```

両モデルとも固定 CSV 版 `93bb431703b44ab970222d7d12f795ed957d70bf36f4dc333acdc4df794ff526` の同じ順序の test 96件を評価した。計画96件、実測96件、`complete=True`、失敗・除外0件、accuracy 1.0。全体 verify の35項目と4件の run 別 verify（13、7、7、7項目）はすべて `ready=True` で、issues・warnings・削除保留は0件だった。実測ログと検証結果は `data/mock/work/xor-comparison-8kdiz5v9/output.txt` と同じディレクトリの `verify.json` にある。

| モデル | 更新数 | 学習終了時の具体保存点 | テスト run / evaluation |
|---|---:|---|---|
| TinyMLP | 100 | `Rab7b3b6a5da94d8f8c6166ff7ad5d7be-C000004` | `R498c0e68a93d4287935ffd5b92ffb7fd` / `b1baa84d-3d5d-4f70-aaea-12da8aa26a37` |
| ProductLogistic | 1 | `Rc86aca48762e42338730d27dccb6e979-C000001` | `R9c22e5b2904d44f499d47b163b5e08ed` / `d7dae72c-bac5-4181-83b0-9f2c77cff7ec` |

### MNIST GAN

試験用 IDX（train 5,512枚、test 64枚）から作った固定版 `a41fe51da2df957eefdcfe62d31fdf3e7e94d6009a077629bda085cb56f3354c` を使用した。正本の `project_id` は `81da0ceb8acb7f2180676fe7709c31f0`。表は今回の試験入力による計算結果である。[過去の比較表と出典](../80_examples/mnist/gan/README.md)

```sh
repo=$PWD
case_id=gan-final-htxJIMMk
work="$repo/data/mock/work/$case_id"
cd "$work/project"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
"$repo/.venvs/examples/bin/python" -m examples.mnist.gan.compare \
  --root "$repo/data/mock/store/$case_id" > "$work/result.jsonl"
```

| 更新数 / 学習率 | 学習終了時の具体保存点 | 分割・枚数・seed | 評価 run / evaluation | PGM 成果物 | 識別器損失 | 平均画像 MAE |
|---|---|---|---|---|---:|---:|
| 24 / 0.05 | `Rdd29c85b6a19416bbc17e29ce82e3ba9-C000003` | validation・16・11 | `R80db2dbf0bc147b2b399caac52bdfdf4` / `5197d9c3-e080-4a59-a9b5-ac121db5eafe` | `Ac412194132eb46689e5bae5c5d7094dc` | 1.0001878771978159 | 0.06582413576743645 |
| 24 / 0.05 | `Rdd29c85b6a19416bbc17e29ce82e3ba9-C000003` | test・64・12 | `Ree18e16029f84308b391a60d2e67e51c` / `3a51206f-af5d-460a-80df-1cac6c972a6d` | `Ab9760691b9f04d3ba5b4a38fcffc8d08` | 0.9836589342490476 | 0.07605455400644517 |
| 384 / 0.2 | `R14401c5142e3424a87ba7768ac08abc1-C000004` | validation・16・11 | `R39f23b1efdc14afab1878251a027e553` / `761fa953-a31b-4bf7-874e-4343e6363fce` | `A8f7b7e3003114827bab55788f20445ab` | 5.542872967843162 | 0.04559667570711285 |
| 384 / 0.2 | `R14401c5142e3424a87ba7768ac08abc1-C000004` | test・64・12 | `Rfe13db4d900e40ae827e9aa978cc5cdf` / `7ecd241c-8571-4755-b00b-d97f503ec9ca` | `A47198b8e676c476d847326758fa58c2b` | 5.327845673855337 | 0.031135261200195625 |

4評価で固定版・分割・実画像 ID の順序・潜在次元・乱数条件を照合した。続いて同じ作業ディレクトリで `Experiment(root, read_only=True)` の `verify()` と6件の `verify(run)` を実行した。全体65項目、各 run は実行順に15、8、8、17、8、8項目で、すべて `ready=True`、issues・warnings・削除保留は0件だった。各行の出力は `data/mock/work/gan-final-htxJIMMk/result.jsonl`、検証結果は同じディレクトリの `verify.json` にある。

## 対応表

番号は CSV と共通。検証欄には、判定に使う操作またはテストと、その観測対象を記した。No.1・3・37 については、改修後レビューで再現した条件とその後の検証結果を末尾に追記した。[改修後レビューの追補](#改修後レビューの追補)

| No. | 利用者から見た変更・確認内容 | 主な変更ファイル | 検証方法 | 判定 |
|---:|---|---|---|---|
| 1 | 保存点のモデル定義とプロジェクト内補助モジュールを固定ソースから復元する。意図的に現在ソースを比較する評価には生成元と比較元を記録する。 | [frozen_import.py（初回実装）](https://github.com/y3162/automl/blob/f9a72cce6efba1eb607e4c434606e4b33810380d/src/automl/experiment/frozen_import.py)、[api.py](../../src/automl/experiment/api.py)、[runtime.py](../../src/automl/experiment/runtime.py) | [再評価テスト](../../tests/automl/experiment/test_evaluation_runtime.py)で通常 import、動的 import、`import importlib.util` 経由の動的 import の計算結果を照合。[XOR の再評価](../../tests/examples/xor/test_experiment.py)で比較後も保存点本来のモデルを選べることを確認。 | 解決済み |
| 2 | 保存元の具体 ID・所有 run・種別・状態ファイルと、消費側コピーの記録を照合する。元保存点の削除後も過去の照合に必要な識別情報を保持する。 | [artifacts.py](../../src/automl/experiment/artifacts.py)、[store.py](../../src/automl/experiment/store.py)、[recovery.py](../../src/automl/experiment/recovery.py) | 全体と run 別の `verify` で別保存点へのすり替えを検出。削除前の受付の再送、削除後の新規利用拒否、消費側コピーの破損を [XOR のバックアップ試験](../../tests/examples/xor/test_experiment.py)で照合。 | 解決済み |
| 3 | MNIST の論理版を IDX と分割条件に結び付け、索引の ID・順序・ラベル・分割の対応を検証する。 | [MNIST Dataset](../../src/examples/mnist/data.py)、[IDX の準備](../../src/examples/mnist/prepare.py)、[Dataset の設計](../30_detailed_design/05_dataset.md) | [MNIST の版試験](../../tests/examples/mnist/test_mnist_data.py)でラベル変更・欠落等を登録前にも登録後にも検出。正しい再構築で同じ版と画素・正解を得る。 | 解決済み |
| 4 | 保存受付と使用記録の追加は学習ステージの終了で締め切る。受理済みの保存と同内容の再送、終了後の判断記録を扱う。 | [training.py](../../src/automl/experiment/training.py)、[書き込み中の保存の識別](../../src/automl/experiment/checkpoint_writes.py)、[store.py](../../src/automl/experiment/store.py) | [学習履歴の試験](../../tests/automl/experiment/test_training.py)で終了と受付を競合させ、新規要求の拒否、同一再送、状態保存と使用範囲確定を確認。 | 解決済み |
| 5 | 評価要求の同一性に `planned` を含める。計画評価の成功には対象の準備・実測開始・終了と必要な集計公開を要する。 | [evaluations.py](../../src/automl/experiment/evaluations.py)、[runtime.py](../../src/automl/experiment/runtime.py)、[worker.py](../../src/automl/experiment/worker.py) | [評価実行時の試験](../../tests/automl/experiment/test_evaluation_runtime.py)で内部・計画の ID 衝突、予約だけの成功、必須集計の欠落を検査。保存済み結果の再集計はモデルなしで実行。 | 解決済み |
| 6 | VoiceBank は JSONL の行、重複 ID、分割、素材指定を確認し、保持済み実体と対応付けて版を登録する。 | [VoiceBank Dataset](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/data.py)、[行検証・監査](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/catalog.py)、[登録処理](../../src/automl/dataset/catalog.py) | [登録の回帰試験](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_voicebank_recipe.py)で不正入力の拒否、訂正再試行、成功後の再送、異常登録を含む全体監査を照合。 | 解決済み |
| 7 | 同期先を共有するプロセスをロックし、正本の継続を履歴の識別子で確認する。古いコピー・分岐したコピー・継続性不明の入力では自動上書きしない。途中失敗後も受付済みの状態を保護する。 | [mlflow.py](../../src/automl/mlflow.py)、[store.py](../../src/automl/experiment/store.py) | [MLflow 統合試験](../../tests/automl/test_mlflow.py)で停止中に実コピーし、同 revision の分岐・数値だけ進んだ分岐・古いコピーの出力不変を比較。別プロセスの同時初回同期も実施。 | 解決済み |
| 8 | アクティブな run は revision が同じでも同期前に生死を照合する。書き込み可能なら終了を正本に確定し、未確認の観測には `state_confirmed=False` を付ける。 | [engine.py](../../src/automl/experiment/engine.py)、[store.py](../../src/automl/experiment/store.py)、[mlflow.py](../../src/automl/mlflow.py) | [状態確定の試験](../../tests/automl/test_mlflow.py)でリモートホスト、後着の終了証跡、読み取り専用、正本への書き込み失敗と正常な確定後のタグ・状態を照合。 | 解決済み |
| 9 | カタログの形式に監査関数とその固定ソースを対応付ける。登録時と全体監査で同じ形式を使い、対応するコードが読めなければ理由を返す。 | [catalog.py](../../src/automl/dataset/catalog.py)、[frozen_import.py（初回実装）](https://github.com/y3162/automl/blob/f9a72cce6efba1eb607e4c434606e4b33810380d/src/automl/experiment/frozen_import.py)、追補の [audit_reader.py](../../src/automl/dataset/audit_reader.py) | [独自カタログの移行試験](../../tests/automl/dataset/test_catalog_source.py)で run のない独自カタログと補助モジュールを用意し、元環境を外したコピーで監査。監査コードを取得できない場合の `ready` と理由も検査。追補で標準ライブラリ経由の読み込み、不適合な成功登録、WAL 上の同時登録を再検証。[今回の実測](#カタログ監査の再検証) | 解決済み（追補で再確認） |
| 10 | 保存点の ID は run ごとの連番（例 `<run>-C000001`）。`latest`・`best` を含むラベルは選択時に一度だけ具体 ID へ解決する。準備中は選択した保存点を保護し、親の判断ログやラベル移動では準備を繰り返さない。タスクの状態復元エラーで次候補を調べる回数には32回の上限を置いた。 | [api.py](../../src/automl/experiment/api.py)、[artifacts.py](../../src/automl/experiment/artifacts.py) | [公開 API の競合試験](../../tests/examples/xor/test_experiment.py)で準備回数・削除応答・最終 ID を観測。削除が先ならその入力で失敗し、受理済み要求の再送は元の受付結果を返す。 | 解決済み |
| 11 | 更新間・検証中に安全停止したとき、任意の停止時保存の失敗を記録し、学習を `interrupted` とする。使える点がなければ再開不能理由を返す。 | [音声 Trainer](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/trainer.py)、[学習履歴](../../src/automl/experiment/training.py)、[run 終了処理](../../src/automl/experiment/store.py) | [音声 Trainer の試験](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_logical_batch.py)で更新間・検証中の保存失敗を注入。[回復試験](../../tests/examples/test_training_recovery.py)で先行保存点、保存後に受領した使用記録、失敗保存に commit がないことを照合。 | 解決済み |
| 12 | WER の `limit` は正整数の上限で、`None` は全件。測定前に対象 ID を決め、全対象で編集数合計を参照語数合計で割る。0件は未完了・WER 未確定。 | [evaluation.py](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/evaluation.py)、[音声実験の手順](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/docs/80_examples/asr_guided_se/README.md) | [CPU の固定認識器](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_speech_wer.py)で件数未満・超過、空分割、異なる文長、空の正解、欠損、中断、型・値の不正を確認。 | 解決済み |
| 13 | `num_tfmamba` は既定4、0以上の厳密な整数とする。0でも前後のネットワーク構成を持つ。 | [semambapp.py](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/semambapp.py) | [設定解決・直接構築の試験](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_asr_guided_se.py)で0・正値・既定のブロック数と、負数・bool・非整数の拒否を照合。公開 API で `-1` は受付前に `invalid_config`。 | 解決済み |
| 14 | CHiME-3 embedded のファイル名規則から環境とチャンネルを分けて読み取る。規則外の名前・未定義の環境・不正チャンネルは診断を残す。 | [chime.py](../../src/corpora/chime.py)、[索引の再構築手順](../90_operations_and_maintenance/02_make_and_scripts.md) | [コーパス試験](../../tests/corpora/test_parsers.py)で BUS・CAF・PED・STR の条件検索、embedded と backgrounds のチャンネル、不正名を確認。 | 解決済み |
| 15 | `open_version` と `verify_version` が成功登録を要求する。未登録、登録済み実体の欠損・不一致を区別し、明示登録では保持済み入力を再利用できる。 | [共通カタログ](../../src/automl/dataset/catalog.py)、[VoiceBank](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/data.py)、[MNIST](../../src/examples/mnist/data.py) | [登録版の試験](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_voicebank_recipe.py)で登録前に同じ実体を置いた場合と正常登録後に実体を損傷した場合を比較。未使用の登録版でも読み出せることを照合。 | 解決済み |
| 16 | 分割名は Dataset の契約に従う。A0〜A7 は validation 役で公式 test を選択に使い、実際の版・分割・選択への使用を記録する。 | [VoiceBank Dataset](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/data.py)、[音声 Trainer](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/trainer.py)、[A0.yaml](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/configs/asr_guided_se/v1/ablation/A0.yaml) | 独自分割の登録・検索・監査と未定義分割の拒否、実際に選んだ版・分割を試験。[比較手順](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/docs/80_examples/asr_guided_se/README.md)と継承設定を照合。 | 解決済み |
| 17 | A0 の Dataset に期待 SHA-256 `b0d4e0bc29a3cbe3a951d07bb29a96c9b872a69ed9c647abf273d5c0c1b6f98c` を指定し、A1〜A7 に継承する。公表比較は公式 test 全824発話、`limit=None`。 | [A0.yaml](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/configs/asr_guided_se/v1/ablation/A0.yaml)、[Dataset](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/data.py)、[比較条件](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/docs/80_examples/asr_guided_se/README.md) | [音声レシピ試験](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_voicebank_recipe.py)で、配布レシピから生成したマニフェストのダイジェスト、対象 ID と分割を照合。別内容に置き換えた場合の受付前エラーと保持済み期待実体を検査。 | 解決済み |
| 18 | XOR は recipe-only なら有効な `expected_sha256` を要求する。実体とレシピが揃った場合は照合後に登録する。 | [XOR カタログ](../../src/examples/xor/components/catalog.py)、[共通登録](../../src/automl/dataset/catalog.py) | [生成データ試験](../../tests/examples/xor/test_data.py)で期待値欠落・不一致、訂正再試行、実体だけの由来付与、壊れた登録の監査と使用拒否を検査。 | 解決済み |
| 19 | 評価終了時のイベント境界で、受付時の版、開いた版、測定した対象、予測の出典を固定する。API と MLflow が同じ境界を使う。 | [evaluations.py](../../src/automl/experiment/evaluations.py)、[mlflow.py](../../src/automl/mlflow.py)、[runtime.py](../../src/automl/experiment/runtime.py) | [評価記録](../../tests/automl/experiment/test_evaluations.py)と [MLflow の再採点試験](../../tests/automl/test_mlflow.py)で終了後の来歴追記、再送、`lineage.json` と API の対応を照合。 | 解決済み |
| 20 | 既定の `full=False` は完全成功済みの境界から差分を同期する。`full=True` / `--full` は全対象を読み直し、不足を補い、矛盾する余分な指標を報告する。 | [mlflow.py](../../src/automl/mlflow.py)、[store.py](../../src/automl/experiment/store.py)、[履歴設計](../20_basic_design/02_history_and_artifacts.md) | [差分・full 試験](../../tests/automl/test_mlflow.py)で読んだ run・event と SQL を観測。未変更2 run の詳細読取0回、片方への追記時は新しい指標だけ、full 反復時は全4点を取得。重複0、不足の補完・余分な指標の報告、失敗後の再照合を確認。 | 解決済み |
| 21 | 同じ枝の復旧は最後に学習を開始した run の学習順で最も後の利用可能な状態を選ぶ。明示した古い点からの全状態続行には `resume(..., new_branch=True)` を使う。 | [recovery.py](../../src/automl/experiment/recovery.py)、[api.py](../../src/automl/experiment/api.py)、[cli.py](../../src/automl/cli.py) | [XOR の再開](../../tests/examples/xor/test_experiment.py)、[GAN の全状態分岐](../../tests/examples/mnist/test_gan.py)、[回復試験](../../tests/examples/test_training_recovery.py)で健全な古い点、明示した利用不能点、後続点の破損・削除、再開直後に失敗した run 自身の開始状態を照合。 | 解決済み |
| 22 | 現行の受付記録、再現マニフェスト、確定設定、固定ソース・入力・状態を要件化した。`current_source` による比較でも保存元の来歴を確認する。 | [復元設計](../20_basic_design/06_execution_and_replay.md)、[運用手順](../90_operations_and_maintenance/01_data_and_backup.md)、[replay.py](../../src/automl/experiment/replay.py)、[api.py](../../src/automl/experiment/api.py) | [再現記録の試験](../../tests/automl/experiment/test_replay.py)で不完全・未対応のマニフェストを拒否。[XOR の再評価](../../tests/examples/xor/test_experiment.py)でソース指定と保存元の必要記録を照合。 | 解決済み |
| 23 | 通常の初回版作成の識別単位は run と Dataset 部品。受付済み start の再送は元の run を返す。全状態続行は保存点の版を継承する。 | [training.py](../../src/automl/experiment/training.py)、[api.py](../../src/automl/experiment/api.py)、[Dataset 設計](../30_detailed_design/05_dataset.md) | [学習開始前失敗の試験](../../tests/examples/xor/test_experiment.py)で、同じ枝の新規要求と既存要求の再送、各 run が参照する版を照合。 | 解決済み |
| 24 | 同時受付の試験を公開 API と実 worker 起動まで拡張した。受理済み A の再送と異なる B の `branch_busy` を個別に判定する。 | [公開 API の試験](../../tests/examples/xor/test_experiment.py)、[store の試験](../../tests/automl/experiment/test_store.py)、[テスト設計](01_unit_test_design.md) | `test_concurrent_public_admission_launches_one_worker` で開始順序を制御し、成功・拒否・生成 run・受付・起動回数を比較。 | 解決済み |
| 25 | examples 全体の手順は `make venv-examples` 後に `.venvs/examples/bin/python -m pytest -q tests/examples`。個別ディレクトリは対象限定の実行とした。 | [テスト設計](01_unit_test_design.md)、[AGENTS.md](../../AGENTS.md)、[README](../../README.md) | pytest の収集結果で [共通の学習回復試験](../../tests/examples/test_training_recovery.py)も含むことを照合。 | 解決済み |
| 26 | 全体テストには examples・MLflow・speech-v0 の3環境を使う。`make venv` は examples の別名。テスト開始前に全環境の依存を検査する。 | [Makefile](../../Makefile)、[README](../../README.md)、[AGENTS.md](../../AGENTS.md)、[試験領域の設定](../../tests/pytest_workspace.py) | 3環境の import と `make test`。音声ネイティブ wheel の構築条件と、構築済み環境での CPU 実行の範囲を [音声手順](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/docs/80_examples/asr_guided_se/README.md)と照合。 | 解決済み |
| 27 | TinyMLP と積特徴モデルを新規学習し、各 Trainer が終了時に返した具体 ID を使って、同じ版の test 96件を再評価する手順を追加した。 | [XOR 比較手順](../80_examples/xor/README.md)、[保存点からの評価](../../src/automl/experiment/api.py) | 記載の手順を試験用正本で実行し、保存元のモデル・更新数・対象 ID、計画96／実測96、complete、失敗・除外、採用指標を確認。 | 解決済み |
| 28 | GAN の24更新・学習率0.05と384更新・0.2の最終点を、validation 16枚・seed 11、test 64枚・seed 12で追加評価する。平均画像 MAE は保存 PGM の使用タイルで計算する。 | [比較手順](../80_examples/mnist/gan/README.md)、[compare.py](../../src/examples/mnist/gan/compare.py)、[GAN 評価器](../../src/examples/mnist/gan/experiment.py)、[比較設定](../../configs/examples/mnist/gan/comparison_test.yaml) | [既知画像の試験](../../tests/examples/mnist/test_gan.py)で量子化・タイル順・余白の除外を照合。小さな生成 IDX による新規学習2件と追加評価4件で画像・条件・MAE の記録を確認。 | 解決済み |
| 29 | 全体 verify が動かすカタログ監査コード、run 別 verify の Dataset フック・部品検査・状態復元、import 初期化と実行者権限を説明した。 | [運用手順](../90_operations_and_maintenance/01_data_and_backup.md)、[公開 API](../30_detailed_design/01_experiment_api.md) | `Experiment.verify`、`verify_replay`、`verify_catalogs` と記述を照合。読み取り専用の対象と `ready` が示す検査範囲を確認。 | 解決済み |
| 30 | XOR の抜粋のパスをプロジェクトルート相対の `configs/examples/xor/samples.csv` に修正し、完全な配布設定へのリンクを付けた。 | [設定の詳細設計](../30_detailed_design/02_configuration.md) | [full_batch.yaml](../../configs/examples/xor/full_batch.yaml)の Dataset 設定と`configs/examples/xor/samples.csv`を照合。 | 解決済み |
| 31 | `snr_shift_db=-15` は各発話の元の SNR から15 dB 下げる指定。`-10`、`m15db`、`m10db` もシフト量として説明した。 | [音声実験の手順](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/docs/80_examples/asr_guided_se/README.md) | 説明をレシピ適用時のノイズ倍率 `10 ** (-shift / 20)` と照合。配布レシピの差分を確認。 | 解決済み |
| 32 | 6部品の「未確定事項」を、タスク・個別実装が選ぶ事項、Experiment の実装で選ぶ事項に整理し、共通契約の参照先を示した。 | [共通要件](../10_requirements/00_project_requirements.md)、[6部品の要件](../10_requirements/)、[テスト設計](01_unit_test_design.md) | 6つの `06_open_questions.md` の見出し・参照と、Dataset の同一性、Trainer が決める状態や一致基準、共通の再開責務を照合。 | 解決済み |
| 33 | 現行のソース捕捉対象、ZIP の SHA-256 による `source_id`、各 run の `replay.json`・`config.yaml`、再構築可能な展開先、ストア全体のバックアップを記載した。 | [実行と再現](../20_basic_design/06_execution_and_replay.md)、[バックアップ手順](../90_operations_and_maintenance/01_data_and_backup.md) | [replay.py](../../src/automl/experiment/replay.py)のファイル選択・除外・保存・展開と照合。カタログだけが参照するソース、外部データと依存環境の扱いを確認。 | 解決済み |
| 34 | 公開表に `wait(run, *, timeout=None)` と状態辞書の読み方を追加した。0は1回の状態確認、有限の上限は呼び出し側が待つ秒数。 | [公開 API](../30_detailed_design/01_experiment_api.md) | [Experiment.wait](../../src/automl/experiment/api.py)の実装と照合。公開 API で完了済み run の 0・None、未確認 run の 0・0.05秒、負数・NaN・無限の拒否を確認。 | 解決済み |
| 35 | 指定正本から MLflow に一度同期し、同じ tracking DB を指定して localhost の UI を起動する手順を記載。 | [運用コマンド](../90_operations_and_maintenance/02_make_and_scripts.md)、[MNIST 共通手順](../80_examples/mnist/README.md) | mock 内の tracking DB と成果物を指定して同期し、インストール済みバージョンの server 起動・アクセスを確認。 | 解決済み |
| 36 | ローカル実行基盤の Linux 前提と `fcntl`・`/bin/sh`・procfs の役割、PID 再利用や namespace、終了証跡と未確認状態を説明した。 | [README](../../README.md)、[プロセス管理](../30_detailed_design/03_execution_state_and_processes.md) | [engine.py](../../src/automl/experiment/engine.py)の同定・終了照合と照合。Linux x86_64 で実行。別 OS の動作確認は今回の対象外。 | 解決済み |
| 37 | 固定 JSONL から検索用 SQLite 索引を再構築する。ID・分割で対象行を検索し、元の JSONL 順を保ち、音声は対象取得時に読む。 | [pair_index.py](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/pair_index.py)、[VoiceBank Dataset](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/data.py)、[監査](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/catalog.py) | [順序・再構築の回帰試験](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_voicebank_recipe.py)で ID・内容・分割・先頭 limit を照合。欠損・改変した索引の再構築と固定マニフェスト自体が破損した場合を試験。 | 解決済み |
| 38 | 分類5試行・GAN 4条件を学習 run、具体保存点、その指標が属する評価に結び付けた。GAN の MAE について各 PGM と計算記録を示した。 | [正本の識別情報](../80_examples/mnist/README.md)、[分類表](../80_examples/mnist/classifier/README.md)、[GAN 表](../80_examples/mnist/gan/README.md) | 当時の正本を読み取り専用で参照し、9件の保存状態、評価集計、6つの PGM 等を照合。GAN 96更新・0.05 の当時の MAE 記録は確認できず、保存画像からの再計算値 0.378796206 は掲載桁と一致。 | 解決済み |
| 39 | IDX の生成を担う `mnist_project` と、設定をコピーして Experiment を用意する `mnist_experiment` の参照を分けた。 | [テスト設計](01_unit_test_design.md) | [生成 fixture](../../tests/examples/conftest.py)と [Experiment fixture](../../tests/examples/mnist/conftest.py)の実装と説明を照合。 | 解決済み |
| 40 | 同期の入力は指定した対応形式の正本1つ。CLI は既定 `data/store` または `--root` を既存ストアとして開く。 | [mlflow.py](../../src/automl/mlflow.py)、[store.py](../../src/automl/experiment/store.py)、[基本設計](../20_basic_design/02_history_and_artifacts.md) | [CLI と移行の試験](../../tests/automl/test_mlflow.py)で未配置・未対応形式を拒否し、コピー先の単一正本から空の tracking DB を再構築する。 | 解決済み |

## 改修後レビューの追補

上表は初回改修時の記録である。今回の開始時点は `f3a3f84bc5d59700e98e4906796f3f69f48c0613`（作業差分なし）。元の監査 CSV を保持した。No.1 は Python 呼出元からの保存点評価、No.3・37 は XOR / VoiceBank の派生索引を対象に再検証した。

### WAL だけに誤った split がある場合の修正前の観測

正本から版を登録して索引を作り、別接続を WAL モードにした。その接続を開いたまま新しい版オブジェクトを取得し、初回の読み出し後に別接続で split の UPDATE をコミットした。どちらも WAL は 8,272 バイトで、DB 本体の inode、サイズ、mtime、ctime はコミット前後で一致した。

| 対象 | 正常時の train / test | 更新後の同じオブジェクト | 書き手を閉じる前に再オープン |
|---|---|---|---|
| XOR | `[0]` / `[104,105]` | `[0,104]` / `[105]` | `[0]` / `[104,105]` |
| VoiceBank | `[a]` / `[z,b]` | `[a,z]` / `[b]` | `[a,z]` / `[b]` |

XOR の validation は `[80]`、ID 104 の入力は `(1,-1)`、正解は 1。版 ID `2c7a09aa6ede48a6919f112a49e8e5a9d59d8a14ae4d891190d61bb7e732676f` は保持した CSV の SHA-256 と一致した。[XOR の修正前ログ](../../data/mock/work/residual-review/xor/before-measure.log)

VoiceBank の版 ID `4d0b99bbe8c1076d559cf14afb330221c8fdcc48fcff150c0db86e49f7a31a4c` も保持した JSONL の SHA-256 と一致した。再オープンの際に DB 本体の inode は変わり、新本体だけを別の場所にコピーして読むと z は test だった。一方、同じ検索パスには inode と SHA-256 がともに同じ旧 WAL があり、Dataset API は z を train として返した。その後に書き手を閉じても誤った分割を観測した。ID z 自体の転記は `word-z`、正規化後の clean / noisy は `[0.5]` / `[1.0]` だった。[VoiceBank の修正前ログ](../../data/mock/work/residual-review/voice/before.log)

### No.3・37 の修正と再試験

従来の両実装は本体ファイルの属性を変更検出に使い、検査後の検索で別接続を開いていた。XOR と VoiceBank は共通の `open_index` で WAL 込みの SQLite の内容をメモリ内にコピーし、スキーマ・整合性と正本に対応する行を検証する。版オブジェクトは検証した読み取り専用のコピーで検索を続ける。共有索引を修復するときは新しい内容を SQLite のバックアップ API を介して書き込む。正本へのアクセスはファイルを開いて検証し、行の読み出しにもそのファイル記述子を使う。[共通の索引実装](../../src/automl/dataset/lookup.py)・[XOR](../../src/examples/xor/components/data.py)・[VoiceBank](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/data.py)・[VoiceBank の索引](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/src/methods/asr_guided_se/v1/pair_index.py)

修正後、同じ条件で両方とも書込み接続を保持中の版、再オープンした版、書込み接続を閉じて再オープンした版から、上表の正常時と同じ順序・内容を得た。正本の SHA-256 は修正前の測定値と一致した。VoiceBank は本体・WAL の inode を保ったまま SQLite が修復をコミットし、WAL は 8,272 バイトから 28,872 バイトになった。[XOR の修正後ログ](../../data/mock/work/residual-review/xor/after-measure.log)・[VoiceBank の修正後ログ](../../data/mock/work/residual-review/voice/after.log)

- XOR は WAL コミットをまたいで読み進めるイテレータ、各 split の順序・特徴量・正解、ID 指定の取得を照合した。[回帰テスト](../../tests/examples/xor/test_data.py)
- VoiceBank は split の変更と別 ID への行位置の差し替えを同じ WAL にコミットした。既存の版から先に行を読む場合と、先に再オープンする場合の両方で JSONL 順・転記・各 ID の異なる PCM 音声を照合した。実際の speech-v0 環境の torch、torchaudio、soundfile を使用した。[回帰テスト](https://github.com/y3162/automl/blob/ea9397277a678cf6116684eb40b68df257bd9afe/tests/methods/test_voicebank_recipe.py)
- 別の試験では、各 Dataset で4スレッドから同じ版を320回読み、別接続からの50回のコミットをまたいで分割を照合した。修復が書込みロックに阻まれると理由付きで失敗し、ロック解放後には再オープンできた。SQLite が物理破損で共有ファイルを更新できない場合にも、正本から作った検証済みの版で検索できた。正本を外すと既存の版と再オープンの両方でエラーになった。[XOR の追加検証](../../data/mock/work/residual-review/sqlite-review/xor.log)・[VoiceBank の追加検証](../../data/mock/work/residual-review/sqlite-review/voice.log)

### No.1 の修正と再試験

保存したモデルに設定した import フックは、呼び出した標準ライブラリ内部の名前解決には及ばなかった。モデルの生成元と異なる Python プロセスから `RunContext.evaluate(..., checkpoint=...)` を呼び、保存元に値 3 の補助モジュールを用意した。評価側の同名モジュールを 3 から 99 に書き換えてロードし直し、新しい `request_id` で再評価した。以下の各列は、同一の保存点・同一のモデルソース ID に対する2回の結果を表す。

| 観測した値・状態 | 修正前 | 修正後 |
|---|---|---|
| 保存モデルの通常 import / `importlib.import_module` / `import importlib.util` 経由 | いずれも 3 → 3 | いずれも 3 → 3 |
| 保存モデルの `pkgutil.resolve_name` | 3 → **99** | 3 → **3** |
| Evaluator 自身の同名モジュール | 3 → 99 | 3 → 99 |
| 両評価の履歴 | ともに `succeeded`、`complete=True` | ともに `succeeded`、`complete=True` |

修正後は修正前の正本ストアと呼出元を `data/mock/` 内で別ディレクトリに実コピーした。生成元のチェックアウトと展開キャッシュをコピーせず、新しい要求 ID で元の保存点を評価した。別の実コピーでコピー元のディレクトリごと退避してから再評価しても、全4要求の結果が一致した。上表の4回とも評価 run は `R76db31014be8472ab2f42ad217760e5e`、保存点は `Rfb5b0b06e2884ca98a8d265a4d54b674-C000001`、モデルソースは `f0d4990007382d9ec8863931c06031e2893c63702122506669696bf85ec8dfd0`。コピー元・先の保存アーカイブの SHA-256 は測定後にも一致した。[修正前ログ](../../data/mock/work/residual-review/source/before.log)・[同じ保存点の修正後ログ](../../data/mock/work/residual-review/source/reused-checkpoints.log)

補助モジュールを含まない保存点でも同じコピー試験を行った。評価 run は `Reaea315737094118a3dd20d55a44b251`、保存点は `R2b9d7a41f85342f89bfc36af78c2289b-C000001`、モデルソースは `86c924482027fd09606d0aa5c37165923f265732c7c7a6b94bf846b8ed437265`。修正前は評価側の 99 を返して成功した。修正後は `failed`、`complete=null` で、理由に `ModuleNotFoundError` と欠けたモジュール名が残った。続いて正常な保存点を評価すると保存値 3 を返した。[コピー元を退避した検証スクリプト](../../data/mock/work/residual-review/source/copy-offline.py)・[退避中の評価 ID・状態・理由](../../data/mock/work/residual-review/source/copy-offline.log)

実装は、保存ソースの隔離 worker であると確認できる場合を除き、評価ごとに新しい Python でモデルだけを復元する。これにより、標準ライブラリ・依存ライブラリに委譲した import でも評価側のプロジェクトを検索しない。Evaluator は呼出元で実行し、別版のモデルとの間でやり取りできる値や、対応外の属性を取得した際の失敗条件を明記した。現在ソースを明示する比較では従来の来歴を使う。[実行経路](../../src/automl/experiment/runtime.py)・[モデルのプロセス](../../src/automl/experiment/checkpoint_model.py)・[検索パス](../../src/automl/experiment/replay.py)・[隔離 worker](../../src/automl/experiment/worker.py)・[利用条件](../30_detailed_design/09_evaluator.md#実際に測定するモデル)

回帰テストは、同名の補助モジュールを含む保存版 3 と 7 の同時評価、どちらの Evaluator からも見える値 99、失敗後の呼出元の検索パス・import フック・キャッシュ、各履歴の状態・保存点・モデルソースを照合する。独立した追加試験でも `EntryPoint.load`、`pydoc.locate` と pickle の名前解決で保存値を確認した。[回帰テスト](../../tests/automl/experiment/test_evaluation_runtime.py)・[追加試験の修正前](../../data/mock/work/residual-review/source-review/before.log)・[修正後](../../data/mock/work/residual-review/source-review/after.log)

### 今回の CPU 試験

検証ログの基準ディレクトリは `data/mock/work/residual-review/`。examples は Python 3.13.9、NumPy 2.5.5、SQLite 3.50.2。MLflow は Python 3.13.9、MLflow 3.18.0、SQLAlchemy 2.1.9。speech-v0 は Python 3.12.13、torch / torchaudio 2.6.0+cu124、NeMo 3.0.0、soundfile 0.14.0、SQLite 3.53.1 で、CUDA 可視デバイス数は 0。今回追加した回帰試験は、固定値のモデルと小さな CSV・JSONL・WAV を用意して実際の公開 API と依存ライブラリを使った。[環境の確認ログ](../../data/mock/work/residual-review/integration/environments.log)

修正前に新しい回帰条件を実行すると、No.1 は2件、XOR は1件、VoiceBank は2件が意図した不一致で失敗した。修正後の個別実行では、評価とリプレイが21件、XOR が15件とその後に追加したリンク保護4件、VoiceBank が8件成功した。各個別実行の失敗・スキップは0件。以下はプロジェクトルートで実行した検証コマンドである。[No.1 の修正前](../../data/mock/work/residual-review/source/before-pytest-final.log)・[XOR の修正前](../../data/mock/work/residual-review/xor/before-cursor-pytest.log)・[VoiceBank の修正前](../../data/mock/work/residual-review/voice/before-pytest.log)

```sh
review="$PWD/data/mock/work/residual-review"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venvs/examples/bin/python -m pytest -q --basetemp="$review/source/tests" tests/automl/experiment/test_evaluation_runtime.py tests/automl/experiment/test_replay.py
.venvs/examples/bin/python -m pytest -q --basetemp="$review/xor/cases" tests/examples/xor/test_data.py
.venvs/examples/bin/python -m pytest -q --basetemp="$review/xor/cases" tests/examples/xor/test_data.py::test_csv_lookup_preserves_linked_version_catalog
.venvs/speech-v0/bin/python -m pytest -q -ra --basetemp="$review/voice/tests" tests/methods/test_voicebank_recipe.py
export TMPDIR="$review/integration/tmp" XDG_CACHE_HOME="$review/integration/cache" PYTEST_ADDOPTS='-ra'
make test > "$review/integration/make-test.log" 2>&1
```

各 pytest と依存 import の事前確認は既存の `tests/pytest_workspace.py` を使用した。入力・正本、実コピー、MLflow DB、成果物、一時ファイル、キャッシュ、ログは `data/mock/` 配下に置いた。[評価・リプレイ](../../data/mock/work/residual-review/source/related-verified.log)・[XOR](../../data/mock/work/residual-review/xor/after-pytest.log)・[XOR のリンク保護](../../data/mock/work/residual-review/xor/linked-pytest.log)・[VoiceBank](../../data/mock/work/residual-review/voice/after-pytest.log)

今回の `make test` は終了コード 0。依存 import を3環境で完了し、次の結果を得た。全体試験の前後で `src/`、`tests/`、`configs/` の対象ファイル一覧と内容の SHA-256 が一致した。[全体テストログ](../../data/mock/work/residual-review/integration/make-test.log)

| 環境 | 成功 | 失敗 | スキップ |
|---|---:|---:|---:|
| examples（共通基盤・コーパス・examples） | 280 | 0 | 0 |
| MLflow | 10 | 0 | 0 |
| speech-v0 | 45 | 0 | 3 |
| **合計** | **335** | **0** | **3** |

スキップ3件は CUDA 2台を要する2件と CUDA fused scan を要する1件。依存不足による未実行は0件。SQLAlchemy の非推奨警告1件、PyTorch の `weight_norm` に関する警告2件が出た。GPU での数値照合、Parakeet による824発話の再測定、性能計測は実施していない。

終了時 HEAD は開始時と同じ `f3a3f84bc5d59700e98e4906796f3f69f48c0613`。今回の実装・テスト・文書は作業ツリーの変更として保持した。元の監査 CSV の SHA-256 は `a17f88cad660d80e6f85d60a0e1d949333ee007e7fe27d5f5c64430360c5ef06`。

## カタログ監査の再検証

2026-12-02 の No.9 追補。開始時の HEAD は `1dc040ac5f5b74551f52d48fce1751807ee14292` で作業差分はなかった。初回の監査関数への import フックは、関数から呼んだ `pkgutil.resolve_name()` 内部には適用されなかった。現在側の helper をロードし直すと、同一の登録済みカタログの判定が変わり、不適合な版も成功として正本に残った。この成功登録への影響を高優先度として再検証した。[修正前の公開 API 実測](../../data/mock/work/catalog-audit-no9/before.log)

比較には run を作らず、`held_out` の正常版が1件だけある正本を実コピーした。修正前後の比較開始時に、全ファイルの相対パスと SHA-256 が一致した。監査関数は `audit_project.audit`、ZIP の SHA-256 と `source_id` はともに `6884a5137e67b0cfa9b5f69bedb94f59d70b5c18d284461f2b6d9373b642a2b8`。ZIP 内の `audit_helper.py` は `held_out` 以外を拒否する。各 `verify()` の前後でも正本の全ファイルを照合した。[比較スクリプト](../../data/mock/work/catalog-audit-no9/compare.py)・[正本・receipt・ZIP のハッシュ](../../data/mock/work/catalog-audit-no9/compare.log)

| 公開 API に対する操作 | 修正前 | 修正後 |
|---|---|---|
| 正常版に対する読み取り専用 `verify()`。現在側 helper を厳格 → 常に例外 → すべて許可に差し替え | `ready=True → False → True` | `ready=True → True → True` |
| すべて許可の状態で `create_version("invalid")` に `unexpected` を渡す | 成功。版・要求・両方の成功 receipt が残った | `Unsupported catalog split` で拒否。既存の正常版・要求・receipt だけが残った |
| その正本を許容版、続いて厳格な helper で検証 | `ready=True → False` | `ready=True → True` |
| 続く正常版の登録、同じ要求の再送 | 先に登録された不適合な版が原因で正常版の登録も失敗 | 新しい版が成功し、再送でも同一 ID。元の版の正解ラベル 0 を読み出せた |

最初の正常版は `1ba7720d46c775176e330e9f249a1bf06cda4018113a23f5e0f94822f51fc639`、修正後に追加した正常版は `1017053a5a94196532af01f8be334228d7a04e152025ab2f458a152e5994f843`。2版の正本を再度実コピーし、コピー元・元プロジェクト・元の展開先を親ディレクトリごと退避した。コピー先では作業領域がない状態から `tracking_revisions() == {}`、`ready=True`、`issues=[]` を確認した。別に、修正前に不適合な版を成功登録した正本も修正後の実装で検証した。現在側が許容版でも保存条件を理由に `ready=False` となり、履歴を含む正本の内容は検証前後で一致した。[同じ監査ソースでの修正前](../../data/mock/work/catalog-audit-no9/before-paired.log)・[修正後と退避中の移行先](../../data/mock/work/catalog-audit-no9/after-paired.log)・[登録済みの不適合版](../../data/mock/work/catalog-audit-no9/compare.log)

登録・生成レシピの確定・全体検証には、カタログに対応付けた保存ソースを検証してから、毎回新しい Python を使う。登録では `BEGIN IMMEDIATE` を保持したまま、同じ接続から未コミットの行と receipt を含む DB イメージを作る。子はその専用コピーを読み取り専用で開く。返された全版 ID が receipt と一致すれば、親は監査したトランザクションをコミットする。全体検証にも同一の読み取りトランザクションのイメージを使う。DB イメージはカタログサイズに応じたメモリと一時ディスクを使い、検証後に作業領域から削除する。[Dataset 設計](../30_detailed_design/05_dataset.md#カタログの登録と監査)・[公開 API](../30_detailed_design/01_experiment_api.md#成果物の整合性検証)

回帰試験では通常 import、`importlib.import_module`、`pkgutil.resolve_name` を同じ移行条件で比較した。保存側にない helper が呼出元の `sys.modules` と `PYTHONPATH` に存在しても、登録・検証ともに `No module named 'audit_helper'` を報告した。ZIP 欠損時は展開キャッシュが残っていても拒否した。生成登録での拒否は失敗理由だけを保持し、同じ要求 ID で内容を訂正して成功した。別々の監査ソースで同名の helper が異なる分割を許す場合と、WAL カタログの残り1枠に別々の候補を同時に登録して1件だけが成功する場合も確認した。[回帰テスト](../../tests/automl/dataset/test_catalog_source.py)・[個別試験ログ](../../data/mock/work/catalog-audit-no9/catalog-verified.log)

WAL の追加試験では、読み取り専用の全体検証を監査関数の中で待機させ、その間に別の接続で2番目の正常版をコミットした。先行する検証は1版、登録監査は候補を含む2版を読み、コミット後の再検証も成功した。監査関数で `query_only` を解除しても、専用 DB への `DELETE` は読み取り専用エラーとなった。[並行検証スクリプト](../../data/mock/work/catalog-audit-no9/verify-during-commit.py)・[各接続から見えた要求と版](../../data/mock/work/catalog-audit-no9/verify-during-commit.log)

### No.9 追補の CPU 試験

入力、正本、実コピーと退避先、一時 DB、キャッシュ、ログはリポジトリの `data/mock/` 内に置いた。修正前に新しい条件を6件実行すると、通常 import と importlib の2件が成功し、委譲 import・呼出元だけの helper・別ソース・候補と receipt の照合の4件が失敗した。run 付きの既存1件はこの修正前の個別実行から除外した。修正後のカタログ個別試験は10件成功、失敗・スキップは0件。[修正前の回帰試験ログ](../../data/mock/work/catalog-audit-no9/before-pytest.log)・[修正後の個別試験ログ](../../data/mock/work/catalog-audit-no9/catalog-verified.log)

プロジェクトルートで使用した CPU 条件とテストコマンドを示す。依存 import の事前確認と pytest は既存の `tests/pytest_workspace.py` を使った。examples と MLflow は Python 3.13.9、SQLite 3.50.2。speech-v0 は Python 3.12.13、SQLite 3.53.1、torch / torchaudio 2.6.0+cu124、NeMo 3.0.0 で、可視 CUDA デバイス数は0だった。[実行環境](../../data/mock/work/catalog-audit-no9/environments.log)

```sh
review="$PWD/data/mock/work/catalog-audit-no9"
mkdir -p "$review/tmp" "$review/cache"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$review/tmp" XDG_CACHE_HOME="$review/cache" PYTEST_ADDOPTS='-ra'
.venvs/examples/bin/python -m pytest -v tests/automl/dataset/test_catalog_source.py > "$review/catalog-verified.log" 2>&1
make test > "$review/make-test.log" 2>&1
```

今回の `make test` は終了コード0。個別試験10件は examples の件数に含めている。[全体試験ログ](../../data/mock/work/catalog-audit-no9/make-test.log)

| 環境 | 成功 | 失敗 | スキップ |
|---|---:|---:|---:|
| examples（共通基盤・コーパス・examples） | 288 | 0 | 0 |
| MLflow | 10 | 0 | 0 |
| speech-v0 | 45 | 0 | 3 |
| **合計** | **343** | **0** | **3** |

スキップは CUDA 2台が必要な2件と CUDA fused scan が必要な1件。依存不足による未実行は0件。MLflow 環境で SQLAlchemy の非推奨警告1件、speech-v0 で PyTorch の `weight_norm` の警告2件が出た。実 GPU の数値照合と Parakeet 全824発話の再測定は実施していない。

終了時の HEAD は開始時と同じ `1dc040ac5f5b74551f52d48fce1751807ee14292`。実装・回帰テスト・文書の変更は作業ツリーに保持した。元の監査 CSV の SHA-256 は開始時・終了時ともに `a17f88cad660d80e6f85d60a0e1d949333ee007e7fe27d5f5c64430360c5ef06`。
