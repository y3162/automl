# automl

Linux 上で機械学習の実験を行い、実行 ID から使用データ、設定、評価、保存点をたどる実験基盤。呼び出し元は CLI または Python の `Store` で学習を始め、指定した保存点から続きの学習や評価を依頼できる。 [Store の公開 API](docs/30_detailed_design/01_experiment_api.md)

## 最初の実験（XOR）

Python 3.11 以上を用意し、リポジトリルートで実行する。設定に含まれる訓練・検証・テスト各 4 件で学習と評価を行う。 [XOR の設定](configs/examples/xor/inline.yaml)

```bash
make venv-examples
source .venvs/examples/bin/activate

request_prefix=$(python -c 'import uuid; print(uuid.uuid4())')
run_id=$(automl start --request-id "$request_prefix-start" \
    --config configs/examples/xor/inline.yaml |
    python -c 'import json, sys; print(json.load(sys.stdin)["run_id"])')
automl wait --request-id "$request_prefix-wait" --run-id "$run_id"
automl read --record evaluations --run-id "$run_id" --limit 10
automl read --record evaluation_calls --run-id "$run_id" --limit 10
```

`wait` の `state` と `observed_at` で観測した状態と時刻を、`deadline_reached` で待機期限に達したかを確認する。評価一覧で得た `evaluation_id` を使って `automl read --record evaluation --evaluation-id ID` を実行すると、測定と集計を取得できる。各測定の `evaluation_call_id` から、登録した部品と呼び出しの結果を確認できる。履歴の閲覧では要求 ID を省略できる。後で同じページを再送する必要があるときは `--request-id` を付ける。 [記録の読み取り](docs/30_detailed_design/10_evaluation_history_api.md)

子の起動前に失敗した実行は、実行 ID を指定して `automl read --record launch_diagnostic --run-id ID` で原因を確認できる。監視記録を失った実行は、`automl read --record run_control --run-id ID` で起動と保護を確認してから、復旧や解除の対象を選ぶ。 [診断の読取り](docs/30_detailed_design/10_evaluation_history_api.md)・[復旧と保護の運用手順](docs/90_operations_and_maintenance/01_data_and_backup.md#実行記録を失った後の復旧)

## 実験例とデータ準備

- **XOR のモデル比較**。同梱の CSV を使った過去の比較では、TinyMLP と入力の積を使うロジスティック回帰が、ともにテスト96件に全問正解した。[設定・学習経過・実行 ID](docs/80_examples/xor/README.md)
- **MNIST**。CPU で数字分類と GAN を学習し、保存点の再評価と成果物の確認まで試せる。[MNIST の CPU 実験](docs/80_examples/mnist/README.md)
- **音声コーパスの準備**。`.env.example` をもとに利用するコーパスのパスを `.env` に書き、`make setup-data` で検索用の DuckDB 索引を作る。LibriSpeech や VoiceBank+DEMAND などを準備できる。[音声コーパスの準備](docs/90_operations_and_maintenance/02_make_and_scripts.md#音声コーパスの準備)
- **ASR-guided SEMamba++**。VoiceBank 音声の強調を学習し、Parakeet の特徴・TDT 損失・認識誤りによる重み付けを組み合わせた8条件を比較できる。[環境構築と実験設定](docs/80_examples/asr_guided_se/README.md)

## 開発と運用

XOR と MNIST の examples 全体は、`make venv-examples`（別名 `make venv`）の後に `.venvs/examples/bin/python -m pytest -q tests/examples` で確認できる。CPU で実行できる全試験は、プロジェクトルートで3環境を準備して実行する。

```sh
make venv-examples venv-mlflow venv-speech-cpu
make test-cpu
```

`make test` は `make test-cpu` の別名。GPU 固有の保証は、対応する環境を準備した上で `make test-gpu` の結果で確認する。[試験プロファイルと環境準備](docs/90_operations_and_maintenance/02_make_and_scripts.md#make-ターゲット)

実験基盤の契約と操作の詳細は、プロジェクト共通要件を起点に参照できる。 [プロジェクト共通要件](docs/10_requirements/00_project_requirements.md)・[テスト設計](docs/50_unit_testing/01_unit_test_design.md)・[手法の配置と版管理](docs/90_operations_and_maintenance/03_source_layout_and_versions.md)・[データの配置とバックアップ](docs/90_operations_and_maintenance/01_data_and_backup.md)・[エージェント向け作業指示](AGENTS.md)
