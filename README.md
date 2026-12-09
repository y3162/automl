# automl

automl は、Linux 上で機械学習の実験を管理するツールです。コマンドラインや Python からモデルの学習と評価を行い、保存点から学習を再開できます。使ったデータや設定、評価結果は実行 ID から確認できます。

## セットアップ

Python 3.11 以上と `make` が必要です。リポジトリのルートで仮想環境を作成し、`automl` のヘルプが表示されることを確認します。

```bash
make venv-examples
source .venvs/examples/bin/activate
automl --help
```

## 実験例

- [同梱データで試す XOR の学習と評価](docs/80_examples/xor/README.md#同梱データで試す)
- [MNIST の手書き数字の分類と生成](docs/80_examples/mnist/README.md)

## 関連資料

- [Store のバックアップと SQLite Store からの移行](docs/90_operations_and_maintenance/01_data_and_backup.md)
- [Store の容量・書き込み・履歴取得の測定結果](docs/90_operations_and_maintenance/duckdb_benchmark.md)
- [外部データの準備とテスト](docs/90_operations_and_maintenance/02_make_and_scripts.md)
- [実験基盤の仕様](docs/10_requirements/00_project_requirements.md)
