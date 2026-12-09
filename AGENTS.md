# エージェント向け作業指示

Cursor、Codex、Claude Code に共通する指示はこのファイルで管理する。複数の作業で繰り返す手順は `.agents/skills/<名前>/SKILL.md` に置き、依頼に合うスキルを使う。[共通スキルの追加方法](.agents/skills/README.md)

ツール固有の指示や設定は必要になったときに追加する。Claude Code 固有の指示は `CLAUDE.md` の `@AGENTS.md` の下に追記する。Cursor と Codex の追加先は各ディレクトリに示す。[Cursor](.cursor/README.md)・[Codex](.codex/README.md)

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->

## 実装と設定

- レシピのファイルは `recipes/<レシピ名>/` にまとめる。分割がある場合は `train/` や `valid/` を使ってよい。`.txt`、`.json`、`.jsonl`、`.list` などのプレーンテキストだけを置く。
- 実験基盤の契約に従う。共通基盤、手法、実行環境、呼び出し元の責務と、公開 API、`store.duckdb`、子プロセスの規則は、プロジェクト共通要件から参照できる。Store の DB の読み書きは、その Store の管理プロセスを通す。[プロジェクト共通要件](docs/10_requirements/00_project_requirements.md)
- `data/store/` は履歴と保持する成果物の正本とし、保存形式と記録の意味を固定する。機能の追加・変更には既存の記録形式を使う。補助索引や中間ファイルを置く `data/work/` は、正本から再生成できることを条件に、構成・形式・用途を変更できる。[正本と作業領域の保守](docs/90_operations_and_maintenance/01_data_and_backup.md#正本と作業領域の保守)
- 共通の実行基盤と公開 API は `src/automl/`、手法固有の実装は `src/methods/`、コーパスの読み取りと索引作成は `src/corpora/`、小さな実行例は `src/examples/` に置く。
- 学習率や更新回数を変えるときは、まず `configs/` の対象 YAML で該当する部品の `settings` を調べる。新旧の実装を選んで比較する場合は、既存の設定から従来の版を指定できる形で新しい版を追加する。[手法の配置と版管理](docs/90_operations_and_maintenance/03_source_layout_and_versions.md)

## 実験とテスト

- 実験の開始・続き・評価と履歴の参照には `automl` CLI または `automl.experiment.Store` を使う。結果を報告するときは実行 ID を添え、比較では評価に使ったデータ分割、保存点、指標を確認する。[Store の公開 API](docs/30_detailed_design/01_experiment_api.md)
- 外部コーパスの実体パスは計算機ごとの `.env` に設定する。`start` で外部コーパスを使う場合は、`external_corpora` に識別子と `data/` 配下の相対パスを渡す。外部コーパスを使わない学習では空の一覧を使い、入力を持たないレシピ版でも生成規則、乱数シードなどの生成条件、照合基準を記録する。[外部データ](docs/20_basic_design/06_execution_and_replay.md#パス外部データソース)・[データ版](docs/30_detailed_design/05_dataset.md#データ版)
- 正本を読む処理や作業領域の使い方を変えたときは、変更前のテスト用正本のコピーと空の作業領域を使う。必要な索引や中間ファイルを再生成し、それを使う操作の結果まで確かめる。[空の作業領域からの再生成](docs/90_operations_and_maintenance/01_data_and_backup.md#空の作業領域からの再生成)
- DuckDB Store をディレクトリコピーで移行するときは、全実行と API 操作を終え、WAL の回復と本体への反映を済ませた `store.duckdb` と `blobs/` をコピーする。旧 SQLite Store の変換先には別の未作成パスを使う。[バックアップ](docs/90_operations_and_maintenance/01_data_and_backup.md#バックアップ)・[SQLite Store からの移行](docs/90_operations_and_maintenance/01_data_and_backup.md#sqlite-store-からの移行)
- 変更した領域は対応する `tests/` 配下のテストで確認する。テスト用の履歴や成果物には `data/mock/store/`、中間ファイルには `data/mock/work/` を使う。examples だけを試すときは `make venv-examples`（`make venv` はその別名）の後、`.venvs/examples/bin/python -m pytest -q tests/examples` を実行する。CPU 試験全体は `make venv-examples venv-mlflow` で2環境を準備し、`make test-cpu`（別名 `make test`）で実行する。テストのコピー元・先、一時ファイル、依存ライブラリのキャッシュも `data/mock/` の各試験専用領域に置き、片付けは自分が作った領域に限る。[テスト設計](docs/50_unit_testing/01_unit_test_design.md)
