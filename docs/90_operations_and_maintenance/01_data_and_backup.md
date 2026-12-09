# データの配置とバックアップ

## 正本と実験の定義

| 配置 | 保持する内容 |
| --- | --- |
| `recipes/` | Git で配布するレシピは `recipes/<レシピ名>/` にまとめる。マニフェストは直下に置き、ケースは必要に応じて `train/`、`valid/` などに分ける。`.txt`、`.json`、`.jsonl`、`.list` などのプレーンテキストを使い、実行時には固定ソースとして取り込む。 |
| `configs/`（Git 管理） | 実験の起動設定。採用するデータ、モデル、学習条件、評価方法を指定する。 |
| `data/store/` | `store.duckdb` と、その記録から保持参照される内容アドレス付きの `blobs/`。回復に使う `store.duckdb.wal` が置かれる場合がある。 |
| `data/work/` | Store ごとの実行領域 `.stores/` と、索引、キャッシュ、中間ファイル。非終端の実行領域は終了の確認に必要なため保持する。 |

## 正本と作業領域の保守

`data/store/` の正本は `store.duckdb` の構造化記録と `blobs/` の保持実体で構成する。機能の追加・変更には既存の記録形式を使い、既に確定した記録と参照の意味を維持する。たとえば評価指標を追加するときは、その値を既存の測定・集計の記録に保存する。[履歴の事実とバイト列](../20_basic_design/02_history_and_artifacts.md#事実と表現)

DuckDB Store の論理スキーマは version 2 と 3 を扱う。初回の管理操作を受理した Store は version 2 から 3 になる。SQLite の同じ論理スキーマを移す場合は、一度だけオフラインで変換する。[DuckDB の版と表定義](../30_detailed_design/11_store_schema.md)・[SQLite Store からの移行](#sqlite-store-からの移行)

`data/work/` の構成、ファイル形式、用途は変更できる。全実行と API 操作が終わり、管理プロセスを停止した後は、正本に残した記録と成果物から、空の作業領域に必要な索引や中間ファイルを再生成できることを条件とする。管理プロセスや実行が稼働している間は、その Store のロックと生存記録を置く作業領域を保持する。外部コーパスを読む処理では、正本が参照する版のデータを復元先に用意する。[外部データと固定ソース](../20_basic_design/06_execution_and_replay.md#パス外部データソース)

実行と API 操作は、同じ Linux ホストと実効 UID で、Store の管理プロセスを通して行う。読み取り専用の操作でも、管理プロセスの起動やロックのために作業領域への書き込み権限が必要になる。Store を調べるときは `automl read` または `Store.read` を使う。共通基盤をインストールすると、Store とコーパス索引が使う DuckDB 2.0.1 以上、3 未満の Python パッケージが入る。[管理プロセス](../30_detailed_design/03_execution_state_and_processes.md#プロセス)・[仮想環境の準備](02_make_and_scripts.md#make-ターゲット)

Store ごとの作業領域には管理プロセスの起動エラーを `manager.stderr` に記録する。DuckDB の処理が一時ディスク領域を必要とする場合は、同じ作業領域の `manager-spill/` を使う。

使用履歴をページに分ける場合は、`read` の `limit` で件数を指定する。次ページには応答の `page.next_after` を `after` に、`page.through` を `through` に指定する。ページを指定しない一覧は呼び出し元が全件を保持して応答を作る。[ページの境界](../30_detailed_design/10_evaluation_history_api.md)・[容量と性能の比較](duckdb_benchmark.md)

## 外部データセットの配置

`.env.example` をひな形に、各計算機の `.env` で外部コーパスの実体パスを指定する。プロジェクトの `data/` 配下にリンクを置き、`start` の `external_corpora` で、そのリンクへの相対パスを指定する。 [パス、外部データ、ソース](../20_basic_design/06_execution_and_replay.md#パス外部データソース)・[音声コーパスの準備](02_make_and_scripts.md#音声コーパスの準備)

## バックアップ

正本は、呼び出し元が指定した一つのディレクトリである。ディレクトリをコピーする場合は、実行と API 操作を終え、WAL の本体への反映を済ませてから `store.duckdb` と `blobs/` をコピーする。コピー先では利用する外部データの同じ版を用意する。`project_id` は Store に一つあり、コピー先でも同じ値を引き継ぐ。

コピー先で始めた実行には、コピー先の正規化した保存場所に対応する作業領域を使う。非終端の実行の生存記録は、その実行を開始した環境と保存場所に結び付いている。実行環境では、終端の確定まで作業領域を保持する。 [生存記録と終了の照合](../30_detailed_design/03_execution_state_and_processes.md#監視が途切れた場合)

1. 全実行の状態を確認し、終端前の実行の終了を待つ。続きの占有や削除保護がある実行は、書き手と子の終了が確認できるまで書き込み側で状態を照合する。 [状態の取得と待機](../30_detailed_design/01_experiment_api.md#公開-api)
2. 進行中の API 操作を終え、コピー完了までコピー元への新規アクセスを止める。`automl --store data/store quiesce` の成功を確認する。この操作は非終端の実行があると `store_busy` を返し、回復と WAL の本体への反映、管理プロセスの終了を済ませてから成功を返す。中断後は `store.duckdb.wal` や、その回復・チェックポイント用の補助ファイルが残る場合がある。直前に使った DuckDB の環境で管理プロセスに回復させる。[DuckDB が作成するファイル](https://duckdb.org/docs/2.0/operations_manual/footprint_of_duckdb/files_created_by_duckdb)
3. `store.duckdb` と `blobs/` を同じコピー先のディレクトリに置く。コピー完了後は、コピー元を通常の CLI または API で開くと管理プロセスが再起動する。

## SQLite Store からの移行

`store.sqlite` の schema version 2 または 3 を、別のディレクトリの DuckDB Store に変換できる。変換元と変換先の両方を保存できる容量を用意する。変換先は、未作成で、対応する作業領域も含めて変換元の外にあるパスを指定する。変換は、変換先と同じファイルシステム上に一時ディレクトリを作る。

1. 旧版で全実行が終端に達したことを確認し、読み取りを含むすべての接続を閉じる。`store.sqlite-wal`、`store.sqlite-shm`、`store.sqlite-journal` がある場合は、対応する旧版で回復して WAL を本体へ反映する。変換元は SQLite の `journal_mode=DELETE` にして接続を閉じる。保存形式の調整が必要な場合は、回復済みの保守用コピーを使える。変換コマンドは WAL モードの DB と補助ファイルが残る DB を拒否する。
2. 旧版から変換元へのアクセスを止め、結果が返るまで変換先を空けておく。

   ```sh
   automl migrate-sqlite --source data/store --destination data/store-duckdb
   ```

3. 変換は構造化記録、割り当て済み ID と順序、参照、要求の受領、保護と占有、回収待ちを引き継ぐ。変換先の全行を元と照合し、保持参照のある blob を SHA-256 で確認してコピーする。照合が完了した Store を公開し、プロジェクト ID、表ごとの行数、保持したファイルの件数とバイト数を含む変換結果を JSON で返す。元のディレクトリは保全される。
4. 変換先を `--store data/store-duckdb` または `Store("data/store-duckdb")` で指定する。旧版で控えた実行 ID、保存点、履歴のページ、成果物を照合してから運用を切り替える。復旧や保護を新たに操作する場合は、変換先の `run_control` から `target` を取得する。外部データのリンクは、変換先で使うプロジェクトと計算機に合わせて準備する。

現行版で SQLite の Store を開くと `unsupported_store` を返す。schema version 1 と `history.sqlite3` は、それぞれ対応する旧形式の読み取り経路を使う。[旧形式の履歴](#旧形式の履歴)

公開前の中断で変換先が未作成なら、同じパスを指定して再実行できる。変換に使う `.automl-store-staging-*` が変換先の隣に残った場合は、中断した変換の作業ディレクトリと確認できたものを、プロセスの終了後に片付ける。公開後に応答を失った場合は公開済みの変換先を読み取り、照合する。

## 復元と確認

コピー先を `--store` または `Store(...)` に指定できる。履歴を確認するときは、要求 ID を省略して必要な実行や保存点を `read` する。有効な保持参照のバイト列は読み出し時に照合される。当時の条件で実行する場合は、固定ソースと設定、共通コードと依存ビルドの識別情報を確認し、対応する実行環境と外部データを用意する。 [固定ソースと再実行](../20_basic_design/06_execution_and_replay.md#別のクローンでの履歴の参照と実験の再実行)

### 空の作業領域からの再生成

正本を読む処理や作業領域の使い方を変更したときは、`data/mock/store/` と `data/mock/work/` の試験専用領域で次を確認する。

1. 変更前の実装で作成したテスト用正本を使う。全実行と API 操作の終了を確認し、照合に使う実行 ID と結果を控える。DuckDB Store はバックアップ手順でコピーする。SQLite Store からの確認では、停止した元 Store のコピーを試験専用領域に置いてから変換手順を実行する。
2. コピー先に空の作業領域を用意し、元の正本と作業領域を参照できない状態にする。変更後の実装の通常の準備手順や操作で、必要な索引や中間ファイルを再生成する。
3. コピー先の正本を `automl` CLI または `Store` で開き、同じ実行 ID から元の記録と成果物を取得できることを確かめる。再生成したデータを使う操作も実行し、結果を照合する。たとえば保存点からの再評価では、保存点・データ版・分割・指標をそろえて測定値を元の評価と比較する。

## 実行記録を失った後の復旧

生存記録または捕捉ファイルが失われた場合は、対象実行、起動、保護中の保存点を `run_control` で確認する。運用者は実行環境で旧起動の停止や隔離について調べる。確認した事実を `evidence`、それを採用して復旧する判断を `decision` に記す。終端の確定により、その起動の Store への追記を遮断する。子が実行環境や外部データに対して持つ権限についても、必要な停止・隔離を実行環境で行う。

最初の管理操作はその受理と同じトランザクションで Store を schema version 3 にする。管理操作を受理するまでは version 2 の読み取りと通常操作を利用できる。現行版は同一 Store で稼働中の現行版の書き手を識別する。照合できた旧版のロックを保持中の別起動があれば `incompatible_writer` で拒否する。

別の非終端実行で監視記録を利用できない場合は、その起動を確認して、旧版プロセスが停止・隔離済みかを調べる。確認した範囲を `evidence` に記録し、該当する `run_id` と `launch_id` を `isolated_legacy_launches` に列挙する。対象の復旧では `decision` に対象起動の判断を記す。旧版互換性を照合できず隔離の申告もない別起動があれば、状態を保ったまま `legacy_writer_unconfirmed` を返す。初回操作の結果には版の切り替えと照合結果が記録される。

次の例は実行24と保存点12を扱う。実際の ID と判断理由に置き換える。操作ごとに照合した情報を別ファイルに残しておくと、出力に失敗しても同じ入力を再送できる。

```sh
inspect_run() {
  automl --store data/store --read-only read --record run_control --run-id 24
}
target_of() {
  python -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["target"]))' < "$1"
}
mkdir -p data/work/run-control
inspect_run > data/work/run-control/before-recovery.json
cat data/work/run-control/before-recovery.json
```

対象の Store・起動・保護とホスト側の証拠を照合し、旧起動を隔離したと判断した例では、既定の保護を残して復旧する。

```sh
automl --store data/store recover-run --request-id recover-24 \
  --target "$(target_of data/work/run-control/before-recovery.json)" --actor operations-agent \
  --reason '計算機再起動後に書き手の記録が欠けた' \
  --evidence '["対象ホストと起動IDを照合した","対象ホストがこの起動後に再起動した"]' \
  --decision '再起動前のプロセスは終了したと判断し、占有と保存点の保護を残す'
automl --store data/store --read-only read --record run_control_history --run-id 24
```

続きの占有と保存点12の管理用保護が不要と判断した時点で、現在の状態を読み直して解除する。実行中の別利用者の保護は、その利用者の実行に結び付いている。

```sh
inspect_run > data/work/run-control/before-release.json
cat data/work/run-control/before-release.json
automl --store data/store release-protection --request-id release-24-12 \
  --target "$(target_of data/work/run-control/before-release.json)" --checkpoint-ids '[12]' \
  --release-continuation true --actor operations-agent --reason '後続操作の入力を確認した'
inspect_run
```

別の操作として、保存点15を保管しておく場合は、新たに観測した状態を使って実行24の管理用保護を設定する。解除時は `release-protection` の `--checkpoint-ids` に `[15]` を指定する。

```sh
inspect_run > data/work/run-control/before-protect.json
automl --store data/store protect-checkpoints --request-id protect-24-15 \
  --target "$(target_of data/work/run-control/before-protect.json)" --checkpoint-ids '[15]' \
  --actor operations-agent --reason '比較対象の評価結果を照合中'
```

出力障害時は、操作前に保存したファイルを使って同じ要求 ID と引数を再送する。正常なコピーに管理用保護の履歴と効力は引き継がれる。コピー先を操作する場合は、新しい `target` と新規の要求 ID を使う。 [管理操作と公開記録](../30_detailed_design/01_experiment_api.md#復旧保護と解除)

## 削除後の容量回収

保存点を削除した後に呼び出し元が停止した場合や `blob_collection_failed` が返った場合は、同じ Store に同じ要求 ID と保存点 ID で `delete_checkpoint_state` を再送する。回収待ちは DuckDB に含まれ、同じ Store の後続の削除要求でも処理される。共有する保持参照が残るファイルは、最後の参照が解除されるまで保持される。 [削除の公開 API](../30_detailed_design/01_experiment_api.md#状態停止判断と削除の引数)

確定前の中断で残った一時ファイルや未参照の blob は、稼働中の操作が新たに公開する場合がある。手動で片付ける場合は実行と API 操作を終え、未参照であることを確かめてから行う。SQLite Store の変換では、回収待ちの行を引き継ぎ、確定した保持参照のある blob をコピーする。

## 旧形式の履歴

`store.sqlite` の schema version 1 は、その Store を作成したリビジョンの読み取り専用 API で開く。`history.sqlite3` を持つ実験ディレクトリは、従来の Python API `automl.experiment.Experiment` で参照できる。旧形式の履歴を保管して現行形式で新しい実験を始めるときは、`Store` または CLI の `--store` に別の空ディレクトリを指定する。[旧形式の履歴の回帰試験](../../tests/automl/experiment/test_backup_recovery.py)

旧形式のデータカタログ、再生成できるデータセット索引、MLflow の表示 DB は、それぞれの履歴参照・再構築手順を使う。コーパスのメタデータ索引も専用のセットアップ手順で作成する。[MLflow の表示とコーパス索引の準備](02_make_and_scripts.md)

## テスト用の正本

テストでは小さな入力例・ラベル・レシピを使う。正本、作業領域とコピー元・先は、それぞれ `data/mock/` 配下のケース専用領域に置く。移行試験では、コピー元と元の作業領域を参照できない状態で、復元先の ID・関係・バイト列を確認する。 [テスト設計](../50_unit_testing/01_unit_test_design.md)
