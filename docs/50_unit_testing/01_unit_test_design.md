# 実験基盤のテスト設計

契約上の拒否は、`code`、対象と規則を示す `detail`、元の行と保持参照が維持されることを確認する。受理した操作は、応答と、別の Store 接続から取得できる事実・バイト列を照合する。競合や障害の試験では、公開操作の順序を制御し、各時点で何を独立に読めるかを比較する。 [Store の公開 API](../30_detailed_design/01_experiment_api.md)

## 受付・要求・状態

| 条件 | 確認する動作 | 試験 |
| --- | --- | --- |
| 正本がまだ無い、既知の形式に対応する、未知の形式または破損がある | 受理した開始と判断で作成する。読み取りと拒否された要求では作成しない。異なるスキーマ版やアプリケーション ID は拒否し、元のファイルを保持する。 | [受付](../../tests/automl/experiment/test_contract_acceptance.py)・[公開操作](../../tests/automl/experiment/test_store_operations.py)・[DuckDB と JSON](../../tests/automl/experiment/test_contract_database.py) |
| 初回、同一要求の再送、異なる引数や別の操作での再送、拒否後の訂正 | トランザクションで一件を確定する。同じ ID と同じ引数では元の結果を再生し、受領済み ID で相違する場合は `request_conflict`。拒否後は同じ ID を使える。 | [要求の同一性](../../tests/automl/experiment/test_request_identity.py)・[受付](../../tests/automl/experiment/test_contract_acceptance.py) |
| 学習のみ、評価のみ、学習後に評価。部品や入力参照が不適合 | 指定計画の段階を作る。役割の必須条件、部品名、構築に必要な設定、外部コーパス、参照の種別と有無を検査し、受付拒否時に実行を作らない。 | [受付の試験](../../tests/automl/experiment/test_contract_acceptance.py)・[評価入力](../../tests/automl/experiment/test_measurement.py) |
| 起源なし、失敗・中断を起源とするやり直し、続き、複数保存点からの初期化、評価のみ | 起源と保存点の関係、または初期化先の部品名と各保存点の関係を照合する。必要な保存点のうち一件の状態が削除済みであれば、開始を拒否し、他の保存点の保護も確定前の状態を保つ。 | [受付と起源](../../tests/automl/experiment/test_contract_acceptance.py)・[初期化と検証の保護](../../tests/automl/contract_integration/test_checkpoint_protection.py) |
| 同じ保存点を使う開始が並行する | 先に受理した続きの再送は元の ID を返す。新規の続きは `continuation_busy`。初期化と評価の受付は可能で、利用実行が終端するまで保存点を保護する。 | [受付の競合](../../tests/automl/experiment/test_contract_acceptance.py)・[保存点の削除](../../tests/automl/experiment/test_store_operations.py) |
| 状態取得と待機。期限なし・0・有限・不正な期限 | 期限までに完了した最新の観測、UTC の観測時刻、期限到達を返す。初回観測を完了できない場合は未取得を示す。終端の確定と観測の競合を作り、受領保存と別プロセスでの再送に同じ観測が使われることを確認する。 | [状態と期限](../../tests/automl/experiment/test_store_operations.py)・[状態と受領](../../tests/automl/contract_integration/test_store_roundtrip.py)・[期限とコミットの競合](../../tests/automl/contract_integration/test_wait.py) |
| 知らない符号を含む記録 | 読み取りは符号を保持する。終端を判定できない `wait` や分類が必要な操作は拒否し、行を保つ。 | [公開操作](../../tests/automl/experiment/test_store_operations.py)・[未知の符号](../../tests/automl/contract_integration/test_store_roundtrip.py) |
| 停止の初回と再依頼、終了後の依頼、終端との競合 | 最初の停止要求だけを実行に記録する。後続の停止にも応答し、終端を先に確定した実行の状態を保持する。停止が先なら子終了後に中断を確定する。 | [停止の公開操作](../../tests/automl/experiment/test_store_operations.py)・[書き手の統合試験](../../tests/automl/contract_integration/test_supervision.py) |

## 管理プロセス、書き手と子プロセス

| 条件 | 確認する動作 | 試験 |
| --- | --- | --- |
| ソースの捕捉と展開。同じ内容、未コミット変更、除外対象、外部コーパス | ZIP の順序、時刻、フラグ、属性、圧縮方式を照合する。同じ内容は同じダイジェストを持つ。変更した通常ファイルを含め、展開先を実行ごとに作る。外部実体はリンクで参照する。 | [アーカイブと外部データ](../../tests/automl/experiment/test_source_archive.py)・[展開時の照合](../../tests/automl/contract_integration/test_source_validation.py)・[凍結したソースでの実行](../../tests/automl/contract_integration/test_execution.py) |
| 部品の検査中の別実行の書き込み、受理までに変化する入力 | 準備中に無関係な書き込みが確定し、受理時には要求の同一性、入力の有効性、占有と保護が整合する。検査したソースと実行ソースのダイジェストを照合する。 | [開始準備の並行試験](../../tests/automl/contract_integration/test_start_preparation.py)・[ソースの統合試験](../../tests/automl/contract_integration/test_source_validation.py) |
| 受理前、初回公開後、受理を確認できない状態での障害 | 各時点の受理状況を応答から識別できる。初回公開後の同期処理への障害注入では、同じ要求を再試行したときの受領と耐久化の結果、実行が一件であることを照合する。 | [初回公開への障害注入](../../tests/automl/contract_integration/test_start_preparation.py)・[受付の確定とロールバック](../../tests/automl/experiment/test_detached_writer.py) |
| 受付確定前の書き手の生存記録、呼び出し元の終了、子の構築順 | 書き手の生存を記録してから受付を確定する。確定前のロールバック後は再送でき、確定した実行は呼び出し元が終了した後も進む。部品生成中は段階が `pending` で、名前順に生成する。 | [書き手の統合試験](../../tests/automl/contract_integration/test_supervision.py)・[構築順](../../tests/automl/contract_integration/test_execution.py)・[段階遷移](../../tests/automl/experiment/test_contract_transitions.py) |
| 子の生成前に書き手が捕捉した例外 | 実行と起動を照合し、元の例外と traceback の取得・保存結果を取得する。作業領域の片付け、書き手の喪失と回収、再送、捕捉・確定の障害を確認する。traceback の準備を止めている間に、別の要求の確定を観測する。 | [書き手の試験](../../tests/automl/experiment/test_detached_writer.py)・[ソース照合時の診断](../../tests/automl/contract_integration/test_source_validation.py) |
| 共通コードと依存の実体を変えた実行 | 共通コード、同じパッケージ版とファイルサイズ・更新時刻の別内容、ネイティブライブラリの別ビルドを識別できる。起動時に準備した環境と、強制終了までに確定した観測を公開履歴から取得する。 | [実行環境の統合試験](../../tests/automl/contract_integration/test_execution_environment.py) |
| 独立した保存場所、同じ場所の別表記 | 実プロセスの状態、標準出力と標準エラー、占有、削除保護が保存場所ごとに独立する。正規化後に同じ場所を指す別表記からは、同じ管理単位の事実を取得できる。 | [Store の分離](../../tests/automl/contract_integration/test_store_isolation.py) |
| 管理プロセスの同時起動、実行中の読み取りと停止 | 並行起動した複数実行とパスの別表記が同じ管理プロセスを使い、状態、使用のページ取得、停止ができる。別の Store の実行は独立して進む。 | [CLI での並行実行](../../tests/automl/contract_integration/test_manager_public.py) |
| 確定直前と直後に管理プロセスと呼び出し元を中断 | 別の管理プロセスが確定済みの記録を取得できること、同じ要求の再送で一件に確定すること、同じ ID への異なる要求を拒否することを確認する。実行中の保存点は、応答を失った場合も内容と使用範囲を照合する。 | [CLI からの再送](../../tests/automl/contract_integration/test_manager_public.py)・[実行中の中断と保存点](../../tests/automl/contract_integration/test_supervision.py) |
| 管理プロセス交代中の読み取りと保護、呼び出し元の切断 | 旧管理プロセスから参照を取得した呼び出し元が読み終えるまで回収を待たせる。書き込みの確定前に切断した後は、その管理プロセスを使う次の呼び出しで元の確定済みの行を取得する。 | [管理プロセスの試験](../../tests/automl/experiment/test_store_manager.py)・[blob 読み取りの並行試験](../../tests/automl/contract_integration/test_read_blob_concurrency.py) |
| 子を起動する前、処理中、通知に応答できない場合に停止を依頼 | 起動前の停止では子の生成を見送る。協調停止では確定済みの記録を保持する。応答しない子も書き手が終了させ、終了までは保護を維持する。 | [子の起動前の停止](../../tests/automl/experiment/test_detached_writer.py)・[書き手の統合試験](../../tests/automl/contract_integration/test_supervision.py) |
| 書き手が消えた、生存記録を喪失した | 子が書き手の消失を検知して終了する。Store、実行、起動に対応する記録から書き手と子の終了を確認できれば、書き込み可能な状態取得で中断を確定する。確認の根拠が失われた場合は、最後の状態、占有と保護を維持する。読み取り専用の操作は記録済み状態を返す。 | [生存記録が残る場合](../../tests/automl/experiment/test_detached_writer.py)・[Store の分離と生存記録の喪失](../../tests/automl/contract_integration/test_store_isolation.py) |
| 構築失敗、手順の例外、処理中の子終了、段階完了後の異常終了 | 例外の理由と異常終了の段階を確認する。`running` には理由が無ければ `"child exited"` を付け、`pending` は見送る。異常終了の場合は全体を失敗にする。終端ログを確定し、それまでの事実を保持する。 | [標準出力と標準エラー](../../tests/automl/experiment/test_detached_writer.py)・[実行結果の統合試験](../../tests/automl/contract_integration/test_execution.py) |
| 学習後に選択した手順、空の配列、明示の見送り・失敗、不正な選択 | 入力、保護と `evaluators` ログを段階の遷移と一緒に確定する。配列順・空配列・理由の保存を確認する。不正な保存点や手順名では学習を失敗、評価を見送りにする。 | [段階遷移](../../tests/automl/experiment/test_contract_transitions.py)・[学習と評価の統合試験](../../tests/automl/contract_integration/test_execution.py) |
| 評価だけの実行、Evaluator の生成失敗、途中で評価手順が失敗 | 受理した入力は部品の生成失敗後も取得できる。予定順、呼び出しの開始と正常復帰、例外、完了が未確認の状態を照合する。段階や実行が失敗した場合も、先に確定した測定とバイト列を取得できる。 | [受理済みの評価入力](../../tests/automl/contract_integration/test_start_inputs.py)・[実行結果の統合試験](../../tests/automl/contract_integration/test_execution.py) |

## 永続化する事実

| 条件 | 確認する動作 | 試験 |
| --- | --- | --- |
| 表定義、参照整合性、有効な整数と文字列、JSON の境界 | DDL、版、アプリケーション ID、確定済み ID の再利用防止を照合する。省略値と明示の JSON `null`、整数と浮動小数を区別する。正準化した文字列で再送を比較し、非有限値と重複キーを拒否する。 | [DuckDB と JSON](../../tests/automl/experiment/test_contract_database.py)・[CLI での入力検査](../../tests/automl/test_cli.py) |
| 入力なしのレシピ版、入力版やコーパスを参照するレシピ版、バイト版 | 入力の要否、サンプル参照、レシピまたはバイト列を照合する。再送でも初回の版と登録元が残る。コーパスの読み取りでは、新規登録、再登録、既存版からの再生成で、実行の宣言と ID・パスの対応を確認する。 | [データ版の試験](../../tests/automl/experiment/test_facts.py)・[MNIST の Store 実行](../../tests/examples/mnist/test_mnist_store.py) |
| 用途別の評価入力と外部予測の取り込み | 状態が残る保存点、予測の版、既存の測定、名前付き出力を参照できる。予測取り込みは開始時に確定し、要求の照合にはダイジェストを使う。入力の混在や参照キーの欠落を拒否する。 | [開始と取り込み](../../tests/automl/experiment/test_contract_acceptance.py)・[評価入力](../../tests/automl/experiment/test_measurement.py)・[CLI の予測入力](../../tests/automl/test_cli.py) |
| 使用位置、保存点の終端、過去の保存点の再送 | プロセスごとの欠番を拒否する。空の終端一覧、複数プロセス、終端より後の使用、続きでの位置の振り直しを確認する。更新と検証の用途が混在する使用記録を保存点の終端で読み、状態を削除した後も同じ範囲と条件を確認する。再送は内容一致なら元の ID を返し、状態の削除後も保存時ダイジェストを比較する。 | [使用と保存点](../../tests/automl/experiment/test_facts.py)・[保存点に対応する使用範囲](../../tests/automl/contract_integration/test_checkpoint_usage_scope.py) |
| 検証と後続の評価、測定・集計・名前付き出力 | 学習中に保存点を検証に使える。測定、集計、名前付き出力から登録した評価呼び出しをたどれる。複数の評価で確定した測定への直接参照や、再利用した出力の評価 ID と名前を照合する。 | [評価の記録](../../tests/automl/experiment/test_measurement.py)・[評価入力の再利用](../../tests/automl/contract_integration/test_evaluation_reuse.py) |
| ログ、予約名、判断とその訂正 | 予約名の子からの記録は拒否する。名前と内容が一致する再送では一件を保つ。判断の本文を保存し、訂正前の判断と実行・評価・保存点の根拠をたどれる。 | [ログ](../../tests/automl/experiment/test_facts.py)・[判断](../../tests/automl/experiment/test_store_operations.py) |
| 一件と一覧、範囲・件数と継続、ページ間の追記 | 型ごとの識別子、順序、メタデータ、取得したバイト列を照合する。追記と並行して境界を固定し、欠落や重複なしに続けて取得できる。通常の取得では受領行が増えず、固定再送用の取得はページごとに元の結果を返す。 | [記録の読み取り](../../tests/automl/experiment/test_contract_read.py)・[ページ境界と固定再送](../../tests/automl/contract_integration/test_history_paging.py) |
| 検証入力登録・削除・終端の競合、共有参照、回収の中断と再試行 | 入力の登録が先なら利用実行の終端まで削除を拒否し、削除が先なら登録を拒否する。最後の保持参照が外れたファイルを回収する。参照解除の確定後にプロセスが終了しても、再試行や後続の削除で回収を続けられる。過去の読み取りの再送は保存済み JSON と現時点で保持されるバイト列を返す。 | [検証入力の保護](../../tests/automl/contract_integration/test_checkpoint_protection.py)・[実体の再回収](../../tests/automl/contract_integration/test_blob_collection.py)・[読み取り再送](../../tests/automl/experiment/test_contract_read.py) |
| 正本だけの移行、ファイルの欠落・改変 | 実行と API 操作の終了後に `store.duckdb` と `blobs/` をコピーし、移行元を参照せずに同じプロジェクト ID、実行、関係とバイト列を取得する。有効な blob の欠落や照合不一致は `invalid_store`。 | [正本のコピー](../../tests/automl/contract_integration/test_store_roundtrip.py)・[破損の読み取り](../../tests/automl/experiment/test_contract_read.py) |
| SQLite Store からの変換と DuckDB のコールドバックアップ | version 2 と 3 の行・ID・受領・実体を照合する。変換中断後の再試行、既存の変換先への拒否、破損した実体や SQLite のジャーナルを検出した場合の元データの保全を確認する。CLI で WAL を反映してコピーした先でも元の受領を再送できることを確かめる。 | [SQLite 変換](../../tests/automl/experiment/test_store_migration.py)・[移行とバックアップの CLI](../../tests/automl/test_store_maintenance_cli.py) |
| CLI の設定、状態、blob 出力 | YAML と個別オプションが同じ受付条件で動く。実行状態を含む正常応答は stdout の JSON と終了コード 0。stderr の JSON と終了コード 1 で、操作の拒否と、受領後の `output_error` を区別できる。実プロセスで出力先を変えた再送、保存点削除後の再送、要求 ID への異なる取得条件の指定を照合する。 | [CLI の試験](../../tests/automl/test_cli.py)・[出力と受領の試験](../../tests/automl/contract_integration/test_cli_output.py) |

作業領域を変更したときは、変更前の正本から空の作業領域に必要なデータを再生成し、対象の操作の結果を照合する。たとえば MNIST の試験では、正本をコピーした先で同じ版の外部データを用意し、保存点から再評価した測定値を元の評価と照合する。[空の作業領域からの再生成](../90_operations_and_maintenance/01_data_and_backup.md#空の作業領域からの再生成)・[MNIST のコピーと再評価の試験](../../tests/examples/mnist/test_mnist_store.py)

## 個別手法の試験

XOR と MNIST は小さな入力から、実際の更新、データ版の登録、使用、保存点と測定の追跡を確認する。XOR の継続試験では、停止を検証の予定前や予定の境界に入れ、更新・検証・停止判定の順を照合する。非有限の演算は通常の二値予測になる前に検出できることを確認する。MNIST は状態付き変換の保存と復元、検証と単独評価に適用した状態と条件を照合する。 [XOR の起動・評価](../../tests/examples/xor/test_store_examples.py)・[MNIST の保存と復元](../../tests/examples/mnist/test_mnist_store.py)

XOR の保存点利用では、作成時と同じモデル、設定だけを変えたモデル、実装だけを変えた同名モデルを使い、測定と保存された予測を保存状態から計算した値と照合する。作成元と利用側の部品設定・固定ソースは、別の読み取り専用 Store で取得する。状態形式が適用できないモデルでは評価が失敗することも確認する。 [XOR の保存点利用](../../tests/examples/xor/test_store_examples.py)

## 実行方法

プロジェクトルートで次を実行すると、実プロセスを使った統合試験、単体試験、XOR・MNIST の例を確認できる。

```sh
make venv-examples
.venvs/examples/bin/python -m pytest -q tests/automl tests/examples \
  --ignore-glob='tests/automl/test_mlflow*.py'
```

CPU 試験全体は `make venv-examples venv-mlflow` の後に `make test-cpu`（別名 `make test`）で実行する。共通基盤、examples、コーパス、旧形式の MLflow を対象とする。[プロファイルと仮想環境](../90_operations_and_maintenance/02_make_and_scripts.md#make-ターゲット)

書き込みを伴う試験の正本、作業領域とコピー元・先は、ケースごとに `data/mock/` 配下に置く。一時ファイルとキャッシュは起動ごとの作業領域を使い、作成した領域を片付ける。 [テスト領域の準備](../../tests/pytest_workspace.py)

## 検証記録

| 起点のコミット | 主な確認項目 | 検証記録 |
| --- | --- | --- |
| `fbb790d316cc` | 旧形式に対する CPU 監査 40 件、コピーによる移行・復元 | [CPU 監査と改修](02_legacy_experiment_cpu_audit.md) |
| `215ff657` | 監査指摘ごとの契約、試験結果、保存した実行 ID との照合 | [Store と手法の再構築](03_store_and_method_rebuild.md) |
| `78233d60` | CLI の出力失敗後の再送、保持バイト列、終了時のログと待機期限、保存状態と更新、評価の分割 | [Store と手法の再調査・回帰検証](04_store_and_method_regression.md) |
| `beb68232` | 公開 API の受付から学習・評価・履歴参照までの一連の操作 | [総合調査と改修後の検証](05_end_to_end_verification.md) |
| `7c34cc01` | DNS の音声合成、学習・検証条件と公式実装との差分 | [TF-Locoformer の比較監査](06_tf_locoformer_dns_audit.md) |
| `7c34cc01` | 改修後のレシピ再生成、波形、保存点の選定、検証損失と GPU 計算の照合 | [TF-Locoformer の改修と再検証](07_tf_locoformer_dns_alignment.md) |
