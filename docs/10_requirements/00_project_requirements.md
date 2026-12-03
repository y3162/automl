# プロジェクト共通要件

人と外部エージェントが条件を選び、Linux 上で機械学習の学習や評価を依頼する。基盤は一つの依頼を一つの実行として記録し、その条件、使用、評価、保存点と判断を後からたどれるようにする。目標や制約は呼び出し元が管理し、必要に応じて根拠とともに判断として記録する。

2026-12-03 の差分レビューで合意した Q1〜Q33 の契約は、次の文書に収録する。

| 対象 | 参照 |
| --- | --- |
| 実行計画と呼び出し元の操作 | [実行の計画と依頼](../20_basic_design/01_execution_flow.md) |
| store の事実とバイト列、要求の受領 | [履歴の事実とバイト列](../20_basic_design/02_history_and_artifacts.md) |
| 外部コーパス、固定ソースと再実行 | [外部データと固定ソース](../20_basic_design/06_execution_and_replay.md) |
| 開始、状態、待機、停止、読み取り、判断、状態の削除 | [Store の公開 API](../30_detailed_design/01_experiment_api.md) |
| 設定と部品の役割 | [部品と開始設定](../30_detailed_design/02_configuration.md) |
| 実行の書き手、子プロセスと状態遷移 | [起動・状態取得・停止](../30_detailed_design/03_execution_state_and_processes.md) |
| 続きと初期化、使用範囲と削除保護 | [保存点の関係と使用範囲](../30_detailed_design/04_checkpoint_management.md) |
| データ版と評価の参照 | [データ版](../30_detailed_design/05_dataset.md)・[評価](../30_detailed_design/09_evaluator.md) |
| スキーマと JSON の規則 | [store.sqlite の表定義](../30_detailed_design/11_store_schema.md) |
| 子が呼ぶ操作、学習手順と評価手順 | [ランタイム API](../30_detailed_design/12_runtime_api.md) |
| 正本と外部データの移行 | [データの配置とバックアップ](../90_operations_and_maintenance/01_data_and_backup.md) |

## 手法が選ぶ条件

| 部品 | 個別実装が決めること |
| --- | --- |
| データ | 分割、同じ版の生成・取得方法、実体を保持する必要性、生成結果を照合する基準。 [データ版](../30_detailed_design/05_dataset.md) |
| 変換 | 実際に適用した条件、再適用に必要な入力、続行に必要な状態。 [変換](../30_detailed_design/06_transform.md) |
| モデル | 構造、入出力、推論操作、状態の表現と適合性、部分初期化で扱う名前。 [モデル](../30_detailed_design/07_model.md) |
| 学習手順 | 更新と停止の条件、保存時点、続きから再開できる範囲と粒度、学習後の評価入力と手順。 [学習手順](../30_detailed_design/08_trainer.md) |
| 評価手順 | 対象、指標、集計、個別失敗への対応、完了条件と追加で保持するバイト列。 [評価](../30_detailed_design/09_evaluator.md) |

同じ計算の再現や中断前後の比較を行う手法は、条件と比較範囲を定め、独立に照合できる入力と期待値を用意する。数値の許容差は手法の検証条件として指定する。 [数値等価性](../20_basic_design/04_runtime_contracts.md#数値等価性)・[テスト設計](../50_unit_testing/01_unit_test_design.md)
