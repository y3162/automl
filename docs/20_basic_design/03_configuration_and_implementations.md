# 設定と実装の選択

呼び出し元は計画に必要な部品を名前で指定する。同じ役割の部品を複数使う場合、名前は部品の呼び分けや引き継ぐ状態の指定に使う。確定した設定は `read(record="run", run_id=...)` で取得でき、実行時のソースと対応する。 [設定の詳細設計](../30_detailed_design/02_configuration.md)

## 実装者による版管理

学習率・更新回数・利用する分割などは YAML の対象部品の `settings` に置く。実装を差し替えて比較するときは、それぞれのクラスを選べるよう `class_name` に指定する。過去の実行の設定とソースは store に対応づけて残る。 [手法の配置と版管理](../90_operations_and_maintenance/03_source_layout_and_versions.md)・[ソースと実行の再現](06_execution_and_replay.md)
