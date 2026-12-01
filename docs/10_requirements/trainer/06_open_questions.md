## Trainer で選ぶ事項

個別実装は分散方式、タスクが定める停止可能地点、保存する学習状態、再開に対応する範囲と粒度、中断せず学習した場合との数値の許容差を定める。同じ枝の復旧地点、学習終了後の新規書き込みの扱い、保存点の公開と使用履歴の確定は Experiment と Dataset の共通契約に従う。 [Trainer の機能要件](02_functional_requirements.md)・[保存点と再開](../../20_basic_design/05_checkpoints_and_resume.md)・[Dataset の機能要件](../dataset/02_functional_requirements.md)
