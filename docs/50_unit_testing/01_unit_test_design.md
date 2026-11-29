# 単体テスト設計

実験を再現するには、使ったデータ、学習を再開する状態、評価に採用した測定結果を正しく特定できる必要がある。そこで、正常時の戻り値に加え、途中で失敗した時点で何が確定しているか、同じ依頼を再送すると何が返るかを確認する。[プロジェクト共通要件](../10_requirements/00_project_requirements.md)

各表のテスト欄から、操作と合格条件を検証するコードを参照できる。要件 ID は、そのケースが担当する受け入れ基準の観点を示す。

## テストの単位とデータ

- 一つのテストで判定するのは、一つの部品の公開操作、または一つの状態判定とする。Trainer と Evaluator には、小さな入力と、使用した ID・報告順・保存状態を記録できるテスト用コンテキストを渡す。
- 設定ファイルには `tmp_path`、使用履歴の SQL にはテストごとに開いたインメモリ SQLite を使う。トランザクションや成果物の実体を検証するときは、`data/mock/store/` 配下にケース専用の正本を作る。一時プロジェクトを使うケースも、その中の `data/mock/store/` と `data/mock/work/` で完結する。[テスト用の正本](../90_operations_and_maintenance/01_data_and_backup.md#テスト用の正本)
- XOR はインラインの4点または Git 管理の CSV を使う。MNIST の計算には固定配列、読み出しにはテスト中に生成した小さな IDX を使う。ID・順序・件数・保存済みバイト列は完全一致で照合し、数値計算は手法ごとの基準で照合する。[XOR の入力](../../configs/examples/xor/samples.csv)・[MNIST のフィクスチャ](../../tests/examples/mnist/conftest.py)
- 時間に依存する競合は `Barrier` や `Event` で操作順を作る。書き込み失敗は対象の書き込みだけを一度失敗させ、同じ要求を再送する。実 worker の起動・監視、別クローンからの再実行、CLI からの学習・評価の一巡は結合・システムテストで確認する。[プロセス監視](../../tests/automl/experiment/test_supervision.py)・[再実行](../../tests/automl/experiment/test_replay.py)・[XOR の一連の実験](../../tests/examples/xor/test_experiment.py)

## Experiment の設定・受付・状態判定

設定の解決は YAML と小さな部品クラスだけで試せる。枝の占有には専用の Store を使い、終了判定には worker の終了コードと、学習・評価それぞれの確定済みの状態を与える。[設定の詳細設計](../30_detailed_design/02_configuration.md)・[実行状態の遷移](../30_detailed_design/03_execution_state_and_processes.md)・[Experiment の受け入れ基準](../10_requirements/experiment/05_acceptance_criteria.md)

| 対象 | 入力と操作 | 合格条件 | テスト |
| --- | --- | --- | --- |
| `load_config` の継承 | 保存済みの実装 B を親 YAML で A、子で再び B にする。別ケースで同じ実装の辞書とリストを上書きする。 | 戻した B の設定には子が明示した値だけが残る。同じ実装の辞書は未指定キーを保持し、リストと `plan` は子の値になる。 | 既存 [test_config.py](../../tests/automl/experiment/test_config.py) |
| YAML の重複キー | 同じマッピングの4行目に `width: 4`、5行目に `width: 9` を書く。 | `invalid_config` の `details` にファイル名、行番号 5、キー名 `width` が入る。 | 既存 [test_config.py](../../tests/automl/experiment/test_config.py) |
| 設定の受付条件 | XOR の `start` に逆順の計画、Trainer に指定した `Identity`、存在しない Model、評価入力の欠落をそれぞれ渡す。 | 最初の3件は `invalid_config` で計画・部品・実装名を特定できる。入力欠落は `invalid_request` で Evaluator を示す。どの場合も実行履歴は空。 | [XOR の受付](../../tests/examples/xor/test_run_contracts.py) |
| 同じ枝の受付（EX-A-010・014） | 空の枝に同時に3件を要求し、うち2件の要求 ID と引数を同じにする。 | 作られる実行は1件。受理した要求の再送は同一 ID、競合した別要求は `branch_busy` と占有中の実行 ID を返す。起動前の失敗を確定すると枝が空く。 | 既存 [test_store.py](../../tests/automl/experiment/test_store.py) |
| 全体の終了判定（EX-A-019・020） | XOR の並行評価または学習の失敗を確認して、進行中のもう一方に停止を要求する。別ケースでは学習成功後の評価を2件で停止する。両段成功後の worker 異常終了も試す。 | 一方が失敗した実行は全体が `failed` で、失敗理由と中断理由がそれぞれ残る。学習成功後の評価停止では全体が `interrupted` で、測定した2件を取得できる。worker の終了コードが 7 なら両段の成功と保存点が残り、全体の状態は `failed`、エラーコードは `execution_failed`。 | [並行実行と中断](../../tests/examples/xor/test_experiment.py)・[worker の異常終了](../../tests/examples/xor/test_run_contracts.py) |
| 評価のみの実行を挟む再開（EX-A-003） | 第2ラウンドの保存後に学習を中断し、同じ枝で第1ラウンドの保存点を2回評価してから再開する。 | 再開元は中断した学習実行で、再開保存点は第2ラウンド。 | [XOR の中断と再開](../../tests/examples/xor/test_experiment.py) |
| 評価候補が0件（EX-A-024） | 4件の XOR 検証で完了条件を5件にして、最良保存点の選択結果を空にする。タスクが見送りと必須評価の失敗をそれぞれ報告する。 | 両方で学習は成功。見送りでは評価が `skipped`、全体が成功。必須なら評価と全体が失敗し、状態と履歴の双方にタスクの理由が残る。 | [XOR の保存点選択](../../tests/examples/xor/test_experiment.py) |

## Dataset・Transform

データの読み出しは版 ID を、使用の記録は使用 ID と位置を起点に観測する。同じサンプルを二度使った場合と、一回の使用を二度報告した場合で件数が変わる。[Dataset の受け入れ基準](../10_requirements/dataset/05_acceptance_criteria.md)・[Transform の受け入れ基準](../10_requirements/transform/05_acceptance_criteria.md)

| 対象 | 入力と操作 | 合格条件 | テスト |
| --- | --- | --- | --- |
| 固定版の読み出し（DS-A-001・003） | CSV のサンプル `104` のラベルを 1 から 0 に変更する。変更前の版作成要求を再送し、新しい要求 ID でも版を作る。 | 再送は変更前の版 A を返す。開いておいた A では引き続き 1、新しい版 B では 0 が得られる。 | 既存 [test_data.py](../../tests/examples/xor/test_data.py) |
| 生成サンプルの登録（DS-A-002・003・006・015） | 同じ要求 ID とレシピを再送する。別ケースで入力素材の欠落、実体だけの登録を試す。 | 再送は同じサンプル ID を返し、記録した条件での再生成は照合に通る。入力欠落は登録失敗となる。実体だけのサンプルはレシピを要求され、対応付け後は同じ ID から取得できる。 | 既存 [生成登録のテスト](../../tests/examples/xor/test_data.py) |
| 分散した使用履歴（DS-A-010・011） | 同じバッチでプロセス 0 が A・B を報告し、プロセス 1 の未着時に `commit`。次に 1 が B・C を同じ使用 ID で二度送り、さらに C・B に変えて再送する。 | 未着時は `missing_processes=[1]` で確定範囲は空。到着後は A・B と B・C の計4使用になり、順序を変えた再送は `sample_ids` の相違で拒否される。同じ範囲を再確定しても `commit` は1件。 | 既存 [test_usage.py](../../tests/automl/dataset/test_usage.py) |
| バッチのない使用（DS-A-004・009・014） | 生成した XOR の2点のうち同じ1点を2回学習に使い、各使用記録を再送する。1回目で作った保存点と実行全体を `training_usage` で読む。 | 全体では使用順に2件、保存点では1件。両方の `batch_id` は `None`、`batches` は空で、先読み分は含まれない。版とレシピから使用した特徴を再生成できる。 | [XOR の使用履歴](../../tests/examples/xor/test_data.py) |
| 恒等変換（TR-A-004） | 教師情報付きの辞書を `Identity.apply` に渡し、返った再現情報で再適用する。教師情報のない配列でも同じ操作を行う。 | 両方でデータと付随情報が保たれる。再現情報に未知の条件を渡すと `ValueError`。 | [教師情報付きの入力](../../tests/automl/transform/test_identity.py)・[XOR の配列](../../tests/examples/xor/test_data.py) |
| 変換条件の再適用（TR-A-001・005 の再適用操作） | `ScaleFeatures(2)` で `[[1, -1]]` を変換し、返った条件で再適用する。さらに `scale=3` の再現情報を渡す。 | 初回と再適用はともに `[[2, -2]]`、記録した条件は `{"scale": 2}`。異なる条件では `ValueError` から尺度の不一致が分かる。 | [XOR の変換](../../tests/examples/xor/test_data.py) |

## Model・Trainer

モデルは取り出した状態を比較し、Trainer は保存点の前後で実際に使ったデータと更新後の状態を比較する。[Model の受け入れ基準](../10_requirements/model/05_acceptance_criteria.md)・[Trainer の受け入れ基準](../10_requirements/trainer/05_acceptance_criteria.md)・[停止条件と中断要求](../30_detailed_design/08_trainer.md#停止条件と中断要求)

| 対象 | 入力と操作 | 合格条件 | テスト |
| --- | --- | --- | --- |
| 完全復元と部分引き継ぎ（MD-A-003・005・006） | 学習済みの `TinyMLP` を完全復元する。同じ初期化条件で `hidden_weight` だけを引き継ぐ。幅を変えたモデルでも同じ引き継ぎを試す。 | 完全復元時は全状態が保存値に一致する。部分引き継ぎでは指定した重みだけが保存値に一致し、残りは新規初期値になる。幅が異なる場合は該当名を伴う失敗となる。 | 既存 [test_xor_training.py](../../tests/examples/xor/test_xor_training.py) |
| `Model.build` の構築モード（MD-A-002・003・004・007） | 積特徴の平均を保存するテスト用 XOR モデルを学習する。完全復元と、重みを引き継いで平均を保持・再初期化する場合を比較する。不正な状態や `retain` の指定も試す。 | 新規の平均は0、学習・完全復元後は3。部分初期化で得た各値と `initialization_report` の内訳が指定に一致する。状態の欠落や構築モードに合わない指定は理由付きの `ValueError`。 | [XOR モデルの構築](../../tests/examples/xor/test_xor_training.py) |
| 部分初期化の失敗（MD-A-006、EX-A-026） | 保存点から新しい枝に実在する重みと存在しない名前を引き継ぐ。同じ要求を再送した後、保持名を直して新しい要求を出す。 | 初回は欠落名と失敗理由が残り、開始状態・保存点・評価は作られない。再送は元の実行 ID、修正後は同じ枝で学習が成功し、保持・再初期化の内訳が残る。 | [XOR の初期化失敗と再試行](../../tests/examples/xor/test_run_contracts.py) |
| XOR のミニバッチ再開（TN-A-002・005） | 4点を seed 7、バッチサイズ 2 で6ラウンド学習する。通し実行と、第2ラウンドで停止して保存状態から再開する実行を比較する。 | 停止前と再開後につないだサンプル ID の列が、バッチの区切りも含めて通し実行と一致する。最終モデルと学習状態（完了ラウンド・乱数状態）も一致し、進捗の矛盾や不正な乱数状態は理由付きで拒否される。 | 既存 [ミニバッチ再開のテスト](../../tests/examples/xor/test_xor_training.py) |
| MNIST 分類の検証中断（TN-A-002） | 第1エポックの検証で停止を要求し、同じ枝で再開する。 | 再開先で第1・第2エポックを検証する。中断前後をつないだバッチごとの画像 ID と両エポックの保存状態の SHA-256 が、通し実行と一致する。 | [MNIST 分類の再開](../../tests/examples/mnist/test_classifier.py) |
| XOR の停止判定 | 検証結果を順に「未完了」「目標未達」「目標値と等しい」とする。正解率の最大化と誤り率の最小化をそれぞれ試す。 | 3回目の検証で停止し、当該評価 ID と指標値が保存点に対応する。目標到達済みの状態からの再開では追加更新が0件となる。 | 既存 [test_xor_training.py](../../tests/examples/xor/test_xor_training.py) |
| MNIST の数値計算 | 固定した3入力で MLP の1回の更新量から勾配を求め、交差エントロピーの中心差分と比べる。GAN では固定ノイズと入力画像で識別器・生成器を順に1回ずつ更新する。 | MLP の代表的な重み・バイアスの勾配は既存の絶対許容差 `0.0001` で一致する。GAN では識別器の偽画像に対するロジットが下がり、生成器更新後は出力が 0～1 の範囲で生成器の損失が下がる。 | 既存 [分類モデル](../../tests/examples/mnist/test_classifier.py)・[GAN](../../tests/examples/mnist/test_gan.py) |

## Evaluator・評価履歴

Evaluator が返す完了判定、Experiment が保存した確定件数、履歴を読み始めた時点の評価状態をそれぞれ観測する。[Evaluator の受け入れ基準](../10_requirements/evaluator/05_acceptance_criteria.md)・[評価履歴の参照 API](../30_detailed_design/10_evaluation_history_api.md)

| 対象 | 入力と操作 | 合格条件 | テスト |
| --- | --- | --- | --- |
| `automl.evaluator.evaluate` の評価対象（EV-A-001・002） | XOR モデル単独、予測バイト列単独、両方、両方省略を試す。保存済みの測定から2件を選んだ再集計も起動する。 | 単独入力では採点できる。両方指定と通常評価での両方省略は、採点前に `ValueError`。再集計は両方省略で成功し、新たな測定は0件。集計から元の実行・評価・採用した2件を取得できる。 | [評価 API](../../tests/examples/xor/test_scoring.py)・[保存済み測定の再集計](../../tests/examples/xor/test_run_contracts.py) |
| 同 API の終了報告（EV-A-004） | 上の Evaluator で有効な対象を受け、`complete` が `True`、`False`、整数 0、欠落の辞書を返す。 | 真偽値の2件は各完了条件に従った結果を返す。整数と欠落は `complete` を示す `ValueError` になる。 | [XOR の終了報告](../../tests/examples/xor/test_scoring.py) |
| 個別予測の失敗（EV-A-003・004） | 3点の XOR の中央だけでモデルの予測が毎回失敗する。打ち切り・続行・2回までの再試行を切り替える。 | 各設定で実際の呼び出し順、失敗理由と試行回数、除外・採用した ID、暫定集計の入力が一致する。 | [XOR の失敗時の採点](../../tests/examples/xor/test_scoring.py) |
| XOR の予測欠落（EV-A-003・004） | 予定96件のうち `104` の予測だけを欠き、残り95件は正解とする。必要件数を既定値と 95 に切り替える。 | いずれも正解率は 95/95。既定値では `complete=False` で暫定値、95では `complete=True` で確定値。失敗した ID・理由・試行回数 1 が得られる。 | 既存 [test_scoring.py](../../tests/examples/xor/test_scoring.py) |
| 低水準の終了APIと結果の再送（EV-A-009・010） | 結果 `r1=0.8` を保存し、必要な集計 `mean` の公開前に成功を報告する。公開後に成功を再送し、終了後に同一結果、値を変えた結果、新しい `r2` を送る。 | 初回の成功報告はエラーに未公開の集計 ID を含み、完了判定は `None`。公開後は終了でき、同一結果は初回の値を返す。値の変更と終了後の新規追加は拒否され、確定件数は1件。 | 既存 [test_evaluations.py](../../tests/automl/experiment/test_evaluations.py) |
| 読み出し中の追記（EV-A-010） | 進行中に `x, y, z` が確定した状態で1件読み、`later` を追加して評価を成功終了する。元のカーソルで続け、次に `after=z` で新しく読む。 | 続きは `y, z` で状態は `running`。新しい読み出しは `later` だけで状態は `succeeded`。 | 既存 [カーソルと正本コピーのテスト](../../tests/automl/experiment/test_evaluations.py#L71) |
| 分割取得の境界（EV-A-010） | 空の評価と既知の末尾から読む。3件の XOR 評価で1件を読み、件数違反、`cursor` と `after` の併用、未知の結果 ID を試す。 | 空と末尾は空の一覧、`next_cursor=None`、読み出し開始時の状態を返す。未知 ID は `not_found`、指定違反は `invalid_request`、上限超過は許容上限を示す。同じカーソルに有効な件数を指定すると残り2件を取得できる。 | [XOR のページ境界](../../tests/examples/xor/test_run_contracts.py)・[中断前のカーソル](../../tests/examples/xor/test_experiment.py) |
| MNIST 評価の失敗（EX-A-004・018、EV-A-004・006） | 分類では予測 JSON の不正な数字と途中の画像 ID の欠落を試す。GAN では検証またはテストの必要件数を実際の件数より1件多くする。 | 分類では判定は未報告で、失敗前に測定した画像だけを参照できる。GAN では件数不足の理由、暫定損失と採用画像が残る。検証不足なら学習失敗・後続評価見送り、テスト不足なら学習成功・評価失敗となる。元の保存点を正しい件数で再評価すると同じ損失が確定する。 | [分類](../../tests/examples/mnist/test_classifier.py)・[GAN](../../tests/examples/mnist/test_gan.py) |
| 訂正と判断の由来（EV-A-012・014） | 別実行の訂正版で元の集計を二つの役割で参照し、新しい集計を根拠に判断を記録する。 | 訂正元・理由を取得できる。新しい集計の入力には二つの役割が順に残る。元の集計から利用先を逆引きすると新しい集計は1件で、そこから判断 ID を取得できる。 | 既存 [実行をまたぐ参照のテスト](../../tests/automl/experiment/test_evaluations.py#L122) |

## 保存点・再現情報・外部出力

保存操作は、呼び出し後にもう一度一覧・状態・実体を読み、外から何が利用できるかで判定する。[保存点の詳細設計](../30_detailed_design/04_checkpoint_management.md)・[CLI の応答](../30_detailed_design/01_experiment_api.md)・[MLflow Tracking への記録](../20_basic_design/02_history_and_artifacts.md#mlflow-trackingへの記録)

| 対象 | 入力と操作 | 合格条件 | テスト |
| --- | --- | --- | --- |
| 状態の直列化 | 辞書とバイト列を持つ名前付きモデル、学習状態、進捗を `encode_states` に渡す。モデル名の挿入順を逆にしたものと、途中で切った保存データも試す。 | 挿入順によらず保存バイト列が一致し、`decode_states` で全状態が戻る。切断データは `ValueError`。 | 既存 [状態の往復テスト](../../tests/automl/experiment/test_training.py#L30) |
| 保存失敗と `latest`（EX-A-021、TN-A-009） | 更新301、300の順に保存した後、301のファイルを破損させる。別ケースで保存トランザクションを公開前にロールバックし、同じ ID で再試行する。 | `latest` は最初は301、破損後は300を指す。301の明示指定はその ID を示して失敗する。ロールバック後は一覧と保存先が空で、再試行後に内容を読み出せる。 | 既存 [test_artifacts.py](../../tests/automl/experiment/test_artifacts.py) |
| 使用中の保存点の削除（EX-A-022・023） | 利用者2件の片方だけを解放して削除を依頼する。全解放後、ファイル削除の途中で失敗させ、同じ保存点 ID で再依頼する。 | 使用中は `in_use` で `retained`。途中失敗では `deleting` として検出され、新規利用が拒否される。再依頼後は `deleted` で、利用側の独立コピーを読める。 | 既存 [test_artifacts.py](../../tests/automl/experiment/test_artifacts.py) |
| 再実行用入力の確保（PR-F-003） | 検証時に記録した CSV の SHA-256 と異なる内容を用意し、`build_manifest` に初めて保存を依頼する。 | 入力が変わった理由を含む例外となり、正本の `inputs/` に当該入力は公開されない。 | 既存 [入力変更のテスト](../../tests/automl/experiment/test_replay.py#L119) |
| CLI の終了コード | `cli.main` に不正な引数を渡す。次に Experiment の応答を差し替え、失敗済み実行に `status` と `wait`、進行中実行に `wait --timeout 0` を呼ぶ。 | 引数不正は終了コード 1、stderr にエラーの JSON、Store の生成は0回。実行状態の応答は stdout に JSON、終了コードは順に 0、1、2。 | 既存 [test_cli.py](../../tests/automl/test_cli.py) |
| MLflow に渡す指標（PR-F-006） | XOR のテスト評価で1件目の暫定誤り率と全件の確定誤り率を公開する。第1ラウンドの損失まで同期済みとして、文字列項目を含む履歴を `_metrics` に渡す。 | `train.loss` は第2ラウンドの値だけを返す。同じ評価の暫定集計は `provisional.test.first_error_rate`、確定集計は `eval.test.error_rate` として取得でき、文字列は指標から除かれる。 | [XOR の指標](../../tests/examples/xor/test_run_contracts.py)・[Tracking への登録と再同期](../../tests/automl/test_mlflow.py) |

保存点の公開と Dataset の `commit` を一緒に検証する結合テストでは、使用記録を1件遅らせて保存を失敗させる。残りが届いてから同じ要求を同時再送し、履歴にある保存点 ID と指定範囲の `commit` が各1件であることを確認する（TN-A-012）。[保存要求の再送テスト](../../tests/automl/experiment/test_training.py#L40)

## 実行方法

プロジェクトルートで `make venv-examples` を実行すると、次のコマンドで XOR と MNIST の単体・統合テストを実行できる。MNIST の IDX はテストが生成する。全体の `make test` には MLflow と音声の環境も必要となる。[環境の準備](../90_operations_and_maintenance/02_make_and_scripts.md#make-ターゲット)

```sh
.venvs/examples/bin/python -m pytest -q tests/examples/mnist tests/examples/xor
```

新しい手法を対象に加えるときは、その手法で再開後に一致させる状態と数値の許容差、評価の完了条件を実装者と決め、入力例と期待値をケースに追記する。[Trainer の未確定事項](../10_requirements/trainer/06_open_questions.md)・[Evaluator の未確定事項](../10_requirements/evaluator/06_open_questions.md)

正本と派生索引の障害注入にはテスト専用の実行ディレクトリ・コーパスを使う。受付commitの前後とコーパス公開途中のプロセス終了、保存点・使用履歴の不整合、学習開始前のデータ変更、集計ID不足と再送、MLflow旧形式の再出力を検証する。音声の論理バッチ回帰では有効長・誤りマスク・末尾の件数を変え、損失・勾配・パラメータ・AdamW状態とschedulerを比較する。2 GPU のテストは2台を利用できる環境で実行する。
