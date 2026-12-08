# Store と手法の再構築

対象は `y3162/automl` の `main`、`215ff65703a0b400bab84cdff02a8ca26e62e62b`。開始時の HEAD は監査対象と一致し、作業ツリーはクリーンだった。以下の公開経路は `automl` CLI、`automl.experiment.Store`、実行した子の `automl.runtime` である。現行の保存形式は SQLite の `user_version=2` を用いる。旧 `history.sqlite3` の `Experiment` に対する試験は旧経路の回帰として扱う。 [共通要件](../10_requirements/00_project_requirements.md)・[DDL](../30_detailed_design/11_store_schema.md)

## 監査指摘との対応

| 指摘 | 公開操作と保存する事実 |
| --- | --- |
| L-01、S-05、S-L02 | 正規化した Store の場所で作業領域を分け、SQLite の起動 ID を run と結びつける。ロックの解放を根拠に終端するときは Store、run、起動、ロック実体を照合する。終了を確認できない場合は直前の状態・占有・入力保護を保持する。 |
| L-02 | 待機期限内の直近の観測、その時刻、期限到達を返す。未観測なら状態・時刻は null。受領の書き込みが待たされても、選択済みの応答を保存・再送する。 |
| F-S01、A-01 | ソース採取・展開・部品検査を受理トランザクションから出す。受理時に要求、入力、占有を再確認して、検査したソースを使う。公開・耐久化の障害時には受理を別に確認し、同一要求の再試行を既存 run に対応させる。 |
| F-01 | Store が受領を記録した後の CLI 出力障害は、固定した結果と受理状態を伴う。出力先を変えて同じ要求を再送できる。バイト列は再送時の保持参照から取得する。 |
| S-06、S-11、A-S1 | 内部検証の入力登録と削除保護を同時に確定する。初期化は保存点 ID と宛先部品名の組の集合を受け、全入力の受理と保護を一体化する。採用する状態・パラメータの名前は手法で解釈する。続きの占有は単一の保存点に対応する。 |
| A-S3 | 保持参照の解除と回収候補の記録を同時に確定する。再送・後続の削除は永続化した候補から回収を再開し、処理時にも参照を再確認する。 |
| S-01、D-S1、S-L01 | 受理済みの評価入力、予定した部品の順序、個別呼び出しの開始・復帰・例外を別々に読める。終了を観測できなかった呼び出しも識別できる。測定・集計・名前付き出力は登録元の呼び出しを参照する。 |
| S-02、D-S4 | 集計は別の評価の測定を直接参照できる。名前付き出力も元の評価 ID と出力名の組で入力にでき、同じ内容の出力を区別できる。 |
| S-07 | 保存点には、対応する run のプロセス別の使用位置の包含終端を保存する。Trainer が状態と対応させ、読み手は各使用行の分割・条件・用途を調べられる。測定からさらに必要になる情報は各手法が決める。 |
| S-09 | 公開 read に件数・排他的下限・包含上限を持つページを追加した。最初に得た上限を次ページにも適用して取得開始後の追記を切り離せる。要求 ID なしの履歴閲覧は読み取り専用。要求 ID 付きのページはその応答を固定する。 |
| S-03、R-S01、D-S3 | 受理した論理コーパス ID と相対パスを run から取得できる。データ部品は外部ファイルを開くときに当該 run の対応を使う。保持されたサンプルの読み出しは Store のバイト列で完結する。 |
| S-04、A-S2 | 実際に使う共通パッケージと Python 実行ファイル、依存実体の内容識別を run に結びつける。パッケージ名と版も参照できる。環境を準備して維持するのは実行環境側である。 |
| D-01、M-03 | 固定ペアの既定マニフェストをソース取り込み対象の recipes に置く。論理データ・生成条件と読み取り元の場所を分け、同一内容の改名・移動は版を共有する。 |
| V-01、S-10 | 作成元と使用先それぞれの run のソース・設定・環境から、実際に選んだ計算を確認する。形状等を受け入れられる別実装による再評価も有効な操作とした。意図した変更かどうかと結果の比較範囲は呼び出し元が判断する。 |
| V-S1、E-02 | 音声の継続では optimizer 履歴と scheduler の進捗を保存し、復元する学習条件を指定できる。MNIST 分類では状態付き変換の状態と評価時の扱いを明示する。 |
| M-01、M-02 | 音声 Trainer は途中エポックの発話順と位置を組にして保存する。再開時の seed は次のエポックの順序から適用する。更新・scheduler 適用後の状態について、保存と復元で同じ妥当性を要求する。 |
| E-01、E-03 | XOR の継続は更新の進捗、検証の予定と完了実績を使って停止判定を再開する。数値異常を検出した予測は測定・集計に登録しない。 |
| D-02、M-S02、T-01 | 音声では復号、前処理、強調、認識に渡す波形を検査する。短音の補完や無音の扱いは音声手法で定める。有限であるべき比較値は期待・実測の両側を検査する。 |
| S-08、M-S01、D-S2、E-S1 | A0〜A7 の公式 test に基づく選択は配布条件を維持した。その選択に使ったデータと指標を示して解釈する。祖先の保存点を比較に含める場合は呼び出し元が候補を指定して評価する。 |
| 旧 No.37 | VoiceBank の全行保持は任意の性能改善として扱った。想定規模で索引を必要とする性能データは今回の契約に含めていない。 |

設定の F-S02 と F-S03 は、入力ファイルの型解決と、解決後の値の保存を別々に規定した。JSON の指数表記は引用しなければ数値となり、引用した表記は文字列となる。浮動小数には型を保持する一意な十進表現を用いる。 [設定](../30_detailed_design/02_configuration.md)・[正準 JSON](../30_detailed_design/11_store_schema.md)

## 公開操作で確認した境界

| 条件 | 今回の確認 |
| --- | --- |
| 2個の Store と同じ run ID | コピー先とコピー元で run 2 を同時に起動し、片側の終端・削除の後も他方の実子、占有、保護が残り、各 stdout/stderr が自分の Store にだけ入ることを再読した。シンボリックリンク経由の同一要求も確認した。ロック記録を喪失・コピーしたケースでは、両プロセスの終了後も元の証拠が得られるまで保護が続いた。 [Store 分離の試験](../../tests/automl/contract_integration/test_store_isolation.py) |
| 待機期限と受領 | SQLite の読み取りと終端コミットを競合させ、期限後に終端が確定してからも期限内に得た `running` とその UTC 時刻が返り、別 CLI の再送も一致した。観測が一度も成立しない場合と、読み取りの完了が期限に遅れた場合も試した。 [待機の試験](../../tests/automl/contract_integration/test_wait.py) |
| 開始準備・初回公開・出力 | import や実体照合を待たせて別要求の書き込みを通した。同一要求や続きの入力を競合させて受理時の再検査を確認した。初回公開の前後と受領の照合に障害を注入し、再送による二重起動を調べた。CLI のファイル出力失敗後は出力先を変更して同じバイト列を取得し、保持中の破損と正規削除後の再送も区別した。 [開始準備と障害](../../tests/automl/contract_integration/test_start_preparation.py)・[CLI](../../tests/automl/contract_integration/test_cli_output.py) |
| 入力保護・回収 | 内部検証の登録と削除を両順序で実施し、複数保存点のうち一部だけが使用不能なら全体を拒否することを確認した。参照解除の確定後に削除プロセスを止め、新たな保持参照あり・なしの両条件と、物理削除後のディレクトリ同期失敗を試した。 [入力保護](../../tests/automl/contract_integration/test_checkpoint_protection.py)・[回収](../../tests/automl/contract_integration/test_blob_collection.py) |
| 呼び出しとページ | 呼び出し開始記録の直後と測定登録後に実子を強制終了し、未確認の呼び出しと確定済みの出力を再読した。別評価の同じサンプルに対する測定値 1 と 20 を参照して 21 を記録した。追記を挟むページ、同一要求の独立 CLI 再送、書き込み予約中の受領なし閲覧を検証した。 [実施境界](../../tests/automl/contract_integration/test_execution.py)・[評価間の参照](../../tests/automl/contract_integration/test_evaluation_reuse.py)・[ページ](../../tests/automl/contract_integration/test_history_paging.py) |
| データと環境 | 論理 ID の欠落・パス入れ替え、既存版を移設後に実読するケース、元の配置を取り去って保持バイトを読むケースを試した。準備済みの固定ペアは 12,396 行を新既定の `recipes/voicebank28.jsonl` に配置した。ファイルの SHA-256 は `7aabc38d6087c53b1f1ccbd2eae5f8c48651b21c4baf9282c08f7fde61b5735d`。実行環境の試験では共通コード、同版名の依存モジュールと ELF を変更し、実際の計算とハッシュを独立に照合した。 [環境試験](../../tests/automl/contract_integration/test_execution_environment.py)・[音声レシピの試験](https://github.com/y3162/automl/blob/78233d603e6f19e8145b6315120fbe4d93b9d20f/tests/methods/test_voicebank_recipe.py) |
| 状態と計算 | XOR の検証前・途中・完了後からの続行、音声の別 seed でのエポック途中再開、AdamW 履歴を保った学習率変更、MNIST の状態付き変換と単独評価を確かめた。数値異常を入れた音声試験では固定認識器を使用し、先に正常に採点した 3 件または 2 件を保持した。 [XOR](../../tests/examples/xor/test_store_examples.py)・[MNIST](../../tests/examples/mnist/test_mnist_store.py)・[音声](https://github.com/y3162/automl/blob/78233d603e6f19e8145b6315120fbe4d93b9d20f/tests/methods/test_speech_store.py) |

## 保存した実行からの照合

表の run ID・保存点 ID は行ごとにリンクした Store で有効である。

| 条件 | 学習 run／保存点 | 評価 run／評価 ID | 結果 |
| --- | --- | --- | --- |
| 配布 XOR の ProductLogistic | 6／3 | 7／7 | 配布 CSV の test 96 件中 96 件正解。run 8／評価 8 が名前付き予測を再採点して同じ値を得た。保存重みと独立したスカラー更新との最大絶対差は 1.39e-17。 [実行記録](../../data/mock/work/xor-rebuild-cli-8oxUOc/case-ka6cgojb/result.json) |
| 配布 XOR の TinyMLP、2 周に短縮 | 9／4 | 10／10 | 同じ test 96 件中 48 件正解。最大絶対差は 1.67e-16。両モデルとも期待値と実測値の有限性を確かめた。 [別 CLI からの再読](../../data/mock/work/xor-rebuild-cli-8oxUOc/case-ka6cgojb/commands.jsonl) |
| MNIST 分類、合成 IDX | 1／2 | 1／3、2／4、3／5 | 学習後の test、コーパスの移設後の単独評価、名前付き予測の再採点で同じ 64 件と正解数 64 を照合した。 [実行記録](../../data/mock/work/examples-rebuild-MEDENT/deployment-verify.log) |

保存点の使い方を変える試験では、同一の XOR 保存点 1（run 1）に対し、run 2〜4 が同じ test 4 件を評価した。同じ計算では誤り率 0、設定だけを変えた場合と実装だけを変えた場合はともに 1 だった。ソース ZIP、設定、出力、独立計算を照合した。状態形式を読めないモデルを選んだ run 5 は失敗した。 [保存点の再測定試験](../../tests/examples/xor/test_store_examples.py)

### A100 1基と実 Parakeet

公式データを使う試行用 Store は `data/mock/store/speech-rebuild-real-h2eych7y` である。run 1 は −15 dB 条件の実音声で1更新を完了し、保存点 1（step 1、epoch 0、offset 1）を返した。別の CLI から状態を取得し、SHA-256、AdamW の更新回数と有限な moment、途中エポックの順列の先頭と使用実績を照合した。 [保存点の再読結果](../../data/mock/work/speech-rebuild-verification-lfpf0kh8/train-checks.json)

run 2 はこの保存点を用いて公式 test の先頭 3 発話を実 Parakeet で評価した。評価 ID 1、評価呼び出し ID 1。仮説は 3 件とも空で、合計 34 編集／34 参照語、WER 1.0 だった。別の run 3（評価 ID 2）は 16 kHz・160 点の合成トーンと無音を入力とし、2 件とも採点まで完了した。こちらは合計 4 編集／4 参照語だった。D-02 の NaN／Inf 注入は別の試験用認識器で検証した。 [公式 test 3 発話](../../data/mock/work/speech-rebuild-verification-lfpf0kh8/summary.json)・[短音と無音](../../data/mock/work/speech-rebuild-verification-lfpf0kh8/short-summary.json)

## 検証環境と範囲

Linux 上の作業ツリーで、examples、mlflow、speech-cpu の各仮想環境を使い、対象に応じて pytest を分割した。差分統合中に旧フィールド・旧 fixture・短い待機枠を拾った試験は、原因を修正して該当 ID を新プロセスで再実行した。CPU は examples 環境 862 件、mlflow 環境 14 件、speech-cpu 環境 129 件の計 1,005 件が分割実行と再試験で成功した。回帰試験の件数はテスト ID 単位で扱う。公開結合試験や個別再試験は該当するグループに含まれる。

| 範囲 | 実行結果 |
| --- | --- |
| 現行 Store、CLI、共有のデータ・評価記録 | 464 件の収集 ID と成功結果を突合した。その後に増えた、予測バイトの準備と別の書き込み、親ディレクトリの同期障害、元の外部配置を外した同一バイト版再登録の 3 件も成功。最終の公開結合試験 76 件をまとめて再実行し、全件成功した。 [464 件の突合](../../data/mock/work/current-contract-verification-lYgFpXiS/final-summary.txt)・[起動・監視](../../data/mock/work/verification-215ff657-dIcaqG/lifecycle.log)・[評価](../../data/mock/work/verification-215ff657-dIcaqG/evaluation.log)・[保持・回収](../../data/mock/work/verification-215ff657-dIcaqG/storage.log) |
| コーパス、XOR、MNIST | コーパス 34 件、公開 XOR 22 件、公開 MNIST 16 件、旧経路・共有計算 193 件の計 265 件が成功。検証を止めた時点や変換状態の差は合成入力・実プロセスを使って照合した。 [実行記録](../../data/mock/work/examples-rebuild-MEDENT/) |
| 旧共通経路と旧 MLflow | 旧 API・CLI・設定・共有ロジック 130 件、別環境の MLflow 14 件が成功。 [試験記録](../../data/mock/work/rebuild-legacy-3YXuxr/) |
| 音声 CPU | 129 件のうち全体実行で 128 件成功。D-02 の試験が公開一覧の並び順を誤って仮定していたため、サンプル ID ごとの期待値で照合するよう改めた。この 1 件は最終版で再実行して成功した。 [全体実行](../../data/mock/work/speech-rebuild-verification-lfpf0kh8/cpu-all-2.log)・[修正後の再試験](../../data/mock/work/verification-215ff657-dIcaqG/audio-boundary.log)・[129 件の突合](../../data/mock/work/speech-rebuild-verification-lfpf0kh8/cpu-id-coverage.json) |
| GPU | A100 40 GB 1 基で native scan の forward・gradient 比較が成功。実 GPU の学習と評価は前節の条件で行った。 [scan の試験記録](../../data/mock/work/speech-rebuild-verification-lfpf0kh8/gpu-ordered-scan.log) |

配布 YAML 23 個の読み取り型と値、独立した有理数計算による binary64 の 2,893 例の十進表記・ビット往復も照合した。版 1 の監査 Store は、新しい読み取り専用 API が `unsupported_store` を返し、SQLite 本体の SHA-256 は操作前後で一致した。仕様書内の DDL と実装 SQL は同一である。 [設定](../30_detailed_design/02_configuration.md)・[変更した実装・設定・試験のファイルダイジェスト](../../data/mock/work/verification-215ff657-dIcaqG/implementation.sha256)

A0〜A7 の各 YAML で公式 test と WER による選択条件を静的に確認した。今回、公式 test 全 824 発話の WER、音声 100 エポック、TinyMLP の配布条件 100 周、全発話の原音との独立照合は実施していない。複数 GPU の試験 2 件は、空きデバイスを同時に 2 基確保できなかったため未実施。耐久性の確認範囲は同期障害の注入、プロセス停止、再読・再送であり、実電源断後の実機の状態は未確認である。
