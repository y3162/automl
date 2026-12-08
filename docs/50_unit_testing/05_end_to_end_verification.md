# y3162/automl の総合調査・改修（2026-12-07）

## 終了判定

**今回の完了条件を満たした。確認したCPUの範囲で、通常の利用・運用に進める。** 最終の標準CPU試験は **1,121件成功、失敗・スキップ0、終了コード0**。3件のGPU専用試験は選択外。公開操作の実プロセス、別の読取り側、独立数値対照で確認した挙動と、最終ソースの対応を照合した。

対象は main の `beb68232b407bee008621c87ce9d8712534ab7d1` からの作業ツリー。共通要件を起点に、受付から実行・計算・公開履歴までを確認した。以下の二表には、期待動作、対象経路、正常系と故障条件、使った証拠とソース、判定を記載している。過去の原票40件は、現行 Store に適用するもの、旧 Experiment 固有のもの、合意が変わったものを区別した。 [主要な公開契約の確認表](../../data/mock/closeout-beb6823/contracts/contracts.md)・[過去指摘と今回の変更の対応表](../../data/mock/closeout-beb6823/history/history-findings.md)

## 利用者から見た変更

| 操作 | 利用方法と結果 |
|---|---|
| 音声の続行 | ASR-guided SEMamba++ の trainer は既定の `resume_optimizer_matching: named_only` で AdamW の名前を照合する。名前のないグループがある旧状態を、保存時と同じ順序で使うと判断した場合に限り `allow_legacy_position` を指定する。名前があるグループの不一致や不正な状態IDは拒否する。使用した照合方法は `training_conditions.optimizer_parameter_matching` から optimizer・グループごとに確認できる。評価とモデル重みの初期化では optimizer を復元しない。 [設定と復元条件](https://github.com/y3162/automl/blob/ccef5d434c493032ffbc249d96b620664b23fce0/docs/80_examples/asr_guided_se/README.md) |
| 起動に失敗した実行の診断 | `automl read --record launch_diagnostic --run-id ID --blob-dir PATH` で発生段階、元の例外と traceback の保存状況を取得する。保存できた traceback は指定のディレクトリにダイジェスト名で取り出せる。同じ run の子の標準出力と標準エラーは別のログである。 [診断の読取り](../30_detailed_design/10_evaluation_history_api.md#起動診断を読む) |
| 監視記録の喪失 | `read --record run_control` で対象の Store、起動、状態と保護を確認する。運用者が旧起動の停止・隔離の根拠を記録し、`recover-run`、`protect-checkpoints`、`release-protection` を選べる。復旧後に続行の占有だけを解除し、削除保護を維持することもできる。操作前後の状態、呼び出し主体と申告した判断は `run_control_history` に残る。 [実行できる CLI 手順](../90_operations_and_maintenance/01_data_and_backup.md#実行記録を失った後の復旧) |
| Store の版 | v2 の通常操作と既存要求の再送を維持する。最初の管理操作の受理と同じトランザクションで schema v3 に移る。旧クライアントは v3 を拒否する。複製先での管理操作には、その場所で取得した対象指定が必要である。 [互換性と表定義](../30_detailed_design/11_store_schema.md) |
| 中断した音声検証の個別評価 | 対象の保存点とデータ版、分割、測定条件を選び、独立の evaluate 実行を開始する。A0〜A7 の選択は従来どおり公式 test の WER を使う。続行した run の選択候補はその run で採点した保存点である。 [実行例と WER の読み方](https://github.com/y3162/automl/blob/ccef5d434c493032ffbc249d96b620664b23fce0/docs/80_examples/asr_guided_se/README.md) |

## 重要な再現と修正の根拠

- **音声保存点**。改修前、同形パラメータの登録順を変えた無名状態の続行は成功した。専用実験の run 21 / 保存点18と、正しい対応を使う対照との差は重みの最大絶対値で約 0.00020033。状態の形状と有限性だけではこの差を検出できない。今回、保存元の ID と名前、PyTorch の型変換前後の moment・step、AdamW 設定と乱数状態を検査するようにした。 最終版の旧保存点4では、無指定の run 10 は更新前に失敗し、使用・新規保存点とも0件。位置順を明示した run 11 は保存点9を作り、次の名前付き続行 run 13 / 保存点10から元の判断へたどれた。制御した連続学習 run 16 / 保存点12と、名前付き再順序化の run 18、明示位置順の run 20、明示した混在状態の run 26は、モデル170テンソルとAdamWの164パラメータ分の履歴が一致した。 [最終結果](../../data/mock/closeout-beb6823/optimizer/final-results.json)・[照合に使ったソース](../../data/mock/closeout-beb6823/optimizer/final-shared-inputs.json)・[改修前の機械可読結果](../../data/mock/closeout-beb6823/optimizer/before-results.json)・[照合方針と数値対照](../../data/mock/closeout-beb6823/optimizer/REPORT.md)
- **writer の起動失敗**。実子の生成直前の例外を注入した改修前 run 1 は、Store に空の子ログだけを残した。改修後の専用 run 1 では、作業領域を取り除いた後の CLI 出力が例外の元の traceback とバイト単位で一致した。traceback の取得失敗と保存失敗は、元の例外と分けて記録する。 [改修前](../../data/mock/closeout-beb6823/diagnostics/before.jsonl)・[最終ソースの読取り](../../data/mock/closeout-beb6823/diagnostics/final-source.jsonl)・[診断ケースの機械可読結果](../../data/mock/closeout-beb6823/diagnostics/diagnostic-results.json)・[取得失敗](../../data/mock/closeout-beb6823/diagnostics/after-capture.jsonl)・[保存失敗](../../data/mock/closeout-beb6823/diagnostics/after-stage.jsonl)
- **実行単位の保護**。writer・子の終了を観測して監視記録を失わせた run 2 は、通常照合では実行中のまま保存点1を保護した。専用コピーでの復旧では、続行占有と削除保護を選択して維持・解除できた。遅延した実行の追記、別利用者による保存点利用、古い要求の再送をそれぞれ独立接続で照合した。 [改修前](../../data/mock/closeout-beb6823/recovery/before.jsonl)・[管理操作の応答と読取り](../../data/mock/closeout-beb6823/recovery/after-integrated.jsonl)・[公開操作の統合確認](../../data/mock/closeout-beb6823/flow/report.md)
- **SQLite と長い読み取り**。他の未完了トランザクションの rollback journal が残ると、実行中の writer が停止確認に失敗し、健全な子まで終了させた。writer からの該当する読み取りを回復可能にした。保存点等のバイト列を読む公開経路は、内容照合中に書き込みを長く待たせていた。取得の確定時に参照とファイルの同一性を確認し、内容照合をトランザクションの外に移した。 [障害再現](../../data/mock/closeout-beb6823/flow/hot-journal-before.jsonl)・[並行読取りの前後比較](../../data/mock/closeout-beb6823/storeaudit/comparison.json)
- **計算と続行**。XOR の飽和領域の勾配、有限な巨大損失の平均、シャッフル状態、検証結果を引き継ぐ際の評価入力の照合、評価中断の扱いを修正した。MNIST 分類・GAN は有限な損失と実際に格納可能なパラメータを照合し、失敗した更新の記録と状態を整合させる。合成入力で保存したパラメータ、採点結果と使用記録を独立の数値計算と比較した。 [手法別の結果と許容差](../../data/mock/closeout-beb6823/methods/methods-report.md)・[MNIST の更新・失敗時の照合](../../data/mock/closeout-beb6823/review-numerics/MNIST_VERIFICATION.md)・[XOR の旧状態と検証結果の照合](../../data/mock/closeout-beb6823/history/integrated-public-summary.json)
- **コーパスと環境**。配置済み音声の内容照合、壊れた準備の再利用、版の再登録を検査した。不整合な WAV ヘッダから実フレーム数を倍に数えた経路、設定の YAML マージと文字列キーの混同、固定ソース内で実際にマップされたネイティブライブラリの観測漏れを修正した。旧 MLflow は `history.sqlite3` の連携として、移設・再送を含めて確認した。 [原因、実測、修正後の結果](../../data/mock/closeout-beb6823/dataenv/report.md)

### 主な変更ファイル

| 利用経路 | 実装の入口 |
|---|---|
| API・CLI、管理操作と版切替 | [public.py](../../src/automl/experiment/public.py)、[cli.py](../../src/automl/cli.py)、[administration.py](../../src/automl/experiment/administration.py)、[追加DDL](../../src/automl/experiment/run_control_schema.sql) |
| 監視と診断の確定 | [writer.py](../../src/automl/experiment/writer.py)、[lifecycle.py](../../src/automl/experiment/lifecycle.py)、[launch_diagnostics.py](../../src/automl/experiment/launch_diagnostics.py) |
| 保持実体と公開読取り | [database.py](../../src/automl/experiment/database.py)、[records.py](../../src/automl/experiment/records.py)、[保存点の削除](../../src/automl/experiment/operations.py) |
| 手法ごとの続行と計算 | [音声TrainerとAdamW](https://github.com/y3162/automl/blob/ccef5d434c493032ffbc249d96b620664b23fce0/src/methods/asr_guided_se/v1/trainer.py)、[XORモデル](../../src/examples/xor/components/model.py)、[XORの続行と検証](../../src/examples/xor/store_components/learning.py)、[MNISTのパラメータ更新](../../src/examples/mnist/model.py) |
| 音声索引、設定と実行環境 | [audio.py](../../src/corpora/audio.py)、[config.py](../../src/automl/experiment/config.py)、[environment.py](../../src/automl/experiment/environment.py) |

## 利用経路をつないだ確認

| 固定後の専用 Store | 最終ソースで確認した操作と結果 |
|---|---|
| `data/mock/store/closeout-beb6823-flow/final` | XOR の訓練 run 1、続行 run 2、連続学習の対照 run 3、初期化 run 4、評価中断 run 5、評価 run 6、再採点 run 7 を実プロセスで実行。明示評価の保存点6・評価8は4件全問正解、再採点は評価9。使用範囲、パラメータ、閉じた標準出力への応答と固定再送を別の読者と比較した。 |
| `data/mock/store/closeout-beb6823-flow/delayed-final` | 復旧した run 2 の遅延 RPC を再開して拒否を観測。続行占有の解除後に run 4 が開始できた。run 3 / 評価2の利用が続く間は保存点1を削除できず、その利用の終了後に正規削除できた。 |
| `data/mock/store/closeout-beb6823-contracts/migration-7776c92c07d8` | 旧版 writer を使う run 2 が稼働中の v3 有効化は拒否。一方、対応版の run 3 は初回管理操作をまたいで使用とログを書き、正常終了した。旧 CLI による保護中の保存点の削除は拒否された。 |
| `data/mock/store/closeout-beb6823-flow/compatibility-final` | 過去の v2 正本のコピーで以前の start を再送し、初回管理操作後も過去の保存点3・使用・評価結果を照合。新しい評価 run 3 / 評価7を完了した。旧 schema v1 は旧読み手で確認し、現行 Store で開いた際の拒否と元のバイト列を確認した。 |

5シナリオの公開操作はいずれも終了コード0。対象入力144パスの実行前後のマニフェストが一致した。運用文書のシェル例は、ID と観測理由を専用コピーの値に置き換えて実行し、実行2に対する復旧・解除・保護の三つの応答と、元の Store の SHA-256 を照合した。 [公開操作結果と比較値](../../data/mock/closeout-beb6823/flow/final-summary.json)・[版をまたぐ実 writer の結果](../../data/mock/closeout-beb6823/contracts/migration-final.jsonl)・[運用手順の実行結果](../../data/mock/closeout-beb6823/root/runbook-final.json)

## 統合後の独立レビュー

実装担当と別の読者が、v3 有効化の前後の障害、古い対象での解除、同じダイジェストの回収・再登録と固定応答、子生成前後の診断、状態・評価の対応、数値の境界を点検した。指摘への対応例を示す。

| 独立に見つけた故障条件 | 最終状態での確認 |
|---|---|
| 診断は取得済みだが子の出力用ファイルが読めない。traceback だけの保存がロールバックする | 子生成前である事実と、書き手が得た元の理由を維持する。保存できた場合のバイト列と、保存できなかった場合の状態を別 CLI で読み分けた。 |
| 管理操作がコミット直前・直後に失敗する。更新した保護に対し古い解除を再送する | ロールバックは v2 と既存履歴を維持し、コミット後に失敗が報告された場合は受理済み結果と再送が一致した。更新前の対象による新しい解除は拒否された。 |
| 削除・再登録の間で固定 read を止め、別 inode に再配置された実体が破損する | 先行する読取りは新実体を照合して `invalid_store` と受理済み JSON を返した。最後の参照の正規削除後は元の JSON を保ち、バイト列は欠席となった。 |
| AdamW が偽値に見える文字列を真と解釈して更新方向を変える。TinyMLP の勾配が中間計算でゼロになる | 型の不正な optimizer 設定を更新前に拒否。出力重み `1e308`、隠れバイアス400の有限な勾配で、保存後の重みは Decimal 対照の `−1.4671498336710749e−39` と一致した。 |
| 訓練に使う別モデルが非有限の損失を返す。評価した祖先の保存状態が削除された後に異なるモデルが同じ成績を名乗る | 失敗したバッチの使用記録を確定せず、それ以前の記録は保持。XOR の新旧保存点で、同じ状態の採点を利用できる正例と異なる状態を使う拒否例を確認した。 |

[統合差分と指摘への対応](../../data/mock/closeout-beb6823/integration-review/review.md)・[復旧・診断・数値の独立レビュー](../../data/mock/closeout-beb6823/review-design/FINAL_REVIEW.md)・[互換性と契約の独立レビュー](../../data/mock/closeout-beb6823/contracts/independent_review.md)・[音声の独立数値参照と最終ソースとの対応](../../data/mock/closeout-beb6823/review-numerics/REVIEW.md)

## CPU 試験とソース

標準コマンドはリポジトリルートからの `make test-cpu`。3環境は examples・MLflow が Python 3.13.9、speech-cpu が 3.12.13。CUDA を不可視、Numba CUDA を無効、数値ライブラリのスレッドを各1とし、pytest-xdist の6 worker で実行した。

基準は開始時の HEAD の専用コピーで取り直した。最初の作業ツリー試行の途中に一時的なソース変更が入ったため中断した。専用コピーの初回起動でも一時ディレクトリの検査により試験開始前に停止した。両試行を除き、正式な基準は examples 912、MLflow 14、speech-cpu 139 の計1,065成功、失敗・スキップ0、GPU 3件選択外、終了コード0。過去の1,065件とは別の実行である。archive、各 worker と子の import 元、実行前後のファイルを照合した。 [途中試行の取扱い](../../data/mock/closeout-beb6823/root/baseline-interruption.md)・[有効な基準ログ](../../data/mock/closeout-beb6823/suite/baseline-pinned/test-cpu.log)・[終了コードと内訳](../../data/mock/closeout-beb6823/suite/baseline-pinned/result.json)・[対象の識別](../../data/mock/closeout-beb6823/suite/baseline-pinned/snapshot-verification.json)

### 最終 CPU 結果

| プロファイル | 今回採取した開始時基準 | 最終統合版の成功 | 収集の差 |
|---|---:|---:|---:|
| 共通基盤・コーパス・examples | 912 | 952 | +40 |
| MLflow | 14 | 14 | 0 |
| 音声 CPU | 139 | 155 | +16 |
| 合計 | 1,065 | 1,121 | +56 |

終了コード0、失敗・スキップ・予期済み失敗0。GPU専用3件は両方のCPUプロファイルで選択外とした。共通側の追加41 ID・削除1 IDの内訳は、環境観測1、読取り競合3、復旧5、writerのSQLite回復1、診断9、音声索引1、MNIST追加7・削除1、XOR追加14。削除されたMNISTの試験は、更新時と保存時の二つに分け、元の必須保存点と未確定の使用記録の検査を保存時ケースで維持した。音声の追加16 IDは名前付きグループの不正10、位置順でも必要な状態の検査1、乱数状態3、更新後の履歴欠落2。 [選択した試験IDの差](../../data/mock/closeout-beb6823/suite/final/collection-delta.json)・[終了コード](../../data/mock/closeout-beb6823/suite/final/test-cpu.exit)・[内訳](../../data/mock/closeout-beb6823/suite/final/result.json)

最終コマンドは `bash data/mock/closeout-beb6823/suite/run-cpu.sh final 6` の中の `make test-cpu`。Linux x86_64、pytest 9.2.0、pytest-xdist 3.8.0、PyTorch 2.6.0+cpu を使用した。実装、試験、設定、レシピ、SQL、試験が参照する文書、実行補助、Python・プラグイン等の識別を含む353エントリを開始・終了時に比較し、全件一致。両マニフェストの SHA-256 は `3599e5c24fa758948f144e5419770fcc779d3db4d41a9f3ebdaeafbdbf6b8ac4`。 [完全な最終試験ログ](../../data/mock/closeout-beb6823/suite/final/test-cpu.log)・[環境と全追加設定](../../data/mock/closeout-beb6823/suite/final/environment.txt)・[開始時マニフェスト](../../data/mock/closeout-beb6823/suite/final/start.sha256)・[終了時マニフェスト](../../data/mock/closeout-beb6823/suite/final/end.sha256)・[試験前後の比較](../../data/mock/closeout-beb6823/suite/final/input-comparison.txt)

## 代表試験の再確認

独立した公開読取りで、各 Store の実行 ID、終端状態、保存点と評価の対応を確認した。音声検証の個別評価、writer の診断、復旧後も保持する保存点を、生ログと再現コードへたどれる。数値の独立照合と障害条件は事例ごとの証拠に記載した。 [Store と公開レコードの索引](../../data/mock/closeout-beb6823/package/probe-index.md)・[機械可読の読取り結果](../../data/mock/closeout-beb6823/package/probe-index.json)

統合差分の査読、既存 Store の互換性、数値対照の独立確認を記録した。各報告で指摘と修正後の証拠を対応させている。 [統合レビュー](../../data/mock/closeout-beb6823/integration-review/review.md)・[契約・移行の独立確認](../../data/mock/closeout-beb6823/contracts/independent_review.md)・[管理操作と数値の独立再現](../../data/mock/closeout-beb6823/review-design/FINAL_REVIEW.md)・[数値の最終独立試験](../../data/mock/closeout-beb6823/review-numerics/REVIEW.md)・[運用手順の最終実行ログ](../../data/mock/closeout-beb6823/root/runbook-final.stdout.jsonl)

## 作業ツリーと過去の証拠

開始時と終了時の HEAD は `main` の `beb68232b407bee008621c87ce9d8712534ab7d1`。開始時の差分はゼロ。変更は未ステージの追跡ファイル55件と未追跡6件で、後者は実装・DDL 3件、回帰試験2件、本報告1件である。Git のインデックスエントリの SHA-256 は前後とも `7fb4c86508cfebb9cb3d6b790651e1e17a320fb22b67ef605f0243bf3be08353`。対象と作業用コピーでステージング、コミットの作成・書換え、リモートへの反映は行っていない。固定した開始時コードは `git archive` で取り出した。 [開始時のGit状態](../../data/mock/closeout-beb6823/root/git-start.txt)・[終了時の全ファイルとハッシュ](../../data/mock/closeout-beb6823/root/git-end.json)

過去の `data/mock/audit-78233d6/` は通常ファイルとシンボリックリンク14,305件について、パス、内容ハッシュまたはリンク先を前後で照合した。マニフェストの SHA-256 はともに `4e876f64e50abf4a1b33f94f0d0637417affa939eefbd159319f9170fa4d13a9`。正本への操作は今回の専用 Store または専用コピーで行った。

## 対象範囲

この調査での数値は CPU・合成入力・固定認識器や模擬レプリカでの結果である。GPU・実 Parakeet・全コーパスの長期学習と性能比較、実電源断・実機間の障害復旧は未実施。プロセス中断と SQLite・ファイルの障害は専用 Store で再現した。監視記録を失った状態で旧プロセスが物理的に終了したか、取得前に失った診断の内容は、Store の履歴からは確定できない。

CPUで確認した範囲に、運用開始を妨げる未解決不具合や仕様判断の保留は残っていない。検証中断後の祖先の自動再評価は将来拡張であり、今回は保存点を指定した個別評価で対応する。
