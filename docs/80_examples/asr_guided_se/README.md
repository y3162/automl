# ASR-guided SEMamba++ v1

16 kHz の音声を SEMamba++ で強調する。学習設定では固定した `nvidia/parakeet-tdt-0.6b-v2` のエンコーダ特徴、認識誤りによるスペクトル損失の重み付け、強調音声から求める TDT 損失を個別に指定できる。

実装は `methods.asr_guided_se.v1` にある。設定の `components` で名前が `model` の部品を選ぶ。`settings.backbone` の既定値は `semambapp`。手法内の `model.py` がモデルを選択し、`semambapp.py` が生成器・判別器の構築と生成器の `forward` を担当する。新しいモデルを追加するときは、そのモジュールに設定の `Architecture` と構築関数 `build_modules` を定義し、`model.py` の `_BACKBONES` に登録する。`build_modules` が返す辞書のキーがチェックポイント内のモジュール名になる。

`model.settings.architecture.num_tfmamba` は SEMamba++ のボトルネックの個数で、既定値は4。0以上の整数を指定する。0 はボトルネックだけを除いた比較条件で、dense encoder、マスク・位相デコーダーによる強調は行う。

チャンネル数、状態・畳み込みのサイズ、拡張率、MRD の FFT サイズ・hop・窓長、CQT の hop・オクターブ・ビン数は正の整数を指定する。たとえば `3.0`、`3.9`、`true`、`"3"` を渡すと子プロセスでの部品生成が失敗する。MRD の hop と窓長は FFT サイズ以下とし、CQT の3つの系列は同じ件数に揃える。

## 環境と音源の準備

Linux x86_64 の CUDA 12 環境では次を実行する。`uv` が Python 3.12 の仮想環境を作成し、NeMo 3.0.0、PyTorch と torchaudio 2.6.0+cu124 を導入する。Parakeet の重みは初回使用時に Hugging Face の固定リビジョンから取得する。取得済みなら `HF_HUB_OFFLINE=1` で実行できる。[NeMo のリリース](https://pypi.org/project/nemo-toolkit/3.0.0/)

```sh
scripts/setup_speech_v0.sh
source .venvs/speech-v0/bin/activate
```

`.venvs/speech-v0/native-wheels/` に準備済みのホイールがあれば再利用する。初回の既定は Mamba 2.3.1 と causal-conv1d 1.7.0 の公式 CUDA ホイールで、対応する glibc が必要になる。ローカルでビルド済みの Mamba 2.3.2.post1 と causal-conv1d 1.7.0 を使う場合は、その環境の Python を `SPEECH_REFERENCE_PYTHON` に明示してホイールを作成する。

A0〜A7 は VoiceBank の各発話の SNR を 15 dB 下げて使う。発話順、学習・テスト分割、音声と雑音のファイル名・SHA-256・チャンネル・サンプル区間、ゲイン、正解テキストは Git 管理の JSONL に固定してある。シフト量は `dataset` 部品の `snr_shift_db` に指定する。[VoiceBank+DEMAND SNR shift v1 レシピ](../../../recipes/voicebank_demand_snr_shift_v1.jsonl)

`.env` の `CORPUS_VCTK` には VCTK 0.80 の展開先を、`CORPUS_DEMAND48`、`CORPUS_BABBLE`、`CORPUS_SSN` にはそれぞれの雑音コーパスの展開先を設定する。プロジェクトルートで初回に `make setup-data` を実行して `data/corpora/` のリンクを用意する。配布設定の `external_corpora` はその四つのリンクを指定する。

```sh
make setup-data VENV=.venvs/speech-v0
```

学習は固定ソースに含まれるレシピと外部音源を使う。48 kHz で浮動小数点のペアを再構成し、16 kHz に変換してから両方を noisy 音声のピークで正規化する。訓練は28話者の11,572発話、保存点の選択は参照実験と同じ公式テスト824発話のコーパス WER を使う。各エポックの評価は全長824発話（p232・p257）を測定し、評価の集計値に分割、データ版、`test_material: true` を記録する。この A0〜A7 は参照実験の ablation 系列に合わせ、学習・テストともに各発話の元の SNR から 15 dB 下げる（`snr_shift_db=-15`）。参照先には 10 dB 下げる系列（`snr_shift_db=-10`）もある。[参照実験の評価条件](https://github.com/y3162/audio-db/blob/b4f492bd0c17760a87b90d69c4c972ae595892da/docs/experiments/EVALUATION.md#asr-guided-semamba-v1-の-voicebank-実験)

A0〜A7 の最良点の WER は、公式テスト824発話で保存点を選んだ後の値として報告する。保存点の選択と独立した性能を測る場合は、その目的に合わせて選択と評価の手順を設計する。この配布 Trainer の候補は実行内で測定した保存点である。続き元を含める比較は、呼び出し元が対象になる保存点と測定条件をそろえて行う。

配布の A0〜A7 は `dataset` の `sha256` を `b0d4e0bc29a3cbe3a951d07bb29a96c9b872a69ed9c647abf273d5c0c1b6f98c` に固定する。子プロセスは固定ソースのレシピを読み、シフト適用後の JSONL バイト列をこの値と照合する。学習は `trainer` の `train_split: train`、検証は `validation` の `split: test`・`test_material: true`・`limit: null` を使う。分割を変更した条件では、新しいレシピまたはマニフェストを指定する。`test_material` の既定値は未確定を表す `null` である。[A0 の設定](../../../configs/asr_guided_se/v1/ablation/A0.yaml)

別のシフト量を使うときは、新しい設定の `snr_shift_db` と `sha256` を更新する。`python -m methods.asr_guided_se.v1.data --snr-shift-db -10` は確認用の `data/work/asr_guided_se/voicebank_m10db.jsonl` を生成する。`sha256sum` で得た値を設定に指定する。

配布 WAV のペアから版を作る場合は `.env` の `CORPUS_VOICEBANK_DEMAND` を設定し、次のコマンドで索引と `recipes/voicebank28.jsonl` を作る。`recipes/voicebank28.jsonl` は各環境で生成し、実行開始時にソースアーカイブへ取り込む。

```sh
make setup-data VENV=.venvs/speech-v0 CORPUS=voicebank_demand
python -m methods.asr_guided_se.v1.data
```

`external_corpora` に `corpus_id: voicebank_demand` と `path: data/corpora/voicebank_demand` を指定する。`dataset` の `manifest` を省略すると `recipes/voicebank28.jsonl` を読む。別の固定マニフェストは `recipes/` 配下に置いて `manifest` に相対パスを指定する。バイト列を照合する場合は `sha256` も指定する。配布ペアのマニフェスト作成では、索引行と対応する音声を `open_corpus()` の有効期間内に取得する。準備コマンドは構造検査を通過した候補を所定のパスへ公開する。発話 ID が分割をまたいで重複する場合は準備が失敗し、従来のマニフェストを保持する。[音声コーパスの読取入口](../../90_operations_and_maintenance/02_make_and_scripts.md#音声コーパスの準備)

版の定義は、生成規則、順序付きの発話と再現条件、照合基準、分割、論理コーパスと音源への参照から作る。版 ID は `version_id` を加える前の登録定義を正準 JSON にした UTF-8 バイト列の SHA-256 である。定義が同じマニフェストや SNR レシピを移設しても同じ版を利用できる。実際に読んだ相対パス、照合したマニフェストの SHA-256、対応する版 ID は実行ログ `dataset-input-<部品名>` に残る。SNR レシピの場合、ログの SHA-256 はシフト適用後の JSONL に対応する。[正準 JSON](../../30_detailed_design/11_store_schema.md)・[配置と版の試験](../../../tests/methods/test_voicebank_recipe.py)

コーパスのダイジェストは、参照するファイルの相対パスから個別 SHA-256 への対応を、キー順に整列した UTF-8 JSON オブジェクトとして空白を入れずに直列化した内容の SHA-256 である。各サンプル取得時に音源のバイト列を照合してから復号する。SNR レシピでは 48 kHz、フレーム範囲とチャンネルを検査し、配布ペアでは空でないモノラル音源と変換後の長さの一致を確認する。登録済みの版を使うときは `dataset` の設定に `version_id` を渡し、必要な外部コーパスを今回の `external_corpora` に指定する。[音声強調の Store 結合試験](../../../tests/methods/test_speech_store.py)

登録済みの版を開くときは、保存したペアを検査して版の定義を再計算する。発話の ID、分割、外部入力への参照とダイジェスト、照合基準、版 ID を保存記録と照合し、不一致があれば発話を使う前に実行を失敗とする。[版の再利用と不一致の試験](../../../tests/methods/test_voicebank_recipe.py)

SNR シフト・区間・チャンネル・ゲインは版と発話 ID に固定され、`VoiceBankPairs` がペアを復元する。学習では `wave_crop` 部品に `WaveCrop` と窓長、シードを指定する。シード、epoch、発話 ID から開始位置を選び、窓の不足分をゼロで埋める。発話ごとに版と ID を参照し、`usage.conditions` に変換部品名、開始位置、内容長、窓長、元の長さを記録する。再適用では記録した条件を使う。[窓とパディングの CPU 試験](../../../tests/methods/test_wave_crop.py)

### WER の対象と集計

`WordErrorRate` は固定した版の指定分割から、マニフェスト順に対象 ID を確定してから音声を取得する。`limit` を省略するか `null` にすると全件、正の整数を指定するとその件数を上限とする。分割が1発話で `limit: 2` なら対象は1発話となる。実行ログ `evaluation_targets-<evaluation_id>` に版、分割、上限、対象 ID の順序、`target_count` が残る。`wer_processed-<evaluation_id>` の `utterances` は測定を記録した発話数を示す。

各発話の noisy 波形を `SpeechEnhancementModel.enhance()` で処理し、その出力を認識器に渡す。正解テキストは認識結果の採点に使う。推論経路の `inference_mode: enhance` を対象ログ、発話ごとの測定、集計値に記録する。評価の入力から採点した保存点へたどれる。推論経路の異なる評価を比較する際は、固定ソースと測定条件を確認する。

WER は、全対象で得た置換・削除・挿入の合計を、正規化後の参照語数の合計で割る。全対象を処理すれば認識誤りがあっても測定は完了する。正規化後に参照語が0になる発話は ID を示して失敗する。欠損・処理失敗・中断時は完了した発話の測定が残る。

復号した波形、SNR 混合、リサンプリング、ピーク正規化、強調の結果には有限値を要求する。WER は認識器に渡す直前に強調波形の有限性、モノラル形状、元と同じサンプル数を検査する。異常を検出した発話の ID と理由を付けて評価を失敗にし、先に完了した測定を保持する。WER 集計は対象が1件以上あり、全件を処理できた場合に登録する。対象が空のときは対象と処理数のログを残して、その評価の呼び出しを失敗として記録する。無音は有効な入力で、認識器が返した文字列を他の発話と同じ式で採点する。 [公開 Store の境界試験](../../../tests/methods/test_speech_store.py)

## 学習

次の例は単一 GPU で3機能を有効にし、3秒の音声窓で判別器と生成器を1回ずつ更新して保存する。`CUDA_VISIBLE_DEVICES` で使用する GPU を指定できる。

```sh
automl start --request-id speech-a7-smoke-start --config configs/asr_guided_se/v1/train.yaml
automl wait --request-id speech-a7-smoke-wait --run-id 1
```

待機時の `--run-id` には開始が返した整数を指定する。設定を変えた試行には新しい要求 ID を使う。

100エポックの条件は `configs/asr_guided_se/v1/ablation/A0.yaml` から `A7.yaml` で選ぶ。論理バッチは8発話で、A1、A3、A5 は4発話ずつ勾配を蓄積する。末尾の不完全バッチも重複なしで処理する。

| 条件 | エンコーダ特徴 | TDT 損失 | 認識誤りの重み付け |
| --- | --- | --- | --- |
| A0 | 無効 | 無効 | 無効 |
| A1 | 有効 | 無効 | 無効 |
| A2 | 無効 | 有効 | 無効 |
| A3 | 無効 | 無効 | 有効 |
| A4 | 有効 | 有効 | 無効 |
| A5 | 有効 | 無効 | 有効 |
| A6 | 無効 | 有効 | 有効 |
| A7 | 有効 | 有効 | 有効 |

特徴融合は noisy 音声の第15層（0始まり）を128次元に射影し、STFT のフレーム中心に最も近い ASR フレームを dense encoder の直後で結合する。誤り重み付けを使う条件でのみ、clean 全発話と強調した窓を認識し、トークンの対応から誤りマスクを作る。TDT のみの条件では clean 教師を作り、強調音声を微分可能な TDT 入力へ渡す。両方を使う条件の clean 認識は共有する。NeMo の TDT 学習には CUDA が必要で、CPU 設定では学習段階が失敗する。TDT の教師は中心時刻が窓に入る clean 側のトークンで、勾配は固定した Parakeet を通って生成器に達する。

判別器は MRD と CQT で1個の AdamW を共有し、生成器は別の AdamW を使う。両方とも学習率は 0.0002、betas は (0.8, 0.99)、weight decay は 0.01。エポック終了時に学習率を 0.99 倍する。全条件が有効フレーム上で損失を集計する。参照実装の `all_off` の全フレーム平均は、A0 の `valid_frame_aggregation` を `false` にして選択できる。

有効フレームは、内容長が正の発話で中心が内容長以下のものとする。誤りマスクが重みを変えるのは中心が内容内にある場合で、中心と内容長が等しいフレームは重み1で数える。CPU の回帰試験では、長短と空の領域を含む固定入力から解像度ごとの分子と分母を独立に計算して完全一致を確認する。倍精度の縮約と勾配にそれぞれ絶対許容差 `1e-12`、`1e-15` を適用する。固定波形の最初の GAN 更新で観測する magnitude loss の許容差は `max(2e-6, 2e-5 * abs(reference))` とする。[有効フレームの試験](../../../tests/methods/test_loss_reference.py)・[論理バッチの試験](../../../tests/methods/test_logical_batch.py)

分子と分母は、同じ倍率で重みを調整してから計算する。誤り重みや調整に使う倍率が FP32 の正規数の範囲を外れる場合は、倍精度で論理バッチ全体に対する重みの比を求めてから損失を掛ける。一部または全部の発話に誤りが無い場合も、各解像度で有効なフレームの基礎重みを含める。CPU 回帰試験では極端な有限値の重みを使い、一括と分割の損失・勾配を独立した十進演算と、絶対許容差 `2e-6`、相対許容差 `2e-5` で照合する。 [有効フレームの試験](../../../tests/methods/test_loss_reference.py)

複数 GPU を使う場合、Trainer の `settings.device` に同一ホスト内の異なるデバイスを `[cuda:0, cuda:1]` のように指定する。一つのプロセスが論理バッチを順に割り当てる。分割前に発話順・crop を決め、スペクトル損失は各解像度の有効フレームと誤り重みの和、TDT は発話数、GAN は各出力の要素数に従って正規化する。マイクロバッチ単位で転送・割当を行い、各発話を同じ形状で演算する。InstanceNorm 前の bias などで AdamW が丸め誤差を増幅するため、勾配は発話順で主 GPU に加算する。各チャンネルの定数を引いて中心化する InstanceNorm の直前では、一定オフセットの bias に対する損失勾配を数学上のゼロとして扱う。CUDA の決定的実行ではネイティブの causal convolution と selective scan を使い、共有する B・C の勾配をチャンネル別に計算してから順に集約する。softplus とゲートは scan 内で適用する。既存のパラメータと AdamW の状態はそのままロードできる。その後で clip を適用し、論理バッチごとに判別器と生成器をこの順に1回ずつ更新する。ログにはこの論理バッチ全体の各損失を記録する。

## 保存点と音声強調

保存点のバイト列は `torch.save` 形式で、`model` に `generator`、`mrd`、`cqt` の PyTorch `state_dict` を、`training` に両 optimizer、両 scheduler、乱数状態を格納する。データ版と学習分割は状態に、エポック、次の発話位置、更新数は `progress` に記録する。エポック途中では使用中の発話 ID の順列を `training.epoch_order` に保持する。エポック境界の `epoch_order` は `null` とする。状態付き `wave_crop` を使う場合は、部品が `export_state` で返した値を `training.transform_states` に保存し、続行時に `import_state` で復元する。部品は保存形式に収まる状態を出力し、対応する状態を読み込める必要がある。Parakeet は固定リビジョンの外部重みとして読み込む。

optimizer 更新後にモデルと AdamW の状態を確認し、エポック末尾の scheduler 適用後に学習率を確認する。保存と復元の両方でモデルと学習状態の有限性、AdamW moment の形状、二次モーメントの非負性、更新回数が非負整数であること、optimizer と scheduler の学習率の整合を調べる。復元では、型変換前の moment と更新回数、AdamW の係数の有効範囲、NumPy の MT19937 状態も確認する。新しい保存点は AdamW の状態番号に対応するパラメータ名を持つ。異常が生じた学習は失敗とし、確定済みの有効な保存点は保持する。

各エポックの終わりに保存点を作り、`validation` があればその保存点を入力にして WER を測定する。`selection_metric: wer` のときはその実行の保持中の採点済み候補から最小値を選び、`checkpoint_selection` ログに保存点と評価の ID を記録する。途中のエポックで終わるなど該当候補が0件なら、学習は最終状態を保存し、そのログに理由を記録する。後段の評価を予定していた場合はスキップとなる。得点のない保存点も継続に使える。`selection_metric: null` では最終保存点を後段の評価に渡す。

学習後に評価を行う場合は設定の `plan` を `train_then_evaluate` にし、`trainer` の設定に `evaluators: [validation]` など呼ぶ評価部品名を順番に指定する。`plan: train` では `evaluators` を省略する。評価だけを実行するときは `plan: evaluate` と `evaluation_input: {input_kind: checkpoint, input_checkpoint_id: 1}` を指定し、実際の保存点 ID に差し替える。後段と単独の WER 評価は既定で順序整数 0 を使う。一つの実行で複数の WER 評価部品を呼ぶときは、独立した評価ごとに異なる `ordinal` を指定する。内部検証の順序整数は、後段の評価部品が持つ順序整数を避けて割り当てる。エポック末尾の保存点は検証開始前に確定する。検証の完了は呼び出しと集計の履歴で確認できる。 [中断後の個別評価](#中断した検証を個別評価する)

継続するときは保存点を作った実行の ID を `origin_run_id`、保存点 ID を `link_checkpoint_id` に渡し、`link_kind: continuation` を指定する。同じデータ版と分割でモデル、optimizer、scheduler、乱数、進捗を復元する。エポック途中から続けるときは、保存した順列の次の発話位置から消費する。Trainer の `seed` を変更したときは、次に開始するエポックの順序から反映する。crop は `wave_crop` の設定、発話 ID、エポックに従う。使用位置は続行した実行の1から記録する。

Trainer の `settings.resume_lr` で続行時の学習率を選ぶ。`restore`（既定）では保存した AdamW の現在学習率と scheduler の減衰係数 `gamma` を復元する。`override` では AdamW の moment と更新回数、scheduler のエポック進捗を復元し、続行の最初の更新から設定の `learning_rate` と `gamma` を両 optimizer に適用する。エポックの終了時に、その時点の学習率へ選んだ `gamma` を乗じる。復元直後の値と選択を `training_conditions` に、各更新に使う値を `training_progress-<step>` の `optimizer_settings` に記録する。

Trainer の `settings.resume_optimizer_matching` の既定値は `named_only`。一つでも名前の記録が無い optimizer グループがあれば、続行は学習更新前に失敗する。旧形式の保存元と現在の実装が同じ登録順だと判断して位置順の復元を使う場合は、Trainer に次の設定を指定する。

```yaml
settings:
  resume_optimizer_matching: allow_legacy_position
```

この指定は、名前の記録が無いグループについて呼び出し元がその順序を仮定するものである。名前の記録を持つグループでは常に名前で照合する。同名の重複、現行の名前との不一致、状態 ID の重複や未定義の参照、不正な moment や scheduler はどちらの設定でも拒否する。更新済みの保存点には両 optimizer の履歴が必要で、勾配が一度も付かなかった個別パラメータの状態は省略できる。単独評価と重みの初期化はモデル状態を使い、名前の記録が無い保存点も利用できる。

明示した方針は `read(record="run", run_id=...)` の Trainer 設定に残る。続行時の `training_conditions` ログに `resume_optimizer_matching` と、実際の `optimizer_parameter_matching` を記録する。後者は `optim_g` と `optim_d` ごとにグループ順の `name` または `position` を持つ。位置順で続行した後の保存点にも名前が付く。その続行で採用した仮定は、保存点の作成元 run と続行リンクの `origin_run_id`、`link_checkpoint_id` をたどり、元の続行のログで参照できる。拒否時の理由は実行の学習段階に記録する。 [記録の読取り](../../30_detailed_design/10_evaluation_history_api.md)

重みから学習を初期化するときは `link_kind: initialization` と、保存点 ID と `component_name: model` を持つ `initialization_inputs` 一件を指定する。例えば保存点 12 は `initialization_inputs: [{checkpoint_id: 12, component_name: model}]` で指定できる。optimizer、scheduler、乱数、進捗は初期値から始める。 [継続・初期化の結合試験](../../../tests/methods/test_speech_store.py)

`model.enhance(waveform, sample_rate)` は空でない有限の浮動小数点モノラル波形と正の整数のサンプリングレートを受け取り、元のサンプリングレート、長さ、浮動小数点型の波形を返す。内部では 16 kHz への変換とピーク正規化を行い、出力に元のスケールを戻す。無音入力には同じ無音波形を返す。

16 kHz に変換した強調入力が反射パディング付き STFT に必要な長さ（SEMamba++ では201点）より短ければ、末尾をゼロで埋める。逆 STFT の後に追加部分を切り、元のサンプリングレートと長さへ戻す。Parakeet へは実際のサンプル数を渡す。Parakeet の前処理内では、STFT の反射パディングと2フレーム以上の特徴量の正規化に必要な長さ（このチェックポイントでは257点）まで短い入力をゼロで埋める。

学習では、元音声が `WaveCrop` の窓より短い場合にゼロパディングを行い、元の内容長を保持する。窓長には選んだ生成器と判別器の計算が成立する設定を使う。学習用の `model.generator(clean, noisy, lengths)` は、強調波形 `audio` と損失計算に使うスペクトルを返す。

### 中断した検証を個別評価する

中断した実行の `evaluations` と `evaluation_calls` を読み、検証が使用した `input_checkpoint_id` と呼び出した評価部品名を確認する。`checkpoint` でその保存点の `state_digest` が残っていることを確認する。`evaluation_targets-<evaluation_id>` のログがあれば、記録した版・分割・対象順・上限を参照できる。呼び出しの開始や一部の測定だけで、WER が確定したとは判断できない。

同じ条件で測定するときは学習設定を別ファイルへコピーし、`plan: evaluate` にする。再構成に必要な `external_corpora`、`dataset`、`model` と、検証に使った `WordErrorRate` の部品・設定を残し、Trainer と学習用の窓切り出し部品を外す。登録済みの版を明示する場合は `dataset.settings.version_id` を指定し、生成用の `manifest`、`recipe`、`snr_shift_db`、`sha256` を設定から外す。評価入力に、確認した保存点の整数 ID を渡す。

```yaml
plan: evaluate
evaluation_input:
  input_kind: checkpoint
  input_checkpoint_id: 12
```

```sh
automl --store "$STORE" start --request-id speech-reevaluate-12 --config "$EVAL_CONFIG"
# RUN に start が返した run_id を指定する
automl --store "$STORE" wait --request-id speech-reevaluate-12-wait --run-id "$RUN"
automl --store "$STORE" read --record evaluation_calls --run-id "$RUN"
automl --store "$STORE" read --record evaluations --run-id "$RUN"
# EVAL に evaluations が返した evaluation_id を指定する
automl --store "$STORE" read --record evaluation --evaluation-id "$EVAL"
```

`input_checkpoint_id`、測定の版・発話、集計の `split`・`test_material`・`limit` を照合する。WER は全対象の測定と `complete: true` を持つ集計から読む。中断・失敗時の測定は元の評価に留まり、再測定は新しい評価に記録される。続きの実行を開始した際の選択候補は、その実行で採点した保存点である。異なる設定や互換実装での評価は、新しい実行の設定と固定ソースを参照して比較する。[評価結果の公開記録](../../30_detailed_design/10_evaluation_history_api.md#評価結果をたどる)
