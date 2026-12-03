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

配布の A0〜A7 は `dataset` の `sha256` を `b0d4e0bc29a3cbe3a951d07bb29a96c9b872a69ed9c647abf273d5c0c1b6f98c` に固定する。子プロセスで生成したマニフェストをこの値と照合してから版を登録する。学習は `trainer` の `train_split: train`、検証は `validation` の `split: test`・`test_material: true`・`limit: null` を使う。分割を変更した条件では、新しいレシピまたはマニフェストを指定する。`test_material` の既定値は未確定を表す `null` である。[A0 の設定](../../../configs/asr_guided_se/v1/ablation/A0.yaml)

別のシフト量を使うときは、新しい設定の `snr_shift_db` と `sha256` を更新する。`python -m methods.asr_guided_se.v1.data --snr-shift-db -10` は確認用の `data/work/asr_guided_se/voicebank_m10db.jsonl` を生成する。`sha256sum` で得た値を設定に指定する。

配布 WAV のペアから版を作る場合は `.env` の `CORPUS_VOICEBANK_DEMAND` を設定し、次のコマンドで索引とマニフェストを作る。実行に使うマニフェストは、ソースに含まれる `recipes/` に置く。

```sh
make setup-data VENV=.venvs/speech-v0 CORPUS=voicebank_demand
python -m methods.asr_guided_se.v1.data
cp data/work/asr_guided_se/voicebank28.jsonl recipes/voicebank28.jsonl
```

`external_corpora` に `corpus_id: voicebank_demand` と `path: data/corpora/voicebank_demand` を指定する。`dataset` の設定は `manifest: recipes/voicebank28.jsonl`、`corpus: data/corpora/voicebank_demand` とし、照合するならそのマニフェストの `sha256` を指定する。配布ペアのマニフェスト作成では、索引行と対応する音声を `open_corpus()` の有効期間内に取得する。どちらの準備コマンドも一時マニフェストのダイジェストを求め、構造検査を通過した内容を所定のパスへ公開する。発話 ID が分割をまたいで重複する場合は準備が失敗し、従来のマニフェストを保持する。[音声コーパスの読取入口](../../90_operations_and_maintenance/02_make_and_scripts.md#音声コーパスの準備)

版を登録すると、生成規則、マニフェストから得た発話ごとの再現条件、照合基準、分割と音源への参照を保存する。コーパスのダイジェストは、参照するファイルの相対パスから個別 SHA-256 への対応を、キー順に整列した UTF-8 JSON オブジェクトとして空白を入れずに直列化した内容の SHA-256 である。各サンプル取得時に音源のバイト列を照合してから復号する。SNR レシピでは 48 kHz、フレーム範囲とチャンネルを検査し、配布ペアでは空でないモノラル音源と変換後の長さの一致を確認する。登録済みの版を使うときは `dataset` の設定に `version_id` と `corpus` を渡し、対応する外部リンクを用意する。[音声強調の Store 結合試験](../../../tests/methods/test_speech_store.py)

SNR シフト・区間・チャンネル・ゲインは版と発話 ID に固定され、`VoiceBankPairs` がペアを復元する。学習では `wave_crop` 部品に `WaveCrop` と窓長、シードを指定する。シード、epoch、発話 ID から開始位置を選び、窓の不足分をゼロで埋める。発話ごとに版と ID を参照し、`usage.conditions` に変換部品名、開始位置、内容長、窓長、元の長さを記録する。再適用では記録した条件を使う。[窓とパディングの CPU 試験](../../../tests/methods/test_wave_crop.py)

### WER の対象と集計

`WordErrorRate` は固定した版の指定分割から、マニフェスト順に対象 ID を確定してから音声を取得する。`limit` を省略するか `null` にすると全件、正の整数を指定するとその件数を上限とする。分割が1発話で `limit: 2` なら対象は1発話となる。実行ログ `evaluation_targets-<evaluation_id>` に版、分割、上限、対象 ID の順序、`target_count` が残る。`wer_processed-<evaluation_id>` の `utterances` は測定を記録した発話数を示す。

各発話の noisy 波形を `SpeechEnhancementModel.enhance()` で処理し、その出力を認識器に渡す。正解テキストは認識結果の採点に使う。推論経路の `inference_mode: enhance` を対象ログ、発話ごとの測定、集計値に記録する。評価の入力から採点した保存点へたどれる。推論経路の異なる評価を比較する際は、固定ソースと測定条件を確認する。

WER は、全対象で得た置換・削除・挿入の合計を、正規化後の参照語数の合計で割る。全対象を処理すれば認識誤りがあっても測定は完了する。正規化後に参照語が0になる発話は ID を示して失敗する。欠損・処理失敗・中断時は完了した発話の測定が残る。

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

複数 GPU を使う場合、Trainer の `settings.device` に同一ホスト内の異なるデバイスを `[cuda:0, cuda:1]` のように指定する。一つのプロセスが論理バッチを順に割り当てる。分割前に発話順・crop を決め、スペクトル損失は各解像度の有効フレームと誤り重みの和、TDT は発話数、GAN は各出力の要素数に従って正規化する。マイクロバッチ単位で転送・割当を行い、各発話を同じ形状で演算する。InstanceNorm 前の bias などで AdamW が丸め誤差を増幅するため、勾配は発話順で主 GPU に加算する。各チャンネルの定数を引いて中心化する InstanceNorm の直前では、一定オフセットの bias に対する損失勾配を数学上のゼロとして扱う。CUDA の決定的実行ではネイティブの causal convolution と selective scan を使い、共有する B・C の勾配をチャンネル別に計算してから順に集約する。softplus とゲートは scan 内で適用する。既存のパラメータと AdamW の状態はそのままロードできる。その後で clip を適用し、論理バッチごとに判別器と生成器をこの順に1回ずつ更新する。ログにはこの論理バッチ全体の各損失を記録する。

## 保存点と音声強調

保存点のバイト列は `torch.save` 形式で、`model` に `generator`、`mrd`、`cqt` の PyTorch `state_dict` を保持したバイト列を、`training` に両 optimizer、両 scheduler と乱数状態を保持したバイト列を格納する。Parakeet は固定リビジョンの外部重みとして読み込む。データ版と学習分割は状態に、エポック、次の発話位置、更新数は保存点の `progress` に記録する。

各エポックの終わりに保存点を作り、`validation` があればその保存点を入力にして WER を測定する。`selection_metric: wer` のときはその実行の保持中の採点済み候補から最小値を選び、`checkpoint_selection` ログに保存点と評価の ID を記録する。途中のエポックで終わるなど該当候補が0件なら、学習は最終状態を保存し、そのログに理由を記録する。後段の評価を予定していた場合はスキップとなる。得点のない保存点も継続に使える。`selection_metric: null` では最終保存点を後段の評価に渡す。

学習後に評価を行う場合は設定の `plan` を `train_then_evaluate` にし、`trainer` の設定に `evaluators: [validation]` など呼ぶ評価部品名を順番に指定する。`plan: train` では `evaluators` を省略する。評価だけを実行するときは `plan: evaluate` と `evaluation_input: {input_kind: checkpoint, input_checkpoint_id: 1}` を指定し、実際の保存点 ID に差し替える。後段と単独の WER 評価は既定で順序整数 0 を使う。一つの実行で複数の WER 評価部品を呼ぶときは、部品ごとに異なる 0 以下の `ordinal` を指定できる。

継続するときは保存点を作った実行の ID を `origin_run_id`、保存点 ID を `link_checkpoint_id` に渡し、`link_kind: continuation` を指定する。同じデータ版と分割でモデル、optimizer、scheduler、乱数、進捗を復元する。論理バッチの発話数に応じて使用位置をその実行の1から記録する。重みから初期化するときは `link_kind: initialization` を指定し、`initial_components: [model]` または空の一覧でモデル状態を読み込む。optimizer、scheduler、乱数、進捗は初期値から始める。[継続・初期化の結合試験](../../../tests/methods/test_speech_store.py)

`model.enhance(waveform, sample_rate)` は、元のサンプリングレートと長さのモノラル波形を返す。内部では 16 kHz への変換とピーク正規化を行い、出力に元のスケールを戻す。無音入力には同じ無音波形を返す。学習用の `model.generator(clean, noisy, lengths)` は、強調波形 `audio` と損失計算に使うスペクトルを返す。
