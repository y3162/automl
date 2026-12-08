# TF-Locoformer の DNS 学習環境と公式実装の比較

2026年12月9日。**許容範囲外の差分がある。** 全学習に関係する主な差は、30秒の混合音声を作る前段で、元の音声・雑音を次のケースにどう割り当てるかである。固定された入力を受け取ってからのチャンク化、サンプルの重み、損失の数式、通常の有限値での最適化・停止規則については、公式公開レシピと対応を確認した。再開後のモデル選択にも、継続元の候補が抜ける差がある。公開重みの検証集合の選び方と学習全体の数値的な再現性は未確認である。

## 比較した版と起動経路

| 対象 | 今回採用した根拠 |
|---|---|
| automl | `main`、`7c34cc01f73ed34dc61d7d02d9c55505c55d1c8c`。開始時は追跡ファイルの編集・未追跡ファイルともになし。リポジトリ直下を起点に `automl start --config configs/grad_match/tf_locoformer/v1/train.yaml`、最後に README の export を使う場合を調査した。[開始設定](../../configs/grad_match/tf_locoformer/v1/train.yaml)・[運用手順](../../src/methods/grad_match/tf_locoformer/v1/README.md) |
| 移植元 | `audio-db` の `8ed1ba3c027fa2d52b5e334e57f1d0dbd0da2dfe`、`tf_locoformer.dns.accept_recipe.research_valid_fixed@1`。この版は移植内容を調べる資料で、学習仕様を判断する一次資料は下記の配布コード・設定とした。 |
| 公式 | MERL TF-Locoformer v1.1.0 `7a615460d347ff7334a13dbb831d16280da72cdc` の `egs2/dns_ins20/enh1`。DNS-Interspeech2020 の単一話者・単一マイク、16 kHz の雑音除去、dry clean を教師とする Medium モデル。公開物は `valid.loss.ave_5best.pth`、SHA-256 `6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666`。[リリース](https://github.com/merlresearch/tf-locoformer/releases/tag/v1.1.0)・[公開実効設定](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/config.yaml) |
| 学習フレームワーク | ESPnet 202402、`90eed8e53498e7af682bc6ff39d9067ae440d6a4` に MERL の separator と task 登録を適用。公開 RESULTS の採点時の記録は Python 3.10.14、Torch 2.1.0。README の導入例は Python 3.10.8、CUDA 11.8、rotary-embedding-torch 0.6.1。隣接リポジトリの ESPnet 作業ツリー HEAD `0d136c545` とは別版。今回のソース照合は指定コミットで行った。[実行記録](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/RESULTS.md)・[導入と起動例](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/README.md#L93-L115)・[パッチ適用](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/copy_files_to_espnet.sh) |
| データ生成 | ESPnet DNS `local/data.sh` の指定は Microsoft DNS-Challenge の `interspeech2020/master` ブランチ。照合した版は `70f19285c36cca4df2338f9248775ddc50980c6b`。MERL README の上書き（3,000 h、SNR下限 −5、上限 15）を反映した multiprocessing 版で比較した。著者の生成環境を特定するロックファイルは得られていない。[ESPnet DNS 準備](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/egs2/dns_ins20/enh1/local/dns_create_mixture.sh)・[Microsoft 生成器](https://github.com/microsoft/DNS-Challenge/blob/70f19285c36cca4df2338f9248775ddc50980c6b/noisyspeech_synthesizer_multiprocessing.py) |
| 今回のデータと環境 | 配布 manifest SHA-256 `8b9c8c1e77594c61efac02b4bd079ace2b585840baab94cc2bb4edda0c8934b9`。設定はこのハッシュを固定する。学習用環境は Python 3.12.13、Torch 2.6.0+cu124、NumPy 2.1.3、SoundFile 0.14.0、soxr 1.1.0、fast-bss-eval 0.1.4。CPU専用環境を使った個別試験もある。[マニフェスト](../../recipes/dns2020_tf_locoformer/manifest.json)・[依存指定](../../pyproject.toml) |

ESPnet の素の DNS `run.sh` は BLSTM、2 GPU、`cv_synthetic`、noise_ref あり、推論は単独の best を指定する。MERL の学習例では stage 6 で TF-Locoformer の tuning YAML と GPU 4 枚を渡し、stage 7 で loss の5点平均を指定する。保存済み config は `dist_world_size=4`、各プロセスの `ngpu=1`、入力は mix/ref1 のみ、valid は `cv_synthetic_small`。その設定と指定コミットの実行コードを優先した。著者が実行したシェルコマンド全体は公開資料から復元できない。[下地の run.sh](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/egs2/dns_ins20/enh1/run.sh)・[MERL の起動例](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/README.md#example-of-training-and-inference)

### 論文と公開レシピで結論が変わる点

| 観点 | 論文 | 公開実装・設定 | automl |
|---|---|---|---|
| 検証用データ | 300 h | README は縮小を推奨。配布 config は `cv_synthetic_small`、件数・作り方不明 | 候補36,000件から独自の固定1,024件、8時間32分 |
| DNS の更新数/epoch | §3.1 脚注2に21,000 | 配布 config と全件30秒の入力で14,000 | 14,000。論文の記載比で各 epoch 7,000更新少ない |
| Macaron の FFN 残差係数 | 1/2 | MERL ソースに論文の実験では1/2を掛けたとの注記。配布コードは係数1で、配布重みとの互換性のため維持 | 係数1。これを1/2に変えると配布モデルの順伝播が変わる |

論文は warmup を0から、減衰を3 epoch 改善なしで説明する。公開コードの初回の更新と実際の減衰判定は第1節のとおりである。RMSGroupNorm も論文 §2.3 では二つの affine ベクトルに言及するが、公開 DNS モデルは既定の `bias=False` で gamma のみを持ち、配布重みに beta はない。automl はこのモデルに対応する。論文の実験時に使ったパラメータの実体は未確認である。[公式の正規化実装](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/espnet2/enh/separator/tflocoformer_separator.py#L535-L584)

発行物自体に上記の差があるため、公開重みの実験と論文実験の完全な同一性も確定しない。論文と公開設定が異なる点を automl 固有の誤りとして数えなかった。配布 RESULTS の no-reverb の STOI 98.79、SI-SNR 23.23 dB はテスト時のスコアで、epoch 検証値や許容誤差を与えるものではない。[論文 §2–3](https://www.merl.com/publications/docs/TR2024-126.pdf)・[著者による残差係数の注記](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/espnet2/enh/separator/tflocoformer_separator.py#L370-L388)

## 1. 同等と確認できた事項

| 段階 | 実効条件と照合結果 |
|---|---|
| 素材とデータ版 | DNS の clean 65,348、noise 65,302。親スナップショットの全パス・ダイジェストが Microsoft Git LFS と一致。全素材は mono、clean は16 kHz、noise の188件だけが非16 kHz。非16 kHz 188件とほかの32件では WAV 実体も照合。固定レシピに登場する音源は102,965件。元の生成母集団と、採用したケースが実際に参照する素材一覧は件数が異なる。録音済み no-reverb test 150組は train/valid に混入していない。[全件の照合記録](../../data/mock/work/tf-locoformer-corpus-audit-mqdJdUbt/corpus.log) |
| 基本的な合成条件 | 16 kHz・480,000サンプル・30秒、つなぎの無音最大0.2秒。残りより長い素材は切り出し、最終開始位置を含まない整数一様抽選。クロップ後の振幅絶対値が0.99を超える素材を棄却。clean activity は厳密に0.6超、noise は活動率による選別なし。各生成試行で SNR は整数一様 −5…14 dB、混合の目標レベルは整数一様 −35…−16 dBFS。受理後の分布と実際の音量には棄却とゲイン調整も効く。clean/noise 個別のピーク・RMS正規化、SNR設定、混合後の全体ゲイン・クリップ抑制、合成後3信号の受理判定、dry clean 教師、PCM16化が対応する。実際の処理は区間・レベルとリサンプラをそろえた47例で照合した。素材を選ぶ規則、再試行範囲は第3節で扱う。[Microsoft mixer](https://github.com/microsoft/DNS-Challenge/blob/70f19285c36cca4df2338f9248775ddc50980c6b/audiolib.py#L111-L153)・[今回の mixer](../../src/methods/grad_match/tf_locoformer/v1/data.py#L26-L76)・[波形比較](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/wave_soxr.json) |
| 学習・検証候補の分割 | 生成した360,000件の発話IDを辞書順に並べ、先頭324,000件を train、末尾36,000件を valid 候補とする。読者番号と fileid から作る発話IDの並びを使用。現物に重複ケースなし。入力候補 `accepted.jsonl`（SHA-256 `9911e7f8ac488e8d9858e9e98218cd780886a0a793f7d431b71721b49dbcb4c2`）から preparer を再実行し、収録23ファイルをバイト単位で再現した。この一致が保証する起点は受理済み候補である。[公式分割](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/egs2/dns_ins20/enh1/local/dns_data_prep.sh#L57-L92)・[今回の分割](../../src/methods/grad_match/tf_locoformer/v1/prepare_recipes.py#L17-L49) |
| 学習データの取り出し | 公式は Raw 音声、chunk iterator。shape ファイルから発話を1件ずつ並べて4 rank に配り、各 rank が1 epoch に1,000発話。1発話につき4秒・2秒シフトで14チャンク（先頭0、最後416,000…480,000）。端数なし。論理 rank あたりの cache は256。現物のキーと長さを公式 iterator に渡し、epoch 1/81/82/150 の ID・位置・順番と各更新の構成が一致した。81 epoch で324,000発話を一巡する。公式では `batch_type: folded` と `fold_length` はこの iterator のバッチを決めない。RIR追加、追加雑音、volume augmentation、前処理段階の発話 crop は無効。[ESPnet の iterator 選択と分配](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/tasks/abs_task.py#L1818-L1891)・[照合ログ](../../data/mock/work/tf-locoformer-loader-audit-xOpUuk/verify_loader.log) |
| 学習量・重み付け | 4,000発話、延べ56,000チャンク、14,000更新/epoch。各 epoch で選ぶ4,000件の30秒合成発話の長さは計33時間20分、重なり込みのモデル入力は62時間13分20秒。最大150 epoch で210万更新、early stop が掛かれば少なくなる。固定長・全rank同数なので、端数、可変長padding、マスクによる寄与の差はない。1更新は4つのチャンクに各1/4。公式は4 GPU × 1、今回の既定は1 GPU 上で1件ずつ4回勾配を足してから1回だけ clip・更新。2/4 GPU 指定時も同じ4件を使う。[今回の計画](../../src/methods/grad_match/tf_locoformer/v1/data.py#L182-L230)・[更新](../../src/methods/grad_match/tf_locoformer/v1/train.py#L354-L378) |
| モデルと信号処理 | 6層、埋込128、4 head、4 group の RMSGroupNorm、RoPE、周波数→時間順、二つの SwiGLU Conv1d FFN（幅384、kernel=4、stride=1）、dropout 0。seed 0 の Xavier uniform と bias/正規化初期値が一致。混合の発話単位標本標準偏差で割り、周期 Hann・FFT/窓長256・hop128・中央反射padding、片側複素スペクトルを直接推定。iSTFT で元の長さに戻して同じ標準偏差を掛ける。4秒入力は501フレーム×129周波数。CPU の実チャンク8件で STFT/iSTFT・境界勾配が一致。mask module はこの separator で生成されない。[モデル](../../src/methods/grad_match/tf_locoformer/v1/model.py)・[MERL separator](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/espnet2/enh/separator/tflocoformer_separator.py)・[frontend の実測](../../data/mock/work/tf-locoformer-model-audit-CpS5ibo5/frontend.log) |
| 目的関数 | 推定波形を e、教師を r とし、各チャンクのスケールは s=Σ(er)/(Σe²+10⁻⁸)。時間項は Σ｜se−r｜。周波数項は矩形窓256/512/768/1024・各50% hop・center reflect、各解像度で振幅差を全周波数・時刻にわたり合計し、4解像度を平均。時間項と周波数項に各0.5。損失内の追加分散正規化なし。引数順、.sum と .mean の位置を公式 fixed_order wrapper まで確認。SI-SNR は zero_mean、有効 clamp 約±70 dB、勾配への重み0。同じ波形・同じバッチ形状では、4秒実例の発話別損失・推定波形への勾配が CPU と CUDA のそれぞれで完全一致した。[公式 criterion](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/enh/loss/criterions/time_domain.py#L386-L498)・[今回の目的関数](../../src/methods/grad_match/tf_locoformer/v1/objective.py#L36-L98)・[CUDA 実測](../../data/mock/work/tf-locoformer-audit-loss-ezwTD2/cuda.json) |
| 最適化・終了 | AdamW、初回 LR 0.001、β=(0.9, 0.999)、ε=10⁻⁸、weight decay 0.01、全体L2 norm clip 5、勾配ノイズなし、FP32、AMPなし。更新後にwarmupを進めるので2回目の更新は2.5×10⁻⁷、4,000回終了時に0.001。各 epoch 終了時に valid loss で plateau（min、相対閾値10⁻⁴、4回改善なしで0.5倍）を進め、early stop は厳密な最小値から11 epoch 改善なしで停止する。1 epoch で warmup が完了する。有限の検証値列を固定し、14,000更新/epoch の制御試験で196,000ステップの LR・状態と停止境界を照合した。[公式 scheduler](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/schedulers/warmup_reducelronplateau.py)・[試験ログ](../../data/mock/work/tf-locoformer-optimizer-audit-sf0GsDlg/compare.log) |
| 検証と採用モデル | 同じ1,024件を渡した場合、shuffleなし、全14,336チャンク（各論理rank 3,584）、eval/no-grad。全チャンク等重みの loss が plateau・停止・モデル選定を決める。毎発話14件なので発話平均の平均とも一致する。通常の単一runでは valid.loss 昇順の上位5 epoch の重みを算術平均し、記録が1〜4件なら最良1件。等点では先の epoch。平均入力が同じとき、共有 RoPE のキーを含め平均結果が一致した。公式 config の選定名 `si_snr` に対し、実際に記録するキーは `si_snr_loss`（符号は負）なので、ESPnet の `reporter.has` でこの候補は外れる。今回の正符号 SI-SNR 順位ログも loss 選定に使わない。[公式の平均化](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/main_funcs/average_nbest_models.py#L43-L105)・[今回の export](../../src/methods/grad_match/tf_locoformer/v1/export.py) |

## 2. 許容基準に該当する差

- **A ― 同じ抽選規則からの実現値。** 元素材を同じ規則で読む範囲では、SNR、切り出し位置、並列生成の割り当てによる個別波形の違いを許容できる。Microsoft の同じ生成器・素材・seedを4プロセスで2回動かした32ケースでも、31件で同じ fileid の生成物が変わった。下記のカーソル規則変更や検証セット縮小には、この判定を適用しない。
- **B ― 固定レシピの再レンダーと勾配蓄積。** 波形として保存する代わりに、入力のハッシュ、区間、SNR、目標音量から再計算する。47ケースの試験で両側のリサンプラもそろえると、公式 WAV 書き出し・再読込と今回の noisy/clean が全点一致した。論理4 rank の順序を物理1/2/4 GPU に再配置する処理、学習時のブロック再計算、Store への記録も、それ自体は有限値の目的関数やチャンクの重みを変えない。CPU 同一条件で train-mode の全勾配と更新まで照合した。
- **B ― 指標の符号、lib のパッチ版。** 公式の負の SI-SNR と今回の報告用の正の SI-SNR は符号変換で対応する。学習ログには負の値も記録する。公式指定の `fast-bss-eval==0.1.3` と今回の0.1.4はこの経路の演算に変更がなく、同じ Torch で無音・微小信号を含む28条件の値と勾配がビット一致した。[公式の指標](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/enh/loss/criterions/time_domain.py#L233-L282)
- **B ― 途中再開の単位。** ESPnet は epoch 終了時のモデル、optimizer、scheduler、reporter を復元し、次の epoch の seed を決め直す。automl はモデル、AdamW、scheduler、best/bad_epochs、データ版、rank別 Torch RNG、epoch/batch/step/phase を復元し、同じ計画の次の更新から進める。検証直前なら検証をやり直す。現設定の dropout は0、チャンク計画は seed と epoch で再構築される。CPU/Gloo の中断・再開試験の対象は小さい fixture であり、本番長期実行の測定ではない。再開後の候補選定には下記の差がある。[学習状態の復元](../../src/methods/grad_match/tf_locoformer/v1/train.py#L218-L256)・[再開テスト](../../tests/methods/grad_match/tf_locoformer/test_training.py#L209-L252)

数値差に対する基準 C は、観測原因別の対照を下記に示す。ここで確認した論理的同等性だけを根拠に、GPU の更新を数値的にも同一とは判定していない。

## 3. 許容範囲外の差分と修正対象

### 最優先 ― ケース間で素材を再使用する規則

Microsoft の生成器は clean と noise それぞれのシャッフル済み一覧に、全 worker 共通の循環カウンタを1個ずつ持つ。素材を1回読み出すたびにロック下でカウンタを進める。長さ不足で素材を連結するときも、クリップで素材を棄却したときも、次の読み出しは同じ位置から続く。並列実行は「どのケースが次の素材を受け取るか」を変えるが、一巡する前に同じ素材番号をもう一度割り当てることはない。[Microsoft build_audio](https://github.com/microsoft/DNS-Challenge/blob/70f19285c36cca4df2338f9248775ddc50980c6b/noisyspeech_synthesizer_multiprocessing.py#L42-L106)

今回の事前生成器は、各ケースの初期位置を clean/noise ともに `gen_index % 素材数` とする。ケース内で何個素材を消費しても、次のケースの初期位置は1しか進まない。全360,000件の保存レシピで、生成番号が隣り合う359,999組のうち**340,471組**が少なくとも一つの雑音素材を共有した。雑音一覧の長さ65,302だけ離れた294,698組のうち267,898組では、使った雑音素材の並びまで一致した。公式生成の32ケース試験では、ある実行の採用雑音97区間は97種類だった。比較した番号は生成時の番号であり、学習のミニバッチで隣同士になる頻度を表すものではない。[元生成コードの写し](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/audio-db/dns2020.py#L625)・[全件集計](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/metadata.json)・[公式の小規模生成](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/official_smoke2.log)

乱数の割り当てにも条件付きの差がある。公式生成器を Linux の `fork` で動かすと、親と4 worker の初期 NumPy 状態が同一だった。各 worker の最初のケースで切り出し位置2つと SNR/レベル（8 dB、−27 dBFS）が一致し、2件目には値が分かれた。今回は `seed=17` とケース番号からケース別 PCG64 を作り、360,000件で派生 seed の重複はない。一つの抽選の分布が同じでも、複数ケースに同じ乱数列を割り当てる規則は異なる。公開時のプロセス開始方式・worker 数は未確認。公式の fork 実行を対象にする場合はこの点も再生成手順に含める。[公式の乱数状態と実ケースの記録](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/rng_compact.log)

**影響と対処。** 個々の抽選結果だけを変える基準Aでは吸収できない。素材の出現頻度・ケース間の依存関係が変わる。学習用の324,000件と検証候補に既に織り込まれており、sampler の seed や train.yaml の変更では直らない。公式の素材消費規則で受理済み候補を作り、分割と固定レシピをそこから作成し直す必要がある。これにより最終スコアが何 dB 変わるかは測定していない。

元生成時の記録は `audio-db` の dirty な `2593e29d71a6bb231ec86bc5b74136cecdfc1c9f`、build `0c34775cb2067416b719600bc626e9762b4b59dea04f5816b527942f89076e91`。記録された生成器6ファイルの結合ハッシュ `6dd072d518ed8242fa8a8247ebe71c184a3aa4daa0825bc3b5ca4f8e3417a145` と同一の追跡版を `8af54b7c1ed49aeb623d6bc125270017907a021b` に特定した。親の候補から録音済みテスト150行を取り除くと、今回使った受理済み候補ファイルとバイト一致する。[由来の照合](../../data/mock/work/tf-locoformer-corpus-audit-mqdJdUbt/corpus.log)

### 高 ― 非16 kHz 雑音のリサンプリング

公式の起動スクリプトは Microsoft 生成器を Python で呼び、その生成器は resampler を指定せず `librosa.resample(x, fs_in, fs_out)` を使う。指定 ESPnet の依存は librosa 0.9.2 で、その既定は `kaiser_best`。今回の候補生成と波形再生は `soxr_hq` を固定している。現行 librosa の既定を旧コードに当てはめると、位置引数の API も異なる。公開手順の実行可能な依存の組合せとの比較ではフィルタ変更が確定する。著者がデータ生成だけ別環境で行ったかは未確認。[ESPnet の依存](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/setup.py)・[公式生成器の呼び出し](https://github.com/microsoft/DNS-Challenge/blob/70f19285c36cca4df2338f9248775ddc50980c6b/noisyspeech_synthesizer_multiprocessing.py#L65-L83)・[今回の波形再生](../../src/methods/grad_match/tf_locoformer/v1/data.py#L67-L77)

**実測。** 現物の train 3,359/324,000件、valid 7/1,024件が非16 kHz 雑音を使う。44.1/48/96 kHz の実例31件で、素材・区間・SNR・目標レベルを固定してフィルタだけを切り替えると、混合波形は31/31件で変わった。PCM16 再読込後の正規化振幅で最大絶対差0.05930。全体ゲインを通じて教師も18/31件で変わり、最大0.00842だった。16 kHzのみの16件は完全一致。今回の47例では合成後の採否は変わらなかった。全候補での採否差・最終スコア差は未測定。公開手順への整合には、候補生成時の採否判定と、学習時の再生の両方で同じフィルタを使う必要がある。[旧依存での比較](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/wave_legacy.json)・[同一環境でのフィルタ対照](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/wave_kaiser.json)

### 高・継続実行時 ― 最終モデルの候補から継続元が抜ける

公式の resume は reporter の検証履歴を読み戻し、同じ出力先に保持した過去の上位 epoch を最終平均の候補に含める。automl の `export --run-id` は指定した run の評価だけを検索する。継続元の best loss や scheduler は復元される一方、継続元の重みが候補から外れる。既定の train は各検証の保存点を残し、平均重みは明示的な export で作成する。追加設定 `final_evaluators` は単一の run 内最良点を選ぶ別経路で、既定では無効である。[ESPnet Trainer](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/train/trainer.py)・[今回の候補探索](../../src/methods/grad_match/tf_locoformer/v1/export.py#L15-L39)

**実測。** 今回専用の CPU 小型モデルで5 epochを通した run 1 と、2 epochの run 2 から残り3 epochを続けた run 3 を比較した。5回の検証値と最後の34テンソルが一致した。それでも run 1 の export は checkpoint 10/8/6/4/2 の平均、継続後の run 3 は有効候補が3件なので checkpoint 22 単独となり、export 後の重みの最大絶対差は **0.00391939** だった。学習を1回の run で完了すれば発生しない。修正対象は、継続に使った保存点までの祖先履歴と現 run を通じた選定である。分岐後の別系統の保存点を候補に混ぜないことも必要となる。[Store 名・run ID・重みの照合](../../data/mock/work/tf-locoformer-validation-audit-2wfrcqHR/check_continuation.store.log)

### 条件付き ― 異常値と再試行の扱い

| 条件 | 公式と今回の違い | 到達性・修正の優先度 |
|---|---|---|
| 混合チャンクの標準偏差が10⁻⁶未満 | 公式は標準偏差でそのまま除算。今回は例外。4秒PCM16の1 LSBを64点に置いた入力で std=9.646×10⁻⁷。公式の除算結果は有限、今回は停止。完全無音では公式の除算に非有限値が出る | 固定 valid 全14,336チャンクに該当0、最小0.005732。初回 train から抽出した7,168チャンクでも0、最小0.006751。通常の有限入力まで拒否する判定は B の同等範囲外。検証への影響はなく、全 train での到達性は下記。[境界試験・実波形](../../data/mock/work/tf-locoformer-quiet-audit-5Qe22O2u/report.md) |
| 学習中の非有限勾配、検証中の非有限指標 | 公式は勾配ノルム非有限ならその更新とLR更新をスキップし、全更新が無効の epoch は打ち切る。検証 Reporter は有限な寄与を使う。今回の学習は非有限の損失・監視指標・勾配でエラー、検証も非有限チャンクでエラー | 有限損失に非有限勾配を混ぜた2ステップで、公式は1回スキップ後1回更新、今回は最初に停止。検証でも同じ非有限入力で継続と例外の差を再現。本番全体でこの分岐が発生した証拠は得ていない。公式と同じ障害時挙動を求めるなら対処が必要。[比較ログ](../../data/mock/work/tf-locoformer-optimizer-audit-sf0GsDlg/compare.log) |
| 合成時の失敗とやり直し | 公式の1信号のクリップ試行上限50と、ケース全体の再試行を区別する。公式は短い noise を noise 側で再試行し、受理条件を満たすまで外側は反復。今回の元生成器は短い noise の場合も clean からやり直し、ケースの外側も50回で打ち切る | 360,000件で短長不足棄却0、外側のやり直し最多8、失敗欠落なし。現物をその理由で作り直す必要はない。公式と同条件で新しく生成する際の修正対象。[生成条件と試行記録](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/synthesis.md) |

**現設定で通らない分岐。** 不足長の入力を損失用の反射paddingが可能な長さまで補う処理、FP64・AMP、複数話者の順序入替、可変長端数、初期重みの取り込み、任意の早期上限 `max_steps` は通常の train.yaml の比較値に影響しない。旧スナップショット形式、合成ファイルの書き込み失敗時の扱いも、今回の受理済み manifest を使う学習では通らない。[損失の到達範囲](../../data/mock/work/tf-locoformer-audit-loss-ezwTD2/loss-report.md)・[設定](../../configs/grad_match/tf_locoformer/v1/train.yaml)

### 比較対象を論文・標準手順にした場合

300時間の検証を基準にすると1,024件への縮小は確定した条件差で、優先度は高い。検証の波形・件数・選び方が変われば、たとえ train の更新を固定しても、平均損失、減衰時点、停止 epoch、平均に採用する5点が変わり得る。公開重みを基準とする今回の主判定では、縮小自体は整合するが、同じ規則で縮小したかは**未確認**とした。論文の21,000更新・FFN残差係数1/2も、公開レシピを再現する目的での修正対象には含めない。

## 4. 未確認事項と数値比較による判定

### 同じ入力で学習すると、どこまで一致するか

次の比較は同じ音声・教師・初期値を両側に渡したもの。公式側では MERL の ESPnet 用 separator、指定コミットの STFT encoder/decoder、EnhancementModel、fixed-order loss wrapper を使用した。GPU の比較では公式 `Trainer.train_one_epoch` と automl の実際の `_Fit._update` を通した。配布済み推論モデルの比較とは独立の証拠である。

| 条件 | 実測 | 判定 |
|---|---|---|
| CPU・同じ Torch 2.6・6層フルモデル | seed 0 の初期 state 174キー一致。長さ2,049・1発話の損失537.3681640625、clip前勾配ノルム4023.600830078125、全162勾配テンソルと全164パラメータの1更新後が完全一致。公開重みを strict load した長さ4,097でも STFT・推定波形が一致 | 検証した点で実装と初期化が数値的に一致。[CPU 試験](../../data/mock/work/tf-locoformer-model-audit-CpS5ibo5/cpu.log) |
| CPU・公式 Torch 2.1.0 と 2.6.0 | 同じ Python 3.10.20、同じ入力・初期重み・公式コード。8,192点で推定波形と loss が一致し、clip後勾配最大差7.45×10⁻⁸、1更新後重み最大差2.85×10⁻⁵。2.6での公式対automlは同じ比較で完全一致。64,000点の公式間でも波形と loss は一致、clip後勾配最大差4.77×10⁻⁷、重み最大差7.90×10⁻⁵ | **C、当該CPU・入力・更新に限定。** 変えた Torch ビルドだけで公式間にも差が出る。8,192点で同じ勾配を AdamW に与えると更新結果は一致した。CUDA 旧版への外挿は保留。[版差の再現スクリプト](../../data/mock/work/tf-locoformer-torchversion-audit/compare_cpu_versions.py) |
| GPU・同じ初期値・実データ2更新 | RTX 3090×4、Torch 2.6.0+cu124。epoch 1 の最初の8チャンク（64,000点）を使用。学習する14,973,314要素の独立初期化が完全一致。今回側のブロック再計算を on/off しても、波形、損失、勾配、モーメント、更新後重みが両更新とも一致 | 実バッチでの活性化チェックポイントは B。[2更新の比較](../../data/mock/work/tf-locoformer-numerics-audit-20261209/training_update_comparison.json)・[再計算 on/off](../../data/mock/work/tf-locoformer-numerics-audit-20261209/numerical_cause_comparison.json) |
| 同じGPU群の4 rankと1 GPUの累積 | いずれも同じ4件で1回更新。第2更新後の重み最大絶対差は、今回の4対1で4.31×10⁻⁷、改変していない公式 Trainer の4対1累積対照で5.81×10⁻⁵。第2回の loss 差は各4.88×10⁻⁴、9.77×10⁻⁴ | **B、短期の当該配置差には C の支持あり。** 公式対照は同じ実効バッチのまま物理配置・勾配集約順を変えた。更新差には CUDA の非決定性も含まれる。この2回を許容値や分布にしない。[原因別の測定値](../../data/mock/work/tf-locoformer-numerics-audit-20261209/numerical_cause_comparison.json) |

**GPU の残差には原因が複数ある。** DNS tuning YAML の記載は Quadro RTX 6000（Turing）4枚で、TF32を使えない機種である。今回の RTX 3090 は Ampere。今回側は cuDNN・matmul の TF32 を明示的に無効化する。移植先の Ampere で未変更の公式を起動したときの cuDNN の既定は TF32 有効である。次表は RTX 3090 上での2回目の更新を比較したもの。波形差と勾配差は最大絶対差、損失差は同じ4例の平均損失の絶対差である。[機種・設定の一次資料](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/egs2/dns_ins20/enh1/conf/tuning/train_enh_tflocoformer.yaml#L6-L20)・[今回のデバイス設定](../../src/methods/grad_match/tf_locoformer/v1/_execution.py)

| 4 GPU の対照 | 波形差 | 損失差 | clip後勾配差 |
|---|---:|---:|---:|
| 公式を同一条件で2回、TF32無効 | 8.94×10⁻⁸ | 0.0004883 | 2.18×10⁻⁵ |
| 公式内で cuDNN TF32 だけ on/off | 7.63×10⁻⁴ | 2.734375 | 0.06162 |
| 公式TF32有効と今回の既定精度 | 7.62×10⁻⁴ | 2.723633 | 0.06137 |
| 公式TF32無効と今回側 | 8.11×10⁻⁶ | 0.0107422 | 7.42×10⁻⁴ |
| 公式TF32無効で Hann の生成だけ GPU→CPU | 8.08×10⁻⁶ | 0.0107422 | 7.45×10⁻⁴ |
| 公式の計算を今回と同じ窓・決定的反射paddingにそろえた診断対照と今回側 | 0 | 0 | 0 |

公式は STFT/iSTFT の Hann 窓を入力デバイス上で生成し、automl は CPU で生成した窓を GPU へ転送する。周期・長さは同じだが、256係数中32個が異なり最大差は5.96×10⁻⁸だった。この差だけで、2回目の波形・損失・勾配の残差の大半を再現できた。1更新目から変わった重みの最大差は窓の対照で約0.00165に達した。TF32無効の公式を同じまま反復した1対では約0.0000288だった。決定論も、公式の cuDNN deterministic と今回の global deterministic では適用範囲が異なる。公式の反射paddingのまま global deterministic を有効にすると、今回のCUDA環境では後退が例外になった。数学的に同じ反射位置を決定的に与え、窓をそろえた診断対照では、2更新の波形・損失・勾配・AdamW一次モーメント・全学習重みが一致した。[ESPnet の窓生成](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/layers/stft.py#L80-L99)・[原因別の測定値](../../data/mock/work/tf-locoformer-numerics-audit-20261209/numerical_cause_comparison.json)

**C の判定。** 物理 rank 数と Torch CPU ビルドには、観測原因に対応した公式同士の対照がある。TF32 も、Ampere での設定切替に由来する短期差は、同じ精度切替をした公式同士の値で説明できる。この比較は TF32 非対応の公開時の機種で生じる通常の変動幅を示すものではない。Hann と決定論については、同一機上での実装差と、それが短期更新に与えた影響まで確認できた。CPU 窓に変えた公式や padding を変えた公式は原因を分離する試験であり、未変更の公式学習が自然にこの幅で変動するという証拠にはならない。Turing・当時の Torch/CUDA での通常の公式対照、長期の勾配軌跡、検証順位・最終成績に及ぶ C の許容性は未確認とする。同一 GPU で配布コードの数値経路に近づける際の具体的な候補は、まず窓の生成デバイスである。ここで損失関数を変える根拠はない。

### 結論に影響する残りの事項

| 未確認事項 | 現在わかっていることと追加確認の方法 |
|---|---|
| 公開重みの検証集合 | 今回の `SHA-256("20261107" + 改行 + case_id)` の小さい順1,024件は固定した独自選抜。公式の `cv_synthetic_small` の件数、候補母集団、抽出規則を公開資料から確認できない。公式の選抜コマンド・リスト・shape の入手が最短。件数が同じでも抽出規則の同等性は別に確認する。完全なWAV一致は A の要件にしない。[選抜実装](../../src/methods/grad_match/tf_locoformer/v1/prepare_recipes.py#L17-L49) |
| 検証の丸めとモデルの順位 | 有限値の分母と各チャンクの重みは一致。公式は各rankの FP32 値を step 単位に集約した後 Reporter で平均、今回は発話別値を Python の `math.fsum` で集約する。同一重みづけでも浮動小数点値は常に同一とは限らない。公開実験の各 epoch の未丸めスコア・順位・保存点が入手できれば、僅差の順位やplateau境界まで確認できる。[検証経路の照合](../../data/mock/work/tf-locoformer-validation-audit-2wfrcqHR/validation-and-selection.md) |
| 低分散チェックの train での到達性 | valid は全件検査済み。train は初回計画512発話に加え、2,048雑音原音から4秒以上のデジタルゼロを含む11原音を探し、その区間と重なる279発話すべてと、低音量・高SNR・低活動を優先した256発話を検査した。後二者は重複を除き534発話・7,476チャンク。該当0、最小 std は2.47×10⁻⁵。全324,000発話での確定には、元波形を保存せず順に復元して14区間を調べればよい。担当試験から1 CPUスレッドで約4.5〜25時間が目安。[実測とコスト](../../data/mock/work/tf-locoformer-quiet-audit-5Qe22O2u/report.md) |
| 著者の生成・学習実績と最終スコア | 公開重みの生成時に実際に用いた librosa、全生成・選抜ログ、厳密な訓練履歴、top 5 の各epoch重み・未丸め検証値は確認できない。配布されている学習曲線や平均済み重みから個々の候補やデータ条件を一意に復元できない。今回の独立 `evaluate.yaml` は指定 checkpoint を同じ valid 計画で再採点する。公式の no-reverb / with-reverb テストに対する stage 7/8 スコアは別の計測で、この調査で最終モデルのテスト成績は測定していない。[公開成果物](https://github.com/merlresearch/tf-locoformer/tree/7a615460d347ff7334a13dbb831d16280da72cdc/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw)・[独立評価](../../src/methods/grad_match/tf_locoformer/v1/evaluate.py) |

実際の検証値についても集約順だけを比較した。旧 Store `tf-locoformer-gpu-1v2cd9` の run 3、評価3、checkpoint 8 の56チャンクで、公式4 rank＋Reporter は8102.93976702、今回の fsum は8102.93994141。公式内で24通りの rank 割当を比較した幅は0.00020926で、観測差0.00017439と同程度だった。一方、同梱レシピの4チャンクを使った別 Store `tf-locoformer-si-T7VgCA66` の run 1 では、公式の順列による差が0でも fsum との差が0.00012207残った。丸めの原因は特定できたが、全 epoch の選定に対する共通の許容幅は定まらない。[同一チャンク値での再集約結果](../../data/mock/work/tf-locoformer-validation-audit-2wfrcqHR/compare_stored_validation_reductions.jsonl)

訓練中の物理分割に関する対照、検証集合の同一性、最終スコアの再現性は別々の問いである。固定の検証集合や素材割当てを変えたまま得た最終スコアを、数値誤差の許容判定には使えない。

## 検証記録と追加検証のコスト

通常の `data/store` はこのチェックアウトに存在しなかった。既存の試験用8 Store・24 run を読み取り専用で確認した。同じ manifest を使う `tf-locoformer-si-T7VgCA66` の run 1/2 はフル幅でも train/valid 各4件・1更新。移植前に見つかった81,651更新は VoiceBank、2秒チャンクの別実験だった。現行の標準設定でフル学習が完了したという裏付けはこの範囲にはない。[run と凍結ソースの調査](../../data/mock/work/tf-locoformer-history-audit-oFyJOwfy/history.md)・[Store 読み出し結果](../../data/mock/work/tf-locoformer-history-audit-oFyJOwfy/stores.json)

再現の起点は下記。公開手順の起動引数は、指定版の stage 6 のシェルを通して Python へ渡る値を捕捉した。`--valid_set cv_synthetic_small --use_noise_ref false` は配布 config の入力を再現するために推定した上書きである。著者のコマンド履歴は未入手。[stage 6 の引数](../../data/mock/work/tf-locoformer-upstream-audit-1IHUiYHS/stage6.json)

```bash
# automl ルートで対象を特定
git rev-parse HEAD
git status --short --branch
sha256sum recipes/dns2020_tf_locoformer/manifest.json
sha256sum data/corpora/dns2020_tf_locoformer_candidates/accepted.jsonl

# 実行履歴の再確認例
.venvs/speech-cpu/bin/automl read --read-only \
  --store data/mock/store/tf-locoformer-si-T7VgCA66 --record run --run-id 1

# 実コーパスを含む、この手法の既存 CPU テスト
TF_LOCOFORMER_TEST_DNS_CORPUS="$PWD/data/corpora/dns_challenge_2020" \
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 .venvs/speech-v0/bin/python -m pytest -q -rs \
  tests/methods/grad_match/tf_locoformer
```

既存テストは初回44合格・1失敗。失敗は Store 統合試験の run 1 が pending のまま45秒の待機期限に達したものだった。対象の `test_single_process_updates_and_validates[bundled]` を同じ環境・ソースで単独再実行し合格した。45件全部が一度の実行で成功したという記録にはしていない。[初回ログ](../../data/mock/work/tf-locoformer-audit-7c34cc0/pytest.log)・[再実行ログ](../../data/mock/work/tf-locoformer-audit-7c34cc0/pytest-retry.log)

| 追試したい項目 | 主要な実験・コマンド・ログ |
|---|---|
| 版、patch、起動引数、既存公式試験の適用範囲 | [公式仕様・依存の調査](../../data/mock/work/tf-locoformer-upstream-audit-1IHUiYHS/upstream.md) |
| 素材の全件照合、再分割、生成コードの特定 | [コーパス照合記録](../../data/mock/work/tf-locoformer-corpus-audit-mqdJdUbt/corpus_report.txt) |
| 生成分布、実 WAV、フィルタ別の比較、fork | [生成試験とコマンド](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/synthesis.md) |
| 公式 iterator、実効バッチ・端数、前処理 | [ローダーの比較記録](../../data/mock/work/tf-locoformer-loader-audit-xOpUuk/loader-report.md)・[実波形の前処理結果](../../data/mock/work/tf-locoformer-loader-audit-xOpUuk/verify_preprocessor.log) |
| モデル、STFT、公開重み、極小分散の条件 | [モデル比較](../../data/mock/work/tf-locoformer-model-audit-CpS5ibo5/model-findings.txt)・[実チャンクの低分散調査](../../data/mock/work/tf-locoformer-quiet-audit-5Qe22O2u/report.md) |
| 公式 criterion の値と勾配、非有限の扱い | [CPU・A100 の損失比較](../../data/mock/work/tf-locoformer-audit-loss-ezwTD2/loss-report.md) |
| CUDA 4秒実音声2更新、C の原因別対照 | [入力ID、GPU配置、ソース・再現手順](../../data/mock/work/tf-locoformer-numerics-audit-20261209/numerics-report.md) |
| PyTorch CPU ビルド間の公式対照 | [wheel ハッシュと再現手順](../../data/mock/work/tf-locoformer-torchversion-audit/environment.md) |
| scheduler、終了、平均と再開 | [公式との更新比較](../../data/mock/work/tf-locoformer-optimizer-audit-sf0GsDlg/optimizer-validation.md)・[検証・再開と export の実験](../../data/mock/work/tf-locoformer-validation-audit-2wfrcqHR/validation-and-selection.md) |

**追加検証の規模。** 公開手順による合成は32件につき4 CPUプロセスで5.57〜6.57秒だった。同じ速度なら360,000件で約17〜21時間、3種類の30秒PCM16 WAV は約1.04 TB になる。元音源の再使用規則とリサンプラ差の有無は今回の実験で既に判定できた。フル生成が必要なのは、公式にそろえた新しい母集団でモデルやスコアへの影響を測る場合である。[生成時間の記録](../../data/mock/work/tf-locoformer-synthesis-audit-MGlPpPvm/synthesis.md)

検証集合だけの影響を測るには、同じ保存点を固定し、候補36,000件と採用1,024件の両方で検証する。旧 audio-db の4 rank実行 `7d85ce2acf1255b839b7dfbf2f7a82ea91139d879a308acb7cda8a1b5427211e` では1,024件の検証が約10.5分、単純比例で36,000件は約6.1時間/点。本検証で分かるのは手元の二つの集合の差であり、著者の縮小規則を確定するには同規則か元リストが要る。[実行履歴と時間](../../data/mock/work/tf-locoformer-history-audit-oFyJOwfy/history.md)

学習全体では1試行最大210万更新。旧 DNS 4 GPU・12更新の run `ccda88e187dc549fedb8f959df6df0f901acae3519f8d47b4d97184bd47e28af` で、初回を除いたログ上の更新処理中央値は0.3743秒だった。同じ速度が持続すると更新処理だけで約218時間、4 GPU計約873 GPU時間/試行になる。今回の RTX 3090×4 の計測は観測処理を含む2更新で2.61秒、1 GPU で8.09秒。どちらも現行 Store のI/O・検証込みの定常速度ではない。長期・複数試行の費用を見積もる段階で、対象機で数百更新と1回の検証を計時するのが妥当である。最終成績の許容幅を少数のスモークや別コーパスの成功例から定めなかった。[履歴](../../data/mock/work/tf-locoformer-history-audit-oFyJOwfy/history.md)・[今回の GPU 計測](../../data/mock/work/tf-locoformer-numerics-audit-20261209/ampere.log)

Git の作業ツリーに追加したファイルはこの報告書1件。専用の比較コード、ログ、生成した小規模音声、環境、試験履歴は `data/mock/` 配下に置いた。既存の実装・設定・データ・重みは変更せず、コミット・push は行っていない。
