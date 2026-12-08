# TF-Locoformer DNS-Interspeech2020 の修正と再生成

合意した 12 項目を反映し、実素材から 360,000 ケースを再生成した。標準設定は新しい学習 324,000 件と検証 36,000 件を使う。固定 3,600 件での検証は別設定で選べる。両設定で通常の学習開始、データ版の登録、GPU 上の最初の更新まで実行した。対象テストは 73 件すべて通過した。

## 対象

automl の開始時の HEAD は `7c34cc01f73ed34dc61d7d02d9c55505c55d1c8c`。作業ツリーの既存差分は未追跡の監査報告書 1 件で、その SHA-256 は `5ca990f959cf83892c20274670c8c0d20f788796c93a6bdaaddec6592dcbc3f2`。先行監査で使った旧レシピは `git show 7c34cc01:recipes/dns2020_tf_locoformer/manifest.json` で取得でき、SHA-256 は `8b9c8c1e77594c61efac02b4bd079ace2b585840baab94cc2bb4edda0c8934b9` である。 [差分監査](06_tf_locoformer_dns_audit.md)

DNS-Challenge `70f19285c36cca4df2338f9248775ddc50980c6b` の multiprocessing 生成器に MERL の 3,000 時間・SNR 指定を適用した条件を比較基準とした。モデルと学習の基準は MERL v1.1.0 `7a615460d347ff7334a13dbb831d16280da72cdc` の separator と登録を適用した ESPnet `90eed8e53498e7af682bc6ff39d9067ae440d6a4`。16 kHz、モノラル、単一話者、教師は dry clean。公開手順での学習は 4 秒チャンク、論理 4 rank、各 rank 1 チャンクで 1 更新、1 エポック 14,000 バッチ。公開コードの FFN 残差係数は 1。論文には 21,000 更新・係数 1/2 との記載がある。 [Microsoft 生成器](https://github.com/microsoft/DNS-Challenge/blob/70f19285c36cca4df2338f9248775ddc50980c6b/noisyspeech_synthesizer_multiprocessing.py)・[MERL 実効設定](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/config.yaml)・[ESPnet Trainer](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/train/trainer.py)

## 確定データ版

| 成果物 | 件数または用途 | 検証時の SHA-256 |
|---|---|---|
| [受理済み候補](../../data/corpora/dns2020_tf_locoformer_candidates_v2/accepted.jsonl) | 360,000 ケース | `8e9bb2679de7c73ed14d34880076a45954d9de8f300be4cb1fad181791c26dc9` |
| [生成記録](../../data/corpora/dns2020_tf_locoformer_candidates_v2/generation.json) | build ID `46b082afb4dd61f0d7acc3a28f20564197cec10d082fcb37342098d61f1b5022` | `4026c70936beba33945a13b6177a7bcf0f42cf6fb972e808aefee0a837e4a551` |
| [生成母集団の音源一覧](../../data/corpora/dns2020_tf_locoformer_candidates_v2/sources.json) | clean 65,348、noise 65,302 | `91a9b42dadeabcc109c172595748b139b853744333a1ffd5b68d20b2185a2a86` |
| [固定レシピの音源一覧](../../recipes/dns2020_tf_locoformer/sources.json) | 使用した clean 52,606、noise 55,659 | `cccfd957825ada97cac7ea5051f3b2eb2c96c3bff8feba7d02b7feb37fca22e9` |
| 全件 manifest | train 324,000、valid 36,000 | `bc2cae118454f614eb8d8e80c92bf8a7fba395ab499bf38aba9f81d99ccf3bcf` |
| サブセット manifest | 同じ train 324,000、valid 3,600 | `d1b9da6c921ff6477490d280564c3ef8bfb409c86a7baac6137e287e057ddf7d` |

検証後、配布レシピのディレクトリ名とデータセット名から `_v2` を外した。現在のマニフェストは同じケースと音源一覧を参照し、サブセットの `parent_manifest_sha256` は改名後の全件版を指す。 [現在の全件版](../../recipes/dns2020_tf_locoformer/manifest.json)・[現在のサブセット版](../../recipes/dns2020_tf_locoformer/manifest_subset.json)

2026年12月9日、Python 3.12.13、NumPy 2.1.3、Linux fork、96 ワーカーで 360,000 件を生成した。素材ごとの読み出しは clean 488,340 回・noise 1,391,687 回、クリップの読み飛ばしは clean 1,071 回・noise 237,133 回。clean 活動率による棄却は 108,795 回、混合後クリップによる再試行は 18,474 回。実行全体の測定は 34 分 57 秒で、NFS 読み出しの競合を避けるため同じワーカーを一時停止し、ノード内キャッシュへ全素材を SHA-256 照合して配置した時間を含む。レシピ確定に要した時間は 107.5 秒。 [生成ログ](../../data/mock/work/tf-locoformer-dns-v2-data/generate_full.log)・[素材の全件照合](../../data/mock/work/tf-locoformer-dns-v2-data/stage_materials.log)・[固定処理ログ](../../data/mock/work/tf-locoformer-dns-v2-data/freeze_full.log)

全ケースの内容ハッシュ、発話 ID、全素材の参照と区間の境界を検査し、ESPnet の sed・辞書順ソートで分割を再計算した。fileid は 0〜359999 で、ケース ID・発話 ID はいずれも重複なし。サブセットは全検証の 10%（全生成の 1%）であり、Python の `Random(20261209).sample` による非復元抽出後、元の検証順に戻した。train/valid/subset の順序付き ID ハッシュは検査記録にある。 [全行・区間・分割の検査](../../data/mock/work/tf-locoformer-dns-v2-data/verify_full.log)・[独立照合](../../data/mock/work/tf-locoformer-alignment-20261209/population-full.log)

確定した 360,000 件のうち非 16 kHz 素材を含むものは 3,558 件。新 manifest から取り出した 24 件（うち非 16 kHz が 16 件）で、公式の WAV をデコードした混合・教師計 23,040,000 標本と再生結果が一致した。 [新データの実波形比較](../../data/mock/work/tf-locoformer-dns-v2-data/compare_full_replay.log)

### Store に登録したデータ版

| 検証集合 | 登録先 | 登録 run | 保存点 | データ版 ID |
|---|---|---:|---:|---|
| 無印・全 36,000 件 | `data/store` | 3 | — | `tf-locoformer-dns-v1/065330b3411f2d5ac91ce7f2535101457d6ea93ebbaed88ba6233e5ed409dcc0` |
| 無印・固定 3,600 件 | `data/store` | 4 | — | `tf-locoformer-dns-v1/754811adb368fb6aa90dd1b5f73cb962cc9cc0a37ce874cdaef4288c8fdc77b0` |
| 改名前・全 36,000 件 | `data/store` | 1 | 2 | `tf-locoformer-dns-v1/fbc48382891b7040aedb2a08591c4db5a65bcd207c9e2bad200a6b64b8795e92` |
| 改名前・固定 3,600 件 | `data/store` | 2 | 4 | `tf-locoformer-dns-v1/4a36097148429d3275f63f2e9b16d19332c61e8761b652d036916aa319bba6f1` |

run 3・4 はレシピの登録専用で、Store から各版の登録名、マニフェストのパスと SHA-256、学習・検証の件数を読み戻して照合した。

run 1・2 は標準構成の停止条件に `max_steps=1` を指定し、それぞれ RTX 3090 で実行した。学習・検証の件数は制限していない。どちらも同じ 4 秒チャンク 4 件を使い、学習損失 `12548.380859375`、クリップ前の勾配ノルム `17756.974609375`、更新時の LR `0.001`、次回 LR `2.5e-7` を記録した。これらの run は最初の検証前に終了した。固定ソースの SHA-256 は両 run とも `bae702bc4dfae7611c39ece7643fe79e3d8661ae31b5e767d7d9b7602586a095`。Store の公開 API で再読込し、全件版の素材参照 1,458,281 件、固定版の 1,327,063 件を manifest から計算した参照と照合した。 [全件版の登録](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/register_full.log)・[固定版の登録](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/register_subset.log)・[登録後の集合とチャンク計画](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/plans.log)

## 合成と再生の比較

非 16 kHz の WAV は float64 で全体を読み、`resampy==0.4.3` の `kaiser_best` で 16 kHz に変換する。出力長を元の長さ × 周波数比の切り上げにそろえてから区間を切り出す。元音源 SHA-256、採用区間と無音、SNR、クリップ抑制前の目標音量を固定することで、各ケースを独立に再生できる。旧レンダラーの指定は従来の soxr HQ を選ぶ。

合成条件を固定した実素材 47 件を、Microsoft の読込・ミキサー・PCM16 WAV 書出しと librosa 0.9.2 の変換に突き合わせた。16、44.1、48、96 kHz は順に 16、10、13、8 件。リサンプル後の float64 素材と、混合・教師計 45,120,000 サンプルの PCM16 再読込値が一致した。混合後のピーク抑制が働いた例を 4 件含む。 [実測・ハッシュ](../../data/mock/work/tf-locoformer-replay-ZBUOgV26/fixed-original-spans/summary.json)

生成器の境界試験では、素材の短い一覧を循環させ、採用済みの clean を保持して noise のみを再試行する条件を作った。3 ケースで clean 素材を 7 回、noise 素材を 159 回読み、clean 活動率の棄却 2 回、noise クリップの読み飛ばし 150 回、noise の組み直し 3 回が公式と一致した。同じ乱数列で確定した 16/44.1/48 kHz の区間・SNR・目標音量から得た clean、noise、noisy の PCM16 が 9 本とも一致した。さらに `freeze_recipes` と `DNSData` を通した混合・教師の再生でも、全件版とサブセット版の共通ケースが一致した。 [境界試験](../../data/mock/work/tf-locoformer-dns-v2-generator/fixture-comparison.json)・[登録形式からの再生試験](../../data/mock/work/tf-locoformer-replay-ZBUOgV26/generated-fixture.log)

実 DNS コーパスを使い、1 ワーカーで乱数列と素材読み出し順を一致させた対照では、受理 64 件の混合・教師・雑音が公式書き出しと全標本一致した（192 本、計 92,160,000 標本）。clean は 83 本、noise は 248 本を消費した。素材のクリップは clean 1 回・noise 45 回、clean の活動率による棄却は 15 回、合成後クリップによる再試行は 3 回。 [公式生成器との対照](../../data/mock/work/tf-locoformer-dns-v2-generator/serial-comparison.json)

## 保存点の選定

export は各 run の完了した学習中の検証と、それに対応する保存点の epoch を照合する。`continuation` の親だけをリンクに沿ってたどり、各親の候補を再開に使用した保存点の ordinal までに限定する。データ版と、検証プロトコルを含む実効設定が一致する経路を使う。再開境界で同じ epoch を再検証した場合は子の測定を使う。epoch 順に安定ソートし、検証損失が小さい 5 点を等重みで平均する。候補が 1〜4 点なら最良 1 点を返す。

親の有力な候補に子の検証を 5 点追加した試験では、対象外の分岐・続きを除いた選定が指定版の ESPnet Reporter と一致した。選定された保存点は試験用 ID `[100, 202, 203, 204, 205]` で、平均後の重みも一致した。3 候補の単一最良点と、途中の epoch が NaN のときの安定ソートを同じ公式コードで照合した。 [公式平均との比較](../../data/mock/work/tf-locoformer-selection-GhWRUreP/official-comparison.json)

連続 run 1 の保存点 `[10, 8, 6, 4, 2]` と、再開 run 3 の保存点 `[22, 20, 18, 15, 13]` で export を実行した。後者の 15 と 13 は継続元 run 2 の保存点。二つの平均モデルは全 34 テンソルが一致し、ファイルの SHA-256 はともに `31f9e96834b9ec1c7b8cf0f9205104fabe0fae670530ec4ecc65b3fc7aed87d9` だった。 [履歴と出力の照合](../../data/mock/work/tf-locoformer-history-replay-8xajEtyw/continuation-export.log)

標準の最終モデルは train 後に export する。任意の Store 計画 `train_then_evaluate` では、契約により診断用に当該 run の単一保存点を評価する。継続経路上の最良単一点を独立評価する例と、履歴から元の固定ソース・設定・コーパスを展開して再開する手順は運用手順に示す。 [開始・再開・独立評価・export](../../src/methods/grad_match/tf_locoformer/v1/README.md)

新しい両 manifest から train 8 件、valid 4 件を読んで、小型モデルを CPU で 2 epoch 学習した。1 回の検証は 56 チャンク、論理 14 ステップ。試験用 Store `data/mock/store/tf-locoformer-v2-lifecycle-real-JkECIDQ1` での結果を示す。どちらも連続と再開の学習履歴で使用したチャンク、検証損失、SI-SNR、最終重みが一致した。途中で別の検証集合に変更した継続 run 9 と独立評価 run 10 は、データ版の不一致を検出した。 [起動・中断・再開・評価・export の記録](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/real/lifecycle.log)・[全測定値](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/real/lifecycle.json)

| 間引く前の検証集合 | 連続 / 中断 / 再開 / 独立評価 run | 再開元の保存点 | 独立評価・export の保存点 | 独立評価の損失 |
|---|---|---:|---:|---:|
| 全件版 | 1 / 2 / 3 / 4 | 9 | 11 | 73.76003537859235 |
| 固定版 | 5 / 6 / 7 / 8 | 21 | 23 | 117.78222383771624 |

## 境界条件と旧履歴の検証

- A100・Torch 2.6.0+cu124・cuDNN 9.1 で、cuDNN 有効・決定性有効・benchmark 無効、PyTorch の全演算への決定性要求は無効。畳み込み時の実測は FP32・autocast 無効で、matmul と cuDNN の TF32 はともに無効だった。Hann 窓の CPU 生成値と CUDA 生成値の差は最大 `5.96e-8`。モデルの FFT と逆 FFT は入力と同じデバイスで生成した窓を使う。 [実効設定](../../data/mock/work/tf-locoformer-frontend-alignment/local_cuda_flags.json)
- 64,000 サンプル中の 1 点が PCM16 の最小振幅という入力で、標準偏差は `1.2063134e-7`。公式と同じ値で割り、A100 上で正規化波形・出力・損失 `8807.0908203125`・クリップ後の全モデル勾配が一致した。全ゼロ、非ゼロ定数、NaN、Inf の入力は公式と同じ段階で非有限になった。 [A100 の入力別記録](../../data/mock/work/tf-locoformer-frontend-alignment/cuda.jsonl)
- 指定版 ESPnet の Trainer を走らせ、損失 `0.5`、勾配ノルム Inf のバッチで更新が飛び、LR が `0.001` のままになることを確認。監視値・報告損失が NaN でも勾配ノルムが有限のバッチでは更新し、次の LR は `2.5e-7` になった。全更新が無効の epoch も検証・epoch スケジューラ・保存を完了して停止する。その完了済み保存点から明示的に再開した場合は、公開 Trainer と同様に次の epoch に入る。 [勾配・LR・停止境界の比較](../../data/mock/work/tf-locoformer-nonfinite-ZPiO9NMh/cpu.json)
- 変更前の実験を二つ、終端を確認してから SQLite と blobs だけで別 Store へ復元した。元の Store と work を隠した名前空間の空の作業領域で、固定ソースを展開して再評価した。実 DNS の旧版では、コピー先 run 4、評価 6、保存点 2 の 2 チャンクが過去の run 2、評価 3 と測定単位で一致した（損失 `566.3958740234375`、SI-SNR `−24.430380821228027 dB`）。小型の継続試験では、コピー先 run 5、評価 12、保存点 4 の 6 チャンクが過去の run 4、評価 11 と一致した（損失 `427.70018513997394`）。 [実 DNS の復元](../../data/mock/work/tf-locoformer-history-replay-8xajEtyw/dns-replay.log)・[継続試験の復元](../../data/mock/work/tf-locoformer-history-replay-8xajEtyw/continuation-replay.log)
- 旧保存点から当時の固定ソースを展開する再開試験も行った。試験 Store の run 5 は保存点 26 まで進み、過去の継続試験と検証損失 `419.49205017089844`、SI-SNR `−8.05931297938029 dB` が一致した。現行の検証方式に切り替えて同じ保存点から継続しようとした run 6 は、検証方式の不一致を検出して停止した。 [旧版の再開と検証方式の照合](../../data/mock/work/tf-locoformer-frozen-resume-ZqLPu8/resume.log)

## 同一入力での GPU 計算

6 層・幅 128 の公開構成、Xavier seed 0、実 DNS の固定 4 秒入力 8 チャンク、初期状態 174 キー、学習対象 14,973,314 要素。比較時には旧 manifest から採取済みの同一入力テンソル（SHA-256 `6ee3ae847a34bc5bf33798789e042582d98ff0a3014eab622bacb945ff79498c`）を両側へ渡した。RTX 3090 の 1・2・4 GPU で公式と automl の損失は 1 更新目 `7546.4638671875`、2 更新目 `5649.203125`。実効 LR は `0.001`、`2.5e-7`。 [入力・比較コード・実測](../../data/mock/work/tf-locoformer-alignment-gpu-20261209/gpu-comparison.txt)

| 物理 GPU 数 | 2 更新目の出力波形の最大絶対差 | クリップ後の勾配の最大絶対差 | 更新後の重みの最大絶対差 |
|---:|---:|---:|---:|
| 1 | 1.043e-7 | 1.954e-5 | 5.900e-5 |
| 2 | 1.006e-7 | 2.973e-5 | 5.899e-5 |
| 4 | 1.139e-7 | 2.379e-5 | 3.799e-5 |

4 GPU の同一条件で公式を反復した 2 対の差は、波形 `1.048e-7〜1.288e-7`、勾配 `2.134e-5〜3.172e-5`、重み `3.646e-5〜5.132e-5`。効率型 SDPA の CUDA 後退演算だけを決定的な経路にした公式対照で反復差が消えた。反射パディングだけを置き換えた対照では差が残った。2 GPU の対照では、マイクロバッチごとに DDP の勾配を集約するか、ローカルで蓄積して最後に集約するかでも差が生じた。後退カーネルの条件と勾配集約順を統一した比較は、各更新の勾配、AdamW 状態、更新後の重みまで一致した。この診断の演算切替は本番設定に含めていない。 [比較の全行と再現手順](../../data/mock/work/tf-locoformer-alignment-gpu-20261209/gpu-comparison.txt)

標準の 1 GPU でも追試した。ネイティブの別試行では 2 更新後の重みの差が公式対 automl で `3.81e-5`、公式同士の 3 対で `4.55e-5〜5.14e-5`。SDPA の後退だけを固定した公式同士は、反射の後退を維持した状態で全測定値が一致した。反射だけの変更では差が残り、両診断をそろえた公式対 automl は 2 更新とも全測定値が一致した。各試行の最大値を汎用の許容誤差として用いていない。 [標準 1 GPU の原因対照](../../data/mock/work/tf-locoformer-alignment-gpu-20261209/diagnose_1gpu.json)

新データを登録した run 1 と 2 の初期重みは一致し、1 更新後の保存点 2 と 4 は 174 テンソル中 53 が完全一致、最大絶対差は `3.49935e-5` だった。この両 run の実際の 4 チャンクと初期重みを使い、同じ RTX 3090 上で公式を 5 回実行した。最初の公式試行に対する他の 4 試行の最大絶対差は `2.495e-5〜5.754e-5`（完全一致 51〜54 テンソル）。うち 2 対では最大差の箇所も本番の保存点と同じ第 1 ブロックの周波数方向 FFN の畳み込み重みだった。公式対 automl の通常実行は同じ箇所で `4.084e-5`。反射の後退を通常どおり実行し、efficient SDPA の後退だけを決定的にすると、公式同士・公式対 automl とも全 174 テンソル、波形、損失、勾配、AdamW の状態と LR がすべて一致した。全件版と固定版の初回更新で見られた差にも、同じ入力での公式反復と演算を切り替えた対照が得られた。 [本番の二つの保存点](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/compare_registration_update.json)・[実際の 4 チャンクでの公式対照と再現手順](../../data/mock/work/tf-locoformer-alignment-gpu-20261209/registered-update.txt)・[各テンソルの測定](../../data/mock/work/tf-locoformer-alignment-gpu-20261209/registered_update_comparison.json)

A100 でも実音声入力の efficient SDPA 後退だけを操作し、ネイティブの反復と比較した。独立に初期化した公式と automl の 174 キーを照合したうえで、低分散、ゼロ、NaN、Inf の入力について非有限位置と勾配・更新を記録した。診断フックの計測で生じた失敗と再実行条件は各比較記録に残した。 [CPU・A100 のフロントエンド比較](../../data/mock/work/tf-locoformer-frontend-alignment/frontend-report.md)・[非有限時の CPU・A100・Store 比較](../../data/mock/work/tf-locoformer-nonfinite-ZPiO9NMh/report.md)

## 検証損失の集約

各論理 rank の損失・SI-SNR を FP32 で計算し、元の rank 順の FP32 ベクトルを作る。部分 NaN は公式の nanmean で補償し、全 rank が NaN のステップは NaN を返す。Reporter は指標ごとに非有限のステップを除き、残ったステップを weight で加重して平均する。有限な寄与をすべて失った指標は NaN になる。Store が許容する JSON に記録する際は `null` と非有限値の種類を保存し、スケジューラ・順位決定には公式の数値を使う。再現上の差になるため、加重和は公開実行の Python 3.10 と同じ浮動小数点の逐次加算を実装した。桁落ちを起こす入力で実際の 3.10 と照合し、3.12 標準の sum とも区別した。 [Python 3.10 Reporter の結果](../../data/mock/work/tf-locoformer-validation-alignment-20261209/reporter-python310.log)

同じ固定の指標列を 4 rank の指定版 ESPnet に渡し、CPU/Gloo と A100/NCCL で各 142 ステップ×2 指標の集約を照合した。部分 NaN、全 NaN、±Inf、FP32 加算時のオーバーフローを含めて一致。全 loss ステップが無効でも SI-SNR に有限な寄与があればその値が残った。36,000 件・504,000 チャンクの大きさでも 2/4 GPU の集約・転送を試し、Store の書込みを模擬して全 36,000 測定を受け取った。実 GPU で全 36,000 発話を推論したベンチマークとは条件が異なる。 [CPU](../../data/mock/work/tf-locoformer-validation-alignment-20261209/compare-gloo-steps-rerun.log)・[A100](../../data/mock/work/tf-locoformer-validation-alignment-20261209/compare-nccl-steps-rerun.log)・[4 GPU 全件規模](../../data/mock/work/tf-locoformer-validation-alignment-20261209/nccl-bulk-gather-4gpu-rerun.log)

確定 manifest の全 36,000 件で 504,000 チャンク・126,000 ステップ、固定 3,600 件で 50,400 チャンク・12,600 ステップを比較した。両版で各チャンクのケース、区間、論理 rank が公式 iterator と一致した。その計画に同一の有限・非有限の指標列を渡した結果も、それぞれ物理 1・2・4 rank と指定版の Reporter で一致した。監査時の実測 56 チャンク（試験 Store `tf-locoformer-gpu-1v2cd9`、run 3、保存点 8、評価 3）を再集約した損失は、旧版が `8102.93994140625`、修正後と公式がともに `8102.93976702009` だった。 [確定 manifest 全件の対照](../../data/mock/work/tf-locoformer-validation-alignment-20261209/published-validation.log)・[実測値の再集約](../../data/mock/work/tf-locoformer-validation-alignment-20261209/replay-audit-rows.log)

## 仕様別の対応

| 項目 | 新版の動作 | 主な確認方法 |
|---|---|---|
| ① 素材割当 | clean・noise の各一覧を生成前に一度シャッフルし、プロセス共有カウンタを読み出しごとにロック内で先に進め、一覧長の剰余を取る。棄却と連結も 1 本ずつ消費する。 | Microsoft の読み出し順、棄却件数、PCM16 と照合。確定ケースの個別再生ではカウンタを使わない。 |
| ② リサンプリング | 生成時の採否と再生で同じ明示的な Kaiser フィルタ、全体変換、長さ補正、区間抽出を使う。 | 44.1/48/96 kHz の実素材を含めて公式の変換値と WAV を照合。旧 manifest の波形ハッシュも照合。 |
| ③ 再開後選定 | 同じデータ版・検証条件で各祖先の再開点までをたどり、損失の上位 5 点を平均。5 点未満は最良 1 点。 | 5 候補ある子・分岐・同点・NaN・同じ epoch の再検証・旧 Store での実 export。 |
| ④ 検証集合 | 発話 ID の辞書順で 90% / 10% に分割。標準は全 36,000 件。末尾 36,000 件から固定 seed で 3,600 件を非復元抽出。 | manifest と Store のデータ版を別々に照合し、他方の検証集合への継続・評価を拒否。 |
| ⑤ Hann 窓 | FFT と逆 FFT の入力と同じデバイス・実数型で周期 Hann を生成。 | CPU/CUDA それぞれで公式の全 256 係数と実際の引数を照合。 |
| ⑥ 反射・決定性 | torch の center/reflect をモデルと損失で使用。TF-Locoformer の実行で cuDNN の決定性を有効、benchmark と全体の決定性要求を無効にする。 | CUDA 上で演算と有効フラグを観測。 |
| ⑦ 検証集約 | チャンクを元の論理 rank順に戻し、FP32 のステップ集約後、公開 Python 3.10 Reporter 相当の順序・重みで平均する。この値を LR・早期終了・export に使う。 | 同じ損失列で 4 rank の公式実行と比較。1/2/4 物理 rank の再配置も比較。 |
| ⑧ 極小分散 | 正の標本標準偏差をそのまま使用する。ゼロ・非有限にも同じ正規化を適用する。 | CPU・A100 の境界入力で中間量、出力、勾配を照合。 |
| ⑨ 非有限値 | grad norm が非有限のバッチはモデル更新とバッチ単位の LR 進行を飛ばす。データ使用、棄却件数、停止理由を記録する。検証は rank 集約後に指標ごとの有効ステップで判定する。 | 実 Trainer、warmup・plateau、全更新無効、有限指標だけ残る例、Store の再評価と照合。 |
| ⑩ 再試行 | 50 回は一方の信号構築中のクリップ棄却の上限。noise の作り直しでは採用済み clean を保持。合成後にクリップした場合は両信号から再試行する。 | 50 回棄却を強制するケース、実データの活動率棄却と合成後の再試行。 |
| ⑪ 乱数 | 親で Python seed 3 を用い clean・noise の順にシャッフル。NumPy seed 2 の状態を fork で継承し、各ワーカーが連続して消費する。 | fork と循環の回帰試験、1 ワーカーの公式対照、全件生成のメタデータ。 |
| ⑫ GPU 精度 | 学習・評価を FP32、AMP 無効、行列・cuDNN 畳み込みとも TF32 無効で実行。 | A100 と RTX 3090 で前向き計算中の dtype と実効設定を取得し、同じ条件で公式と短期比較。 |

## 利用方法

リポジトリ直下で `source .venvs/speech-v0/bin/activate` を実行し、使う検証条件に対応する列から設定を選ぶ。各 start は新しい学習を開始する。

| 操作 | 全 36,000 件（既定） | 固定 3,600 件 |
|---|---|---|
| 開始設定 | [train.yaml](../../configs/grad_match/tf_locoformer/v1/train.yaml) | [train_subset.yaml](../../configs/grad_match/tf_locoformer/v1/train_subset.yaml) |
| 評価設定 | [evaluate.yaml](../../configs/grad_match/tf_locoformer/v1/evaluate.yaml) | [evaluate_subset.yaml](../../configs/grad_match/tf_locoformer/v1/evaluate_subset.yaml) |

```sh
cfg=configs/grad_match/tf_locoformer/v1
CUDA_VISIBLE_DEVICES=0 automl start --config "$cfg/train.yaml" --request-id "$(python -c 'import uuid; print(uuid.uuid4())')"
```

3,600 件で開始するコマンドは次のとおり。

```sh
CUDA_VISIBLE_DEVICES=0 automl start --config "$cfg/train_subset.yaml" --request-id "$(python -c 'import uuid; print(uuid.uuid4())')"
```

再開は `Store.start` に元の `origin_run_id`、`link_kind="continuation"` と `link_checkpoint_id` を指定する。元のソース・部品設定・外部データ宣言を Store から取り出す実行例があり、途中の保存点も選べる。各検証集合の独立評価は上記 evaluate 設定に `evaluation_input={"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id}` を渡して起動する。元と違う集合で別の学習を始める場合は `initialization` を選ぶ。例に必要な環境構築と完全なコマンドは手法の手順書にある。 [準備と起動](../../src/methods/grad_match/tf_locoformer/v1/README.md#準備)・[再開](../../src/methods/grad_match/tf_locoformer/v1/README.md#再開)・[評価と export](../../src/methods/grad_match/tf_locoformer/v1/README.md#検証と重みの取り出し)

```sh
python -m methods.grad_match.tf_locoformer.v1.export \
  --store data/store --run-id "$run_id" --output tf_locoformer_dns.pt
```

## 比較の範囲

- **許容 A**。固定する前の並列生成では、共有カーソルを取得した順で各ワーカーの割当が変わる。1 ワーカーの照合では乱数列もそろえ、規則と実現値を個別に確認した。
- **許容 B**。確定レシピからのメモリ内再生は PCM16 の公式 WAV と照合した。少数 GPU でも同じチャンクが同じ更新に寄与し、検証では論理 rank の順序を復元する。
- **許容 C**。CUDA 後退演算と勾配の集約順について、前述の同型・同条件の公式反復と原因別切替で短期差を確認した。CPU と GPU の rank 集約でも加算順による差がある。観測した入力で公式と automl を同じデバイスで比較するとステップごとに一致した。 [同じ入力列での加算順の検査](../../data/mock/work/tf-locoformer-validation-alignment-20261209/compare-builtin-reductions.log)
- **今回の検証条件**。全 36,000 件が標準で、明示設定では seed `20261209` の 3,600 件。公開重みの `cv_synthetic_small` の件数・選抜規則、著者の実際のワーカー数・起動方式・生成波形は未確認。Turing 世代の公開条件に合わせて両 TF32 を無効にした。実測に使用した GPU は A100 と RTX 3090。
- **性能**。実波形の短期学習・再開と、全件規模の iterator・集約を検証した。全件の最終モデル推論、フル再学習、複数 seed の最終性能比較は実施していない。今回の損失や時間を最終スコア・学習全体の所要時間へ外挿していない。

## テストと作業差分

確定 manifest と 4 つの設定を配置した状態で、`ampere` の CPU 環境から `.venvs/speech-cpu/bin/python -m pytest -q -rs tests/methods/grad_match/tf_locoformer` を実行し、73 件すべて通過した（357.81 秒）。実 DNS 音源を指定し、テスト用データ・キャッシュは `data/mock/` を使用した。途中の学習統合試験では共有ストレージ負荷が高いホストで 4 件が待機期限に達した。テスト側の待機時間を 45 秒から 180 秒へ延長し、`ampere` で統合試験 5 件、その後に上記の対象試験全件が通過した。GPU の実演算比較は別途、前述の CUDA 環境で実行した。 [最終テスト結果](../../data/mock/work/tf-locoformer-alignment-20261209/pytest-final.log)・[テストの実行条件](../../data/mock/work/tf-locoformer-alignment-20261209/final_tests.sh)・[途中の待機期限](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/pytest-training-initial.log)・[統合試験の再実行](../../data/mock/work/tf-locoformer-store-verification-3LfFHZaS/pytest-training-ampere.log)

開始時・終了時の HEAD はともに `7c34cc01f73ed34dc61d7d02d9c55505c55d1c8c`（`main`）。既追跡ファイルは 18 件変更。新規の 38 ファイルは、固定レシピ 27、サブセット設定 2、手法の実装 3、テスト 5、本報告 1。開始前からあった未追跡の監査報告を含めると未追跡は 39 ファイル。受理候補と Store はプロジェクトの `data/` 配下にある。旧 manifest と元の監査報告のハッシュを再確認した。コミット・push は行っていない。`git diff --check` は通過した。 [開始時の状態](../../data/mock/work/tf-locoformer-alignment-20261209/start-state.txt)・[終了時の差分一覧](../../data/mock/work/tf-locoformer-alignment-20261209/end-status.txt)・[既追跡ファイルの差分](../../data/mock/work/tf-locoformer-alignment-20261209/tracked-changes.patch)・[未追跡ファイルの SHA-256](../../data/mock/work/tf-locoformer-alignment-20261209/untracked-sha256.txt)
