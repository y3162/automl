# TF-Locoformer v1 の DNS 音声強調

16 kHz のモノラル混合音声から、1 話者の dry clean 音声を推定する。セパレータは MERL 版 v1.1.0（`7a61546`）、データの分割と学習・検証の処理は ESPnet（`90eed8e`）を参照する。素材の合成規則は Microsoft DNS-Challenge（`70f1928`）に基づく。 [学習設定](../../../../../configs/grad_match/tf_locoformer/v1/train.yaml)・[ライセンス](LICENSE)

ESPnet の手順に従い、合成した 30 秒の音声 360,000 件を発話 ID の辞書順に並べ、先頭 90% を学習（2,700 時間）、末尾 10% を検証候補（300 時間）とする。MERL の公開重みは縮小版 `cv_synthetic_small` で検証しており、その件数と選択規則は公開設定からは特定できない。[ESPnet の分割処理](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/egs2/dns_ins20/enh1/local/dns_data_prep.sh#L59-L77)・[MERL の学習設定](https://github.com/merlresearch/tf-locoformer/blob/7a615460d347ff7334a13dbb831d16280da72cdc/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/config.yaml#L111-L117)

標準設定は検証全 36,000 件を使う。固定 3,600 件版は、検証全件からシード `20261209` の `random.Random.sample` で重複なしに抽出したケースを検証全件版と同じ順に並べる。3,600 件は検証集合の 10%、全合成データの 1% に当たる。両版で学習 324,000 件は共通で、検証集合ごとに別のデータ版を Store へ登録する。 [全件版のマニフェスト](../../../../../recipes/dns2020_tf_locoformer/manifest.json)・[3,600 件版のマニフェスト](../../../../../recipes/dns2020_tf_locoformer/manifest_subset.json)

## 準備

プロジェクトのルートで操作する。turing と ampere の共有チェックアウトには CUDA 用の `.venvs/speech-v0` がある。

```sh
source .venvs/speech-v0/bin/activate
```

環境を新設する場合は Python 3.12 の仮想環境を用意する。検証に使った GPU 環境は PyTorch 2.6.0 の CUDA 12.4 ビルドである。

```sh
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[tf-locoformer]'
```

レシピは `recipes/dns2020_tf_locoformer/` にまとめた。`train/` と `valid/` 内の JSON 配列はケースを順に保持する。`case_id` は受理済み候補の ID、`snr_db` と `target_level_dbfs` は合成時の SNR と目標音量である。`speech` と `noise` は連結する区間を順番に並べる。`[音源番号, 開始サンプル, 長さ]` は 16 kHz へ変換した後の区間を表し、単独の正整数はその長さの無音を表す。音源番号は音声・雑音のそれぞれの一覧で 0 から数える。非 16 kHz の素材には生成と再生の両方で `kaiser_best` を使う。

音源一覧は素材の相対パスと SHA-256 を記録する。元のサンプリング周波数はハッシュ照合済みの WAV ヘッダーから読む。マニフェストは候補の生成条件、レンダラー、出力周波数、教師音声、音源一覧の SHA-256、分割ごとのファイル順・件数・SHA-256 を記録する。実行設定はマニフェストのパスと SHA-256 を固定し、Store はこれらのテキストを固定ソースに取り込む。 [音源一覧](../../../../../recipes/dns2020_tf_locoformer/sources.json)

配布レシピの更新前に作った保存点を使う場合は、その実行の固定ソースとデータ設定から当時のレシピを復元する。

新たな候補を生成するには `generate_candidates` に DNS2020 と素材一覧を指定する。clean と noise それぞれのシャッフル済み一覧を全ワーカーで共有し、棄却された読み出しでも位置を進める。`fork` で開始したワーカーには親の NumPy 乱数状態を引き継ぐ。生成時に採否を判定し、受理したケースの実現値を `accepted.jsonl` に記録する。下は今回採用したワーカー数とシードで、別の出力先へ生成する例である。並列ワーカーへの素材の割り当ては実行ごとに変わり得る。

```sh
python -m methods.grad_match.tf_locoformer.v1.generate_candidates \
  data/corpora/dns_challenge_2020 data/work/dns2020_tf_locoformer_candidates_v2 \
  --source-catalog data/corpora/dns2020_tf_locoformer_candidates_v2/sources.json \
  --count 360000 --workers 96 --numpy-seed 2 --shuffle-seed 3
```

固定レシピを再構成するには候補 JSONL を指定する。下のコマンドは候補と同じディレクトリにある音源一覧と生成記録を読み、指定先に学習・検証のケースと二つのマニフェストを書き出す。

```sh
python -m methods.grad_match.tf_locoformer.v1.prepare_recipes \
  data/corpora/dns2020_tf_locoformer_candidates_v2/accepted.jsonl data/work/dns2020_tf_locoformer
```

固定レシピを使った学習と検証では `datasets/clean` と `datasets/noise` を含む DNS2020 の元音源を読み、ケースの素材・区間・SNR・音量から 30 秒の混合音声と教師音声をメモリ上で復元する。別のチェックアウトでは `.env` に元音源の場所を設定する。固定レシピを再構成する場合は、共有環境の `data/corpora/dns2020_tf_locoformer_candidates_v2/` も用意する。

```sh
CORPUS_DNS2020=/path/to/DNS2020
```

初回はプロジェクト共通のセットアップで元音源へのリンクと索引を準備する。学習・評価ともに `external_corpora` の `dns_challenge_2020` を使う。[コーパスの準備手順](../../../../../docs/90_operations_and_maintenance/02_make_and_scripts.md#音声コーパスの準備)

```sh
make setup-data CORPUS=dns_challenge_2020 VENV="$VIRTUAL_ENV"
```

## 1 台のサーバーで学習する

検証集合に対応する設定を選ぶ。`dataset.settings.recipe_path` と `recipe_sha256` を組にして指定する。

| 検証集合 | 学習設定 | 評価設定 |
| --- | --- | --- |
| 全 36,000 件（標準） | [train.yaml](../../../../../configs/grad_match/tf_locoformer/v1/train.yaml) | [evaluate.yaml](../../../../../configs/grad_match/tf_locoformer/v1/evaluate.yaml) |
| 固定 3,600 件 | [train_subset.yaml](../../../../../configs/grad_match/tf_locoformer/v1/train_subset.yaml) | [evaluate_subset.yaml](../../../../../configs/grad_match/tf_locoformer/v1/evaluate_subset.yaml) |

全件版を単一 GPU で開始する例。3,600 件版では `--config` のファイル名を `train_subset.yaml` にする。開始時に表示される `run_id` で進捗と保存点を参照できる。

```sh
CUDA_VISIBLE_DEVICES=0 automl start \
  --config configs/grad_match/tf_locoformer/v1/train.yaml \
  --request-id "$(python -c 'from uuid import uuid4; print(uuid4())')"
```

2 GPU の例。Trainer が指定された GPU に DDP のプロセスを起動する。各ワーカーに設定済みの CPU モデルと Transform を複製するため、DDP で使う部品はプロセス間でシリアライズできる実装を選ぶ。4 GPU の場合は `CUDA_VISIBLE_DEVICES=0,1,2,3` と `world_size=4` に変更する。

```sh
CUDA_VISIBLE_DEVICES=0,1 python - <<'PY'
from pathlib import Path
from uuid import uuid4

from automl.experiment import Store, load_start_config

config = load_start_config("configs/grad_match/tf_locoformer/v1/train.yaml")
trainer = next(part["settings"] for part in config["components"] if part["name"] == "trainer")
trainer.update(world_size=2)
result = Store("data/store").start(request_id=uuid4().hex, project_root=Path.cwd(), **config)
print(result.payload)
PY
```

既定の 1 更新には 4 秒のチャンクを 4 個使う。`dataset.settings.recipe_world_size: 4` は参照レシピのデータ分割数である。各分割から選ぶ音源とチャンク順を固定し、`trainer.settings.world_size` で実際の GPU 数を選ぶ。`micro_batch_size: 1` の場合、GPU ごとの勾配累積回数は 1 GPU で 4 回、2 GPU で 2 回、4 GPU で 1 回になる。浮動小数点の勾配加算順序はデバイス構成に依存する。16 GiB の GPU でも学習できるよう、既定でブロック単位の活性化チェックポイントを有効にしている。

Dataset は各ケースの混合音声と教師音声を復元する。サンプラーが開始・終了サンプルを選び、Trainer が `transform` に指定した `DNSChunkTransform` を使って両波形から同じ区間を切り出す。学習時の区間は使用記録、検証時の区間はケースごとの測定に残る。切り出し自体は乱数を消費しない。

変換を差し替える場合は、音声ペア・予定区間・設定から結果が決まる、状態を持たない部品を使う。部品は実効設定を `settings` に持ち、`apply(pair, reproduction={"start": start, "stop": stop})` から波形ペアと実際の適用条件を `TransformResult` で返す。使用記録の `conditions.start` と `conditions.stop` はサンプラーが選んだ半開区間を示す。同じデータ版のケースに `conditions.transform.conditions` を渡して、その回の変換を再適用できる。検証でも各測定の `chunks` に同じ形式で記録する。変換部品の指定がない旧設定は元の半開区間で両波形を切り出す。

学習は 6 層・埋め込み幅 128・4 ヘッドのモデルを Xavier uniform で初期化し、時間領域と 4 解像度の振幅スペクトルに対する L1 損失を AdamW で最小化する。公開設定に対応して 1 エポックに 14,000 バッチを処理し、勾配ノルムがすべて有限なら 14,000 回更新する。FFN 残差係数は 1 である。

FP32 で計算し、AMP と matmul・cuDNN の TF32 を無効にする。`trainer.settings.deterministic: true` は cuDNN の決定性を有効にする。cuDNN の benchmark と PyTorch の全演算への決定性要求は無効にする。初回更新の学習率は 0.001 で、4,000 ステップの warmup は更新に成功するたびに 1 ステップ進む。選んだ検証集合の損失を ReduceLROnPlateau と早期終了に使う。上限は 150 エポック。短い動作確認には `trainer.settings.max_steps: 1` を指定すると、成功した更新 1 回で止まる。

勾配ノルムが非有限のバッチでは、データの使用を記録して次のバッチへ進む。オプティマイザーの更新と更新単位のスケジューラ進行は飛ばし、`train_skipped/<epoch>/<batch>` に理由を残す。1 エポックの全バッチで勾配ノルムが非有限なら、そのエポックの処理後に停止する。

## 再開

継続元の `run_id` と、そこに属する継続用の `checkpoint_id` を使う。保存点は `automl read --read-only --record checkpoints --run-id "$run_id"` で確認できる。下の例は元の実行から部品設定、外部コーパスの宣言、固定ソースを取り出して、同じデータ版と検証集合を引き継ぐ。元の実行と同じ依存環境、デバイス種別・rank 数で実行する。`max_steps` と `max_epochs` は通算の上限である。

```sh
python - "$run_id" "$checkpoint_id" <<'PY'
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from automl.experiment import Store

origin_run_id, checkpoint_id = map(int, sys.argv[1:])
root = Path.cwd()
work = root / "data/work"
work.mkdir(parents=True, exist_ok=True)
store = Store(root / "data/store")
record = store.read(record="run", run_id=origin_run_id)
run = record.payload
components = [{key: part[key] for key in ("name", "role", "class_name", "settings")}
              for part in run["components"]]
with TemporaryDirectory(dir=work, prefix="tf-locoformer-resume-") as directory:
    project = Path(directory)
    with ZipFile(BytesIO(record.blobs[run["source_digest"]])) as source:
        source.extractall(project)
    for corpus in run["external_corpora"]:
        link = project / corpus["path"]
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((root / corpus["path"]).resolve(strict=True), target_is_directory=True)
    result = store.start(
        request_id=uuid4().hex, project_root=project, plan=run["plan"], components=components,
        external_corpora=run["external_corpora"], origin_run_id=origin_run_id,
        link_kind="continuation", link_checkpoint_id=checkpoint_id,
    )
print(result.payload)
PY
```

検証集合を変えて保存点の重みから新しい学習を始める場合は、`link_kind="initialization"` と `initialization_inputs=[{"component_name": "model", "checkpoint_id": checkpoint_id}]` を指定する。新しい学習設定のデータ版を使い、検証順位はその学習で記録した損失から決める。

## 検証と重みの取り出し

各エポックの学習後、保存点に対応する検証チャンクの平均損失と SI-SNR（dB）を記録する。物理デバイス数にかかわらず、論理 4 rank で組み合わせたチャンクを step ごとに集約し、ESPnet Reporter に対応する手順でエポックの値を求める。SI-SNR は ESPnet の DNS 設定と同じく、`fast_bss_eval` で平均を引き、`eps=1e-7` に対応する約 ±70 dB の範囲で計算する。学習損失での重みは 0 である。実行 ID を `run_id` に設定して確認する。 [ESPnet の SI-SNR](https://github.com/espnet/espnet/blob/90eed8e53498e7af682bc6ff39d9067ae440d6a4/espnet2/enh/loss/criterions/time_domain.py#L250-L280)

```sh
automl status --read-only --run-id "$run_id"
automl read --read-only --record checkpoints --run-id "$run_id"
automl read --read-only --record evaluations --run-id "$run_id"
```

同じ保存点の検証を独立の実行として再現するには、上の評価一覧で確認した `input_checkpoint_id` を `checkpoint_id` に設定する。評価には学習時と同じモデル・データ・変換の設定を使う。下の `eval_config` は全件版の例で、3,600 件版なら `evaluate_subset.yaml` を選ぶ。評価は保存点のエポックと論理 rank ごとのチャンク計画を復元し、1 台のデバイスで測定する。既定は学習時と同じデバイス種別である。

```sh
eval_config=configs/grad_match/tf_locoformer/v1/evaluate.yaml
python - "$checkpoint_id" "$eval_config" <<'PY'
import sys
from pathlib import Path
from uuid import uuid4

from automl.experiment import Store, load_start_config

config = load_start_config(sys.argv[2])
config["evaluation_input"] = {"input_kind": "checkpoint", "input_checkpoint_id": int(sys.argv[1])}
store = Store("data/store")
run_id = store.start(request_id=uuid4().hex, project_root=Path.cwd(), **config).payload["run_id"]
print("evaluation run_id", run_id, flush=True)
print(store.wait(request_id=uuid4().hex, run_id=run_id).payload["state"])
for row in store.read(record="evaluations", run_id=run_id).payload["evaluations"]:
    result = store.read(record="aggregates", evaluation_id=row["evaluation_id"])
    for aggregate in result.payload["aggregates"]:
        print(row["evaluation_id"], row["input_checkpoint_id"], aggregate["value"])
PY
```

評価デバイスは `evaluator.settings.device`（`cpu` または `cuda`）で選べる。デバイスを変えた場合は、その条件での再測定になる。同じ実行で複数の評価部品の結果を個別に残すときは、各 `settings.ordinal` に異なる整数を指定する。学習中の検証は 1 以上のエポック番号を使い、評価部品の既定値は 0 である。

旧保存点の検証を当時の集約方式で再現するには、再開例と同じ手順で固定ソースと外部コーパスのリンクを用意する。同じ設定で再計測した過去の評価 run があれば、その `record="run"` から評価部品を含む `components` と `external_corpora` を取得できる。学習 run の設定から組み立てる場合は `dataset`・`model`・`transform` を保存点の設定から取得し、凍結したソースの `TFLocoformerEvaluator` を追加する。復元した `project` を `project_root` として、`plan="evaluate"` と `evaluation_input={"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id}` を渡す。

学習済みの重みは、指定した実行と、その継続経路にある検証済み保存点から選ぶ。継続元の候補範囲は再開に使った保存点までで、検証損失の上位 5 点の重みを算術平均する。検証済みの候補が 1〜4 件なら最良点を使う。等しい損失では先のエポックを優先する。重みは `TFLocoformerModel(settings).network.load_state_dict(...)` で読み込み、`.eval()` で形状 `[batch, samples]` の波形を強調できる。

```sh
python -m methods.grad_match.tf_locoformer.v1.export \
  --store data/store --run-id "$run_id" --output tf_locoformer_dns.pt
```

`train_then_evaluate` の `final_evaluators` は、その実行で作成した単一保存点を測定する。継続全体の最良単一点を再評価するには、`selected_checkpoints` で `checkpoint_id` を取得し、上の独立評価コマンドに渡す。

```sh
checkpoint_id=$(python - "$run_id" <<'PY'
import sys

from automl.experiment import Store
from methods.grad_match.tf_locoformer.v1.export import selected_checkpoints

store = Store("data/store", read_only=True)
print(selected_checkpoints(store, int(sys.argv[1]), nbest=1)[0])
PY
)
```

## 再現テスト

`tf-locoformer` の依存パッケージと pytest が入った環境で次を実行する。上のデータ配置を使って、固定ケースの波形とチャンク順、小型モデルの出力・勾配、CPU 上の 2 ランクでの学習再開を照合する。

```sh
TF_LOCOFORMER_TEST_DNS_CORPUS="$PWD/data/corpora/dns_challenge_2020" \
OMP_NUM_THREADS=1 python -m pytest -q tests/methods/grad_match/tf_locoformer
```
