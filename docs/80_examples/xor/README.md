# XOR のモデル比較

TinyMLP と、2 入力の積を特徴にするロジスティック回帰を比較する。配布 CSV の分割は訓練 320 件、学習中の検証 96 件、テスト 96 件である。[入力 CSV](../../../configs/examples/xor/samples.csv)・[TinyMLP の設定](../../../configs/examples/xor/train.yaml)・[積特徴モデルの設定](../../../configs/examples/xor/product_target.yaml)

## 固定データ版

`CsvDataset` の `path` はプロジェクト相対の CSV パスで、`sha256` を指定するとその版を選べる。登録した CSV は正本の `inputs/<sha256>` に保持し、版の登録は `datasets/xor/csv.sqlite3` に残す。元の設定パスを移動したあとも、正本から同じ版を開ける。インラインの入力は確定設定と版のカタログに保持する。

CSV のサンプル ID を 128 で割った余りが 0〜79 なら `train`、80〜103 なら `validation`、104〜127 なら `test` に入る。各分割の列挙順は CSV の行順である。`open_version()` は正本の CSV から版オブジェクト専用の検索表をメモリに作る。`get_sample()` と `iter_samples()` は取得したバイトの SHA-256 を検証し、同じバイトから入力とラベルを読む。次の取得では改めて検証し、正本の内容が版と一致しなければエラーを返す。

XOR の生成サンプルはキー順の JSON と改行に正規化して照合する。レシピだけの登録には `expected_sha256` が必要である。Transform を使うレシピでは、`apply_stage()` から得た段を順に `stages` に格納する。最初の段は元の版とサンプルを参照し、残りの段は元のサンプルまたは先行段の出力を参照する。XOR は同じ固定ソースに含まれる段を受け付け、そのソースで再適用して比較基準と照合する。後から再生成した値は `verify_generated(sample_id, regenerated)` で照合できる。

生成サンプルを使った Trainer は `sample_ids` に生成 ID を入れ、たとえば `generated={0: "dataset"}` で使用内の位置と Dataset Component を指定する。`search_training_usage()` は確定した使用から固定レシピと追加段の数値条件を検索する。検証では同じ元サンプルを二度用い、順序のある処理とスキップを含む入力を移行済み正本から別プロセスで復元する。[実使用の再現試験](../../../tests/examples/xor/test_transform_replay.py)

## 学習からテストまでを再実行する

`make venv-examples` で環境を用意し、プロジェクトルートで以下を実行する。引数は履歴を残す正本のディレクトリで、実行するたびに新しい枝と run を作る。両モデルとも、学習終了時に Trainer が返した具体保存点を追加評価する。評価設定は保存点の生成元にある `evaluator`（`Accuracy`、`split: test`）を継承するため、`start` に評価用 YAML を渡す必要はない。

```sh
.venvs/examples/bin/python - data/store <<'PY'
import sys
from automl.experiment import Experiment

exp = Experiment(sys.argv[1])

def finished(run):
    state = exp.wait(run)
    if state['status'] != 'succeeded':
        raise RuntimeError((run, state['status'], state['stage_reasons']))
    return state

first_targets = None
for config in ('train.yaml', 'product_target.yaml'):
    branch = exp.branch()
    train = exp.start(branch, 'configs/examples/xor/' + config)
    trained = finished(train)
    history = exp.history(train)
    end, = (e['payload']['result'] for e in history['events'] if e['kind'] == 'training_succeeded')
    point, = (a for a in history['artifacts'] if a['id'] == end['checkpoint'])
    assert point['kind'] == 'checkpoint' and point['order'] == end['rounds']

    test = exp.start(branch, evaluate=point['id'])
    finished(test)
    entry, = exp.list_evaluations(test, limit=2)['evaluations']
    eid = entry['evaluation_id']
    evaluation = exp.get_evaluation(test, eid)
    target, result = evaluation['target'], evaluation['result']
    model = trained['config']['components']['model']
    assert (target['source_run'], target['checkpoint_id']) == (train, point['id'])
    assert target['model_source_id'] == trained['source_id'] and target['model_definitions']['model'] == model
    assert evaluation['state'] == 'succeeded' and evaluation['complete'] and result['split'] == 'test'
    assert result['planned_count'] == result['count'] == evaluation['result_count'] == 96
    assert result['failed_count'] == result['excluded_count'] == 0
    assert result['dataset_version'] == trained['dataset_versions']['dataset']
    targets = (result['dataset_version'], result['sample_ids'])
    if first_targets is None:
        first_targets = targets
    assert targets == first_targets and len(set(result['sample_ids'])) == 96
    score = exp.get_aggregate(test, eid, 'accuracy')
    print(model['implementation'], 'train', train, 'checkpoint', point['id'], 'updates', point['order'])
    print('test run', test, 'evaluation', eid, 'dataset', targets[0], 'split', result['split'])
    print('planned', result['planned_count'], 'measured', result['count'], 'complete', evaluation['complete'],
          'failed', result['failed_count'], 'excluded', result['excluded_count'], 'accuracy', score['value'])
PY
```

`train.yaml` は TinyMLP を 100 更新する。`product_target.yaml` は各更新後の検証 Accuracy が 1.0 に達した時点で終了する。上の出力で、実際の終了更新数、両モデルで一致したデータ版とテスト対象、評価 run と evaluation ID を確認できる。

## 保存した予測の評価

`Accuracy` と `ErrorRate` は測定に採用したサンプル ID、予定件数、測定件数、正解数、失敗・除外件数を記録する。予測 JSON のキーはサンプル ID、値は二値の予測である。構文不正や重複 ID は評価エラーになり、対象外の ID は件数を記録する。対象の予測がファイルに欠けている場合、その ID の失敗理由と試行回数を記録する。測定件数が 0 なら指標は `null` で `complete` は `false` になる。

たとえば、配布 CSV の `test` で ID `104` だけが欠け、評価を続行して残りの 95 件すべてが正解した場合、必要件数が 96 なら Accuracy 1.0 は暫定値となり評価は失敗する。`min_count` が 95 なら同じ測定件数で評価は完了する。比較時は指標の値と併せてデータ版と採用 ID を確認できる。

## 過去の掲載値

過去の正本のバックアップ（`project_id=e8fcdc353848802363f92721a5b293c8`）で、TinyMLP は 25 更新ごとの検証で第 50 更新に初めて 96/96 に達し、第 100 更新で終了した。積特徴モデルは第 1 更新で検証 96/96 に達した。以下は各学習 run の終了記録、チェックポイントの状態ファイル、対応するテスト評価の集計 `accuracy` を読み取り専用で照合した結果である。データ版は両方とも `93bb431703b44ab970222d7d12f795ed957d70bf36f4dc333acdc4df794ff526`、テストの対象数・測定数は 96、失敗・除外は 0 だった。

| モデル | 学習 run | 保存点（更新） | テスト run / evaluation | テスト正解数 |
|---|---|---|---|---|
| TinyMLP | `R6e7327b7120a49b88cf31677a309476c` | `C3afde9b3bba945229c52a1c3c3560925`（100） | `R764eccd695eb4f6d9a0c27829973c77e` / `98b58c4e-60ca-43e4-9b8c-84f6b9774d81` | 96/96 |
| ProductLogistic | `Rf93440d1010249f19ed0eb5d50838b0f` | `C84efd164ba5e460281dc6ede35b63c46`（1） | `R6212d10d2ad744a19561b42701e17d4c` / `e16f3f57-4b11-48f5-b1ec-c4a971e1b36c` | 96/96 |

再実行の結果を引用する際は、上の表と区別できるように、その実行で表示された ID を記載する。
