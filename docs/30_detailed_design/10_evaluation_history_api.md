# 評価履歴の参照API（SS）

Experimentの公開APIから、実行IDを起点に評価を探し、その測定結果、集計値、判断の根拠をたどる。実行全体のイベントや成果物は `history(run)` で参照する。[Experimentの公開インターフェース](01_experiment_api.md)・[Evaluatorの詳細設計](09_evaluator.md)

## 評価を探す

| 操作 | 取得できる内容 |
|---|---|
| `list_evaluations(run_id, *, limit, cursor=None)` | その実行に登録した評価を登録順に返す。各項目に評価ID、状態、評価対象への参照を含む。読み出し中は対象範囲と各評価の状態を初回時点に固定する |
| `get_evaluation(run_id, evaluation_id)` | 評価対象、実際に適用した条件、現在の状態、終了した場合の理由、完了条件の判定、測定件数、元の評価への参照。準備中に失敗した場合は、そこまでに確定した情報と失敗理由を返す |
| `read_evaluation_predictions(run_id, evaluation_id)` | 予測による評価で実際に使った入力のバイト列。正本に保持した内容を検証して返す |
| `list_derived_evaluations(run_id, evaluation_id, *, relation=None, limit, cursor=None)` | 同じプロジェクトの実行をまたぎ、指定評価を直接の続行元・訂正元・再集計元とする評価を返す。`relation` で種類を絞れる。E1をE2、E2をE3で訂正した場合、E1からはE2を、E2からはE3を取得する |

個々の評価は、入力を準備する前に評価 ID と入力の予約を登録する。失敗の段階は `failure_phase` の `preparation` または `measurement` で参照できる。保存済み測定の再集計は、試算した値を参照用に保存するときに評価 ID を登録する。学習の中断により後続評価を始めなかった場合は実行履歴に `skipped` と理由を記録する。

`get_evaluation` の `planned` は受付時に確定する。`measurement` は準備中には `null` で、測定開始時に `input_kind` と、該当する場合は実際の入力の `input_artifact` を記録する。

`fixed_versions` は実行から引き継いだ版と評価の依頼時に部品に明示した版、`opened_versions` は各部品で最後に開いた版である。`dataset_events` は評価内の版・分割の利用とタスクが事前に記録した測定対象を順番に返す。実際の測定対象は `read_results` の `target`、再集計に採用した入力は `read_aggregate_inputs` から特定する。予測成果物を使う場合は `prediction_origin` に生成元の実行・成果物と、該当する場合は生成時の評価を返す。各評価の終了時点と予測を公開した時点を境界にするため、後で診断ログや判断を追記しても結果の由来を保持できる。

MLflow の `automl/lineage.json` の `evaluations` も同じ境界を使う。各項目の `measured_targets` に公開済み測定の結果IDと対象、`aggregate_inputs` に集計ごとの直接の入力参照が入る。[MLflow と実験履歴](../20_basic_design/02_history_and_artifacts.md)

`get_evaluation` の `complete` はタスクの判定を表す。未報告は `null`、判定済みで条件未達は `false`、達成は `true` とする。`result_count` はその評価 ID で新たに確定した測定件数で、再送は一度だけ、実際の再測定は測定ごとに数える。処理件数や予定件数などの進捗はタスクが任意で添えられる。

元の評価への参照は、関係の種類（続行・訂正・再集計）、元の実行ID、元の評価IDの組で返す。訂正では理由を含め、複数の評価を再集計した場合は各入力評価を示す。逆に、元の評価から `list_derived_evaluations` を呼ぶと、各項目に派生先の実行IDと評価IDが返る。後日別の実行で保存した訂正版も、この組で取得できる。

## 測定結果を読む

| 操作 | 応答 |
|---|---|
| `read_results(run_id, evaluation_id, *, limit, cursor=None, after=None)` | その評価が測定した結果を確定順に `results` として返す。`next_cursor` と、読み出し開始時点の `evaluation_state` を含む。同時に確定した複数件の順序も保存時に固定する |
| `get_result(run_id, evaluation_id, result_id)` | 一覧の1件と同じ形式で指定結果を返す。その評価に存在しなければ `not_found` |

一件の共通項目は、評価内で一意な `result_id`、測定対象の `target`、測定値の `value` とする。後二者の内部形式はタスクが決める。同じ `target` を再び測定した場合、各測定に異なる ID を使う。評価時に処理を適用した結果では、`transform_stages` から実際の段と条件を取得できる。

E1の60件に続きE2で40件を新たに測定したとき、E2の一覧と `result_count` に含むのは40件である。100件分の集計に採用した結果は、集計IDから両方の評価をたどる。保存済みの測定だけを再集計した評価は、測定0件で集計値を持てる。

## 分割取得と差分取得

一覧の初回は、その時点で確定している範囲から最大 `limit` 件を返す。続きがある場合の `next_cursor` は中身を解釈せず次の要求の `cursor` に渡す。末尾では `next_cursor=None` を返す。進行中の評価でも同じ規則を使うため、評価状態は `evaluation_state` で確認する。

- **同じ読み出しを続ける場合**。カーソルは操作の種類、対象の実行・評価・集計などのID、絞り込み条件、初回の確定範囲と返却する状態、読み取り位置に対応する。同じカーソルと件数で再取得すると、同じ順序で同じ項目が返る。`limit` は途中で変更できる。
- **既知の位置から新しく読む場合**。`read_results` の `after` に同じ評価内の既知の `result_id` を指定すると、その測定の直後から、新しい範囲と評価状態で読み始める。ページ途中で処理を止めた場合にも、前回の末尾以降の増分だけを取得する場合にも使える。`cursor` と `after` を両方省略すれば先頭から読む。
- **セッションと移行**。カーソルは最初のプロセスやDB接続が終了しても使える。同じプロジェクト全体を正規の手順で移行して対象履歴を復元した場合も、移行元に接続せず、保存しておいたカーソルで元の範囲・状態・位置から続けられる。内部形式とDBでの実現方法は実装が選ぶ。[プロジェクト共通要件](../10_requirements/00_project_requirements.md#別の作業ディレクトリでの実験履歴の復元)

たとえば60件が確定した時点で20件を取得し、その後75件で評価が終了したとする。そのカーソルに `limit=5` を指定すれば、21～25件目と初回時点の評価状態が返る。その読み出しは60件目で終わる。60件目の結果IDを `after` に指定して新しく読めば、追加15件と終了後の評価状態が返る。

| 指定または状況 | 扱い |
|---|---|
| 既存の評価に確定結果が0件、または有効な `after` の後に結果が0件 | 成功。`results=[]`、`next_cursor=None` と読み出し開始時点の評価状態を返す |
| 指定した実行・評価、または評価内で指定した結果IDが見つからない | `not_found` と該当する対象を返す |
| カーソルの操作・対象・絞り込み条件が一致しない、または `cursor` と `after` を同時指定した | `invalid_request` と指定の不一致の理由を返す |
| `limit` が正の整数でない、またはプロジェクトが設けた上限を超える | `invalid_request`。上限超過では許容上限を示す。同じカーソルで件数を変えて再試行できる |

## 集計値と入力をたどる

| 操作 | 取得できる内容 |
|---|---|
| `list_aggregates(run_id, evaluation_id, *, limit, cursor=None)` | 初回時点で公開済みの集計を公開順に返す。各項目に評価内で一意な `aggregate_id`、集計条件、暫定値かどうかを含む。IDの形式はタスクが定める |
| `get_aggregate(run_id, evaluation_id, aggregate_id)` | 指定した集計値、適用した条件、暫定値かどうか |
| `read_aggregate_inputs(run_id, evaluation_id, aggregate_id, *, limit, cursor=None)` | 実際の計算に直接使った入力への参照。入力が多くても分割して取得できる |

測定を使った入力には種類と `(run_id, evaluation_id, result_id)`、公開済み集計を使った入力には種類と `(run_id, evaluation_id, aggregate_id)` を返す。たとえば各foldの正解率を等しく平均した場合、直接の入力は各foldの集計で、その参照先から個々の測定をたどれる。タスクは入力ごとの役割や重みを任意で添えられる。全入力で共通する条件は集計全体に記録できる。

全対象の集計と部分集合の集計を公開した場合は、それぞれの集計 ID から使用した入力を取得できる。途中の暫定集計と最終集計にも別々の集計 ID を付ける。[集計の公開と再送](09_evaluator.md#集計の公開と再送)

## 判断と集計の逆引き

`record_decision` の `evidence` は順序付きの根拠一覧である。各項目には非空の `role` と `run_id` を指定し、評価まで指す場合は `evaluation_id`、集計まで指す場合はさらに `aggregate_id` を添える。複数の根拠と役割を判断本文と一括で保存する。従来の位置引数で指定した評価と `aggregate_id` も根拠になる。最終集計の公開後も、判断に使った暫定集計を同じ参照から辿れる。

同一 `request_id` では、本文、根拠の参照、役割、順序、後続実行、訂正元などが同じときに元の判断を返す。食い違う場合は `invalid_request` とする。判断を訂正する場合は、新しい判断に元の判断 ID を `corrects` で指定する。元の内容、根拠、枝との関係を維持する。

`list_decisions(run_id, evaluation_id=None, *, aggregate_id=None, limit, cursor=None)` は、指定した実行、評価または集計を根拠に含む判断を分割取得する。`aggregate_id` には評価 ID も指定する。各結果から判断 ID、本文と根拠一覧を取得できる。同じ判断に根拠が複数該当しても一件を返す。CLI は `list-decisions RUN --limit N [--evaluation-id ID] [--aggregate-id ID] [--cursor CURSOR]` を使う。

`list_uses(run_id, evaluation_id, *, result_id=None, aggregate_id=None, limit, cursor=None)` に、指定した評価内の測定IDまたは集計IDを一つ渡す。両方指定した場合と、いずれも省略した場合は `invalid_request`、指定した対象が見つからない場合は `not_found` を返す。対象が存在し、直接の利用先がなければ空の一覧を返す。

同じプロジェクト内で、測定からは直接使った集計を、集計からは直接使った集計・判断を返す。各項目には利用先の `run_id`、`evaluation_id` と、集計なら `kind=aggregate` と `aggregate_id`、判断なら `kind=decision` と `decision_id` が入る。分割取得には共通のカーソル規則を使う。

たとえば、別の実行で測定M1を集計A1に使い、A1で判断D1を行うと、M1の利用先はA1、A1の利用先はD1となる。同じ測定が一つの集計で3回使われても、逆引きで返す利用先は1件である。3回分の使用とその役割・重みは `read_aggregate_inputs` で確認できる。
