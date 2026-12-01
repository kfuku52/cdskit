# CDSKIT 全体レビュー（2026-12-01）

対象は `master` の `3b5171d` と今回のローカル差分。開始時の追跡対象485ファイルを棚卸しし、Python 275ファイルの構文木と参照、公開CLIとWikiのコマンド例、リポジトリ内の文書リンク、パッケージ定義とCI構成を照合した。入出力、データの同一性、翻訳、モデルキャッシュを重点的に読み、通常系と失敗系を検証した。過去の測定結果やモデルの生物学的精度の再現実験は範囲外。

## 12月2日の対応

- RPS-BLASTの新規マニフェストはバージョン2とし、DB構成ファイルを名前とSHA-256で照合する。旧版の完全な表はオフラインで再利用でき、追加検索が必要なときは候補と参照を全件再検索する。[検索と再利用](../domain-guided-alignment.md)
- 評価の対象ラベルが0件なら `ValueError` とする。ラベルが定義され、陽性例が0件の場合と全件が未観測の場合は従来の指標を維持する。[評価仕様](../localize-scientific-contract.md)
- CLIの並行実行は各出力先に同時に書くプロセスを1つとし、レポートなどの出力名が重なる場合はジョブごとにディレクトリを分ける。[出力先の扱い](../../wiki/Installation-and-dependencies.md#output-file-permissions)
- 下流のGENEGALLEONで、一覧のうちPythonの直接インポート12件とR経由の呼び出し1件を確認した。公開APIは43件とも維持する。残る30件は利用状況が未確認で、廃止の判断には追加の下流調査が必要。
- Biocondaレシピの更新は次の正式タグ `X.Y.0` を対象とし、そのタグの依存メタデータと短いFASTAを使う動作検査を揃えて進める。

12月2日の公開前検証では、macOS arm64・Python 3.12 の `python scripts/check.py all` で2,958件成功、CUDA専用3件スキップ、カバレッジ78.67%。品質検査、依存監査、wheelのインストール検査も通過した。Python 3.11と3.14のコア検査は各2,749件成功、PyYAMLを必要とする各2件がスキップされた。BLAST+ 2.17.0とMAFFT 7.526を使った合成データの検索・マニフェスト照合・バックボーン拡張も確認した。

## 12月1日時点の所見と判断事項

| 項目 | 確認した挙動 | 決めること |
| --- | --- | --- |
| RPS-BLASTのDB識別 | 単一ボリュームでは同じ接頭辞のメモを置くだけで識別情報が変わる。各ファイルの照合に使うのはサイズ・更新時刻で、同じ内容のコピーでも更新時刻が違うと一致しない。分割DBの共有インデックスには出力の上書き保護を追加したが、既存マニフェストの照合対象にはそれらが含まれない場合がある。 | 内容を比較するマニフェストの導入時に、既存マニフェストをいつまで受理するか。大容量DBを再ハッシュするタイミングも決める必要がある。[DB識別](../../cdskit/domain_database.py) |
| 評価ラベルが0件のときのマクロF1 | 1行・0ラベルで再現。マクロF1と観測ラベルのマクロF1がともに `NaN` になり、プロジェクトが使う厳密なJSON出力は失敗する。 | ラベルのない評価を入力エラーにするか、未定義の指標として `null` を返すか。集計APIと既存の結果読み込み側に影響する。[指標の実装](../../cdskit/deeploc_benchmark.py) |
| 同じ出力先への並行書き込み | 複数ファイルの置換・ロールバックは1回の呼び出しの失敗を扱う。同じ組へ別プロセスが同時に書く場合、一般の出力にはライター間の排他がない。新規ディレクトリ出力にも、存在確認とリネームの間に別プロセスが空ディレクトリを作れる区間がある。これはコード上の所見。 | 同じ出力先への並行書き込みをサポートするか。サポートする場合は通常の出力、複数ファイル、ディレクトリで排他と公開の単位を決める。[複数ファイル](../../cdskit/atomicio.py)・[ディレクトリ](../../cdskit/output_bundle.py) |
| リポジトリ内から直接参照されない公開関数 | 例えば `label.replace_record_id`、`label.clip_record_id`、`util.records2array` は定義以外の参照が見当たらない。下流のPythonコードはこの調査範囲外。 | 廃止するものがあれば、外部利用を確認して非推奨期間を決める。履歴用ベンチマークスクリプトには過去の報告書からの参照がある。[ラベル処理](../../cdskit/label.py)・[共通関数](../../cdskit/util.py) |
| Bioconda配布 | 確認したレシピは0.32.0で、Python・Biopythonの下限、実行時依存、ライセンス表記が現在のリポジトリと異なる。macOS arm64で修正後の案内に従って依存解決すると、CDSKIT 0.32.0、Pillow 13.0.0、filelock 4.3.2を選んだ。 | 配布版も更新する場合は、対象タグを選択して別リポジトリのレシピを更新する。[Biocondaレシピ](https://github.com/bioconda/bioconda-recipes/blob/master/recipes/cdskit/meta.yaml) |

## 修正した内容

| 箇所 | 変更と確認 |
| --- | --- |
| `rpsblast` と `align` | 接頭辞の裏にある分割ボリューム、共有インデックス、管理対象キャッシュ、使用したローカルアーカイブを出力先から保護した。検索表・マニフェスト・列マップの拡張子と圧縮の扱いを合わせた。標準出力へのコピーでUTF-8・LFを保ち、マニフェストの表ハッシュと一致するようにした。 |
| アラインメント入力 | 注釈表とドメイン表のヘッダーを共通規則で検査する。列数が不正な種名・優先度行はエラーにする。完成済みのバックボーンを再利用するときの実行ファイル検索と、要求されていない列マップの一時出力を削除した。元のアラインメントを保ったかは引き続き検査する。単一配列時にもスレッド数の制約を検査する。 |
| GenBank CDS | 表27・28・31の二重の意味を持つコドンを、注釈上の完全な3′末端で終止として比較する。内部と不完全な3′端ではアミノ酸として比較し、出力CDSの塩基を保つ。両鎖を回帰テストに含めた。 |
| 局在モデル | `latest` のチェックポイントと選択マニフェストを同じトランザクションで公開する。選択情報の書き込みに失敗しても既存チェックポイントを保持する。キャッシュ名の検証・オフライン設定をそろえ、CLIのパス衝突判定をモデル別名の解決順と一致させた。 |
| `label` と `validate` | 対応表に正規の `--mapping_in` と `--mapping_out` を追加し、従来のハイフン表記も受理する。対応表の `-` が同名の実ファイルになる動作を防いだ。厳密FASTA検査で品質レポートや別の入力形式を指定した場合、無視して成功する動作を修正した。 |
| メモリと重複 | 重複検査を無効にしたID選択で、対象外の全IDを記憶する処理を削除。ラベル対応表を書かない場合の元ID全件コピー、未参照の非公開関数を削除。ファイルSHA-256、ID重複検査、割合検査、描画引数、特徴行列の前処理、分類確率整形などの同一実装を共有した。 |
| ベンチマークとCI | 測定項目の追加・欠落、片側のハッシュ欠落、無効な時間がある比較を総合 `ok` とする経路を修正。削除された項目もCIの表に出す。モデル読み込みとパイプラインのファイルI/O変更をプラットフォーム別テストの対象に戻し、スケジュール実行の表示と手順書の構成数を直した。 |

## 外部利用の確認に使える一覧

今回の作業報告を除く追跡対象のコード・テスト・文書・CI設定で名前が定義時にしか出現しなかった、パッケージ直下の公開関数・クラスは43件。外部向けワークフローAPIや旧版との互換関数も含む。動的な呼び出しや外部リポジトリからの利用はこの検索では分からない。

| モジュール | 関数・クラス |
| --- | --- |
| [backalign](../../cdskit/backalign.py) | `split_codons`、`translate_codons`、`translate_cds_seq`、`amino_acid_matches` |
| [backtrim](../../cdskit/backtrim.py) | `build_column_index`、`trim_codon_record`、`trim_codon_record_with_ranges` |
| [cds_features](../../cdskit/cds_features.py) | `phase_conventions`、`reconstruct_sequence` |
| [coding_gff_stream](../../cdskit/coding_gff_stream.py) | `CodingGffStream` |
| [codonutil](../../cdskit/codonutil.py) | `codon_is_gap_only`、`ambiguous_codon_counts` |
| [coordinates](../../cdskit/coordinates.py) | `r_functions_path` |
| [gapjust](../../cdskit/gapjust.py) | `normalize_record_gap_lengths_entry` |
| [gapjust_gff](../../cdskit/gapjust_gff.py) | `overlapping_features` |
| [gff_attribute_syntax](../../cdskit/gff_attribute_syntax.py) | `normalise_line`、`validate_gff`、`syntax_audit` |
| [gff_attributes](../../cdskit/gff_attributes.py) | `append_gff_attribute` |
| [gff_feature_structure](../../cdskit/gff_feature_structure.py) | `has_trans_splicing_exception`、`ordered_annotated_blocks` |
| [hammer](../../cdskit/hammer.py) | `codon_is_gap_like`、`build_hammer_output_record` |
| [label](../../cdskit/label.py) | `replace_record_id`、`clip_record_id` |
| [longestcds](../../cdskit/longestcds.py) | `rank_value`、`candidate_sort_key` |
| [mask](../../cdskit/mask.py) | `codon_chunks`、`get_codon_class_sets`、`get_mask_decision_cache` |
| [maxalign](../../cdskit/maxalign.py) | `alignment_area`、`greedy_complete_and_single_missing_counts`、`greedy_missing_set_gap_counts`、`slice_record_to_codon_sites` |
| [pad](../../cdskit/pad.py) | `choose_best_padding` |
| [sequence_selection](../../cdskit/sequence_selection.py) | `iter_records` |
| [targetp_torch](../../cdskit/targetp_torch.py) | `class_probabilities_from_vector` |
| [transcript_coordinates](../../cdskit/transcript_coordinates.py) | `TranscriptGroups`、`load_models` |
| [trimcodon](../../cdskit/trimcodon.py) | `build_trimcodon_summary` |
| [util](../../cdskit/util.py) | `records2array` |
| [validate](../../cdskit/validate.py) | `chunk_codons`、`is_ambiguous_codon` |

## 測定

Apple M2 Max、macOS arm64、CPython 3.12.15、同じロック済みcore環境を使用した。各版を新しいプロセスで起動し、1回ウォームアップして5回測定した。変更前・変更後・変更後・変更前の順で実行し、表には各プロセスの中央値を版ごとにまとめた値を示す。全回で出力を照合した。経過時間は同じホストで動く他のジョブの負荷も含む。

| 入力と処理 | 経過時間の中央値 | ピークメモリと出力 |
| --- | --- | --- |
| 30万件から2つのIDを選択、重複検査無効 | 1.27秒 → 0.58秒 | Pythonの追跡対象の割り当てピークは22,379,170 → 1,862バイト。プロセス全体のピークRSSは105.6 → 45.3 MiB。選択結果は全回で `9,20000`。 |
| 24万列、2配列の完成済みバックボーン、列マップ指定なし | 0.72秒 → 0.33秒 | 割り当てピークは両版とも約5.4 MiB、プロセス全体のピークRSSは56.4 → 56.9 MiB。検証後に破棄していた列マップの書き出しを削除。出力FASTAのSHA-256は全回で `b6ae8e410ed007334ddc5bf26c778320917b9392987455a7e1132711efb4fc9c`。 |

ID選択では次の呼び出しが終了するまでを計時した。メモリは計時とは別の1回で `tracemalloc` とプロセスの最大RSSを記録した。

```python
from types import SimpleNamespace
from cdskit.sequence_selection import select_records

records = (SimpleNamespace(id=str(i)) for i in range(300_000))
selected = [r.id for r in select_records(records, ("9", "20000"), reject_duplicates=False)]
```

バックボーン測定では、FASTAにID `a` のAを240,000文字、ID `b` のCを240,000文字、この順で1行ずつ収めた。次のコマンドに相当する `cdskit.cli.main` の呼び出しと出力のハッシュ計算を計時した。両版とも外部アラインメントは0回。修正前の不要な実行ファイル検索には実行ファイル名を返した。

```sh
cdskit align --strategy query_backbone --seq_type dna \
  --seq_file in.fa --backbone_file in.fa --out_file out.fa
```

## 検証範囲

- 修正前の `core` は2,726件成功、PyYAMLを必要とする2件スキップ。追加した回帰テストは、この時点で通っていたスイートが検出できなかったケースを対象にした。
- Python 3.11と3.14で、それぞれ `core` から関連する103件を選択して実行し、全件成功した。変更したモジュールについて、従来の公開関数・クラス169件の名前と関数の引数名を照合した。
- MAFFT 7.526とNCBI BLAST+ 2.17.0で、小さな合成入力からローカルRPS DBを作成し、実際の検索、圧縮TSV・マニフェストの読み戻し、不足するクエリの検索、バックボーンの拡張、圧縮列マップの読み戻しを確認した。ラベル対応表の新旧CLI表記4通りは、チェックアウトの実行ファイルでFASTAとTSVの中身まで照合した。
- 4つのGitHub Actions定義を構文解析し、実行行列生成器のpush、PR、手動、スケジュールの結果をローカルで検査した。GitHubのランナーでの実行、公開モデルの再学習、外部の生物学的精度評価は実施していない。
- 12月1日の監査修正後のmacOS arm64・Python 3.12.15で `python scripts/check.py all` が終了コード0。テストは2,956件成功、CUDA専用3件スキップ、警告19件。行・分岐の総合カバレッジは78.64%で、重要モジュール別の基準も通過した。Ruff、mypy、複雑度検査、Bandit、依存85件の既知脆弱性監査、sdist・wheelのビルド、クリーン環境へwheelを入れたCLI検査が成功した。
- 最初の全テスト中にソース編集が重なり、パイプラインのコード同一性検査が1件停止した。上の最終結果は、ソースを固定して最初から実行し直した結果である。
