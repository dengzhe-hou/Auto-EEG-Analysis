<div align="center">

# Auto EEG Analysis

[![arXiv 2612.50781](https://img.shields.io/badge/arXiv-2612.50781-b31b1b)](https://arxiv.org/abs/2612.50781)
[![PyPI version](https://img.shields.io/pypi/v/auto-eeg-analysis?color=0072b2)](https://pypi.org/project/auto-eeg-analysis/)
[![Python 3.10 or newer](https://img.shields.io/badge/python-3.10%2B-0072b2)](docs/GETTING_STARTED.md)
[![CI status](https://github.com/dengzhe-hou/Auto-EEG-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/dengzhe-hou/Auto-EEG-Analysis/actions/workflows/ci.yml)
[![License: MITNC-1.0 and MIT](https://img.shields.io/badge/license-MITNC--1.0%20and%20MIT-50606c)](#license)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/home/overview-ja-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/home/overview-ja-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/home/overview-ja-dark.svg">
  <img src="docs/assets/home/overview-ja-light.svg" width="100%" alt="EEG研究に必要な4つのことと、対応するAEAの手順、スキル、確かめ方をまとめた表。科学的な選択は、研究者が承認する計画で固定する。ノイズが少なく説明の整った記録には、読み込み、品質確認、フィルタ、ICA、エポック化が対応する。前処理とエポック化は最終的なERP振幅をほかのツールボックスと比較し、残りは既知の入力で検査した。明記された数値の決まりはERP、スペクトル、結合性、統計などを扱う。一部の演算は数値で検査し、群間比較と行動解析はインターフェースの検査のみ。ほかの人が確かめられる結果は図、方法欄の文章、報告、監査。スクリプトは再実行でき、監査と図の検査は誤りを仕込んで動作を確認した。">
</picture>

[English](README.md) · [简体中文](README.zh-CN.md) · **日本語**

[ウェブサイト](https://dengzhe-hou.github.io/Auto-EEG-Analysis/index.ja.html) · [ドキュメント](docs/GETTING_STARTED.md) · [PyPI](https://pypi.org/project/auto-eeg-analysis/0.3.4/) · [EEGLAB](docs/EEGLAB.md) · [arXiv](https://arxiv.org/abs/2612.50781) · [Zenodo](https://doi.org/10.5281/zenodo.25829722)

</div>

エージェントが書いたMNEのコードは、動いていてもイベントコードや時間窓、平均の取り方を間違えていることがあります。AEAは、計算をCodexやClaude Codeに任せつつ、科学的な判断は自分で行いたいEEG研究者のためのライブラリです。次のものを用意しています。

1. **10の研究レシピ**は、N400やP300から安静時の結合性まで、研究デザイン全体を扱います。検証済みか実験段階かをそれぞれ明記しています。
2. **22のスキル**は、処理の種類ごとに入力、手法、数値計算の決まりを記しています。
3. **計画は研究者が承認**します。計算はその後に、手元のPython環境で行われます。
4. **ファイルは手元に残ります。** スクリプト、数値、図、方法欄の文章があるので、再実行して確かめられます。

同じモデルでAEAの有無を比べた結果です。数値は[論文](https://arxiv.org/abs/2612.50781)によります。比較に使ったモデルはClaude Haiku 5.5の1つだけで、どちらも事前に決めた同じ計画に従いました。多くの課題ではほとんど差がありませんでした。

|  | エージェントのみ | AEAを使うエージェント |
| --- | --- | --- |
| **手順の決まった短い課題** | 300セッション中272で結果項目が正しい | 300セッション中299 |
| **そのうち差が最大の課題、電源ノイズの帯域値** | 計画は各周波数点の単純平均とも読めた。基準値と一致したのは15セッション中1 | 両端の点の重みは半分、とスペクトル解析スキルに明記。15セッションすべて一致 |
| **長い多段階ワークフロー** | 72セッション中42で全項目に合格 | 72セッション中45。はっきりした優位なし |
| **短い課題の解析費用** | 低い | 88.7%高い |

[例](#example) · [論文の結果](#results) · [クイックスタート](#quickstart) · [ライブラリ](#library) · [検証範囲](#validation) · [貢献](#contributing) · [引用](#cite)

<a id="example"></a>
## 例

N400チュートリアルでは、直前の語と意味的に関連する標的語と、関連しない標的語に対する反応を、ERP COREの20名で比べます。CPz、Cz、Pzの300–500 msにおける差の平均は−2.96 µVです。

[![N400波形、頭皮上分布、参加者別振幅を示すチュートリアルの図](docs/assets/n400-example.png)](docs/EXAMPLES.md#erp-core-complete-n400-recipe-case)

陰影は参加者間の±1 SEMです。この固定チュートリアルはICAを使わず、論文で報告した、エージェントによるN400解析とは別のものです。

リポジトリをクローンし、解析環境とArialまたはHelveticaを用意すれば、この図を自分で描き直せます。EEGのダウンロードもモデルのアカウントも要りません。

```sh
python tools/examples/gen_recipe_case_figures.py --run-dir projects/n400-recipe-figure --figure-data tools/examples/n400/recipe_case_figure_data.npz --summary tools/examples/n400/recipe_case_results.json
```

[チュートリアル全体を実行](docs/EXAMPLES.md#erp-core-complete-n400-recipe-case) · [エージェントによる解析の全過程を見る](https://dengzhe-hou.github.io/Auto-EEG-Analysis/index.ja.html#examples) · [自分の研究にレシピを合わせる](docs/EXAMPLES.md#adapt-a-recipe-to-your-study)

<a id="results"></a>
## 論文の結果

[論文](https://arxiv.org/abs/2612.50781)では、1つのモデル（Claude Haiku 5.5）に、同じ100件の依頼をAEAありとなしで3回ずつ行わせました。解析計画は事前に決めてあります。多段階ワークフローは別の評価で、ほかの24件の記録を使い、同じく3回ずつ行いました。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/home/results-ja-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/home/results-ja-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/home/results-ja-dark.svg">
  <img src="docs/assets/home/results-ja-light.svg" width="100%" alt="AEAありとなしで合格したセッション数。結果項目は300中299と272。全項目に合格した成果物は300中294と248。多段階ワークフローは72中45と42。">
</picture>

- **手順の決まった短い課題。** 結果項目（数値、順位、分類、状態）が基準と一致したのは、AEAありで300セッション中299、なしで272でした。差は9.00ポイント（近似95%区間2.11〜22.69）です。AEAなしの誤り28件の半分は、電源ノイズ抑制の課題に集中していました。
- **長い多段階ワークフロー。** はっきりした優位は見られませんでした。全項目に合格した成果物は、72セッション中、AEAありで45、なしで42でした。
- **費用。** AEAを使うと、このモデルの解析費用の合計は88.7%増えました。
- **範囲。** 調べたのは1つのモデルと、AEAの開発中にも使った種類の課題だけです。ほかのモデルや新しい種類の課題でも役立つことを示すものではありません。

<a id="quickstart"></a>
## クイックスタート

Python 3.10以降、既存のMNE環境、ログイン済みのCodex CLIまたはClaude Codeが必要です。標準パッケージにMNEは含まれません。まだ導入していない場合は、最初のコマンドを`python -m pip install "auto-eeg-analysis[analysis]==0.3.4"`に替えてください。標準の監査段階ではCodex CLIも呼び出すため、Claude Codeを使う場合もCodex CLIの導入とログインが必要です。

```sh
python -m pip install auto-eeg-analysis==0.3.4
aea-eeg init ./my-eeg-study --agent codex
cd my-eeg-study
codex
```

対応するデータを`my-eeg-study/raw/`に置きます。クライアント内で実験パラダイムに合うレシピを指定し、計画を承認してから計算を始めます。

```text
$eeg-recipe n400-semantic --data .
```

Claude Codeでは`--agent claude`を指定して`claude`を起動し、`/eeg-recipe n400-semantic --data .`と入力します。

[導入と依存関係の説明](docs/GETTING_STARTED.md) · [監査段階のレビュー用モデルを設定](docs/GETTING_STARTED.md#configure-the-reviewer)

### そのほかの始め方

| 環境 | 始め方 |
| --- | --- |
| **Python / MNE** | PyPIパッケージでプロジェクトを作成、またはGitソースを利用。 [ドキュメント](docs/PACKAGES.md) |
| **MATLAB / EEGLAB** | EEGLAB拡張またはMATLABツールボックスのプレビュー版を導入。 [ドキュメント](docs/EEGLAB.md) |
| **モデルアカウントなし** | 保存配列から作図、または固定N400チュートリアルを実行。 [ドキュメント](docs/EXAMPLES.md#replot-the-saved-results) |

EEGLABの拡張マネージャーでAEA 0.1.3を導入するか、MATLABツールボックスのプレビュー版を利用できます。MATLABだけで動く機能では、既存のエポックから、条件、電極、時間窓を指定してERPの平均振幅を計算できます。そのほかの部分は主にMNE-Pythonを使います。

[Windowsで最初のレポート](docs/WINDOWS_FIRST_RUN.md) · [MATLABだけでできること](docs/MATLAB_NATIVE.md) · [FieldTrip](https://www.fieldtriptoolbox.org/extensions/) · [File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185187-aea-for-matlab-and-eeglab)

<a id="library"></a>
## ライブラリ

### 10のレシピ

| レシピ | 解析内容 | 状態 |
| --- | --- | --- |
| [ern-flankers](recipes/ern-flankers/RECIPE.md) | N2、反応関連陰性電位、前頭部シータ | 検証済み |
| [mmn-oddball](recipes/mmn-oddball/RECIPE.md) | 聴覚ミスマッチ陰性電位 | 検証済み |
| [p300-oddball](recipes/p300-oddball/RECIPE.md) | 低頻度標的に対するP300 | 実験段階。群レベルの検証結果を記録済み。 |
| [n170-faces](recipes/n170-faces/RECIPE.md) | 顔と顔以外の対照刺激 | 検証済み |
| [n170-face-inversion](recipes/n170-face-inversion/RECIPE.md) | 正立顔と倒立顔 | 実験段階 |
| [n400-semantic](recipes/n400-semantic/RECIPE.md) | 意味プライミング | 検証済み |
| [alpha-attention-cueing](recipes/alpha-attention-cueing/RECIPE.md) | 後部アルファ活動の変調 | 実験段階 |
| [resting-microstate](recipes/resting-microstate/RECIPE.md) | 安静時のマイクロステートマップと動態 | 検証済み |
| [resting-spectral-connectivity](recipes/resting-spectral-connectivity/RECIPE.md) | パワースペクトル、非周期成分のフィット、結合性 | 検証済み |
| [complexity-anesthesia](recipes/complexity-anesthesia/RECIPE.md) | 連続信号の複雑性とエントロピー | 検証済み。覚醒状態のみ確認。麻酔状態は未検証。 |

レシピの状態と検証は、各ソースに記録された設定に適用されます。[レシピ一覧](recipes/README.md)

### 22のスキル

| 分野 | スキル |
| --- | --- |
| データと準備 | [eeg-bids](skills/eeg-bids/SKILL.md) · [eeg-qc](skills/eeg-qc/SKILL.md) · [eeg-preprocess](skills/eeg-preprocess/SKILL.md) · [eeg-ica](skills/eeg-ica/SKILL.md) · [eeg-epoch](skills/eeg-epoch/SKILL.md) |
| ERPと時間周波数 | [eeg-erp](skills/eeg-erp/SKILL.md) · [eeg-tfr](skills/eeg-tfr/SKILL.md) |
| 連続信号 | [eeg-spectral](skills/eeg-spectral/SKILL.md) · [eeg-connectivity](skills/eeg-connectivity/SKILL.md) · [eeg-microstate](skills/eeg-microstate/SKILL.md) · [eeg-complexity](skills/eeg-complexity/SKILL.md) · [eeg-source](skills/eeg-source/SKILL.md) |
| 統計と行動 | [eeg-stats](skills/eeg-stats/SKILL.md) · [eeg-group-compare](skills/eeg-group-compare/SKILL.md) · [eeg-decoding](skills/eeg-decoding/SKILL.md) · [eeg-behavior](skills/eeg-behavior/SKILL.md) |
| 出力とレビュー | [eeg-figure](skills/eeg-figure/SKILL.md) · [eeg-methods-text](skills/eeg-methods-text/SKILL.md) · [eeg-report](skills/eeg-report/SKILL.md) · [eeg-audit](skills/eeg-audit/SKILL.md) |
| 実行の統括 | [eeg-pipeline](skills/eeg-pipeline/SKILL.md) · [eeg-recipe](skills/eeg-recipe/SKILL.md) |

<a id="validation"></a>
## 検証範囲

主なバックエンドはMNE-Pythonです。EEGLABとFieldTripは独立した比較と一部の代替経路を提供します。認証は検証範囲に記録された出力と設定に適用されます。

[検証範囲](docs/CERTIFICATION_LEVELS.md) · [Benchmark](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/995f53d42cc74205b164e8711d4b289b8c2ad3a1/docs/BENCHMARK.md) · [研究資料アーカイブ](https://doi.org/10.5281/zenodo.25829722) · [再実行の手順](docs/REPLAY.md)

<a id="contributing"></a>
## 貢献する

レシピの追加、スキルの改善、チュートリアルの共有、初回実行の報告を歓迎します。検証の要件と貢献者名の記載方法は、貢献ガイドを参照してください。

[貢献ガイド](CONTRIBUTING.md) · [初回実行を報告](https://github.com/dengzhe-hou/Auto-EEG-Analysis/issues/new?template=first-run-platform-feedback.md) · [質問と不具合](https://github.com/dengzhe-hou/Auto-EEG-Analysis/issues)

<a id="cite"></a>
## 利用したバージョンを引用

論文を引用し、使ったAEAのバージョンまたはコミットを記録してください。元の手法とデータセットの引用もお願いします。

```bibtex
@misc{hou2026aea,
  title = {Reusable skills for {EEG} analysis with {AI} agents},
  author = {Hou, Dengzhe},
  year = {2026},
  eprint = {2612.50781},
  archivePrefix = {arXiv},
  primaryClass = {q-bio.NC},
  url = {https://arxiv.org/abs/2612.50781}
}
```

論文に対応するZenodo記録（バージョン1.0.0）には、保存済みのセッション別結果、一部の集計統計量、再集計スクリプトが含まれます。EEG信号、評価に用いたソフトウェアのスナップショット、元の計画、生成プログラム、初回の提出物は含まれません。完全なアーカイブはまだ公開されていません。旧記録（10.5281/zenodo.24012489）のダウンロードは制限されています。

[ソフトウェアの引用情報](CITATION.cff) · [パッケージとバージョン](docs/PACKAGES.md#public-versions-and-archives)

詳しい利用手順は英語で提供しています。他言語のコミュニティチュートリアルも歓迎します。

<a id="license"></a>
## ライセンス

[MITNC-1.0 (Dengzhe Hou)](LICENSE-HOU) · [MIT (other contributors)](LICENSE) · Recipe metadata CC BY 4.0 · [ERP CORE-derived data CC BY-SA 4.0](docs/DATA_LICENSES.md) · Built on [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep)

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-HOU) applies to the current software components authored solely by Dengzhe Hou. The existing [MIT notice](LICENSE) remains in force for other contributors’ code and prior releases. Third-party materials, recipes and ERP CORE derivatives keep their separate licenses.
