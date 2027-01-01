<div align="center">

# Auto EEG Analysis

[![arXiv 2612.50781](https://img.shields.io/badge/arXiv-2612.50781-b31b1b)](https://arxiv.org/abs/2612.50781)
[![PyPI version](https://img.shields.io/pypi/v/auto-eeg-analysis?color=0072b2)](https://pypi.org/project/auto-eeg-analysis/)
[![Python 3.10 or newer](https://img.shields.io/badge/python-3.10%2B-0072b2)](docs/GETTING_STARTED.md)
[![CI status](https://github.com/dengzhe-hou/Auto-EEG-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/dengzhe-hou/Auto-EEG-Analysis/actions/workflows/ci.yml)
[![License: MITNC-1.0 and MIT](https://img.shields.io/badge/license-MITNC--1.0%20and%20MIT-50606c)](#license)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/home/overview-zh-CN-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/home/overview-zh-CN-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/home/overview-zh-CN-dark.svg">
  <img src="docs/assets/home/overview-zh-CN-light.svg" width="100%" alt="总览表，列出 EEG 研究的四项需要，以及对应的 AEA 流程、技能和检查方式。事先定好的科学选择写进方案，由研究者批准。干净、说明清楚的脑电数据对应导入、质控、滤波、ICA 和分段，其中预处理和分段的最终 ERP 幅值与其他工具箱比较过，其余用已知输入测试过。写明的数值规则覆盖 ERP、频谱、连接性、统计等分析，部分运算做过数值测试，组间比较和行为分析只做过接口检查。别人能核对的结果包括图、方法文字、报告和审阅，脚本可以重跑，审阅和图检查用人为植入的错误测试过。">
</picture>

[English](README.md) · **简体中文** · [日本語](README.ja.md)

[项目主页](https://dengzhe-hou.github.io/Auto-EEG-Analysis/index.zh-CN.html) · [文档](docs/GETTING_STARTED.md) · [PyPI](https://pypi.org/project/auto-eeg-analysis/0.3.4/) · [EEGLAB](docs/EEGLAB.md) · [arXiv](https://arxiv.org/abs/2612.50781) · [Zenodo](https://doi.org/10.5281/zenodo.25829722)

</div>

编程助手写出的 MNE 代码能跑通，却仍可能用错事件码、时间窗或平均方法。如果你做 EEG 研究，想把计算交给 Codex 或 Claude Code，科学上的决定仍由自己来做，可以用 AEA。它提供以下内容。

1. **10 个研究配方**对应完整的研究设计，从 N400、P300 到静息态连接性，每个都标明已验证还是实验性。
2. **22 个技能**各对应一类操作，写明输入、方法和数值约定。
3. **方案由你批准**，之后才开始计算。编程助手在你自己的 Python 环境里执行。
4. **文件留在你手里**，包括脚本、数值、图和方法文字，方便重跑和核对。

同一个模型使用与不使用 AEA 的差别，数字来自[论文](https://arxiv.org/abs/2612.50781)。这项对比只用了 Claude Haiku 5.5 这一个模型，两边的方案相同，事先已经定好。多数任务类型几乎没有差别。

|  | 只用编程助手 | 编程助手加 AEA |
| --- | --- | --- |
| **步骤明确的短任务** | 300 次中 272 次结果字段正确 | 300 次中 299 次 |
| **其中差距最大的一类，工频噪声的频带数值** | 方案可以理解成对各频点直接求平均，15 次中 1 次与参考值一致 | 频谱技能写明首尾两个频点只算一半，15 次全部一致 |
| **较长的多步骤流程** | 72 次中 42 次完整交付 | 72 次中 45 次，没有看到明显优势 |
| **短任务的分析费用** | 较低 | 高 88.7% |

[示例](#example) · [论文结果](#results) · [快速开始](#quickstart) · [资源目录](#library) · [验证范围](#validation) · [参与贡献](#contributing) · [引用](#cite)

<a id="example"></a>
## 示例

N400 教程比较目标词与前一个词无关或相关时的脑电反应，数据来自 20 名 ERP CORE 参与者。在 CPz、Cz、Pz 上，300–500 ms 的平均差值为 −2.96 µV。

[![教程图，包含 N400 波形、头皮地形图和每名参与者的幅值](docs/assets/n400-example.png)](docs/EXAMPLES.md#erp-core-complete-n400-recipe-case)

阴影为参与者间 ±1 SEM。这个教程的设置是固定的，不使用 ICA，与论文中由编程助手完成的那次 N400 分析不是同一次分析。

克隆仓库并装好分析环境和 Arial 或 Helvetica 字体后，可以自己重画这张图，不用下载脑电数据，也不用模型账户。

```sh
python tools/examples/gen_recipe_case_figures.py --run-dir projects/n400-recipe-figure --figure-data tools/examples/n400/recipe_case_figure_data.npz --summary tools/examples/n400/recipe_case_results.json
```

[运行完整教程](docs/EXAMPLES.md#erp-core-complete-n400-recipe-case) · [看编程助手完成一次分析的全过程](https://dengzhe-hou.github.io/Auto-EEG-Analysis/index.zh-CN.html#examples) · [把配方用到你的研究](docs/EXAMPLES.md#adapt-a-recipe-to-your-study)

<a id="results"></a>
## 论文结果

[论文](https://arxiv.org/abs/2612.50781)让同一个模型 Claude Haiku 5.5 在使用和不使用 AEA 时完成同样的 100 个请求，各做三次。分析方案事先已经定好。多步骤流程是另一项测试，用了另外 24 份记录，同样各做三次。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/home/results-zh-CN-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/home/results-zh-CN-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/home/results-zh-CN-dark.svg">
  <img src="docs/assets/home/results-zh-CN-light.svg" width="100%" alt="使用与不使用 AEA 时通过的运行次数。结果字段 299 与 272（共 300）。完整交付 294 与 248（共 300）。多步骤流程 45 与 42（共 72）。">
</picture>

- **步骤明确的短任务。** 使用 AEA 时，300 次运行中有 299 次的结果字段（数值、排序、类别或状态）与参考结果一致，不使用时为 272 次，相差 9.00 个百分点（近似 95% 区间为 2.11 到 22.69）。不使用 AEA 时的 28 次错误，有一半来自工频噪声抑制这一类任务。
- **较长的多步骤流程。** 没有看到明显优势，72 次运行中完整交付的分别为 45 次（使用 AEA）和 42 次（不使用）。
- **费用。** 使用 AEA 后，该模型的分析总费用增加了 88.7%。
- **适用范围。** 测试只涉及一个模型和开发 AEA 时用过的任务类型，不能说明 AEA 对其他模型或新的任务类型也有帮助。

<a id="quickstart"></a>
## 快速开始

需要 Python 3.10+、已有的 MNE 环境，以及已登录的 Codex CLI 或 Claude Code。默认安装包不带 MNE。如果还没有装，第一条命令改用 `python -m pip install "auto-eeg-analysis[analysis]==0.3.4"`。默认的审阅阶段还会调用 Codex CLI，所以使用 Claude Code 时也要装好并登录 Codex CLI。

```sh
python -m pip install auto-eeg-analysis==0.3.4
aea-eeg init ./my-eeg-study --agent codex
cd my-eeg-study
codex
```

把兼容的数据放进 `my-eeg-study/raw/`。在编程客户端内指定适合你实验范式的配方，批准方案之后再开始计算。

```text
$eeg-recipe n400-semantic --data .
```

使用 Claude Code 时，改用 `--agent claude`，启动 `claude`，再输入 `/eeg-recipe n400-semantic --data .`

[完整安装与依赖说明](docs/GETTING_STARTED.md) · [为审阅阶段配置审阅模型](docs/GETTING_STARTED.md#configure-the-reviewer)

### 其他入口

| 使用环境 | 从这里开始 |
| --- | --- |
| **Python / MNE** | 用 PyPI 软件包创建工程，也可使用 Git 源码。 [使用文档](docs/PACKAGES.md) |
| **MATLAB / EEGLAB** | 安装 EEGLAB 扩展或 MATLAB 工具箱预览包。 [使用文档](docs/EEGLAB.md) |
| **不使用模型账户** | 用保存的数组重新作图，或运行固定 N400 教程。 [使用文档](docs/EXAMPLES.md#replot-the-saved-results) |

通过 EEGLAB 扩展管理器安装 AEA 0.1.3，或使用 MATLAB 工具箱预览包。原生 MATLAB 流程可以用已分段的数据，按指定的条件、电极和时间窗计算 ERP 平均幅值。其余大部分资源主要使用 MNE-Python。

[在 Windows 上生成第一份分析报告](docs/WINDOWS_FIRST_RUN.md) · [原生 MATLAB 流程的范围](docs/MATLAB_NATIVE.md) · [FieldTrip](https://www.fieldtriptoolbox.org/extensions/) · [File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185187-aea-for-matlab-and-eeglab)

<a id="library"></a>
## 资源目录

### 10 个配方

| 配方 | 分析内容 | 状态 |
| --- | --- | --- |
| [ern-flankers](recipes/ern-flankers/RECIPE.md) | N2、反应相关负波、额叶 theta | 已验证 |
| [mmn-oddball](recipes/mmn-oddball/RECIPE.md) | 听觉失匹配负波 | 已验证 |
| [p300-oddball](recipes/p300-oddball/RECIPE.md) | 小概率目标刺激诱发的 P300 | 实验性。已记录组水平验证结果。 |
| [n170-faces](recipes/n170-faces/RECIPE.md) | 人脸与非人脸对照 | 已验证 |
| [n170-face-inversion](recipes/n170-face-inversion/RECIPE.md) | 正立与倒立人脸 | 实验性 |
| [n400-semantic](recipes/n400-semantic/RECIPE.md) | 语义启动 | 已验证 |
| [alpha-attention-cueing](recipes/alpha-attention-cueing/RECIPE.md) | 后部 alpha 调制 | 实验性 |
| [resting-microstate](recipes/resting-microstate/RECIPE.md) | 静息态微状态地形图与时间动态 | 已验证 |
| [resting-spectral-connectivity](recipes/resting-spectral-connectivity/RECIPE.md) | 功率谱、非周期成分拟合、连接性 | 已验证 |
| [complexity-anesthesia](recipes/complexity-anesthesia/RECIPE.md) | 连续信号的复杂度与熵 | 已验证。仅检查了清醒状态，尚未测试麻醉状态。 |

配方的状态和验证结果只适用于各配方文件中记录的具体配置。[配方完整目录](recipes/README.md)

### 22 个技能

| 类别 | 技能 |
| --- | --- |
| 数据与准备 | [eeg-bids](skills/eeg-bids/SKILL.md) · [eeg-qc](skills/eeg-qc/SKILL.md) · [eeg-preprocess](skills/eeg-preprocess/SKILL.md) · [eeg-ica](skills/eeg-ica/SKILL.md) · [eeg-epoch](skills/eeg-epoch/SKILL.md) |
| ERP 与时频 | [eeg-erp](skills/eeg-erp/SKILL.md) · [eeg-tfr](skills/eeg-tfr/SKILL.md) |
| 连续信号 | [eeg-spectral](skills/eeg-spectral/SKILL.md) · [eeg-connectivity](skills/eeg-connectivity/SKILL.md) · [eeg-microstate](skills/eeg-microstate/SKILL.md) · [eeg-complexity](skills/eeg-complexity/SKILL.md) · [eeg-source](skills/eeg-source/SKILL.md) |
| 统计与行为 | [eeg-stats](skills/eeg-stats/SKILL.md) · [eeg-group-compare](skills/eeg-group-compare/SKILL.md) · [eeg-decoding](skills/eeg-decoding/SKILL.md) · [eeg-behavior](skills/eeg-behavior/SKILL.md) |
| 输出与审阅 | [eeg-figure](skills/eeg-figure/SKILL.md) · [eeg-methods-text](skills/eeg-methods-text/SKILL.md) · [eeg-report](skills/eeg-report/SKILL.md) · [eeg-audit](skills/eeg-audit/SKILL.md) |
| 流程编排 | [eeg-pipeline](skills/eeg-pipeline/SKILL.md) · [eeg-recipe](skills/eeg-recipe/SKILL.md) |

<a id="validation"></a>
## 验证范围

MNE-Python 是主要后端。部分结果与 EEGLAB 和 FieldTrip 做过独立比较，部分步骤也可以改用这两个工具箱完成。认证只适用于验证范围文档中列出的输出和配置。

[验证范围](docs/CERTIFICATION_LEVELS.md) · [Benchmark](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/995f53d42cc74205b164e8711d4b289b8c2ad3a1/docs/BENCHMARK.md) · [研究材料归档](https://doi.org/10.5281/zenodo.25829722) · [重新计算说明](docs/REPLAY.md)

<a id="contributing"></a>
## 参与贡献

可以添加配方、改进技能、分享教程，或报告首次运行情况。验证要求和署名办法见贡献指南。

[贡献指南](CONTRIBUTING.md) · [反馈首次运行情况](https://github.com/dengzhe-hou/Auto-EEG-Analysis/issues/new?template=first-run-platform-feedback.md) · [使用问题与故障](https://github.com/dengzhe-hou/Auto-EEG-Analysis/issues)

<a id="cite"></a>
## 引用实际使用的版本

请引用论文，记录所用的 AEA 版本或提交，并引用原始方法和数据集。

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

论文对应的 Zenodo 记录（版本 1.0.0）包含每次运行的判定结果、部分汇总统计和重新统计用的脚本，不含脑电信号、测试时所用的软件快照、原始分析方案、编程助手生成的程序和首次提交的结果。完整档案尚未公开。旧记录（10.5281/zenodo.24012489）的下载受限。

[软件引用信息](CITATION.cff) · [安装包与版本](docs/PACKAGES.md#public-versions-and-archives)

详细使用教程以英文版为准，欢迎提交其他语言的社区教程。

<a id="license"></a>
## 许可

[MITNC-1.0 (Dengzhe Hou)](LICENSE-HOU) · [MIT (other contributors)](LICENSE) · Recipe metadata CC BY 4.0 · [ERP CORE-derived data CC BY-SA 4.0](docs/DATA_LICENSES.md) · Built on [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep)

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-HOU) applies to the current software components authored solely by Dengzhe Hou. The existing [MIT notice](LICENSE) remains in force for other contributors’ code and prior releases. Third-party materials, recipes and ERP CORE derivatives keep their separate licenses.
