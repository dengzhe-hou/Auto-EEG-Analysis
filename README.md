<div align="center">

# Auto EEG Analysis

[![arXiv 2612.50781](https://img.shields.io/badge/arXiv-2612.50781-b31b1b)](https://arxiv.org/abs/2612.50781)
[![PyPI version](https://img.shields.io/pypi/v/auto-eeg-analysis?color=0072b2)](https://pypi.org/project/auto-eeg-analysis/)
[![Python 3.10 or newer](https://img.shields.io/badge/python-3.10%2B-0072b2)](docs/GETTING_STARTED.md)
[![CI status](https://github.com/dengzhe-hou/Auto-EEG-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/dengzhe-hou/Auto-EEG-Analysis/actions/workflows/ci.yml)
[![License: MITNC-1.0 and MIT](https://img.shields.io/badge/license-MITNC--1.0%20and%20MIT-50606c)](#license)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/home/overview-en-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/home/overview-en-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/home/overview-en-dark.svg">
  <img src="docs/assets/home/overview-en-light.svg" width="100%" alt="Table matching four needs of an EEG study to the AEA procedure, its skills and how they are checked. Fixed scientific choices come from a plan the researcher approves. Clean recordings come from import, quality control, filtering, ICA and epoching. Preprocessing and epoching were compared with other toolboxes through the final ERP amplitudes, and the others had known-input tests. Stated numerical rules cover ERP, spectra, connectivity, statistics and more. Selected operations were tested numerically, while group comparison and behavior had interface checks only. Results others can check are figures, methods text, a report and an audit. Saved scripts can be rerun, and the audit and figure checks were tried on planted errors.">
</picture>

**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

[Website](https://dengzhe-hou.github.io/Auto-EEG-Analysis/) · [Docs](docs/GETTING_STARTED.md) · [PyPI](https://pypi.org/project/auto-eeg-analysis/0.3.4/) · [EEGLAB](docs/EEGLAB.md) · [arXiv](https://arxiv.org/abs/2612.50781) · [Zenodo](https://doi.org/10.5281/zenodo.25829722)

</div>

An AI agent can write MNE code that runs and still uses the wrong event code, time window or averaging rule. AEA is for EEG researchers who want Codex or Claude Code to do the computing while they keep the scientific decisions. It provides the following.

1. **10 study recipes** cover whole designs, from N400 and P300 to resting-state connectivity. Each states whether it is validated or experimental.
2. **22 skills** write down the inputs, methods and numerical conventions for one kind of operation each.
3. **A plan you approve** comes before any computing. The agent then runs it in your own Python environment.
4. **Files you keep** include the scripts, numbers, figures and methods text, so the analysis can be rerun and checked.

The same model with and without AEA, from [the paper](https://arxiv.org/abs/2612.50781). This comparison used one model, Claude Haiku 5.5, and both sides worked from the same fixed plans. Most task families showed little or no difference.

|  | Agent alone | Agent with AEA |
| --- | --- | --- |
| **Short, specified tasks** | 272 of 300 sessions with correct result fields | 299 of 300 |
| **Largest gap among those tasks, line-noise band value** | The plan could be read as a plain average of the frequency bins. 1 of 15 sessions reported the reference value | The spectral skill says the two end bins count half. 15 of 15 sessions reported it |
| **Longer multistep workflows** | 42 of 72 complete deliveries | 45 of 72, no clear advantage |
| **Analysis cost, short tasks** | Lower | 88.7% higher |

[Example](#example) · [Results](#results) · [Quickstart](#quickstart) · [Library](#library) · [Validation](#validation) · [Contribute](#contributing) · [Cite](#cite)

<a id="example"></a>
## Example

The N400 tutorial compares target words that are unrelated or related to the word before them, in 20 ERP CORE participants. The difference at CPz, Cz and Pz over 300–500 ms averages −2.96 µV.

[![Tutorial figure with N400 waveforms, a scalp map and each participant’s amplitude](docs/assets/n400-example.png)](docs/EXAMPLES.md#erp-core-complete-n400-recipe-case)

Shading shows ±1 participant SEM. This fixed tutorial omits ICA and is not the N400 run by an agent that the paper reports.

You can redraw this figure from a Git checkout with the analysis environment and Arial or Helvetica installed. It needs no EEG download and no model account.

```sh
python tools/examples/gen_recipe_case_figures.py --run-dir projects/n400-recipe-figure --figure-data tools/examples/n400/recipe_case_figure_data.npz --summary tools/examples/n400/recipe_case_results.json
```

[Run the full tutorial](docs/EXAMPLES.md#erp-core-complete-n400-recipe-case) · [Follow a recorded agent run](https://dengzhe-hou.github.io/Auto-EEG-Analysis/#examples) · [Adapt a recipe to your study](docs/EXAMPLES.md#adapt-a-recipe-to-your-study)

<a id="results"></a>
## Results from the paper

[The paper](https://arxiv.org/abs/2612.50781) gave one model, Claude Haiku 5.5, the same 100 requests with and without AEA, three times each. The plans were fixed beforehand. The multistep workflows were a separate test on 24 other recordings, also three times each.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/home/results-en-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/home/results-en-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/home/results-en-dark.svg">
  <img src="docs/assets/home/results-en-light.svg" width="100%" alt="Sessions passed with and without AEA. Result fields 299 and 272 of 300. Complete deliveries 294 and 248 of 300. Multistep workflows 45 and 42 of 72.">
</picture>

- **Short, specified tasks.** The requested result fields (values, rankings, categories or status) matched the reference in 299 of 300 sessions with AEA and 272 of 300 without it, a difference of 9.00 percentage points (approximate 95% interval 2.11 to 22.69). Half of the 28 failures without AEA came from one task family, line-noise suppression.
- **Longer multistep workflows.** There was no clear advantage, with 45 of 72 complete deliveries with AEA and 42 of 72 without it.
- **Cost.** AEA raised the model’s total analysis cost by 88.7%.
- **Scope.** The test covers one model and familiar task types. It does not show that AEA helps other models or new kinds of task.

<a id="quickstart"></a>
## Quickstart

You need Python 3.10+, an existing MNE environment, and a signed-in Codex CLI or Claude Code. The default package does not install MNE. If you do not have it yet, use `python -m pip install "auto-eeg-analysis[analysis]==0.3.4"` as the first command. The default audit stage also calls Codex CLI, so Claude Code users need that installed and signed in as well.

```sh
python -m pip install auto-eeg-analysis==0.3.4
aea-eeg init ./my-eeg-study --agent codex
cd my-eeg-study
codex
```

Place compatible data in `my-eeg-study/raw/`. Inside the coding client, name the recipe for your paradigm, then approve the plan before computation.

```text
$eeg-recipe n400-semantic --data .
```

For Claude Code, use `--agent claude`, start `claude`, and enter `/eeg-recipe n400-semantic --data .`

[Full setup and dependencies](docs/GETTING_STARTED.md) · [Configure the reviewer for the audit stage](docs/GETTING_STARTED.md#configure-the-reviewer)

### Other ways in

| You use | Start here |
| --- | --- |
| **Python / MNE** | Create a project with the PyPI package, or use a Git checkout. [Documentation](docs/PACKAGES.md) |
| **MATLAB / EEGLAB** | Install the EEGLAB extension or MATLAB toolbox preview. [Documentation](docs/EEGLAB.md) |
| **No model account** | Replot saved arrays, or run the fixed N400 tutorial. [Documentation](docs/EXAMPLES.md#replot-the-saved-results) |

Install AEA 0.1.3 through the EEGLAB extension manager, or use the MATLAB toolbox preview. The native MATLAB route computes mean ERP amplitudes from existing epochs, for the conditions, electrodes and time window you specify. The broader library primarily uses MNE-Python.

[Windows first report](docs/WINDOWS_FIRST_RUN.md) · [Native MATLAB scope](docs/MATLAB_NATIVE.md) · [FieldTrip](https://www.fieldtriptoolbox.org/extensions/) · [File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185187-aea-for-matlab-and-eeglab)

<a id="library"></a>
## Library

### 10 recipes

| Recipe | Analysis | Status |
| --- | --- | --- |
| [ern-flankers](recipes/ern-flankers/RECIPE.md) | N2, response-related negativity, frontal theta | Validated |
| [mmn-oddball](recipes/mmn-oddball/RECIPE.md) | Auditory mismatch negativity | Validated |
| [p300-oddball](recipes/p300-oddball/RECIPE.md) | P300 to rare targets | Experimental. Group validation recorded. |
| [n170-faces](recipes/n170-faces/RECIPE.md) | Faces versus non-face controls | Validated |
| [n170-face-inversion](recipes/n170-face-inversion/RECIPE.md) | Upright versus inverted faces | Experimental |
| [n400-semantic](recipes/n400-semantic/RECIPE.md) | Semantic priming | Validated |
| [alpha-attention-cueing](recipes/alpha-attention-cueing/RECIPE.md) | Posterior alpha modulation | Experimental |
| [resting-microstate](recipes/resting-microstate/RECIPE.md) | Resting microstate maps and dynamics | Validated |
| [resting-spectral-connectivity](recipes/resting-spectral-connectivity/RECIPE.md) | Power spectra, aperiodic fits, connectivity | Validated |
| [complexity-anesthesia](recipes/complexity-anesthesia/RECIPE.md) | Continuous complexity and entropy | Validated. Awake-state check only. Anesthesia untested. |

Recipe status and validation apply to the configurations recorded in each source. [Recipe catalogue](recipes/README.md)

### 22 skills

| Area | Skills |
| --- | --- |
| Data and preparation | [eeg-bids](skills/eeg-bids/SKILL.md) · [eeg-qc](skills/eeg-qc/SKILL.md) · [eeg-preprocess](skills/eeg-preprocess/SKILL.md) · [eeg-ica](skills/eeg-ica/SKILL.md) · [eeg-epoch](skills/eeg-epoch/SKILL.md) |
| ERP and time-frequency | [eeg-erp](skills/eeg-erp/SKILL.md) · [eeg-tfr](skills/eeg-tfr/SKILL.md) |
| Continuous signals | [eeg-spectral](skills/eeg-spectral/SKILL.md) · [eeg-connectivity](skills/eeg-connectivity/SKILL.md) · [eeg-microstate](skills/eeg-microstate/SKILL.md) · [eeg-complexity](skills/eeg-complexity/SKILL.md) · [eeg-source](skills/eeg-source/SKILL.md) |
| Statistics and behavior | [eeg-stats](skills/eeg-stats/SKILL.md) · [eeg-group-compare](skills/eeg-group-compare/SKILL.md) · [eeg-decoding](skills/eeg-decoding/SKILL.md) · [eeg-behavior](skills/eeg-behavior/SKILL.md) |
| Outputs and review | [eeg-figure](skills/eeg-figure/SKILL.md) · [eeg-methods-text](skills/eeg-methods-text/SKILL.md) · [eeg-report](skills/eeg-report/SKILL.md) · [eeg-audit](skills/eeg-audit/SKILL.md) |
| Workflow orchestration | [eeg-pipeline](skills/eeg-pipeline/SKILL.md) · [eeg-recipe](skills/eeg-recipe/SKILL.md) |

<a id="validation"></a>
## Validation

MNE-Python is the primary backend. EEGLAB and FieldTrip supply independent comparisons and selected alternative routes. Certification applies to the outputs and configurations in the coverage record.

[Validation coverage](docs/CERTIFICATION_LEVELS.md) · [Benchmark](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/995f53d42cc74205b164e8711d4b289b8c2ad3a1/docs/BENCHMARK.md) · [Research archive](https://doi.org/10.5281/zenodo.25829722) · [Replay instructions](docs/REPLAY.md)

<a id="contributing"></a>
## Contribute

Contribute a recipe, improve a skill, share a tutorial, or report a first run. See the contribution guide for validation requirements and recognition.

[Contribution guide](CONTRIBUTING.md) · [Report a first run](https://github.com/dengzhe-hou/Auto-EEG-Analysis/issues/new?template=first-run-platform-feedback.md) · [Questions and bugs](https://github.com/dengzhe-hou/Auto-EEG-Analysis/issues)

<a id="cite"></a>
## Cite the version you use

Cite the paper, record the AEA version or commit you used, and cite the original methods and datasets.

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

The Zenodo record for the paper (version 1.0.0) contains saved session outcomes, selected aggregate statistics and recount scripts. It does not include EEG signals, the tested software snapshot, original plans, generated programs or first deliveries. The complete archive is not yet public. Downloads from the older record (10.5281/zenodo.24012489) are restricted.

[Software citation](CITATION.cff) · [Packages and versions](docs/PACKAGES.md#public-versions-and-archives)

Detailed usage guides are maintained in English. Community tutorials in other languages are welcome.

<a id="license"></a>
## License

[MITNC-1.0 (Dengzhe Hou)](LICENSE-HOU) · [MIT (other contributors)](LICENSE) · Recipe metadata CC BY 4.0 · [ERP CORE-derived data CC BY-SA 4.0](docs/DATA_LICENSES.md) · Built on [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep)

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-HOU) applies to the current software components authored solely by Dengzhe Hou. The existing [MIT notice](LICENSE) remains in force for other contributors’ code and prior releases. Third-party materials, recipes and ERP CORE derivatives keep their separate licenses.
