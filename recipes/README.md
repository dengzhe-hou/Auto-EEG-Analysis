# AEA Recipe Library

A **recipe** is a single Markdown file that completely specifies an EEG analysis for a published paradigm: what data shape it expects, how to preprocess, how to test, what figures to render, and which paper it derives from. The installed runner accepts an approved plan and saves the analysis, figures and reproducibility receipt in one invocation.

## Why recipes

EEG analyses are reinvented in every lab. The same paradigm (P300 oddball, N170 face inversion, alpha attention modulation) is rerun with subtle parameter differences across hundreds of papers, and reproducibility suffers. A recipe is the **smallest unit of sharable EEG analysis**:

- One file
- Cites the methodological source
- Declares data requirements explicitly
- Runs with one command
- Produces an auditable, reproducible trail

This is what HuggingFace did for models. EEG has never had it.

## Run a recipe

Use [the command-line runner](../docs/RECIPES_CLI.md) to execute one of the
installed methods from its approved plan.

    aea-eeg run-recipe n400-semantic --plan recipe-run.json --data /path/to/raw --output run-001

For the coding-agent workflow, first follow [Getting started](../docs/GETTING_STARTED.md) to create the Python environment, load the skills, and prepare a separate analysis project. Recipe commands are prompts to your coding assistant, not shell commands.

For example, after loading the skills in Claude Code:

```text
/eeg-recipe p300-oddball --data /path/to/my-oddball-project
```

In Codex, ask the assistant to use the `eeg-recipe` skill with the same recipe slug and project path. See [Getting started](../docs/GETTING_STARTED.md) for the installation and invocation steps for each assistant.

The [eeg-recipe skill](../skills/eeg-recipe/SKILL.md) reads the recipe and your dataset brief, checks channels, markers, sampling rate, and available trials or recording duration, then drafts a study plan or reuses your existing approved plan. Recipe defaults are suggestions; the approved plan supplies the values actually passed to each stage. Existing approval is reused without asking again. Event-related recipes use epochs and ERP or time-frequency analysis; continuous recipes use the declared spectral, connectivity, microstate, or complexity stages.

Outputs belong to your analysis project:

| Output | Purpose |
|---|---|
| `ANALYSIS_PLAN.md` | Recipe instantiated for your channels, conditions, and data |
| `RECIPE_RUN_LOG.md` | Stage status, input/output and configuration paths, actual commands, deviations and unresolved choices |
| `figure-stage/` | Figures declared by the recipe; filenames follow its figure plan |
| `report-stage/methods.md` | Methods text generated from the completed analysis |
| `report-stage/citation.bib` | Source references copied from the recipe |
| `report-stage/REPRO_RECEIPT.md` | Recipe version, environment, seeds, and run provenance |
| `RECIPE_VERSION.json` | Version and outcome history for the project |

Read the recipe's numerical-specification notes before comparing outputs with a committed benchmark. For example, some ERP benchmarks use a minimal pipeline without ICA; the recipe also describes a fuller preprocessing path. These are separately documented configurations.

## Available recipes

The library contains **11 recipes**. The status column below reproduces each recipe's frontmatter. Validation evidence is described separately because it applies to the datasets, contrasts, and configurations recorded in that recipe.

| Recipe | Analysis | Declared status | Recorded validation |
|---|---|---|---|
| [mmn-oddball](mmn-oddball/RECIPE.md) | Auditory mismatch negativity, deviant versus standard | `validated` | ERP CORE MMN group analysis |
| [p300-oddball](p300-oddball/RECIPE.md) | P300 auditory or visual oddball | `experimental` | ERP CORE P3 group analysis and numerical benchmark are recorded in the recipe |
| [n170-faces](n170-faces/RECIPE.md) | Face selectivity, faces versus non-face controls | `validated` | OpenNeuro ds000117 and ERP CORE N170 group analyses |
| [n170-face-inversion](n170-face-inversion/RECIPE.md) | Upright versus inverted faces | `experimental` | Predicted outputs; end-to-end validation pending |
| [n400-semantic](n400-semantic/RECIPE.md) | Semantic priming, unrelated versus related words | `validated` | ERP CORE N400 group analysis |
| [ern-flankers](ern-flankers/RECIPE.md) | Conflict N2, response-related negativity, and frontal theta | `validated` | Single-subject conflict demonstration and a separate group error-versus-correct ERN analysis |
| [alpha-attention-cueing](alpha-attention-cueing/RECIPE.md) | Posterior alpha modulation during spatial attention | `experimental` | Predicted outputs; end-to-end validation pending |
| [resting-microstate](resting-microstate/RECIPE.md) | Resting microstate maps and temporal parameters | `validated` | PhysioNet EEGBCI eyes-closed analysis |
| [resting-spectral-connectivity](resting-spectral-connectivity/RECIPE.md) | Spectral power, aperiodic fits, and debiased wPLI | `validated` | EEGBCI alpha-reactivity validation; the recipe records separate aperiodic and connectivity checks and their limitations |
| [complexity-anesthesia](complexity-anesthesia/RECIPE.md) | Continuous complexity and entropy measures | `validated` | EEGBCI eyes-open versus eyes-closed check; the anesthesia contrast has not been tested here |
| [sleep-stage-spectral](sleep-stage-spectral/RECIPE.md) | Sleep stage spectra, 30–45 Hz aperiodic slope, NREM sleep spindles, and LOSO 5-stage classification | `validated` | PhysioNet Sleep-EDF Expanded Night 1 group analysis (N=10, SC4001–SC4091) |

For face selectivity, use `n170-faces`. Face inversion is a different contrast and has its own `n170-face-inversion` recipe.

Recorded [validation scripts and results](https://github.com/dengzhe-hou/auto-eeg-analysis/tree/995f53d42cc74205b164e8711d4b289b8c2ad3a1/tools/validation) and [numerical comparisons](https://github.com/dengzhe-hou/auto-eeg-analysis/tree/995f53d42cc74205b164e8711d4b289b8c2ad3a1/tools/benchmark) remain in a fixed public snapshot. The [benchmark record](https://github.com/dengzhe-hou/auto-eeg-analysis/blob/995f53d42cc74205b164e8711d4b289b8c2ad3a1/docs/BENCHMARK.md) and current [certification levels](../docs/CERTIFICATION_LEVELS.md) explain how those checks relate to the certified core. A recipe's status does not replace its configuration-specific validation notes.

## Anatomy of a recipe

Every shipped recipe has these files:

```text
recipes/<recipe-name>/
├── RECIPE.md       # version, data requirements, pipeline, claims, figures, limitations
└── citation.bib    # references for the analysis
```

The `ern-flankers` recipe also has [a regression test](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/299c787/recipes/ern-flankers/tests/test_ern_flankers.py). Historical validation scripts, figures, and result JSON files are linked from each recipe; they are not bundled into every recipe directory. Raw validation datasets are obtained separately. Current [worked examples](../docs/EXAMPLES.md) include executable case and replay helpers.

For new recipes, start from the [recipe template](_template/RECIPE.md). A contribution can add `validation/README.md` with dataset access instructions, `reference_figures/` with its reference outputs, and `tests/` with a numerical regression check. These are contribution assets, not directories present in every existing recipe.

## Contributing a recipe

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for the full three-stage workflow (**Propose, Build, Review**) and AI tool rules. Short version:

1. Optionally open a short proposal issue describing the paradigm, public dataset and licence, and planned contrasts before writing code (required for any future `v1.0` manuscript call).
2. Fork the repo, copy `recipes/_template/` to `recipes/<your-paradigm-name>/`, and set status to `experimental`.
3. Fill in `RECIPE.md` and `citation.bib` with verified references and dataset licence details.
4. Validate against at least one publicly available dataset without committing raw participant data, and add regression tests under `tests/`.
5. Open a PR with **Allow edits by maintainers** enabled, attaching the proposal link, parameters, execution command, numerical results, test outcomes, and AI tool disclosure. Maintainers upgrade a recipe to `validated` only after independent reproduction and review.

Merged recipes ship on the `v0.4.x` community track and are credited in the recipe `contributors` field, the Git history, the release notes, and `CITATION.cff` at release. The `v0.3.x` track is frozen for the current *Scientific Data* manuscript, and academic paper authorship is handled separately and is not conferred automatically by merging a PR; see [Authorship, credit, and recognition](../CONTRIBUTING.md#authorship-credit-and-recognition).

## Recipes and project analysis plans

- A **recipe** is a reusable artifact written once and applied to many datasets.
- **ANALYSIS_PLAN.md** specifies the analysis and claims for one study, dataset, and team. It is a preregistration only if you register it before the relevant analysis.

When you run a recipe on your data, AEA instantiates it into an `ANALYSIS_PLAN.md` with your dataset, marker mapping, and parameters. The plan distinguishes each recipe suggestion from the approved study value and records its source and consuming stages. Missing scientific choices remain unresolved; an event code observed in a file header does not establish its condition meaning. Approve a new plan before execution; preserve an already approved plan and record proposed changes separately.

During unattended work, record questions under `待我决定` in the plan and run log, and continue independent authorized work. An unresolved ICA policy, channel substitution or trial gate blocks its dependent stage, not all header inspection or already approved work. Each stage records the exact saved input/output paths so statistics, figures and reports can be traced back to the same run. Neither a recipe's suggested value nor its historical validation result substitutes for the user's study decision.

## Recipe versioning

Recipes are versioned with semantic versioning (`v1.0.0`). Breaking changes (e.g., adding required marker codes) bump major; new optional fields bump minor; bug fixes / clarifications bump patch. The recipe file declares its version in YAML frontmatter, and AEA records the version in every reproducibility receipt.
