# Auto EEG Analysis (AEA)

AEA provides reusable EEG analysis skills and study recipes for large language
model coding agents. MNE-Python is the primary computation backend. Selected
EEGLAB and FieldTrip routes are described in the bundled documentation.

This package installs the resource library and a project initialization command.
It includes 22 skills, 11 study recipes, analysis helpers, templates and setup
documentation. It does not install or configure a model client or an account.

## Install and create a project

Use Python 3.10 or newer in an environment of your choice.

```sh
python -m pip install auto-eeg-analysis==0.3.5
aea-eeg init ./my-eeg-study --agent codex
cd my-eeg-study
```

Use `--agent claude` for Claude Code or `--agent both` for both clients.
The command copies the library into a new or empty directory and creates
project-local skill links using AEA's existing installer. Existing nonempty
directories are refused. It does not change global client configuration.
`python -m auto_eeg_analysis` accepts the same arguments as `aea-eeg`.

The default installation has no scientific runtime dependencies. Reuse your
existing MNE environment, use the included `environment.yml` to create one,
or install the analysis dependencies from the existing environment specification.

```sh
python -m pip install 'auto-eeg-analysis[analysis]==0.3.5'
```

Read `AGENT_GUIDE.md`, select procedures through `RESOURCE_INDEX.md`, and approve
the study-specific analysis plan. Start the separately installed coding client
from the initialized project directory. `aea-eeg path` shows the installed
resource directory.

## Run a recipe

After installing the analysis dependencies, execute a supported method with
`aea-eeg run-recipe RECIPE --plan PLAN --data DATA --output RUN`. The bundled
`docs/RECIPES_CLI.md` describes the input and output files for all eleven recipes.

## Version and evidence

Use `aea-eeg --version` to see the bundled AEA resource revision. Scientific validation records retain their original versions.

The package contains no participant datasets, model credentials or archived model
sessions. The Git repository remains the development source and the place for
contributions and support.

## License and citation

Current code and skills authored solely by Dengzhe Hou use MIT + NO CLAUDE (MITNC-1.0, see LICENSE-HOU). Other contributors’ code and prior MIT releases retain their terms. Study recipes use CC BY 4.0
as stated in `recipes/README.md`. Result files derived from ERP CORE use
CC BY-SA 4.0 as listed in `docs/DATA_LICENSES.md`. Preserve the recipe citations and original
license notices. `CITATION.cff` retains the source repository's citation metadata.

[Project](https://github.com/dengzhe-hou/Auto-EEG-Analysis) ·
[Setup guide](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/main/docs/GETTING_STARTED.md) ·
[Validation coverage](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/main/docs/CERTIFICATION_LEVELS.md)
