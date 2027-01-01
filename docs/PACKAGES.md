# Install AEA packages

## Python resource package

Use Python 3.10 or newer in your existing analysis environment.

```sh
python -m pip install auto-eeg-analysis
aea-eeg init ./my-eeg-study --agent codex
cd my-eeg-study
```

Use `--agent claude` for Claude Code or `--agent both` for both clients. The
command creates a new project containing 22 skills, 10 recipes, templates and
tools, then registers project-local skill links. Existing nonempty folders are
refused. Start your separately installed coding client inside the new project.

The default package has no scientific runtime dependencies. Reuse an existing
MNE environment. To create a new Conda environment from the copied specification,
run `conda env create -f environment.yml` and `conda activate aeais` in the project.
Alternatively install the existing analysis dependency set with
`python -m pip install 'auto-eeg-analysis[analysis]'`.

For [one-command recipes](RECIPES_CLI.md), install the analysis dependencies and run
`aea-eeg run-recipe` with your approved plan.

Read `AGENT_GUIDE.md` and approve a study-specific plan before computation.
The package version is separate from retained validation and plugin versions.
`aea-eeg --version` reports the resource source commit.

The [PyPI page](https://pypi.org/project/auto-eeg-analysis/0.3.4/) contains release files. Version 0.3.4 updates the BIDS export, decoding,
microstate, workflow resumption and time-frequency procedures. Earlier versions
remain available from the PyPI release history.

## MATLAB toolbox preview

Download the [AEA 0.1.3 toolbox](https://github.com/dengzhe-hou/Auto-EEG-Analysis/releases/download/eeglab-v0.1.3-preview/AEA_MATLAB_EEGLAB_0_1_3_preview.mltbx) and install the `.mltbx` file in MATLAB.
The candidate was built and checked with Windows MATLAB R2026a Update 2.

Run `aea_setup` with the folder containing your `eeglab.m`. Existing AEA plugin
files are retained. Native MATLAB requires adapter 0.1.3 or newer. Restart
EEGLAB after a new plugin installation. In Tools > AEA > Settings, use the
path returned by `aea_library_root` as the AEA checkout folder.

Choose backend `matlab`, leave Python blank, and select your installed and
signed-in Codex CLI or Claude Code executable. Export a dataset to a new study,
approve the analysis plan, then open the saved report from EEGLAB.

The native helper covers explicit ERP means from existing epochs. The broader
resource library primarily uses MNE-Python. See [native MATLAB coverage](MATLAB_NATIVE.md)
and the [toolbox setup guide](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/main/extensions/matlab/README.md).
The [File Exchange listing](https://www.mathworks.com/matlabcentral/fileexchange/185187-aea-for-matlab-and-eeglab) provides the GitHub source.
Use the linked GitHub release for the tested `.mltbx` installer.

## Public versions and archives

| Entry | Published version or source | What it contains |
| --- | --- | --- |
| [GitHub](https://github.com/dengzhe-hou/Auto-EEG-Analysis) | `main`, changing with commits | Current source and documentation. Record the commit used. |
| [GitHub stable release](https://github.com/dengzhe-hou/Auto-EEG-Analysis/releases/tag/v0.3.4) | `v0.3.4`, tagged 2 January 2027 | Source commit of the PyPI 0.3.4 package. [v0.3.2](https://github.com/dengzhe-hou/Auto-EEG-Analysis/releases/tag/v0.3.2) remains available as an earlier fixed release. |
| [PyPI](https://pypi.org/project/auto-eeg-analysis/0.3.4/) | `0.3.4` | Resource installer and project initialization. Bundled resources come from `3a6c66285b32447790602c123279ea9c0b2517b6`. |
| [EEGLAB catalogue](https://sccn.ucsd.edu/eeglab/plugin_uploader/plugin_list_all.php) | Adapter `0.1.3` | EEGLAB menu extension. Connect it to a matching AEA resource checkout and coding client. |
| [FieldTrip directory](https://www.fieldtriptoolbox.org/extensions/) | External extension listing, merged 7 November 2026 | AEA entry linking to its independently maintained source and support. |
| [MATLAB toolbox](https://github.com/dengzhe-hou/Auto-EEG-Analysis/releases/tag/eeglab-v0.1.3-preview) | `0.1.3 preview` | `.mltbx` containing the adapter and resource library, with installation helpers. |
| [File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185187-aea-for-matlab-and-eeglab) | GitHub `main` source | Source download and a link to the tested `.mltbx`. Its listing version can advance separately from the binary preview. |
| [Session outcomes and recount scripts](https://doi.org/10.5281/zenodo.25829722) | `1.0.0`, 31 December 2026 | Saved session outcomes, selected aggregate statistics and recount scripts for *Reusable skills for EEG analysis with AI agents*. No EEG signals, tested software snapshot, original plans, generated programs or first deliveries; the complete archive is not yet public. |
| [Older Zenodo archive](https://doi.org/10.5281/zenodo.24012489) | Snapshot `2026-11-06`, published 7 November 2026 | Frozen resources and validation records for the 600-session study and retained ERP evaluations; downloads restricted. |
| [Website](https://dengzhe-hou.github.io/Auto-EEG-Analysis/) | GitHub Pages from `docs/` | Current usage guidance and links to these releases and archives. |

FieldTrip accepted the directory entry in [PR #968](https://github.com/fieldtrip/website/pull/968). The [MNE directory request](https://github.com/mne-tools/mne-python/pull/14504) remains open as of 7 November 2026.

Software, adapter and archive versions identify different objects. The new result
record is separate from the software packages and the older frozen archive.
Downloads from the older record (10.5281/zenodo.24012489) are restricted. For the numerical and behavioural configurations actually checked,
see [validation coverage](CERTIFICATION_LEVELS.md).

### Cite the material used

Use [CITATION.cff](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/main/CITATION.cff)
for the software and record the actual release or source commit. Cite
[10.5281/zenodo.25829722](https://doi.org/10.5281/zenodo.25829722), version 1.0.0,
when using the saved results and recount scripts. Cite the older record,
[10.5281/zenodo.24012489](https://doi.org/10.5281/zenodo.24012489), only when referring
to that fixed resource and validation archive; its downloads are restricted. The [all-version DOI](https://doi.org/10.5281/zenodo.24012488) identifies
the archive series. Recipe source papers and original datasets retain their own
citation requirements.

### Keep public entries aligned

Maintain source and documentation in GitHub. The website deploys from `docs/`,
and the current File Exchange connection follows the default branch. PyPI
packages, EEGLAB catalogue updates and `.mltbx` assets require their own release
steps. Build matching packages from the recorded source and update the links
and this version table when publishing them.

Keep published archives fixed. Add a new Zenodo version for a subsequent
archival snapshot rather than describing the existing record as current source.
