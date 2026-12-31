# AEA software used for the November validation

This kit reconstructs the software supplied to the AEA arm of the November continuous-analysis comparison. It contains the changes to [Auto-EEG-Analysis at b52df1c](https://github.com/dengzhe-hou/Auto-EEG-Analysis/tree/b52df1cef9ce283a254e047c606ebc60dc2b9562), a manifest and a local exporter. The tested copy included uncommitted edits. Using the public commit alone or the latest release would give a different tree. The kit contains no experiment inputs, session records or grading files. The public parent itself includes processed research data, as described below.

## Reconstruct the files

Use Git and Python 3.9 or later. The script uses only the Python standard library. Run these commands in an empty working directory.

```sh
git clone https://github.com/dengzhe-hou/Auto-EEG-Analysis.git aea
python -B aea/paper-support/evaluated-software-20261112/restore.py restore aea aea-november
python -B aea/paper-support/evaluated-software-20261112/restore.py verify aea aea-november
```

On Linux and macOS, use `python3` if `python` is not available. On Windows, `py -3` can replace `python`. Only the clone needs network access, and it must include the full history. The output directory must be new and outside the clone.

Verify before running anything that writes into the restored tree. Success reports 288 files and 5,024,724 bytes. The check returns nonzero for a missing, extra or modified file, or for a different executable bit on Linux and macOS. On Windows, executable bits are checked in Git only.

If you copy the kit elsewhere, keep all five files together and preserve `aea.patch` as bytes, including its mixed line endings.

The exporter loads the commit into a temporary index, applies the patch there, checks the resulting Git object IDs and modes against `manifest.tsv` and writes the raw blobs. This adds objects to the clone without checking out files or changing its normal index, history or remote. The public commit has 291 files. The validation copy omitted `.gitattributes`, `.gitignore` and the six paths under `.github/`. It changed 15 files and added five tests. The resulting directory contains no `.git` database. A few repository maintenance tests and the Git-dependent replay capture routine expect a checkout and can fail in this layout.

## Why avoid a normal checkout

A successful working-tree `git apply` can still change line endings. In separate Windows clones, 172 files differed with `core.autocrlf=true` and one with `false`. The latter was `tools/env/check_env.ps1` because the public attributes force CRLF for PowerShell. The tested copy used LF there and CRLF for `deploy_report.ps1`. Raw export matched all 288 files. The optional `from-checkout` diagnostic copies an already patched checkout into a new directory and tests it against the same raw objects. Use `restore` for reconstruction.

## Provenance and scope

The snapshot is preserved for comparison. It still mentions the restricted Zenodo record and a validation page absent from the tested tree. Neither link provides this kit or implies access to restricted data. No current DOI or access claim should be inferred from the historical text.

* Preserve the [AEA MIT notice](https://github.com/dengzhe-hou/Auto-EEG-Analysis/blob/b52df1cef9ce283a254e047c606ebc60dc2b9562/LICENSE) for project code, including the copyright of Dengzhe Hou and AEA contributors (2026). Recipes identify AEA core and carry separate [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en) notices. Preserve the source links and mark changes. Retain the [Source Sans 3 notice](https://github.com/google/fonts/blob/main/ofl/sourcesans3/OFL.txt) and font license.
* The public commit, but not this patch, contains results derived from ERP CORE, including individual condition averages and differences. Credit Kappenman, E., Farrens, J., Zhang, W., Stewart, A. X., and Luck, S. J. (2020), [ERP CORE: An Open Resource for Human Event-Related Potential Research](https://doi.org/10.31234/osf.io/4azqm), and the [data](https://doi.org/10.18115/D5JW4R). The [project site](https://erpinfo.org/erp-core) and the [license in the BIDS folder](https://osf.io/download/2ybeq/) specify [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en), while one [dataset description](https://osf.io/download/scqw7/) says CC BY 4.0. The MIT license of the AEA code does not cover these data.

This procedure verifies a software snapshot. It does not reproduce the agent sessions, numerical analyses or evaluation scores.
