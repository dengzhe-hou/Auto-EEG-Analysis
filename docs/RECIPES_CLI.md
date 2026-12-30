# Run an AEA recipe from the command line

Use a Python environment with the analysis dependencies, Arial or Helvetica, and the raw recordings
that your study is approved to use. The runner reads your analysis plan,
recomputes the selected workflow and writes its delivery to a new directory.

```sh
aea-eeg run-recipe n400-semantic --plan recipe-run.json --data /path/to/raw --output run-001
```

Use `python -m auto_eeg_analysis run-recipe` in an installed environment or
`python tools/run_recipe.py` from a source checkout. Run `aea-eeg path` to
locate the shipped recipe plans and method documentation. Each plan has
`recipe` and `method`, and the requested recipe must agree with the approved
plan. Paths to recordings, raw event files and calibration files are relative
to `--data`. A named JSON file supplied as `analysis_plan`, `group_test` or
`face_plan` is relative to the recipe plan file. Absolute paths are accepted
for existing inputs. Example paths, participant rosters, trial selection and
frequencies require approval for your study.

## Methods

| Recipe | Method | Supported execution and input plan |
| --- | --- | --- |
| [Alpha attention cueing](../recipes/alpha-attention-cueing/RECIPE.md) | `spatial-attention` | Wöstmann BrainVision recordings, source event TSV and author trial information MAT per run. Refits ICA and AutoReject, keeps trial decisions, calculates Morlet power and runs the approved alpha and gated joint theta/beta tests. |
| [Complexity and anesthesia](../recipes/complexity-anesthesia/RECIPE.md) | `propofol` | Paired awake eyes-closed and sedated multichannel BrainVision recordings, one raw file per state. Refits cleaning, computes the six documented metrics and runs paired tests with BH correction. |
| [ERN flankers](../recipes/ern-flankers/RECIPE.md) | `erp-core` | ERP CORE responses, error minus correct, mean amplitude. Pass the approved ERP CORE ERN analysis plan. |
| [MMN oddball](../recipes/mmn-oddball/RECIPE.md) | `erp-core-mmn`, `pursue-mmn` | ERP CORE EEGLAB recordings with per-person event TSVs and an approved MMN profile, or PURSUE EEGLAB plus the standard events, channels and EEG sidecars. Computes deviant-minus-standard ERP and group inference. |
| [N170 face inversion](../recipes/n170-face-inversion/RECIPE.md) | `fast` | FAST BIDS BDF with EEG JSON and event TSV next to each recording. Refits ICA and AutoReject and performs the approved three amplitude comparisons and latency measurements. |
| [N170 face selectivity](../recipes/n170-faces/RECIPE.md) | `erp-core`, `fast` | ERP CORE faces minus cars, or FAST faces minus objects with equal weighting of orientations. FAST requires a `face_plan` with the approved `roi` and `mean_window_s`. |
| [N400 semantic priming](../recipes/n400-semantic/RECIPE.md) | `erp-core` | ERP CORE unrelated versus related target words. Pass the approved ERP CORE N400 analysis plan. |
| [P300 oddball](../recipes/p300-oddball/RECIPE.md) | `erp-core` | ERP CORE visual target versus standard. Pass the approved ERP CORE P3 analysis plan. |
| [Resting microstates](../recipes/resting-microstate/RECIPE.md) | `resting-microstate` | MPI LEMON eye-closure blocks and an independent `calibration_template` or `calibration_recording`. Computes backfit labels, temporal parameters, and transitions. |
| [Resting spectra and connectivity](../recipes/resting-spectral-connectivity/RECIPE.md) | `resting-spectral` | MPI LEMON BrainVision blocks or Mumtaz pairs of native EDFs. Computes Welch spectra, aperiodic exponents, debiased wPLI and the approved group inference. |
| [Sleep macro- and micro-architecture](../recipes/sleep-stage-spectral/RECIPE.md) | `sleep-edf` | Overnight polysomnography EDF/BDF/FIF recordings with R&K or AASM hypnogram annotations (`.edf` or `.tsv`). Computes AASM macro-architecture, Hann-windowed Welch stage spectra, 30–45 Hz aperiodic exponents, NREM sleep-spindle detection, BH-FDR paired contrasts and leak-free LOSO 5-stage classification. |

The installed methods execute the workflows in this table. Other formats
and contrasts can use the matching procedures through `eeg-recipe`. The
Flankers conflict N2 and theta analysis and auditory P3b use those procedures.
The [approved ERP plan](APPROVED_ERP.md) defines the four ERP CORE
mean-amplitude variants and their numerical constraints. Each of those
entries also requires `internal_atol_uv` for the repeat calculation check.

## Prepare the plan

Every recipe directory contains `plan.example.json`. Copy it, replace the
recording paths and roster, and check the parameters against the approved
analysis. The example input lists show the file shape. Include the complete
approved participant set in a real group analysis.

- `erp-core` uses the existing plan schema from [approved ERP execution](APPROVED_ERP.md).
  The recording root holds `CHANGES`, the task event sidecar and the BIDS participant
  folders. For `erp-core-mmn`, the plan instead contains `people` and an MMN
  `analysis_plan` with `profile`, `baseline_s` and
  `epoch_reject_peak_to_peak_uv`.
- `pursue-mmn` accepts `case` and a `people` array. Each person specifies
  `subject`, `recording`, `event`, `channels` and `sidecar`. The installed
  path uses the approved PURSUE Fz/Cz and native-code 70/80 analysis.
- `fast` requires `people`, `preprocessing` and `group_test`. The example
  contains the supported preprocessing values. The BDF sidecar supplies the
  line frequency. For face selectivity, use the same input shape and include
  `face_plan`. The summary waveform uses the channels and interval from the
  primary displayed contrast.
- `spatial-attention` takes `people`, `minimum_retained_per_side` and
  `group_test`. It derives native event and sample maps from the original run
  files and checks them against `native_events` if provided. Cue codes, ICA and
  power settings follow the supported recipe method. Supply each verified
  acquisition run explicitly. A cue is retained for power analysis only if
  the extended epoch contains the full Morlet support inside recorded EEG.
  The trial table records any retained AutoReject trials excluded at this step.
- `propofol` takes `people` with explicit paired states `awake.raw` and
  `sedated.raw`. Use the documented anesthesia configuration for cleaning and
  inference. A state can specify an `approved_cleaning` directory relative to
  `--data`, containing its approved `CLEANING.json` and `cleaning-ica.fif`.
  The runner reapplies the recorded bad-channel and ICA decisions to the
  original EEG before recalculating the metrics. Other states refit cleaning.
  This method requires AntroPy and SpecParam as listed in
  [optional analysis dependencies](../tools/env/requirements-optional.txt).
- Resting workflows take `people` and `analysis_plan` with the actual
  channel labels, cleaning and analysis settings. For MPI LEMON provide the
  native sampling rate and recording sample count plus the actual start and
  exclusive stop sample for each state block. Keep the published BrainVision
  header, waveform and marker files together. When the LEMON header uses older
  acquisition names, the runner uses the published companion files with the
  same stem as the header. For Mumtaz provide the native EO and EC recording
  paths, sampling rates and sample counts. For microstates,
  the approved calibration file or recording comes from outside the analysis
  participants. A raw calibration recording has the same MPI LEMON fields as
  one person and uses the plan's explicit GFP and clustering settings.
- `sleep-edf` takes `people` (each specifying `subject`, `psg`, and optional
  `hypnogram`) and `analysis_plan` with `channels`, `primary_channel`, optional
  `posterior_channel`, preprocessing filter cutoffs, 30 s epoching and outer
  wake trimming (`trim_wake_min`), Hann-windowed Welch spectral and 30–45 Hz
  aperiodic settings, spindle-detection thresholds, and LOSO LDA shrinkage
  parameters. It runs on core dependencies only (`mne`, `numpy`, `scipy`,
  `matplotlib`).

SpecParam is also required by the full resting spectral method. Read
[installation](PACKAGES.md) for scientific dependencies and [figure fonts](EXAMPLES.md#prepare-the-figure-fonts) for export. Real raw data and
any required independent calibration inputs are supplied separately.

## Read and retain the delivery

`RECIPE_RUN.json` records the resource revision, method, input root, versions
and paths actually produced. It is written after the method's checks pass.
`REPORT.md` links the saved plan, numerical result and evidence. Figures are
drawn from the saved arrays or participant table, and exported as PDF, SVG
and PNG. The output includes the recipe citations and the actual
`approved-plan.json`, with any JSON subplans expanded.

Keep the approved raw input mapping, the same AEA revision, dependency
versions, and the outputs. Use the replay script with the same installed
environment and a new output directory.

```sh
python run-001/replay_recipe.py --data /path/to/raw --output run-002
```

The script reads its adjacent approved plan. The bounded ERP CLI's dedicated
[resume command](APPROVED_ERP.md#execute-an-approved-erp-plan) can recover
the ERP portion of an interrupted run. Retain unfinished outputs so the
failed step and completed participant files can be identified.
