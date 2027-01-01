---
recipe: wearable-artifacts
version: 0.1.0
paradigm: Cue-locked ocular and jaw-muscle artifacts across wearable EEG devices
references:
  - "Lee et al. (2026). EEG dataset of consumer- and research-grade systems. Scientific Data 13:595. doi:10.1038/s41597-026-06962-5."
contributors:
  - "Anas Bedraoui"
license: CC-BY-4.0
status: validated
---

# Recipe: `wearable-artifacts`

Quantify how instructed blinking and jaw clenching alter left-frontal
EEG relative to a pre-task baseline, and compare the size of those changes
within the same participant across three acquisition systems. The recipe
extends the published artifact-detection protocol with a deterministic,
participant-level analysis and explicit physical-unit/event checks. It
does not estimate clinical diagnostic accuracy or classify true blink events.

The recorded validation uses NEMAR `nm001677/v1.0.0`. The settings below
define the supported method; the approved `plan.example.json` declares them
and the named participants. Before applying the method to another dataset,
verify the channel, physical unit, repetition cue and rest definitions.
Do not infer missing markers or select a device based on its observed score.

## What this recipe needs

- Data: the 30 de-identified adults in the pinned public dataset, each with
  the EB (eye blink) and BT (jaw clench) recordings for BLP (BrainLink Pro),
  DSI (DSI-24), and MW2 (MindWave Mobile 2), plus their matching
  `channels.tsv` and `events.tsv` files.
- Channel: Fp1 on DSI; the single `Electrode` channel on BLP and MW2
  corresponds to Fp1 according to Lee et al. Native rates are 300 Hz and
  512 Hz, respectively. Preserve the acquisition reference (no average
  reference, which is not applicable to a single channel).
- Event contract: code 1 begins pre-rest, 2 marks task preparation, twenty
  code-3 cues mark repetitions, 4 begins post-rest and 5 ends the session.
  The native zero-based `sample` column and `onset` must agree within
  0.001 sample. The end marker may coincide with the exclusive recording
  endpoint; analysis windows may not extend beyond it.
- All six recordings and their sidecars must exist for every prespecified
  participant; missing data, incompatible units, non-finite signal and
  invalid windows stop the run. No imputation or post hoc exclusions.
  Muse2 is not used because its left frontal electrode is AF7, and FX2
  is not used because the NEMAR conversion lacks the structured events.

## Pipeline

1. Load EDF with MNE using an explicit microvolt declaration for the selected
   channel, verified against the channel sidecar. MNE converts to volts;
   convert once to µV for feature extraction. A blank EDF physical dimension
   is not evidence for volts. The independent regression reads digital and
   physical extrema from the EDF header and checks the conversion directly.
2. Use native-rate, half-open two-second windows beginning at each of the
   twenty task cues. For baseline, use 20 two-second pseudo-cue windows
   starting one second after code 1 and spaced three seconds apart. Verify
   all windows remain within their declared phase and do not overlap.
   Cue timing indicates instructed performance, not measured movement onset.
3. Preserve the artifact of interest; do not run ICA or omit high-amplitude
   epochs. Blinks: zero-phase 4th-order Butterworth 0.5–8 Hz bandpass
   (SOS applied to the continuous trace), followed by the 95th minus 5th
   percentile amplitude (µV) in each window. Jaw clench: a Hann-window
   periodogram on each window, constant detrending, PSD in µV²/Hz; integrate
   the bins in [20,45) Hz using their native 0.5 Hz spacing (µV²). The
   bands avoid the 60 Hz line frequency without claiming artifact isolation.
4. For each participant/device/task, compute log2(median(cue features) /
   median(rest features)); retain all window values as machine-readable
   evidence. Zero or non-finite feature values fail the fixed analysis.
5. Report the across-person median and 95% percentile bootstrap interval
   (10,000 resamples, seed 20261230). The sample unit is the participant,
   not the repeated cues. Two-sided exact sign tests omit ties and use
   Holm adjustment across the six within-device hypotheses. Separately,
   compute paired consumer-minus-DSI differences in log2 ratio and apply
   Holm across those four comparisons. Those contrasts measure differences
   in relative feature changes, not device superiority or sensitivity.
6. Split pre-rest windows into alternating groups as a descriptive
   pseudo-cue negative control; report the group median log2 ratio. This
   controls one obvious time-window artifact but is not a clinical specificity
   test, and rest itself need not be artifact-free.

## Claims and figures

| ID | Claim / question | Contrast | Inference |
|---|---|---|---|
| C1 | Low-frequency robust amplitude is greater during blink cues | Cue / pre-rest in each of three devices | Participant medians, bootstrap CI, exact sign test |
| C2 | High-frequency energy is greater during jaw-clench cues | Cue / pre-rest in each device | As C1; shared six-test Holm family |
| C3 | Relative feature changes differ across acquisitions | BLP–DSI and MW2–DSI paired log2 ratios, for each task | Median paired differences, bootstrap CI, Holm-adjusted sign tests |
| QC | Alternating pre-rest windows have similar group medians | Even/odd baseline windows | Descriptive negative control only |

Figure F1 shows each participant's log2 ratio connected across the three
acquisitions, with the group median overlaid. Zero indicates no task/rest
difference. [Reference figure](validation/reference-figure.svg).

## Execution and recorded validation

From the repository root, after installing the analysis dependencies and
required figure fonts (see [figure fonts](../../docs/EXAMPLES.md#prepare-the-figure-fonts)):

```bash
python recipes/wearable-artifacts/validation/download.py /path/to/nemar-data
python tools/run_recipe.py wearable-artifacts \
  --plan recipes/wearable-artifacts/plan.example.json \
  --data /path/to/nemar-data --output wearable-run
AEA_WEARABLE_DATA=/path/to/nemar-data python -m pytest recipes/wearable-artifacts/tests/ -v
```

The same method is available through `aea-eeg run-recipe wearable-artifacts`
with the approved plan, data root and new output directory. Its receipt,
saved plan, input SHA-256 manifest, evidence arrays, figures and citation
file are retained in the run directory. The fixed reference result and
dataset checks are described in [validation/README.md](validation/README.md).
The recorded numerical values are regression checks for this dataset and
configuration, not criteria for conclusions on new data.

## Limitations

- This is a technical artifact challenge in healthy adults, not patient
  diagnosis or clinical-grade validation. Task cues are not independent
  ground-truth blink or EMG measurements. The EEG feature is not a direct
  measure of ocular or muscle activation.
- The recording systems have different hardware, references, electrode
  contacts and acquisition order; DSI was always third. Relative feature
  changes do not isolate hardware effects or establish interchangeability.
- No inference about per-cue detection accuracy, alpha reactivity, motion
  robustness, or untested devices is supported. The prespecified cohort is
  not an independent replication cohort from the source study.
- Baseline ratios depend on background noise as well as cue amplitude.
  Keep absolute medians in physical units alongside ratios.
- Participants may have repeated trials within a recording; the bootstrap
  and sign tests operate only across participant-level contrasts.

## Changelog

- **v0.1.0** (2026-12-30): Initial validated recipe for 30 participants and
  three left-frontal acquisitions.
