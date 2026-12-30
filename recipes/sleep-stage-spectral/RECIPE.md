---
recipe: sleep-stage-spectral
version: "0.1.0"
paradigm: Overnight sleep EEG macro-architecture, stage-resolved spectral power, 30–45 Hz aperiodic slope, NREM sleep-spindle detection, and leave-one-subject-out (LOSO) 5-stage classification
status: validated
min_channels: 1
min_sfreq: 100
min_duration_s: 3600
required_markers: []   # continuous overnight PSG paired with 30 s R&K or AASM hypnogram annotations
references:
  - "Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. IEEE Transactions on Biomedical Engineering, 47(9), 1185–1194. https://doi.org/10.1109/10.867928"
  - "Iber, C., Ancoli-Israel, S., Chesson, A. L., & Quan, S. F. (2007). The AASM Manual for the Scoring of Sleep and Associated Events: Rules, Terminology and Technical Specifications (1st ed.). American Academy of Sleep Medicine."
  - "Lendner, J. D., Helfrich, R. F., Mander, B. A., Romundstad, L., Lin, J. J., Walker, M. P., Larsson, P. G., & Knight, R. T. (2020). An electrophysiological marker of arousal level in humans. eLife, 9, e55092. https://doi.org/10.7554/eLife.55092"
  - "Lacourse, K., Delfrate, J., Beaudry, J., Peppard, P., & Warby, S. C. (2019). A sleep spindle detection algorithm that emulates human expert spindle scoring. Journal of Neuroscience Methods, 316, 3–11. https://doi.org/10.1016/j.jneumeth.2018.08.014"
  - "Warby, S. C., et al. (2014). Sleep-spindle detection: crowdsourcing and evaluating performance of experts, non-experts and automated methods. Nature Methods, 11(4), 385–392. https://doi.org/10.1038/nmeth.2855"
  - "Vallat, R., & Walker, M. P. (2021). An open-source, high-performance tool for automated sleep staging. eLife, 10, e70092. https://doi.org/10.7554/eLife.70092"
contributors:
  - "Junhao Chen <junhao-c24@mails.tsinghua.edu.cn>"
license: CC-BY-4.0
---

# Recipe: `sleep-stage-spectral` — Sleep Macro- & Micro-Architecture Spectral, Spindle, and LOSO Staging

[Run the installed method](../../docs/RECIPES_CLI.md#methods) with the [example plan](plan.example.json).

> Human sleep unfolds across stereotyped 30-second macro-architectural stages (Wake, N1, N2, N3, REM) accompanied by large, reproducible neurophysiological signatures: slow-wave delta dominance (0.5–4 Hz) during N3 deep sleep, sigma-band power (11–16 Hz) and discrete 0.5–2.0 s sleep spindles during N2 sleep, steepening of the high-frequency aperiodic 1/f spectral slope (30–45 Hz) from wakefulness to N3 sleep, and posterior alpha (8–12 Hz) attenuation at sleep onset. This recipe standardizes overnight polysomnography (PSG) preprocessing, R&K-to-AASM 5-stage mapping, outer-wake trimming, Hann-windowed Welch PSD estimation, 30–45 Hz aperiodic slope fitting, single-channel NREM sleep-spindle detection, BH-FDR within-subject group statistics, and leak-free Leave-One-Subject-Out (LOSO) 5-stage decoding using core dependencies only (`mne`, `numpy`, `scipy`, `matplotlib`).

The values below are recipe defaults validated on the PhysioNet Sleep-EDF Expanded dataset (`SC4001–SC4091`, Night 1). At run time, record the study's approved parameters and approval source in `ANALYSIS_PLAN.md`; do not treat recipe defaults or historical validation results as automatic study approval.

## What this recipe needs

### Data shape

- **Channels:** ≥ 1 frontal/central EEG derivation (e.g., `EEG Fpz-Cz` in Sleep-EDF, or `F3-M2` / `C3-M2` in clinical AASM PSG). An optional posterior derivation (`EEG Pz-Oz` or `O1-M2`) enables the secondary wake-vs-N2 posterior alpha reactivity check (`S1`) and improves LOSO staging.
- **Sampling rate:** ≥ 100 Hz (Nyquist ≥ 50 Hz, required so the `30–45 Hz` aperiodic slope fit stays cleanly below the anti-aliasing roll-off and Nyquist frequency).
- **Recording format:** Continuous overnight PSG in `.edf`, `.bdf`, or `.fif` format, paired with sleep-stage hypnogram annotations in EDF+ (`-Hypnogram.edf`), BIDS-style `.tsv` (`onset`, `duration`, `description`), or embedded recording annotations.
- **Stage labels (REQUIRED in hypnogram annotations):**

  | AASM stage | Default R&K / AASM annotation labels | Plain meaning |
  |---|---|---|
  | `W` | `Sleep stage W`, `W` | Wakefulness |
  | `N1` | `Sleep stage 1`, `N1` | Light NREM stage 1 (drowsiness / sleep onset) |
  | `N2` | `Sleep stage 2`, `N2` | NREM stage 2 (sleep spindles & K-complexes) |
  | `N3` | `Sleep stage 3`, `Sleep stage 4`, `N3` | Slow-wave NREM sleep (R&K S3 + S4 merged per AASM) |
  | `REM` | `Sleep stage R`, `REM` | Rapid-eye-movement (paradoxical) sleep |

  Unmapped annotations (such as `Sleep stage ?` and `Movement time`) are explicitly excluded and counted in `epoch_audit.unmapped_duration_s`.
- **Epoch gate:** ≥ 5 retained 30 s epochs per stage (`min_epochs_per_stage = 5`) for a participant to contribute to contrasts involving that stage.

### Subjects

- **N recommended:** ≥ 10 overnight recordings for within-subject group contrasts and subject-held-out LOSO staging evaluation (validated here on `N = 10` healthy Night-1 Sleep-EDF recordings; single-subject runs are supported for macro-architecture and spectral/spindle reporting, with group contrasts and LOSO explicitly reported as `insufficient_pairs` / `not_applicable`).
- **Group structure:** Within-subject paired stage contrasts (`N3` vs `REM`, `N2` vs `REM`, `N3` vs `W`, `W` vs `N2`) plus subject-held-out LOSO cross-validation.

## Pipeline

### 1. Channel selection, padded sleep-window crop, and filtering
- Pick and order the declared EEG derivations (`channels`, e.g., `["EEG Fpz-Cz", "EEG Pz-Oz"]`). Missing required channels raise an error rather than silently shrinking the channel set.
- Before filtering multi-day ambulatory recordings (~22–24 h in Sleep-EDF), optionally crop to `[first_sleep - trim_wake_min - 60 s, last_sleep + trim_wake_min + 60 s]` (`pad_s = 60.0` s on each side to eliminate FIR edge effects inside the analysis window).
- Zero-phase FIR bandpass filter: **0.3–45.0 Hz** (`fir_design="firwin"`, `n_jobs=1`), matching AASM EEG bandwidth while preserving 30–45 Hz high-frequency aperiodic activity. Optional notch filter (`notch_hz: null` by default for 100 Hz Sleep-EDF; set `50.0` or `60.0` if line interference is confirmed in the spectrum).
- **No ICA required:** 1–2 channel bipolar clinical PSG lacks the spatial degrees of freedom required for multi-component ICA. Artifact control relies on explicit peak-to-peak epoch gating (`max_peak_to_peak_uv = 1000.0`, generous enough to preserve high-amplitude N3 slow waves), within-stage median aggregation across epochs, and choosing EOG-robust contrasts (see `C1` vs `S2` below).

### 2. Standardized 30 s epoching & outer-wake trimming
- Map R&K S3 and S4 into AASM `N3` (Iber et al. 2007; Berry et al. 2012) and slice non-overlapping **30.0 s** epochs aligned to annotation onsets.
- Retain **30.0 min** of wakefulness before the first non-W epoch and after the last non-W epoch (`trim_wake_min = 30.0`), following standard Sleep-EDF benchmarking practice (Kemp et al. 2000; Vallat & Walker 2021) so 12–15 hours of daytime wake do not dominate stage counts or classification priors.
- Compute overnight macro-architecture per participant: trimmed recording duration (min), Total Sleep Time (TST, min), Sleep Efficiency (`100 × TST / trimmed recording`, %), and stage proportions of TST (`N1%`, `N2%`, `N3%`, `REM%`).

### 3. Stage-resolved Welch PSD & 30–45 Hz aperiodic slope (`eeg-spectral`)
- Compute per-epoch Welch PSD explicitly with a **Hann window**, **4.0 s segments**, and **50% overlap** (2.0 s overlap, 0.25 Hz frequency resolution; Welch 1967).
- Integrate band powers (`V²`) via trapezoidal integration over:
  - Delta (slow-wave): **0.5–4.0 Hz**
  - Theta: **4.0–8.0 Hz**
  - Alpha: **8.0–12.0 Hz**
  - Sigma (spindle): **11.0–16.0 Hz** (clinical spindle range; overlaps 11–12 Hz with alpha)
  - Beta: **16.0–30.0 Hz**
- Compute relative band powers normalized to total **0.5–30.0 Hz** power, normalized spectral entropy (`0.5–30.0 Hz`), and the **30–45 Hz aperiodic exponent** ($\chi = -\text{slope}$ from closed-form OLS on $\log_{10} P(f) = b - \chi \log_{10} f$, plus $R^2$; Lendner et al. 2020).
- Summarize each participant × stage by the **median across retained epochs** of that stage.

### 4. Automated NREM sleep-spindle micro-event detection
- On `primary_channel` (`EEG Fpz-Cz`), apply 4th-order zero-phase Butterworth SOS bandpass filters for sigma (**11.0–16.0 Hz**) and broadband (**0.3–30.0 Hz**), compute sliding **0.3 s** RMS envelopes and instantaneous relative sigma power (`RMS_sigma² / RMS_broad²`).
- Calibrate a participant-adaptive amplitude gate from N2 baseline statistics: `max(3.5 µV, median_N2 + 1.5 × MAD_N2)` combined with `relative_sigma >= 0.18` (inspired by Lacourse et al. 2019 A7 and Warby et al. 2014).
- Merge candidate bursts separated by `< 0.1 s`, retain events lasting **0.5–2.0 s**, and compute per-stage spindle density (`events/min`), mean duration, mean peak-to-peak amplitude, and zero-crossing frequency.

### 5. Claims to test & statistics

Four pre-specified primary physiological claims are tested across participants using two-sided paired *t*-tests (with exact two-sided Wilcoxon signed-rank checks and Cohen's $d_z$) and Benjamini–Hochberg FDR correction across the four-claim family ($\alpha = 0.05$; Benjamini & Hochberg 1995):

| ID | Claim | Metric (`primary_channel`) | Contrast | Test | Predicted direction |
|---|---|---|---|---|---|
| **C1** | Slow-wave delta dominance | Relative delta (`0.5–4 Hz`) | `N3 − REM` | Paired *t* + Wilcoxon, BH-FDR | Positive (`N3 > REM`) |
| **C2** | N2 spindle-band sigma power | Relative sigma (`11–16 Hz`) | `N2 − REM` | Paired *t* + Wilcoxon, BH-FDR | Positive (`N2 > REM`) |
| **C3** | Aperiodic arousal slope steepening | 30–45 Hz 1/f exponent ($\chi$) | `N3 − W` | Paired *t* + Wilcoxon, BH-FDR | Positive (`N3 > W`) |
| **C4** | N2 sleep-spindle micro-events | Spindle density (`events/min`) | `N2 − REM` | Paired *t* + Wilcoxon, BH-FDR | Positive (`N2 > REM`) |

Two secondary physiological checks are also reported (outside the primary FDR family):
- **S1 (`W − N2` posterior alpha, `EEG Pz-Oz`, `8–12 Hz`):** Occipital alpha attenuation from relaxed wakefulness to N2 sleep.
- **S2 (`N3 − W` relative delta, `EEG Fpz-Cz`, `0.5–4 Hz`):** Explicitly reported alongside `C1` to quantify frontal-polar waking eye-blink contamination in low-frequency `0.5–4 Hz` power when no EOG regression is performed.

### 6. Strict Leave-One-Subject-Out (LOSO) 5-stage classification
- Extract per-epoch features across all declared EEG channels: log10 and relative band powers (`delta`, `theta`, `alpha`, `sigma`, `beta`), band power ratios (`delta/beta`, `theta/alpha`, `sigma/delta`), spectral entropy, 30–45 Hz aperiodic exponent and offset, time-domain Hjorth activity/mobility/complexity, and label-free spindle counts (calibrated strictly across all retained epochs without accessing ground-truth stage labels), augmented with strictly within-subject `[t−1, t, t+1]` temporal context (`[x_t, 0.5(x_{t-1}+x_{t+1}), x_{t+1}-x_{t-1}]`).
- In each LOSO fold, fit feature standardization (`mean`, `std`) and a closed-form shrinkage Linear Discriminant Analysis model (`lda_shrinkage = 0.15`, square-root tempered class priors `prior_power = 0.5`) **strictly on the `N − 1` training subjects** and evaluate on the held-out participant (zero cross-subject or epoch leakage).
- Report per-fold and pooled accuracy, balanced accuracy, macro-F1, Cohen's $\kappa$, per-stage precision/recall/F1, and the pooled 5×5 confusion matrix.

### 7. Figures

| Fig | File | Panels |
|---|---|---|
| **F1** | `figures/recipe-summary.{pdf,svg,png}` ([reference SVG](reference_figures/sleep_stage_summary.svg), [PNG](reference_figures/sleep_stage_summary.png)) | (a) Grand-mean Welch PSD by stage (`0.5–45 Hz`) with delta, sigma, and 30–45 Hz bands shaded; (b) representative overnight hypnogram; (c) pooled LOSO row-normalized 5×5 confusion matrix with macro-F1 and $\kappa$; (d–g) individual paired trajectories and group means for claims C1–C4 in physical units. |

### Stage handoff for each instantiated run

| Stage | Saved input | Saved output / downstream use |
|---|---|---|
| Plan & validation | Approved `plan.json` and raw PSG / hypnogram root | `approved-plan.json` copied verbatim before computation |
| Participant analysis | Raw PSG + hypnogram per subject | `participants/<subject>/PARTICIPANT_FEATURES.npz` and `participant_summary.json` |
| Group stats & LOSO | All participant feature records | `participant_metrics.tsv`, `evidence.npz`, and `result.json` |
| Figures & provenance | `evidence.npz` and `result.json` | `figures/recipe-summary.{pdf,svg,png}`, `citation.bib`, `replay_recipe.py`, `REPORT.md`, and `RECIPE_RUN.json` |

## Validated results (PhysioNet Sleep-EDF Expanded, N = 10)

**Dataset:** Public PhysioNet Sleep-EDF Expanded (`sleep-cassette`, age study, Night 1; Kemp et al. 2000, DOI `10.1109/10.867928`), **N = 10** healthy adults (`SC4001–SC4091`, 9,913 retained 30 s epochs after 30 min outer-wake trimming, 100 Hz, `EEG Fpz-Cz` and `EEG Pz-Oz`). Full tables and provenance live in [`validation/README.md`](validation/README.md) and [`validation/results/`](validation/results/).

**Group overnight macro-architecture (N = 10):** Mean trimmed recording = **495.7 min**, mean TST = **407.7 min**, mean Sleep Efficiency = **81.8%**, stage percentages of TST: **N1 = 9.3%**, **N2 = 52.0%**, **N3 = 19.5%**, **REM = 19.2%**.

### Primary claims C1–C4 and secondary checks S1–S2 (all confirmed)

| ID | Contrast (`Fpz-Cz` unless noted) | Stage A mean ± SD | Stage B mean ± SD | Mean Δ (SEM) | Cohen's $d_z$ | Paired $t_{(9)}$ | $p_{\text{two-sided}}$ | $p_{\text{FDR}}$ | Wilcoxon $p$ | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C1** | Rel. delta (`N3 − REM`) | 0.931 ± 0.024 | 0.713 ± 0.053 | +0.218 (0.015) | **+4.48** | +14.16 | 1.86 × 10⁻⁷ | **7.45 × 10⁻⁷** | 0.0020 | **Confirmed (10/10)** |
| **C2** | Rel. sigma (`N2 − REM`) | 0.044 ± 0.021 | 0.025 ± 0.008 | +0.019 (0.006) | **+1.00** | +3.17 | 0.0114 | **0.0114** | 0.0098 | **Confirmed (9/10)** |
| **C3** | 1/f exponent 30–45 Hz (`N3 − W`) | 1.374 ± 0.723 | 0.163 ± 0.351 | +1.210 (0.203) | **+1.89** | +5.96 | 2.12 × 10⁻⁴ | **4.24 × 10⁻⁴** | 0.0039 | **Confirmed (9/10)** |
| **C4** | Spindle density / min (`N2 − REM`) | 3.304 ± 1.812 | 0.115 ± 0.163 | +3.189 (0.582) | **+1.73** | +5.48 | 3.91 × 10⁻⁴ | **5.21 × 10⁻⁴** | 0.0020 | **Confirmed (10/10)** |
| S1 | Posterior alpha `Pz-Oz` (`W − N2`) | 0.161 ± 0.114 | 0.045 ± 0.016 | +0.116 (0.037) | +1.00 | +3.17 | 0.0113 | — | 0.0020 | Confirmed (10/10) |
| S2 | Rel. delta (`N3 − W`) | 0.931 ± 0.024 | 0.851 ± 0.074 | +0.081 (0.021) | +1.19 | +3.76 | 0.0045 | — | 0.0020 | Confirmed (10/10; EOG bleed in W) |

> **Physiological note on `C1` vs `S2`:** On the frontal-polar `EEG Fpz-Cz` derivation without EOG regression, waking eye blinks elevate `0.5–4 Hz` relative delta during Wake (mean `0.851`), shrinking `N3 − W` (`Δ = +0.081`, $d_z = 1.19$) relative to `N3 − REM` (`Δ = +0.218`, $d_z = 4.48$). Using `N3 − REM` as primary claim `C1` cleanly isolates slow-wave synchronization from waking eye-movement bleed while `S2` documents the unregressed Wake delta behavior explicitly.

### Strict Leave-One-Subject-Out (LOSO) 5-stage classification (N = 10, 9,913 epochs)

- **Pooled accuracy:** **81.3%** (`81.35%`; mean across 10 folds: 81.7%, range 70.8%–90.3%)
- **Pooled balanced accuracy:** **77.8%** (`77.84%`; mean across folds: 78.4%)
- **Pooled macro-F1:** **0.765** (`0.7645`; mean across folds: 0.754)
- **Pooled Cohen's $\kappa$:** **0.747** (`0.7474`; mean across folds: 0.748)
- **Per-stage F1 (Recall / Precision):** `W` **0.895** (85.8% / 93.6%), `N1` **0.473** (48.4% / 46.2%), `N2` **0.862** (81.6% / 91.4%), `N3` **0.846** (88.9% / 80.7%), `REM` **0.746** (84.4% / 66.8%).

![Sleep stage spectral, hypnogram, LOSO confusion matrix, and C1–C4 validation summary on N=10 PhysioNet Sleep-EDF recordings](reference_figures/sleep_stage_summary.png)

## Methods paragraph (for your paper)

```text
[AUTO-GENERATED SKETCH — verify after run]
Overnight EEG recordings (EEG Fpz-Cz and EEG Pz-Oz; 100 Hz) were cropped around
the sleep period with 30 min pre- and post-sleep wake padding plus 60 s filter
margins, bandpass filtered between 0.3 and 45.0 Hz (zero-phase FIR, firwin), and
segmented into non-overlapping 30 s epochs scored under AASM 5-stage criteria
(R&K stages 3 and 4 merged into N3; epochs exceeding 1000 µV peak-to-peak
excluded). For each epoch we computed Hann-windowed Welch power spectral density
(4 s segments, 50% overlap, 0.25 Hz resolution), relative band powers normalized
to 0.5–30 Hz (delta 0.5–4 Hz, theta 4–8 Hz, alpha 8–12 Hz, sigma 11–16 Hz, beta
16–30 Hz), normalized spectral entropy, and the 30–45 Hz aperiodic 1/f exponent
via log-log ordinary least squares (Lendner et al., 2020). NREM sleep spindles
(11–16 Hz, 0.5–2.0 s) were detected on EEG Fpz-Cz using sliding 0.3 s RMS and
relative sigma power envelopes calibrated to each participant's N2 baseline.
Within-subject stage contrasts (C1–C4) were evaluated on per-stage participant
medians with two-sided paired t-tests, Wilcoxon signed-rank tests, Cohen's dz,
and Benjamini–Hochberg FDR correction (alpha = 0.05). Automated 5-stage sleep
classification was evaluated via strict Leave-One-Subject-Out cross-validation
using closed-form shrinkage LDA with within-subject [t-1, t, t+1] temporal
context features fitted strictly inside each training fold.
```

## Reproducibility notes

- Running via `aea-eeg run-recipe sleep-stage-spectral --plan <plan.json> --data <root> --output <dir>` writes `approved-plan.json`, `participant_metrics.tsv`, `evidence.npz`, `result.json`, `figures/recipe-summary.{pdf,svg,png}`, `citation.bib`, `replay_recipe.py`, `REPORT.md`, and `RECIPE_RUN.json`.
- The pipeline is fully deterministic (zero stochastic optimization or random sampling in preprocessing, PSD, aperiodic regression, spindle detection, statistics, or shrinkage LDA).
- Re-run the full PhysioNet Sleep-EDF validation cohort with:
  ```sh
  python recipes/sleep-stage-spectral/validation/run_validation.py --fetch
  ```
- Run the unit and regression tests with:
  ```sh
  pytest recipes/sleep-stage-spectral/tests/ -v
  ```

## Known limitations

- **Two-channel EEG montage only:** PhysioNet Sleep-EDF uses bipolar `EEG Fpz-Cz` and `EEG Pz-Oz` without EOG/EMG regression or chin EMG inputs in this EEG-only recipe. Adding EOG and submental EMG channels generally improves N1 and REM separation (`N1` F1 is characteristically lowest at 0.473 across single/dual-EEG methods).
- **Frontal-polar wake EOG/EMG bleed:** Unregressed eye blinks elevate `Fpz-Cz` low-frequency power during Wake (`S2`), and waking frontalis EMG can flatten or occasionally invert the `30–45 Hz` aperiodic slope in individual subjects (`SC4021` showed a negative `N3 − W` slope difference despite 9/10 participants steepening strongly in N3).
- **Spindle detector scope:** The single-channel N2-calibrated sigma detector targets reproducible group-level N2 spindle density (`events/min`) without external packages; studies requiring gold-standard human-consensus event F1 across clinical sleep disorders should benchmark against dedicated detectors (e.g., Lacourse et al. 2019 A7 or Vallat & Walker 2021 YASA) and validate thresholds on the target montage.
- **Sampling-rate requirement:** Recordings sampled below 100 Hz cannot evaluate the `30–45 Hz` aperiodic fit safely below Nyquist and will raise a configuration error unless `spectral.aperiodic_fit_hz` is explicitly adjusted and approved.

## Changelog

- **v0.1.0** (2026-12-30) — initial release; implemented installed `sleep-edf` method in `tools/recipe_methods/sleep/`, figure renderer, deterministic synthetic and real Sleep-EDF regression tests, and N=10 PhysioNet Sleep-EDF validation cohort (`SC4001–SC4091`).
