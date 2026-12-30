# Validation Record: `sleep-stage-spectral`

This directory documents the public-dataset validation run for the `sleep-stage-spectral` recipe and stores compact derived tables (`validation/results/`). Raw participant EDF recordings are **not** committed to the repository and are retrieved directly from PhysioNet via MNE-Python.

## Public dataset and access

- **Dataset:** PhysioNet Sleep-EDF Database Expanded (`sleep-cassette`, healthy age-effect study, Night 1 recordings)
- **Primary citation:** Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). *IEEE Transactions on Biomedical Engineering*, 47(9), 1185–1194. DOI: `10.1109/10.867928`
- **Repository access:** Automatically fetched via `mne.datasets.sleep_physionet.age.fetch_data(subjects=list(range(10)), recording=[1])` (~475 MB total across 10 subjects, public open access, no credentials required).
- **Cohort (`N = 10`, Night 1):** `SC4001`, `SC4011`, `SC4021`, `SC4031`, `SC4041`, `SC4051`, `SC4061`, `SC4071`, `SC4081`, `SC4091` (100 Hz, `EEG Fpz-Cz` and `EEG Pz-Oz`, expert R&K hypnograms mapped to AASM 5 stages).

## Exact reproduction commands

From the repository root, using an environment with core dependencies (`mne`, `numpy`, `scipy`, `matplotlib`, `pytest`):

```sh
# 1. Run deterministic synthetic unit & CLI tests (offline, no dataset download)
pytest recipes/sleep-stage-spectral/tests/ -v

# 2. Reproduce the N=10 PhysioNet Sleep-EDF validation cohort and reference figures
python recipes/sleep-stage-spectral/validation/run_validation.py --fetch --subjects 0 1 2 3 4 5 6 7 8 9

# 3. Re-run the test suite with the cached SC4001 real-data regression test active
pytest recipes/sleep-stage-spectral/tests/ -v
```

To use an existing local PhysioNet Sleep-EDF cache without downloading, pass `--data-dir /path/to/mne_data` (containing `physionet-sleep-data/SC40xx*-PSG.edf` and `*-Hypnogram.edf`) or set `MNE_DATA` / `AEA_SLEEP_EDF_DATA`.

## Saved derived artifacts (`validation/results/`)

| File | Contents |
|---|---|
| `summary.json` | Cohort metadata, group macro-architecture means, primary (C1–C4) and secondary (S1–S2) statistics, and full LOSO classification metrics & 5×5 confusion matrix |
| `participants.csv` | Per-participant retained epochs, TST, sleep efficiency, stage percentages, and median stage metrics for `SC4001–SC4091` |
| `contrasts.csv` | Tabular summary of C1–C4 and S1–S2 paired tests, Cohen's $d_z$, BH-FDR $p$, and Wilcoxon $p$ |
| `loso_folds.csv` | Per-subject held-out fold epoch count, accuracy, balanced accuracy, macro-F1, and Cohen's $\kappa$ |
| `config.json` | Exact `analysis_plan` JSON executed for this validation run |
| `environment.json` | Python, OS, and core scientific package versions recorded during validation |

Reference figures rendered directly from the saved `evidence.npz` arrays are stored at `../reference_figures/sleep_stage_summary.svg` and `../reference_figures/sleep_stage_summary.png`.

## Key observed outcomes (`N = 10`, 9,913 retained 30 s epochs)

- **C1 (`N3 − REM` relative delta, `Fpz-Cz`):** `0.931` vs `0.713`, `Δ = +0.218`, $d_z = +4.48$, $t_{(9)} = 14.16$, $p_{\text{FDR}} = 7.45 \times 10^{-7}$, Wilcoxon $p = 0.0020$ (10/10 subjects positive).
- **C2 (`N2 − REM` relative sigma, `Fpz-Cz`):** `0.044` vs `0.025`, `Δ = +0.019`, $d_z = +1.00$, $t_{(9)} = 3.17$, $p_{\text{FDR}} = 0.0114$, Wilcoxon $p = 0.0098$ (9/10 subjects positive).
- **C3 (`N3 − W` 30–45 Hz aperiodic exponent, `Fpz-Cz`):** `1.374` vs `0.163`, `Δ = +1.210`, $d_z = +1.89$, $t_{(9)} = 5.96$, $p_{\text{FDR}} = 4.24 \times 10^{-4}$, Wilcoxon $p = 0.0039$ (9/10 subjects positive).
- **C4 (`N2 − REM` spindle density, `Fpz-Cz`):** `3.304` vs `0.115` events/min, `Δ = +3.189`, $d_z = +1.73$, $t_{(9)} = 5.48$, $p_{\text{FDR}} = 5.21 \times 10^{-4}$, Wilcoxon $p = 0.0020$ (10/10 subjects positive).
- **S1 (`W − N2` posterior alpha, `Pz-Oz`):** `0.161` vs `0.045`, `Δ = +0.116`, $d_z = +1.00$, $t_{(9)} = 3.17$, $p = 0.0113$, Wilcoxon $p = 0.0020$ (10/10 subjects positive).
- **S2 (`N3 − W` relative delta, `Fpz-Cz`):** `0.931` vs `0.851`, `Δ = +0.081`, $d_z = +1.19$, $t_{(9)} = 3.76$, $p = 0.0045$, Wilcoxon $p = 0.0020$ (10/10 subjects positive; attenuated vs C1 by waking frontal eye blinks).
- **Strict LOSO 5-stage classification:** Pooled accuracy **81.3%** (`81.35%`), balanced accuracy **77.8%** (`77.84%`), macro-F1 **0.765** (`0.7645`), Cohen's $\kappa$ **0.747** (`0.7474`; per-fold accuracy range 70.8%–90.3%).

## Scope and caveats

These numbers validate the installed `sleep-edf` method on 10 healthy adult Night-1 recordings from the PhysioNet Sleep-EDF `sleep-cassette` cohort (`SC4001–SC4091`). They do not establish clinical diagnostic accuracy in sleep-disordered populations (e.g., sleep apnea, insomnia, narcolepsy) or equivalence across different PSG montages, sampling rates, or artifact-rejection protocols.
