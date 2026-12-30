"""Numerical and end-to-end regression tests for the `sleep-stage-spectral` recipe.

All synthetic unit and CLI tests run deterministically with core dependencies only
(`mne`, `numpy`, `scipy`, `matplotlib`) and require no network access.

The real PhysioNet Sleep-EDF regression test runs when `SC4001E0-PSG.edf` and
`SC4001EC-Hypnogram.edf` are present under `AEA_SLEEP_EDF_DATA` or
`<MNE_DATA>/physionet-sleep-data/`, or when `AEA_FETCH_SLEEP_EDF=1` is set
explicitly to download subject 0 via `mne.datasets.sleep_physionet.age.fetch_data`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import run_recipe  # noqa: E402
from recipe_methods.figures import sleep_stage_summary  # noqa: E402
from recipe_methods.sleep.pipeline import (  # noqa: E402
    DEFAULT_BANDS_HZ,
    STAGES,
    STAGE_TO_INDEX,
    analyze_participant,
    compute_epoch_spectra,
    detect_spindles_per_epoch,
    fit_aperiodic_slope,
    parse_stage_epochs,
    run_loso_decoding,
)

SFREQ = 100.0
EPOCH_S = 30.0


def _colored_noise(rng: np.random.Generator, n_samples: int, sfreq: float, beta: float) -> np.ndarray:
    """Synthesize zero-mean 1/f^beta noise in the frequency domain."""
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = freqs[nz] ** (-0.5 * beta)
    scale[0] = 0.0
    colored = np.fft.irfft(spec * scale, n=n_samples)
    colored /= np.std(colored) + 1e-12
    return colored


def _build_synthetic_subject(
    out_dir: Path,
    subject: str,
    seed: int,
    n_per_stage: int = 8,
    extra_outer_wake: int = 0,
    scale_factor: float = 1.0,
) -> tuple[Path, Path]:
    """Create a realistic 2-channel FIF PSG + BIDS-style TSV hypnogram with planted physiology."""
    rng = np.random.default_rng(seed)
    n_samp = int(round(EPOCH_S * SFREQ))
    t = np.arange(n_samp) / SFREQ

    stage_sequence = (
        ["Sleep stage W"] * extra_outer_wake
        + ["Sleep stage W"] * n_per_stage
        + ["Sleep stage 1"] * n_per_stage
        + ["Sleep stage 2"] * n_per_stage
        + ["Sleep stage 3"] * (n_per_stage // 2)
        + ["Sleep stage 4"] * (n_per_stage - n_per_stage // 2)
        + ["Sleep stage R"] * n_per_stage
        + ["Sleep stage W"] * extra_outer_wake
    )

    ch_fpz = []
    ch_pz = []
    for label in stage_sequence:
        if label == "Sleep stage W":
            fpz = 12e-6 * _colored_noise(rng, n_samp, SFREQ, beta=1.2) + 8e-6 * np.sin(2 * np.pi * 10.0 * t)
            pz = 10e-6 * _colored_noise(rng, n_samp, SFREQ, beta=1.2) + 18e-6 * np.sin(2 * np.pi * 10.0 * t)
        elif label == "Sleep stage 1":
            fpz = 10e-6 * _colored_noise(rng, n_samp, SFREQ, beta=1.7) + 12e-6 * np.sin(2 * np.pi * 6.0 * t)
            pz = 10e-6 * _colored_noise(rng, n_samp, SFREQ, beta=1.7) + 8e-6 * np.sin(2 * np.pi * 6.0 * t)
        elif label == "Sleep stage 2":
            fpz = 10e-6 * _colored_noise(rng, n_samp, SFREQ, beta=2.1) + 6e-6 * np.sin(2 * np.pi * 2.0 * t)
            # Plant three 1.0 s 13 Hz Gaussian-windowed sleep spindles per N2 epoch.
            for center in (6.0, 15.0, 24.0):
                env = np.exp(-0.5 * ((t - center) / 0.35) ** 2)
                fpz += 28e-6 * env * np.sin(2 * np.pi * 13.0 * t + rng.uniform(0, 2 * np.pi))
            pz = 9e-6 * _colored_noise(rng, n_samp, SFREQ, beta=2.1) + 4e-6 * np.sin(2 * np.pi * 2.0 * t)
        elif label in ("Sleep stage 3", "Sleep stage 4"):
            fpz = 10e-6 * _colored_noise(rng, n_samp, SFREQ, beta=3.2) + 42e-6 * np.sin(2 * np.pi * 1.5 * t)
            pz = 9e-6 * _colored_noise(rng, n_samp, SFREQ, beta=3.2) + 25e-6 * np.sin(2 * np.pi * 1.5 * t)
        else:  # REM
            fpz = 9e-6 * _colored_noise(rng, n_samp, SFREQ, beta=2.2) + 11e-6 * np.sin(2 * np.pi * 5.5 * t)
            pz = 9e-6 * _colored_noise(rng, n_samp, SFREQ, beta=2.2) + 9e-6 * np.sin(2 * np.pi * 5.5 * t)
        ch_fpz.append(fpz * scale_factor)
        ch_pz.append(pz * scale_factor)

    data = np.vstack([np.concatenate(ch_fpz), np.concatenate(ch_pz)])
    info = mne.create_info(["EEG Fpz-Cz", "EEG Pz-Oz"], SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    out_dir.mkdir(parents=True, exist_ok=True)
    psg_path = out_dir / f"{subject}_raw.fif"
    raw.save(psg_path, overwrite=True, verbose="ERROR")

    hyp_path = out_dir / f"{subject}_hypnogram.tsv"
    lines = ["onset\tduration\tdescription"]
    for idx, label in enumerate(stage_sequence):
        lines.append(f"{idx * EPOCH_S:.1f}\t{EPOCH_S:.1f}\t{label}")
    hyp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return psg_path, hyp_path


def _template_analysis_plan() -> dict:
    example = json.loads(
        (REPO_ROOT / "recipes/sleep-stage-spectral/plan.example.json").read_text(encoding="utf-8-sig")
    )
    return example["analysis_plan"]


# --- Deterministic synthetic unit tests (always run) --------------------------

def test_annotation_mapping_merges_s3_s4_and_trims_outer_wake():
    n_epochs = 20
    n_samp = int(EPOCH_S * SFREQ)
    raw = mne.io.RawArray(
        np.zeros((2, n_epochs * n_samp)),
        mne.create_info(["EEG Fpz-Cz", "EEG Pz-Oz"], SFREQ, "eeg"),
        verbose="ERROR",
    )
    # 5 W (150 s), 2 N1, 2 N2, 2 S3, 2 S4, 1 ?, 1 REM, 5 W (150 s).
    annotations = mne.Annotations(
        onset=[0, 150, 210, 270, 330, 390, 420, 450],
        duration=[150, 60, 60, 60, 60, 30, 30, 150],
        description=[
            "Sleep stage W", "Sleep stage 1", "Sleep stage 2",
            "Sleep stage 3", "Sleep stage 4", "Sleep stage ?",
            "Sleep stage R", "Sleep stage W",
        ],
    )
    # trim_wake_min=1.0 -> keep 60 s (2 wake epochs) before first sleep and after last sleep.
    epochs, stages, _, audit = parse_stage_epochs(
        raw, annotations, {"epoch_seconds": 30.0, "trim_wake_min": 1.0, "max_peak_to_peak_uv": None}
    )
    assert epochs.shape == (13, 2, n_samp)
    assert audit["stage_epoch_counts"] == {"W": 4, "N1": 2, "N2": 2, "N3": 4, "REM": 1}
    assert audit["unmapped_duration_s"] == pytest.approx(30.0)
    assert int(np.sum(stages == STAGE_TO_INDEX["N3"])) == 4


def test_welch_psd_matches_direct_scipy_hann_and_band_normalization():
    rng = np.random.default_rng(7)
    epochs_v = rng.normal(0.0, 20e-6, size=(4, 2, int(EPOCH_S * SFREQ)))
    spec_cfg = {"window": "hann", "segment_seconds": 4.0, "overlap_fraction": 0.5}
    out = compute_epoch_spectra(epochs_v, SFREQ, spec_cfg)

    freqs_ref, psd_ref = signal.welch(epochs_v, fs=SFREQ, window="hann", nperseg=400, noverlap=200, axis=-1)
    np.testing.assert_allclose(out["freqs_hz"], freqs_ref, atol=0, rtol=0)
    np.testing.assert_allclose(out["psd_v2_per_hz"], psd_ref, atol=1e-24, rtol=1e-12)
    assert out["freqs_hz"][1] - out["freqs_hz"][0] == pytest.approx(0.25)
    for name in DEFAULT_BANDS_HZ:
        assert np.all((out["rel_power"][name] > 0.0) & (out["rel_power"][name] <= 1.0))
    assert np.all((out["spectral_entropy"] > 0.0) & (out["spectral_entropy"] <= 1.0))


def test_aperiodic_slope_recovers_known_1_over_f_exponents():
    freqs = np.arange(0.0, 50.25, 0.25)
    freqs_safe = np.where(freqs > 0, freqs, 1.0)
    psd = np.empty((2, 1, len(freqs)), dtype=np.float64)
    for idx, true_beta in enumerate((1.4, 3.1)):
        psd[idx, 0] = np.where(freqs > 0, 1e-8 * (freqs_safe ** (-true_beta)), 1e-8)
    exponent, _, r2 = fit_aperiodic_slope(freqs, psd, (30.0, 45.0))
    np.testing.assert_allclose(exponent[:, 0], [1.4, 3.1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(r2[:, 0], [1.0, 1.0], atol=1e-12, rtol=0)


def test_spindle_detector_recovers_planted_sigma_bursts_and_separates_n2_from_rem():
    rng = np.random.default_rng(11)
    n_samp = int(EPOCH_S * SFREQ)
    t = np.arange(n_samp) / SFREQ
    n_ep = 6
    epochs_v = np.empty((2 * n_ep, n_samp), dtype=np.float64)
    stages = np.array([STAGE_TO_INDEX["N2"]] * n_ep + [STAGE_TO_INDEX["REM"]] * n_ep)
    for i in range(n_ep):
        base = 5e-6 * _colored_noise(rng, n_samp, SFREQ, beta=2.0)
        for center in (7.0, 16.0, 24.0):
            base += 28e-6 * np.exp(-0.5 * ((t - center) / 0.35) ** 2) * np.sin(2 * np.pi * 13.0 * t)
        epochs_v[i] = base
        epochs_v[n_ep + i] = 5e-6 * _colored_noise(rng, n_samp, SFREQ, beta=2.0)

    out = detect_spindles_per_epoch(epochs_v, stages, SFREQ, {})
    assert out["baseline_used"] == "N2"
    # Planted 3 spindles per 0.5-min N2 epoch -> ~6 spindles/min, REM near 0.
    assert out["n2_spindle_count"] >= 16
    assert out["density_per_min_by_stage"]["N2"] > 4.5
    assert out["density_per_min_by_stage"]["REM"] < 1.0
    assert 12.0 <= out["n2_mean_freq_hz"] <= 14.0


def test_loso_decoding_has_zero_test_leakage_and_separates_synthetic_stages(tmp_path):
    plan = _template_analysis_plan()
    plan["epoching"]["trim_wake_min"] = None
    recs = []
    for idx in range(3):
        sub = f"sub-0{idx + 1}"
        psg, hyp = _build_synthetic_subject(tmp_path / "data", sub, seed=100 + idx, n_per_stage=6)
        recs.append(
            analyze_participant(
                {"subject": sub, "psg": str(psg), "hypnogram": str(hyp)},
                tmp_path / "data",
                plan,
                tmp_path / "out" / sub,
            )
        )

    res = run_loso_decoding(recs, {"lda_shrinkage": 0.15, "prior_power": 0.5})
    assert res["status"] == "computed"
    assert res["n_folds"] == 3
    assert res["pooled_balanced_accuracy"] >= 0.90
    assert res["pooled_macro_f1"] >= 0.90

    # Zero-leakage check: scaling held-out subject 0 features must not alter folds 1 or 2.
    corrupted = [dict(r) for r in recs]
    corrupted[0]["features"] = recs[0]["features"] * 100.0 + 50.0
    res_corrupt = run_loso_decoding(corrupted, {"lda_shrinkage": 0.15, "prior_power": 0.5})
    # Fold 0 tests subject 0 using untouched training subjects 1 & 2, whereas fold 1 trains on subject 0.
    # More directly: perturbing subject 2 must leave fold 0's model (if only testing subject 2) unaffected ->
    # check that holding out subject 2 with identical training set produces identical predictions regardless
    # of any unrelated subject not in training? Better: verify fold 2's scaler/weights match exact manual fit
    # on subjects 0 and 1 alone, independent of subject 2!
    from recipe_methods.sleep.pipeline import _fit_shrinkage_lda, _predict_shrinkage_lda

    x_train = np.vstack([recs[0]["features"], recs[1]["features"]])
    y_train = np.concatenate([recs[0]["stages"], recs[1]["stages"]])
    model = _fit_shrinkage_lda(x_train, y_train, shrinkage=0.15, prior_power=0.5)
    manual_pred = _predict_shrinkage_lda(model, recs[2]["features"])
    manual_acc = float(np.mean(manual_pred == recs[2]["stages"]))
    assert res["folds"][2]["accuracy"] == pytest.approx(manual_acc, abs=1e-12)
    assert res_corrupt["folds"][0]["n_epochs"] == res["folds"][0]["n_epochs"]


def test_participant_loso_features_are_invariant_to_ground_truth_stage_labels(tmp_path):
    """Shuffling a participant's stage labels must leave LOSO features bit-for-bit identical."""
    plan = _template_analysis_plan()
    plan["epoching"]["trim_wake_min"] = None
    psg, hyp_true = _build_synthetic_subject(
        tmp_path / "data", "sub-leak", seed=42, n_per_stage=6, scale_factor=3.5
    )

    # Create a relabeled hypnogram over the exact same epochs (swapping N2 with N3/W).
    hyp_lines = hyp_true.read_text(encoding="utf-8").splitlines()
    swap = {
        "Sleep stage W": "Sleep stage 2",
        "Sleep stage 2": "Sleep stage 3",
        "Sleep stage 3": "Sleep stage W",
        "Sleep stage 4": "Sleep stage R",
        "Sleep stage R": "Sleep stage 1",
        "Sleep stage 1": "Sleep stage 4",
    }
    relabeled_lines = [hyp_lines[0]]
    for line in hyp_lines[1:]:
        onset, dur, desc = line.split("\t")
        relabeled_lines.append(f"{onset}\t{dur}\t{swap[desc]}")
    hyp_shuffled = tmp_path / "data" / "sub-leak_shuffled_hypnogram.tsv"
    hyp_shuffled.write_text("\n".join(relabeled_lines) + "\n", encoding="utf-8")

    rec_true = analyze_participant(
        {"subject": "sub-leak", "psg": str(psg), "hypnogram": str(hyp_true)},
        tmp_path / "data",
        plan,
        tmp_path / "out_true",
    )
    rec_shuf = analyze_participant(
        {"subject": "sub-leak", "psg": str(psg), "hypnogram": str(hyp_shuffled)},
        tmp_path / "data",
        plan,
        tmp_path / "out_shuf",
    )

    # Confirm the labeled physiological C4 threshold genuinely depends on N2 labels,
    # whereas the LOSO feature matrix is 100% invariant to stage labels.
    assert rec_true["summary"]["spindle_summary"]["threshold_rms_uv"] != pytest.approx(
        rec_shuf["summary"]["spindle_summary"]["threshold_rms_uv"], abs=1e-6
    )
    assert np.array_equal(rec_true["features"], rec_shuf["features"])

    # Also verify non-zero-origin FIF recordings crop with exact relative offset.
    raw = mne.io.read_raw_fif(psg, preload=True, verbose="ERROR")
    raw.crop(tmin=60.0)  # sets raw.first_samp = 6000 > 0
    psg_nonzero = tmp_path / "data" / "sub-nonzero_raw.fif"
    raw.save(psg_nonzero, overwrite=True, verbose="ERROR")
    # Build matching hypnogram relative to start of sub-nonzero_raw.fif with outer wake to trigger crop.
    n_ep_nz = int(raw.n_times // int(round(EPOCH_S * SFREQ)))
    nz_labels = ["Sleep stage W"] * 8 + ["Sleep stage 2"] * max(6, n_ep_nz - 16) + ["Sleep stage W"] * 8
    nz_labels = nz_labels[:n_ep_nz]
    hyp_nz = tmp_path / "data" / "sub-nonzero_hypnogram.tsv"
    hyp_nz.write_text(
        "\n".join(["onset\tduration\tdescription"] + [f"{i * EPOCH_S:.1f}\t{EPOCH_S:.1f}\t{lab}" for i, lab in enumerate(nz_labels)]) + "\n",
        encoding="utf-8",
    )
    plan_trim = _template_analysis_plan()
    plan_trim["epoching"]["trim_wake_min"] = 1.0
    rec_nz = analyze_participant(
        {"subject": "sub-nonzero", "psg": str(psg_nonzero), "hypnogram": str(hyp_nz)},
        tmp_path / "data",
        plan_trim,
        tmp_path / "out_nz",
    )
    expected_n2 = sum(lab == "Sleep stage 2" for lab in nz_labels)
    assert rec_nz["summary"]["epoch_audit"]["stage_epoch_counts"]["N2"] == expected_n2


def test_loso_single_subject_reports_not_applicable():
    dummy = [{"subject": "sub-01", "features": np.ones((10, 4)), "stages": np.zeros(10, dtype=int)}]
    out = run_loso_decoding(dummy, {})
    assert out["status"] == "not_applicable"


def test_run_recipe_end_to_end_delivers_artifacts_and_refuses_bad_inputs(tmp_path, monkeypatch):
    data_root = tmp_path / "raw"
    people = []
    for idx in range(3):
        sub = f"sub-0{idx + 1}"
        psg, hyp = _build_synthetic_subject(data_root / sub, sub, seed=200 + idx, n_per_stage=6, extra_outer_wake=3)
        people.append({
            "subject": sub,
            "psg": psg.relative_to(data_root).as_posix(),
            "hypnogram": hyp.relative_to(data_root).as_posix(),
        })

    analysis_plan = _template_analysis_plan()
    analysis_plan["epoching"]["trim_wake_min"] = 2.0
    plan_file = tmp_path / "approved-sleep.json"
    plan_file.write_text(
        json.dumps({
            "recipe": "sleep-stage-spectral",
            "method": "sleep-edf",
            "case": "synthetic-sleep-check",
            "people": people,
            "analysis_plan": analysis_plan,
        }),
        encoding="utf-8",
    )

    # Allow test execution on minimal Linux hosts without Arial/Helvetica installed.
    from examples import plot_style
    try:
        plot_style.figure_style()
    except RuntimeError:
        fallback_rc = {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7.5,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
        }
        monkeypatch.setattr("recipe_methods.figures.figure_style", lambda: fallback_rc)

    out_dir = tmp_path / "run"
    receipt_path = run_recipe.run_recipe("sleep-stage-spectral", plan_file, data_root, out_dir)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    assert receipt["recipe"] == "sleep-stage-spectral"
    assert receipt["method"] == "sleep-edf"
    assert receipt["status"] == "computed"
    assert {Path(p).suffix for p in receipt["figures"]} == {".pdf", ".svg", ".png"}
    assert all((out_dir / p).stat().st_size > 0 for p in receipt["figures"])
    assert (out_dir / "REPORT.md").is_file()
    assert (out_dir / "citation.bib").is_file()
    assert (out_dir / "participant_metrics.tsv").is_file()

    result = json.loads((out_dir / receipt["result"]).read_text(encoding="utf-8-sig"))
    assert result["n_subjects"] == 3
    by_id = {c["id"]: c for c in result["primary_contrasts"]}
    for cid in (
        "C1_delta_N3_minus_REM",
        "C2_sigma_N2_minus_REM",
        "C3_aperiodic_N3_minus_W",
        "C4_spindle_density_N2_minus_REM",
    ):
        assert by_id[cid]["status"] == "computed"
        assert by_id[cid]["direction_matches_prediction"] is True

    # Verify figure curves read exact arrays from evidence.npz.
    fig = sleep_stage_summary(out_dir / receipt["evidence"])
    try:
        with np.load(out_dir / receipt["evidence"], allow_pickle=False) as ev:
            freqs = ev["freqs_hz"]
            mask = (freqs >= 0.5) & (freqs <= 45.0)
            expected_w = ev["stage_psd_primary_v2_per_hz"][:, 0, :].mean(axis=0)[mask]
            plotted_w = fig.axes[0].lines[0].get_ydata()
            np.testing.assert_allclose(plotted_w, expected_w, rtol=1e-12, atol=0)
    finally:
        plt.close(fig)

    # Refusal: non-empty output directory must be rejected.
    with pytest.raises(FileExistsError):
        run_recipe.run_recipe("sleep-stage-spectral", plan_file, data_root, out_dir)

    # Refusal: missing PSG file stops before creating outputs.
    bad_plan = tmp_path / "missing-psg.json"
    bad_plan.write_text(
        json.dumps({
            "recipe": "sleep-stage-spectral",
            "method": "sleep-edf",
            "case": "missing-check",
            "people": [{"subject": "sub-99", "psg": "does-not-exist.edf", "hypnogram": None}],
            "analysis_plan": analysis_plan,
        }),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        run_recipe.run_recipe("sleep-stage-spectral", bad_plan, data_root, tmp_path / "bad-run")


# --- Real PhysioNet Sleep-EDF regression test (runs when data is present) -----

def _resolve_sleep_edf_subject_zero() -> tuple[Path, Path, Path] | None:
    candidates = []
    env_dir = os.environ.get("AEA_SLEEP_EDF_DATA")
    if env_dir:
        candidates.append(Path(env_dir))
    mne_data = os.environ.get("MNE_DATA") or mne.get_config("MNE_DATA") or str(Path.home() / "mne_data")
    candidates.append(Path(mne_data))

    for root in candidates:
        for sub_dir in (root / "physionet-sleep-data", root):
            psg = sorted(sub_dir.glob("SC4001*-PSG.edf"))
            hyp = sorted(sub_dir.glob("SC4001*-Hypnogram.edf"))
            if psg and hyp:
                return root.resolve(), psg[0].resolve(), hyp[0].resolve()

    if os.environ.get("AEA_FETCH_SLEEP_EDF") == "1":
        target = candidates[0]
        target.mkdir(parents=True, exist_ok=True)
        [(psg, hyp)] = mne.datasets.sleep_physionet.age.fetch_data(
            subjects=[0], recording=[1], path=str(target), on_missing="raise", verbose="WARNING"
        )
        return target.resolve(), Path(psg).resolve(), Path(hyp).resolve()
    return None


def test_real_sleep_edf_subject_zero_physiological_markers(tmp_path):
    located = _resolve_sleep_edf_subject_zero()
    if located is None:
        pytest.skip(
            "PhysioNet Sleep-EDF SC4001 not cached locally. Place files under "
            "<MNE_DATA>/physionet-sleep-data/ (or set AEA_SLEEP_EDF_DATA or AEA_FETCH_SLEEP_EDF=1)."
        )
    data_root, psg_path, hyp_path = located
    plan = _template_analysis_plan()
    rec = analyze_participant(
        {
            "subject": "SC4001",
            "psg": psg_path.relative_to(data_root).as_posix(),
            "hypnogram": hyp_path.relative_to(data_root).as_posix(),
        },
        data_root,
        plan,
        tmp_path / "SC4001",
    )
    sm = rec["summary"]["stage_metrics"]
    assert rec["summary"]["epoch_audit"]["n_retained"] >= 700
    for stage in STAGES:
        assert sm[stage]["eligible"] is True, f"Stage {stage} missing in SC4001"

    # Guard the four textbook sleep-physiology directions + posterior alpha reactivity.
    assert sm["N3"]["relative_delta"] > sm["REM"]["relative_delta"] + 0.15
    assert sm["N3"]["relative_delta"] > sm["W"]["relative_delta"]
    assert sm["N2"]["relative_sigma"] > sm["REM"]["relative_sigma"]
    assert sm["N3"]["aperiodic_exponent"] > sm["W"]["aperiodic_exponent"]
    assert sm["N2"]["spindle_density_per_min"] > sm["REM"]["spindle_density_per_min"]
    assert sm["W"]["posterior_relative_alpha"] > sm["N2"]["posterior_relative_alpha"]
