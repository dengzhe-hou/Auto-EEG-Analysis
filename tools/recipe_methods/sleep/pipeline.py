"""Deterministic sleep-stage spectral, aperiodic, spindle, and LOSO staging pipeline."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import mne
import numpy as np
from scipy import ndimage, signal, stats

from ..delivery import check_subjects, existing_file, subject_id, write_json

STAGES = ("W", "N1", "N2", "N3", "REM")
STAGE_TO_INDEX = {stage: idx for idx, stage in enumerate(STAGES)}

DEFAULT_ANNOTATION_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
    "W": "W",
    "N1": "N1",
    "N2": "N2",
    "N3": "N3",
    "REM": "REM",
}

DEFAULT_BANDS_HZ = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (11.0, 16.0),
    "beta": (16.0, 30.0),
}
BAND_NAMES = tuple(DEFAULT_BANDS_HZ)

# Four pre-specified primary physiological claims tested with BH-FDR across the family.
PRIMARY_CONTRASTS = (
    ("C1_delta_N3_minus_REM", "relative_delta", "N3", "REM", "positive"),
    ("C2_sigma_N2_minus_REM", "relative_sigma", "N2", "REM", "positive"),
    ("C3_aperiodic_N3_minus_W", "aperiodic_exponent", "N3", "W", "positive"),
    ("C4_spindle_density_N2_minus_REM", "spindle_density_per_min", "N2", "REM", "positive"),
)

_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


def _finite_float(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def read_recording(psg_path: Path, *, preload: bool = True) -> mne.io.BaseRaw:
    """Load a PSG recording (EDF/BDF/FIF) without modifying disk inputs."""
    suffix = psg_path.suffix.lower()
    if suffix == ".edf":
        return mne.io.read_raw_edf(psg_path, preload=preload, verbose="ERROR")
    if suffix == ".bdf":
        return mne.io.read_raw_bdf(psg_path, preload=preload, verbose="ERROR")
    if suffix == ".fif":
        return mne.io.read_raw_fif(psg_path, preload=preload, verbose="ERROR")
    raise ValueError(f"Unsupported sleep PSG format {suffix!r} for {psg_path.name}; expected .edf, .bdf, or .fif")


def read_hypnogram_annotations(hyp_path: Path) -> mne.Annotations:
    """Load sleep-stage annotations from an EDF+ hypnogram or a BIDS-style TSV."""
    suffix = hyp_path.suffix.lower()
    if suffix == ".edf":
        return mne.read_annotations(hyp_path)
    if suffix == ".tsv":
        onsets, durations, descriptions = [], [], []
        with hyp_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            required = {"onset", "duration", "description"}
            if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
                raise ValueError(f"Hypnogram TSV {hyp_path.name} must contain columns {sorted(required)}")
            for row in reader:
                onsets.append(float(row["onset"]))
                durations.append(float(row["duration"]))
                descriptions.append(str(row["description"]).strip())
        return mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    raise ValueError(f"Unsupported hypnogram format {suffix!r} for {hyp_path.name}; expected .edf or .tsv")


def _trimmed_crop_bounds(
    annotations: mne.Annotations,
    epoch_cfg: dict,
    duration_s: float,
    pad_s: float = 60.0,
) -> tuple[float, float] | None:
    """Compute a padded [tmin, tmax] crop around the trimmed sleep window before filtering."""
    trim_wake_min = epoch_cfg.get("trim_wake_min", 30.0)
    if trim_wake_min is None:
        return None
    epoch_s = float(epoch_cfg.get("epoch_seconds", 30.0))
    ann_map = {**DEFAULT_ANNOTATION_MAP, **epoch_cfg.get("annotation_map", {})}
    sleep_starts, sleep_ends = [], []
    for onset, duration, desc in zip(annotations.onset, annotations.duration, annotations.description):
        label = ann_map.get(str(desc).strip())
        if label in STAGE_TO_INDEX and label != "W":
            n_chunks = int(math.floor((float(duration) + 1e-6) / epoch_s))
            if n_chunks > 0:
                sleep_starts.append(float(onset))
                sleep_ends.append(float(onset) + n_chunks * epoch_s)
    if not sleep_starts:
        return None
    trim_s = float(trim_wake_min) * 60.0
    tmin = max(0.0, min(sleep_starts) - trim_s - pad_s)
    tmax = min(duration_s, max(sleep_ends) + trim_s + pad_s)
    if tmax - tmin >= duration_s - 2.0 * pad_s:
        return None
    return tmin, tmax


def parse_stage_epochs(
    raw: mne.io.BaseRaw,
    annotations: mne.Annotations,
    epoch_cfg: dict,
    *,
    time_offset_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Slice non-overlapping fixed-length epochs from scored annotations and trim outer wake."""
    epoch_s = float(epoch_cfg.get("epoch_seconds", 30.0))
    if epoch_s <= 0:
        raise ValueError(f"epoch_seconds must be positive, received {epoch_s}")
    sfreq = float(raw.info["sfreq"])
    n_samp = int(round(epoch_s * sfreq))
    if n_samp < 4:
        raise ValueError(f"Epoch length too short ({n_samp} samples at {sfreq} Hz)")

    ann_map = {**DEFAULT_ANNOTATION_MAP, **epoch_cfg.get("annotation_map", {})}
    n_times = raw.n_times
    seen_starts: set[int] = set()
    raw_entries: list[tuple[int, int, float]] = []
    unmapped_seconds = 0.0

    for onset, duration, desc in zip(annotations.onset, annotations.duration, annotations.description):
        label = ann_map.get(str(desc).strip())
        if label not in STAGE_TO_INDEX:
            unmapped_seconds += max(0.0, float(duration))
            continue
        stage_idx = STAGE_TO_INDEX[label]
        n_chunks = int(math.floor((float(duration) + 1e-6) / epoch_s))
        for k in range(n_chunks):
            start_s = float(onset) + k * epoch_s
            start_idx = int(round((start_s - time_offset_s) * sfreq))
            if start_idx < 0 or start_idx + n_samp > n_times or start_idx in seen_starts:
                continue
            seen_starts.add(start_idx)
            raw_entries.append((start_idx, stage_idx, start_s))

    if not raw_entries:
        raise ValueError("No valid scored sleep epochs found after mapping annotations")

    raw_entries.sort(key=lambda item: item[0])
    starts = np.asarray([item[0] for item in raw_entries], dtype=np.int64)
    stages = np.asarray([item[1] for item in raw_entries], dtype=np.int64)
    times_s = np.asarray([item[2] for item in raw_entries], dtype=np.float64)
    n_scored_before_trim = len(stages)

    # Trim extended pre- and post-sleep wakefulness following standard Sleep-EDF protocol.
    trim_wake_min = epoch_cfg.get("trim_wake_min", 30.0)
    if trim_wake_min is not None:
        trim_s = float(trim_wake_min) * 60.0
        sleep_mask = stages != STAGE_TO_INDEX["W"]
        if not np.any(sleep_mask):
            raise ValueError("Recording contains only Wake epochs; cannot anchor sleep window for trimming")
        first_sleep = times_s[sleep_mask][0]
        last_sleep = times_s[sleep_mask][-1]
        keep = (times_s >= first_sleep - trim_s - 1e-6) & (times_s <= last_sleep + trim_s + 1e-6)
        starts = starts[keep]
        stages = stages[keep]
        times_s = times_s[keep]

    signal_data = raw.get_data()
    epochs = np.empty((len(starts), signal_data.shape[0], n_samp), dtype=np.float64)
    for idx, start_idx in enumerate(starts):
        epochs[idx] = signal_data[:, start_idx:start_idx + n_samp]

    max_ptp_uv = epoch_cfg.get("max_peak_to_peak_uv", 1000.0)
    n_rejected_ptp = 0
    if max_ptp_uv is not None:
        ptp_uv = (epochs.max(axis=-1) - epochs.min(axis=-1)).max(axis=-1) * 1e6
        good = ptp_uv <= float(max_ptp_uv)
        n_rejected_ptp = int(np.sum(~good))
        epochs = epochs[good]
        stages = stages[good]
        times_s = times_s[good]

    if len(stages) == 0:
        raise ValueError("All scored epochs were rejected by the peak-to-peak amplitude threshold")

    stage_counts = {stage: int(np.sum(stages == idx)) for idx, stage in enumerate(STAGES)}
    audit = {
        "epoch_seconds": epoch_s,
        "n_scored_before_trim": int(n_scored_before_trim),
        "n_after_trim": int(len(stages) + n_rejected_ptp),
        "n_rejected_peak_to_peak": int(n_rejected_ptp),
        "n_retained": int(len(stages)),
        "unmapped_duration_s": round(float(unmapped_seconds), 2),
        "stage_epoch_counts": stage_counts,
    }
    return epochs, stages, times_s, audit


def compute_macro_architecture(stages: np.ndarray, epoch_s: float) -> dict:
    """Compute AASM overnight sleep macro-architecture metrics from trimmed epochs."""
    n_total = len(stages)
    trt_min = n_total * epoch_s / 60.0
    sleep_mask = stages != STAGE_TO_INDEX["W"]
    n_sleep = int(np.sum(sleep_mask))
    tst_min = n_sleep * epoch_s / 60.0
    se_pct = (100.0 * n_sleep / n_total) if n_total > 0 else 0.0
    stage_pct_tst = {}
    for stage in ("N1", "N2", "N3", "REM"):
        count = int(np.sum(stages == STAGE_TO_INDEX[stage]))
        stage_pct_tst[stage] = (100.0 * count / n_sleep) if n_sleep > 0 else 0.0
    return {
        "trimmed_recording_min": float(trt_min),
        "total_sleep_time_min": float(tst_min),
        "sleep_efficiency_pct": float(se_pct),
        "stage_pct_of_tst": stage_pct_tst,
    }


def fit_aperiodic_slope(freqs: np.ndarray, psd: np.ndarray, fit_hz: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit log10(PSD) = offset - exponent * log10(f) by closed-form OLS over fit_hz."""
    f_lo, f_hi = float(fit_hz[0]), float(fit_hz[1])
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if int(np.sum(mask)) < 5:
        raise ValueError(f"Aperiodic fit range {fit_hz} contains fewer than 5 frequency bins")
    x = np.log10(freqs[mask])
    y = np.log10(np.maximum(psd[..., mask], 1e-30))
    x_mean = float(x.mean())
    x_centered = x - x_mean
    denom = float(np.sum(x_centered ** 2))
    y_mean = y.mean(axis=-1, keepdims=True)
    y_centered = y - y_mean
    slope = np.sum(y_centered * x_centered, axis=-1) / denom
    offset = y_mean[..., 0] - slope * x_mean
    exponent = -slope
    ss_tot = np.sum(y_centered ** 2, axis=-1)
    y_hat = offset[..., None] + slope[..., None] * x
    ss_res = np.sum((y - y_hat) ** 2, axis=-1)
    r2 = np.where(ss_tot > 1e-30, 1.0 - ss_res / np.maximum(ss_tot, 1e-30), 0.0)
    return exponent, offset, r2


def compute_epoch_spectra(epochs_v: np.ndarray, sfreq: float, spec_cfg: dict) -> dict:
    """Compute Hann-windowed Welch PSD, band powers, spectral entropy, and aperiodic slope."""
    seg_s = float(spec_cfg.get("segment_seconds", 4.0))
    overlap_frac = float(spec_cfg.get("overlap_fraction", 0.5))
    window = str(spec_cfg.get("window", "hann"))
    if window != "hann":
        raise ValueError(f"Expected Hann window for Welch PSD, received {window!r}")
    if not (0.0 <= overlap_frac < 1.0):
        raise ValueError(f"overlap_fraction must be in [0, 1), received {overlap_frac}")

    nperseg = int(round(seg_s * sfreq))
    if nperseg > epochs_v.shape[-1] or nperseg < 16:
        raise ValueError(f"Invalid Welch segment size {nperseg} for epoch length {epochs_v.shape[-1]}")
    noverlap = int(round(overlap_frac * nperseg))
    freqs, psd = signal.welch(
        epochs_v, fs=sfreq, window="hann", nperseg=nperseg, noverlap=noverlap, axis=-1
    )

    total_lo, total_hi = spec_cfg.get("total_power_hz", (0.5, 30.0))
    tot_mask = (freqs >= float(total_lo)) & (freqs <= float(total_hi))
    if int(np.sum(tot_mask)) < 4:
        raise ValueError("Total power frequency mask has fewer than 4 bins")
    total_power = np.maximum(_TRAPEZOID(psd[..., tot_mask], freqs[tot_mask], axis=-1), 1e-30)

    bands_cfg = spec_cfg.get("bands_hz", DEFAULT_BANDS_HZ)
    abs_bands = {}
    rel_bands = {}
    for name in BAND_NAMES:
        f_lo, f_hi = bands_cfg[name]
        mask = (freqs >= float(f_lo)) & (freqs <= float(f_hi))
        power = np.maximum(_TRAPEZOID(psd[..., mask], freqs[mask], axis=-1), 1e-30)
        abs_bands[name] = power
        rel_bands[name] = power / total_power

    # Normalized spectral entropy over [0.5, 30.0] Hz.
    p_norm = psd[..., tot_mask] / np.maximum(psd[..., tot_mask].sum(axis=-1, keepdims=True), 1e-30)
    p_safe = np.maximum(p_norm, 1e-30)
    spec_entropy = -np.sum(p_safe * np.log(p_safe), axis=-1) / math.log(p_norm.shape[-1])

    aperiodic_hz = tuple(spec_cfg.get("aperiodic_fit_hz", (30.0, 45.0)))
    if float(aperiodic_hz[1]) >= sfreq / 2.0 - 1.0:
        raise ValueError(f"Aperiodic upper bound {aperiodic_hz[1]} Hz is too close to Nyquist ({sfreq / 2.0} Hz)")
    exponent, offset, r2 = fit_aperiodic_slope(freqs, psd, aperiodic_hz)

    return {
        "freqs_hz": freqs,
        "psd_v2_per_hz": psd,
        "total_power_v2": total_power,
        "abs_power_v2": abs_bands,
        "rel_power": rel_bands,
        "spectral_entropy": spec_entropy,
        "aperiodic_exponent": exponent,
        "aperiodic_offset": offset,
        "aperiodic_r2": r2,
    }


def detect_spindles_per_epoch(
    epochs_v: np.ndarray,
    stages: np.ndarray | None,
    sfreq: float,
    spindle_cfg: dict,
) -> dict:
    """Detect NREM sleep spindles (11-16 Hz, 0.5-2.0 s) on a single EEG channel per epoch.

    Uses zero-phase SOS bandpass filtering, sliding 0.3 s RMS envelope, relative sigma power,
    and participant-adaptive median/MAD thresholding inspired by Lacourse et al. (2019).
    When ``stages`` is provided, calibrates the amplitude baseline on N2 epochs (for labeled
    physiological contrast C4); when ``stages`` is ``None``, calibrates strictly label-free
    on all retained epochs (for zero-leakage LOSO decoding features).
    """
    if epochs_v.ndim != 2:
        raise ValueError(f"Expected 2D single-channel epoch array (n_epochs, n_samples), got {epochs_v.shape}")
    n_epochs, n_samp = epochs_v.shape
    epoch_s = n_samp / sfreq
    f_lo, f_hi = spindle_cfg.get("band_hz", (11.0, 16.0))
    broad_lo, broad_hi = spindle_cfg.get("broad_hz", (0.3, 30.0))
    rms_win_s = float(spindle_cfg.get("rms_window_s", 0.3))
    z_thresh = float(spindle_cfg.get("n2_mad_threshold", 1.5))
    min_rel_sigma = float(spindle_cfg.get("min_relative_sigma", 0.18))
    min_rms_uv = float(spindle_cfg.get("min_rms_uv", 3.5))
    min_dur_s = float(spindle_cfg.get("min_duration_s", 0.5))
    max_dur_s = float(spindle_cfg.get("max_duration_s", 2.0))
    merge_gap_s = float(spindle_cfg.get("merge_gap_s", 0.1))

    nyq = sfreq / 2.0
    sos_sigma = signal.butter(4, [float(f_lo) / nyq, float(f_hi) / nyq], btype="bandpass", output="sos")
    sos_broad = signal.butter(4, [float(broad_lo) / nyq, min(float(broad_hi), nyq - 1.0) / nyq],
                              btype="bandpass", output="sos")

    uv = epochs_v * 1e6
    sig_sigma = signal.sosfiltfilt(sos_sigma, uv, axis=-1)
    sig_broad = signal.sosfiltfilt(sos_broad, uv, axis=-1)

    win_n = max(3, int(round(rms_win_s * sfreq)))
    rms_sigma = np.sqrt(np.maximum(ndimage.uniform_filter1d(sig_sigma ** 2, size=win_n, axis=-1), 0.0))
    rms_broad = np.sqrt(np.maximum(ndimage.uniform_filter1d(sig_broad ** 2, size=win_n, axis=-1), 1e-12))
    rel_sigma = (rms_sigma ** 2) / np.maximum(rms_broad ** 2, 1e-12)

    # Calibrate envelope threshold from N2 baseline when stages are supplied;
    # otherwise calibrate strictly label-free across all retained epochs.
    n2_mask = (stages == STAGE_TO_INDEX["N2"]) if stages is not None else np.zeros(n_epochs, dtype=bool)
    ref_rms = rms_sigma[n2_mask].ravel() if np.any(n2_mask) else rms_sigma.ravel()
    med_rms = float(np.median(ref_rms))
    mad_rms = float(1.4826 * np.median(np.abs(ref_rms - med_rms)))
    amp_thresh = max(min_rms_uv, med_rms + z_thresh * mad_rms)

    merge_gap_n = int(round(merge_gap_s * sfreq))
    min_dur_n = int(round(min_dur_s * sfreq))
    max_dur_n = int(round(max_dur_s * sfreq))
    edge_guard = max(1, int(round(0.15 * sfreq)))

    counts_per_epoch = np.zeros(n_epochs, dtype=np.int64)
    durations_s: list[float] = []
    amplitudes_uv: list[float] = []
    peak_freqs_hz: list[float] = []
    event_stages: list[int] = []

    for ep_idx in range(n_epochs):
        active = (rms_sigma[ep_idx] >= amp_thresh) & (rel_sigma[ep_idx] >= min_rel_sigma)
        active[:edge_guard] = False
        active[-edge_guard:] = False
        if not np.any(active):
            continue
        padded = np.concatenate(([False], active, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
        # Merge adjacent candidate bursts separated by < merge_gap_s.
        merged: list[list[int]] = []
        for start, stop in edges:
            if merged and int(start) - merged[-1][1] <= merge_gap_n:
                merged[-1][1] = int(stop)
            else:
                merged.append([int(start), int(stop)])
        for start, stop in merged:
            length = stop - start
            if min_dur_n <= length <= max_dur_n:
                counts_per_epoch[ep_idx] += 1
                seg = sig_sigma[ep_idx, start:stop]
                durations_s.append(length / sfreq)
                amplitudes_uv.append(float(seg.max() - seg.min()))
                # Estimate instantaneous frequency from positive zero-crossings.
                crossings = np.flatnonzero((seg[:-1] <= 0.0) & (seg[1:] > 0.0))
                if len(crossings) >= 2:
                    est_hz = (len(crossings) - 1) / ((crossings[-1] - crossings[0]) / sfreq)
                    peak_freqs_hz.append(float(np.clip(est_hz, f_lo, f_hi)))
                else:
                    peak_freqs_hz.append(float(0.5 * (f_lo + f_hi)))
                if stages is not None:
                    event_stages.append(int(stages[ep_idx]))

    stage_density = {}
    if stages is not None:
        for stage_idx, stage in enumerate(STAGES):
            ep_mask = stages == stage_idx
            n_ep = int(np.sum(ep_mask))
            minutes = n_ep * epoch_s / 60.0
            stage_density[stage] = float(counts_per_epoch[ep_mask].sum() / minutes) if minutes > 0 else None

    n2_ev = [i for i, s in enumerate(event_stages) if s == STAGE_TO_INDEX["N2"]]
    return {
        "counts_per_epoch": counts_per_epoch,
        "density_per_min_by_stage": stage_density,
        "baseline_used": "N2" if np.any(n2_mask) else "all_epochs",
        "threshold_rms_uv": float(amp_thresh),
        "n2_spindle_count": int(len(n2_ev)),
        "n2_mean_duration_s": _finite_float(np.mean([durations_s[i] for i in n2_ev])) if n2_ev else None,
        "n2_mean_ptp_uv": _finite_float(np.mean([amplitudes_uv[i] for i in n2_ev])) if n2_ev else None,
        "n2_mean_freq_hz": _finite_float(np.mean([peak_freqs_hz[i] for i in n2_ev])) if n2_ev else None,
    }


def extract_epoch_feature_matrix(epochs_v: np.ndarray, spectra: dict, spindle_counts: np.ndarray) -> np.ndarray:
    """Build deterministic per-epoch spectral, aperiodic, Hjorth, and temporal-context features."""
    n_epochs, n_ch, _ = epochs_v.shape
    cols = []
    for ch in range(n_ch):
        for band in BAND_NAMES:
            cols.append(np.log10(np.maximum(spectra["abs_power_v2"][band][:, ch], 1e-30)))
            cols.append(spectra["rel_power"][band][:, ch])
        cols.append(np.log10(spectra["abs_power_v2"]["delta"][:, ch] / spectra["abs_power_v2"]["beta"][:, ch]))
        cols.append(np.log10(spectra["abs_power_v2"]["theta"][:, ch] / spectra["abs_power_v2"]["alpha"][:, ch]))
        cols.append(np.log10(spectra["abs_power_v2"]["sigma"][:, ch] / spectra["abs_power_v2"]["delta"][:, ch]))
        cols.append(spectra["spectral_entropy"][:, ch])
        cols.append(spectra["aperiodic_exponent"][:, ch])
        cols.append(spectra["aperiodic_offset"][:, ch])
        # Hjorth activity, mobility, complexity (time-domain arousal descriptors).
        x = epochs_v[:, ch, :]
        dx = np.diff(x, axis=-1)
        ddx = np.diff(dx, axis=-1)
        var_x = np.maximum(np.var(x, axis=-1), 1e-30)
        var_dx = np.maximum(np.var(dx, axis=-1), 1e-30)
        var_ddx = np.maximum(np.var(ddx, axis=-1), 1e-30)
        mobility = np.sqrt(var_dx / var_x)
        complexity = np.sqrt(var_ddx / var_dx) / np.maximum(mobility, 1e-12)
        cols.extend([np.log10(var_x), mobility, complexity])
    cols.append(spindle_counts.astype(np.float64))
    base = np.column_stack(cols)

    # Strictly within-subject [t-1, t, t+1] temporal smoothing (zero cross-subject leakage).
    prev_f = np.vstack([base[0:1], base[:-1]])
    next_f = np.vstack([base[1:], base[-1:]])
    local_mean = 0.5 * (prev_f + next_f)
    local_diff = next_f - prev_f
    return np.hstack([base, local_mean, local_diff])


def _fit_shrinkage_lda(
    x_train: np.ndarray,
    y_train: np.ndarray,
    shrinkage: float = 0.15,
    prior_power: float = 0.5,
) -> dict:
    """Fit deterministic shrinkage LDA strictly on training fold samples."""
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z = (x_train - mu) / sd

    n_samples, n_feat = z.shape
    classes = np.unique(y_train)
    means = {}
    priors = {}
    centered = np.empty_like(z)
    for cls in classes:
        mask = y_train == cls
        cls_mean = z[mask].mean(axis=0)
        means[int(cls)] = cls_mean
        centered[mask] = z[mask] - cls_mean
        priors[int(cls)] = float(np.sum(mask)) / float(n_samples)

    # Tempered priors balance recall on rare N1/REM stages without ignoring base rates.
    raw_weights = {cls: p ** float(prior_power) for cls, p in priors.items()}
    norm = sum(raw_weights.values())
    log_priors = {cls: math.log(w / norm) for cls, w in raw_weights.items()}

    denom = max(1, n_samples - len(classes))
    cov = (centered.T @ centered) / denom
    mean_var = float(np.trace(cov)) / n_feat if n_feat > 0 else 1.0
    reg_cov = (1.0 - shrinkage) * cov + shrinkage * max(mean_var, 1e-6) * np.eye(n_feat)
    reg_cov.flat[::n_feat + 1] += 1e-6

    weights = {}
    intercepts = {}
    for cls, cls_mean in means.items():
        w = np.linalg.solve(reg_cov, cls_mean)
        weights[cls] = w
        intercepts[cls] = -0.5 * float(cls_mean @ w) + log_priors[cls]
    return {"mu": mu, "sd": sd, "classes": [int(c) for c in classes], "weights": weights, "intercepts": intercepts}


def _predict_shrinkage_lda(model: dict, x_test: np.ndarray) -> np.ndarray:
    z = (x_test - model["mu"]) / model["sd"]
    classes = model["classes"]
    scores = np.column_stack([z @ model["weights"][c] + model["intercepts"][c] for c in classes])
    return np.asarray([classes[idx] for idx in np.argmax(scores, axis=1)], dtype=np.int64)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = np.zeros((len(STAGES), len(STAGES)), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        cm[int(truth), int(pred)] += 1
    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0
    recalls, f1s = [], []
    per_stage = {}
    for idx, stage in enumerate(STAGES):
        tp = int(cm[idx, idx])
        support = int(cm[idx, :].sum())
        pred_pos = int(cm[:, idx].sum())
        rec = tp / support if support > 0 else None
        prec = tp / pred_pos if pred_pos > 0 else None
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if support > 0 else None)
        if support > 0:
            recalls.append(float(rec))
            f1s.append(float(f1))
        per_stage[stage] = {
            "support": support,
            "precision": _finite_float(prec),
            "recall": _finite_float(rec),
            "f1": _finite_float(f1),
        }
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    pe = float(np.dot(row_sums, col_sums)) / float(total * total) if total > 0 else 0.0
    kappa = (accuracy - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 0.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "cohens_kappa": float(kappa),
        "per_stage": per_stage,
        "confusion_matrix": cm,
    }


def run_loso_decoding(participant_records: list[dict], decoding_cfg: dict) -> dict:
    """Evaluate 5-stage classification with strict Leave-One-Subject-Out CV (zero leakage)."""
    if len(participant_records) < 2:
        return {
            "status": "not_applicable",
            "reason": "LOSO cross-validation requires at least 2 participants",
            "folds": [],
            "confusion_matrix": np.zeros((len(STAGES), len(STAGES)), dtype=np.int64).tolist(),
        }

    shrinkage = float(decoding_cfg.get("lda_shrinkage", 0.15))
    prior_power = float(decoding_cfg.get("prior_power", 0.5))
    folds = []
    pooled_true = []
    pooled_pred = []

    for test_idx, test_rec in enumerate(participant_records):
        x_train = np.vstack([rec["features"] for i, rec in enumerate(participant_records) if i != test_idx])
        y_train = np.concatenate([rec["stages"] for i, rec in enumerate(participant_records) if i != test_idx])
        model = _fit_shrinkage_lda(x_train, y_train, shrinkage=shrinkage, prior_power=prior_power)
        y_pred = _predict_shrinkage_lda(model, test_rec["features"])
        fold_metrics = _classification_metrics(test_rec["stages"], y_pred)
        folds.append({
            "subject": test_rec["subject"],
            "n_epochs": int(len(test_rec["stages"])),
            "accuracy": fold_metrics["accuracy"],
            "balanced_accuracy": fold_metrics["balanced_accuracy"],
            "macro_f1": fold_metrics["macro_f1"],
            "cohens_kappa": fold_metrics["cohens_kappa"],
        })
        pooled_true.append(test_rec["stages"])
        pooled_pred.append(y_pred)

    pooled = _classification_metrics(np.concatenate(pooled_true), np.concatenate(pooled_pred))
    return {
        "status": "computed",
        "classifier": "shrinkage_lda_temporal_context",
        "lda_shrinkage": shrinkage,
        "prior_power": prior_power,
        "n_folds": len(folds),
        "mean_fold_accuracy": float(np.mean([f["accuracy"] for f in folds])),
        "mean_fold_balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in folds])),
        "mean_fold_macro_f1": float(np.mean([f["macro_f1"] for f in folds])),
        "mean_fold_cohens_kappa": float(np.mean([f["cohens_kappa"] for f in folds])),
        "pooled_accuracy": pooled["accuracy"],
        "pooled_balanced_accuracy": pooled["balanced_accuracy"],
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled_cohens_kappa": pooled["cohens_kappa"],
        "per_stage": pooled["per_stage"],
        "confusion_matrix": pooled["confusion_matrix"].tolist(),
        "folds": folds,
    }


def analyze_participant(person: dict, data_root: Path, analysis_plan: dict, out_dir: Path) -> dict:
    """Run deterministic sleep-stage spectral, aperiodic, and spindle analysis for one subject."""
    subject = subject_id(person["subject"])
    psg_path = existing_file(data_root, person["psg"])
    hyp_path = existing_file(data_root, person["hypnogram"]) if person.get("hypnogram") else None

    channels = list(analysis_plan["channels"])
    primary_ch = str(analysis_plan["primary_channel"])
    posterior_ch = analysis_plan.get("posterior_channel")
    if primary_ch not in channels:
        raise ValueError(f"primary_channel {primary_ch!r} must be listed in analysis_plan.channels")
    if posterior_ch is not None and posterior_ch not in channels:
        raise ValueError(f"posterior_channel {posterior_ch!r} must be listed in analysis_plan.channels")

    raw = read_recording(psg_path, preload=False)
    missing = [ch for ch in channels if ch not in raw.ch_names]
    if missing:
        raise ValueError(f"{subject}: missing required EEG channel(s) {missing}; available: {raw.ch_names}")
    raw.pick(channels)
    raw.reorder_channels(channels)

    annotations = read_hypnogram_annotations(hyp_path) if hyp_path is not None else raw.annotations
    sfreq = float(raw.info["sfreq"])
    epoch_cfg = analysis_plan.get("epoching", {})
    bounds = _trimmed_crop_bounds(annotations, epoch_cfg, duration_s=raw.n_times / sfreq, pad_s=60.0)
    orig_first_samp = int(raw.first_samp)
    time_offset_s = 0.0
    if bounds is not None:
        raw.crop(tmin=bounds[0], tmax=bounds[1], include_tmax=False)
        time_offset_s = float(raw.first_samp - orig_first_samp) / sfreq
    raw.load_data()

    prep_cfg = analysis_plan.get("preprocessing", {})
    l_freq = float(prep_cfg.get("l_freq_hz", 0.3))
    h_freq = float(prep_cfg.get("h_freq_hz", 45.0))
    if h_freq >= sfreq / 2.0:
        raise ValueError(f"{subject}: h_freq_hz ({h_freq}) must be below Nyquist ({sfreq / 2.0} Hz)")
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", n_jobs=1, verbose="ERROR")
    notch_hz = prep_cfg.get("notch_hz")
    if notch_hz is not None:
        raw.notch_filter(freqs=float(notch_hz), n_jobs=1, verbose="ERROR")

    epochs_v, stages, times_s, audit = parse_stage_epochs(
        raw, annotations, epoch_cfg, time_offset_s=time_offset_s
    )
    macro = compute_macro_architecture(stages, audit["epoch_seconds"])
    spectra = compute_epoch_spectra(epochs_v, sfreq, analysis_plan.get("spectral", {}))

    primary_idx = channels.index(primary_ch)
    posterior_idx = channels.index(posterior_ch) if posterior_ch is not None else None
    spindles = detect_spindles_per_epoch(
        epochs_v[:, primary_idx, :], stages, sfreq, analysis_plan.get("spindles", {})
    )
    # Use strictly label-free (all-epoch baseline) spindle counts for LOSO decoding features
    # so held-out participant stage labels never influence test features.
    spindles_blind = detect_spindles_per_epoch(
        epochs_v[:, primary_idx, :], None, sfreq, analysis_plan.get("spindles", {})
    )
    features = extract_epoch_feature_matrix(epochs_v, spectra, spindles_blind["counts_per_epoch"])

    # Aggregate per-stage participant medians (robust against transient movement/arousal epochs).
    min_ep = int(epoch_cfg.get("min_epochs_per_stage", 5))
    stage_metrics = {}
    stage_psd = np.full((len(STAGES), len(spectra["freqs_hz"])), np.nan, dtype=np.float64)
    for stage_idx, stage in enumerate(STAGES):
        mask = stages == stage_idx
        n_ep = int(np.sum(mask))
        eligible = n_ep >= min_ep
        if n_ep > 0:
            stage_psd[stage_idx] = np.median(spectra["psd_v2_per_hz"][mask, primary_idx, :], axis=0)
        entry = {
            "n_epochs": n_ep,
            "eligible": bool(eligible),
            "relative_delta": _finite_float(np.median(spectra["rel_power"]["delta"][mask, primary_idx])) if eligible else None,
            "relative_theta": _finite_float(np.median(spectra["rel_power"]["theta"][mask, primary_idx])) if eligible else None,
            "relative_alpha": _finite_float(np.median(spectra["rel_power"]["alpha"][mask, primary_idx])) if eligible else None,
            "relative_sigma": _finite_float(np.median(spectra["rel_power"]["sigma"][mask, primary_idx])) if eligible else None,
            "relative_beta": _finite_float(np.median(spectra["rel_power"]["beta"][mask, primary_idx])) if eligible else None,
            "spectral_entropy": _finite_float(np.median(spectra["spectral_entropy"][mask, primary_idx])) if eligible else None,
            "aperiodic_exponent": _finite_float(np.median(spectra["aperiodic_exponent"][mask, primary_idx])) if eligible else None,
            "aperiodic_r2": _finite_float(np.median(spectra["aperiodic_r2"][mask, primary_idx])) if eligible else None,
            "spindle_density_per_min": _finite_float(spindles["density_per_min_by_stage"][stage]) if eligible else None,
        }
        if posterior_idx is not None:
            entry["posterior_relative_alpha"] = (
                _finite_float(np.median(spectra["rel_power"]["alpha"][mask, posterior_idx])) if eligible else None
            )
        stage_metrics[stage] = entry

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "PARTICIPANT_FEATURES.npz",
        freqs_hz=spectra["freqs_hz"],
        stage_names=np.asarray(STAGES),
        stage_psd_primary_v2_per_hz=stage_psd,
        epoch_stages=stages,
        epoch_times_s=times_s,
        spindle_counts_per_epoch=spindles["counts_per_epoch"],
    )
    summary = {
        "subject": subject,
        "sfreq_hz": sfreq,
        "channels": channels,
        "primary_channel": primary_ch,
        "posterior_channel": posterior_ch,
        "epoch_audit": audit,
        "macro_architecture": macro,
        "spindle_summary": {k: v for k, v in spindles.items() if k != "counts_per_epoch"},
        "stage_metrics": stage_metrics,
    }
    write_json(out_dir / "participant_summary.json", summary)
    return {
        "subject": subject,
        "summary": summary,
        "freqs_hz": spectra["freqs_hz"],
        "stage_psd_primary": stage_psd,
        "stages": stages,
        "times_s": times_s,
        "features": features,
    }


def compute_paired_contrast(
    participants: list[dict],
    contrast_id: str,
    metric: str,
    stage_a: str,
    stage_b: str,
    predicted_direction: str,
) -> dict:
    """Compute within-subject paired t, Wilcoxon signed-rank, and Cohen's dz for one contrast."""
    included, excluded = [], []
    vals_a, vals_b = [], []
    for rec in participants:
        sub = rec["subject"]
        a = rec["summary"]["stage_metrics"][stage_a].get(metric)
        b = rec["summary"]["stage_metrics"][stage_b].get(metric)
        if a is None or b is None:
            excluded.append(sub)
        else:
            included.append(sub)
            vals_a.append(float(a))
            vals_b.append(float(b))

    n = len(included)
    if n < 2:
        return {
            "id": contrast_id,
            "metric": metric,
            "stage_a": stage_a,
            "stage_b": stage_b,
            "predicted_direction": predicted_direction,
            "status": "insufficient_pairs",
            "n_pairs": n,
            "subjects_included": included,
            "subjects_excluded": excluded,
        }

    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    diff = arr_a - arr_b
    mean_diff = float(diff.mean())
    sd_diff = float(diff.std(ddof=1))
    sem_diff = sd_diff / math.sqrt(n)
    if sd_diff <= 1e-15:
        t_stat = 0.0
        p_t = 1.0
        dz = 0.0
    else:
        t_res = stats.ttest_rel(arr_a, arr_b)
        t_stat = float(t_res.statistic)
        p_t = float(t_res.pvalue)
        dz = mean_diff / sd_diff
        np.testing.assert_allclose(t_stat, mean_diff / sem_diff, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(p_t, 2.0 * stats.t.sf(abs(t_stat), n - 1), atol=1e-12, rtol=1e-12)

    if np.allclose(diff, 0.0):
        w_stat, p_w = 0.0, 1.0
    else:
        w_res = stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
        w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)

    direction_matches = (mean_diff > 0) if predicted_direction == "positive" else (mean_diff < 0)
    return {
        "id": contrast_id,
        "metric": metric,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "predicted_direction": predicted_direction,
        "status": "computed",
        "n_pairs": n,
        "subjects_included": included,
        "subjects_excluded": excluded,
        "mean_stage_a": float(arr_a.mean()),
        "sd_stage_a": float(arr_a.std(ddof=1)),
        "mean_stage_b": float(arr_b.mean()),
        "sd_stage_b": float(arr_b.std(ddof=1)),
        "mean_difference": mean_diff,
        "sd_difference": sd_diff,
        "sem_difference": sem_diff,
        "cohens_dz": float(dz),
        "paired_t": t_stat,
        "degrees_of_freedom": n - 1,
        "p_two_sided": p_t,
        "wilcoxon_statistic": w_stat,
        "wilcoxon_p_two_sided": p_w,
        "direction_matches_prediction": bool(direction_matches),
        "values_stage_a": [float(v) for v in arr_a],
        "values_stage_b": [float(v) for v in arr_b],
    }


def run_group(plan: dict, data_root: Path, work: Path) -> tuple[Path, Path]:
    """Validate all inputs up front, analyze every participant, and write group deliverables."""
    case = subject_id(plan["case"])
    people = plan["people"]
    check_subjects(people)
    for person in people:
        existing_file(data_root, person["psg"])
        if person.get("hypnogram"):
            existing_file(data_root, person["hypnogram"])

    analysis_plan = plan["analysis_plan"]
    participants = []
    for person in people:
        rec = analyze_participant(person, data_root, analysis_plan, work / "participants" / person["subject"])
        participants.append(rec)

    # Verify compatible frequency grids before stacking PSD evidence.
    freqs = participants[0]["freqs_hz"]
    for rec in participants[1:]:
        if not np.allclose(rec["freqs_hz"], freqs, atol=1e-9, rtol=0):
            raise ValueError(
                f"Frequency grid mismatch between {participants[0]['subject']} and {rec['subject']}; "
                "ensure matching sampling rate and Welch segment_seconds"
            )

    primary_results = [
        compute_paired_contrast(participants, cid, metric, sa, sb, direction)
        for cid, metric, sa, sb, direction in PRIMARY_CONTRASTS
    ]
    computed_idx = [i for i, item in enumerate(primary_results) if item["status"] == "computed"]
    if computed_idx:
        p_raw = np.asarray([primary_results[i]["p_two_sided"] for i in computed_idx], dtype=np.float64)
        alpha = float(analysis_plan.get("statistics", {}).get("fdr_alpha", 0.05))
        sig, p_fdr = mne.stats.fdr_correction(p_raw, alpha=alpha, method="indep")
        for pos, idx in enumerate(computed_idx):
            primary_results[idx]["p_fdr"] = float(p_fdr[pos])
            primary_results[idx]["significant_fdr"] = bool(sig[pos])

    secondary_results = [
        compute_paired_contrast(
            participants,
            "S2_delta_N3_minus_W",
            "relative_delta",
            "N3",
            "W",
            "positive",
        )
    ]
    if analysis_plan.get("posterior_channel") is not None:
        secondary_results.insert(
            0,
            compute_paired_contrast(
                participants,
                "S1_posterior_alpha_W_minus_N2",
                "posterior_relative_alpha",
                "W",
                "N2",
                "positive",
            ),
        )

    loso = run_loso_decoding(participants, analysis_plan.get("decoding", {}))

    # Write flat participant × stage metrics TSV for external auditing and plotting.
    metric_cols = (
        "n_epochs", "relative_delta", "relative_theta", "relative_alpha",
        "relative_sigma", "relative_beta", "spectral_entropy",
        "aperiodic_exponent", "aperiodic_r2", "spindle_density_per_min",
    )
    with (work / "participant_metrics.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("subject", "stage", *metric_cols))
        for rec in participants:
            for stage in STAGES:
                row = rec["summary"]["stage_metrics"][stage]
                writer.writerow((rec["subject"], stage, *["" if row[col] is None else row[col] for col in metric_cols]))

    # Pack exact arrays used by figures.sleep_stage_summary into evidence.npz.
    psd_stack = np.stack([rec["stage_psd_primary"] for rec in participants], axis=0)
    contrast_arrays = {}
    for item in primary_results:
        if item["status"] == "computed":
            contrast_arrays[f"{item['id']}__a"] = np.asarray(item["values_stage_a"], dtype=np.float64)
            contrast_arrays[f"{item['id']}__b"] = np.asarray(item["values_stage_b"], dtype=np.float64)
        else:
            contrast_arrays[f"{item['id']}__a"] = np.asarray([], dtype=np.float64)
            contrast_arrays[f"{item['id']}__b"] = np.asarray([], dtype=np.float64)

    evidence_path = work / "evidence.npz"
    np.savez(
        evidence_path,
        subjects=np.asarray([rec["subject"] for rec in participants]),
        stages=np.asarray(STAGES),
        freqs_hz=freqs,
        stage_psd_primary_v2_per_hz=psd_stack,
        rep_subject=np.asarray(participants[0]["subject"]),
        rep_times_s=participants[0]["times_s"],
        rep_stages=participants[0]["stages"],
        loso_confusion=np.asarray(loso["confusion_matrix"], dtype=np.int64),
        loso_macro_f1=np.asarray(loso.get("pooled_macro_f1", -1.0), dtype=np.float64),
        loso_kappa=np.asarray(loso.get("pooled_cohens_kappa", -1.0), dtype=np.float64),
        **contrast_arrays,
    )

    macro_summary = {
        "mean_trimmed_recording_min": float(np.mean([r["summary"]["macro_architecture"]["trimmed_recording_min"] for r in participants])),
        "mean_total_sleep_time_min": float(np.mean([r["summary"]["macro_architecture"]["total_sleep_time_min"] for r in participants])),
        "mean_sleep_efficiency_pct": float(np.mean([r["summary"]["macro_architecture"]["sleep_efficiency_pct"] for r in participants])),
        "mean_stage_pct_of_tst": {
            stage: float(np.mean([r["summary"]["macro_architecture"]["stage_pct_of_tst"][stage] for r in participants]))
            for stage in ("N1", "N2", "N3", "REM")
        },
    }

    result_path = work / "result.json"
    write_json(
        result_path,
        {
            "status": "computed",
            "case": case,
            "n_subjects": len(participants),
            "subjects": [rec["subject"] for rec in participants],
            "primary_channel": analysis_plan["primary_channel"],
            "posterior_channel": analysis_plan.get("posterior_channel"),
            "macro_architecture_group_mean": macro_summary,
            "primary_contrasts": primary_results,
            "secondary_contrasts": secondary_results,
            "loso_decoding": loso,
            "participants": [rec["summary"] for rec in participants],
        },
    )
    return result_path, evidence_path
