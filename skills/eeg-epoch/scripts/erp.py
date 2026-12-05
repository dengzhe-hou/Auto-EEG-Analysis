"""Integer-sample grids and ROI means for an explicitly approved ERP plan.

No filters, reference, baseline, rejection or scientific measurement window is
selected here. Dataset-specific event coding is loaded separately when needed.
"""
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory

import numpy as np


def epoch_sample_times(*, epoch_s, sfreq):
    """MNE-style integer-sample epoch grid; t=0 remains on the sample grid."""
    if not np.isfinite(sfreq) or sfreq <= 0 or len(epoch_s) != 2:
        raise ValueError("Supply a positive sfreq and two epoch bounds")
    if not np.isfinite(epoch_s).all() or epoch_s[0] > epoch_s[1]:
        raise ValueError("Epoch bounds must be finite and increasing")
    first, last = [int(round(float(t) * sfreq)) for t in epoch_s]
    return np.arange(first, last + 1, dtype=float) / sfreq


def mean_roi_amplitude(epochs, *, plus, minus, roi, window_s):
    """Measure plus-minus using actual Epochs.times and the supplied ROI/window.

    MNE EEG input is V. Output waveform and mean are uV. The input epochs are
    already processed according to the plan and are not modified here.
    """
    if len(window_s) != 2 or not np.isfinite(window_s).all() or window_s[0] > window_s[1]:
        raise ValueError("Supply an increasing finite measurement window")
    if not roi or len(set(roi)) != len(roi):
        raise ValueError("Supply distinct ROI channel names")
    missing = [name for name in roi if name not in epochs.ch_names]
    if missing:
        raise ValueError(f"ROI channels absent from actual epochs: {missing}; available: {epochs.ch_names}")
    types = epochs.get_channel_types(picks=roi)
    if any(kind != 'eeg' for kind in types):
        raise ValueError(f"ERP uV measurement requires EEG ROI channels; actual types: {dict(zip(roi, types))}")
    times = epochs.times.copy()
    # Nominal epoch endpoints may differ by up to half a sample after rounding.
    half_sample = .5 / float(epochs.info['sfreq'])
    if window_s[0] < times[0] - half_sample or window_s[1] > times[-1] + half_sample:
        raise ValueError(f"Approved window {window_s} exceeds actual epoch range "
                         f"[{times[0]}, {times[-1]}] at {epochs.info['sfreq']} Hz")
    mask = (times >= window_s[0]) & (times <= window_s[1])
    if not mask.any():
        raise ValueError("No actual epoch samples lie in the approved window")
    p, m = epochs[plus], epochs[minus]
    if not len(p) or not len(m):
        raise ValueError("Both planned conditions must have retained trials")
    waveform = (p.average(picks=roi).data - m.average(picks=roi).data).mean(axis=0) * 1e6
    if not np.isfinite(waveform).all():
        raise ValueError("The actual ROI difference contains non-finite samples")
    return {
        'roi_amplitude_uv': float(waveform[mask].mean()),
        'n_trials_plus': len(p), 'n_trials_minus': len(m),
        'times_s': times, 'roi_difference_uv': waveform,
        'amplitude_unit': np.asarray('uV'), 'sfreq_hz': np.asarray(epochs.info['sfreq']),
    }


def save_erp_outputs(workspace, *, result, evidence):
    """Save actual computed artifacts before optional diagnostics, once per run.

    A later failed check does not delete/rewrite these artifacts. For a revision
    use a new run directory and preserve the original execution evidence.
    """
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    paths = [workspace / 'result.json', workspace / 'analysis_evidence.npz']
    if any(path.exists() for path in paths):
        raise FileExistsError("ERP outputs already exist; choose a new run directory")
    serialized = json.dumps(result, indent=2, allow_nan=False) + '\n'
    with TemporaryDirectory(prefix=".erp-output-", dir=workspace) as staging:
        staged_result, staged_evidence = [Path(staging) / path.name for path in paths]
        np.savez(staged_evidence, **evidence)
        staged_result.write_text(serialized, encoding='utf-8')
        os.link(staged_evidence, paths[1])
        os.link(staged_result, paths[0])


def save_epoch_evidence(path, *, retained_signal_uV, times_s, channels, trial_audit):
    """Write native epochs in trial/channel/time order, aligned row-for-row with the retention audit."""
    kept = [row for row in trial_audit if row["decision"] == "retained"]
    signal = np.asarray(retained_signal_uV)
    grid = np.asarray(times_s)
    names = list(channels)
    if grid.ndim != 1 or signal.shape != (len(kept), len(names), len(grid)):
        raise ValueError("Epoch evidence must contain one trial × channel × time matrix with retained trials only")
    row_ids = [int(row["event_row"]) for row in kept]
    if len(set(row_ids)) != len(kept):
        raise ValueError("Keep a unique source event row for each retained epoch")
    if any(not isinstance(row["condition"], str) or not row["condition"].strip() for row in kept):
        raise ValueError("Keep the source condition name for each retained epoch")
    np.savez_compressed(path, times_s=grid, signal_uV=signal, channels=np.asarray(names, dtype=str),
                        event_row=np.asarray(row_ids, dtype=int),
                        sample=np.asarray([int(row["sample"]) for row in kept], dtype=int),
                        condition=np.asarray([row["condition"] for row in kept], dtype=str))


def verify_saved_epoch_waveforms(path, raw, *, trial_audit, channels, epoch_s, baseline_s, atol_uv, rtol, time_atol_s=0.0, time_rtol=0.0):
    """Verify every submitted native epoch against its source recording, in the approved ROI and units.

    This entry applies to unfiltered EEG in the original reference. Pass the thresholds
    from the approved comparison. It reads an existing archive and returns the number of verified trials.
    """
    grid = epoch_sample_times(epoch_s=epoch_s, sfreq=raw.info["sfreq"])
    offset = int(round(epoch_s[0] * raw.info["sfreq"]))
    baseline = None if baseline_s is None else (grid >= baseline_s[0]) & (grid <= baseline_s[1])
    if baseline is not None and not baseline.any():
        raise ValueError("The approved baseline contains no native samples")
    kept = [row for row in trial_audit if row["decision"] == "retained"]
    rows = [int(row["event_row"]) for row in kept]
    if len(rows) != len(set(rows)):
        raise ValueError("Repeated source event row among retained epochs")
    with np.load(path, allow_pickle=False) as saved:
        if (saved["channels"].tolist() != list(channels) or saved["times_s"].shape != grid.shape
                or not np.allclose(saved["times_s"], grid, atol=time_atol_s, rtol=time_rtol)):
            raise ValueError("Saved channels or native sample times differ from the plan")
        expected_keys = {"event_row": rows, "sample": [int(row["sample"]) for row in kept],
                         "condition": [row["condition"] for row in kept]}
        for key, expected in expected_keys.items():
            if saved[key].tolist() != expected:
                raise ValueError(f"Saved {key} differs from the retained trial audit")
        values = saved["signal_uV"]
        if values.shape != (len(kept), len(channels), len(grid)):
            raise ValueError("Saved waveform shape differs from the retained trial, channel or sample count")
        for idx, row in enumerate(kept):
            start = int(row["sample"]) + offset
            if start < 0 or start + len(grid) > raw.n_times:
                raise ValueError(f"Source event row {rows[idx]} falls outside the native epoch bounds")
            native = raw.get_data(picks=list(channels), start=start, stop=start + len(grid)) * 1e6
            if baseline is not None:
                native -= native[:, baseline].mean(axis=1, keepdims=True)
            matches = np.isclose(values[idx], native, atol=atol_uv, rtol=rtol)
            if not matches.all():
                channel_idx, sample_idx = np.argwhere(~matches)[0]
                raise ValueError(f"Waveform differs from source event row {rows[idx]}, channel "
                                 f"{channels[channel_idx]}, native sample {start + sample_idx}")
    return len(kept)
