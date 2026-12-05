"""Compute saved, per-participant reference features from the fixed cleaned state signals."""

import json
import runpy
from pathlib import Path

import antropy
import mne
import numpy as np
from scipy.signal import welch
from specparam import SpectralGroupModel

sample_entropy = runpy.run_path(str(Path(__file__).resolve().parents[3] /
                                    "skills/eeg-complexity/scripts/sample_entropy.py"))["sample_entropy"]

SHORT_METRICS = ("lzc", "sample_entropy", "permutation_entropy", "spectral_entropy")
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def positive_entropy(weights, axis=-1):
    total = weights.sum(axis=axis, keepdims=True)
    assert np.all(total > 0)
    p = weights / total
    log_p = np.zeros_like(p)
    np.log(p, out=log_p, where=p > 0)
    return (-p * log_p).sum(axis=axis)


def short_window_metrics(window, rate):
    bins, power = welch(window, fs=rate, nperseg=256, noverlap=128, axis=-1)
    spectrum = {key: positive_entropy(power[:, (bins >= low) & (bins < high)])
                / np.log(np.count_nonzero((bins >= low) & (bins < high)))
                for key, (low, high) in {"broadband": (0.5, 45.0), **BANDS}.items()}
    n = window.shape[-1]
    symbols = (window > np.median(window, axis=-1, keepdims=True)).astype(np.int64)
    lzc = np.array([antropy.lziv_complexity(s, normalize=False) * np.log2(n) / n for s in symbols])
    samp = np.array([sample_entropy(x, m=2, r_fraction=0.2, closed=True)["sample_entropy"] for x in window])
    perm = np.array([antropy.perm_entropy(x, order=3, normalize=True) for x in window])
    eig = np.linalg.eigvalsh(np.cov(window))
    cov_entropy = float(positive_entropy(eig[eig > 0]))
    return np.stack([lzc, samp, perm, spectrum["broadband"]]), np.exp(cov_entropy), spectrum


def aperiodic_exponents(raw):
    long = mne.make_fixed_length_epochs(raw, duration=16, overlap=12, preload=True, verbose="ERROR")
    samples = long.get_data()
    rate = raw.info["sfreq"]
    f, density = welch(samples, fs=rate, nperseg=int(4 * rate), noverlap=int(2 * rate), axis=-1)
    model = SpectralGroupModel(aperiodic_mode="fixed", verbose=False)
    model.fit(f, density.reshape(-1, len(f)), freq_range=[1, 40], n_jobs=1)
    result = np.asarray(model.get_params("aperiodic", "exponent")).reshape(samples.shape[:2])
    assert np.isfinite(result).all()
    return result, (long.events[:, 0] - raw.first_samp) / rate


def verify_sample(wave):
    m, n = 2, len(wave)
    radius = 0.2 * float(wave.std(ddof=0))
    matrix = np.lib.stride_tricks.sliding_window_view(wave, m + 1)
    upper = np.triu_indices(n - m, k=1)
    pair_delta = abs(matrix[upper[0]] - matrix[upper[1]])
    counts = [int(np.count_nonzero(np.max(pair_delta[:, :width], axis=-1) <= radius)) for width in (m, m + 1)]
    measured = sample_entropy(wave, m=m, r_fraction=0.2, closed=True)
    assert counts == [measured["matching_pairs_m"], measured["matching_pairs_m_plus_1"]]
    return True


def features(source, destination, witness):
    with mne.io.read_raw_fif(source, preload=False, verbose="ERROR") as raw:
        rate = raw.info["sfreq"]
        assert rate == 250
        short = mne.make_fixed_length_epochs(raw, duration=5, overlap=3, preload=True, verbose="ERROR")
        rows = short.get_data()
        if witness:
            verify_sample(rows[0, 0])
        band_values = {key: [] for key in BANDS}
        omega, time_series = [], []
        for window in rows:
            measurements, spatial, bands = short_window_metrics(window, rate)
            time_series.append(measurements)
            omega.append(spatial)
            for key in band_values:
                band_values[key].append(bands[key])
        arrays = np.asarray(time_series)
        exp, long_t = aperiodic_exponents(raw)
        assert np.isfinite(arrays).all() and np.isfinite(omega).all()
        metrics = {name: float(np.median(arrays[:, i, :].mean(axis=1))) for i, name in enumerate(SHORT_METRICS)}
        metrics["omega"] = float(np.median(omega))
        metrics["aperiodic_exponent"] = float(np.median(exp.mean(axis=1)))
        np.savez_compressed(destination, short_values=arrays, short_metric_names=SHORT_METRICS,
                            short_window_time_s=(short.events[:, 0]-raw.first_samp)/rate, omega=np.array(omega),
                            aperiodic_exponent=exp, aperiodic_window_time_s=long_t, channels=raw.ch_names,
                            **{name+"_spectral_entropy": np.asarray(array) for name,array in band_values.items()})
        return {"window_count_5_s": len(short), "window_count_16_s": len(exp),
                "channels": raw.ch_names, "state_medians": metrics, "sample_entropy_pair_count_checked": witness}
