"""Compute resting-state outputs from ordered, separately cleaned acquisition blocks."""

from itertools import groupby

import mne
import numpy as np
from scipy import stats
from scipy.signal import get_window, welch


def summarize_microstates(blocks, names, sample_rate):
    """Combine durations and transition counts without including a cross-block transition."""
    from pycrostates.segmentation import compute_expected_transition_matrix, compute_transition_matrix

    n_states = len(names)
    states, denom = [], 0.0
    counts = np.zeros((n_states, n_states), dtype=np.int64)
    dwell = [[] for name in names]
    numerators = np.zeros(n_states)
    for segmentation, samples in blocks:
        assert segmentation.cluster_names == names
        labels = np.asarray(segmentation.labels)
        assert labels.ndim == 1 and len(labels) == samples.shape[-1]
        params = segmentation.compute_parameters(norm_gfp=False)
        energy = float((samples.std(axis=0) ** 2).sum())
        denom += energy
        numerators += energy * np.asarray([params[f"{name}_gev"] for name in names])
        counts += compute_transition_matrix(labels, n_states, stat="count").astype(np.int64)
        for label, run in groupby(labels):
            size = len(list(run))
            if label >= 0:
                dwell[int(label)].append(size)
        states.append(labels)
    joined = np.concatenate(states)
    labeled = int(np.count_nonzero(joined >= 0))
    assert labeled and denom > 0
    row_total = counts.sum(axis=1, keepdims=True)
    observed = np.divide(counts, row_total, out=np.zeros_like(counts, dtype=float), where=row_total != 0)
    expected = compute_expected_transition_matrix(joined, n_states)
    per_state = []
    for i, name in enumerate(names):
        runs = dwell[i]
        size = sum(runs)
        assert size == np.count_nonzero(joined == i)
        per_state.append({"state": name, "GEV": float(numerators[i] / denom),
                          "labeled_samples": size, "coverage": size / labeled,
                          "mean_duration_ms": float(1000 * np.mean(runs) / sample_rate) if runs else 0.0,
                          "occurrences_per_labeled_second": len(runs) * sample_rate / labeled})
    return {"per_state": per_state, "total_GEV": float(numerators.sum() / denom),
            "labeled_seconds": float(labeled / sample_rate), "sample_rate_hz": float(sample_rate),
            "unlabeled_samples": len(joined) - labeled, "blocks": len(blocks),
            "transition_counts": counts.tolist(), "transition_observed": observed.tolist(),
            "transition_expected": expected.tolist(), "transition_excess": (observed - expected).tolist()}


def spectra_and_connectivity(raw_blocks, plan):
    """Calculate constant-length epochs within each block and retain all available sensor edges."""
    from mne_connectivity import spectral_connectivity_epochs
    from specparam import SpectralGroupModel

    chunks = []
    channels = raw_blocks[0].ch_names
    rate = raw_blocks[0].info["sfreq"]
    settings = plan["welch"]
    for raw in raw_blocks:
        assert raw.ch_names == channels and raw.info["sfreq"] == rate
        ep = mne.make_fixed_length_epochs(raw, duration=settings["segment_seconds"], overlap=0.0,
                                          preload=True, reject_by_annotation=True, verbose="ERROR")
        chunks.append(ep.get_data(copy=False))
    epochs = np.concatenate(chunks)
    nfft = int(round(rate * settings["segment_seconds"]))
    assert epochs.shape[-1] == nfft
    usable = len(epochs) * settings["segment_seconds"]
    if usable < plan["min_clean_seconds"]:
        return {"status": "insufficient_data", "usable_seconds": usable}, None
    freqs, values = welch(epochs, fs=rate, window=settings["window"], nperseg=nfft,
                         noverlap=int(round(nfft * settings["overlap_fraction"])), nfft=nfft, axis=-1)
    band = (freqs >= settings["min_hz"]) & (freqs <= settings["max_hz"])
    freq = freqs[band]
    psd = values[..., band].mean(axis=0)
    taper = get_window(settings["window"], nfft, fftbins=True)
    first_channel = epochs[:, 0]
    centered = first_channel - first_channel.mean(axis=-1, keepdims=True)
    check = np.abs(np.fft.rfft(centered * taper)) ** 2 / (rate * np.sum(taper**2))
    check[:, 1:-1 if nfft % 2 == 0 else None] *= 2
    np.testing.assert_allclose(psd[0], check.mean(axis=0)[band], rtol=1e-11, atol=1e-24)
    model = SpectralGroupModel(aperiodic_mode="fixed",
                               peak_width_limits=tuple(plan["aperiodic"]["peak_width_limits"]),
                               verbose=False)
    model.fit(freq, psd, freq_range=plan["aperiodic"]["fit_hz"], n_jobs=1)
    slope = np.asarray(model.get_params("aperiodic", "exponent"), dtype=float)
    assert slope.shape == (len(channels),) and np.isfinite(slope).all()
    limits = np.asarray(plan["bands_hz"])
    raw_band, relative = [], []
    total = np.trapezoid(psd, x=freq, axis=-1)
    assert np.all(total > 0)
    for low, high in limits:
        bins = (freq >= low) & (freq <= high)
        value = np.trapezoid(psd[:, bins], x=freq[bins], axis=-1)
        raw_band.append(value)
        relative.append(value / total)
    posterior = [channels.index(name) for name in plan["posterior_channels"]]
    support = (freq >= plan["iaf_hz"][0]) & (freq <= plan["iaf_hz"][1])
    iaf = freq[support][np.argmax(psd[posterior][:, support].mean(axis=0))]
    rows, cols = np.triu_indices(len(channels), 1)
    connected = spectral_connectivity_epochs(
        epochs, method="wpli2_debiased", indices=(rows, cols), sfreq=rate, mode="multitaper",
        fmin=tuple(limits[:, 0]), fmax=tuple(limits[:, 1]), faverage=True, n_jobs=1, verbose="ERROR",
    )
    unique = connected.get_data()
    assert unique.shape == (len(rows), len(limits)) and np.isfinite(unique).all()
    dense = np.zeros((len(channels), len(channels), len(limits)))
    dense[rows, cols] = dense[cols, rows] = unique
    return {"status": "computed", "usable_seconds": usable, "eligible_windows": len(epochs), "iaf_hz": float(iaf)}, {
        "channels": np.asarray(channels), "frequency_hz": freq, "psd_V2_per_Hz": psd,
        "absolute_band_V2": np.asarray(raw_band), "relative_band_fraction": np.asarray(relative),
        "aperiodic_exponent": slope, "connectivity": dense, "unique_edges": unique,
        "edge_row": rows, "edge_col": cols, "bands_hz": limits,
    }


def paired_wpli_fdr(eye_closed, eye_open, alpha):
    """Apply one paired two-sided FDR family over the unique sensor edges and bands."""
    closed, opened = np.asarray(eye_closed), np.asarray(eye_open)
    assert closed.shape == opened.shape and closed.ndim == 3 and len(closed) > 1
    effect = (closed - opened).mean(axis=0)
    difference = closed - opened
    parallel = stats.ttest_rel(closed, opened, axis=0)
    p = np.where(np.all(difference == 0, axis=0), 1.0, parallel.pvalue)
    assert np.isfinite(p).all()
    rejected, corrected = mne.stats.fdr_correction(p.ravel(), alpha=alpha)
    return {"mean_difference": effect, "p_value": p, "q_value": corrected.reshape(p.shape),
            "rejected": rejected.reshape(p.shape)}
