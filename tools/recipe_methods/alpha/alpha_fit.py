"""Refit the approved spatial-attention preprocessing and preserve source trial decisions."""

from collections import Counter
import csv

from autoreject import AutoReject
import mne
from mne_icalabel.iclabel import iclabel_label_components
import numpy as np
from pyprep import NoisyChannels

from ..delivery import write_json


SEED = 42
CODES = {"left": 101, "right": 102}
ARTIFACT_LABELS = {"muscle artifact", "eye blink", "heart beat", "line noise", "channel noise"}
ICLABEL = ("brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other")
LEFT_ROI = ("P3", "P7", "PO7", "O1")
RIGHT_ROI = ("P4", "P8", "PO8", "O2")
EPOCH_RANGE = (-.5, 1.5)
BASELINE = (-.5, -.2)
FREQUENCIES = np.arange(4., 31.)


def morlet_support(rate):
    wavelets = mne.time_frequency.morlet(rate, FREQUENCIES, n_cycles=FREQUENCIES / 2, zero_mean=True)
    support = max((len(wavelet) - 1) // 2 for wavelet in wavelets)
    padding = ((support + 3) // 4) * 4
    return support, padding

def load_raw(root, person):
    readings, events, source = [], [], []
    for run in person["runs"]:
        raw = mne.io.read_raw_brainvision(root / run["signal"], preload=False, verbose="ERROR")
        assert raw.n_times == run["length_samples"] and raw.info["sfreq"] == run["sampling_hz"]
        assert raw.ch_names == run["channels"], run["signal"]
        rows = [entry for entry in run["native_events"] if entry["input_eligible"]]
        events.append(np.asarray([(entry["native_sample_0based"] + raw.first_samp, 0, entry["code"])
                                  for entry in rows], dtype=np.int64))
        source.extend({"run": run["signal"], **entry} for entry in run["native_events"])
        readings.append(raw)
    raw, merged = mne.concatenate_raws(readings, preload=True, events_list=events, verbose="ERROR")
    raw.set_montage("standard_1020", match_case=False, on_missing="raise", verbose="ERROR")
    assert len(merged) == sum(entry["input_eligible"] for entry in source)
    return raw, merged, source


def filter_and_fit(raw, directory, report):
    # Retain the recipe's analysis band and use a separately documented
    # ICLabel-compatible fitting copy with the same interpolated channels and reference.
    signal = raw.copy().filter(.1, 40., method="fir", phase="zero", n_jobs=1, verbose="ERROR")
    signal.notch_filter(50., n_jobs=1, verbose="ERROR")
    report("analysis_band_filtered")
    channels = NoisyChannels(signal, random_state=SEED)
    channels.find_bad_by_deviation(deviation_threshold=4.)
    channels.find_bad_by_ransac(channel_wise=False)
    detected = sorted(set(channels.bad_by_ransac) | set(channels.bad_by_flat) | set(channels.bad_by_nan))
    deviation_only = sorted(set(channels.bad_by_deviation) - set(detected))
    del channels
    channel_evidence = {"interpolated": detected, "additional_deviation_flags_for_review": deviation_only}
    print("RANSAC results", channel_evidence, flush=True)
    report("ransac_complete")
    fit = raw.filter(1., 100., method="fir", phase="zero", n_jobs=1, verbose="ERROR")
    fit.notch_filter(50., n_jobs=1, verbose="ERROR")
    for current in (fit, signal):
        current.info["bads"] = detected.copy()
        if detected:
            current.interpolate_bads(reset_bads=True, verbose="ERROR")
        current.set_eeg_reference("average", projection=False, verbose="ERROR")
    rank = int(mne.compute_rank(fit, proj=False, verbose="ERROR")["eeg"])
    ica = mne.preprocessing.ICA(n_components=.99, method="infomax", fit_params={"extended": True},
                                random_state=SEED, max_iter="auto")
    report("ica_fit_start")
    ica.fit(fit, verbose="ERROR")
    report("ica_fit_done")
    probabilities = iclabel_label_components(fit, ica, inplace=True, backend="onnx")
    assert probabilities.shape == (ica.n_components_, len(ICLABEL)) and ica.n_components_ <= rank
    labels = [ICLABEL[i] for i in probabilities.argmax(axis=1)]
    ica.exclude = [i for i, label in enumerate(labels) if label in ARTIFACT_LABELS]
    evidence = {"analysis_bandpass_hz": [.1, 40.], "ica_bandpass_hz": [1., 100.],
                "notch_hz": 50, "scalp_average_reference": True, "sampling_hz": signal.info["sfreq"],
                "fitting_rank": rank, "fitted_components": int(ica.n_components_), "variance": .99,
                "iclabel_labels": labels, "iclabel_probabilities": probabilities.tolist(),
                "ica_exclude": [int(i) for i in ica.exclude], "seed": SEED, **channel_evidence}
    write_json(directory / "CLEANING.json", evidence)
    ica.save(directory / "alpha-reference-ica.fif", verbose="ERROR")
    ica.apply(signal, verbose="ERROR")
    report("ica_applied")
    return signal, evidence


def retain_trials(signal, events, sources, output):
    epochs = mne.Epochs(signal, events, event_id=CODES, tmin=EPOCH_RANGE[0], tmax=EPOCH_RANGE[1],
                        baseline=BASELINE, preload=True, reject_by_annotation=True, verbose="ERROR")
    autoreject = AutoReject(random_state=SEED, n_jobs=1, verbose=False)
    clean, log = autoreject.fit_transform(epochs, return_log=True)
    np.testing.assert_array_equal(epochs.selection[~log.bad_epochs], clean.selection)

    rate = signal.info["sfreq"]
    _, padding = morlet_support(rate)
    left, right = EPOCH_RANGE
    padded = mne.Epochs(signal, events, event_id=CODES, tmin=left - padding / rate,
                        tmax=right + padding / rate, baseline=None, preload=False,
                        reject_by_annotation=True, verbose="ERROR").drop_bad(verbose="ERROR")
    supported = np.isin(epochs.selection, padded.selection)
    unsupported = ~supported[~log.bad_epochs]
    valid_rows = [i for i, row in enumerate(sources) if row["input_eligible"]]
    original_rows = {valid_rows[int(k)] for k in epochs.selection}
    retained_rows = {valid_rows[int(k)] for k in clean.selection[~unsupported]}
    unsupported_rows = {valid_rows[int(k)] for k in clean.selection[unsupported]}
    retained_sides = Counter(sources[index]["cue"] for index in retained_rows)
    counts = {condition: retained_sides[condition] for condition in CODES}
    fields = ("run", "source_event_row", "native_sample_0based", "cue", "speaker_arrangement",
              "anticipation_ms", "retained", "reason")
    with (output / "trial-audit.tsv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for i, row in enumerate(sources):
            keep = i in retained_rows
            reason = ("retained" if keep else "insufficient_morlet_support" if i in unsupported_rows else
                      "autoreject" if i in original_rows else "annotation_or_boundary" if row["input_eligible"]
                      else "cue_interval_below_1000_ms")
            writer.writerow({**{key: row[key] for key in fields[:-2]}, "retained": keep, "reason": reason})
    np.savez_compressed(output / "autoreject.npz", labels=log.labels, bad_epochs=log.bad_epochs,
                        full_morlet_support=supported,
                        epoch_event_indices=epochs.selection, channels=log.ch_names)
    clean.drop(np.flatnonzero(unsupported), reason="insufficient_morlet_support", verbose="ERROR")
    return clean, counts
