"""Prepare matched-channel, continuous awake and sedated BrainVision EEG."""

import json
from pathlib import Path
from shutil import copyfile

from autoreject import Ransac
import mne
from mne_icalabel.iclabel import iclabel_label_components
import numpy as np

CHANNEL_EXCLUSIONS = ("EMG", "EOG", "VEOG", "HEOG", "ECG", "EKG", "GSR")
SAMPLE_RATE = 250.0
SEED = 42
ICLABEL_CLASSES = ("brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other")
DROP_LABELS = {"muscle artifact", "eye blink", "heart beat"}


def load_state(path):
    raw = mne.io.read_raw_brainvision(path, preload=False, verbose="ERROR")
    dropped = [n for n in raw.ch_names if n.upper().startswith(CHANNEL_EXCLUSIONS)]
    raw.drop_channels(dropped)
    raw.pick("eeg")
    raw.set_montage("standard_1020", match_case=False, on_missing="raise", verbose="ERROR")
    raw.load_data(verbose="ERROR")
    raw.resample(SAMPLE_RATE, n_jobs=1, verbose="ERROR")
    return raw, dropped


def apply_channel_decisions(raw, bad_channels):
    raw.info["bads"] = bad_channels
    if bad_channels:
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")


def reapply_approved_cleaning(path, decisions, destination):
    """Recompute the cleaned signal from raw EEG and explicitly supplied decisions."""
    receipt_path = decisions / "CLEANING.json"
    ica_path = decisions / "cleaning-ica.fif"
    report = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    raw, removed = load_state(path)
    if (Path(report["source"]).name != path.name
            or removed != report["removed_auxiliary_channels"]
            or raw.ch_names != report["scalp_eeg_channels"]
            or raw.n_times != report["samples"]
            or raw.info["sfreq"] != report["sfreq_hz"]):
        raise ValueError(f"Approved cleaning does not match the state recording {path.name}")
    if (report["filter_hz"], report["notch_hz"], report["reference"]) != ([0.5, 45.0], 50.0, "average"):
        raise ValueError("Approved cleaning must use the documented propofol filter and reference")
    fit = mne.preprocessing.read_ica(ica_path, verbose="ERROR")
    if (fit.ch_names != raw.ch_names or fit.n_components_ != report["fitted_components"]
            or fit.exclude != report["iclabel"]["excluded"]):
        raise ValueError(f"ICA coefficients disagree with the approved record for {path.name}")
    raw.notch_filter(report["notch_hz"], n_jobs=1, verbose="ERROR")
    raw.filter(*report["filter_hz"], method="fir", phase="zero", n_jobs=1, verbose="ERROR")
    apply_channel_decisions(raw, report["interpolated_channels"])
    fit.apply(raw, exclude=fit.exclude, verbose="ERROR")
    assert np.isfinite(raw.get_data()).all()
    assert raw.n_times / raw.info["sfreq"] >= 60
    destination.mkdir()
    raw.save(destination / "cleaned_raw.fif", verbose="ERROR")
    copyfile(ica_path, destination / ica_path.name)
    report.update(source=str(path), decision_mode="approved_reuse")
    with (destination / receipt_path.name).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def prepare_state(path, destination):
    raw, excluded = load_state(path)
    processed = raw.copy().notch_filter(50.0, n_jobs=1, verbose="ERROR")
    processed.filter(0.5, 45.0, method="fir", phase="zero", n_jobs=1, verbose="ERROR")
    qc_input = mne.make_fixed_length_epochs(processed, duration=2.0, preload=True, verbose="ERROR")
    detector = Ransac(random_state=SEED, n_jobs=1, verbose=False).fit(qc_input)
    bads = list(detector.bad_chs_)
    if len(bads) > len(processed.ch_names) // 2:
        raise ValueError("More than half the channels were flagged by RANSAC")
    fit_data = raw.notch_filter(50.0, n_jobs=1, verbose="ERROR")
    fit_data.filter(1.0, 100.0, method="fir", phase="zero", n_jobs=1, verbose="ERROR")
    for clean in (processed, fit_data):
        apply_channel_decisions(clean, bads)

    rank = int(mne.compute_rank(fit_data, rank=None, verbose="ERROR")["eeg"])
    ica = mne.preprocessing.ICA(n_components=0.99, method="infomax", random_state=SEED,
                                fit_params={"extended": True}, max_iter="auto")
    ica.fit(fit_data, verbose="ERROR")
    assert ica.n_components_ <= rank
    probabilities = iclabel_label_components(fit_data, ica, inplace=True, backend="onnx")
    assert probabilities.shape == (ica.n_components_, len(ICLABEL_CLASSES))
    assert np.isfinite(probabilities).all()
    labels = [ICLABEL_CLASSES[i] for i in probabilities.argmax(axis=1)]
    ica.exclude = [i for i, label in enumerate(labels) if label in DROP_LABELS]
    ica.apply(processed, exclude=ica.exclude, verbose="ERROR")
    assert np.isfinite(processed.get_data()).all()
    assert processed.n_times / processed.info["sfreq"] >= 60
    destination.mkdir()
    processed.save(destination / "cleaned_raw.fif", verbose="ERROR")
    ica.save(destination / "cleaning-ica.fif", verbose="ERROR")
    report = {"source": str(path), "scalp_eeg_channels": processed.ch_names, "removed_auxiliary_channels": excluded,
              "samples": int(processed.n_times), "sfreq_hz": SAMPLE_RATE,
              "filter_hz": [0.5, 45.0], "notch_hz": 50.0, "reference": "average",
              "bad_detector": "autoreject.Ransac; 2 s windows; defaults with seed 42",
              "interpolated_channels": bads, "effective_fit_rank": rank, "fit_filter_hz": [1.0, 100.0],
              "ica": "extended infomax, 99 percent of variance, seed 42",
              "fitted_components": int(ica.n_components_), "iterations": int(ica.n_iter_),
              "iclabel": {"backend": "onnx", "class_order": list(ICLABEL_CLASSES), "labels": labels,
                          "probabilities": probabilities.tolist(), "excluded": ica.exclude,
                          "rejection_policy": "Reject components with a top label of eye blink, muscle artifact or heart beat."}}
    with (destination / "CLEANING.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report
