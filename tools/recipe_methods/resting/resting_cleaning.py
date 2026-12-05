"""Apply declared resting-state cleaning settings independently of group inference."""

from importlib.metadata import version

from autoreject import Ransac
import mne
from mne_icalabel.iclabel import iclabel_label_components
import numpy as np
import onnxruntime


ICLABEL_CLASSES = ("brain", "muscle artifact", "eye blink", "heart beat",
                   "line noise", "channel noise", "other")


def filter_blocks(blocks, plan):
    result = []
    for raw in blocks:
        if plan["resample_hz"] is not None and raw.info["sfreq"] != plan["resample_hz"]:
            raw.resample(plan["resample_hz"], n_jobs=1, verbose="ERROR")
        assert raw.info["sfreq"] >= plan["minimum_rate_hz"]
        if plan["notch_hz"] is not None:
            raw.notch_filter(plan["notch_hz"], n_jobs=1, verbose="ERROR")
        result.append(raw)
    return result


def bandpass(raw, limits):
    return raw.filter(*limits, n_jobs=1, method="fir", phase="zero", verbose="ERROR")


def join_blocks(blocks):
    return mne.concatenate_raws([block.copy() for block in blocks], preload=True, verbose="ERROR")


def interpolate_and_reference(raw, names):
    raw.info["bads"] = list(names)
    if names:
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    return raw


def clean_blocks(blocks, plan):
    """Use only approved filters, fit inputs and component rules passed in the case plan."""
    assert len({tuple(r.ch_names) for r in blocks}) == 1
    source = filter_blocks(blocks, plan)
    analysis = [bandpass(raw.copy(), plan["analysis_hz"]) for raw in source]
    policy = plan["bad_channel_detection"]
    if policy["method"] == "ransac":
        epochs = mne.make_fixed_length_epochs(join_blocks(analysis), duration=policy["window_s"],
                                              preload=True, reject_by_annotation=True, verbose="ERROR")
        estimator = Ransac(random_state=plan["seed"], n_jobs=1, verbose=False).fit(epochs)
        bads = list(estimator.bad_chs_)
    elif policy["method"] == "provided":
        bads = list(policy["channels"])
    else:
        raise ValueError(f"Unsupported approved bad-channel method {policy['method']}")
    if len(bads) > len(analysis[0].ch_names) // 2:
        raise ValueError("More than half of the declared scalp electrodes were flagged")
    for raw in analysis:
        interpolate_and_reference(raw, bads)
    evidence = {
        "analysis_hz": plan["analysis_hz"], "bad_channels_interpolated": bads,
        "filtering_each_native_block": True, "notch_hz": plan["notch_hz"],
        "rate_hz": analysis[0].info["sfreq"], "MNE_version": version("mne"),
        "reference": "average", "ICA": None,
    }

    settings = plan["ica"]
    if settings is None:
        return analysis, evidence
    pieces = [interpolate_and_reference(bandpass(raw, settings["fit_hz"]), bads) for raw in source]
    joined = join_blocks(pieces)
    model = mne.preprocessing.ICA(n_components=settings["n_components"], method="infomax",
                                 random_state=plan["seed"], fit_params={"extended": True},
                                 max_iter=settings["max_iter"])
    model.fit(joined, reject_by_annotation=True, verbose="ERROR")
    allocate = onnxruntime.InferenceSession

    def one_cpu_session(path):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return allocate(path, sess_options=options)

    try:
        onnxruntime.InferenceSession = one_cpu_session
        probabilities = iclabel_label_components(joined, model, backend="onnx", inplace=True)
    finally:
        onnxruntime.InferenceSession = allocate
    labels = [ICLABEL_CLASSES[i] for i in probabilities.argmax(axis=1)]
    excluded = [i for i, label in enumerate(labels)
                if label in settings["auto_exclude_labels"]
                and probabilities[i].max() >= settings["minimum_probability"]]
    for raw in analysis:
        model.apply(raw, exclude=excluded, verbose="ERROR")
    evidence["ICA"] = {
        "fitted_components": int(model.n_components_), "iterations": int(model.n_iter_),
        "fit_hz": settings["fit_hz"], "labels": labels,
        "probabilities": probabilities.tolist(), "excluded": excluded,
        "method": "extended infomax", "iclabel_version": version("mne-icalabel"),
    }
    return analysis, evidence
