"""Cue-locked within-participant wearable EEG artifact assessment (NEMAR nm001677)."""
import csv
import hashlib
from functools import partial
from pathlib import Path

import numpy as np
from scipy import signal, stats

from recipe_methods.delivery import check_subjects, existing_file, write_json

DEVICES = {"BLP": ("Electrode", 512), "DSI": ("Fp1", 300), "MW2": ("Electrode", 512)}
TASKS = ("EB", "BT")
DESIGN = {
    "dataset": "nm001677/v1.0.0",
    "devices": list(DEVICES),
    "tasks": list(TASKS),
    "window_s": 2.0,
    "rest_offset_s": 1.0,
    "rest_spacing_s": 3.0,
    "cue_count": 20,
    "blink_filter_hz": [0.5, 8.0],
    "blink_filter_butter_order": 4,
    "jaw_band_hz": [20.0, 45.0],
    "bootstrap_replicates": 10000,
    "seed": 20261230,
}
CODES = {"experiment_start": 1, "task_start": 2, "task_performing_beep": 3,
         "task_end": 4, "experiment_end": 5}


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def window_starts(rows, fs, n):
    """Use deposited zero-based sample indices, validating against onsets."""
    groups = {name: [] for name in CODES}
    for row in rows:
        kind = row["trial_type"]
        sample = int(row["sample"])
        onset = float(row["onset"])
        if (kind not in groups or int(row["source_event_code"]) != CODES[kind]
                or not np.isfinite(onset) or abs(onset * fs - sample) > 1e-3
                or not 0 <= sample <= n or float(row["duration"]) != 0):
            raise ValueError("Invalid source event identity, duration or sample timing")
        groups[kind].append(sample)
    expected = DESIGN["cue_count"]
    for name, values in groups.items():
        if len(values) != (expected if name == "task_performing_beep" else 1):
            raise ValueError(f"Unexpected event count: {name}")
    begin, ready, end, finish = (groups[k][0] for k in
                                ("experiment_start", "task_start", "task_end", "experiment_end"))
    cue = np.asarray(groups["task_performing_beep"], dtype=int)
    length = int(DESIGN["window_s"] * fs)
    rest = begin + int(DESIGN["rest_offset_s"] * fs) + np.arange(expected) * int(DESIGN["rest_spacing_s"] * fs)
    if (not begin < ready < end <= finish <= n or
            rest[-1] + length > ready or cue[0] < ready or cue[-1] + length > end
            or np.any(np.diff(cue) < length)):
        raise ValueError("Incomplete, overlapping or out-of-phase analysis windows")
    return rest, cue, length


def read_record(root, subject, task, device):
    import mne

    if not subject.startswith("sub-") or not subject[4:].isdigit():
        raise ValueError("Expected a numeric BIDS subject identifier")
    channel, rate = DEVICES[device]
    prefix = f"{subject}_task-{task}_acq-{device}"
    folder = Path(root) / subject / "eeg"
    edf, channels, events = [existing_file(folder, prefix + suffix) for suffix in
                            ("_eeg.edf", "_channels.tsv", "_events.tsv")]
    rows = table(channels)
    selected = [r for r in rows if r["name"] == channel]
    if len(selected) != 1:
        raise ValueError("Missing or ambiguous left-frontal channel")
    row = selected[0]
    if (row["type"] != "EEG" or row["status"] != "good" or row["units"] not in {"uV", "µV", "μV"}
            or float(row["sampling_frequency"]) != rate):
        raise ValueError("Expected a good EEG channel with verified microvolt units and native rate")
    # Some source EDFs have blank physical dimensions. MNE's units keyword fills
    # missing dimensions, but refuses to override incompatible header units.
    raw = mne.io.read_raw_edf(edf, units={channel: "uV"}, preload=False, verbose="ERROR")
    try:
        if raw.info["sfreq"] != rate or raw.ch_names.count(channel) != 1:
            raise ValueError("EDF header disagrees with the selected channel or rate")
        data_uv = raw.get_data(picks=[channel])[0] * 1e6  # MNE returns V
        rest, cue, length = window_starts(table(events), rate, raw.n_times)
    finally:
        raw.close()
    if not np.isfinite(data_uv).all():
        raise ValueError("Non-finite EEG values")
    files = {p.relative_to(root).as_posix(): sha256(p) for p in (edf, channels, events)}
    return data_uv, rate, rest, cue, length, files


def measure(data_uv, fs, starts, length, task):
    """Return one task-specific positive metric per native-rate window."""
    data_uv = np.asarray(data_uv, dtype=float)
    if data_uv.ndim != 1 or not np.isfinite(data_uv).all() or fs <= 90:
        raise ValueError("Expected a finite left-frontal trace above the Nyquist limit")
    starts = np.asarray(starts, dtype=int)
    if length != int(DESIGN["window_s"] * fs) or np.any(starts < 0) or np.any(starts + length > len(data_uv)):
        raise ValueError("Unexpected window bounds")
    if task == "EB":
        sos = signal.butter(DESIGN["blink_filter_butter_order"], DESIGN["blink_filter_hz"],
                            btype="bandpass", fs=fs, output="sos")
        filtered = signal.sosfiltfilt(sos, data_uv)
        windows = filtered[starts[:, None] + np.arange(length)]
        features = np.quantile(windows, .95, axis=1) - np.quantile(windows, .05, axis=1)
    elif task == "BT":
        windows = data_uv[starts[:, None] + np.arange(length)]
        freq, psd = signal.periodogram(windows, fs=fs, window="hann", detrend="constant",
                                       scaling="density", axis=-1)
        lo, hi = DESIGN["jaw_band_hz"]
        features = psd[:, (freq >= lo) & (freq < hi)].sum(axis=1) * (freq[1] - freq[0])
    else:
        raise ValueError(f"Unknown task: {task}")
    if not np.isfinite(features).all() or np.any(features <= 0):
        raise ValueError("Zero or invalid window metric; do not fabricate a log-ratio")
    return features


def contrasts(rest, cue):
    """One observation per participant, device and task, never one per window."""
    rest, cue = np.asarray(rest), np.asarray(cue)
    return np.log2(np.median(cue, axis=-1) / np.median(rest, axis=-1))


def bootstrap(values, rng):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Inference requires at least two finite paired participants")
    draws = rng.integers(0, len(values), (DESIGN["bootstrap_replicates"], len(values)))
    low, high = np.quantile(np.median(values[draws], axis=1), [.025, .975])
    nonzero = values[values != 0]
    p = stats.binomtest(int(np.sum(nonzero > 0)), len(nonzero)).pvalue if len(nonzero) else 1.
    return {"n": len(values), "median_log2_ratio": float(np.median(values)),
            "bootstrap_95_ci": [float(low), float(high)], "positive": int(np.sum(values > 0)),
            "negative": int(np.sum(values < 0)), "sign_test_p": float(p)}


def holm(records):
    """Holm-adjust a predeclared family, keeping original order."""
    prior = 0.
    for k, i in enumerate(sorted(range(len(records)), key=lambda i: records[i]["sign_test_p"])):
        prior = max(prior, min(1., (len(records) - k) * records[i]["sign_test_p"]))
        records[i]["holm_p"] = prior


def summarize(rest, cue):
    value = contrasts(rest, cue)
    rng = np.random.default_rng(DESIGN["seed"])
    records, paired = [], []
    for ti, task in enumerate(TASKS):
        for di, device in enumerate(DEVICES):
            row = bootstrap(value[:, ti, di], rng)
            row.update(task=task, device=device,
                       unit="uV" if task == "EB" else "uV^2",
                       median_rest=float(np.median(np.median(rest[:, ti, di], axis=-1))),
                       median_cue=float(np.median(np.median(cue[:, ti, di], axis=-1))))
            records.append(row)
        for device in ("BLP", "MW2"):
            di, ref = list(DEVICES).index(device), list(DEVICES).index("DSI")
            row = bootstrap(value[:, ti, di] - value[:, ti, ref], rng)
            row.update(task=task, device=device, reference="DSI")
            paired.append(row)
    holm(records)
    holm(paired)
    return {"status": "computed", "n_participants": len(value), "within_device": records,
            "paired_device_differences": paired,
            "rest_control_median_log2_ratio": np.median(contrasts(rest[..., ::2], rest[..., 1::2]),
                                                        axis=0).tolist()}


def draw(evidence):
    import matplotlib.pyplot as plt

    with np.load(evidence, allow_pickle=False) as d:
        x = contrasts(d["rest"], d["cue"])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained", sharey=False)
    for ti, ax in enumerate(axes):
        for row in x[:, ti]:
            ax.plot(range(len(DEVICES)), row, color="#aebbc6", alpha=.55, linewidth=.6, marker=".", markersize=2)
        ax.plot(range(len(DEVICES)), np.median(x[:, ti], axis=0), color="#1b5b81", marker="o", linewidth=1.5)
        ax.axhline(0, color="#62666a", linestyle="--", linewidth=.7)
        ax.set(xticks=range(len(DEVICES)), xticklabels=list(DEVICES),
               title=("Eye-blink amplitude" if ti == 0 else "Jaw-clench band power"),
               ylabel=r"log$_2$(cue / pre-rest)")
    return fig


def run(plan, root, work):
    if plan["analysis"] != DESIGN:
        raise ValueError("Approve the fixed versioned wearable-artifact analysis settings")
    people = check_subjects(plan["people"])
    if len(people) < 2:
        raise ValueError("At least two participants are required")
    shape = (len(people), len(TASKS), len(DEVICES), DESIGN["cue_count"])
    rest, cue = np.empty(shape), np.empty(shape)
    inputs = {}
    for pi, subject in enumerate(people):
        for ti, task in enumerate(TASKS):
            for di, device in enumerate(DEVICES):
                trace, fs, rs, cs, length, files = read_record(root, subject, task, device)
                features = measure(trace, fs, np.r_[rs, cs], length, task)
                rest[pi, ti, di], cue[pi, ti, di] = np.split(features, 2)
                inputs.update(files)
    evidence = work / "artifact-evidence.npz"
    np.savez(evidence, participants=people, tasks=TASKS, devices=list(DEVICES), rest=rest, cue=cue)
    result = work / "artifact-result.json"
    summary = summarize(rest, cue)
    summary["recordings"] = len(people) * len(TASKS) * len(DEVICES)
    summary["windows"] = int(rest.size + cue.size)
    write_json(result, summary)
    write_json(work / "artifact-input-sha256.json", inputs)
    return result, evidence, partial(draw, evidence)
