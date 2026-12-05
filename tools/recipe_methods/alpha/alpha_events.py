"""Reconcile source trial rows, native triggers and author-supplied trial metadata."""

import csv
import re

import mne
import numpy as np
from scipy.io import loadmat


CUE_CODES = {101: "left", 102: "right"}
POSTERIOR = {"P3", "P4", "P7", "P8", "O1", "O2", "PO3", "PO4", "PO7", "PO8", "POz"}
CUE_DESCRIPTION = re.compile(r"(?:Stimulus/)?S\s*(101|102)")


def match_run(root, run):
    signal = root / run["signal"]
    table, = (root / name for name in run["companion_files"] if name.endswith("_events.tsv"))
    trial_file, = (root / name for name in run["companion_files"] if name.endswith("_trialinfo.mat"))
    with table.open(encoding="utf-8-sig", newline="") as src:
        markers = [(number, record) for number, record in enumerate(csv.DictReader(src, delimiter="\t"), 1)
                   if record["type"] == "Stimulus" and record["value"] in ("S101", "S102")]
    author_trials = loadmat(trial_file, variable_names=["trialinfo"])["trialinfo"]
    assert author_trials.shape == (96, 8) and len(markers) == 96, (signal, author_trials.shape, len(markers))
    assert np.all(np.isfinite(author_trials[:, :7])), trial_file
    np.testing.assert_array_equal(author_trials[:, 0], [int(row["value"][-1]) for _, row in markers])
    with mne.io.read_raw_brainvision(signal, preload=False, verbose="ERROR") as raw:
        rate = float(raw.info["sfreq"])
        eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude=[])]
        assert rate == 1000 and len(eeg) == 63 and POSTERIOR <= set(eeg), (signal, rate, eeg)
        samples = raw.time_as_index(raw.annotations.onset - raw.first_time, use_rounding=True)
        native_cues = [(int(sample), int(code[1]))
                       for sample, description in zip(samples, raw.annotations.description, strict=True)
                       if (code := CUE_DESCRIPTION.fullmatch(description))]
        listed_cues = [(int(row["sample"]) - 1, int(row["value"][1:])) for _, row in markers]
        np.testing.assert_array_equal(native_cues, listed_cues, err_msg=str(signal))
        np.testing.assert_array_equal([round(float(row["onset"]) * rate) for _, row in markers],
                                      [sample for sample, _ in native_cues], err_msg=str(table))
        assert max(position for position, _ in native_cues) < raw.n_times, signal
        events = []
        for (number, _), (sample, code), author in zip(markers, native_cues, author_trials, strict=True):
            arrangement = int(author[1])
            anticipation = float(author[6])
            assert arrangement in {1, 2}, (trial_file, arrangement)
            events.append({"source_event_row": number, "native_sample_0based": sample, "code": code,
                           "cue": CUE_CODES[code], "speaker_arrangement": arrangement,
                           "anticipation_ms": anticipation, "input_eligible": anticipation >= 1000})
        return {"signal": run["signal"], "sampling_hz": rate, "channels": eeg,
                "length_samples": int(raw.n_times), "native_events": events}
