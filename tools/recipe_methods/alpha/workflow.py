"""Refit spatial attention from native EEG and compute fully supported cue power."""

import gc
from pathlib import Path
from time import monotonic

from ..allocated_onnx import use_one_onnx_thread
from .alpha_fit import filter_and_fit, load_raw, retain_trials
from .alpha_support import expanded_epochs, supported_power
from ..delivery import write_json


def analyze(task, person, work, runs):
    subject = person["subject"]
    raw_root = Path(task["source_root"])
    native = {"subject": subject, "runs": runs}
    target = work / "participants" / subject
    target.mkdir(parents=True)
    started = monotonic()
    stage_times = {}

    def report(stage):
        stage_times[stage] = round(monotonic() - started, 3)
        print(subject, stage, stage_times[stage], flush=True)

    raw, events, source_rows = load_raw(raw_root, native)
    report("raw_loaded")
    with use_one_onnx_thread():
        cleaned, settings = filter_and_fit(raw, target, report)
    del raw
    epochs, counts = retain_trials(cleaned, events, source_rows, target)
    grid = epochs.times[::4].copy()
    del epochs, cleaned, events, source_rows
    gc.collect()
    report("autoreject_complete")
    eligible = min(counts.values()) >= task["minimum_retained_per_side"]
    result = {"case": task["case"], "subject": subject, "eligible": eligible,
              "retained_counts": counts, "native_runs": len(runs), "cleaning": settings,
              "ica_refitted": True, "autoreject_refitted": True, "trial_decisions_preserved": True,
              "stage_seconds": stage_times}
    if eligible:
        padded, rate, half, pad = expanded_epochs(native, raw_root, result, target, report)
        metric = supported_power(padded, target, grid, rate, half, pad)
        result.update(sampled_half_support_samples=int(half), raw_padding_samples_each_side=int(pad),
                      alpha_lateralization_log10_ratio=metric)
    write_json(target / "SUBJECT_REFERENCE.json", result)
