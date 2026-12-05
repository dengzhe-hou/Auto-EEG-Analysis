"""Analyze an approved PURSUE MMN cohort and retain the source trial audit."""

from collections import Counter
import csv

from .mmn_participant import CODES, ROI
from ..delivery import read_json


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def source_record(root, person):
    recording = person["recording"]
    channels = [row["name"] for row in read_rows(root / person["channels"])
                if not row["name"].upper().startswith(("EOG", "HEOG", "VEOG", "EMG", "ECG"))]
    markers = Counter(row["value"] for row in read_rows(root / person["event"]))
    details = read_json(root / person["sidecar"])
    assert len(channels) == details["EEGChannelCount"] and set(ROI) <= set(channels)
    return {"subject": person["subject"], "signal": recording, "stem": recording.removesuffix("_eeg.set"),
            "sampling_hz": float(details["SamplingFrequency"]), "scalp_channels": channels,
            "source_counts": {label: markers[str(code)] for label, code in CODES.items()}}
