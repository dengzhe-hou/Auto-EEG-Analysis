"""Unit tests and optional real-data numerical regression for the wearable recipe."""
import csv
import json

import os
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from recipe_methods.wearable_artifacts import workflow as w


def rows(fs=300):
    return [dict(trial_type=kind, source_event_code=w.CODES[kind],
                 duration=0, sample=round(s * fs), onset=s)
            for kind, s in [("experiment_start", 1), ("task_start", 61)]
            + [("task_performing_beep", s) for s in range(64, 122, 3)]
            + [("task_end", 124), ("experiment_end", 184)]]


@pytest.mark.parametrize("fs", [300, 512])
def test_native_windows(fs):
    rest, cue, length = w.window_starts(rows(fs), fs, 184 * fs)
    np.testing.assert_array_equal(rest, np.arange(2, 60, 3) * fs)
    np.testing.assert_array_equal(cue, np.arange(64, 122, 3) * fs)
    assert length == 2 * fs


@pytest.mark.parametrize("mutation", ["sample", "code", "missing", "duplicate", "outside", "duration"])
def test_event_corruption_fails(mutation):
    events = rows()
    if mutation == "sample":
        events[3]["sample"] += 1
    elif mutation == "code":
        events[3]["source_event_code"] = 2
    elif mutation == "missing":
        events.pop(3)
    elif mutation == "duplicate":
        events[3].update(events[2])
    elif mutation == "outside":
        events[-1]["onset"] = 185
        events[-1]["sample"] = 185 * 300
    else:
        events[3]["duration"] = 1
    with pytest.raises(ValueError):
        w.window_starts(events, 300, 184 * 300)


@pytest.mark.parametrize("fs", [300, 512])
def test_scale_and_bandpower(fs):
    t = np.arange(12 * fs) / fs
    # The amplitude ratio must be two; power ratio four for a gain of two.
    blink = 12 * np.sin(2 * np.pi * 4 * t)
    starts = np.array([3, 6, 9]) * fs
    before = w.measure(blink, fs, starts, 2 * fs, "EB")
    np.testing.assert_allclose(w.measure(2 * blink, fs, starts, 2 * fs, "EB"), 2 * before, rtol=1e-10)
    jaw = 10 * np.sin(2 * np.pi * 30 * t) + 150 * np.sin(2 * np.pi * 8 * t)
    power = w.measure(jaw, fs, starts, 2 * fs, "BT")
    np.testing.assert_allclose(power, 50, atol=1e-8)
    np.testing.assert_allclose(w.measure(2 * jaw, fs, starts, 2 * fs, "BT"), 4 * power, atol=1e-8)


def test_invalid_signal_fails():
    with pytest.raises(ValueError):
        w.measure(np.zeros(3000), 300, [0], 600, "BT")
    with pytest.raises(ValueError):
        w.measure(np.ones(3000), 300, [2900], 600, "EB")


def test_participant_level_sign_and_paired_bootstrap():
    baseline = np.ones((5, 2, 3, 20))
    task = baseline * np.array([2, 4, 8])[None, None, :, None]
    result = w.summarize(baseline, task)
    assert [r["median_log2_ratio"] for r in result["within_device"][:3]] == [1, 2, 3]
    assert all(r["n"] == 5 and r["sign_test_p"] == .0625 for r in result["within_device"])
    assert [r["median_log2_ratio"] for r in result["paired_device_differences"][:2]] == [-1, 1]
    assert result["rest_control_median_log2_ratio"] == [[0, 0, 0], [0, 0, 0]]


def independent_edf_first_samples(path, channel):
    """Read EDF physical calibration independently of MNE, without reading patient metadata."""
    with Path(path).open("rb") as f:
        fixed = f.read(256)
        n = int(fixed[252:256])
        h = f.read(256 * n)
        def field(start, width):
            return [h[start*n+i*width:start*n+(i+1)*width].decode("ascii").strip() for i in range(n)]
        i = field(0, 16).index(channel)
        dimension = field(96, 8)[i]
        pmin, pmax = float(field(104, 8)[i]), float(field(112, 8)[i])
        dmin, dmax = int(field(120, 8)[i]), int(field(128, 8)[i])
        counts = list(map(int, field(216, 8)))
        f.seek(int(fixed[184:192]) + 2 * sum(counts[:i]))
        digital = np.asarray(struct.unpack("<20h", f.read(40)), dtype=float)
        return dimension, pmin + (digital - dmin) * (pmax - pmin) / (dmax - dmin)


@pytest.mark.skipif(not os.getenv("AEA_WEARABLE_DATA"), reason="Set AEA_WEARABLE_DATA to the downloaded pinned public dataset")
def test_real_data_numerical_regression(tmp_path):
    root = Path(os.environ["AEA_WEARABLE_DATA"]).resolve()
    plan = json.loads((ROOT / "recipes/wearable-artifacts/plan.example.json").read_text())
    result, evidence, _ = w.run(plan, root, tmp_path)
    got = json.loads(result.read_text())
    expected = json.loads((ROOT / "recipes/wearable-artifacts/validation/reference-result.json").read_text())
    assert got["n_participants"] == 30 and got["recordings"] == 180 and got["windows"] == 7200
    for key in ("within_device", "paired_device_differences"):
        for a, b in zip(got[key], expected[key], strict=True):
            assert (a["task"], a["device"], a["n"], a["positive"], a["negative"]) == (b["task"], b["device"], b["n"], b["positive"], b["negative"])
            for field in ("median_log2_ratio", "bootstrap_95_ci", "sign_test_p", "holm_p"):
                np.testing.assert_allclose(a[field], b[field], atol=1e-5, rtol=1e-5)
            if key == "within_device":
                # Absolute physical units matter: ratios alone cannot catch a millionfold error.
                for field in ("median_rest", "median_cue"):
                    np.testing.assert_allclose(a[field], b[field], rtol=1e-5)
    with np.load(evidence, allow_pickle=False) as values:
        np.testing.assert_allclose(np.median(w.contrasts(values["rest"], values["cue"]), axis=0),
            np.asarray([r["median_log2_ratio"] for r in got["within_device"]]).reshape(2, 3), atol=1e-12)
    for person in plan["people"]:
        subject = person["subject"]
        for task in w.TASKS:
            for device, (channel, _) in w.DEVICES.items():
                path = root / subject / "eeg" / f"{subject}_task-{task}_acq-{device}_eeg.edf"
                dim, native = independent_edf_first_samples(path, channel)
                assert dim in ("", "uV", "µV", "μV")
                uv, *_ = w.read_record(root, subject, task, device)
                np.testing.assert_allclose(uv[:20], native, atol=1e-7, rtol=1e-10)
