"""Load the recorded EO and EC acquisition blocks with their original sample boundaries."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import mne
import numpy as np


def _verify_common_montage(raw, channels):
    actual = {name.casefold(): name for name in raw.ch_names}
    wanted = [actual[name.casefold()] for name in channels]
    raw.pick(wanted)
    raw.rename_channels({source: target for source, target in zip(wanted, channels, strict=True)
                         if source != target})
    assert raw.ch_names == channels
    raw.set_montage("standard_1020", match_case=False, on_missing="raise", verbose="ERROR")
    assert set(raw.get_channel_types()) == {"eeg"}
    return raw


@contextmanager
def lemon_header(signal):
    """Resolve the published LEMON companion names without modifying the originals."""
    signal = Path(signal).resolve()
    lines = signal.read_text(encoding="utf-8-sig").splitlines()
    suffixes = {"DataFile": ".eeg", "MarkerFile": ".vmrk"}
    entries = {}
    for index, line in enumerate(lines):
        key, _, value = line.partition("=")
        if key in suffixes:
            entries[key] = (index, value.strip())
    if entries.keys() != suffixes.keys():
        raise ValueError(f"Expected data and marker references in {signal.name}")
    if all((signal.parent / value).is_file() for _, value in entries.values()):
        yield signal
        return

    companions = {key: signal.with_suffix(suffix) for key, suffix in suffixes.items()}
    if not all(path.is_file() for path in companions.values()):
        raise FileNotFoundError(f"Missing BrainVision data or marker companion for {signal.name}")
    for key, path in companions.items():
        lines[entries[key][0]] = f"{key}={path}"
    with TemporaryDirectory(prefix="aea-lemon-") as directory:
        working_header = Path(directory) / signal.name
        working_header.write_text("\n".join(lines) + "\n", encoding="utf-8")
        yield working_header


def lemon_blocks(case, states=("eyes_open", "eyes_closed")):
    """Keep the exact native endpoints so the selected state never straddles a boundary."""
    root = case["native_blocks"]
    rate = root["recording_rate_hz"]
    result = {state: [] for state in states}
    with lemon_header(case["signal"]) as header:
        for block in root["blocks"]:
            if block["state"] not in result:
                continue
            start, stop = block["start_sample"], block["stop_sample_exclusive"]
            assert 0 <= start < stop <= root["recording_samples"]
            with mne.io.read_raw_brainvision(header, preload=False, verbose="ERROR") as raw:
                assert raw.info["sfreq"] == rate and raw.n_times == root["recording_samples"]
                _verify_common_montage(raw, case["channels"])
                selected = raw.crop(tmin=start / rate, tmax=(stop - 1) / rate, include_tmax=True)
                assert selected.n_times == stop - start
                selected.load_data(verbose="ERROR")
            result[block["state"]].append((selected, block))
    return result


def mumtaz_blocks(case, channels):
    """Retain the 19 listed scalp electrodes and label each independent input by recorded state."""
    result = {}
    for state, entry in case["states"].items():
        with mne.io.read_raw_edf(entry["signal"], preload=False, verbose="ERROR") as raw:
            assert raw.n_times == entry["sample_count"] and raw.info["sfreq"] == entry["rate_hz"]
            source_channels = [name for name in raw.ch_names if name.startswith("EEG ") and name.endswith("-LE")]
            native_labels = [x.removeprefix("EEG ").removesuffix("-LE") for x in source_channels]
            assert len(source_channels) == len(native_labels) == 19
            raw.pick(source_channels)
            raw.rename_channels(dict(zip(source_channels, native_labels, strict=True)))
            _verify_common_montage(raw, channels)
            raw.load_data(verbose="ERROR")
            n_samples = int(raw.n_times)
            rate = float(raw.info["sfreq"])
            result[state] = [(raw.copy(), {"start_sample": 0, "stop_sample_exclusive": n_samples,
                                           "duration_s": n_samples / rate, "state": state})]
    assert set(result) == {"eyes_open", "eyes_closed"}
    return result


def block_report(raw, boundary):
    return {**boundary, "loaded_samples": int(raw.n_times), "native_rate_hz": float(raw.info["sfreq"]),
            "electrodes": raw.ch_names,
            "finite_signal": bool(np.isfinite(raw.get_data()).all())}
