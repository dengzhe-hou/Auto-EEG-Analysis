"""Render figures directly from the arrays written by a recipe."""

import csv
from pathlib import Path

import numpy as np

from examples.plot_style import CONDITION_A, CONDITION_B, DIFFERENCE, WINDOW, figure_style


def export_figure(work, draw):
    import matplotlib.pyplot as plt

    folder = work / "figures"
    folder.mkdir()
    made = []
    with plt.rc_context({**figure_style(), "savefig.dpi": 300}):
        figure = draw()
        try:
            for extension in ("pdf", "svg", "png"):
                target = folder / f"recipe-summary.{extension}"
                figure.savefig(target)
                made.append(target)
        finally:
            plt.close(figure)
    return made


def waveform(times, data, ylabel="Mean amplitude (µV)", window=None):
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(3.46, 2.1), layout="constrained")
    for trace, name, color in zip(data, ("Plus", "Minus", "Difference"), (CONDITION_A, CONDITION_B, DIFFERENCE)):
        ax.plot(np.asarray(times) * 1000, trace, color=color, linewidth=1.1,
                label=name if len(data) > 1 else None)
    if window is not None:
        ax.axvspan(np.asarray(window)[0] * 1000, np.asarray(window)[1] * 1000,
                   color=WINDOW, zorder=-1)
    ax.axhline(0, color="#7d8690", linewidth=.5, zorder=-1)
    ax.set(xlabel="Time (ms)", ylabel=ylabel)
    if len(data) > 1:
        ax.legend(frameon=False, fontsize=6)
    return figure


def fast_waveform(evidence, contrast, roi, window):
    """Draw the FAST contrast over the same channels used for its inference."""
    with np.load(evidence, allow_pickle=False) as saved:
        names = saved["channels"].tolist()
        picks = [names.index(name) for name in roi]
        values = saved[contrast][:, picks].mean(axis=(0, 1)) * 1e6
        return waveform(saved["times_s"], (values,), window=window)


def alpha_power(evidence):
    import matplotlib.pyplot as plt

    with np.load(evidence, allow_pickle=False) as saved:
        times = saved["alpha__times_s"]
        hz = saved["alpha__frequencies_hz"]
        values = saved["alpha__samples"].mean(axis=(0, 3))
    figure, ax = plt.subplots(figsize=(3.46, 2.2), layout="constrained")
    mesh = ax.pcolormesh(times * 1000, hz, values, cmap="RdBu_r", shading="nearest")
    ax.set(xlabel="Time from cue (ms)", ylabel="Frequency (Hz)")
    figure.colorbar(mesh, ax=ax, label="Ipsi − contra (log₁₀ ratio)")
    return figure


def spectra(evidence):
    import matplotlib.pyplot as plt

    with np.load(evidence, allow_pickle=False) as saved:
        hz = saved["frequency_hz"]
        values = [saved[f"{state}_psd_V2_per_Hz"].mean(axis=(0, 1))
                  for state in ("eyes_open", "eyes_closed")]
    figure, ax = plt.subplots(figsize=(3.46, 2.1), layout="constrained")
    for y, label, color in zip(values, ("Eyes open", "Eyes closed"), (CONDITION_B, CONDITION_A)):
        ax.semilogy(hz, y, color=color, linewidth=1.1, label=label)
    ax.set(xlabel="Frequency (Hz)", ylabel="Mean power density (V²/Hz)")
    ax.legend(frameon=False, fontsize=6)
    return figure


def microstate_maps(evidence):
    import matplotlib.pyplot as plt
    import mne

    with np.load(evidence, allow_pickle=False) as saved:
        channels, maps, names = (saved[key] for key in ("channels", "maps", "states"))
    info = mne.create_info(channels.tolist(), sfreq=1., ch_types="eeg")
    info.set_montage("standard_1020", match_case=False)
    figure, axes = plt.subplots(1, len(maps), figsize=(max(3.46, 1.3 * len(maps)), 1.6), layout="constrained")
    for ax, values, name in zip(np.atleast_1d(axes), maps, names):
        mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap="RdBu_r")
        ax.set_title(str(name), fontsize=7)
    return figure


def paired_metrics(source):
    import matplotlib.pyplot as plt

    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream, delimiter="\t")
        rows = list(table)
        metrics = [name for name in table.fieldnames if name not in ("subject", "state")]
    labels = {key: key.replace("_", " ").capitalize() for key in metrics}
    by_person = {}
    for row in rows:
        by_person.setdefault(row["subject"], {})[row["state"]] = row
    figure, axes = plt.subplots(2, 3, figsize=(7.08, 3.5), layout="constrained")
    for ax, metric in zip(np.ravel(axes), metrics, strict=True):
        pairs = np.asarray([[float(person[state][metric]) for state in ("awake", "sedated")]
                            for person in by_person.values()])
        for pair in pairs:
            ax.plot((0, 1), pair, marker="o", markersize=1.8, color="#9cb7c9", linewidth=.7)
        ax.plot((0, 1), pairs.mean(axis=0), marker="o", markersize=3, color=CONDITION_A, linewidth=1.1)
        ax.set(xticks=(0, 1), xticklabels=("Awake", "Sedated"), ylabel=labels[metric], xlim=(-.25, 1.25))
    return figure
