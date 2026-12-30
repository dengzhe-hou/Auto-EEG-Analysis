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


def sleep_stage_summary(evidence):
    """Draw stage PSDs, representative hypnogram, LOSO confusion matrix, and C1-C4 paired contrasts."""
    import matplotlib.pyplot as plt

    stage_colors = {
        "W": "#D55E00",
        "N1": "#E69F00",
        "N2": "#0072B2",
        "N3": "#009E73",
        "REM": "#CC79A7",
    }
    hyp_order = {"W": 4, "REM": 3, "N1": 2, "N2": 1, "N3": 0}

    with np.load(evidence, allow_pickle=False) as saved:
        stages = [str(s) for s in saved["stages"].tolist()]
        freqs = saved["freqs_hz"]
        psd_stack = saved["stage_psd_primary_v2_per_hz"]
        rep_subject = str(saved["rep_subject"])
        rep_times_h = (saved["rep_times_s"] - saved["rep_times_s"][0]) / 3600.0
        rep_stages = saved["rep_stages"]
        cm = saved["loso_confusion"]
        macro_f1 = float(saved["loso_macro_f1"])
        kappa = float(saved["loso_kappa"])
        contrasts = [
            ("C1_delta_N3_minus_REM", "REM", "N3", "Rel. delta (0.5–4 Hz)"),
            ("C2_sigma_N2_minus_REM", "REM", "N2", "Rel. sigma (11–16 Hz)"),
            ("C3_aperiodic_N3_minus_W", "W", "N3", "1/f exponent (30–45 Hz)"),
            ("C4_spindle_density_N2_minus_REM", "REM", "N2", "Spindles / min"),
        ]
        pairs_by_id = {cid: (saved[f"{cid}__b"], saved[f"{cid}__a"]) for cid, *_ in contrasts}

    figure = plt.figure(figsize=(7.2, 4.5), layout="constrained")
    grid = figure.add_gridspec(2, 12)

    # (a) Grand-mean Welch PSD by sleep stage.
    ax_psd = figure.add_subplot(grid[0, 0:5])
    fmask = (freqs >= 0.5) & (freqs <= 45.0)
    for idx, stage in enumerate(stages):
        valid = psd_stack[:, idx, :]
        valid = valid[np.all(np.isfinite(valid), axis=1)]
        if len(valid) == 0:
            continue
        ax_psd.semilogy(
            freqs[fmask], valid.mean(axis=0)[fmask],
            color=stage_colors[stage], linewidth=1.1, label=stage,
        )
    ax_psd.axvspan(0.5, 4.0, color="#e8f5e9", alpha=0.7, zorder=-1)
    ax_psd.axvspan(11.0, 16.0, color="#e3f2fd", alpha=0.7, zorder=-1)
    ax_psd.axvspan(30.0, 45.0, color=WINDOW, alpha=0.6, zorder=-1)
    ax_psd.set(
        xlabel="Frequency (Hz)",
        ylabel="PSD (V²/Hz)",
        title=f"a  Stage PSD (N={psd_stack.shape[0]})",
        xlim=(0.5, 45.0),
    )
    ax_psd.legend(frameon=False, fontsize=6, ncol=2, loc="upper right")

    # (b) Representative overnight hypnogram.
    ax_hyp = figure.add_subplot(grid[0, 5:9])
    y_hyp = np.asarray([hyp_order[stages[int(s)]] for s in rep_stages], dtype=float)
    ax_hyp.step(rep_times_h, y_hyp, where="post", color=CONDITION_A, linewidth=0.9)
    rem_mask = np.asarray([stages[int(s)] == "REM" for s in rep_stages], dtype=bool)
    if np.any(rem_mask):
        ax_hyp.scatter(rep_times_h[rem_mask], y_hyp[rem_mask], s=4, color=stage_colors["REM"], zorder=3)
    ax_hyp.set(
        xlabel="Elapsed time (h)",
        yticks=(0, 1, 2, 3, 4),
        yticklabels=("N3", "N2", "N1", "REM", "W"),
        ylim=(-0.4, 4.4),
        title=f"b  Hypnogram ({rep_subject})",
    )

    # (c) LOSO 5-stage row-normalized confusion matrix (or stage counts for N=1).
    ax_cm = figure.add_subplot(grid[0, 9:12])
    row_sums = cm.sum(axis=1, keepdims=True)
    if int(cm.sum()) > 0:
        norm_cm = np.divide(cm, np.maximum(row_sums, 1), dtype=float) * 100.0
        ax_cm.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
        for r in range(len(stages)):
            for c in range(len(stages)):
                val = norm_cm[r, c]
                color = "white" if val >= 55.0 else "#222222"
                ax_cm.text(c, r, f"{val:.0f}", ha="center", va="center", fontsize=5.5, color=color)
        ax_cm.set(
            xticks=range(len(stages)), xticklabels=stages,
            yticks=range(len(stages)), yticklabels=stages,
            xlabel="Predicted", ylabel="Scored",
            title=f"c  LOSO (F1={macro_f1:.2f}, κ={kappa:.2f})",
        )
    else:
        counts = [int(np.sum(rep_stages == i)) for i in range(len(stages))]
        ax_cm.bar(stages, counts, color=[stage_colors[s] for s in stages])
        ax_cm.set(xlabel="Stage", ylabel="Epochs", title="c  Stage epoch counts")

    # (d-g) Paired within-subject contrasts C1-C4 in physical units.
    panel_tags = ("d  C1 Delta", "e  C2 Sigma", "f  C3 1/f slope", "g  C4 Spindles")
    for idx, ((cid, label_b, label_a, ylabel), tag) in enumerate(zip(contrasts, panel_tags, strict=True)):
        ax = figure.add_subplot(grid[1, 3 * idx:3 * (idx + 1)])
        vals_b, vals_a = pairs_by_id[cid]
        if len(vals_a) > 0:
            pairs = np.column_stack([vals_b, vals_a])
            for row in pairs:
                ax.plot((0, 1), row, marker="o", markersize=2.0, color="#9cb7c9", linewidth=0.7)
            ax.plot((0, 1), pairs.mean(axis=0), marker="o", markersize=3.2, color=CONDITION_A, linewidth=1.3)
        ax.set(xticks=(0, 1), xticklabels=(label_b, label_a), ylabel=ylabel, xlim=(-0.25, 1.25), title=tag)

    return figure
