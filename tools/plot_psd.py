"""Render a bounded PSD display using the approved plot data and project style."""
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def render_psd_plot(plan, evidence, output_directory):
    """Plot the actual channel PSDs and their mean with the retained project style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = runpy.run_path(str(ROOT / "tools/examples/plot_style.py"))
    low, high = plan["psd_plot"]["frequency_range_hz"]
    freqs, psd = evidence["freqs"], evidence["psd"]
    if not freqs[0] <= low < high <= freqs[-1]:
        raise ValueError("The requested PSD plot range is not covered by the saved spectrum")
    mask = (freqs >= low) & (freqs <= high)
    plotted = {"plotted_freqs": freqs[mask], "plotted_psd": psd[:, mask],
               "plotted_mean_psd": psd[:, mask].mean(axis=0)}
    path = Path(output_directory) / "file_check" / plan["output_filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(style["figure_style"]()):
        fig, ax = plt.subplots(figsize=(88 / style["MM_PER_INCH"], 60 / style["MM_PER_INCH"]))
        try:
            for index, values in enumerate(plotted["plotted_psd"]):
                ax.semilogy(plotted["plotted_freqs"], values, color="0.6", linewidth=.3,
                    alpha=.5, label="EEG channels" if index == 0 else None)
            ax.semilogy(plotted["plotted_freqs"], plotted["plotted_mean_psd"],
                color=style["CONDITION_A"], linewidth=1.2, label="Channel mean")
            ax.set(xlabel="Frequency (Hz)", ylabel="PSD (V²/Hz)", xlim=(low, high))
            ax.legend(loc="best")
            fig.tight_layout(pad=.5)
            for suffix in (".png", ".svg", ".pdf"):
                fig.savefig(path.with_suffix(suffix), dpi=600, bbox_inches="tight", pad_inches=.02)
        finally:
            plt.close(fig)
    return plotted
