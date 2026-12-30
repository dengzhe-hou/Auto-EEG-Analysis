"""Run the PhysioNet Sleep-EDF validation cohort and save derived tables and figures."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

RECIPE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = RECIPE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from examples.plot_style import figure_style  # noqa: E402
from recipe_methods.figures import sleep_stage_summary  # noqa: E402
from recipe_methods.sleep.pipeline import STAGES, run_group  # noqa: E402

DEFAULT_SUBJECTS = list(range(10))


def resolve_figure_rc() -> dict:
    """Use AEA's print-size figure style, falling back to DejaVu Sans only if Arial/Helvetica is absent."""
    try:
        return {**figure_style(), "savefig.dpi": 300}
    except RuntimeError:
        return {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7.5,
            "axes.titlesize": 7.5,
            "axes.titlepad": 7,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "legend.handlelength": 1.5,
            "lines.linewidth": 1.2,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.dpi": 300,
        }


def resolve_subject_files(subjects: list[int], data_dir: Path, fetch: bool) -> list[dict]:
    """Locate (or optionally fetch) PhysioNet Sleep-EDF Night-1 PSG + hypnogram pairs."""
    if fetch:
        pairs = mne.datasets.sleep_physionet.age.fetch_data(
            subjects=subjects, recording=[1], path=str(data_dir), on_missing="raise", verbose="WARNING"
        )
        people = []
        for sub_idx, (psg, hyp) in zip(subjects, pairs, strict=True):
            psg_p = Path(psg).resolve()
            hyp_p = Path(hyp).resolve()
            people.append({
                "subject": f"SC4{sub_idx:02d}1",
                "psg": psg_p.relative_to(data_dir.resolve()).as_posix(),
                "hypnogram": hyp_p.relative_to(data_dir.resolve()).as_posix(),
            })
        return people

    sleep_dir = data_dir / "physionet-sleep-data"
    people = []
    for sub_idx in subjects:
        prefix = f"SC4{sub_idx:02d}1"
        psg_matches = sorted(sleep_dir.glob(f"{prefix}*-PSG.edf"))
        hyp_matches = sorted(sleep_dir.glob(f"{prefix}*-Hypnogram.edf"))
        if not psg_matches or not hyp_matches:
            raise FileNotFoundError(
                f"Missing cached Sleep-EDF files for {prefix} under {sleep_dir}. "
                "Re-run with --fetch to download from PhysioNet via mne.datasets.sleep_physionet."
            )
        people.append({
            "subject": prefix,
            "psg": psg_matches[0].resolve().relative_to(data_dir.resolve()).as_posix(),
            "hypnogram": hyp_matches[0].resolve().relative_to(data_dir.resolve()).as_posix(),
        })
    return people


def write_validation_outputs(result: dict, evidence_path: Path, results_dir: Path, figures_dir: Path, plan: dict) -> None:
    """Save compact derived validation tables (no raw EDFs) and reference figures."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    compact_summary = {
        "recipe": plan["recipe"],
        "method": plan["method"],
        "case": result["case"],
        "dataset": "PhysioNet Sleep-EDF Expanded (sleep-cassette, Night 1)",
        "dataset_doi": "10.1109/10.867928",
        "n_subjects": result["n_subjects"],
        "subjects": result["subjects"],
        "primary_channel": result["primary_channel"],
        "posterior_channel": result["posterior_channel"],
        "macro_architecture_group_mean": result["macro_architecture_group_mean"],
        "primary_contrasts": [
            {k: v for k, v in item.items() if k not in {"values_stage_a", "values_stage_b"}}
            for item in result["primary_contrasts"]
        ],
        "secondary_contrasts": [
            {k: v for k, v in item.items() if k not in {"values_stage_a", "values_stage_b"}}
            for item in result["secondary_contrasts"]
        ],
        "loso_decoding": result["loso_decoding"],
    }
    (results_dir / "summary.json").write_text(json.dumps(compact_summary, indent=2) + "\n", encoding="utf-8")
    (results_dir / "config.json").write_text(json.dumps(plan["analysis_plan"], indent=2) + "\n", encoding="utf-8")

    # Participant-level macro-architecture and headline stage metrics CSV.
    with (results_dir / "participants.csv").open("w", encoding="utf-8", newline="") as stream:
        cols = [
            "subject", "n_retained_epochs", "tst_min", "sleep_efficiency_pct",
            "n1_pct_tst", "n2_pct_tst", "n3_pct_tst", "rem_pct_tst",
            "rel_delta_W", "rel_delta_REM", "rel_delta_N3", "rel_sigma_REM", "rel_sigma_N2",
            "aperiodic_W", "aperiodic_N3", "spindle_density_REM", "spindle_density_N2",
            "post_alpha_W", "post_alpha_N2",
        ]
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        for p in result["participants"]:
            m = p["macro_architecture"]
            sm = p["stage_metrics"]
            writer.writerow([
                p["subject"],
                p["epoch_audit"]["n_retained"],
                round(m["total_sleep_time_min"], 2),
                round(m["sleep_efficiency_pct"], 2),
                round(m["stage_pct_of_tst"]["N1"], 2),
                round(m["stage_pct_of_tst"]["N2"], 2),
                round(m["stage_pct_of_tst"]["N3"], 2),
                round(m["stage_pct_of_tst"]["REM"], 2),
                sm["W"]["relative_delta"],
                sm["REM"]["relative_delta"],
                sm["N3"]["relative_delta"],
                sm["REM"]["relative_sigma"],
                sm["N2"]["relative_sigma"],
                sm["W"]["aperiodic_exponent"],
                sm["N3"]["aperiodic_exponent"],
                sm["REM"]["spindle_density_per_min"],
                sm["N2"]["spindle_density_per_min"],
                sm["W"].get("posterior_relative_alpha"),
                sm["N2"].get("posterior_relative_alpha"),
            ])

    # Contrasts CSV.
    with (results_dir / "contrasts.csv").open("w", encoding="utf-8", newline="") as stream:
        cols = [
            "id", "metric", "stage_a", "stage_b", "n_pairs",
            "mean_stage_a", "mean_stage_b", "mean_difference", "sem_difference",
            "cohens_dz", "paired_t", "p_two_sided", "p_fdr", "wilcoxon_p_two_sided",
            "direction_matches_prediction", "significant_fdr",
        ]
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        for c in [*result["primary_contrasts"], *result["secondary_contrasts"]]:
            writer.writerow([c.get(col, "") for col in cols])

    # LOSO fold table CSV.
    loso = result["loso_decoding"]
    with (results_dir / "loso_folds.csv").open("w", encoding="utf-8", newline="") as stream:
        cols = ["subject", "n_epochs", "accuracy", "balanced_accuracy", "macro_f1", "cohens_kappa"]
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        for fold in loso.get("folds", []):
            writer.writerow([fold[col] for col in cols])

    pkgs = {}
    for name in ("mne", "numpy", "scipy", "matplotlib"):
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = None
    env_info = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} ({platform.machine()})",
        "packages": pkgs,
        "stages": list(STAGES),
    }
    (results_dir / "environment.json").write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8")

    with plt.rc_context(resolve_figure_rc()):
        fig = sleep_stage_summary(evidence_path)
        try:
            fig.savefig(figures_dir / "sleep_stage_summary.svg")
            fig.savefig(figures_dir / "sleep_stage_summary.png")
        finally:
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Directory containing physionet-sleep-data/ (defaults to MNE_DATA)")
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS,
                        help="Sleep-EDF age subject indices (default: 0..9)")
    parser.add_argument("--fetch", action="store_true",
                        help="Download missing Sleep-EDF files from PhysioNet via MNE")
    parser.add_argument("--results-dir", type=Path, default=RECIPE_DIR / "validation" / "results")
    parser.add_argument("--figures-dir", type=Path, default=RECIPE_DIR / "reference_figures")
    args = parser.parse_args()

    mne.set_log_level("ERROR")
    data_dir = args.data_dir or Path(os.environ.get("MNE_DATA") or mne.get_config("MNE_DATA") or (Path.home() / "mne_data"))
    data_dir = data_dir.resolve()
    template_plan = json.loads((RECIPE_DIR / "plan.example.json").read_text(encoding="utf-8-sig"))
    people = resolve_subject_files(args.subjects, data_dir, fetch=args.fetch)
    plan = {
        **template_plan,
        "case": f"sleep-edf-age-night1-n{len(people)}",
        "people": people,
    }

    work = Path(tempfile.mkdtemp(prefix="aea-sleep-val-"))
    try:
        result_path, evidence_path = run_group(plan, data_dir, work)
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        write_validation_outputs(result, evidence_path, args.results_dir, args.figures_dir, plan)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print(json.dumps({
        "n_subjects": result["n_subjects"],
        "primary_contrasts": [
            {
                "id": c["id"],
                "dz": round(c["cohens_dz"], 3),
                "p_fdr": c.get("p_fdr"),
                "matches": c["direction_matches_prediction"],
            }
            for c in result["primary_contrasts"] if c["status"] == "computed"
        ],
        "loso_pooled_accuracy": round(result["loso_decoding"].get("pooled_accuracy", 0.0), 4),
        "loso_pooled_macro_f1": round(result["loso_decoding"].get("pooled_macro_f1", 0.0), 4),
        "loso_pooled_kappa": round(result["loso_decoding"].get("pooled_cohens_kappa", 0.0), 4),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
