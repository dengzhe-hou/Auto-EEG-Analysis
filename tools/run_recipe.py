"""Run an installed AEA recipe from an explicit analysis and input plan."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import importlib.metadata
from shutil import copyfile

from recipe_methods.delivery import check_subjects, existing_file, read_json, subject_id, write_json
from replay import source_revision


ROOT = Path(__file__).resolve().parents[1]
ERP_TASKS = {"ern-flankers": "ERN", "n170-faces": "N170",
             "n400-semantic": "N400", "p300-oddball": "P3"}
METHODS = {
    "alpha-attention-cueing": ("spatial-attention",),
    "complexity-anesthesia": ("propofol",),
    "ern-flankers": ("erp-core",),
    "mmn-oddball": ("erp-core-mmn", "pursue-mmn"),
    "n170-face-inversion": ("fast",),
    "n170-faces": ("erp-core", "fast"),
    "n400-semantic": ("erp-core",),
    "p300-oddball": ("erp-core",),
    "resting-microstate": ("resting-microstate",),
    "resting-spectral-connectivity": ("resting-spectral",),
    "sleep-stage-spectral": ("sleep-edf",),
}


def load_plan(recipe, filename, data_root):
    plan = read_json(filename)
    if plan["recipe"] != recipe or plan["method"] not in METHODS[recipe]:
        raise ValueError(f"{recipe} supports {', '.join(METHODS[recipe])}; approve the matching recipe and method")
    for key in ("analysis_plan", "group_test", "face_plan"):
        if isinstance(plan.get(key), str):
            plan[key] = read_json(existing_file(filename.parent, plan[key]))
    if not data_root.is_dir():
        raise NotADirectoryError(data_root)
    return plan


def runs(people, root, fields):
    check_subjects(people)
    for person in people:
        if not person["runs"]:
            raise ValueError(f"No runs specified for {person['subject']}")
        for run in person["runs"]:
            existing_file(root, run["signal"])
            if "companion_files" in fields:
                for file in run["companion_files"]:
                    existing_file(root, file)


def roi_waveforms(evidence, roi, plus, minus, *, eligible=None):
    import numpy as np
    from recipe_methods.figures import waveform

    with np.load(evidence, allow_pickle=False) as values:
        picks = [values["channels"].tolist().index(name) for name in roi]
        select = values[eligible].astype(bool) if eligible else slice(None)
        first = values[plus][select][:, picks, :].mean(axis=(0, 1)) * 1e6
        second = values[minus][select][:, picks, :].mean(axis=(0, 1)) * 1e6
        times = values["times_s"]
    return waveform(times, (first, second, first - second))


def erp_core(plan, root, work):
    import numpy as np
    from recipe_methods.figures import waveform
    from run_erp_plan import run_plan

    approval = plan["analysis_plan"]
    expected = ERP_TASKS[plan["recipe"]]
    if approval["dataset"]["bids_task_label"] != expected:
        raise ValueError(f"Expected the ERP CORE {expected} task")
    check_subjects([{"subject": name} for name in approval["subjects"]])
    destination = work / "analysis"
    result, receipt = run_plan(approval, root, destination, atol_uv=plan["internal_atol_uv"])
    if not receipt["passed"]:
        raise ValueError("ERP outputs did not pass the delivery check")
    evidence = destination / "analysis_evidence.npz"

    def draw():
        with np.load(evidence, allow_pickle=False) as saved:
            key = "roi_difference_uv" if approval["request_kind"] == "single_subject" else "grand_roi_difference_uv"
            return waveform(saved["times_s"], (saved[key],), window=approval["analysis"]["window_s"])

    return destination / "result.json", evidence, None if result["status"] == "ineligible" else draw


def erp_core_mmn(plan, root, work):
    from recipe_methods.erpcore.erp_analysis import analyze

    approval = plan["analysis_plan"]
    profile = approval["profile"]
    if profile["task"] != "MMN":
        raise ValueError("The ERP CORE MMN method requires a task profile named MMN")
    people = plan["people"]
    runs(people, root, ("companion_files",))
    case = subject_id(plan["case"])
    target = work / "analysis"
    analyze(root, {"case": case, "cases": {case: {"subjects": people}}}, approval, target)
    evidence = target / "EVIDENCE.npz"
    return target / "REFERENCE.json", evidence, partial(roi_waveforms, evidence, profile["roi"],
                                                       "plus_v", "minus_v", eligible="eligible")


def pursue_mmn(plan, root, work):
    from recipe_methods.pursue_mmn.workflow import source_record
    from recipe_methods.pursue_mmn.mmn_group import group_reference
    from recipe_methods.pursue_mmn.mmn_participant import CODES, PREPROCESS, ROI, TIMING, analyse

    people = plan["people"]
    check_subjects(people)
    for person in people:
        for key in ("recording", "channels", "event", "sidecar"):
            existing_file(root, person[key])
        stem = person["recording"].removesuffix("_eeg.set")
        if not person["recording"].endswith("_eeg.set") or root / person["event"] != root / (stem + "_events.tsv"):
            raise ValueError("PURSUE requires the named EEGLAB recording and its matching BIDS events TSV")
    case = subject_id(plan["case"])
    task = {"case_id": case, "participants": people}
    target = work / "delivery"
    target.mkdir()
    source = [source_record(root, person) for person in people]
    write_json(target / "INPUTS.json", {"case": case, "roi": ROI, "timing": TIMING,
                                       "preprocess": PREPROCESS, "marker_codes": CODES, "records": source})
    results = [analyse(person, root, target / person["subject"]) for person in source]
    write_json(target / "RESULTS.json", {"case": case, "records": len(results), "roi": ROI,
                                        "eligible": sum(item["eligible"] for item in results), "results": results})
    group_reference(target, root, task)
    results_dir = target / case
    evidence = results_dir / "group-reference.npz"
    return results_dir / "GROUP_REFERENCE.json", evidence, partial(roi_waveforms, evidence, ROI, "deviant_V", "standard_V")


def spatial_attention(plan, root, work):
    from recipe_methods.alpha import alpha_events, alpha_group, workflow
    from recipe_methods.figures import alpha_power

    people = plan["people"]
    runs(people, root, ("companion_files",))
    native = {p["subject"]: [alpha_events.match_run(root, row) for row in p["runs"]] for p in people}
    if "native_events" in plan and plan["native_events"] != native:
        raise ValueError("Spatial-attention source events disagree with the approved records")
    task = {**plan, "case": subject_id(plan["case"]), "source_root": str(root), "native_events": native}
    write_json(work / "source_events.json", native)
    for person in people:
        workflow.analyze(task, person, work, native[person["subject"]])
    alpha_group.finish(task, plan["group_test"], work)
    evidence = work / "group/evidence.npz"
    return work / "group/result.json", evidence, partial(alpha_power, evidence)


def fast(plan, root, work):
    from recipe_methods.fast import fast_group, workflow
    from recipe_methods.figures import fast_waveform

    people = plan["people"]
    runs(people, root, ())
    for person in people:
        for run in person["runs"]:
            signal = root / run["signal"]
            if not signal.name.endswith("_eeg.bdf"):
                raise ValueError(f"Expected a FAST BDF recording, received {signal.name}")
            stem = signal.name.removesuffix("_eeg.bdf")
            for suffix in ("_eeg.json", "_events.tsv"):
                existing_file(signal.parent, stem + suffix)
    face_only = plan["recipe"] == "n170-faces"
    face = plan["face_plan"] if face_only else None
    task = {**plan["preprocessing"], "people": people, "data_root": root}
    workflow.participant_outputs(task, work, face_only=face_only)
    fast_group.finish(people, work, plan["group_test"], face)
    evidence = work / "GROUP_INPUTS.npz"
    key = "face_minus_object" if face_only else "inverted_minus_upright_face"

    roi = face["roi"] if face_only else fast_group.INVERSION_ROI
    window = face["mean_window_s"] if face_only else plan["group_test"]["fast_inversion"]["window_s"][1]
    return work / "output/result.json", evidence, partial(fast_waveform, evidence, key, roi, window)


def propofol(plan, root, work):
    from recipe_methods.figures import paired_metrics
    from recipe_methods.propofol import propofol_group, workflow

    subjects = plan["people"]
    check_subjects(subjects)
    people = []
    for person in subjects:
        states = {}
        for state in propofol_group.STATES:
            entry = person["states"][state]
            raw = existing_file(root, entry["raw"])
            if raw.suffix.lower() != ".vhdr":
                raise ValueError("The propofol method expects a BrainVision header for each state")
            states[state] = {"raw": str(raw)}
            if entry.get("approved_cleaning"):
                decisions = root / entry["approved_cleaning"]
                existing_file(decisions, "CLEANING.json")
                existing_file(decisions, "cleaning-ica.fif")
                states[state]["approved_cleaning"] = str(decisions)
        people.append({"subject": person["subject"], "states": states})
    task = {"case": subject_id(plan["case"]), "subjects": people,
            "metrics": list(propofol_group.METRICS), "contrast": "sedated minus awake (within participant)"}
    for person in people:
        workflow.analyze(person, work)
    propofol_group.finish(task, work)
    evidence = work / "participant_metrics.tsv"
    return work / "statistical_results.json", evidence, partial(paired_metrics, evidence)


def rest_person(root, person):
    if person["dataset"] == "MPI LEMON":
        signal = existing_file(root, person["signal"])
        return {**person, "signal": str(signal)}
    if person["dataset"] != "Mumtaz":
        raise ValueError("Choose MPI LEMON or Mumtaz resting EEG")
    return {**person, "states": {name: {**state, "signal": str(existing_file(root, state["signal"]))}
                                 for name, state in person["states"].items()}}


def resting(plan, root, work):
    from recipe_methods.figures import microstate_maps, spectra
    from recipe_methods.resting import participant, rest_group, resting_microstate_pipeline, resting_native_blocks

    case = subject_id(plan["case"])
    approval = plan["analysis_plan"]
    people = [rest_person(root, person) for person in plan["people"]]
    check_subjects(people)
    if approval.get("case", case) != case:
        raise ValueError("The resting plan and requested case differ")
    microstate = plan["method"] == "resting-microstate"
    preparation = ROOT / "skills/eeg-microstate/scripts/preparation.py"
    template = None
    if microstate and plan.get("calibration_template"):
        template = existing_file(root, plan["calibration_template"])
    elif microstate:
        calibration = rest_person(root, plan["calibration_recording"])
        if calibration["subject"] in {person["subject"] for person in people}:
            raise ValueError("Choose an independent microstate calibration recording")
        if calibration["dataset"] != "MPI LEMON":
            raise ValueError("This calibration path uses MPI LEMON native eye-closure blocks")
        blocks = resting_native_blocks.lemon_blocks(calibration, ("eyes_closed",))["eyes_closed"]
        if approval.get("alignment_template"):
            approval = {**approval, "alignment_template": str(existing_file(root, approval["alignment_template"]))}
        template = work / "calibration-microstates.fif"
        record = resting_microstate_pipeline.calibrate([raw for raw, _ in blocks], approval["channels"],
                                                        approval, preparation, template)
        write_json(work / "calibration.json", record)
    if microstate and any(person["dataset"] != "MPI LEMON" for person in people):
        raise ValueError("The installed microstate entry expects MPI LEMON eye-closure blocks")
    task = {"case": case, "cases": {case: people}, "calibration_template": str(template) if template else None}
    directory = work / "participants"
    for person in people:
        participant.analyze(case, person, approval, template, directory / person["subject"], preparation)
    rest_group.finish(task, approval, work, directory)
    evidence = work / "evidence.npz"
    return work / "result.json", evidence, partial(microstate_maps if microstate else spectra, evidence)


def sleep_edf(plan, root, work):
    from recipe_methods.figures import sleep_stage_summary
    from recipe_methods.sleep.pipeline import run_group

    result, evidence = run_group(plan, root, work)
    return result, evidence, partial(sleep_stage_summary, evidence)


def run_recipe(recipe, filename, data_root, work):
    import matplotlib
    matplotlib.use("Agg")
    from recipe_methods.figures import export_figure

    work = work.resolve()
    data_root = data_root.resolve()
    plan = load_plan(recipe, filename.resolve(), data_root)
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {work}")
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "approved-plan.json", plan)
    handlers = {"erp-core": erp_core, "erp-core-mmn": erp_core_mmn, "pursue-mmn": pursue_mmn,
                "fast": fast, "spatial-attention": spatial_attention, "propofol": propofol,
                "resting-microstate": resting, "resting-spectral": resting, "sleep-edf": sleep_edf}
    result, evidence, draw = handlers[plan["method"]](plan, data_root, work)
    summary = read_json(result)
    if not evidence.is_file() or evidence.stat().st_size == 0:
        raise ValueError("The recipe did not save its numerical evidence")
    figures = export_figure(work, draw) if draw is not None else []
    if any(path.stat().st_size == 0 for path in figures):
        raise ValueError("A figure export is empty")
    def relative(path):
        return path.relative_to(work).as_posix()

    selected_packages = {"numpy", "scipy", "mne", "matplotlib", "autoreject", "mne-icalabel",
                         "onnxruntime", "antropy", "pycrostates", "pyprep", "specparam"}
    versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                if d.metadata["Name"] in selected_packages}
    replay_script = work / "replay_recipe.py"
    copyfile(Path(__file__).with_name("recipe_methods") / replay_script.name, replay_script)
    revision, changes = source_revision(ROOT)
    status = summary.get("status", "computed")
    receipt = {"recipe": recipe, "method": plan["method"], "status": status,
               "resource_revision": revision, "source_changes": changes,
               "recorded_at": datetime.now(timezone.utc).isoformat(),
               "data_root": str(data_root), "plan": "approved-plan.json", "replay_script": relative(replay_script),
               "result": relative(result), "evidence": relative(evidence),
               "figures": [relative(path) for path in figures], "packages": versions}
    citation = (ROOT / "recipes" / recipe / "citation.bib").read_text(encoding="utf-8-sig")
    (work / "citation.bib").write_text(citation, encoding="utf-8")
    report = ["# " + recipe, "", "The analysis used the " + plan["method"] + " workflow.",
              "Recorded result status is " + status + ".", "",
              "- [Approved plan](approved-plan.json)",
              f"- [Replay script]({relative(replay_script)})",
              f"- [Results]({relative(result)})",
              f"- [Numerical evidence]({relative(evidence)})",
              "- [Recipe citations](citation.bib)"]
    report += [f"- [Figure ({path.suffix[1:].upper()})]({relative(path)})" for path in figures]
    report += ["- [Reproducibility receipt](RECIPE_RUN.json)"]
    (work / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_json(work / "RECIPE_RUN.json", receipt)
    return work / "RECIPE_RUN.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=sorted(METHODS))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Root for recording paths in the plan")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = run_recipe(args.recipe, args.plan, args.data, args.output)
    except (ValueError, AssertionError, FileNotFoundError, FileExistsError, KeyError, ImportError) as error:
        parser.exit(1, f"Recipe could not complete: {error}\n")
    print(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
