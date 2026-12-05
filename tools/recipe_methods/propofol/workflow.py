"""Refit the native awake and sedated EEG, measure each state, and compare participants."""

from importlib.metadata import version
from pathlib import Path

from ..allocated_onnx import use_one_onnx_thread
from .compute_propofol_reference_features import features
from .precompute_propofol_cleaning import prepare_state, reapply_approved_cleaning
from .propofol_group import STATES
from ..delivery import write_json


def analyze(person, work):
    subject = person["subject"]
    target = work / "participants" / subject / "delivery"
    target.mkdir(parents=True)
    packages = ("mne", "autoreject", "mne-icalabel", "onnxruntime", "scikit-learn", "antropy", "specparam")
    states = {}
    with use_one_onnx_thread():
        for state in STATES:
            output = target / state
            plan = person["states"][state]
            signal = Path(plan["raw"])
            if plan.get("approved_cleaning"):
                reapply_approved_cleaning(signal, Path(plan["approved_cleaning"]), output)
            else:
                prepare_state(signal, output)
            states[state] = features(output / "cleaned_raw.fif", output / "FEATURES.npz", False)
    write_json(target / "result.json", {
        "subject": subject, "states": states, "runtime": {name: version(name) for name in packages},
    })
    print(f"{subject} completed the two independent state computations", flush=True)
