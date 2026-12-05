"""Small reproducible controls for the ERP audit and paired summaries."""
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "skills"


@pytest.mark.parametrize('conditions', [('A','B'),('standard','deviant'),('left','right'),('related','unrelated')])
def test_erp_separates_candidate_and_retained_trials(tmp_path, conditions):
    first, second = conditions
    erp = runpy.run_path(str(ROOT / "eeg-erp/scripts/measurements.py"))
    epoch = runpy.run_path(str(ROOT / "eeg-epoch/scripts/erp.py"))
    rows = [
        {"event_row": 3, "sample": 25, "condition": first, "decision": "retained"},
        {"event_row": 9, "sample": 80, "condition": second, "decision": "peak_to_peak"},
        {"event_row": 16, "sample": 162, "condition": second, "decision": "retained"},
    ]
    result = erp["count_trials_by_condition"](rows, conditions=conditions)
    assert result == {
        "candidate_a": 1, "candidate_b": 2, "retained_a": 1, "retained_b": 1,
    }
    if conditions == ("A", "B"):
        assert erp["count_trials_by_condition"](rows) == result
    assert erp["count_trials_by_condition"](rows, conditions=(second, first))["candidate_a"] == 2
    with pytest.raises(ValueError, match="Duplicate"):
        erp["count_trials_by_condition"](rows + [rows[0]], conditions=conditions)
    out = tmp_path / "epochs.npz"
    args = dict(times_s=[0, .01, .02], channels=["Cz"], trial_audit=rows)
    epoch["save_epoch_evidence"](out, retained_signal_uV=np.ones((2, 1, 3)), **args)
    with np.load(out) as data:
        assert data["event_row"].tolist() == [3, 16]
        assert data["condition"].tolist() == list(conditions)
    with pytest.raises(ValueError, match="trial"):
        epoch["save_epoch_evidence"](out, retained_signal_uV=np.ones((1, 2, 3)), **args)


def test_group_roster_requires_completed_cleaning():
    measurements = runpy.run_path(str(ROOT / "eeg-erp/scripts/measurements.py"))
    counts = {"s1": {"a": 5, "b": 4}, "s2": {"a": 3, "b": 2}, "s3": {"a": 4, "b": 4}}
    kwargs = dict(conditions=["a", "b"], minimum_per_condition=4)
    outcomes = {"s1": {"eligible": True}, "s3": {"eligible": False, "reason": "one PCA component"}}
    roster = measurements["roster_from_cleaning"](list(counts), counts, outcomes, **kwargs)
    assert roster == {"included": ["s1"], "excluded": {
        "s2": "Source trials below 4 per condition", "s3": "one PCA component"}}
    with pytest.raises(ValueError, match="s3"):
        measurements["roster_from_cleaning"](list(counts), counts, {"s1": outcomes["s1"]}, **kwargs)


def test_plv_ranks_absolute_changes_and_preserves_sign():
    continuous = runpy.run_path(str(ROOT / "eeg-connectivity/scripts/continuous.py"))
    first = np.full((3, 3), .5)
    second = first + np.array([[0, -.4, .2], [-.4, 0, .1], [.2, .1, 0]])
    result = continuous["ranked_interval_changes"](first, second, ["Fz", "Cz", "Pz"])
    assert result["ranked_pairs"] == [["Fz", "Cz"], ["Fz", "Pz"], ["Cz", "Pz"]]
    np.testing.assert_allclose(result["delta_second_minus_first"], [-.4, .2, .1])

def test_native_waveforms_are_attached_to_the_right_event(tmp_path):
    import mne

    api = runpy.run_path(str(ROOT / "eeg-epoch/scripts/erp.py"))
    signal = np.zeros((1, 30))
    signal[0, [6, 17]] = [2e-6, -3e-6]
    raw = mne.io.RawArray(signal, mne.create_info(["Cz"], 100.0, "eeg"), verbose=False)
    rows = [{"event_row": 1, "sample": 6, "condition": "A", "decision": "retained"},
            {"event_row": 3, "sample": 17, "condition": "B", "decision": "retained"}]
    path = tmp_path / "evidence.npz"
    waves = np.array([[[0., 2., 0.]], [[0., -3., 0.]]])
    save = dict(times_s=[-.01, 0., .01], channels=["Cz"], trial_audit=rows)
    verify = dict(channels=["Cz"], trial_audit=rows, epoch_s=(-.01, .01), baseline_s=(-.01, -.01),
                  atol_uv=1e-10, rtol=1e-9)
    api["save_epoch_evidence"](path, retained_signal_uV=waves, **save)
    assert api["verify_saved_epoch_waveforms"](path, raw, **verify) == 2
    api["save_epoch_evidence"](path, retained_signal_uV=waves[::-1], **save)
    with pytest.raises(ValueError, match="event row 1, channel Cz"):
        api["verify_saved_epoch_waveforms"](path, raw, **verify)
