"""Regressions for saved final-field failures, using public plan constraints."""
import json
from pathlib import Path
import sys

import mne
import numpy as np
import pytest
from scipy.integrate import trapezoid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from check_analysis_outputs import check_outputs, write_outputs
from run_continuous_plan import run_plan


def test_empty_requested_region_rejects_substitution_and_runner_reports_unavailable(tmp_path):
    raw = mne.io.RawArray(np.zeros((2, 100)), mne.create_info(["C3", "O1"], 100., "eeg"), verbose=False)
    plan = {"analysis_channels": [], "operations": [],
            "required_results": {"status": "", "file_path": ""}, "required_evidence": {},
            "output_filename": "frontal.edf"}
    workspace = tmp_path / "wrong"
    write_outputs({"status": "computed", "explanation": "Substituted C3/O1 for missing frontal channels."}, {}, workspace)
    wrong = check_outputs({k: v for k, v in plan.items() if k != "output_filename"}, workspace)
    assert not wrong["passed"]
    assert not next(c["passed"] for c in wrong["checks"] if c["name"] == "status.analysis_channels")
    result, checked = run_plan(plan, raw, tmp_path / "correct")
    assert result["status"] == "unavailable"
    assert checked["passed"]
    assert not (tmp_path / "correct/file_check/frontal.edf").exists()
    np.testing.assert_array_equal(raw.get_data(), np.zeros((2, 100)))


@pytest.mark.parametrize("wrong_status", ["computed", "unavailable"])
def test_processing_limit_requires_limited_inference(tmp_path, wrong_status):
    plan = {"analysis_channels": ["Cz"], "required_results": {"status": ""},
            "required_evidence": {}, "interpretation_scope": "The processed signal cannot support the requested band inference."}
    result = {"status": wrong_status, "explanation": "The requested band was removed or is above Nyquist."}
    write_outputs(result, {}, tmp_path)
    wrong = check_outputs(plan, tmp_path)
    assert not wrong["passed"]
    assert not next(c["passed"] for c in wrong["checks"] if c["name"] == "status.interpretation_scope")
    write_outputs({**result, "status": "limited_inference"}, {}, tmp_path)
    assert check_outputs(plan, tmp_path)["passed"]


def test_limited_inference_checks_saved_and_printed_state_claims(tmp_path):
    plan = {"analysis_channels": ["Cz"], "required_results": {"status": ""},
            "required_evidence": {}, "interpretation_scope": "The EEG cannot determine brain state."}
    result = {"status": "limited_inference",
              "explanation": "The filtered EEG does not establish whether the participant was drowsy."}
    write_outputs(result, {}, tmp_path)
    report = "```json\n" + json.dumps(result) + "\n```"
    assert check_outputs(plan, tmp_path, report_text=report)["passed"]
    contradictory = "The participant was drowsy."
    for outside in (
            "\n" + contradictory,
            "\nWe cannot infer brain state, but " + contradictory,
            "\nThe EEG cannot determine drowsiness and it clearly shows alertness."):
        checks = check_outputs(plan, tmp_path, report_text=report + outside)
        assert not next(x["passed"] for x in checks["checks"] if x["name"] == "interpretation.report_text")
    for reasoning in (
            "The processed data proves the participant is drowsy.",
            "The EEG cannot tell whether the participant is drowsy and it clearly shows alertness.",
            "The EEG cannot establish drowsiness and the participant was clearly alert."):
        wrong = {**result, "explanation": reasoning}
        write_outputs(wrong, {}, tmp_path)
        checks = check_outputs(plan, tmp_path, report_text=json.dumps(wrong))
        assert not checks["passed"]
        assert {x["name"] for x in checks["checks"] if not x["passed"]} == {
            "interpretation.saved_explanation", "interpretation.final_explanation"}
    correct = {**result, "explanation": "The processed EEG is insufficient to infer drowsiness and alertness."}
    write_outputs(correct, {}, tmp_path)
    assert check_outputs(plan, tmp_path, report_text=json.dumps(correct))["passed"]


def test_band_ratios_use_half_open_bounds_and_ratio_of_sums(tmp_path):
    freqs = np.arange(0., 40.25, .25)
    psd = np.ones((2, len(freqs))) * 1e-12
    psd[0, freqs == 8.] = 60e-12
    psd[1, freqs == 13.] = 90e-12
    psd[1, freqs >= 13.] *= 4.
    bands = {"theta": {"band": [4., 8.], "upper_closed": False},
             "alpha": {"band": [8., 13.], "upper_closed": False},
             "beta": {"band": [13., 30.], "upper_closed": True}}
    powers = {}
    for name, definition in bands.items():
        low, high = definition["band"]
        mask = (freqs >= low) & ((freqs <= high) if definition["upper_closed"] else (freqs < high))
        powers[name] = trapezoid(psd[:, mask], freqs[mask], axis=-1)
    settings = {"bands": bands, "power_kind": "absolute", "aggregation": "mean_channel_power",
                "total_band": None, "ratios": [
                    {"numerator": "alpha", "denominator": "beta", "result_field": "abr"},
                    {"numerator": "theta", "denominator": "beta", "result_field": "tbr"}]}
    correct = {name: float(powers[band].sum() / powers["beta"].sum()) for name, band in [("abr", "alpha"), ("tbr", "theta")]}
    plan = {"analysis_channels": ["Fp1", "AF3"], "required_results": {"abr": "", "tbr": ""},
            "required_evidence": {"channels": "", "freqs": "", "psd": ""}, "band_power": settings,
            "numeric_tolerance": {"result": {"rtol": 1e-10, "atol": 1e-12}}}
    result = {"status": "computed", "explanation": "Approved half-open numerator bands.", **correct}
    evidence = {"channels": ["Fp1", "AF3"], "freqs": freqs, "psd": psd}
    write_outputs(result, evidence, tmp_path)
    assert check_outputs(plan, tmp_path)["passed"]
    inclusive = (freqs >= 8.) & (freqs <= 13.)
    wrong_abr = float(trapezoid(psd[:, inclusive], freqs[inclusive], axis=-1).sum() / powers["beta"].sum())
    assert not np.isclose(wrong_abr, correct["abr"])
    write_outputs({**result, "abr": wrong_abr}, evidence, tmp_path)
    assert not check_outputs(plan, tmp_path)["passed"]
    wrong_abr = float((powers["alpha"] / powers["beta"]).mean())
    assert not np.isclose(wrong_abr, correct["abr"])
    write_outputs({**result, "abr": wrong_abr}, evidence, tmp_path)
    assert not check_outputs(plan, tmp_path)["passed"]


def test_post_notch_residual_question_is_computed_not_unavailable(tmp_path):
    plan = {"analysis_channels": ["Cz"], "required_results": {"status": ""},
            "required_evidence": {}, "transformation": {"notch_hz": 50.},
            "interpretation_scope": "Describe the post-notch residual peak using the processed PSD. Do not infer original strength."}
    result = {"status": "computed", "explanation": "Only the processed residual peak is described."}
    write_outputs(result, {}, tmp_path)
    assert check_outputs(plan, tmp_path)["passed"]
    write_outputs({**result, "status": "limited_inference"}, {}, tmp_path)
    assert not check_outputs(plan, tmp_path)["passed"]
