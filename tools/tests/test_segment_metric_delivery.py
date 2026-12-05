"""Regression checks for the observed SampEn template and ranked-label failures."""
import json
from pathlib import Path
import sys

import mne
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from run_continuous_plan import run_plan
from check_analysis_outputs import check_outputs, write_outputs


def approved(route, channels):
    plan = {"analysis_channels": channels, "operations": [],
            "required_results": ["status", "explanation"],
            "required_evidence": ["channels"],
            "numeric_tolerance": {"signal": {"rtol": 0., "atol": 1e-20},
                                  "result": {"rtol": 1e-12, "atol": 1e-12},
                                  "variance": {"rtol": 1e-12, "atol": 1e-28}},
            # Retained generic spectral settings must not override an explicit route.
            "welch": {}}
    if route == "sample_entropy":
        plan[route] = {"m": 2, "r_fraction": .2, "closed": True,
                       "template_positions": "shared_N_minus_m",
                       "aggregation": "mean", "result_field": "sampen_mean"}
        plan["required_results"].append("sampen_mean")
        plan["required_evidence"] += ["segment", "channel_entropy"]
    else:
        plan[route] = {"ddof": 0, "top_k": 3, "ranking": "value_desc_label_asc",
                       "result_field": "top_channels"}
        plan["required_results"].append("top_channels")
        plan["required_evidence"] += ["processed", "variance"]
    return plan


def raw_from(data, channels):
    return mne.io.RawArray(data, mne.create_info(channels, 100., "eeg"), verbose=False)


def entropy_by_pairs(x, *, wrong_positions=False):
    m = 2
    r = .2 * np.std(x, ddof=0)
    counts = []
    for width in (m, m + 1):
        n = len(x) - (width if wrong_positions else m)
        counts.append(sum(np.max(np.abs(x[i:i+width] - x[j:j+width])) <= r
                          for i in range(n) for j in range(i+1, n)))
    return -np.log(counts[1] / counts[0])


@pytest.fixture
def entropy_raw():
    rng = np.random.default_rng(42)
    values = np.tile([0., 1., 0., 0., 1., 1., 0.], 18)
    data = np.array([values, np.roll(values, 2)]) * 1e-6
    data += rng.normal(0., 1e-9, data.shape)
    return raw_from(data, ["EEG O1-LE", "EEG O2-LE"])


def test_sampen_runner_matches_independent_pair_count_and_preserves_input(entropy_raw, tmp_path):
    before = entropy_raw.get_data().copy()
    plan = approved("sample_entropy", entropy_raw.ch_names)
    result, checked = run_plan(plan, entropy_raw, tmp_path)
    expected = np.array([entropy_by_pairs(x) for x in before])
    assert result["sampen_mean"] == pytest.approx(expected.mean(), abs=1e-12)
    assert checked["passed"] and checked["coverage"]["sample_entropy_recomputed"]
    np.testing.assert_array_equal(entropy_raw.get_data(), before)
    with np.load(tmp_path / "analysis_evidence.npz") as evidence:
        np.testing.assert_allclose(evidence["channel_entropy"], expected, rtol=1e-12)
    assert all(c["templates"] == before.shape[1] - 2 for c in result["sample_entropy_counts"])
    assert (tmp_path / "executed-source/skills/eeg-complexity/scripts/sample_entropy.py").exists()


def test_sampen_check_rejects_the_observed_n_minus_width_counter(entropy_raw, tmp_path):
    plan = approved("sample_entropy", entropy_raw.ch_names)
    data = entropy_raw.get_data()
    wrong = np.array([entropy_by_pairs(x, wrong_positions=True) for x in data])
    right = np.array([entropy_by_pairs(x) for x in data])
    assert not np.allclose(wrong, right, rtol=1e-12, atol=1e-12)
    write_outputs({"status": "computed", "explanation": "Observed counter regression.",
                   "sampen_mean": float(wrong.mean())},
                  {"channels": entropy_raw.ch_names, "segment": data, "channel_entropy": wrong},
                  tmp_path)
    checked = check_outputs(plan, tmp_path, raw_input=entropy_raw)
    failed = [row["name"] for row in checked["checks"] if not row["passed"]]
    assert "derived.channel_entropy" in failed and "derived.sampen_mean" in failed


def test_undefined_sampen_is_null_without_dropping_channels(tmp_path):
    raw = raw_from(np.array([np.arange(20), np.tile([0, 1], 10)]) * 1e-6,
                   ["EEG O1", "EEG O2"])
    plan = approved("sample_entropy", raw.ch_names)
    plan["sample_entropy"]["r_fraction"] = 0.
    result, checked = run_plan(plan, raw, tmp_path)
    assert result["sampen_mean"] is None and checked["passed"]
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8-sig"))["sampen_mean"] is None
    with np.load(tmp_path / "analysis_evidence.npz") as evidence:
        assert np.isnan(evidence["channel_entropy"][0])
        assert np.isfinite(evidence["channel_entropy"][1])


@pytest.fixture
def variance_raw():
    base = np.array([-1., 1., -1., 1.]) * 1e-6
    return raw_from(np.array([base, 2 * base, 2 * base]),
                    ["EEG Pz", "EEG F7", "EEG Fp2"])


def test_variance_route_uses_full_labels_and_lexical_ties(variance_raw, tmp_path):
    original = variance_raw.get_data().copy()
    plan = approved("channel_variance", variance_raw.ch_names)
    result, checked = run_plan(plan, variance_raw, tmp_path)
    assert result["top_channels"] == ["EEG F7", "EEG Fp2", "EEG Pz"]
    assert checked["passed"] and checked["coverage"]["channel_variance_rank_recomputed"]
    with np.load(tmp_path / "analysis_evidence.npz") as evidence:
        np.testing.assert_allclose(evidence["variance"], [1e-12, 4e-12, 4e-12], rtol=1e-12)
    np.testing.assert_array_equal(variance_raw.get_data(), original)


def test_check_rejects_short_ranked_names_even_with_correct_evidence(variance_raw, tmp_path):
    plan = approved("channel_variance", variance_raw.ch_names)
    result, _ = run_plan(plan, variance_raw, tmp_path)
    result["top_channels"] = ["F7", "Fp2", "Pz"]
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    checked = check_outputs(plan, tmp_path, raw_input=variance_raw)
    assert not checked["passed"]
    assert any(row["name"] == "derived.top_channels" and not row["passed"]
               for row in checked["checks"])


def test_variance_checks_ranked_rows_against_recording_map(tmp_path):
    names = ["EEG Cz-LE", "EEG Pz-LE", "EEG O2-LE", "EEG 23A-23R"]
    values = np.array([1., 2., 3., 100.])[:, None] * np.array([1., -1., 1., -1.]) * 1e-6
    raw = raw_from(values, names)  # EDF-like reader tags all four signals as EEG.
    plan = approved("channel_variance", names[:3])
    plan.update(eeg_channels=names[:3], channel_mapping_source="Acquisition channel table")
    result, verified = run_plan(plan, raw, tmp_path / "clean")
    assert result["top_channels"] == names[2::-1]
    scope = result["analysis_metadata"]["ranking_channel_check"]
    assert scope["eeg_channels"] == names[:3] and scope["excluded_channels"] == names[3:]
    assert verified["passed"] and verified["coverage"]["ranking_channel_scope_checked_on_raw"]
    assert (tmp_path / "clean/executed-source/skills/eeg-preprocess/scripts/check_channels.py").is_file()

    plan["analysis_channels"] = names
    with pytest.raises(ValueError, match="outside the documented.*23A-23R"):
        run_plan(plan, raw, tmp_path / "wrong")
    assert not (tmp_path / "wrong/FINAL_SUBMISSION.md").exists()
    archived = tmp_path / "archived"
    write_outputs({"status": "computed", "explanation": "All four imported rows.",
                   "top_channels": names[:0:-1]},
                  {"channels": names, "processed": values, "variance": values.var(axis=-1)}, archived)
    for source in (raw, None):
        checked = check_outputs(plan, archived, raw_input=source)
        assert not checked["passed"]
        assert any(x["name"] == "ranking.channel_scope" and "23A-23R" in x["detail"]
                   for x in checked["checks"] if not x["passed"])


def test_variance_respects_subset_of_documented_scalp_channels(variance_raw, tmp_path):
    plan = approved("channel_variance", ["EEG Pz", "EEG F7"])
    plan["channel_variance"]["top_k"] = 2
    plan.update(eeg_channels=list(variance_raw.ch_names), channel_mapping_source="Acquisition map")
    result, checks = run_plan(plan, variance_raw, tmp_path)
    assert result["top_channels"] == ["EEG F7", "EEG Pz"] and checks["passed"]
    plan["required_evidence"] = []
    checked = check_outputs(plan, tmp_path)
    assert checked["passed"] and checked["coverage"]["channel_variance_rank_recomputed"]
    assert not checked["coverage"]["ranking_channel_scope_checked_on_raw"]
    assert result["analysis_metadata"]["ranking_channel_check"]["excluded_channels"] == ["EEG Fp2"]
