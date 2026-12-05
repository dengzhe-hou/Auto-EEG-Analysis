"""Installed recipe delivery uses the public worker and writes completion last."""
import json
from pathlib import Path
import sys

import pytest

from test_run_erp_plan import plan, synthetic_inputs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import run_recipe


def test_shipped_recipe_examples_cover_every_entry():
    files = sorted((ROOT / "recipes").glob("*/plan.example.json"))
    assert {path.parent.name for path in files} == set(run_recipe.METHODS)
    for path in files:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        assert config["recipe"] == path.parent.name
        assert config["method"] in run_recipe.METHODS[path.parent.name]


def test_recipe_runs_checked_erp_and_retains_reviewable_artifacts(tmp_path, monkeypatch, plan):
    root, _, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    filename = tmp_path / "approved.json"
    filename.write_text(json.dumps({"recipe": "p300-oddball", "method": "erp-core",
                                    "internal_atol_uv": 1e-9, "analysis_plan": plan}), encoding="utf-8")
    output = tmp_path / "run"
    receipt_path = run_recipe.run_recipe("p300-oddball", filename, root, output)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    assert receipt["method"] == "erp-core"
    result = json.loads((output / receipt["result"]).read_text(encoding="utf-8-sig"))
    assert result["n_trials_plus"] == result["n_trials_minus"] == 2
    assert (output / "analysis/FINAL_SUBMISSION.md").is_file()
    assert Path(output / receipt["evidence"]).is_file()
    replay = output / receipt["replay_script"]
    assert replay.name == "replay_recipe.py"
    assert replay.read_bytes() == (ROOT / "tools/recipe_methods" / replay.name).read_bytes()
    assert {Path(path).suffix for path in receipt["figures"]} == {".svg", ".pdf", ".png"}
    assert all((output / path).stat().st_size for path in receipt["figures"])
    with pytest.raises(FileExistsError):
        run_recipe.run_recipe("p300-oddball", filename, root, output)


def test_reject_conflicting_recipe_or_method_before_creating_output(tmp_path):
    filename = tmp_path / "approved.json"
    filename.write_text(json.dumps({"recipe": "n170-faces", "method": "fast"}), encoding="utf-8")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="approve the matching recipe and method"):
        run_recipe.run_recipe("p300-oddball", filename, tmp_path, output)
    assert not output.exists()


def test_fast_figure_reads_the_approved_roi_from_saved_evidence(tmp_path):
    import matplotlib.pyplot as plt
    import numpy as np
    from recipe_methods.figures import fast_waveform

    evidence = tmp_path / "GROUP_INPUTS.npz"
    times = np.array([0.0, 0.16, 0.2, 0.35])
    values = np.array([[1, 1, 1, 1], [10, 20, 40, 80], [100, 100, 100, 100]]) * 1e-6
    np.savez(evidence, times_s=times, channels=["P7", "P8", "PO8"], face_minus_object=values[None])
    fig = fast_waveform(evidence, "face_minus_object", ["P8"], [0.16, 0.2])
    try:
        curve, = [line for line in fig.axes[0].lines if len(line.get_xdata()) == len(times)]
        np.testing.assert_array_equal(curve.get_xdata(), 1000 * times)
        np.testing.assert_allclose(curve.get_ydata(), [10, 20, 40, 80])
    finally:
        plt.close(fig)


def test_lemon_reads_published_names_with_older_header_references(tmp_path):
    import numpy as np
    from recipe_methods.resting.resting_native_blocks import lemon_blocks

    pybv = pytest.importorskip("pybv")
    expected = np.array([[0.5, 1.0, 1.5], [-0.5, -1.0, -1.5]]) * 1e-6
    pybv.write_brainvision(data=expected, sfreq=250.0, ch_names=["FP1", "O1"],
                          fname_base="acquisition", folder_out=tmp_path)
    for suffix in (".vhdr", ".vmrk", ".eeg"):
        (tmp_path / f"acquisition{suffix}").rename(tmp_path / f"sub-001{suffix}")
    header = tmp_path / "sub-001.vhdr"
    source = header.read_bytes()
    case = {
        "signal": header,
        "channels": ["FP1", "O1"],
        "native_blocks": {"recording_rate_hz": 250.0, "recording_samples": 3,
                          "blocks": [{"state": "eyes_closed", "start_sample": 0, "stop_sample_exclusive": 3}]},
    }
    [(raw, _)] = lemon_blocks(case, ("eyes_closed",))["eyes_closed"]
    np.testing.assert_allclose(raw.get_data(), expected, atol=1e-12, rtol=0)
    assert header.read_bytes() == source
