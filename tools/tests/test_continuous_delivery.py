"""Regression checks for observed processing, unit, band and delivery failures."""
from pathlib import Path
import json
import runpy
import sys
import numpy as np
import pytest
import mne
from scipy.integrate import trapezoid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from check_analysis_outputs import check_outputs, write_outputs

prep = runpy.run_path(str(ROOT / "skills/eeg-preprocess/scripts/continuous.py"))
spectral = runpy.run_path(str(ROOT / "skills/eeg-spectral/scripts/continuous.py"))


@pytest.fixture
def raw():
    x = np.random.default_rng(17).normal(size=(3, 1600)) * 1e-6
    return mne.io.RawArray(x, mne.create_info(['F3', 'F4', 'Pz'], 200., 'eeg'), verbose=False)


def public_plan():
    return {'analysis_channels': ['F3', 'F4'], 'operations': [],
            'required_results': {'status': '', 'explanation': ''},
            'required_evidence': {'channels': '', 'freqs': '', 'psd': ''},
            'welch': {'segment_seconds': 3., 'window': 'hamming',
                      'overlap_fraction': .25, 'n_fft': 1024,
                      'detrend': 'constant', 'average': 'mean'},
            'numeric_tolerance': {'psd': {'rtol': 1e-10, 'atol': 1e-28},
                                  'signal': {'rtol': 1e-10, 'atol': 1e-18},
                                  'frequency_atol_hz': 1e-10}}


def test_explicit_empty_operations_preserve_input_and_do_not_authorize_fir(raw):
    original = raw.get_data().copy()
    selected = prep['prepare_continuous'](raw, analysis_channels=['F4', 'F3'], operations=[])
    np.testing.assert_array_equal(selected.get_data(), original[[1, 0]])
    np.testing.assert_array_equal(raw.get_data(), original)
    assert selected.ch_names == ['F4', 'F3']


def test_units_from_mne_and_external_arrays_are_converted_once(raw):
    np.testing.assert_array_equal(prep['data_in_volts'](raw), raw.get_data())
    np.testing.assert_allclose(prep['array_in_volts'](raw.get_data() * 1e6, input_unit='uV'), raw.get_data())
    with pytest.raises(ValueError, match='documented'):
        prep['array_in_volts'](raw.get_data(), input_unit='unknown')


def test_public_recompute_detects_unrequested_filter_and_double_scaling(raw, tmp_path):
    plan = public_plan()
    # An available configuration alone must not turn into a processing step.
    plan['fir'] = {'l_freq': 8., 'h_freq': 13.}
    selected = prep['prepare_continuous'](raw, analysis_channels=plan['analysis_channels'], operations=[])
    f, p = spectral['welch_from_plan'](prep['data_in_volts'](selected), 200., plan=plan['welch'])
    result = {'status': 'computed', 'explanation': 'Approved interval and channels.'}
    arrays = {'channels': selected.ch_names, 'freqs': f, 'psd': p}
    report = write_outputs(result, arrays, tmp_path)
    assert check_outputs(plan, tmp_path, raw_input=raw, final_result=report)['passed']
    converted = {**arrays, 'psd': p * 1e12, 'psd_unit': 'uV^2/Hz',
                 'processed': selected.get_data() * 1e6, 'signal_unit': 'uV',
                 'variance': selected.get_data().var(axis=-1) * 1e12, 'variance_unit': 'uV^2'}
    write_outputs(result, converted, tmp_path)
    assert check_outputs(plan, tmp_path, raw_input=raw)['passed']
    write_outputs(result, {**arrays, 'psd': p * 1e-12}, tmp_path)
    wrong_units = check_outputs(plan, tmp_path, raw_input=raw)
    assert not wrong_units['passed']
    assert not next(c['passed'] for c in wrong_units['checks'] if c['name'] == 'approved_psd.values')
    filtered = mne.filter.filter_data(selected.get_data(), 200., 8., 13., verbose=False)
    f2, p2 = spectral['welch_from_plan'](filtered, 200., plan=plan['welch'])
    write_outputs(result, {**arrays, 'freqs': f2, 'psd': p2}, tmp_path)
    assert not check_outputs(plan, tmp_path, raw_input=raw)['passed']
    missing_operations = {k: v for k, v in plan.items() if k != 'operations'}
    with pytest.raises(ValueError, match='approved ordered operations'):
        check_outputs(missing_operations, tmp_path, raw_input=raw)


def test_frequency_branches_do_not_mutate_their_common_input(raw):
    original = raw.get_data().copy()
    common = {'method': 'fir', 'fir_design': 'firwin', 'fir_window': 'hamming',
              'phase': 'zero', 'filter_length': 'auto', 'l_trans_bandwidth': 'auto',
              'h_trans_bandwidth': 'auto', 'pad': 'reflect_limited'}
    for low, high in [(8., 13.), (13., 30.)]:
        branch = prep['prepare_continuous'](raw, analysis_channels=raw.ch_names,
            operations=[{'operation': 'filter', 'parameters': {**common, 'l_freq': low, 'h_freq': high}}])
        expected = mne.filter.filter_data(original, 200., low, high, **common, verbose=False)
        np.testing.assert_allclose(branch.get_data(), expected, rtol=1e-12, atol=1e-24)
        np.testing.assert_array_equal(raw.get_data(), original)


def test_crop_and_resample_use_approved_interval_and_actual_subset(raw):
    out = prep['prepare_continuous'](raw, analysis_channels=['F4'], operations=[
        {'operation': 'crop', 'parameters': {'start_s': 1., 'stop_s': 3.}},
        {'operation': 'resample', 'parameters': {'sfreq': 100., 'npad': 'auto'}}])
    assert out.ch_names == ['F4'] and out.n_times == 200 and out.info['sfreq'] == 100.
    assert raw.n_times == 1600


def test_personalized_power_distinguishes_shared_and_per_channel_centers(tmp_path):
    f = np.arange(0, 20.25, .25)
    p = np.array([1 + 8 * np.exp(-(f - 9.) ** 2), 2 + 5 * np.exp(-(f - 13.) ** 2)]) * 1e-12
    settings = {'search_band': [8., 13.], 'offsets': [-2., 2.], 'total_band': [.5, 19.],
                'center_mode': 'mean_peak', 'upper_closed': True, 'total_upper_closed': True}
    common = spectral['personalized_alpha_power'](p, f, **settings)
    separate = spectral['personalized_alpha_power'](p, f, **{**settings, 'center_mode': 'per_channel_peak'})
    np.testing.assert_array_equal(common['band_centers_hz'], [11., 11.])
    band = (f >= 9.) & (f <= 13.); total = (f >= .5) & (f <= 19.)
    expected = trapezoid(p[:, band], f[band], axis=-1) / trapezoid(p[:, total], f[total], axis=-1)
    np.testing.assert_allclose(common['relative_power_per_channel'], expected)
    assert not np.allclose(common['relative_power_per_channel'], separate['relative_power_per_channel'])
    plan = {'analysis_channels': ['F3', 'F4'], 'required_results': {'peak': '', 'percent': ''},
            'required_evidence': {'channels': '', 'freqs': '', 'psd': ''},
            'personalized_alpha': {**settings, 'mean_peak_result': 'peak', 'mean_percent_result': 'percent'},
            'numeric_tolerance': {'result': {'rtol': 1e-12, 'atol': 1e-15}}}
    result = {'status': 'computed', 'explanation': 'Common band centered on the mean peak.',
              'peak': common['mean_peak_hz'], 'percent': 100 * expected.mean()}
    evidence = {'channels': ['F3', 'F4'], 'freqs': f, 'psd': p}
    write_outputs(result, evidence, tmp_path)
    assert check_outputs(plan, tmp_path)['passed']
    write_outputs({**result, 'percent': expected.mean(), 'percent_unit': 'fraction'}, evidence, tmp_path)
    assert check_outputs(plan, tmp_path)['passed']
    write_outputs({**result, 'percent': 100 * separate['relative_power_per_channel'].mean()}, evidence, tmp_path)
    assert not check_outputs(plan, tmp_path)['passed']


def test_saved_and_final_values_use_one_computation_and_reject_mismatch(tmp_path):
    result = {'status': 'computed', 'explanation': 'Measured data.', 'amplitude': np.float64(1.234567891)}
    report = write_outputs(result, {'channels': np.array(['F3'], dtype=object)}, tmp_path)
    plan = {'analysis_channels': ['F3'], 'required_results': {'amplitude': ''},
            'required_evidence': {'channels': ''}}
    assert check_outputs(plan, tmp_path, final_result=report)['passed']
    assert not check_outputs(plan, tmp_path, final_result={**report, 'amplitude': 1.23})['passed']
    with np.load(tmp_path / 'analysis_evidence.npz', allow_pickle=False) as archive:
        assert archive['channels'].tolist() == ['F3']
    with pytest.raises(ValueError, match='not objects'):
        write_outputs(result, {'psd': np.array([{'invalid': 1}], dtype=object)}, tmp_path)


def test_edf_export_and_self_check_reopen_actual_subset(raw, tmp_path):
    pytest.importorskip('edfio')
    destination = tmp_path / 'file_check' / 'requested.edf'
    # The helper must select two channels even when given all three scalp channels.
    prep['export_checked_edf'](raw, destination, analysis_channels=['F3', 'F4'],
        sfreq=200., n_samples=1600)
    plan = {'analysis_channels': ['F3', 'F4'], 'required_results': {}, 'required_evidence': {},
            'output_filename': 'requested.edf', 'output_sfreq_hz': 200., 'output_n_samples': 1600}
    write_outputs({'status': 'computed', 'explanation': 'The selected pair was exported.'}, {}, tmp_path)
    assert check_outputs(plan, tmp_path)['passed']
    raw.export(destination, fmt='edf', overwrite=True, verbose=False)
    assert not check_outputs(plan, tmp_path)['passed']
    with pytest.raises(ValueError, match='sample count'):
        prep['export_checked_edf'](raw, destination, analysis_channels=['F3'], sfreq=200., n_samples=1599)


def test_dominant_band_is_reported_and_checked_against_all_candidates(tmp_path):
    from run_continuous_plan import run_plan
    sf = 100.
    t = np.arange(800) / sf
    signal = (5 * np.sin(2*np.pi*2*t) + np.sin(2*np.pi*10*t)) * 1e-6
    raw = mne.io.RawArray(signal[None], mne.create_info(["Cz"], sf, "eeg"), verbose=False)
    plan = public_plan()
    plan.update(analysis_channels=["Cz"], required_evidence=[],
                band_power={"bands": {"delta":{"band":[1.,4.],"upper_closed":False},
                                      "alpha":{"band":[8.,13.],"upper_closed":True}},
                            "power_kind":"absolute","aggregation":"mean_channel_power",
                            "total_band":None,"dominant_result":"dominant_band"})
    plan["required_results"]["dominant_band"] = ""
    result, checked = run_plan(plan, raw, tmp_path)
    assert checked["passed"] and checked["coverage"]["band_power_recomputed"]
    assert result["dominant_band"] == "delta" and "The dominant band is delta" in result["explanation"]
    assert set(result["band_power_definition"]["values"]) == {"delta","alpha"}
    values = result["band_power_definition"]["values"]
    previous_output = ("1 channels, 800 output samples at 100.0 Hz; approved operations in recorded order. "
                       "The dominant band is delta. absolute power, mean_channel_power: "
                       + json.dumps(values) + ".")
    assert result["explanation"] == previous_output
    with np.load(tmp_path / "analysis_evidence.npz") as archive:
        evidence = dict(archive)
    equivalent = {**result, "explanation": "The delta band has the greatest measured power among the candidates."}
    write_outputs(equivalent, evidence, tmp_path)
    report = "The highest power was in the delta band.\n```json\n" + json.dumps(equivalent) + "\n```"
    assert check_outputs(plan, tmp_path, raw_input=raw, report_text=report)["passed"]
    write_outputs(result, evidence, tmp_path)
    wrong = {**result, "explanation": "Alpha had the greatest power."}
    assert not check_outputs(plan, tmp_path, report_text=json.dumps(wrong))["passed"]
    checked = check_outputs(plan, tmp_path, raw_input=raw, final_result=wrong)
    assert not checked["passed"]
    report = result["explanation"] + "\n```json\n" + json.dumps(result) + "\n```"
    assert check_outputs(plan, tmp_path, final_result=result, report_text=report)["passed"]
    assert not check_outputs(plan, tmp_path, final_result=result,
                             report_text=report + "\nAlpha had the greatest power.")["passed"]
    (tmp_path/"result.json").write_text(json.dumps(wrong), encoding="utf-8")
    assert not check_outputs(plan, tmp_path, raw_input=raw, final_result=wrong)["passed"]
    (tmp_path/"result.json").write_text(json.dumps({**result, "dominant_band":"alpha"}), encoding="utf-8")
    assert not check_outputs(plan, tmp_path, raw_input=raw)["passed"]
    write_outputs(result, {"channels":["Cz"]}, tmp_path)
    incomplete = check_outputs(plan, tmp_path, raw_input=raw)
    assert not incomplete["passed"] and not incomplete["coverage"]["band_power_recomputed"]


def test_personalized_peak_runs_from_public_plan_and_checks_saved_peaks(tmp_path):
    from run_continuous_plan import run_plan
    sf = 128.
    t = np.arange(1024) / sf
    data = np.array([np.sin(2*np.pi*9*t), np.sin(2*np.pi*11*t)]) * 1e-6
    raw = mne.io.RawArray(data, mne.create_info(["O1","O2"], sf, "eeg"), verbose=False)
    plan = public_plan()
    plan.update(analysis_channels=raw.ch_names, personalized_alpha={
        "search_band":[8.,13.], "offsets":[-2.,2.], "total_band":[.5,45.],
        "center_mode":"mean_peak", "upper_closed":True, "total_upper_closed":True,
        "mean_peak_result":"apf", "mean_percent_result":"percent"})
    plan["numeric_tolerance"]["result"] = {"rtol":1e-9,"atol":1e-12}
    plan["welch"].update(segment_seconds=4., n_fft=None)
    plan["required_results"].update(apf="",percent="")
    result, checked = run_plan(plan, raw, tmp_path)
    assert checked["passed"] and checked["coverage"]["personalized_power_recomputed"]
    assert result["apf"] == 10. and result["percent"] == pytest.approx(100., abs=1e-4)
    with np.load(tmp_path/"analysis_evidence.npz") as saved:
        evidence = dict(saved)
    np.testing.assert_array_equal(evidence["peaks_hz"], [9.,11.])
    np.testing.assert_array_equal(evidence["band_centers_hz"], [10.,10.])
    write_outputs(result, {**evidence, "peaks_hz": [11.,9.]}, tmp_path)
    assert not check_outputs(plan, tmp_path, raw_input=raw)["passed"]


def test_named_site_requires_requested_electrode_or_explicit_substitute(tmp_path):
    from run_continuous_plan import run_plan
    raw = mne.io.RawArray(np.zeros((1,1600)), mne.create_info(["EEG Fz-LE"], 200., "eeg"), verbose=False)
    plan = public_plan()
    plan.update(requested_channel="Fpz", analysis_channels=raw.ch_names)
    missing, verified = run_plan(plan, raw, tmp_path/"no-proxy")
    assert verified["passed"] and missing["status"] == "unavailable"
    assert "Fpz" in missing["explanation"] and missing["explanation"].endswith("was not used.")
    write_outputs({"status":"computed","explanation":"Used Fz"}, {}, tmp_path/"wrong")
    assert not check_outputs(plan, tmp_path/"wrong", raw_input=raw)["passed"]
    proxy, verified = run_plan({**plan, "channel_substitutions":{"Fpz":"EEG Fz-LE"}},
                                raw, tmp_path/"approved")
    assert verified["passed"] and proxy["status"] == "computed"
    assert "results apply to EEG Fz-LE" in proxy["explanation"]
    for requested, label in [("Fz","EEG Fz-LE"),("C3-A2","C3-M2")]:
        from check_analysis_outputs import input_unavailability
        assert input_unavailability({"requested_channel":requested,"analysis_channels":[label],
                                     "channel_mapping_source":"Study electrode map"}) is None


def test_edf_runner_uses_half_open_count_and_real_reference_contributors(raw, tmp_path):
    from run_continuous_plan import run_plan
    pytest.importorskip("edfio")
    channels = ["F3", "F4"]
    plan = {"analysis_channels":channels,"eeg_channels":channels,"channel_mapping_source":"Study channel list",
            "operations":[{"operation":"crop","parameters":{"start_s":0.,"stop_s":4.}},
                          {"operation":"average_reference","parameters":{"projection":False}}],
            "output_filename":"study.edf", "required_results":["status","explanation","file_path"],
            "output_sfreq_hz":200., "output_n_samples":800, "required_evidence":[], "numeric_tolerance":{},
            "welch":{}}
    out = tmp_path/"run"
    result, verified = run_plan(plan, raw, out)
    assert verified["passed"] and result["file_path"] == "file_check/study.edf"
    with mne.io.read_raw_edf(out/result["file_path"], verbose=False) as saved:
        assert saved.ch_names == channels and saved.n_times == 800
        original = raw.get_data(picks=channels, stop=800)
        np.testing.assert_allclose(saved.get_data(), original - original.mean(0), rtol=0, atol=3e-10)
    unchecked = raw.copy().pick(channels).crop(tmin=0, tmax=799/200.)
    unchecked.export(out / result["file_path"], fmt="edf", overwrite=True, verbose=False)
    checks = check_outputs(plan, out, raw_input=raw)
    assert not checks["passed"] and any(c["name"] == "edf.waveform" and not c["passed"] for c in checks["checks"])
    checks = check_outputs({**plan, "output_n_samples":801}, out, raw_input=raw)
    assert not checks["passed"] and any(c["name"]=="edf.n_samples" and not c["passed"] for c in checks["checks"])
    with pytest.raises(ValueError, match="outside the documented"):
        run_plan({**plan, "analysis_channels":raw.ch_names}, raw, tmp_path/"wrong-map")
    assert not (tmp_path/"wrong-map/FINAL_SUBMISSION.md").exists()
    reserve = tmp_path/"existing/file_check/study.edf"
    reserve.parent.mkdir(parents=True)
    reserve.write_bytes(b"previous delivery")
    with pytest.raises(FileExistsError):
        run_plan(plan, raw, reserve.parent.parent)
    assert reserve.read_bytes() == b"previous delivery" and not (reserve.parent.parent/"execution.json").exists()


def test_welch_evidence_accepts_contiguous_crops_and_rejects_missing_bins(raw, tmp_path):
    from run_continuous_plan import run_plan

    plan = public_plan()
    plan["required_frequency_coverage_hz"] = [1., 40.]
    result, checked = run_plan(plan, raw, tmp_path)
    assert checked["passed"]
    with np.load(tmp_path / "analysis_evidence.npz") as store:
        original = dict(store)
    for kept, expected in [(slice(4, 210), True), (slice(4, 210, 2), False)]:
        subset = {**original, "freqs": original["freqs"][kept], "psd": original["psd"][:, kept]}
        write_outputs(result, subset, tmp_path)
        for source in (raw, None):
            checked = check_outputs(plan, tmp_path, raw_input=source, final_result=result)
            assert checked["passed"] is expected, checked
        structural = {key: value for key, value in plan.items() if key != "numeric_tolerance"}
        structural["welch"] = {"n_fft": plan["welch"]["n_fft"]}
        assert check_outputs(structural,tmp_path)["passed"] is expected
