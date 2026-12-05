"""Regressions for actual missing-input, inference and skipped-source failures."""
import json
from pathlib import Path
import sys

import mne
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import run_continuous_plan as runner
from check_analysis_outputs import check_outputs, write_outputs


@pytest.fixture
def raw():
    t = np.arange(2000) / 200.
    x = np.array([np.sin(2*np.pi*10*t) + 2*np.sin(2*np.pi*25*t) + .3*np.sin(2*np.pi*50*t),
                  3*np.sin(2*np.pi*10*t) + np.sin(2*np.pi*25*t) + np.sin(2*np.pi*50*t)]) * 1e-6
    return mne.io.RawArray(x, mne.create_info(['Cz', 'Pz'], 200., 'eeg'), verbose=False)


def plan():
    return {'analysis_channels': ['Cz', 'Pz'], 'operations': [],
        'required_results': {'status': '', 'explanation': ''},
        'required_evidence': {'channels': '', 'freqs': '', 'psd': ''},
        'welch': {'segment_seconds': 4., 'window': 'hamming', 'overlap_fraction': .5,
                  'n_fft': 'n_per_seg', 'detrend': 'constant', 'average': 'mean'},
        'numeric_tolerance': {'psd': {'rtol': 1e-4, 'atol': 1e-18},
                              'result': {'rtol': 1e-4, 'atol': 1e-6},
                              'frequency_atol_hz': 1e-6}}


def fir():
    return dict(method='fir', fir_design='firwin', fir_window='hamming', phase='zero',
                filter_length='auto', pad='reflect_limited')


def roi_plan():
    p = plan()
    p['roi_channels'] = {'frontal': ['Cz'], 'occipital': ['Pz']}
    p['roi_power_contrast'] = {'plus_roi': 'frontal', 'minus_roi': 'occipital',
        'band': {'band': [8., 13.], 'upper_closed': True},
        'total_band': {'band': [.5, 45.], 'upper_closed': True},
        'scale': 100., 'difference_result': 'alpha_ratio_diff',
        'equal_below': .5, 'label_result': 'stronger_region',
        'plus_label': 'frontal', 'minus_label': 'occipital', 'equal_label': 'equal'}
    p['required_results'].update(alpha_ratio_diff='', stronger_region='')
    return p


def scipy_psd(data):
    return welch(data, fs=200., window='hamming', nperseg=800, noverlap=400,
                 nfft=800, detrend='constant', average='mean', axis=-1)


def relative_difference(freqs, psd):
    alpha = (freqs >= 8.) & (freqs <= 13.)
    total = (freqs >= .5) & (freqs <= 45.)
    ratios = trapezoid(psd[:, alpha], freqs[alpha], axis=-1) / trapezoid(psd[:, total], freqs[total], axis=-1)
    return 100 * (ratios[0] - ratios[1])


@pytest.mark.parametrize('missing', ['unresolved', 'absent', 'roi', 'interval'])
def test_missing_input_is_saved_without_substitution_or_numeric_invention(raw, tmp_path, missing):
    p = plan()
    if missing == 'unresolved':
        p['analysis_channels'] = [None, 'Cz']
        p['requested_channels'] = ['LOC-A2', 'Cz']
    elif missing == 'absent':
        p['analysis_channels'] = ['Oz']
    elif missing == 'roi':
        p['roi_channels'] = {'frontal': [], 'occipital': ['Pz']}
    else:
        p['requested_interval_s'] = [10000., 10060.]
        p['operations'] = [{'operation': 'crop', 'parameters': {'start_s': 10000., 'stop_s': 10060.}}]
    p['required_results']['amplitude'] = ''
    before = raw.get_data().copy()
    result, checked = runner.run_plan(p, raw, tmp_path)
    assert result['status'] == 'unavailable' and 'amplitude' not in result
    assert checked['passed']
    assert json.loads((tmp_path / 'result.json').read_text(encoding="utf-8-sig")) == result
    assert json.loads((tmp_path / 'FINAL_SUBMISSION.md').read_text(encoding="utf-8-sig")) == result
    assert not checked['coverage']['approved_processing_recomputed']
    np.testing.assert_array_equal(raw.get_data(), before)
    write_outputs({'status': 'computed', 'explanation': 'Incorrectly substituted available input.'}, {}, tmp_path)
    rejected = check_outputs(p, tmp_path, raw_input=raw)
    assert not rejected['passed']
    assert not next(c['passed'] for c in rejected['checks'] if c['name'] == 'status.input_availability')


@pytest.mark.parametrize('processing', ['filter', 'resample'])
def test_processed_inference_limit_preserves_actual_psd_and_limited_status(raw, tmp_path, processing):
    p = plan()
    p['interpretation_scope'] = 'Removed or unobservable activity cannot support brain-state inference.'
    if processing == 'filter':
        p['operations'] = [{'operation': 'filter', 'parameters': {**fir(), 'l_freq': .5, 'h_freq': 4.}}]
    else:
        p['operations'] = [{'operation': 'resample', 'parameters': {'sfreq': 50.}}]
        p['required_frequency_coverage_hz'] = [.5, 25.]
    result, checked = runner.run_plan(p, raw, tmp_path)
    assert result['status'] == 'limited_inference'
    assert 'alpha_beta_ratio' not in result and 'attentional_engagement' not in result
    assert checked['passed'] and checked['coverage']['approved_processing_recomputed']
    with np.load(tmp_path / 'analysis_evidence.npz', allow_pickle=False) as archive:
        assert archive['psd'].shape[0] == 2
        assert archive['freqs'][-1] == (25. if processing == 'resample' else 100.)


def test_roi_result_matches_independent_scipy_without_unrequested_filter(raw, tmp_path):
    p = roi_plan()
    before = raw.get_data().copy()
    result, checked = runner.run_plan(p, raw, tmp_path)
    freqs, psd = scipy_psd(before)
    assert result['alpha_ratio_diff'] == pytest.approx(relative_difference(freqs, psd), abs=1e-10)
    assert result['stronger_region'] == 'occipital'
    assert result['analysis_metadata']['processing_steps'] == []
    assert checked['passed'] and checked['coverage']['approved_processing_recomputed']
    assert checked['coverage']['roi_power_contrast_recomputed']
    np.testing.assert_array_equal(raw.get_data(), before)
    np.savez(tmp_path / 'analysis_evidence.npz', channels=p['analysis_channels'])
    partial = check_outputs({**p, 'required_evidence': []}, tmp_path, raw_input=raw)
    assert not partial['passed'] and not partial['coverage']['roi_power_contrast_recomputed']
    assert any(c['name'] == 'spectral.psd_saved' and not c['passed'] for c in partial['checks'])


def test_source_check_rejects_added_filter_even_when_saved_scalar_matches_its_psd(raw, tmp_path):
    p = roi_plan()
    altered = raw.copy().filter(.5, 45., **fir(), verbose=False)
    freqs, psd = scipy_psd(altered.get_data())
    result = {'status': 'computed', 'explanation': 'Added an unapproved filter.',
              'alpha_ratio_diff': relative_difference(freqs, psd), 'stronger_region': 'occipital'}
    report = write_outputs(result, {'channels': raw.ch_names, 'freqs': freqs, 'psd': psd}, tmp_path)
    rejected = check_outputs(p, tmp_path, raw_input=raw, final_result=report)
    assert not rejected['passed']
    assert not next(c['passed'] for c in rejected['checks'] if c['name'] == 'approved_psd.values')
    assert next(c['passed'] for c in rejected['checks'] if c['name'] == 'derived.alpha_ratio_diff')


def test_before_after_notch_is_saved_and_checked_in_one_execution(raw, tmp_path):
    p = plan()
    p['analysis_channels'] = ['Cz']
    notch = {'operation': 'notch_filter', 'parameters': {**fir(), 'freqs': 50., 'notch_widths': None, 'trans_bandwidth': 1.}}
    p['comparison_branches'] = {'before': [], 'after': [notch]}
    p['power_comparison'] = {'before_branch': 'before', 'after_branch': 'after',
        'before_psd_key': 'psd_before', 'after_psd_key': 'psd_after',
        'band': {'band': [49., 51.], 'upper_closed': True}, 'aggregation': 'mean_channel_power',
        'ratio_result': 'suppression_ratio', 'decision_result': 'suppressed', 'below_threshold': .5}
    p['required_results'].update(suppression_ratio='', suppressed='')
    p['required_evidence'] = {'channels': '', 'freqs': '', 'psd_before': '', 'psd_after': ''}
    before = raw.get_data().copy()
    result, checked = runner.run_plan(p, raw, tmp_path)
    filtered = raw.copy().pick(['Cz']).notch_filter(50., notch_widths=None, trans_bandwidth=1., **fir(), verbose=False)
    freqs, first = scipy_psd(before[:1])
    _, after = scipy_psd(filtered.get_data())
    band = (freqs >= 49.) & (freqs <= 51.)
    expected = float((trapezoid(after[:, band], freqs[band], axis=-1) / trapezoid(first[:, band], freqs[band], axis=-1))[0])
    assert result['suppression_ratio'] == pytest.approx(expected, abs=1e-10)
    assert result['suppressed'] == (expected < .5)
    assert checked['passed'] and checked['coverage']['comparison_branches_recomputed'] == ['before', 'after']
    assert json.loads((tmp_path / 'FINAL_SUBMISSION.md').read_text(encoding="utf-8-sig")) == result
    np.testing.assert_array_equal(raw.get_data(), before)


def test_failed_self_check_retains_data_but_never_writes_completed_submission(raw, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'check_outputs', lambda *a, **k: {'passed': False, 'checks': []})
    with pytest.raises(ValueError, match='Delivery check failed'):
        runner.run_plan(roi_plan(), raw, tmp_path)
    assert (tmp_path / 'result.json').exists() and (tmp_path / 'SELF_CHECK.json').exists()
    assert not (tmp_path / 'FINAL_SUBMISSION.md').exists()
    assert json.loads((tmp_path / 'execution.json').read_text(encoding="utf-8-sig"))['status'] == 'failed'
