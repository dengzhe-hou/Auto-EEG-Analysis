"""Reject false unavailability and exercise PSD drawing, saving and source replay."""
import json
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import run_continuous_plan as runner
from check_analysis_outputs import check_outputs, write_outputs


@pytest.fixture
def raw():
    time = np.arange(4096) / 256.
    noise = np.random.default_rng(21).normal(size=(3, len(time))) * .05
    signal = np.array([np.sin(2*np.pi*10*time) + np.sin(2*np.pi*50*time),
                       .5*np.sin(2*np.pi*20*time) + .8*np.sin(2*np.pi*50*time),
                       10*np.sin(2*np.pi*time)]) + noise
    return mne.io.RawArray(signal * 1e-6,
        mne.create_info(['Cz', 'Pz', 'ECG'], 256., ['eeg', 'eeg', 'ecg']), verbose=False)


def plan():
    return {'analysis_channels': ['Cz', 'Pz'], 'operations': [],
        'required_results': {'status': '', 'explanation': ''},
        'required_evidence': {'channels': '', 'freqs': '', 'psd': ''},
        'welch': {'segment_seconds': 4., 'window': 'hamming', 'overlap_fraction': .5,
                  'n_fft': 'n_per_seg', 'detrend': 'constant', 'average': 'mean'},
        'numeric_tolerance': {'psd': {'rtol': 1e-4, 'atol': 1e-18},
            'result': {'rtol': 1e-4, 'atol': 1e-6}, 'frequency_atol_hz': 1e-6}}


def notch():
    return {'operation': 'notch_filter', 'parameters': {'freqs': 50., 'method': 'fir',
        'fir_design': 'firwin', 'fir_window': 'hamming', 'phase': 'zero',
        'filter_length': 'auto', 'pad': 'reflect_limited', 'notch_widths': None, 'trans_bandwidth': 1.}}


def plot_plan():
    p = plan()
    p['operations'] = [notch()]
    p['output_filename'] = 'requested_psd.png'
    p['required_results']['file_path'] = 'file_check/requested_psd.png'
    p['psd_plot'] = {'frequency_range_hz': [0., 60.]}
    return p


@pytest.mark.parametrize('with_source', [False, True])
def test_false_unavailable_cannot_skip_required_results(raw, tmp_path, with_source):
    p = plan()
    p['required_results']['amplitude'] = ''
    report = write_outputs({'status': 'unavailable', 'explanation': 'Claimed missing input.'}, {}, tmp_path)
    checked = check_outputs(p, tmp_path, raw_input=raw if with_source else None, final_result=report)
    assert not checked['passed']
    assert not next(c['passed'] for c in checked['checks'] if c['name'] == 'status.input_availability')


@pytest.mark.parametrize('stop, expected', [(6., 'computed'), (7., 'unavailable')])
def test_crop_and_resample_availability_uses_actual_current_buffer(raw, tmp_path, stop, expected):
    p = plan()
    p['operations'] = [
        {'operation': 'crop', 'parameters': {'start_s': 0., 'stop_s': 6.}},
        {'operation': 'resample', 'parameters': {'sfreq': 100.}},
        {'operation': 'crop', 'parameters': {'start_s': 0., 'stop_s': stop}}]
    original = raw.get_data().copy()
    result, checked = runner.run_plan(p, raw, tmp_path)
    assert result['status'] == expected and checked['passed']
    if expected == 'computed':
        assert result['analysis_metadata']['n_samples'] == 600
        assert result['analysis_metadata']['sfreq_hz'] == 100.
    else:
        assert 'No interval was shortened' in result['explanation']
    np.testing.assert_array_equal(raw.get_data(), original)


def test_psd_figure_draws_actual_complete_signal_and_checks_saved_plot_data(raw, tmp_path, monkeypatch):
    p = plot_plan()
    original = raw.get_data().copy()
    captured = []
    real_save = Figure.savefig
    def save(fig, path, *args, **kwargs):
        if str(path).endswith('.png') and Path(path).parent.parent == tmp_path:
            ax = fig.axes[0]
            captured.append({'lines': [(line.get_xdata().copy(), line.get_ydata().copy()) for line in ax.lines],
                'xlabel': ax.get_xlabel(), 'ylabel': ax.get_ylabel(), 'yscale': ax.get_yscale()})
        return real_save(fig, path, *args, **kwargs)
    monkeypatch.setattr(Figure, 'savefig', save)
    result, checked = runner.run_plan(p, raw, tmp_path)
    manual = raw.copy().pick(['Cz', 'Pz']).notch_filter(**notch()['parameters'], verbose=False)
    freqs, psd = welch(manual.get_data(), fs=256., window='hamming', nperseg=1024,
        noverlap=512, nfft=1024, detrend='constant', average='mean', axis=-1)
    mask = (freqs >= 0) & (freqs <= 60)
    assert checked['passed'] and checked['coverage']['approved_processing_recomputed']
    assert result['analysis_metadata']['n_samples'] == raw.n_times
    assert result['analysis_metadata']['channels'] == ['Cz', 'Pz']
    assert len(captured) == 1 and len(captured[0]['lines']) == 3
    assert captured[0]['xlabel'] == 'Frequency (Hz)' and captured[0]['ylabel'] == 'PSD (V²/Hz)'
    assert captured[0]['yscale'] == 'log'
    expected_lines = [*psd[:, mask], psd[:, mask].mean(axis=0)]
    for (x, y), expected in zip(captured[0]['lines'], expected_lines):
        np.testing.assert_array_equal(x, freqs[mask])
        np.testing.assert_allclose(y, expected, rtol=1e-10, atol=1e-26)
    with np.load(tmp_path / 'analysis_evidence.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    np.testing.assert_allclose(arrays['plotted_psd'], psd[:, mask], rtol=1e-10, atol=1e-26)
    np.testing.assert_allclose(arrays['plotted_mean_psd'], expected_lines[-1], rtol=1e-10, atol=1e-26)
    Image = pytest.importorskip('PIL.Image')
    image = Image.open(tmp_path / 'file_check/requested_psd.png')
    assert min(image.info['dpi']) >= 599
    assert np.asarray(image.convert('RGB')).std() > 1
    assert (tmp_path / 'file_check/requested_psd.pdf').read_bytes().startswith(b'%PDF')
    tree = ElementTree.parse(tmp_path / 'file_check/requested_psd.svg')
    assert any('Frequency (Hz)' in ''.join(node.itertext()) for node in tree.iter() if node.tag.endswith('text'))
    assert json.loads((tmp_path / 'FINAL_SUBMISSION.md').read_text(encoding="utf-8-sig")) == result
    np.testing.assert_array_equal(raw.get_data(), original)
    arrays['plotted_psd'] *= 1e12
    write_outputs(result, arrays, tmp_path)
    rejected = check_outputs(p, tmp_path, raw_input=raw, final_result=result)
    assert not rejected['passed']
    assert not next(c['passed'] for c in rejected['checks'] if c['name'] == 'plot.channel_values')


def test_check_reads_each_saved_figure_and_rejects_it_without_a_series(raw, tmp_path, monkeypatch):
    real_save = Figure.savefig
    without_data = {}

    def save(fig, path, *args, **kwargs):
        axis = fig.axes[0]
        visible = [*axis.get_lines(), axis.get_legend()]
        for artist in visible:
            artist.set_visible(False)
        blank = tmp_path / ("axes-only" + path.suffix)
        real_save(fig, blank, *args, **kwargs)
        without_data[path.suffix] = blank.read_bytes()
        for artist in visible:
            artist.set_visible(True)
        return real_save(fig, path, *args, **kwargs)

    p = plot_plan()
    with monkeypatch.context() as m:
        m.setattr(Figure, "savefig", save)
        result, checked = runner.run_plan(p, raw, tmp_path)
    assert checked["passed"]
    stem = tmp_path / result["file_path"]
    sheet = plt.figure(figsize=(3, 2))
    try:
        for suffix in (".png", ".svg", ".pdf"):
            target = stem.with_suffix(suffix)
            correct = target.read_bytes()
            blank = tmp_path / ("blank" + suffix)
            sheet.savefig(blank)
            for contents in (blank.read_bytes(), without_data[suffix]):
                target.write_bytes(contents)
                checked = check_outputs(p, tmp_path, final_result=result)
                assert not next(x["passed"] for x in checked["checks"] if x["name"] == "plot.file" + suffix)
            target.write_bytes(correct)
    finally:
        plt.close(sheet)
    assert check_outputs(p, tmp_path, final_result=result)["passed"]


@pytest.mark.parametrize('suffix', ['.png', '.svg', '.pdf'])
def test_existing_requested_plot_is_preserved_before_processing(raw, tmp_path, suffix):
    previous = tmp_path / ('file_check/requested_psd' + suffix)
    previous.parent.mkdir()
    previous.write_bytes(b'prior exported figure')
    with pytest.raises(FileExistsError, match='existing outputs are preserved'):
        runner.run_plan(plot_plan(), raw, tmp_path)
    assert previous.read_bytes() == b'prior exported figure'
    assert not (tmp_path / 'execution.json').exists()


def test_plot_failure_retains_computed_psd_without_final_submission(raw, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('Known plot export failure')
    import plot_psd

    monkeypatch.setattr(plot_psd, 'render_psd_plot', fail)
    with pytest.raises(RuntimeError, match='Known plot export failure'):
        runner.run_plan(plot_plan(), raw, tmp_path)
    with np.load(tmp_path / 'analysis_evidence.npz', allow_pickle=False) as arrays:
        assert arrays['psd'].shape[0] == 2
    assert json.loads((tmp_path / 'result.json').read_text(encoding="utf-8-sig"))['status'] == 'incomplete'
    assert json.loads((tmp_path / 'execution.json').read_text(encoding="utf-8-sig"))['status'] == 'failed'
    assert not (tmp_path / 'FINAL_SUBMISSION.md').exists()


def test_real_cli_and_archived_source_replay_export_identical_psd(raw, tmp_path):
    source = tmp_path / 'input_raw.fif'
    raw.save(source, overwrite=False, verbose=False)
    original = source.read_bytes()
    contract = tmp_path / 'PUBLIC_CONTRACT.json'
    contract.write_text(json.dumps(plot_plan()), encoding="utf-8")
    first, second = tmp_path / 'first', tmp_path / 'replay'
    for program, target in [(ROOT / 'tools/run_continuous_plan.py', first),
            (first / 'executed-source/tools/run_continuous_plan.py', second)]:
        completed = subprocess.run([sys.executable, '-B', str(program), '--plan', str(contract),
            '--input', str(source), '--output', str(target)], text=True, capture_output=True)
        assert completed.returncode == 0, completed.stderr
        assert (target / 'file_check/requested_psd.png').exists()
        assert json.loads((target / 'SELF_CHECK.json').read_text(encoding="utf-8-sig"))['passed']
    assert (first / 'executed-source/tools/examples/plot_style.py').read_bytes() == (ROOT / 'tools/examples/plot_style.py').read_bytes()
    assert json.loads((first / 'result.json').read_text(encoding="utf-8-sig")) == json.loads((second / 'result.json').read_text(encoding="utf-8-sig"))
    with np.load(first / 'analysis_evidence.npz') as a, np.load(second / 'analysis_evidence.npz') as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    assert source.read_bytes() == original
