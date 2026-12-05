"""Exercise the actual CLI in a populated workspace and retain prior outputs."""
import json
from pathlib import Path
import subprocess
import sys

import mne
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from run_continuous_plan import run_plan


@pytest.fixture
def raw():
    time = np.arange(400) / 100.
    data = np.array([np.sin(2 * np.pi * 10 * time),
                     2 * np.cos(2 * np.pi * 12 * time)]) * 1e-6
    return mne.io.RawArray(data, mne.create_info(['Cz', 'Pz'], 100., 'eeg'), verbose=False)


def plan():
    return {'analysis_channels': ['Cz', 'Pz'], 'operations': [],
            'required_results': {'status': '', 'explanation': ''},
            'required_evidence': {'channels': '', 'freqs': '', 'psd': ''},
            'welch': {'segment_seconds': 2., 'window': 'hamming',
                      'overlap_fraction': .25, 'n_fft': 256,
                      'detrend': 'constant', 'average': 'mean'},
            'numeric_tolerance': {'psd': {'rtol': 1e-10, 'atol': 1e-28},
                                  'frequency_atol_hz': 1e-10}}


def saved_files(directory):
    return {str(p.relative_to(directory)): p.read_bytes()
            for p in directory.rglob('*') if p.is_file()}


def test_cli_delivers_at_requested_populated_workspace_and_preserves_first_run(raw, tmp_path):
    source = tmp_path / 'input_raw.fif'
    raw.save(source, overwrite=False, verbose=False)
    original_input = source.read_bytes()
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    contract = workspace / 'PUBLIC_CONTRACT.json'
    contract.write_text(json.dumps(plan()), encoding='utf-8')
    (workspace / 'RUNTIME_ENVIRONMENT.json').write_text('{"existing":true}', encoding='utf-8')
    (workspace / 'ANALYSIS_PLAN.md').write_text('Approved original request.', encoding='utf-8')
    (workspace / 'aea').mkdir()
    (workspace / 'aea' / 'RESOURCE_INDEX.md').write_text('Existing resource library.', encoding='utf-8')
    (workspace / 'file_check').mkdir()
    (workspace / 'file_check' / 'existing_export.edf').write_bytes(b'preserve existing export')
    original_files = saved_files(workspace)
    command = [sys.executable, '-B', str(ROOT / 'tools/run_continuous_plan.py'),
               '--plan', str(contract), '--input', str(source), '--output', str(workspace)]
    completed = subprocess.run(command, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    result = json.loads((workspace / 'result.json').read_text(encoding='utf-8-sig'))
    assert json.loads(completed.stdout) == result
    assert json.loads((workspace / 'FINAL_SUBMISSION.md').read_text(encoding='utf-8-sig')) == result
    assert json.loads((workspace / 'SELF_CHECK.json').read_text(encoding='utf-8-sig'))['passed']
    assert json.loads((workspace / 'execution.json').read_text(encoding='utf-8-sig'))['status'] == 'completed'
    with np.load(workspace / 'analysis_evidence.npz', allow_pickle=False) as arrays:
        assert arrays['channels'].tolist() == ['Cz', 'Pz']
    for relative, contents in original_files.items():
        assert (workspace / relative).read_bytes() == contents
    assert source.read_bytes() == original_input
    first_delivery = saved_files(workspace)
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert 'existing outputs are preserved' in repeated.stderr
    assert saved_files(workspace) == first_delivery
    assert source.read_bytes() == original_input


@pytest.mark.parametrize('artifact', [
    'execution.json', 'APPROVED_PLAN.json', 'executed-source', 'result.json',
    'analysis_evidence.npz', 'SELF_CHECK.json', 'FINAL_SUBMISSION.md'])
def test_prior_partial_artifact_is_preserved_before_any_execution(raw, tmp_path, artifact):
    previous = tmp_path / artifact
    if artifact == 'executed-source':
        previous.mkdir()
        previous = previous / 'saved.py'
    previous.write_bytes(b'prior incomplete delivery')
    (tmp_path / 'PUBLIC_CONTRACT.json').write_text(json.dumps(plan()), encoding='utf-8')
    before = saved_files(tmp_path)
    samples = raw.get_data().copy()
    with pytest.raises(FileExistsError, match=artifact):
        run_plan(plan(), raw, tmp_path)
    assert saved_files(tmp_path) == before
    np.testing.assert_array_equal(raw.get_data(), samples)
