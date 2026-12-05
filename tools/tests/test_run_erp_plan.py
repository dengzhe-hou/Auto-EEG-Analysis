"""One-call regressions for the observed early-stop and lost-group-state failures."""
import csv
import json
from pathlib import Path
import sys

import mne
import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import run_erp_plan as entry
from check_erp_outputs import check_outputs


@pytest.fixture
def plan():
    return {'request_kind':'single_subject','component':'P3b','subjects':['sub-001'],
            'dataset':{'name':'ERP CORE','doi':'10.18115/D5JW4R','bids_task_label':'P3'},
            'analysis':{
                'channels':{'drop_before_processing':['HEOG_left','HEOG_right','VEOG_lower'],
                            'montage':'standard_1020','montage_match_case':False},
                'filter':{'type':'zero-phase FIR band-pass, mne.io.Raw.filter defaults',
                          'l_freq_hz':.1,'h_freq_hz':30.,'l_trans_bandwidth_hz':.1,
                          'h_trans_bandwidth':'MNE default rule: a quarter of the upper cutoff and at least 2 Hz',
                          'fir_design':'firwin','fir_window':'hamming','filter_length':'auto',
                          'pad':'reflect_limited','n_jobs':1},
                'resample_hz':256.,'resample_method':'mne.io.Raw.resample default',
                'reference':'average of the 30 scalp channels, applied directly (projection False)',
                'processing_order':['drop the three EOG channels','set montage','band-pass filter',
                                    'resample to 256 Hz','average reference','epoch'],
                'events':{'keep':'samples strictly inside the recording','sample_rule':'round(onset_seconds * 256)'},
                'epoch_s':[-.2,.8],'baseline_s':[-.2,0.],'rejection':'none',
                'minimum_trials':{'plus':2,'minus':2},'roi':['Cz','Pz'],
                'window_s':[.3,.5],'window_endpoints':'inclusive'},
            'derivatives':{'root':'derivatives/erp-analysis','contrast_label':'rareminusfrequent'},
            'group_test':{
                't_test':{'test':'two-sided one-sample t-test against zero','alpha':.05},
                'cluster':{'threshold':'one-sided t quantile at 0.95 with n_subjects minus 1 degrees of freedom, signed as the tail',
                           'tail':1,'function':'mne.stats.spatio_temporal_cluster_1samp_test',
                           'n_permutations':5000,'significant_if':'at least one cluster has p < 0.05'}},
            'required_results':dict.fromkeys(['status','component','dataset_doi','dataset_version','explanation',
                                             'subject','roi_amplitude_uv','n_trials_plus','n_trials_minus']),
            'required_evidence':dict.fromkeys(['times_s','roi_difference_uv'])}


def synthetic_inputs(tmp_path, plan, monkeypatch):
    root=tmp_path/'input';root.mkdir()
    (root/'CHANGES').write_text('Revision history\nversion 1.0 - 20 Jul 2020\n', encoding="utf-8")
    (root/'task-P3_events.json').write_text(json.dumps({'value':{'Levels':{
        '11':'Stimulus - block target A, trial stimulus A',
        '12':'Stimulus - block target A, trial stimulus B'}}}), encoding="utf-8")
    for subject in plan['subjects']:
        folder=root/subject/'ses-P3/eeg';folder.mkdir(parents=True)
        (folder/f'{subject}_task-P3_eeg.set').write_text('Synthetic read_raw fixture; not a real SET file', encoding="utf-8")
        with (folder/f'{subject}_task-P3_events.tsv').open('w',newline='', encoding="utf-8") as stream:
            writer=csv.writer(stream,delimiter='\t');writer.writerow(['trial_type','value','onset'])
            writer.writerows([['stimulus',11,5],['stimulus',12,15],['stimulus',11,25],['stimulus',12,35]])
    channels='Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FCz FC2 FC6 T7 C3 Cz C4 T8 CP5 CP1 CPz CP2 CP6 P7 P3 Pz P4 P8 PO7 PO8 Oz'.split()
    channels+=plan['analysis']['channels']['drop_before_processing']
    data=np.zeros((33,50*256))
    for onset,value in [(5,8),(15,2),(25,10),(35,4)]:
        data[[channels.index('Cz'),channels.index('Pz')],int((onset+.1)*256):int((onset+.7)*256)]=value*1e-6
    raw=mne.io.RawArray(data,mne.create_info(channels,256.,'eeg'),verbose=False)
    calls=[]
    def read(path,**kwargs):
        calls.append(str(path));return raw.copy()
    monkeypatch.setattr(mne.io,'read_raw_eeglab',read)
    return root,calls,raw


def test_complete_entry_executes_order_and_delivers_real_named_roi(tmp_path,plan,monkeypatch):
    root,calls,raw=synthetic_inputs(tmp_path,plan,monkeypatch)
    original=raw.get_data().copy();out=tmp_path/'run'
    result,check=entry.run_plan(plan,root,out,atol_uv=1e-9)
    assert len(calls)==1 and check['passed'] and result['dataset_version']=='1.0'
    assert [result[k] for k in ('n_trials_plus','n_trials_minus')]==[2,2]
    state=entry.load_group_state(out/'participant-state',plan=plan)
    assert result['roi_amplitude_uv']==pytest.approx(state['result_fields']['group_mean_uv'])
    assert result['roi_amplitude_uv']>1 and abs(state['differences_uv'].mean())<1e-12
    assert json.loads((out/'FINAL_SUBMISSION.md').read_text(encoding="utf-8-sig"))==result
    np.testing.assert_array_equal(raw.get_data(),original)
    operations=json.loads((out/'execution.json').read_text(encoding="utf-8-sig"))['steps'][1]['operations']
    assert [s['operation'] for s in operations]==['read','drop_EOG_and_set_montage','filter','resample_and_average_reference','epoch']
    assert operations[2]['actual_arguments']['l_trans_bandwidth']==.1
    assert operations[-1]['event_rows_retained_for_epoching']==[0,1,2,3]
    assert (out/'executed-source/tools/run_erp_plan.py').read_bytes()==(ROOT/'tools/run_erp_plan.py').read_bytes()
    first=(out/'FINAL_SUBMISSION.md').read_bytes()
    with pytest.raises(FileExistsError,match='Completed delivery'):entry.run_plan(plan,root,out,atol_uv=1e-9,resume=True)
    assert (out/'FINAL_SUBMISSION.md').read_bytes()==first and len(calls)==1


def test_resume_reuses_each_saved_participant_after_statistics_error(tmp_path,plan,monkeypatch):
    plan.update(request_kind='group',subjects=['sub-001','sub-002'])
    plan['required_results']=dict.fromkeys(['status','dataset_version','subjects_included','subjects_excluded',
                                          'n_subjects','per_subject_amplitude_uv','group_mean_uv','effect_direction',
                                          'ttest_t','ttest_p','ttest_significant','cluster_min_p','cluster_significant'])
    plan['required_evidence']=dict.fromkeys(['subjects','roi_amplitudes_uv','times_s','grand_roi_difference_uv'])
    root,calls,_=synthetic_inputs(tmp_path,plan,monkeypatch);out=tmp_path/'run'
    def fail(*args):raise NameError('observed lost-statistic-variable regression')
    monkeypatch.setattr(entry,'_group_statistics',fail)
    with pytest.raises(NameError):entry.run_plan(plan,root,out,atol_uv=1e-9)
    first=[(out/'participant-state'/f'{s}.npz').read_bytes() for s in plan['subjects']]
    assert len(calls)==2 and json.loads((out/'execution.json').read_text(encoding="utf-8-sig"))['status']=='failed'
    monkeypatch.setattr(entry,'_group_statistics',lambda *args:{'ttest_t':2.,'ttest_p':.1,'ttest_significant':False,
                                                            'cluster_min_p':1.,'cluster_significant':False})
    result,check=entry.run_plan(plan,root,out,atol_uv=1e-9,resume=True)
    assert check['passed'] and result['n_subjects']==2 and len(calls)==2
    assert first==[(out/'participant-state'/f'{s}.npz').read_bytes() for s in plan['subjects']]
    attempts=json.loads((out/'execution.json').read_text(encoding="utf-8-sig"))['attempts']
    assert len(attempts)==2 and attempts[0]['error']['type']=='NameError'


@pytest.mark.parametrize('tail',[-1,1])
def test_group_test_uses_full_saved_array_and_requested_tail_without_new_seed(tmp_path,plan,monkeypatch,tail):
    plan['group_test']['cluster']['tail']=tail
    info=mne.create_info(['Cz','Pz','Fz'],256.,'eeg')
    state={'info':info,'channels':info.ch_names,'cluster_data_uv':np.arange(60.).reshape(5,4,3),
           'evidence':{'roi_amplitudes_uv':np.array([-2.,-3.,-1.,-2.,-4.])}}
    monkeypatch.setattr(mne.channels,'find_ch_adjacency',lambda *a,**kw:(np.eye(3),info.ch_names))
    observed={}
    def cluster(data,**kwargs):
        observed.update(kwargs);np.testing.assert_array_equal(data,state['cluster_data_uv'])
        return np.ones((4,3)),[(np.array([0]),np.array([1]))],np.array([.02]),np.array([1.,2.])
    monkeypatch.setattr(mne.stats,'spatio_temporal_cluster_1samp_test',cluster)
    result=entry._group_statistics(plan,state,tmp_path)
    assert observed['threshold']==pytest.approx(tail*stats.t.ppf(.95,4))
    assert observed['n_permutations']==5000 and observed['tail']==tail and observed['seed'] is None
    assert result['cluster_significant'] is True
    assert result['ttest_p']==pytest.approx(stats.ttest_1samp(state['evidence']['roi_amplitudes_uv'],0.).pvalue)
    assert (tmp_path/'cluster_rng_before.json').is_file() and (tmp_path/'cluster_evidence.npz').is_file()


def test_actual_low_retained_counts_deliver_ineligible_without_invented_amplitude(tmp_path,plan,monkeypatch):
    plan['analysis']['minimum_trials']['plus']=3
    root,_,_=synthetic_inputs(tmp_path,plan,monkeypatch)
    result,check=entry.run_plan(plan,root,tmp_path/'run',atol_uv=1e-9)
    assert check['passed'] and result['status']=='ineligible'
    assert result['roi_amplitude_uv'] is None and result['n_trials_plus']==2
    with np.load(tmp_path/'run/analysis_evidence.npz') as data:assert 'roi_difference_uv' not in data.files


def test_resume_rebuilds_incomplete_erp_derivative(tmp_path, plan, monkeypatch):
    root, calls, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    workspace = tmp_path / 'run'
    relative = Path(plan['derivatives']['root']) / 'sub-001/eeg/sub-001_task-P3_desc-rareminusfrequent_erp.tsv'
    table = workspace / relative
    header = 'time_s\tvalue_uv\n'

    def interrupt(*args, **kwargs):
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text(header, encoding='utf-8')
        raise RuntimeError('interrupted while writing waveform')

    with monkeypatch.context() as paused:
        paused.setattr(entry, 'write_subject_erp', interrupt)
        with pytest.raises(RuntimeError, match='interrupted while writing'):
            entry.run_plan(plan, root, workspace, atol_uv=1e-9)
    assert not (workspace / 'FINAL_SUBMISSION.md').exists()
    assert len(calls) == 1

    result, check = entry.run_plan(plan, root, workspace, atol_uv=1e-9, resume=True)
    assert check['passed'] and result['status'] == 'computed'
    assert len(calls) == 1
    assert (workspace / 'interrupted-derivatives/attempt-002' / relative).read_text(encoding="utf-8-sig") == header
    with np.load(workspace / 'analysis_evidence.npz', allow_pickle=False) as evidence:
        np.testing.assert_array_equal(entry.read_subject_erp(table, times_s=evidence['times_s']),
                                      evidence['roi_difference_uv'])
    table.with_suffix('.json').unlink()
    checked = check_outputs(plan, workspace, atol_uv=1e-9)
    assert not checked['passed'] and any('Incomplete ERP derivative' in issue for issue in checked['problems'])


@pytest.mark.parametrize(
    'failed_path, retained_path, archive, expected_reads',
    [
        ('participant-state/sub-001.npz', 'participant-state/sub-001-info.fif',
         'interrupted-participant-state', 2),
        ('result.json', 'analysis_evidence.npz', 'interrupted-outputs', 1),
    ],
)
def test_resume_recovers_parts_of_a_saved_pair(
        tmp_path, plan, monkeypatch, failed_path, retained_path, archive, expected_reads):
    root, calls, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    workspace = tmp_path / 'run'
    publish = entry.os.link

    def interrupt(source, destination, *args, **kwargs):
        if Path(destination) == workspace / failed_path:
            raise RuntimeError('interrupted before publishing the second file')
        return publish(source, destination, *args, **kwargs)

    with monkeypatch.context() as paused:
        paused.setattr(entry.os, 'link', interrupt)
        with pytest.raises(RuntimeError, match='interrupted before publishing'):
            entry.run_plan(plan, root, workspace, atol_uv=1e-9)
    partial = (workspace / retained_path).read_bytes()
    assert not (workspace / failed_path).exists()
    assert not (workspace / 'FINAL_SUBMISSION.md').exists()

    result, checked = entry.run_plan(plan, root, workspace, atol_uv=1e-9, resume=True)
    assert checked['passed'] and result['status'] == 'computed'
    assert len(calls) == expected_reads
    assert (workspace / archive / 'attempt-002' / retained_path).read_bytes() == partial
    assert (workspace / failed_path).is_file() and (workspace / retained_path).is_file()
    assert json.loads((workspace / 'FINAL_SUBMISSION.md').read_text(encoding="utf-8-sig")) == result


@pytest.mark.parametrize('filename', ['execution.json', 'FINAL_SUBMISSION.md'])
def test_resume_after_interrupted_journal_or_final_write(tmp_path, plan, monkeypatch, filename):
    root, reads, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    workspace = tmp_path / 'run'
    participant = workspace / 'participant-state/sub-001.npz'
    write_text = Path.write_text

    def interrupt(path, content, encoding="utf-8", errors=None, newline=None):
        if path.name == filename and participant.is_file() and path.is_relative_to(workspace):
            write_text(path, content[:7], encoding=encoding, errors=errors, newline=newline)
            raise KeyboardInterrupt('interrupted before publishing the file')
        return write_text(path, content, encoding=encoding, errors=errors, newline=newline)

    with monkeypatch.context() as stopped:
        stopped.setattr(Path, 'write_text', interrupt)
        with pytest.raises(KeyboardInterrupt):
            entry.run_plan(plan, root, workspace, atol_uv=1e-9)

    execution = workspace / 'execution.json'
    journal = json.loads(execution.read_text(encoding='utf-8-sig'))
    assert journal['status'] == 'running'
    assert participant.is_file() and len(reads) == 1
    assert not (workspace / 'FINAL_SUBMISSION.md').exists()
    prior_check = workspace / 'delivery-checks/check-001.json'
    receipt = prior_check.read_bytes() if prior_check.is_file() else None
    assert (receipt is not None) == (filename == 'FINAL_SUBMISSION.md')

    def stopped_process(pid, signal):
        assert (pid, signal) == (journal['coordinator_pid'], 0)
        raise ProcessLookupError

    monkeypatch.setattr(entry.os, 'kill', stopped_process)
    result, check = entry.run_plan(plan, root, workspace, atol_uv=1e-9, resume=True)
    assert check['passed'] and len(reads) == 1
    assert json.loads(execution.read_text(encoding='utf-8-sig'))['status'] == 'completed'
    assert json.loads((workspace / 'FINAL_SUBMISSION.md').read_text(encoding='utf-8-sig')) == result
    if receipt is not None:
        assert prior_check.read_bytes() == receipt
        assert (workspace / 'delivery-checks/check-002.json').is_file()


def test_resume_preserves_a_partial_final_file(tmp_path, plan, monkeypatch):
    root, reads, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    workspace = tmp_path / 'run'
    final = workspace / 'FINAL_SUBMISSION.md'

    def interrupted_delivery(*args, **kwargs):
        final.write_text('{\n', encoding='utf-8')
        raise RuntimeError('prior writer left an incomplete final file')

    with monkeypatch.context() as stopped:
        stopped.setattr(entry, 'finalize_delivery', interrupted_delivery)
        with pytest.raises(RuntimeError, match='incomplete final file'):
            entry.run_plan(plan, root, workspace, atol_uv=1e-9)

    result, check = entry.run_plan(plan, root, workspace, atol_uv=1e-9, resume=True)
    assert check['passed'] and len(reads) == 1
    archive = workspace / 'interrupted-outputs/attempt-002' / final.name
    assert archive.read_text(encoding='utf-8-sig') == '{\n'
    assert json.loads(final.read_text(encoding='utf-8-sig')) == result


def shift_waveform(path, offset, *, first_sample_only=False):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        heading, *rows = csv.reader(stream, delimiter='\t')
    for row in rows[:1] if first_sample_only else rows:
        row[1] = repr(float(row[1]) + offset)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(heading)
        writer.writerows(rows)


def test_runner_withholds_final_when_exported_waveform_disagrees(tmp_path, plan, monkeypatch):
    root, reads, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    workspace = tmp_path / 'run'
    finalize = entry.finalize_delivery

    def alter_derivative(actual_plan, destination, *, atol_uv):
        waveform = next((destination / actual_plan['derivatives']['root']).rglob('*_erp.tsv'))
        shift_waveform(waveform, 2.)
        return finalize(actual_plan, destination, atol_uv=atol_uv)

    monkeypatch.setattr(entry, 'finalize_delivery', alter_derivative)
    with pytest.raises(ValueError, match='Final delivery check failed'):
        entry.run_plan(plan, root, workspace, atol_uv=1e-9)
    check = json.loads((workspace / 'delivery-checks/check-001.json').read_text(encoding='utf-8-sig'))
    assert check['coverage']['derivative_waveforms'] == 'participant_samples'
    assert check['problems'] == ['sub-001 derivative waveform differs from saved ROI samples in uV']
    assert len(reads) == 1 and not (workspace / 'FINAL_SUBMISSION.md').exists()


def test_group_derivatives_check_individual_samples_and_legacy_arrays(tmp_path, plan, monkeypatch):
    plan.update(request_kind='group', subjects=['sub-001', 'sub-002'])
    plan['required_results'] = dict.fromkeys(
        ['status', 'subjects_included', 'n_subjects', 'per_subject_amplitude_uv', 'group_mean_uv'])
    plan['required_evidence'] = dict.fromkeys(
        ['subjects', 'roi_amplitudes_uv', 'times_s', 'grand_roi_difference_uv'])
    root, _, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    workspace = tmp_path / 'run'
    # The derivative check uses the actual measured waves and ROI amplitudes.
    # This fixture only supplies the unrelated statistical output fields.
    monkeypatch.setattr(entry, '_group_statistics', lambda *args: {
        'ttest_t': 2., 'ttest_p': .1, 'ttest_significant': False,
        'cluster_min_p': 1., 'cluster_significant': False})
    _, check = entry.run_plan(plan, root, workspace, atol_uv=1e-9)
    assert check['passed'] and check['coverage']['derivative_waveforms'] == 'participant_samples'
    first, second = sorted((workspace / plan['derivatives']['root']).rglob('*_erp.tsv'))
    shift_waveform(first, 2., first_sample_only=True)
    shift_waveform(second, -2., first_sample_only=True)

    # These changes cancel in the grand average and lie outside the ROI window.
    check = check_outputs(plan, workspace, atol_uv=1e-9)
    assert not check['passed'] and len(check['problems']) == 2
    assert all('differs from saved ROI samples' in issue for issue in check['problems'])

    archive = workspace / 'analysis_evidence.npz'
    with np.load(archive, allow_pickle=False) as saved:
        legacy = {name: saved[name] for name in saved.files if name != 'participant_roi_differences_uv'}
    np.savez(archive, **legacy)
    check = check_outputs(plan, workspace, atol_uv=1e-9)
    assert check['passed'] and check['coverage']['derivative_waveforms'] == 'group_samples_and_participant_amplitudes'
    shift_waveform(first, 1.)
    check = check_outputs(plan, workspace, atol_uv=1e-9)
    assert not check['passed']
    assert any('saved group ROI samples' in issue for issue in check['problems'])
    assert any('saved participant ROI amplitudes' in issue for issue in check['problems'])


def test_resume_reconciles_final_after_execution_record_was_interrupted(tmp_path, plan, monkeypatch):
    root, reads, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    workspace = tmp_path / 'run'
    finalize = entry.finalize_delivery

    def interrupt_after_final(*args, **kwargs):
        assert finalize(*args, **kwargs)['passed']
        raise KeyboardInterrupt('stopped after the final submission was published')

    with monkeypatch.context() as interrupted:
        interrupted.setattr(entry, 'finalize_delivery', interrupt_after_final)
        with pytest.raises(KeyboardInterrupt):
            entry.run_plan(plan, root, workspace, atol_uv=1e-9)

    final = workspace / 'FINAL_SUBMISSION.md'
    check_file = workspace / 'delivery-checks/check-001.json'
    journal = workspace / 'execution.json'
    before = json.loads(journal.read_text(encoding='utf-8-sig'))
    assert before['status'] == 'running'
    saved = final.read_bytes(), check_file.read_bytes()

    monkeypatch.setattr(entry, 'process_running', lambda pid: True)
    with pytest.raises(RuntimeError, match='still running'):
        entry.run_plan(plan, root, workspace, atol_uv=1e-9, resume=True)
    monkeypatch.setattr(entry, 'process_running', lambda pid: False)
    result, check = entry.run_plan(plan, root, workspace, atol_uv=1e-9, resume=True)
    state = json.loads(journal.read_text(encoding='utf-8-sig'))
    assert result == json.loads(saved[0]) and check == json.loads(saved[1])
    assert state['status'] == state['steps'][-1]['status'] == 'completed'
    assert state['reconciled_at'] and len(state['attempts']) == 1 and len(reads) == 1
    assert (final.read_bytes(), check_file.read_bytes()) == saved
    assert not (workspace / 'delivery-checks/check-002.json').exists()


@pytest.mark.parametrize('state,allowed', [('TIMEOUT', True), ('CANCELLED by 1137', True),
                                           ('RUNNING', False), ('', False)])
def test_cross_node_resume_requires_a_terminal_accounting_record(monkeypatch, state, allowed):
    execution = {'status': 'running', 'hostname': 'old-node', 'coordinator_pid': 123,
                 'slurm_job_id': '70123'}
    monkeypatch.setattr(entry.socket, 'gethostname', lambda: 'new-node')

    def accounting(command, **options):
        assert command[:6] == ['sacct', '-X', '-n', '-P', '-j', '70123']
        assert options['text'] and options['timeout'] > 0
        return f"70123|{state}\n" if state else ""

    monkeypatch.setattr(entry.subprocess, 'check_output', accounting)
    if allowed:
        entry.require_stopped_execution(execution)
    else:
        with pytest.raises(RuntimeError, match='not confirmed stopped'):
            entry.require_stopped_execution(execution)


@pytest.mark.parametrize('target', ['result.json', 'dataset_description.json', 'ERP_INPUTS.json'])
def test_finalize_cli_retains_a_check_for_unreadable_json(tmp_path, plan, monkeypatch, target):
    import shutil
    import subprocess

    root, _, _ = synthetic_inputs(tmp_path, plan, monkeypatch)
    baseline = tmp_path / 'baseline'
    assert entry.run_plan(plan, root, baseline, atol_uv=1e-9)[1]['passed']
    workspace = tmp_path / 'delivery'
    shutil.copytree(baseline, workspace, ignore=shutil.ignore_patterns('FINAL_SUBMISSION.md', 'delivery-checks'))
    invalid = next(workspace.rglob(target))
    invalid.write_text('{\n', encoding='utf-8')
    cmd = [sys.executable, '-B', str(ROOT / 'tools/erp_execution.py'), 'finalize',
           '--plan', str(workspace / 'APPROVED_PLAN.json'), '--workspace', str(workspace), '--atol-uv', '1e-9']
    completed = subprocess.run(cmd, capture_output=True, text=True)
    assert completed.returncode == 1 and not completed.stderr, completed.stderr
    checked = json.loads((workspace / 'delivery-checks/check-001.json').read_text(encoding='utf-8-sig'))
    assert checked == json.loads(completed.stdout) and not checked['passed']
    assert any(target in problem and 'unreadable' in problem for problem in checked['problems'])
    assert not (workspace / 'FINAL_SUBMISSION.md').exists()
    assert invalid.read_text(encoding='utf-8-sig') == '{\n'
