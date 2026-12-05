"""ERP CORE participant waveforms and group statistics from the approved plan."""

import csv
import json

import mne
import numpy as np
from scipy import stats

ARCHIVE = '995f53d42cc74205b164e8711d4b289b8c2ad3a1'


def native_rows(path, task, rate, samples):
    rows = []
    with path.open(encoding='utf-8-sig', newline='') as fd:
        for position, entry in enumerate(csv.DictReader(fd, delimiter='\t'), start=1):
            value = entry['value'].strip().lower()
            if value in ('', 'n/a', 'nan'):
                continue
            value = int(float(value))
            if task == 'MMN':
                if value not in (70, 80):
                    continue
                code = 1 if value == 70 else 2
            elif task == 'ERN':
                if not 111 <= value <= 222:
                    continue
                code = 2 if value // 100 == value % 10 else 1
            elif task == 'P3':
                a, b = divmod(value, 10)
                if not (1 <= a <= 5 and 1 <= b <= 5):
                    continue
                code = 1 if a == b else 2
            else:
                if not 1 <= value <= 80:
                    continue
                code = 1 if value <= 40 else 2
            source_sample = round(float(entry['onset']) * rate)
            if 0 < source_sample < samples:
                rows.append((source_sample, 0, code, position))
    return np.asarray(sorted(rows), dtype=np.int64)


def measure(subject, profile, signal, events_path, baseline, reject):
    # These operations follow the archived loader, with paths taken from the
    # fixed case binding to support the published BIDS session layout.
    with mne.io.read_raw_eeglab(signal, preload=True, verbose='ERROR') as raw:
        external = ('HEOG_left', 'HEOG_right', 'VEOG_lower')
        raw.drop_channels([c for c in external if c in raw.ch_names])
        raw.pick_types(eeg=True, verbose='ERROR')
        raw.set_montage('standard_1020', match_case=False, on_missing='warn', verbose='ERROR')
        raw.filter(.1, profile['cutoff_hz'], n_jobs=1, verbose='ERROR')
        if abs(raw.info['sfreq']-256.)>1:
            raw.resample(256., verbose='ERROR')
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')
        assert raw.first_samp == 0
        rate = float(raw.info['sfreq'])
        assert (rate, len(raw.ch_names)) == (256, 30)
        native = native_rows(events_path, profile["task"], rate, raw.n_times)
        events = native[:, :3]
        epochs = mne.Epochs(raw, events, event_id={'plus': 1, 'minus': 2},
                            tmin=profile['epoch'][0], tmax=profile['epoch'][1],
                            baseline=baseline, reject=reject, preload=True, verbose='ERROR')
        nplus, nminus = len(epochs['plus']), len(epochs['minus'])
        data = {s: epochs[s].average().data for s in ('plus', 'minus')}
        roi = [epochs.ch_names.index(c) for c in profile['roi']]
        times = epochs.times
        mask = (times >= profile['window'][0]) & (times <= profile['window'][1])
        difference = data['plus'] - data['minus']
        assert mask.any() and np.isfinite(difference).all()
        amp = 1e6 * difference[roi][:, mask].mean()
        alt = 1e6 * (data['plus'][roi][:, mask].mean() - data['minus'][roi][:, mask].mean())
        np.testing.assert_allclose(amp, alt, atol=1e-11, rtol=0)
        retained = epochs.selection
        return {
            'subject': subject, 'plus_count':nplus, 'minus_count':nminus,
            'retention_passed': nplus>=profile['retained_minima'][0] and nminus>=profile['retained_minima'][1],
            'roi_uv': float(amp),
            'trial_table': [{'source_row':int(row[3]), 'sample':int(row[0]),
                             'condition':'plus' if row[2]==1 else 'minus', 'retained':bool(keep)}
                            for row, keep in zip(native, np.isin(np.arange(len(native)),retained))],
        }, (data['plus'], data['minus']), epochs.info.copy(), times.copy()


def analyze(raw, task, approved, out):
    case = task["case"]
    profile = approved["profile"]
    baseline = tuple(approved["baseline_s"])
    limit_uv = approved["epoch_reject_peak_to_peak_uv"]
    reject = None if limit_uv is None else {"eeg": limit_uv * 1e-6}
    plan = task["cases"][case]["subjects"]
    out.mkdir(parents=True)

    per = []
    arrays = []
    expected_times = None
    expected_names = None
    for person in plan:
        subject = person['subject']
        run, = person['runs']
        signal = raw / run['signal']
        events, = [raw/p for p in run['companion_files'] if p.endswith('_events.tsv')]
        result, waveforms, info, times = measure(subject, profile, signal, events, baseline, reject)
        if expected_times is None:
            first_info = info
            expected_names = info.ch_names
            expected_times = times
        else:
            assert info.ch_names == expected_names
            np.testing.assert_array_equal(expected_times,times)
        per.append(result)
        arrays.append(waveforms)
        (out / f'{subject}-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n', encoding="utf-8")
        print(subject, result['plus_count'],result['minus_count'],result['retention_passed'],flush=True)

    yes=np.asarray([d['retention_passed'] for d in per],dtype=bool)
    assert yes.sum() >= 2, 'Insufficient eligible participants for the fixed group reference.'
    data=np.asarray(arrays)
    scaled_diff=1e6*(data[yes,0]-data[yes,1])
    amps=np.asarray([d['roi_uv'] for d in per])[yes]
    window=(expected_times>=profile['window'][0])&(expected_times<=profile['window'][1])
    roi=[expected_names.index(c) for c in profile['roi']]
    grand_reference=float(scaled_diff.mean(axis=0)[roi][:,window].mean())
    np.testing.assert_allclose(grand_reference,float(amps.mean()),atol=1e-11,rtol=0)
    t,p=stats.ttest_1samp(amps,0)
    adjacency,names=mne.channels.find_ch_adjacency(first_info,ch_type='eeg')
    assert names==expected_names
    tail=profile['tail']
    threshold=float(tail * stats.t.ppf(.95,len(amps)-1))
    observed, clusters, correction, null=mne.stats.spatio_temporal_cluster_1samp_test(
        scaled_diff[:,:,window].transpose(0,2,1), n_permutations=5000, threshold=threshold,
        tail=tail, seed=42, adjacency=adjacency, out_type='indices', n_jobs=1, verbose=False)
    cluster_evidence={}
    for i,(time,channels) in enumerate(clusters):
        cluster_evidence[f'cluster_{i:03d}_time_i']=time
        cluster_evidence[f'cluster_{i:03d}_channel_i']=channels

    np.savez_compressed(out/'EVIDENCE.npz',subject=[d['subject'] for d in per], eligible=yes,
                        channels=expected_names, times_s=expected_times, plus_v=data[:,0],minus_v=data[:,1],
                        t_observed=observed, cluster_p=correction, null_distribution=null, **cluster_evidence)
    summary={'case':case,'archive':ARCHIVE,'profile':profile,'participants':len(per),
             'eligible_participants':int(yes.sum()),'mean_difference_uv':grand_reference,
             'two_sided_t':float(t),'two_sided_p':float(p), 'cluster_p':correction.tolist(),
             'cluster_threshold':threshold,'cluster_seed':42,'reference_computed':True,
             'scope':'Raw ERP waveforms, retained source event rows and group inference.',
             'model_calls':0}
    (out/'REFERENCE.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n', encoding="utf-8")
    print(summary,flush=True)
