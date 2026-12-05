"""Native FAST preprocessing, ICA, AutoReject and participant ERP outputs."""

import csv
import json
import re

from autoreject import AutoReject
import mne
from mne_icalabel.iclabel import iclabel_label_components
import numpy as np
from pyprep import NoisyChannels


ICLABEL_CLASSES = (
    "brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other",
)


class OneComponentICA(RuntimeError):
    """The approved explained-variance threshold yields only one component."""



CODES = {'face_upright':21,'face_inverted':22,'object_upright':31,'object_inverted':32}
ROI = ('P7','P8','PO7','PO8','P9','P10')
DROP_LABELS = {'muscle artifact','eye blink','heart beat','line noise','channel noise'}
SEED = 42


def read_bound_streams(input_root, person):
    raws, events, records, mains = [], [], [], []
    for evidence in person['runs']:
        path = input_root / evidence['signal']
        stem = path.name.removesuffix('_eeg.bdf')
        table = path.with_name(stem+'_events.tsv')
        metadata = json.loads(path.with_name(stem+'_eeg.json').read_text(encoding='utf-8-sig'))
        raw=mne.io.read_raw_bdf(path,preload=False,verbose='ERROR')
        raw.drop_channels([name for name in raw.ch_names if name.upper().startswith('EXG')])
        raw.pick('eeg')
        assert len(raw.ch_names)==64 and set(ROI)<=set(raw.ch_names)
        raw.set_montage('standard_1020',match_case=False,on_missing='raise',verbose='ERROR')
        rate=float(raw.info['sfreq'])
        assert rate==float(metadata['SamplingFrequency'])>=250
        mains.append(float(metadata['PowerLineFrequency']))
        code_to_name = {str(code):name for name,code in CODES.items()}
        with table.open(encoding='utf-8-sig',newline='') as f:
            for i,row in enumerate(csv.DictReader(f,delimiter='\t'),1):
                code=row['value']
                if code in code_to_name:
                    sample=int(row['sample'])
                    assert 0<=sample<raw.n_times and sample==round(float(row['onset'])*rate)
                    records.append((path.name,i,sample,code_to_name[code]))
        records_run=[r for r in records if r[0]==path.name]
        events.append(np.asarray([(sample+raw.first_samp,0,CODES[cond]) for _,_,sample,cond in records_run],dtype=int))
        raws.append(raw)
    assert len(set(mains))==1
    joined, onsets=mne.concatenate_raws(raws,preload=True,events_list=events,verbose='ERROR')
    return joined,onsets,records,mains[0]


def clean_signal(raw,mains,output):
    raw.notch_filter(mains,n_jobs=1,verbose='ERROR')
    signal=raw.copy().filter(.1,30.,method='fir',phase='zero',n_jobs=1,verbose='ERROR')
    checks=NoisyChannels(signal,random_state=SEED)
    checks.find_bad_by_deviation(deviation_threshold=4.0)
    checks.find_bad_by_ransac(channel_wise=True,max_chunk_size=4)
    detected=sorted(set(checks.bad_by_ransac)|set(checks.bad_by_flat)|set(checks.bad_by_nan))
    deviations=sorted(set(checks.bad_by_deviation)-set(detected))
    print('RANSAC candidates',detected,'other deviation flags',deviations,flush=True)
    del checks
    fit=raw.filter(1.,100.,method='fir',phase='zero',n_jobs=1,verbose='ERROR')
    for stream in (fit,signal):
        stream.info['bads']=detected[:]
        if detected:
            stream.interpolate_bads(reset_bads=True,verbose='ERROR')
        stream.set_eeg_reference('average',projection=False,verbose='ERROR')
    rank=int(mne.compute_rank(fit,verbose='ERROR')['eeg'])
    ica=mne.preprocessing.ICA(n_components=.99,method='infomax',random_state=SEED,
                              fit_params={'extended':True},max_iter='auto')
    try:
        ica.fit(fit, verbose='ERROR')
    except RuntimeError as exc:
        match = re.fullmatch(
            r"One PCA component captures most of the explained variance \(([\d.]+)%\), "
            r"your threshold results in 1 component\. You should select a higher value\.",
            str(exc),
        )
        if match is None:
            raise
        raise OneComponentICA(float(match[1])) from exc
    probabilities=iclabel_label_components(fit,ica,inplace=True,backend='onnx')
    assert ica.n_components_<=rank and probabilities.shape==(ica.n_components_,len(ICLABEL_CLASSES))
    classes=[ICLABEL_CLASSES[i] for i in probabilities.argmax(axis=1)]
    ica.exclude=[i for i,c in enumerate(classes) if c in DROP_LABELS]
    ica.apply(signal,exclude=ica.exclude,verbose='ERROR')
    ica.save(output/'recipe-fast-cleaning-ica.fif',verbose='ERROR')
    return signal,{'filter_hz':[.1,30.],'notch_hz':mains,'average_reference':True,
                   'ransac_interpolated':detected,'additional_deviation_flags_for_review':deviations,
                   'fit_rank':rank,'fit_filter_hz':[1.,100.],'components':int(ica.n_components_),
                   'iclabel':classes,'ica_exclude':ica.exclude,'seed':SEED}


def measure(input_root,person,output):
    output.mkdir(parents=True)
    raw,events,source,mains=read_bound_streams(input_root,person)
    signal,cleaning=clean_signal(raw,mains,output)
    epochs=mne.Epochs(signal,events,event_id=CODES,tmin=-.2,tmax=.6,baseline=(-.2,0),
                      preload=True,reject_by_annotation=True,verbose='ERROR')
    ar=AutoReject(random_state=SEED,n_jobs=1,verbose=False)
    kept,log=ar.fit_transform(epochs,return_log=True)
    assert len(log.bad_epochs)==len(epochs)
    np.testing.assert_array_equal(epochs.selection[~log.bad_epochs],kept.selection)
    fit_rows=set(epochs.selection)
    kept_rows=set(kept.selection)
    with (output/'trial-audit.tsv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow(('source','source_event_row','source_sample','condition','retained','decision'))
        for index,(path,row,sample,cond) in enumerate(source):
            writer.writerow((path,row,sample,cond,index in kept_rows,
                             ('retained' if index in kept_rows else
                              'autoreject' if index in fit_rows else 'epoch_boundary_or_annotation')))
    counts={name:len(kept[name]) for name in CODES}
    eligible = min(counts.values())>=60
    print(person['subject'],'after AutoReject',counts,'eligible',eligible,flush=True)
    if eligible:
        waveforms={name:kept[name].average().data for name in CODES}
        np.savez_compressed(output/'waveforms.npz',channels=kept.ch_names,times_s=kept.times,**waveforms)
    with (output/'SUBJECT_REFERENCE.json').open('x',encoding='utf-8') as f:
        json.dump({'subject':person['subject'],'eligible':eligible,'retained':counts,'cleaning':cleaning,
                   'fit_epochs':len(epochs),'raw_selected_events':len(source),
                   'automatic_preprocessing_complete':True,'model_calls':0},f,indent=2,allow_nan=False)
        f.write('\n')



def native_counts(input_root, person):
    """Cross-check the source event rows against the BDF Status transitions."""
    from collections import Counter

    counts = Counter()
    codes = set(CODES.values())
    encoded = {str(code) for code in codes}
    for run in person["runs"]:
        origin = input_root / run["signal"]
        name = origin.name.removesuffix("_eeg.bdf")
        sidecar = origin.with_name(name + "_events.tsv")
        with sidecar.open(encoding="utf-8-sig", newline="") as file:
            table = csv.DictReader(file, delimiter="\t")
            rows = [(int(row["sample"]), int(row["value"])) for row in table if row["value"] in encoded]
        with mne.io.read_raw_bdf(origin, preload=False, verbose="ERROR") as raw:
            observed = mne.find_events(
                raw, stim_channel="Status", output="onset", consecutive=True, shortest_event=1,
                mask=0xFF, mask_type="and", initial_event=True, verbose="ERROR",
            )
            native = [(int(sample - raw.first_samp), int(code)) for sample, _, code in observed if code in codes]
        if rows != native:
            raise ValueError(f"BDF Status events differ from the source event table for {origin.name}")
        counts.update(code for _, code in native)
    return {name: counts[code] for name, code in CODES.items()}
