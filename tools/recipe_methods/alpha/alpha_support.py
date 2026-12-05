"""Reproduce full Morlet edge support using the current run's ICA and AutoReject files."""

import csv

from autoreject.autoreject import _get_interp_chs, _interpolate_bad_epochs
import mne
import numpy as np

from .alpha_fit import BASELINE, CODES, EPOCH_RANGE, FREQUENCIES, LEFT_ROI, RIGHT_ROI, load_raw


def expanded_epochs(person, raw_root, previous, fit_directory, report):
    raw, events, rows = load_raw(raw_root, person)
    report("raw_loaded")
    rate=float(raw.info["sfreq"])
    raw.filter(.1,40.,method="fir",phase="zero",n_jobs=1,verbose="ERROR")
    raw.notch_filter(50.,n_jobs=1,verbose="ERROR")
    bads=previous["cleaning"]["interpolated"]
    raw.info["bads"]=bads.copy()
    if bads:
        raw.interpolate_bads(reset_bads=True,verbose="ERROR")
    raw.set_eeg_reference("average",projection=False,verbose="ERROR")
    old=fit_directory
    ica=mne.preprocessing.read_ica(old/"alpha-reference-ica.fif",verbose="ERROR")
    assert list(ica.exclude)==previous["cleaning"]["ica_exclude"]
    ica.apply(raw,verbose="ERROR")
    report("saved_ica_applied")
    with np.load(old/"autoreject.npz",allow_pickle=False) as log:
        channels=log["channels"].tolist()
        assert raw.ch_names==channels
        use=~log["bad_epochs"]
        chosen=log["epoch_event_indices"][use]
        labels=log["labels"].copy()
    native_rows=[r for r in rows if r["input_eligible"]]
    kept_rows=[native_rows[int(i)] for i in chosen]
    with (old/"trial-audit.tsv").open(encoding="utf-8-sig",newline="") as stream:
        expected=[(r["run"],int(r["source_event_row"]),int(r["native_sample_0based"]),r["cue"])
                  for r in csv.DictReader(stream,delimiter="\t") if r["retained"]=="True"]
    actual=[(r["run"],int(r["source_event_row"]),int(r["native_sample_0based"]),r["cue"]) for r in kept_rows]
    assert actual==expected
    support=max((len(w)-1)//2 for w in mne.time_frequency.morlet(
                rate,FREQUENCIES,n_cycles=FREQUENCIES/2,zero_mean=True))
    decimation=4
    pad=((support+decimation-1)//decimation)*decimation
    left,right=EPOCH_RANGE
    expanded=mne.Epochs(raw,events[chosen],event_id=CODES,tmin=left-pad/rate,tmax=right+pad/rate,
                        baseline=BASELINE,preload=True,reject_by_annotation=True,verbose="ERROR")
    np.testing.assert_array_equal(expanded.events,events[chosen])
    picks=np.flatnonzero(np.any(~np.isnan(labels),axis=0))
    repair=[ch for ch,keep in zip(_get_interp_chs(labels,channels,picks),use) if keep]
    _interpolate_bad_epochs(expanded,interp_channels=repair,picks=picks,dots=None,verbose=False)
    assert {c:len(expanded[c]) for c in CODES}==previous["retained_counts"]
    report("saved_trial_interpolation_restored")
    return expanded, rate, support, pad


def supported_power(epochs,out,expected_times,rate,half,pad):
    corrected, raw_power={},{}
    indices=slice(pad//4,pad//4+len(expected_times))
    for cue in CODES:
        average=epochs[cue].compute_tfr(method="morlet",freqs=FREQUENCIES,n_cycles=FREQUENCIES/2,
                       output="power",average=True,return_itc=False,zero_mean=True,decim=4,n_jobs=1,verbose="ERROR")
        np.testing.assert_array_equal(average.times[indices],expected_times)
        baseline=(average.times>=BASELINE[0])&(average.times<=BASELINE[1])
        used=np.zeros(len(average.times),dtype=bool)
        used[indices]=True
        needed=average.times[baseline|used]
        assert needed[0]-epochs.times[0]>=half/rate-1e-12 and epochs.times[-1]-needed[-1]>=half/rate-1e-12
        power=average.data
        base=power[...,baseline].mean(axis=-1,keepdims=True)
        assert np.isfinite(base).all() and (base>0).all()
        expected=np.log10(power[...,indices]/base)
        raw_power[cue]=power[...,indices].copy()
        corrected[cue]=average.apply_baseline(BASELINE,mode="logratio",verbose="ERROR").data[...,indices].copy()
        np.testing.assert_allclose(corrected[cue],expected,rtol=0,atol=1e-12)
    left,right=([average.ch_names.index(c) for c in group] for group in (LEFT_ROI,RIGHT_ROI))
    a,b=(corrected[k] for k in CODES)
    diff=(a[left]-a[right]+b[right]-b[left])/2
    f=(FREQUENCIES>=8)&(FREQUENCIES<=13)
    t=(expected_times>=.4)&(expected_times<=.8)
    mean=float(diff[:,f][:,:,t].mean())
    np.savez_compressed(out/"tfr.npz",freqs_hz=FREQUENCIES,times_s=expected_times,channels=average.ch_names,
                        left_raw=raw_power["left"],right_raw=raw_power["right"],
                        left_logratio=a,right_logratio=b,ipsilateral_minus_contralateral_logratio=diff)
    return mean
