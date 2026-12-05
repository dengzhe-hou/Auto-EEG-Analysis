"""PURSUE MMN calculation on native source event rows."""

from collections import Counter
import csv
import re

import mne
import numpy as np

from ..delivery import read_json, write_json

SOURCE_URL = "https://openneuro.org/datasets/ds007069"
ROI = ("Fz", "Cz")
CODES = {"deviant": 70, "standard": 80}
TIMING = {"epoch_s": [-0.2, 0.5], "baseline_s": [-0.2, 0.0], "roi_window_s": [0.100, 0.250]}
PREPROCESS = {"bandpass": [0.1, 30.0], "output_rate_hz": 256.0, "reference": "scalp average",
              "ica": False, "ransac": False, "epoch_peak_to_peak_limit_uV": 100,
              "minimum_deviants": 50, "minimum_standards": 150}

def native_stimulus_samples(raw):
    observations = []
    assert len(raw.annotations.onset) == len(raw.annotations.description)
    for onset, annotation in zip(raw.annotations.onset, raw.annotations.description):
        code = re.fullmatch(r"(?:Stimulus/)?(?:S\s*)?(70|80)(?:\.0)?", annotation)
        if code:
            sample = int(raw.time_as_index([onset - raw.first_time], use_rounding=True)[0])
            observations.append((sample,int(code[1])))
    return observations


def analyse(row, source, output):
    output.mkdir(parents=True)
    recording = source / row["signal"]
    table = source / (row["stem"]+"_events.tsv")
    with table.open(newline="",encoding="utf-8-sig") as f:
        targets = [(i,r) for i,r in enumerate(csv.DictReader(f,delimiter="\t"),1) if r["value"] in {"70","80"}]
    with mne.io.read_raw_eeglab(recording,preload=True,verbose="ERROR") as raw:
        sr = float(raw.info["sfreq"])
        assert sr==row["sampling_hz"] and raw.first_samp==0
        original = [(int(round(float(r["onset"])*sr)), int(r["value"])) for _,r in targets]
        offsets = {int(float(r["sample"]))-pos for (_,r),(pos,_) in zip(targets,original)}
        assert offsets in ({0},{1}), (row["subject"],offsets)
        verified = native_stimulus_samples(raw)
        if verified != original:
            raise ValueError(f"{row['subject']} native stimulus positions differ from the BIDS source table, "
                             f"embedded n={len(verified)}, table n={len(original)}, "
                             f"first raw {verified[:3]}, first table {original[:3]}")
        raw.pick(row["scalp_channels"])
        assert raw.ch_names==row["scalp_channels"] and set(raw.get_channel_types())=={"eeg"}
        raw.set_montage("standard_1020",match_case=False,on_missing="raise",verbose="ERROR")
        raw.filter(.1,30.,method="fir",phase="zero",n_jobs=1,verbose="ERROR")
        raw.resample(256.,n_jobs=1,verbose="ERROR")
        raw.set_eeg_reference("average",projection=False,verbose="ERROR")
        events=np.array([(round(float(r["onset"])*256),0,int(r["value"])) for _,r in targets],dtype=np.int64)
        epochs=mne.Epochs(raw,events,event_id=CODES,tmin=-.2,tmax=.5,baseline=(-.2,0.),
                          reject={"eeg":100e-6},reject_by_annotation=True,preload=True,verbose="ERROR")
        counts={name:len(epochs[name]) for name in CODES}
        keep_indices=set(epochs.selection)
        code_name={n:k for k,n in CODES.items()}
        assert len(targets) == len(original) == len(events)
        with (output/"trial-audit.tsv").open("x",encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream,delimiter="\t")
            writer.writerow(("source_event_row","native_sample_0based","analysis_sample_0based","condition","retained"))
            for idx,((i,_),(native,code),(sample,_,_)) in enumerate(zip(targets,original,events)):
                writer.writerow((i,native,sample,code_name[code],idx in keep_indices))
        retained=Counter(code_name[int(events[i,2])] for i in keep_indices)
        assert all(counts[name]==retained[name] for name in counts)
        eligible=counts["deviant"]>=50 and counts["standard"]>=150
        metric=None
        if eligible:
            dev,std=(epochs[cond].average().data for cond in CODES)
            times=epochs.times.copy()
            mask=(times>=.10)&(times<=.25)
            roi=[epochs.ch_names.index(name) for name in ROI]
            a=dev[roi][:,mask]
            b=std[roi][:,mask]
            metric=float((a-b).mean()*1e6)
            np.testing.assert_allclose(metric,(a.mean()-b.mean())*1e6,atol=1e-11,rtol=0)
            np.savez_compressed(output/"waveforms.npz",dev_V=dev,std_V=std,times_s=times,channels=epochs.ch_names)
    result={"subject":row["subject"],"source":row["signal"],"native_events_match":True,
            "event_source_sample_offset":next(iter(offsets)),"raw_counts":row["source_counts"],
            "retained_counts":counts,"eligible":eligible,"roi_amplitude_uV":metric,"model_calls":0}
    write_json(output/"SUBJECT_REFERENCE.json",result)
    print(result,flush=True)
    return result
