"""PURSUE participant inclusion and approved group inference."""

from collections import Counter
import csv
import json

import mne
import numpy as np
from scipy import stats

from .mmn_participant import PREPROCESS, ROI, TIMING, SOURCE_URL
from ..delivery import read_json, write_json


def check_trials(path, outcome):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    all_events = Counter(r["condition"] for r in rows)
    kept = Counter(r["condition"] for r in rows if r["retained"] == "True")
    assert all_events == outcome["raw_counts"]
    assert all(kept[condition] == count for condition, count in outcome["retained_counts"].items())
    source_rows = [int(r["source_event_row"]) for r in rows]
    assert source_rows == sorted(set(source_rows)) and min(source_rows) >= 1
    native = [int(r["native_sample_0based"]) for r in rows]
    np.testing.assert_array_equal([int(r["analysis_sample_0based"]) for r in rows],
                                  np.rint(np.asarray(native) * (256. / 500.)))
    qualifies = kept["deviant"] >= 50 and kept["standard"] >= 150
    assert qualifies == outcome["eligible"], outcome["subject"]
    return qualifies


def group_reference(work, raw_root, plan):
    source = read_json(work / "INPUTS.json")
    saved = read_json(work / "RESULTS.json")
    case = source["case"]
    participants = [r["subject"] for r in plan["participants"]]
    requested = len(participants)
    assert list(ROI) == source["roi"] == saved["roi"]
    assert TIMING == source["timing"] and PREPROCESS == source["preprocess"]
    assert saved["records"] == len(source["records"]) == len(saved["results"]) == requested
    differences, deviant, standard, subjects, scalar = [], [], [], [], []
    input_plan = []
    for record, item in zip(source["records"], saved["results"]):
        identifier = record["subject"]
        assert identifier == item["subject"] and identifier in participants
        assert record["signal"] == item["source"] and item["native_events_match"]
        assert record["sampling_hz"] == 500, identifier
        assert (raw_root / record["signal"]).is_file()
        assert item == read_json(work / identifier / "SUBJECT_REFERENCE.json")
        input_plan.append({"subject": identifier, "recording": str(raw_root / record["signal"]),
                           "events": str(raw_root / (record["stem"] + "_events.tsv")),
                           "channels": str(raw_root / (record["stem"] + "_channels.tsv"))})
        if not check_trials(work / identifier / "trial-audit.tsv", item):
            continue
        with np.load(work / identifier / "waveforms.npz", allow_pickle=False) as data:
            labels, time = data["channels"].tolist(), data["times_s"]
            if not subjects:
                channels, times = labels, time
            assert labels == channels
            np.testing.assert_array_equal(time, times)
            diff = data["dev_V"] - data["std_V"]
            mask = (times >= TIMING["roi_window_s"][0]) & (times <= TIMING["roi_window_s"][1])
            picks = [channels.index(name) for name in ROI]
            metric = float(diff[picks][:, mask].mean() * 1e6)
            np.testing.assert_allclose(metric, item["roi_amplitude_uV"], rtol=0., atol=1e-10)
            differences.append(diff)
            deviant.append(data["dev_V"])
            standard.append(data["std_V"])
        scalar.append(metric)
        subjects.append(identifier)
    assert len(subjects) == saved["eligible"] and len(set(subjects)) == len(subjects)
    if len(subjects) < 2:
        raise ValueError(f"{case} requires multiple eligible participants for a group statistic")

    X = np.stack(differences)
    info = mne.create_info(channels, PREPROCESS["output_rate_hz"], ch_types="eeg")
    info.set_montage("standard_1020", match_case=False)
    adjacency, names = mne.channels.find_ch_adjacency(info, ch_type="eeg")
    assert names == channels
    n = len(subjects)
    threshold = -float(stats.t.ppf(.95, n - 1))
    t, clusters, cluster_p, null = mne.stats.spatio_temporal_cluster_1samp_test(
        X[:, :, mask].transpose(0, 2, 1), threshold=threshold, tail=-1, adjacency=adjacency,
        n_permutations=5000, seed=42, out_type="mask", n_jobs=1, verbose=False)
    grand_mean = float(np.mean(scalar))
    grand_sem = float(np.std(scalar, ddof=1) / np.sqrt(n))
    np.testing.assert_allclose(grand_mean, X.mean(0)[picks][:, mask].mean() * 1e6, rtol=0., atol=1e-10)
    stat = stats.ttest_1samp(scalar, 0)
    np.testing.assert_allclose(stat.statistic, grand_mean / grand_sem, rtol=0., atol=1e-10)
    dest = work / case
    dest.mkdir(parents=True)
    np.savez_compressed(dest / "group-reference.npz", subjects=subjects, channels=channels, times_s=times,
                        deviant_V=np.stack(deviant), standard_V=np.stack(standard), difference_V=X,
                        mean_uV=scalar, cropped_times_s=times[mask], t_observed=t, null=null,
                        cluster_masks=np.array(clusters, dtype=bool).reshape((-1, *t.shape)), cluster_p=cluster_p)
    result = {"case": case, "source": SOURCE_URL, "roi": list(ROI), "recordings": len(input_plan),
              "participants_for_group_statistic": n, "excluded_by_trial_threshold": [
                  i["subject"] for i in saved["results"] if not i["eligible"]],
              "mean_deviant_minus_standard_uV": grand_mean, "sem_uV": grand_sem, "roi_t": float(stat.statistic),
              "roi_t_p_two_sided": float(stat.pvalue), "cluster_threshold": threshold,
              "clusters_p": cluster_p.tolist(), "permutation_seed": 42, "n_permutations_requested": 5000,
              "n_permutation_statistics": len(null), "saved_trials_and_numerics_checked": True, "model_calls": 0}
    write_json(dest / "GROUP_REFERENCE.json", result)
    print(json.dumps(result), flush=True)
    return case, input_plan, result
