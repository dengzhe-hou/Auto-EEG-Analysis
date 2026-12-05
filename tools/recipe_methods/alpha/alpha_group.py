"""Aggregate accepted participants and fit the approved spatial-attention group tests."""

from collections import Counter
import csv

import mne
import numpy as np
from scipy import sparse, stats

from .alpha_fit import LEFT_ROI as PAIR_LEFT, RIGHT_ROI as PAIR_RIGHT
from ..delivery import read_json, write_json


def between(grid, interval):
    low, high = interval
    return np.flatnonzero((grid >= low) & (grid <= high))


def channel_graph(names):
    info = mne.create_info(list(names), 1000, "eeg")
    info.set_montage("standard_1020")
    matrix, order = mne.channels.find_ch_adjacency(info, "eeg")
    assert list(names) == order
    return matrix


def cluster_test(samples, graph, name, tail, alpha, config):
    df = samples.shape[0] - 1
    cutoff = config["cluster_forming_alpha"]
    threshold = (stats.t.ppf(cutoff, df) if tail == -1 else
                 stats.t.ppf(1 - cutoff / (2 if tail == 0 else 1), df))
    observed, clusters, p_value, null = mne.stats.permutation_cluster_1samp_test(
        samples, threshold=threshold, tail=tail, n_permutations=config["permutations_requested"],
        seed=config["seed"], adjacency=graph, n_jobs=1, out_type="indices", verbose=False)
    scipy_t = stats.ttest_1samp(samples, 0, axis=0).statistic
    np.testing.assert_allclose(observed, scipy_t, rtol=1e-11, atol=1e-11)
    membership = [np.ravel_multi_index(c, observed.shape) for c in clusters]
    cluster_order = sorted(range(len(clusters)), key=lambda index: int(membership[index].min()))
    masks = np.zeros((len(clusters), observed.size), dtype=bool)
    for rank, index in enumerate(cluster_order):
        masks[rank, membership[index]] = True
    probabilities = p_value[cluster_order].tolist()
    report = {
        "name": name, "tail": tail, "df": df, "cluster_forming_threshold": float(threshold),
        "cluster_alpha": alpha, "permutations_requested": config["permutations_requested"],
        "null_count": len(null), "cluster_p": probabilities,
        "significant_clusters": [i for i, probability in enumerate(probabilities) if probability < alpha],
        "mean": float(samples.mean()), "shape": list(observed.shape),
    }
    arrays = {"t": observed, "cluster_masks": masks.reshape(len(clusters), *observed.shape),
              "null": np.sort(null)}
    return report, arrays


def alpha_stats(input_data, config):
    plan = config["alpha_attention"]
    primary = plan["primary"]
    frequency, time = input_data["freqs_hz"], input_data["times_s"]
    channels = input_data["paired_left"].tolist()
    assert channels == primary["left"] and input_data["paired_right"].tolist() == primary["right"]
    values = input_data["ipsilateral_minus_contralateral_logratio"].transpose(0, 2, 3, 1)
    ti = between(time, primary["time_s"])
    fi = between(frequency, primary["frequency_hz"])
    graph = channel_graph(channels)

    def run(indices, setting, frequency_edges, label):
        samples = values[:, indices][:, :, ti]
        adjacency = mne.stats.combine_adjacency(frequency_edges, len(ti), graph)
        test, evidence = cluster_test(samples, adjacency, label, setting["tail"], setting["alpha"], config)
        evidence.update(frequencies_hz=frequency[indices], times_s=time[ti], samples=samples)
        return test, evidence

    main, primary_data = run(fi, primary, len(fi), "alpha_lateralization")
    tests, results = [main], {"alpha": primary_data}
    if main["significant_clusters"]:
        secondary = plan["secondary"]
        parts = [between(frequency, band) for band in secondary["bands_hz"]]
        separate = []
        for part in parts:
            steps = np.ones(len(part) - 1)
            separate.append(sparse.diags([steps, steps], [-1, 1], shape=(len(part), len(part))))
        joint = sparse.block_diag(separate, format="coo")
        other, data = run(np.concatenate(parts), secondary, joint, "theta_beta_joint")
        tests.append(other)
        results["theta_beta"] = data
    report = {"subjects": input_data["participants"].tolist(), "tests": tests,
              "primary_measure": primary["measure"], "secondary_ran": len(tests) > 1}
    return report, results


def checked_person(item, folder, minimum, native_subject):
    identifier = item["subject"]
    receipt = read_json(folder / "SUBJECT_REFERENCE.json")
    assert receipt["subject"] == identifier
    assert receipt["native_runs"] == len(item["runs"]) == len(native_subject["runs"])
    expected = {}
    for run in native_subject["runs"]:
        for event in run["native_events"]:
            key = run["signal"], event["source_event_row"]
            assert key not in expected
            expected[key] = (int(event["native_sample_0based"]), event["cue"], event["input_eligible"])
    counts = Counter()
    seen = set()
    with (folder / "trial-audit.tsv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["run"], int(row["source_event_row"])
            assert key not in seen
            seen.add(key)
            sample, cue, input_ok = expected[key]
            assert (int(row["native_sample_0based"]), row["cue"]) == (sample, cue)
            if row["retained"] == "True":
                assert input_ok
                counts[cue] += 1
    assert seen == expected.keys()
    assert {side: counts[side] for side in ("left", "right")} == receipt["retained_counts"]
    eligible = min(counts[side] for side in ("left", "right")) >= minimum
    assert eligible == receipt["eligible"]
    if not eligible:
        return receipt, None
    with np.load(folder / "tfr.npz", allow_pickle=False) as data:
        channel_names = data["channels"].tolist()
        li = [channel_names.index(ch) for ch in PAIR_LEFT]
        ri = [channel_names.index(ch) for ch in PAIR_RIGHT]
        left_cue, right_cue = (data[key] for key in ("left_logratio", "right_logratio"))
        contrast = (left_cue[li] - left_cue[ri] + right_cue[ri] - right_cue[li]) / 2
        np.testing.assert_allclose(contrast, data["ipsilateral_minus_contralateral_logratio"],
                                   rtol=0, atol=1e-12)
        freq, time = data["freqs_hz"], data["times_s"]
        apply_f = (freq >= 8.) & (freq <= 13.)
        apply_t = (time >= .4) & (time <= .8)
        value = contrast[:, apply_f][:, :, apply_t].mean()
        np.testing.assert_allclose(value, receipt["alpha_lateralization_log10_ratio"], rtol=0, atol=1e-12)
    return receipt, (freq, time, contrast, value)


def finish(task, config, work):
    accepted, excluded = [], {}
    contrasts, values = [], []
    for person in task["people"]:
        subject = person["subject"]
        target = work / "participants" / subject
        native = {"runs": task["native_events"][subject]}
        record, output = checked_person(person, target, task["minimum_retained_per_side"], native)
        if output is None:
            excluded[subject] = record["retained_counts"]
            continue
        freq, time, contrast, value = output
        if accepted:
            np.testing.assert_array_equal(frequencies, freq)
            np.testing.assert_array_equal(times, time)
        else:
            frequencies, times = freq, time
        accepted.append(subject)
        contrasts.append(contrast)
        values.append(value)
    if len(accepted) < 2:
        raise ValueError(f"{task['case']} has too few participants meeting the cue trial minimum")
    inputs = {"participants": np.asarray(accepted), "freqs_hz": frequencies, "times_s": times,
              "paired_left": np.asarray(PAIR_LEFT), "paired_right": np.asarray(PAIR_RIGHT),
              "alpha_by_participant": np.asarray(values),
              "ipsilateral_minus_contralateral_logratio": np.stack(contrasts)}
    summary, evidence = alpha_stats(inputs, config)
    output = work / "group"
    output.mkdir()
    write_json(output / "result.json", summary)
    np.savez_compressed(output / "evidence.npz", **{
        f"{name}__{field}": data for name, arrays in evidence.items() for field, data in arrays.items()
    })
    if excluded:
        write_json(work / "input_eligibility.json", {"included": accepted, "excluded": excluded})
