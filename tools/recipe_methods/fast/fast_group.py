"""Approved FAST ERP group contrasts, statistics and evidence arrays."""

import csv
import json

import mne
import numpy as np
from scipy import stats

INVERSION_ROI = ("P8", "PO8", "P10")


def save_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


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


def fast_stats(input_data, config):
    plan = config["fast_inversion"]
    time = input_data["times_s"]
    names = input_data["channels"].tolist()
    right = INVERSION_ROI
    rois = (("P7", "P8", "PO7", "PO8", "P9", "P10"), right, right)
    fields = ("face_minus_object", "inverted_minus_upright_face", "interaction")
    tests, result = [], {}
    for index, (measure, roi) in enumerate(zip(fields, rois)):
        ti = between(time, plan["window_s"][index])
        selected = [names.index(name) for name in roi]
        samples = input_data[measure][:, selected, :][:, :, ti].transpose(0, 2, 1) * 1e6
        adjacency = mne.stats.combine_adjacency(len(ti), channel_graph(roi))
        test, evidence = cluster_test(samples, adjacency, measure, plan["tail"][index],
                                      plan["family_alpha"] / plan["claims"], config)
        tests.append(test)
        evidence.update(times_s=time[ti], samples=samples, channels=roi)
        result[measure] = evidence
    conditions = input_data["condition_names"].tolist()
    waves = input_data["condition_waveforms_V"]
    ti = between(time, plan["latency"]["time_s"])
    roi = [names.index(ch) for ch in right]
    peaks = {}
    for condition in ("face_upright", "face_inverted"):
        curve = waves[:, conditions.index(condition), :, :][:, roi, :].mean(axis=1)
        peaks[condition] = time[ti][np.argmin(curve[:, ti], axis=-1)]
    report = {"subjects": input_data["subjects"].tolist(), "tests": tests,
              "latency_mode": plan["latency"]["use"], "latencies_s": {k:v.tolist() for k,v in peaks.items()},
              "latency_inverted_minus_upright_s": (peaks["face_inverted"]-peaks["face_upright"]).tolist()}
    return report, result


def n170_faces(inputs, cfg, plan, output):
    with np.load(inputs, allow_pickle=False) as data:
        names = data["channels"].tolist()
        timing = data["times_s"]
        roi = [names.index(c) for c in plan["roi"]]
        time = between(timing, plan["mean_window_s"])
        delta = data["face_minus_object"][:, roi][:, :, time] * 1e6
        graph = mne.stats.combine_adjacency(len(time), channel_graph(plan["roi"]))
        test, evidence = cluster_test(delta.transpose(0,2,1), graph, "face_selectivity", -1, .05, cfg)
        n = len(delta)
        per = delta.mean(axis=(1, 2))
        topography = data["face_minus_object"][:, :, time].mean(axis=(0, 2)) * 1e6
        all_cond = data["condition_waveforms_V"][:, :, roi, :].mean(axis=2) * 1e6
        face = all_cond[:, :2, :].mean(axis=1)
        objects = all_cond[:, 2:, :].mean(axis=1)
        np.testing.assert_allclose((face[:,time]-objects[:,time]).mean(axis=1), per, atol=1e-12, rtol=1e-11)
        out = {"subjects":data["subjects"].tolist(), "roi":plan["roi"], "window_s":plan["mean_window_s"],
               "contrast":"face minus object, orientations equally weighted in each category",
               "mean_uV":float(per.mean()), "sem_uV":float(per.std(ddof=1)/np.sqrt(n)), "tests":[test]}
        output.mkdir()
        save_json(output / "result.json", out)
        np.savez_compressed(output / "evidence.npz", **evidence, times_s=timing, ROI=np.asarray(plan["roi"]),
                            face_uV=face, objects_uV=objects, participant_difference_uV=per, window_indices=time,
                            mean_topography_uV=topography, channels=np.asarray(names))
        with (output / "participant_n170.tsv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(("participant", "face_minus_object_uV"))
            writer.writerows(zip(out["subjects"], per, strict=True))
    return out


def assemble(people, participants, output):
    """Build group evidence from the individual waveforms and exclusions just produced."""
    subjects, excluded, waves = [], {}, []
    for person in people:
        subject = person["subject"]
        directory = participants / subject
        result = json.loads((directory / "SUBJECT_REFERENCE.json").read_text(encoding="utf-8-sig"))
        if result["subject"] != subject:
            raise ValueError(f"Participant record does not match its source ID {subject}")
        if not result["eligible"]:
            excluded[subject] = result.get("reason", "Fewer than 60 retained trials in one or more conditions")
            continue
        with np.load(directory / "waveforms.npz", allow_pickle=False) as data:
            if not waves:
                names = data["channels"]
                times = data["times_s"]
            np.testing.assert_array_equal(names, data["channels"])
            np.testing.assert_array_equal(times, data["times_s"])
            waves.append(np.stack([data[name] for name in CONDITION_NAMES]))
        subjects.append(subject)
    if len(subjects) < 2:
        raise ValueError("Fewer than two participants passed the fixed FAST trial and cleaning requirements")
    waveforms = np.stack(waves)
    face_upright, face_inverted, object_upright, object_inverted = waveforms.transpose(1, 0, 2, 3)
    np.savez_compressed(
        output, subjects=subjects, times_s=times, channels=names,
        condition_names=CONDITION_NAMES, condition_waveforms_V=waveforms,
        face_minus_object=(face_upright + face_inverted - object_upright - object_inverted) / 2,
        inverted_minus_upright_face=face_inverted - face_upright,
        interaction=(face_inverted - face_upright) - (object_inverted - object_upright),
    )
    return {"included": subjects, "excluded": excluded}


CONDITION_NAMES = ("face_upright", "face_inverted", "object_upright", "object_inverted")


def finish(people, workspace, config, face_plan):
    group_input = workspace / "GROUP_INPUTS.npz"
    output = workspace / "output"
    roster = assemble(people, workspace / "participants", group_input)
    if face_plan is None:
        with np.load(group_input, allow_pickle=False) as inputs:
            result, arrays = fast_stats(inputs, config)
        output.mkdir()
        save_json(output / "result.json", result)
        np.savez_compressed(output / "evidence.npz", **{
            f"{name}__{field}": value for name, evidence in arrays.items()
            for field, value in evidence.items()
        })
    else:
        result = n170_faces(group_input, config, face_plan, output)
    if result["subjects"] != roster["included"]:
        raise ValueError("The group analysis participant IDs disagree with the eligibility record")
    save_json(workspace / "input_eligibility.json", roster)
    return roster
