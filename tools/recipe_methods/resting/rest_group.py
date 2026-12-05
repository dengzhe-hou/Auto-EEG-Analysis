"""Group statistics for the fixed spectral-connectivity and microstate recipes."""

import csv

import mne
import numpy as np
from scipy import stats

from ..delivery import read_json, write_json
from .resting_block_analysis import paired_wpli_fdr

STATES = ("eyes_open", "eyes_closed")
SPECTRAL_GRID = ("channels", "frequency_hz", "bands_hz", "edge_row", "edge_col")
SPECTRAL_VALUES = ("psd_V2_per_Hz", "absolute_band_V2", "relative_band_fraction",
                   "aperiodic_exponent", "unique_edges", "connectivity")
STAT_FIELDS = ("mean_difference", "p_value", "q_value", "rejected")


def spectral_input(records):
    grid = None
    arrays, alpha_peaks = {}, {}
    for state in STATES:
        values = {key: [] for key in SPECTRAL_VALUES}
        alpha_peaks[state] = []
        for subject, folder, result in records:
            with np.load(folder / f"{state}.npz", allow_pickle=False) as f:
                if grid is None:
                    grid = {key: f[key] for key in SPECTRAL_GRID}
                    assert np.array_equal(np.stack((grid["edge_row"], grid["edge_col"])),
                                          np.triu_indices(len(grid["channels"]), 1))
                for key, coordinate in grid.items():
                    np.testing.assert_array_equal(f[key], coordinate, err_msg=f"{subject} {state} {key}")
                expected = f["unique_edges"]
                dense = f["connectivity"]
                np.testing.assert_array_equal(dense[grid["edge_row"], grid["edge_col"]], expected)
                np.testing.assert_array_equal(dense[grid["edge_col"], grid["edge_row"]], expected)
                for key, samples in values.items():
                    actual = f[key]
                    assert np.isfinite(actual).all(), (subject, state, key)
                    samples.append(actual)
            alpha_peaks[state].append(result[state]["iaf_hz"])
        for key, samples in values.items():
            arrays[f"{state}_{key}"] = np.stack(samples)
        arrays[f"{state}_iaf_hz"] = np.asarray(alpha_peaks[state])
    return {**arrays, **grid, "participants": np.array([subject for subject, _, _ in records])}


def microstate_input(records):
    reference = None
    rows, counts, expected = [], [], []
    for subject, folder, result in records:
        scope = result["eyes_closed"]
        with np.load(folder / "eyes_closed.npz", allow_pickle=False) as f:
            maps, channels = f["maps"], f["channels"]
            if reference is None:
                reference = maps.copy(), channels.copy()
            np.testing.assert_array_equal(maps, reference[0], err_msg=subject)
            np.testing.assert_array_equal(channels, reference[1], err_msg=subject)
        order = [row["state"] for row in scope["per_state"]]
        if rows:
            assert order == [row["state"] for row in rows[-len(order):]]
        assert len(order) == len(maps)
        for item in scope["per_state"]:
            rows.append({"subject": subject, "labeled_seconds": scope["labeled_seconds"], **item})
        counts.append(scope["transition_counts"])
        expected.append(scope["transition_expected"])
    return rows, {"maps": reference[0], "channels": reference[1], "states": np.array(order),
                  "transition_counts": np.asarray(counts), "transition_expected": np.asarray(expected),
                  "participants": np.array([subject for subject, _, _ in records])}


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


def montage(names):
    info = mne.create_info(names, 250, "eeg")
    info.set_montage("standard_1020", match_case=False, on_missing="raise", verbose="ERROR")
    return info


def check_bh(p_value, q_value, rejected, alpha):
    ranked = np.argsort(p_value.ravel())
    n = len(ranked)
    corr = p_value.ravel()[ranked] * n / np.arange(1, n + 1)
    q = np.empty_like(corr)
    q[ranked] = np.minimum(1.0, np.minimum.accumulate(corr[::-1])[::-1])
    np.testing.assert_allclose(q.reshape(p_value.shape), q_value, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal((q <= alpha).reshape(p_value.shape), rejected)


def spectra_group(usable, plan):
    data = spectral_input(usable)
    cfg = plan["statistics"]
    frequency = data["frequency_hz"]
    low, high = cfg["cluster_band_hz"]
    bins = (frequency >= low) & (frequency <= high)
    channel = data["channels"].tolist()
    adjacency, order = mne.channels.find_ch_adjacency(montage(channel), ch_type="eeg")
    assert channel == order
    closed_psd, open_psd = [data[f"{s}_psd_V2_per_Hz"] for s in reversed(STATES)]
    difference = (closed_psd[:, :, bins].mean(axis=-1) - open_psd[:, :, bins].mean(axis=-1))
    cluster, numeric = cluster_test(difference, adjacency, "alpha_psd", cfg["cluster_tail"],
                                    cfg["cluster_forming_alpha"], cfg)
    con = paired_wpli_fdr(data["eyes_closed_unique_edges"], data["eyes_open_unique_edges"], cfg["fdr_alpha"])
    assert con["p_value"].shape == (len(channel) * (len(channel) - 1) // 2, 5)
    check_bh(con["p_value"], con["q_value"], con["rejected"], cfg["fdr_alpha"])
    data["alpha_psd_paired_difference_V2_per_Hz"] = difference
    data.update({f"cluster_{k}":v for k,v in numeric.items()})
    data.update({f"connectivity_{k}":con[k] for k in STAT_FIELDS})
    summary = {"paired_subjects": data["participants"].tolist(), "cluster": cluster,
               "connectivity_edges_per_band": len(data["edge_row"]),
               "connectivity_family_size": int(con["p_value"].size),
               "significant_edges_by_band": con["rejected"].sum(axis=0).tolist(),
               "contrast": cfg["contrast"], "fdr_family": cfg["fdr_family"]}
    return data, summary


def finish(task, plan, work, participants):
    case = task["case"]
    micro = task["calibration_template"] is not None
    wanted = {"eyes_closed"} if micro else set(STATES)
    usable, excluded, statuses = [], [], {}
    for person in task["cases"][case]:
        subject = person["subject"]
        folder = participants / subject
        receipt = read_json(folder / "RESULT.json")
        assert receipt["case"] == case and receipt["subject"] == subject
        states = receipt["states"]
        status = {label: result["status"] for label, result in states.items()}
        assert set(status) == wanted
        statuses[subject] = status
        if all(value == "computed" for value in status.values()):
            usable.append((subject, folder, states))
        else:
            excluded.append({"subject": subject, "states": status})
    if len(usable) < (1 if micro else 2):
        raise ValueError(f"{case} has too few participants passing the approved state requirements")
    if micro:
        rows, data = microstate_input(usable)
        summary = {"maps": data["states"].tolist(), "participants": data["participants"].tolist(),
                   "minimum_valid_seconds": plan["minimum_clean_seconds"], "continuous_transitions_only": True}
        with (work / "participant_microstates.tsv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    else:
        data, summary = spectra_group(usable, plan)
    summary.update(case=case, excluded=excluded, input_status=statuses)
    write_json(work / "result.json", summary)
    np.savez_compressed(work / "evidence.npz", **data)
