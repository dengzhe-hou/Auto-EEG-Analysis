"""Generate the planned paired six-feature comparisons from saved participant evidence."""

import csv

import mne
import numpy as np
from scipy import stats

from .compute_propofol_reference_features import SHORT_METRICS
from ..delivery import read_json, write_json

STATES = ("awake", "sedated")
METRICS = (*SHORT_METRICS, "omega", "aperiodic_exponent")


def aggregate(rows):
    awake = np.vstack([row['awake'] for row in rows])
    sedated = np.vstack([row['sedated'] for row in rows])
    difference = sedated-awake
    n, k = difference.shape
    means = difference.mean(axis=0)
    se = difference.std(ddof=1,axis=0)/np.sqrt(n)
    assert np.all(se>0)
    statistic, p_raw = stats.ttest_rel(sedated,awake,axis=0)
    np.testing.assert_allclose(statistic,means/se,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(p_raw,2*stats.t.sf(np.abs(means/se),n-1),atol=1e-12,rtol=1e-12)
    significant,p_fdr = mne.stats.fdr_correction(p_raw,alpha=.05,method='indep')
    order = np.argsort(p_raw)
    expected = np.empty(k)
    expected[order] = np.minimum(1.,np.minimum.accumulate((p_raw[order]*k/np.arange(1,k+1))[::-1])[::-1])
    np.testing.assert_allclose(p_fdr,expected,atol=1e-12,rtol=0)
    assert np.array_equal(significant,p_fdr < .05)
    return awake, sedated, [
        {'metric':metric,'awake_mean_of_state_medians':float(awake[:,i].mean()),
         'sedated_mean_of_state_medians':float(sedated[:,i].mean()),
         'mean_difference_sedated_minus_awake':float(means[i]),'difference_sem':float(se[i]),
         'paired_t':float(statistic[i]),'degrees_of_freedom':n-1,
         'p_two_sided':float(p_raw[i]),'p_fdr':float(p_fdr[i])}
        for i,metric in enumerate(METRICS)
    ]


def completed_feature_summary(path, witness):
    with np.load(path, allow_pickle=False) as data:
        short, long = data["short_values"], data["aperiodic_exponent"]
        assert np.isfinite(short).all() and np.isfinite(long).all()
        assert tuple(data["short_metric_names"]) == SHORT_METRICS
        values = {key: float(np.median(short[:, i, :].mean(axis=1)))
                  for i, key in enumerate(SHORT_METRICS)}
        values.update(omega=float(np.median(data["omega"])),
                      aperiodic_exponent=float(np.median(long.mean(axis=1))))
        return {"window_count_5_s": len(short), "window_count_16_s": len(long),
                "channels": data["channels"].tolist(), "state_medians": values,
                "sample_entropy_pair_count_checked": witness}


def finish(task, work):
    subjects, rows = [], []
    assert tuple(task["metrics"]) == METRICS
    for person in task["subjects"]:
        subject = person["subject"]
        folder = work / "participants" / subject / "delivery"
        result = read_json(folder / "result.json")
        assert result["subject"] == subject
        metrics = {}
        for state in STATES:
            reported = result["states"][state]
            summary = completed_feature_summary(
                folder / state / "FEATURES.npz", reported["sample_entropy_pair_count_checked"])
            values = [summary["state_medians"][metric] for metric in METRICS]
            np.testing.assert_allclose(values, [reported["state_medians"][metric] for metric in METRICS],
                                       rtol=0, atol=1e-12, err_msg=f"{subject} {state}")
            metrics[state] = values
        subjects.append(subject)
        rows.append(metrics)
    awake, sedated, summary = aggregate(rows)
    with (work / "participant_metrics.tsv").open("x", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream, delimiter="\t")
        table.writerow(("subject", "state", *METRICS))
        for subject, base, treatment in zip(subjects, awake, sedated, strict=True):
            table.writerow((subject, "awake", *base))
            table.writerow((subject, "sedated", *treatment))
    write_json(work / "statistical_results.json", {
        "case": task["case"], "subjects": subjects, "contrast": task["contrast"], "metrics": summary,
    })
