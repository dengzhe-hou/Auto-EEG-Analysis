"""Explicit cluster-threshold conversion and TFCE point-output mapping."""
import numpy as np
from scipy.stats import t


def cluster_t_threshold(*, n_observations, cluster_forming_alpha, tail):
    """Convert an approved cluster-forming alpha to a t threshold, not FWER."""
    if n_observations < 2 or not 0 < cluster_forming_alpha < 1 or tail not in (-1, 0, 1):
        raise ValueError("Supply N>=2, a cluster-forming alpha in (0,1), and tail -1/0/1")
    df = n_observations - 1
    probability = (cluster_forming_alpha if tail == -1 else
                   1 - cluster_forming_alpha / 2 if tail == 0 else
                   1 - cluster_forming_alpha)
    return float(t.ppf(probability, df))


def tfce_p_map(statistic, clusters, p_values):
    """Map TFCE's singleton point masks to the actual statistic grid.

    Use MNE out_type='mask'. The p-values are a flat sequence associated with
    the returned masks, not necessarily ordered like an already shaped image.
    This function is specific to TFCE singleton clusters, not cluster-sum p's.
    """
    shape = np.shape(statistic)
    p_values = np.asarray(p_values, dtype=float)
    if len(clusters) != p_values.size:
        raise ValueError("Each returned TFCE point mask needs its corresponding p-value")
    result = np.full(shape, np.nan)
    occupied = np.zeros(shape, dtype=bool)
    for cluster, value in zip(clusters, p_values):
        mask = np.asarray(cluster)
        if mask.dtype != bool or mask.shape != shape or np.count_nonzero(mask) != 1:
            raise ValueError("Use TFCE singleton masks in the statistic grid, out_type='mask'")
        if np.any(occupied & mask):
            raise ValueError("A TFCE point was mapped more than once")
        result[mask] = value
        occupied |= mask
    if not occupied.all():
        raise ValueError("TFCE point masks do not cover the full statistic grid")
    return result


def paired_window_contrasts(a, b, *, roi, window_s):
    """Join condition arrays by ID and return one within-participant B-minus-A ROI mean in µV."""
    import numpy as np
    if not np.array_equal(a["times_s"], b["times_s"]) or not np.array_equal(a["channels"], b["channels"]):
        raise ValueError("The conditions need a common time grid and channel order")
    left, right = ({str(pid): i for i, pid in enumerate(x["subjects"])} for x in (a, b))
    if len(left) != len(a["subjects"]) or len(right) != len(b["subjects"]):
        raise ValueError("Each participant must appear once per condition")
    ids = sorted(left.keys() & right.keys())
    ch = [list(a["channels"]).index(name) for name in roi]
    times = a["times_s"]
    mask = (times >= window_s[0]) & (times <= window_s[1])
    if not ids or not ch or not mask.any():
        raise ValueError("No matched participants, channels or native samples in the requested ROI/window")
    da = a["values_uV"][[left[p] for p in ids]][:,ch,:][:,:,mask]
    db = b["values_uV"][[right[p] for p in ids]][:,ch,:][:,:,mask]
    values = (db-da).mean(axis=(1,2))
    return {"subjects": ids, "excluded_unmatched": sorted(left.keys() ^ right.keys()),
            "n_paired": len(ids), "contrast_uV": values.tolist(), "mean_uV": float(values.mean())}
