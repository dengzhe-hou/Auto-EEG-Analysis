"""Fractional-area latency with explicitly selected measurement conventions."""
import numpy as np
from scipy.integrate import cumulative_trapezoid


def fractional_area_latency(signal, times, *, fraction, area_mode, polarity,
                            crossing, interpolation):
    """Integrate a supplied ROI trace using trapezoids and locate a crossing.

    No scientific choice has a default. ``signed`` retains opposite-polarity
    samples after orientation; ``positive`` clips the oriented trace at zero;
    ``absolute`` integrates absolute amplitude and requires polarity=None.
    ``first``/``last`` select upward crossings of the target cumulative area.
    ``sample`` returns the right sample; ``linear`` interpolates between the
    sampled cumulative-area values (not the original voltage samples).

    A signed cumulative area need not be monotonic. Do not sort it or use
    searchsorted: that would discard the chronological crossing structure.
    Inputs are already restricted to the approved ROI and measurement window.
    Use this helper only if these integration conventions match the plan.
    """
    signal = np.asarray(signal, dtype=float)
    times = np.asarray(times, dtype=float)
    if (signal.ndim != 1 or times.shape != signal.shape or len(times) < 2
            or not np.isfinite(signal).all() or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)):
        raise ValueError("Supply one finite trace and matching increasing times")
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("fraction must be explicitly selected between 0 and 1")
    if area_mode == "absolute":
        if polarity is not None:
            raise ValueError("Absolute area uses polarity=None")
        integrand = np.abs(signal)
    elif area_mode in ("signed", "positive"):
        if polarity not in ("positive", "negative"):
            raise ValueError("Signed/polarity-specific area requires a polarity")
        integrand = signal if polarity == "positive" else -signal
        if area_mode == "positive":
            integrand = np.maximum(integrand, 0)
    else:
        raise ValueError("Select signed, positive or absolute area explicitly")
    if crossing not in ("first", "last"):
        raise ValueError("Select first or last upward crossing explicitly")
    if interpolation not in ("sample", "linear"):
        raise ValueError("Select sample or linear interpolation explicitly")

    cumulative = cumulative_trapezoid(integrand, times, initial=0)
    total = float(cumulative[-1])
    if total <= 0:
        raise ValueError("No positive total area under the selected convention")
    target = float(fraction * total)
    right = np.flatnonzero((cumulative[:-1] < target)
                           & (cumulative[1:] >= target)) + 1
    index = int(right[0] if crossing == "first" else right[-1])
    latency = float(times[index])
    if interpolation == "linear":
        left = index - 1
        weight = (target - cumulative[left]) / (cumulative[index] - cumulative[left])
        latency = float(times[left] + weight * (times[index] - times[left]))
    return {"latency_s": latency, "total_area": total,
            "fraction": float(fraction), "area_mode": area_mode,
            "polarity": polarity, "crossing": crossing,
            "interpolation": interpolation, "integration": "trapezoid"}


def count_trials_by_condition(trial_audit, *, conditions=("A", "B")):
    """Count two planned conditions in their supplied order, preserving the A/B output fields."""
    if isinstance(conditions, str) or len(conditions) != 2:
        raise ValueError("Supply the two source condition names in planned A, B order")
    a, b = conditions
    if a == b or any(not isinstance(name, str) or not name.strip() for name in (a, b)):
        raise ValueError("Supply two distinct source condition names")
    candidates = {a: 0, b: 0}
    retained = {a: 0, b: 0}
    used = set()
    for row in trial_audit:
        source_row = int(row["event_row"])
        if source_row in used:
            raise ValueError("Duplicate source trial in the audit")
        used.add(source_row)
        side = row["condition"]
        if side not in candidates:
            raise ValueError(f"Unexpected source condition {side!r} for the planned pair {a!r}, {b!r}")
        candidates[side] += 1
        retained[side] += int(row["decision"] == "retained")
    return {"candidate_a": candidates[a], "candidate_b": candidates[b],
            "retained_a": retained[a], "retained_b": retained[b]}


def roster_from_cleaning(subjects, source_counts, cleaning_outcomes, *, conditions, minimum_per_condition):
    """Carry source-trial eligibility and the observed cleaning outcome of each participant into the group roster."""
    included, excluded = [], {}
    subjects, conditions = list(subjects), list(conditions)
    if len(set(subjects)) != len(subjects) or set(source_counts) != set(subjects) or not conditions:
        raise ValueError("Supply all planned participants and the source counts of the required conditions")
    for subject in subjects:
        counts = [source_counts[subject][condition] for condition in conditions]
        if min(counts) < minimum_per_condition:
            excluded[subject] = f"Source trials below {minimum_per_condition} per condition"
            continue
        outcome = cleaning_outcomes.get(subject)
        if not isinstance(outcome, dict) or type(outcome.get("eligible")) is not bool:
            raise ValueError(f"Finish the required cleaning and record its outcome for {subject}")
        if outcome["eligible"]:
            included.append(subject)
        else:
            reason = outcome.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"Record the observed cleaning failure for {subject}")
            excluded[subject] = reason
    return {"included": included, "excluded": excluded}
