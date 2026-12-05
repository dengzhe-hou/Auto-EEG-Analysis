"""Fit and apply an independently calibrated, polarity-invariant microstate model."""

import importlib.util
from pathlib import Path

import numpy as np

from .resting_block_analysis import summarize_microstates
from .resting_cleaning import clean_blocks


def preparation_module(path):
    spec = importlib.util.spec_from_file_location("microstate_preparation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibrate(raw_blocks, channels, plan, preparation_path, output):
    from pycrostates.cluster import ModKMeans
    from pycrostates.io import ChData

    preparation = preparation_module(preparation_path)
    cleaned, evidence = clean_blocks(raw_blocks, plan["cleaning"])
    fitted = []
    for block in cleaned:
        _, peaks, audit = preparation.prepare_peaks(block, channels=channels, **plan["gfp"])
        fitted.append((peaks, audit))
    shared = fitted[0][0].info.copy()
    for peaks, _ in fitted:
        assert peaks.ch_names == channels
        for from_ref, from_block in zip(shared["chs"], peaks.info["chs"], strict=True):
            np.testing.assert_allclose(from_ref["loc"], from_block["loc"], equal_nan=True)
    all_fitted = ChData(np.concatenate([pk.get_data() for pk, _ in fitted], axis=1), shared)
    model = ModKMeans(n_clusters=plan["clustering"]["n_clusters"],
                       n_init=plan["clustering"]["n_init"],
                       random_state=plan["clustering"]["seed"])
    model.fit(all_fitted, n_jobs=1, verbose="ERROR")
    if plan.get("alignment_template") is not None:
        from scipy.optimize import linear_sum_assignment
        with np.load(Path(plan["alignment_template"]), allow_pickle=False) as known:
            assert known["channels"].tolist() == channels
            names = known["map_names"].tolist()
            expected = known["maps"]
        centers = model.cluster_centers_
        k = len(names)
        assert centers.shape == expected.shape and len(centers) == k
        correlations = np.corrcoef(expected, centers)[:k, k:]
        _, order = linear_sum_assignment(-np.abs(correlations))
        model.reorder_clusters(order=order.tolist())
        model.rename_clusters(new_names=names)
    else:
        model.rename_clusters(new_names=plan["calibration_map_labels"])
    assert sum(block.get_data(reject_by_annotation="omit").shape[-1] / block.info["sfreq"]
               for block in cleaned) >= plan["minimum_clean_seconds"]
    model.save(output)
    return {"calibration_cleaning": evidence, "calibration_gev": float(model.GEV_),
            "peak_counts": [a["n_selected"] for _, a in fitted],
            "map_names": list(model.cluster_names), "model_file": str(output)}


def measure(raw_blocks, channels, model, plan, preparation_path):
    shared = preparation_module(preparation_path) if preparation_path is not None else None
    cleaned, cleaning = clean_blocks(raw_blocks, plan["cleaning"])
    blocks, audits = [], []
    valid_seconds = 0.
    for raw in cleaned:
        raw.pick(channels)
        assert raw.ch_names == channels
        usable = raw.get_data(reject_by_annotation="omit").shape[-1]
        valid_seconds += usable / raw.info["sfreq"]
        settings = plan["smoothing"]
        if shared is None:
            assert settings["half_window"]["unit"] == settings["min_segment"]["unit"] == "ms"
            rate = raw.info["sfreq"]
            predict = {
                "factor": settings["factor"], "tol": settings["tol"],
                "half_window_size": int(np.rint(rate * settings["half_window"]["value"] / 1000)),
                "min_segment_length": int(np.rint(rate * settings["min_segment"]["value"] / 1000)),
                "reject_edges": settings["reject_edges"],
                "reject_by_annotation": settings["reject_by_annotation"],
            }
            labels = model.predict(raw, **predict)
            audit = {"sfreq": float(rate), "approved_settings": settings, "predict_kwargs": predict}
        else:
            labels, audit = shared.backfit_microstates(raw, model, settings=settings)
        blocks.append((labels, raw.get_data()))
        audits.append(audit)
    if valid_seconds < plan["minimum_clean_seconds"]:
        return {"status": "insufficient_data", "valid_recorded_seconds": valid_seconds,
                "cleaning": cleaning, "backfit": audits}, None
    rate = cleaned[0].info["sfreq"]
    assert all(r.info["sfreq"] == rate for r in cleaned)
    result = summarize_microstates(blocks, list(model.cluster_names), rate)
    result.update(status="computed", valid_recorded_seconds=valid_seconds, cleaning=cleaning, backfit=audits)
    arrays = {f"labels_block_{i:02d}": np.asarray(s.labels) for i, (s, _) in enumerate(blocks, 1)}
    arrays.update(channels=np.asarray(channels), maps=model.cluster_centers_)
    return result, arrays
