"""Run the fixed FAST N170 recipe from the original BDF recordings."""

from pathlib import Path


def verify_plan(task, codes, dropped):
    expected = {
        "event_codes": codes,
        "analysis_filter_hz": [0.1, 30.0],
        "eeg_reference": "average",
        "epoch_s": [-0.2, 0.6],
        "baseline_s": [-0.2, 0.0],
        "min_trials_each": 60,
        "ica": {"fit_filter_hz": [1.0, 100.0], "variance": 0.99, "method": "infomax",
                "extended": True, "seed": 42, "iclabel_exclude": sorted(dropped), "iclabel_backend": "onnx"},
        "autoreject": {"random_state": 42, "n_jobs": 1},
    }
    for key, value in expected.items():
        if task[key] != value:
            raise ValueError(f"The supplied FAST recipe uses a different approved setting for {key}")


def participant_outputs(task, workspace, *, face_only):
    import onnxruntime
    from .fast_group import save_json
    from .fast_subject import CODES, DROP_LABELS, OneComponentICA, measure, native_counts
    from threadpoolctl import threadpool_limits

    verify_plan(task, CODES, DROP_LABELS)
    input_root = Path(task["data_root"])
    minimum = task["min_trials_each"]
    original = onnxruntime.InferenceSession

    def allocated_session(path, **kwargs):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return original(path, sess_options=options, **kwargs)

    onnxruntime.InferenceSession = allocated_session
    try:
        with threadpool_limits(limits=1):
            for person in task["people"]:
                subject = person["subject"]
                directory = workspace / "participants" / subject
                counts = native_counts(input_root, person)
                print(f"{subject} verified BDF source trial counts {counts}", flush=True)
                default = {"subject": subject, "eligible": False, "status": "unavailable",
                           "raw_counts": counts, "retained": None}
                if min(counts.values()) < minimum:
                    directory.mkdir(parents=True)
                    save_json(directory / "SUBJECT_REFERENCE.json", {
                        **default, "reason": "Source trials below 60 per condition"})
                    continue
                try:
                    measure(input_root, person, directory)
                except OneComponentICA as exc:
                    reason = ("The fixed 99% ICA rule yields one PCA component" if face_only
                              else "No valid ICA under the fixed 99% variance setting")
                    save_json(directory / "SUBJECT_REFERENCE.json", {
                        **default, "reason": reason, "first_component_variance_percent": exc.args[0]})
                    print(f"{subject} excluded. {reason}.", flush=True)
    finally:
        onnxruntime.InferenceSession = original
