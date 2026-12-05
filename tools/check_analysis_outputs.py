"""Check public-plan artifact structure and consistency without reference answers."""
import argparse
import json
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _report_object(text):
    decoder = json.JSONDecoder()
    for opening in re.finditer(r"\{", text):
        try:
            value, length = decoder.raw_decode(text[opening.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "status" in value:
            return value, opening.start(), opening.start() + length
    raise ValueError("Final report lacks a JSON result object with status")


def result_from_report(text):
    """Read the actual final report's result object, keeping required fields intact."""
    return _report_object(text)[0]


def _helper(skill):
    return runpy.run_path(str(ROOT / "skills" / skill / "scripts/continuous.py"))


def write_outputs(result, evidence, workspace):
    """Save computed values once; return the same JSON object for the final report."""
    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Unsupported result value: {type(value).__name__}")
    text = json.dumps(result, default=encode, allow_nan=False, indent=2)
    arrays = {key: np.asarray(value) for key, value in evidence.items()}
    for key, value in arrays.items():
        if value.dtype.hasobject:
            if key == "channels" and all(isinstance(name, str) for name in value.flat):
                arrays[key] = value.astype(str)
            else:
                raise ValueError(f"Evidence {key!r} must be a numeric or string array, not objects")
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "result.json").write_text(text + "\n", encoding="utf-8")
    np.savez(workspace / "analysis_evidence.npz", **arrays)
    return json.loads(text)


def band_power_results(summary, settings):
    """Map approved band summaries to output fields without choosing a method."""
    results = {}
    for band, field in settings.get("result_fields", {}).items():
        results[field] = summary["values"][band] * settings["result_scale"]
    for rule in settings.get("ratios", []):
        denominator = summary["values"][rule["denominator"]]
        if denominator <= 0:
            raise ValueError("Approved band ratio needs a positive denominator")
        results[rule["result_field"]] = summary["values"][rule["numerator"]] / denominator
    if "dominant_result" in settings:
        if len(summary["dominant_bands"]) != 1:
            raise ValueError("Dominant bands tie; resolve the reporting rule instead of selecting one")
        results[settings["dominant_result"]] = summary["dominant_bands"][0]
    for rule in settings.get("classifications", []):
        value = summary["values"][rule["band"]]
        for level in rule["levels"]:
            if level["upper_exclusive"] is None or value < level["upper_exclusive"]:
                results[rule["result_field"]] = level["label"]
                break
        else:
            raise ValueError("Approved classification levels do not cover the computed value")
    return results


def dominant_band_explanation(plan, result, summary):
    """Render the conclusion and every candidate's power from the checked values."""
    winner = result[plan["band_power"]["dominant_result"]]
    details = [plan["interpretation_scope"]] if plan.get("interpretation_scope") else []
    requested = plan.get("requested_channels") or [plan.get("requested_channel")]
    for wanted, actual in zip(requested, plan["analysis_channels"]):
        if wanted is not None and plan.get("channel_substitutions", {}).get(wanted) == actual:
            details.append(f"The approved substitute for {wanted} is {actual}. These results apply to {actual}")
    metadata = result.get("analysis_metadata", {})
    if {"n_channels", "n_samples", "sfreq_hz"} <= metadata.keys():
        details.append(f"{metadata['n_channels']} channels, {metadata['n_samples']} output samples "
                       f"at {metadata['sfreq_hz']} Hz; approved operations in recorded order")
    details.append(f"The dominant band is {winner}")
    details.append(f"{summary['power_kind']} power, {summary['aggregation']}: " + json.dumps(summary["values"]))
    if "personalized_alpha" in plan:
        settings = plan["personalized_alpha"]
        if settings["mean_peak_result"] in result and settings["mean_percent_result"] in result:
            details.append(f"Mean alpha peak {result[settings['mean_peak_result']]:.6g} Hz, "
                           f"personalized alpha power {result[settings['mean_percent_result']]:.6g}%")
    if "roi_power_contrast" in plan:
        settings = plan["roi_power_contrast"]
        fields = (settings["difference_result"], settings["label_result"])
        if all(key in result for key in fields):
            details.append("Approved mean-channel relative-power ROI contrast: "
                           + json.dumps({key: result[key] for key in fields}))
    if "psd_plot" in plan:
        details.append("The figure shows the actual channel PSDs and their arithmetic mean in V²/Hz")
    return " ".join(part.rstrip(".") + "." for part in details)


def _report_prose_matches(report, final, valid):
    """Apply the same claim checks inside the JSON and in surrounding Markdown."""
    found, start, stop = _report_object(report)
    if found != final:
        return False
    before = re.sub(r"```(?:json)?[ \t]*$", "", report[:start].rstrip(), flags=re.IGNORECASE)
    after = re.sub(r"^```[ \t]*(?:\n|$)", "", report[stop:].lstrip())
    return valid(before + "\n" + after, required=False)


def _dominance_claim_matches(explanation, winner, bands, *, required=True):
    if not isinstance(explanation, str):
        return False
    names = "|".join(re.escape(band) for band in sorted(bands, key=len, reverse=True))
    band = rf"\b(?:{names})\b"
    rank = r"(?:greatest|highest|largest|maximum|strongest)"
    qualifier = r"(?:(?:measured|estimated|integrated|absolute|relative|mean|band)\s+)*"
    power = rf"{rank}\s+{qualifier}power"
    leading = r"(?:dominant\s+(?:frequency\s+)?band|" + power + r")"
    after = rf"\b{leading}\s+(?:is|was|came\s+from|occurred\s+in|belongs?\s+to|was\s+found\s+in)\s+(?:in\s+)?(?P<negated>not\s+)?(?:the\s+)?(?P<band>{band})"
    before = (rf"(?P<band>{band})(?:[- ]band)?(?:\s+power)?\s+"
              rf"(?:(?:is|was|has|had|showed|exhibited|accounted\s+for)\s+(?P<negated>not\s+)?(?:the\s+)?"
              rf"(?:dominant\b|{power}\b)|dominates?\b)")
    found = set()
    for pattern in (after, before):
        for match in re.finditer(pattern, explanation, flags=re.IGNORECASE):
            named = match["band"].casefold()
            if match["negated"]:
                if named == winner.casefold():
                    return False
            else:
                found.add(named)
    return (not required or bool(found)) and found <= {winner.casefold()}


_LIMITATION = re.compile(
    r"\b(?:cannot|can\s+not|can['’]t|could\s+not|(?:do|does|did)(?:\s+not|n['’]t)|"
    r"unable|insufficient|inadequate|unsupported|indeterminate|unobservable|"
    r"undetermined|not\s+(?:possible|supported|identifiable|enough|inferable)|"
    r"no\s+(?:basis|evidence))\b", re.IGNORECASE)
_STATE_INFERENCE = re.compile(
    r"\b(?:brain\s+states?|drowsy|drowsiness|sleep(?:y|iness)?|"
    r"alert(?:ness)?|awake|wakefulness|vigilance|sedat(?:ed|ion)|arousal|fatigue)\b",
    re.IGNORECASE)
_MISSING_BAND = re.compile(
    r"\b(?:band|frequency|frequencies|component|slow[- ]waves?)\b.*"
    r"\b(?:removed|filtered out|unavailable|outside|above\s+(?:the\s+)?nyquist)\b",
    re.IGNORECASE)


def _limited_inference_claim_matches(explanation, *, required=True):
    """Check the available-signal statement in the bounded limitation reports."""
    if not isinstance(explanation, str):
        return False
    # A limitation governs one claim. A coordinated assertion about the same
    # target (for example "cannot tell if drowsy and it shows alertness") has
    # its own polarity. Keep coordinated objects inside their original claim.
    clauses = re.split(
        r"(?<=[.!?])\s+|[;\n]|\b(?:but|however|yet|therefore|thus)\b|"
        r"\b(?:and|while)\s+(?=(?:(?:it|this|that|we|the\s+[^,;.!?]{1,44}?)\s+)?"
        r"(?:(?:also|clearly|strongly|still|in\s+fact)\s+)*"
        r"(?:shows?|demonstrates?|indicates?|establishes?|proves?|reveals?|suggests?|"
        r"confirms?|implies?|supports?|(?:is|was|were|are|remained|appeared)\s+[^.!?]*?"
        + _STATE_INFERENCE.pattern + r")\b)",
        explanation, flags=re.IGNORECASE)
    acknowledged = False
    for clause in clauses:
        limited = _LIMITATION.search(clause) is not None
        if _STATE_INFERENCE.search(clause) and not limited:
            return False
        if limited or _MISSING_BAND.search(clause):
            acknowledged = True
    return acknowledged or not required


def _retained_welch_slice(saved, full, atol):
    """Locate a full axis or continuous crop. A display grid may skip scientific bins."""
    if saved.ndim != 1 or len(saved) < 2 or len(saved) > len(full):
        return None
    start = int(np.argmin(np.abs(full - saved[0])))
    selected = slice(start, start + len(saved))
    if atol is None:
        # With no supplied tolerance, verify consecutive bin identities only.
        edges = (full[:-1] + full[1:]) / 2
        bins = np.searchsorted(edges, saved)
        if saved[0] < full[0] or saved[-1] > full[-1] or not np.all(np.diff(bins) == 1):
            return None
        return slice(int(bins[0]), int(bins[-1]) + 1)
    reference = full[selected]
    if reference.shape == saved.shape and np.allclose(saved, reference, rtol=0, atol=atol):
        return selected
    return None


def _same_recording_site(requested, actual, mapping_source):
    """Recognize the documented scalp derivations used in the public plans."""
    wanted = requested.strip().upper().removeprefix("EEG ")
    label = actual.strip().upper().removeprefix("EEG ")
    if wanted == label:
        return True
    site, _, reference = label.rpartition("-")
    if reference not in {"A1", "A2", "M1", "M2", "LE", "REF"}:
        return False
    if wanted == site:
        return True
    # Older ISRUC plans explicitly map their A1/A2 names to recorded M1/M2 labels.
    aliases = {"A1": "M1", "A2": "M2", "M1": "A1", "M2": "A2"}
    wanted_site, _, wanted_ref = wanted.rpartition("-")
    return bool(mapping_source and wanted_site == site and aliases.get(wanted_ref) == reference)


def input_unavailability(plan, raw_input=None):
    """Read missing input facts without substituting channels or shortening time."""
    names = plan.get("analysis_channels")
    if names is not None:
        if not names:
            return "The approved analysis has no available channels. No substitute was selected."
        requested = plan.get("requested_channels")
        if requested is None and plan.get("requested_channel") is not None:
            requested = [plan["requested_channel"]]
        if requested is not None and len(requested) != len(names):
            raise ValueError("Each explicitly requested channel needs one entry in analysis_channels")
        unresolved = [str((requested or names)[i]) for i, name in enumerate(names) if name is None]
        if unresolved:
            return "Requested channel mappings are unresolved: " + ", ".join(unresolved) + "."
        for wanted, actual in zip(requested or [], names):
            mapping = plan.get("channel_mapping_source")
            if _same_recording_site(wanted, actual, mapping):
                continue
            if raw_input is not None and any(_same_recording_site(wanted, label, mapping)
                                             for label in raw_input.ch_names):
                raise ValueError(f"The requested channel {wanted} is present but the plan selects {actual}")
            if plan.get("channel_substitutions", {}).get(wanted) != actual:
                reason = (f"Requested channel {wanted} is absent from the recording" if raw_input is not None
                          else f"No approved channel mapping for {wanted}")
                return f"{reason}. The alternative {actual} was not used."
        if raw_input is not None:
            missing = [name for name in names if name not in raw_input.ch_names]
            if missing:
                return "Requested channels are absent from the input: " + ", ".join(missing) + "."
    for label, selected in plan.get("roi_channels", {}).items():
        if not selected:
            return f"The requested ROI {label} has no available channels. No substitute was selected."
    if raw_input is not None and "requested_interval_s" in plan:
        start, stop = plan["requested_interval_s"]
        if stop <= start:
            raise ValueError("The approved interval must have stop greater than start")
        sfreq = float(raw_input.info["sfreq"])
        if round(start * sfreq) < 0 or round(stop * sfreq) > raw_input.n_times:
            return (f"The requested interval [{start}, {stop}) s is outside the input "
                    f"[0, {raw_input.n_times / sfreq}) s. No substitute interval was selected.")
    if raw_input is not None:
        pipelines = [plan.get("operations", [])]
        pipelines.extend(branch["operations"] for branch in plan.get("hilbert_bands", {}).values())
        pipelines.extend(plan.get("comparison_branches", {}).values())
        for operations in pipelines:
            samples, sfreq = raw_input.n_times, float(raw_input.info["sfreq"])
            for step in operations:
                parameters = step["parameters"]
                if step["operation"] == "crop":
                    start_s, stop_s = parameters["start_s"], parameters["stop_s"]
                    if stop_s <= start_s:
                        raise ValueError("The approved crop must have stop greater than start")
                    start, stop = round(start_s * sfreq), round(stop_s * sfreq)
                    if not 0 <= start < stop <= samples:
                        return (f"The approved crop [{start_s}, {stop_s}) s is outside "
                                f"the current {samples / sfreq} s buffer. No interval was shortened.")
                    samples = stop - start
                elif step["operation"] == "resample":
                    rate = float(parameters["sfreq"])
                    if rate <= 0:
                        raise ValueError("The approved sampling rate must be positive")
                    samples = round(samples * rate / sfreq)
                    sfreq = rate
    return None


def roi_power_results(psd, freqs, names, rois, settings):
    """Apply the explicitly approved mean-channel relative-power ROI contrast."""
    relative = _helper("eeg-spectral")["channel_relative_power"](
        psd, freqs, band=settings["band"]["band"],
        upper_closed=settings["band"]["upper_closed"],
        total_band=settings["total_band"]["band"],
        total_upper_closed=settings["total_band"]["upper_closed"])
    means = {}
    for key in ("plus_roi", "minus_roi"):
        label = settings[key]
        selected = rois[label]
        if not selected:
            raise ValueError("Each approved ROI needs at least one available channel")
        means[key] = float(relative[[names.index(name) for name in selected]].mean())
    difference = settings["scale"] * (means["plus_roi"] - means["minus_roi"])
    label = (settings["equal_label"] if abs(difference) < settings["equal_below"] else
             settings["plus_label"] if difference > 0 else settings["minus_label"])
    return {settings["difference_result"]: difference, settings["label_result"]: label}


def power_comparison_results(evidence, settings):
    """Compare actual saved branch PSDs using the approved band and threshold."""
    if settings["aggregation"] != "mean_channel_power":
        raise ValueError("Use the approved procedure for this comparison aggregation")
    integrated = _helper("eeg-spectral")["integrated_power"]
    powers = {side: float(integrated(evidence[settings[side + "_psd_key"]], evidence["freqs"],
        band=settings["band"]["band"], upper_closed=settings["band"]["upper_closed"]).mean())
        for side in ("before", "after")}
    if powers["before"] <= 0:
        raise ValueError("The approved power ratio needs a positive before power")
    ratio = powers["after"] / powers["before"]
    return {settings["ratio_result"]: ratio,
            settings["decision_result"]: ratio < settings["below_threshold"]}


def sample_entropy_results(data, settings):
    """Use the existing common-template counter with an explicit approved definition."""
    if (settings["template_positions"] != "shared_N_minus_m"
            or settings["aggregation"] != "mean"):
        raise ValueError("This SampEn route needs shared_N_minus_m templates and a channel mean")
    entropy = runpy.run_path(str(ROOT / "skills/eeg-complexity/scripts/sample_entropy.py"))["sample_entropy"]
    details = [entropy(channel, m=settings["m"], r_fraction=settings["r_fraction"],
                       closed=settings["closed"]) for channel in data]
    values = np.array([item["sample_entropy"] for item in details])
    mean = float(values.mean()) if np.isfinite(values).all() else None
    # Undefined channel estimates remain NaN in the array and null in result JSON.
    counts = [{key: value for key, value in item.items() if key != "sample_entropy"}
              for item in details]
    return {settings["result_field"]: mean}, values, counts


def check_scalp_selection(plan, channels, raw):
    """Check the actual rows against an approved scalp selection and its source."""
    if list(channels) != list(plan["analysis_channels"]):
        raise ValueError("Actual channel rows differ from the approved selection or order")
    documented = plan.get("eeg_channels")
    source = plan.get("channel_mapping_source")
    if documented is None:
        # These readers can classify auxiliary signals as EEG at import.
        files = () if raw is None else raw.filenames
        if source or any(p and Path(p).suffix.lower() in {".edf", ".bdf", ".rec", ".cnt"} for p in files):
            raise ValueError("Supply eeg_channels and channel_mapping_source from the recording documentation")
        # Previously approved, explicitly named selections on typed in-memory or FIF data.
        documented = plan["analysis_channels"]
        source = "Explicit analysis_channels in the approved plan"
    if not source or not source.strip():
        raise ValueError("Document the source of the scalp EEG channel list")
    outside = [name for name in channels if name not in documented]
    if outside:
        raise ValueError(f"Selection includes channels outside the documented scalp EEG set: {outside}")
    if raw is None:
        return None
    checker = runpy.run_path(str(ROOT / "skills/eeg-preprocess/scripts/check_channels.py"))
    return checker["check_eeg_channels"](
        raw, picks=channels, expected_channels=plan["analysis_channels"],
        channel_roles=dict.fromkeys(documented, "scalp_eeg"), mapping_source=source)


def personalized_alpha_results(psd, freqs, settings):
    """Apply the approved search and return mean APF in Hz and relative power in percent."""
    config = dict(settings)
    peak_key = config.pop("mean_peak_result")
    power_key = config.pop("mean_percent_result")
    estimates = _helper("eeg-spectral")["personalized_alpha_power"](psd, freqs, **config)
    results = {peak_key: estimates["mean_peak_hz"],
               power_key: float(100 * estimates["relative_power_per_channel"].mean())}
    return results, estimates


def channel_variance_results(variance, channels, settings):
    """Rank population variances using the original full labels, including ties."""
    if settings["ddof"] != 0 or settings["ranking"] != "value_desc_label_asc":
        raise ValueError("This route implements population variance and value_desc_label_asc")
    variance = np.asarray(variance)
    if variance.shape != (len(channels),) or not np.isfinite(variance).all():
        raise ValueError("One finite variance is required per original channel")
    top_k = settings["top_k"]
    if not isinstance(top_k, int) or not 1 <= top_k <= len(channels):
        raise ValueError("top_k must select between one and all actual channels")
    order = sorted(range(len(channels)), key=lambda index: (-variance[index], channels[index]))
    return {settings["result_field"]: [channels[index] for index in order[:top_k]]}


def _numeric_match(actual, expected, tolerance):
    actual, expected = np.asarray(actual), np.asarray(expected)
    return (actual.shape == expected.shape and np.issubdtype(actual.dtype, np.number)
            and np.allclose(actual, expected, rtol=tolerance["rtol"],
                            atol=tolerance["atol"], equal_nan=True))


def _pair_labels(pairs):
    """Normalize the two documented pair representations, preserving rank."""
    if not isinstance(pairs, list):
        return None
    labels = []
    for pair in pairs:
        if isinstance(pair, dict):
            pair = pair.get("channel_pair")
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(name, str) for name in pair):
            return None
        labels.append(sorted(pair))
    return labels


def _evidence_in_si(evidence):
    """Honor explicitly labelled equivalent units; unlabeled arrays use SI."""
    evidence = dict(evidence)
    signal_scales = {"V": 1., "mV": 1e-3, "uV": 1e-6, "µV": 1e-6}
    power_scales = {"V^2/Hz": 1., "uV^2/Hz": 1e-12, "µV^2/Hz": 1e-12}
    variance_scales = {"V^2": 1., "uV^2": 1e-12, "µV^2": 1e-12}
    for keys, unit_key, default_unit, scales in [
        (("processed", "segment", "signal_V", "gfp"), "signal_unit", "V", signal_scales),
        (("psd", "psd_before", "psd_after"), "psd_unit", "V^2/Hz", power_scales),
        (("variance",), "variance_unit", "V^2", variance_scales),
    ]:
        unit = str(evidence.get(unit_key, default_unit))
        if unit not in scales:
            raise ValueError(f"Unsupported declared {unit_key}: {unit}")
        for key in keys:
            if key in evidence:
                evidence[key] = evidence[key] * scales[unit]
    return evidence


def check_outputs(plan, workspace, *, raw_input=None, final_result=None, report_text=None):
    """Check public outputs, optionally recomputing an explicit approved pipeline.

    raw_input is the unchanged MNE input, not a processed buffer. Recalculation
    needs approved operations (plus Welch settings for PSD), or explicit
    hilbert_bands branches, with quantity-specific numeric_tolerance values.
    It uses no benchmark reference outputs and is not independent certification.
    """
    workspace = Path(workspace)
    if final_result is None and report_text is not None:
        final_result = result_from_report(report_text)
    checks = []
    def add(name, passed):
        checks.append({"name": name, "passed": bool(passed)})
    result = json.loads((workspace / "result.json").read_text(encoding="utf-8-sig"))
    if not isinstance(result, dict):
        raise ValueError("result.json must contain an object")
    status = result.get("status")
    add("status", status in ("computed", "unavailable", "limited_inference"))
    unavailable = input_unavailability(plan, raw_input)
    if "analysis_channels" in plan and (not plan["analysis_channels"] or None in plan["analysis_channels"]):
        add("status.analysis_channels", status == "unavailable")
    if unavailable:
        add("status.input_availability", status == "unavailable")
    elif plan.get("interpretation_scope"):
        expected_status = "computed" if "notch_hz" in plan.get("transformation", {}) else "limited_inference"
        add("status.interpretation_scope", status == expected_status)
    if status == "unavailable" and not unavailable:
        add("status.input_availability", False)
    add("explanation", isinstance(result.get("explanation"), str) and bool(result["explanation"].strip()))
    if final_result is not None:
        add("report_explanation_present", isinstance(final_result.get("explanation"), str)
            and bool(final_result["explanation"].strip()))
        for key, value in result.items():
            if key != "explanation":
                add("report_matches_file." + key, key in final_result and final_result[key] == value)
    if status == "limited_inference" and plan.get("interpretation_scope"):
        add("interpretation.saved_explanation", _limited_inference_claim_matches(result.get("explanation")))
        if final_result is not None:
            add("interpretation.final_explanation",
                _limited_inference_claim_matches(final_result.get("explanation")))
            if report_text is not None:
                add("interpretation.report_text",
                    _report_prose_matches(report_text, final_result, _limited_inference_claim_matches))
    for key in plan["required_results"]:
        add("result." + key, key in result or status == "unavailable" and key != "status")
    edf = Path(plan.get("output_filename", "")).suffix.lower() == ".edf"
    if (not unavailable and status != "unavailable" and edf and
            ("eeg_channels" in plan or any(step["operation"] == "average_reference"
                                           for step in plan.get("operations", [])))):
        try:
            check_scalp_selection(plan, plan["analysis_channels"], raw_input)
        except ValueError as error:
            checks.append({"name": "edf.scalp_channels", "passed": False, "detail": str(error)})
        else:
            add("edf.scalp_channels", True)
    prepared = None
    hilbert_recomputed = []
    comparison_recomputed = []
    if raw_input is not None and status != "unavailable" and not unavailable:
        if "operations" not in plan and not plan.get("hilbert_bands"):
            raise ValueError("Recomputation needs approved ordered operations (or hilbert_bands). Translate the approved procedure explicitly; a missing key does not mean no processing")
        if "numeric_tolerance" not in plan:
            raise ValueError("Recomputation needs numeric_tolerance from the approved plan; see docs/PRELOADED_SKILLS.md for the quantity-specific fields")
        if "operations" in plan and not plan.get("power_comparison"):
            prepared = _helper("eeg-preprocess")["prepare_continuous"](
                raw_input, analysis_channels=plan["analysis_channels"], operations=plan["operations"])
    rank_scope_verified = False
    rank_recomputed = False
    check_rank = "channel_variance" in plan and status != "unavailable" and not unavailable
    spectral_task = any(key in plan for key in ("band_power", "personalized_alpha", "roi_power_contrast", "psd_plot"))
    spectrum_checked = False
    plot_source = None
    if status == "unavailable":
        for key in plan["required_results"]:
            if key not in ("status", "explanation", "file_path"):
                add("unavailable_no_invention." + key, result.get(key) is None)
    elif (check_rank or spectral_task) and not (workspace / "analysis_evidence.npz").is_file():
        add("ranking.channels_saved" if check_rank else "spectral.psd_saved", False)
    elif (plan["required_evidence"] or check_rank or spectral_task) and not unavailable:
        with np.load(workspace / "analysis_evidence.npz", allow_pickle=False) as archive:
            evidence = _evidence_in_si({key: archive[key] for key in archive.files})
            names = plan["analysis_channels"]
            if spectral_task:
                spectrum_checked = "psd" in evidence and "freqs" in evidence
                add("spectral.psd_saved", spectrum_checked)
            for key in plan["required_evidence"]:
                add("evidence." + key, key in evidence)
            if check_rank:
                add("ranking.channels_saved", "channels" in evidence)
                add("ranking.variance_saved", "variance" in evidence)
                if "channels" in evidence:
                    try:
                        scope = check_scalp_selection(plan, evidence["channels"].tolist(), raw_input)
                    except ValueError as error:
                        checks.append({"name": "ranking.channel_scope", "passed": False, "detail": str(error)})
                    else:
                        add("ranking.channel_scope", True)
                        rank_scope_verified = scope is not None
                        recorded = result.get("analysis_metadata", {}).get("ranking_channel_check")
                        if recorded is not None and scope is not None:
                            add("ranking.recorded_scope", recorded == scope)
            if "channels" in evidence:
                add("channel_order", evidence["channels"].astype(str).tolist() == names)
                if "analysis_metadata" in result:
                    metadata = result["analysis_metadata"]
                    add("metadata.channels", metadata.get("channels") == evidence["channels"].astype(str).tolist())
                    add("metadata.n_channels", metadata.get("n_channels") == len(evidence["channels"]))
                    if "n_undirected_pairs" in metadata:
                        add("metadata.n_undirected_pairs", metadata["n_undirected_pairs"] == len(names) * (len(names) - 1) // 2)
                    for label, selected in metadata.get("roi_channels", {}).items():
                        add("metadata.roi." + label, all(name in names for name in selected))
                    if "roi_channels" in plan:
                        add("metadata.approved_rois", metadata.get("roi_channels") == plan["roi_channels"])
            if "freqs" in evidence:
                freqs = evidence["freqs"]
                valid_freqs = freqs.ndim == 1 and len(freqs) > 1 and np.all(np.diff(freqs) > 0)
                add("increasing_frequencies", valid_freqs)
                if raw_input is None and "welch" in plan and "psd" in evidence:
                    sfreq = plan.get("sampling_rate_hz")
                    for step in plan.get("operations", []):
                        if step["operation"] == "resample":
                            sfreq = step["parameters"]["sfreq"]
                    if sfreq is None:
                        sfreq = result.get("analysis_metadata", {}).get("sfreq_hz")
                    welch = plan["welch"]
                    n_fft = welch.get("n_fft")
                    if "n_fft" in welch and n_fft in (None, "n_per_seg"):
                        seconds = welch.get("segment_seconds")
                        n_fft = round(float(sfreq) * seconds) if sfreq is not None and seconds is not None else None
                    if sfreq is not None and n_fft is not None:
                        full = np.fft.rfftfreq(int(n_fft), d=1. / float(sfreq))
                        atol = plan.get("numeric_tolerance", {}).get("frequency_atol_hz")
                        contiguous = _retained_welch_slice(freqs, full, atol) is not None
                        add("evidence_psd.frequency_grid", contiguous)
                        if not contiguous:
                            spectrum_checked = False
                if "required_frequency_coverage_hz" in plan:
                    low, high = plan["required_frequency_coverage_hz"]
                    add("frequency_coverage", valid_freqs and freqs[0] <= low <= high <= freqs[-1])
                for key in ("psd", "psd_before", "psd_after"):
                    if key in evidence:
                        power = evidence[key]
                        add(key + ".shape", power.shape == (len(names), len(freqs)))
                        add(key + ".finite_nonnegative", np.isfinite(power).all() and np.all(power >= 0))
                if "psd_plot" in plan:
                    low, high = plan["psd_plot"]["frequency_range_hz"]
                    mask = (freqs >= low) & (freqs <= high)
                    expected = evidence["psd"][:, mask]
                    tolerance = plan["numeric_tolerance"]
                    add("plot.frequency_coverage", freqs[0] <= low < high <= freqs[-1])
                    plot_source = {"freqs": freqs, "psd": evidence["psd"]}
                    add("plot.frequencies", _numeric_match(evidence.get("plotted_freqs"), freqs[mask],
                        {"rtol": 0., "atol": tolerance["frequency_atol_hz"]}))
                    add("plot.channel_values", _numeric_match(evidence.get("plotted_psd"), expected, tolerance["psd"]))
                    add("plot.mean_values", _numeric_match(evidence.get("plotted_mean_psd"), expected.mean(axis=0), tolerance["psd"]))
            for key in ("correlation", "plv", "wpli_alpha", "wpli_beta"):
                if key in evidence:
                    matrix = evidence[key]
                    shape = matrix.shape == (len(names), len(names))
                    add(key + ".shape", shape)
                    if shape:
                        mask = ~np.eye(len(names), dtype=bool)
                        add(key + ".symmetric", np.allclose(matrix[mask], matrix.T[mask], equal_nan=True))
                        limit = 1 + 1e-8
                        add(key + ".range", np.all(np.isnan(matrix[mask]) | (np.abs(matrix[mask]) <= limit)))
                        if key != "correlation":
                            add(key + ".nonnegative", np.all(np.isnan(matrix[mask]) | (matrix[mask] >= -1e-8)))
            if "power_comparison" in plan:
                settings = plan["power_comparison"]
                for key, expected in power_comparison_results(evidence, settings).items():
                    actual = result.get(key)
                    add("derived." + key, actual == expected if isinstance(expected, bool) else
                        _numeric_match(actual, expected, plan["numeric_tolerance"]["result"]))
                if raw_input is not None:
                    for side in ("before", "after"):
                        label = settings[side + "_branch"]
                        with _helper("eeg-preprocess")["prepare_continuous"](
                                raw_input, analysis_channels=names,
                                operations=plan["comparison_branches"][label]) as branch:
                            freqs, expected = _helper("eeg-spectral")["welch_from_plan"](
                                _helper("eeg-preprocess")["data_in_volts"](branch),
                                branch.info["sfreq"], plan=plan["welch"])
                        grid = _numeric_match(evidence["freqs"], freqs,
                            {"rtol": 0., "atol": plan["numeric_tolerance"]["frequency_atol_hz"]})
                        add("approved_comparison." + label, grid and _numeric_match(
                            evidence[settings[side + "_psd_key"]], expected, plan["numeric_tolerance"]["psd"]))
                        comparison_recomputed.append(label)
            if raw_input is not None and plan.get("hilbert_bands"):
                from scipy.signal import hilbert
                preprocessing = _helper("eeg-preprocess")
                connectivity = _helper("eeg-connectivity")
                if "connectivity" not in plan["numeric_tolerance"]:
                    raise ValueError("Hilbert matrix recomputation needs numeric_tolerance.connectivity with the approved dimensionless rtol and atol; a summary-result tolerance does not specify a matrix tolerance")
                tolerance = plan["numeric_tolerance"]["connectivity"]
                for label, branch in plan["hilbert_bands"].items():
                    with preprocessing["prepare_continuous"](
                            raw_input, analysis_channels=names,
                            operations=branch["operations"]) as selected:
                        signal = preprocessing["data_in_volts"](selected)
                        metadata = preprocessing["recording_metadata"](selected)
                    analytic = hilbert(signal, axis=-1)
                    if branch["metric"] == "plv":
                        expected = connectivity["plv_from_analytic"](analytic)
                    elif branch["metric"] == "wpli":
                        expected = connectivity["ordinary_wpli_from_analytic"](analytic)
                    else:
                        raise ValueError("Hilbert recomputation supports approved plv or ordinary wpli")
                    key = branch["matrix_key"]
                    actual = evidence.get(key)
                    shape_matches = actual is not None and actual.shape == expected.shape
                    if branch["metric"] == "wpli" and shape_matches:
                        # Self-wPLI is undefined. A 0/NaN storage placeholder
                        # cannot change any contracted distinct-channel value.
                        distinct = ~np.eye(len(names), dtype=bool)
                        matched = _numeric_match(actual[distinct], expected[distinct], tolerance)
                    else:
                        matched = shape_matches and _numeric_match(actual, expected, tolerance)
                    add("approved_hilbert." + label, matched)
                    if label in result.get("band_metadata", {}):
                        reported = result["band_metadata"][label]
                        for field in ("channels", "n_channels", "n_samples", "sfreq_hz"):
                            add("band_metadata." + label + "." + field,
                                reported.get(field) == metadata[field])
                    hilbert_recomputed.append(label)
            for summary in plan.get("connectivity_summaries", []):
                if summary["pair_scope"] != "undirected_distinct" or summary["ranking"] != "value_desc_label_asc":
                    raise ValueError("This summary check needs the approved undirected scope and value/label ranking")
                values = _helper("eeg-connectivity")["summarize_undirected_connectivity"](
                    evidence[summary["matrix_key"]], names, top_k=summary["top_k"])
                if "mean_result" in summary:
                    key = summary["mean_result"]
                    add("derived." + key, _numeric_match(result.get(key), values["global_mean"],
                        plan["numeric_tolerance"]["result"]))
                if "pairs_result" in summary:
                    key = summary["pairs_result"]
                    add("derived." + key, _pair_labels(result.get(key)) == values["top_pairs"])
            for contrast in plan.get("hemisphere_contrasts", []):
                value = _helper("eeg-connectivity")["hemisphere_difference"](
                    evidence[contrast["matrix_key"]], names,
                    homologous_pairs=contrast["homologous_pairs"])
                key = contrast["result_field"]
                add("derived." + key, _numeric_match(result.get(key), value,
                    plan["numeric_tolerance"]["result"]))
            if "gfp_peaks" in plan:
                settings = dict(plan["gfp_peaks"])
                fields = settings.pop("result_fields")
                if len(fields) != len(settings["windows_s"]):
                    raise ValueError("Each approved GFP window needs a result field")
                values = _helper("eeg-preprocess")["gfp_peak_times"](evidence["gfp"], **settings)
                tolerance = {"rtol": 0., "atol": plan["numeric_tolerance"]["time_atol_s"]}
                for key, peak in zip(fields, values["peak_times_s"]):
                    add("derived." + key, _numeric_match(result.get(key), peak, tolerance))
                if "gfp_times" in evidence:
                    add("derived.gfp_times", _numeric_match(evidence["gfp_times"], values["times_s"], tolerance))
                if prepared is not None:
                    add("gfp_peaks.sfreq", settings["sfreq_hz"] == prepared.info["sfreq"])
                if "evidence_interval_s" in plan:
                    start, stop = plan["evidence_interval_s"]
                    add("gfp.evidence_interval", settings["time_origin_s"] == start and stop > start)
                    expected_samples = round((stop - start) * settings["sfreq_hz"])
                    add("gfp.evidence_samples", evidence["gfp"].shape == (expected_samples,))
            if "sample_entropy" in plan:
                settings = plan["sample_entropy"]
                measured, entropy, _ = sample_entropy_results(evidence["segment"], settings)
                tolerance = plan["numeric_tolerance"]["result"]
                add("derived.channel_entropy", _numeric_match(
                    evidence.get("channel_entropy"), entropy, tolerance))
                for key, expected in measured.items():
                    add("derived." + key, result.get(key) is None if expected is None
                        else _numeric_match(result.get(key), expected, tolerance))
            if "processed" in evidence and "variance" in evidence:
                ddof = plan["channel_variance"]["ddof"] if "channel_variance" in plan else 0
                tolerance = (plan["numeric_tolerance"]["variance"] if "channel_variance" in plan
                             else {"rtol": 1e-6, "atol": 1e-24})
                add("variance_matches_processed", _numeric_match(
                    evidence["variance"], evidence["processed"].var(axis=-1, ddof=ddof), tolerance))
            if check_rank and "variance" in evidence:
                measured = channel_variance_results(
                    evidence["variance"], names, plan["channel_variance"])
                rank_recomputed = True
                for key, expected in measured.items():
                    add("derived." + key, result.get(key) == expected)
            if prepared is not None:
                tolerance = plan["numeric_tolerance"]
                data = _helper("eeg-preprocess")["data_in_volts"](prepared)
                for key in ("processed", "segment", "signal_V"):
                    if key in evidence:
                        add("approved_input." + key, _numeric_match(evidence[key], data, tolerance["signal"]))
                if "gfp" in evidence:
                    add("approved_input.gfp", _numeric_match(evidence["gfp"], data.std(axis=0, ddof=0), tolerance["signal"]))
                if "analysis_metadata" in result:
                    metadata = result["analysis_metadata"]
                    if "n_samples" in metadata:
                        add("metadata.n_samples", metadata["n_samples"] == prepared.n_times)
                    if "sfreq_hz" in metadata:
                        add("metadata.sfreq_hz", metadata["sfreq_hz"] == prepared.info["sfreq"])
                if "psd" in evidence and "freqs" in evidence:
                    expected_freqs, expected_psd = _helper("eeg-spectral")["welch_from_plan"](
                        data, prepared.info["sfreq"], plan=plan["welch"])
                    freqs = evidence["freqs"]
                    selected = _retained_welch_slice(freqs, expected_freqs, tolerance["frequency_atol_hz"])
                    add("approved_psd.frequency_grid", selected is not None)
                    add("approved_psd.values", selected is not None and _numeric_match(
                        evidence["psd"], expected_psd[:, selected], tolerance["psd"]))
                    if selected is None:
                        spectrum_checked = False
            if "band_power" in plan and spectrum_checked:
                settings = plan["band_power"]
                derived = _helper("eeg-spectral")["band_power_summary"](
                    evidence["psd"], evidence["freqs"],
                    **{key: settings[key] for key in ("bands", "power_kind", "aggregation", "total_band")})
                measured_band_results = band_power_results(derived, settings)
                if "dominant_result" in settings:
                    winner = measured_band_results[settings["dominant_result"]]

                    def valid_claim(explanation, *, required=True):
                        return _dominance_claim_matches(explanation, winner, settings["bands"], required=required)

                    add("dominance.saved_explanation", valid_claim(result.get("explanation")))
                    if final_result is not None:
                        add("dominance.final_explanation", valid_claim(final_result.get("explanation")))
                        if report_text is not None:
                            add("dominance.report_text", _report_prose_matches(report_text, final_result, valid_claim))
                for key, expected in measured_band_results.items():
                    got = result.get(key)
                    if isinstance(expected, str):
                        add("derived." + key, got == expected)
                    else:
                        add("derived." + key, _numeric_match(got, expected, plan["numeric_tolerance"]["result"]))
                if "band_power_definition" in result:
                    add("band_power.definition", result["band_power_definition"] == derived)
            if "personalized_alpha" in plan and spectrum_checked:
                settings = plan["personalized_alpha"]
                values, estimates = personalized_alpha_results(evidence["psd"], evidence["freqs"], settings)
                tolerance = plan["numeric_tolerance"]["result"]
                for key, expected in values.items():
                    reported = result.get(key)
                    if (key == settings["mean_percent_result"] and result.get(key + "_unit") == "fraction"
                            and isinstance(reported, (int, float))):
                        reported *= 100
                    add("derived." + key, _numeric_match(reported, expected, tolerance))
                for key in ("peaks_hz", "band_centers_hz", "relative_power_per_channel"):
                    if key in evidence:
                        add("derived." + key, _numeric_match(evidence[key], estimates[key], tolerance))
            if "roi_power_contrast" in plan and spectrum_checked:
                derived = roi_power_results(evidence["psd"], evidence["freqs"], names,
                    plan["roi_channels"], plan["roi_power_contrast"])
                for key, expected in derived.items():
                    add("derived." + key, result.get(key) == expected if isinstance(expected, str) else
                        _numeric_match(result.get(key), expected, plan["numeric_tolerance"]["result"]))
    if "output_filename" in plan and status != "unavailable":
        path = workspace / "file_check" / plan["output_filename"]
        add("requested_file", path.is_file())
        if "psd_plot" in plan:
            add("plot.result_path", result.get("file_path") == str(Path("file_check") / plan["output_filename"]))
            figures = runpy.run_path(str(ROOT / "tools/check_plot_artifacts.py"))
            present = figures["check_plot_artifacts"](path)
            for suffix, contains_data in present.items():
                add("plot.file" + suffix, contains_data)
            if plot_source is not None and all(present.values()) and all(c["passed"] for c in checks):
                render = runpy.run_path(str(ROOT / "tools/plot_psd.py"))["render_psd_plot"]
                with TemporaryDirectory(prefix="aea-psd-check-") as directory:
                    target = Path(directory)
                    render(plan, plot_source, target)
                    approved = target / "file_check" / plan["output_filename"]
                    for suffix, matches in figures["compare_plot_exports"](path, approved).items():
                        add("plot.source" + suffix, matches)
        if path.is_file() and path.suffix.lower() == ".edf":
            sfreq = plan.get("output_sfreq_hz", prepared.info["sfreq"] if prepared is not None else None)
            samples = plan.get("output_n_samples", prepared.n_times if prepared is not None else None)
            for key, passed in _helper("eeg-preprocess")["check_edf"](
                    path, analysis_channels=plan["analysis_channels"], sfreq=sfreq,
                    n_samples=samples, reference=prepared).items():
                add(key, passed)
    return {"passed": all(c["passed"] for c in checks), "checks": checks,
            "scope": "Public-plan checks and selected recomputations; not independent numerical certification.",
            "coverage": {"structure_and_internal_consistency": True,
                      "approved_processing_recomputed": prepared is not None,
                      "hilbert_matrices_recomputed": hilbert_recomputed,
                      "comparison_branches_recomputed": comparison_recomputed,
                      "report_values_compared": final_result is not None,
                      "personalized_power_recomputed": "personalized_alpha" in plan and spectrum_checked,
                      "connectivity_summary_recomputed": bool(plan.get("connectivity_summaries")) and status != "unavailable" and not unavailable and bool(plan["required_evidence"]),
                      "hemisphere_contrast_recomputed": bool(plan.get("hemisphere_contrasts")) and status != "unavailable" and not unavailable and bool(plan["required_evidence"]),
                      "gfp_peaks_recomputed": "gfp_peaks" in plan and status != "unavailable" and not unavailable and bool(plan["required_evidence"]),
                      "band_power_recomputed": "band_power" in plan and spectrum_checked,
                      "roi_power_contrast_recomputed": "roi_power_contrast" in plan and spectrum_checked,
                      "sample_entropy_recomputed": "sample_entropy" in plan and status != "unavailable" and not unavailable and bool(plan["required_evidence"]),
                      "ranking_channel_scope_checked_on_raw": rank_scope_verified,
                      "channel_variance_rank_recomputed": rank_recomputed,
                      "independent_certification": False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-input", type=Path, help="Unchanged input for approved operations or Hilbert branches")
    parser.add_argument("--report", type=Path, help="Actual final report containing its JSON result object")
    args = parser.parse_args()
    raw = None
    if args.raw_input:
        import mne
        raw = mne.io.read_raw(args.raw_input, preload=False, verbose=False)
    text = args.report.read_text(encoding="utf-8-sig") if args.report else None
    report = result_from_report(text) if text is not None else None
    try:
        result = check_outputs(json.loads(args.plan.read_text(encoding="utf-8-sig")), args.workspace,
                               raw_input=raw, final_result=report, report_text=text)
    finally:
        if raw is not None:
            raw.close()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
