"""Write ERP results as a BIDS-Derivatives dataset; see templates/bids_derivatives."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re

from replay import write_json


def start_derivative(root, *, pipeline, source_doi, source_version, name=None):
    """Create the derivative root with its description and .bidsignore."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    doi = source_doi if source_doi.startswith("doi:") else "doi:" + source_doi
    (root / ".bidsignore").write_text("*_erp.tsv\n*_erp.json\n", encoding="utf-8")
    (root / "README").write_text(f"Derivatives of {doi} (version {source_version}) written by {pipeline}.\n", encoding="utf-8")
    write_json(root / "dataset_description.json", {
        "Name": name or pipeline, "BIDSVersion": "1.10.0", "DatasetType": "derivative",
        "GeneratedBy": [{"Name": pipeline}],
        "SourceDatasets": [{"DOI": doi, "Version": str(source_version)}]})
    return root


def subject_erp_path(root, *, subject, task, contrast):
    for label, value in (("task", task), ("contrast", contrast)):
        if not re.fullmatch(r"[0-9a-zA-Z]+", value):
            raise ValueError(f"BIDS {label} label must be alphanumeric: {value!r}")
    return Path(root) / subject / "eeg" / f"{subject}_task-{task}_desc-{contrast}_erp.tsv"


def read_subject_erp(path, *, times_s):
    """Read the complete saved waveform on the expected grid, with its units."""
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    for column, unit in (("time_s", "s"), ("value_uv", "uV")):
        field = metadata.get(column) if isinstance(metadata, dict) else None
        if not isinstance(field, dict) or field.get("Units") != unit:
            raise ValueError(f"{path.name} sidecar must declare {column} in {unit}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != ["time_s", "value_uv"]:
            raise ValueError(f"{path.name} needs time_s and value_uv columns")
        rows = [(float(time), float(value)) for time, value in reader]
    if len(rows) != len(times_s) or any(time != expected or not math.isfinite(value)
                                       for (time, value), expected in zip(rows, times_s)):
        raise ValueError(f"{path.name} needs {len(times_s)} finite waveform values on the epoch grid")
    return [value for _, value in rows]


def write_subject_erp(root, *, subject, task, contrast, times_s, values_uv):
    """Write one subject's waveform and its units sidecar."""
    path = subject_erp_path(root, subject=subject, task=task, contrast=contrast)
    if len(times_s) != len(values_uv):
        raise ValueError("times_s and values_uv differ in length")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["time_s", "value_uv"])
        writer.writerows(zip(map(float, times_s), map(float, values_uv)))
    path.with_suffix(".json").write_text(json.dumps({
        "Description": f"{contrast} difference wave averaged over the planned ROI",
        "time_s": {"Units": "s"}, "value_uv": {"Units": "uV"}}, indent=2) + "\n", encoding="utf-8")
    return path
