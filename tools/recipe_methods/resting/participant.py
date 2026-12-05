"""Reproduce the approved state-specific resting EEG outputs."""

import numpy as np

from .resting_block_analysis import spectra_and_connectivity
from .resting_cleaning import clean_blocks
from .resting_microstate_pipeline import measure
from .resting_native_blocks import lemon_blocks, mumtaz_blocks
from ..delivery import write_json


def spectra(states, plan, output):
    reports = {}
    for state, pieces in states.items():
        blocks = [raw for raw, _ in pieces]
        cleaned, cleanup = clean_blocks(blocks, plan["cleaning"])
        fields, arrays = spectra_and_connectivity(cleaned, plan["analysis"])
        if arrays is not None:
            np.savez_compressed(output / f"{state}.npz", **arrays)
        reports[state] = {**fields, "cleaning": cleanup, "block_count": len(pieces),
                          "original_blocks": [info for _, info in pieces]}
    return reports


def microstate(states, plan, preparation, template, output):
    from pycrostates.io import read_cluster

    pieces = states["eyes_closed"]
    blocks = [raw for raw, _ in pieces]
    trained = read_cluster(template)
    fields, arrays = measure(blocks, plan["channels"], trained, plan, preparation)
    if arrays is not None:
        np.savez_compressed(output / "eyes_closed.npz", **arrays)
    return {"eyes_closed": {**fields, "original_blocks": [info for _, info in pieces]}}


def analyze(case, person, plan, template, output, preparation):
    micro = template is not None
    wanted = ("eyes_closed",) if micro else ("eyes_open", "eyes_closed")
    states = (lemon_blocks(person, wanted) if person["dataset"] == "MPI LEMON"
              else mumtaz_blocks(person, plan["channels"]))
    output.mkdir(parents=True)
    if micro:
        scopes = microstate(states, plan, preparation, template, output)
    else:
        scopes = spectra(states, plan, output)
    write_json(output / "RESULT.json", {"subject": person["subject"], "case": case,
                                       "states": scopes})
    print(case, person["subject"], {k: v["status"] for k, v in scopes.items()}, flush=True)
