"""Artifact and path handling shared by the installed recipe workflows."""

import json
from pathlib import Path

from replay import write_json as _write_json


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(path, value):
    _write_json(path, value, allow_nan=False, exclusive=True)


def existing_file(root, name):
    file = (root / Path(name)).resolve()
    if not file.is_file():
        raise FileNotFoundError(file)
    return file


def subject_id(name):
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"Expected a single identifier, received {name!r}")
    return name


def check_subjects(people):
    names = [subject_id(person["subject"]) for person in people]
    if not names or len(set(names)) != len(names):
        raise ValueError("Name each participant exactly once in the approved plan")
    return names
