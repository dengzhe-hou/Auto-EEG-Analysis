"""Download only the 540 files needed by the pinned 30-person recipe."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import new, sha1
import json
from pathlib import Path
import re
from urllib.request import urlopen

BASE = "https://data.nemar.org/nm001677/v1.0.0/"
PATTERN = re.compile(r"sub-\d+/eeg/sub-\d+_task-(EB|BT)_acq-(BLP|DSI|MW2)_(eeg\.edf|events\.tsv|channels\.tsv)")


def verify(row, content):
    if row["checksum_algorithm"] == "git":
        digest = sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
    else:
        digest = new(row["checksum_algorithm"], content).hexdigest()
    return len(content) == row["size"] and digest == row["checksum"]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    with urlopen(BASE + "manifest.json", timeout=60) as response:
        selected = [row for row in json.load(response) if PATTERN.fullmatch(row["path"])]
    if len(selected) != 540 or len({r["path"] for r in selected}) != 540:
        raise ValueError("Pinned manifest differs from the validated release")

    def fetch(row):
        path = args.data_root / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and verify(row, path.read_bytes()):
            return
        with urlopen(BASE + row["path"], timeout=90) as response:
            payload = response.read()
        if not verify(row, payload):
            raise ValueError(f"Checksum or size mismatch: {row['path']}")
        path.write_bytes(payload)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for k, _ in enumerate(pool.map(fetch, selected), 1):
            if k % 60 == 0:
                print(f"Verified {k}/{len(selected)}", flush=True)
    print("Verified all selected recordings and sidecars.")


if __name__ == "__main__":
    main()
