"""Replay a saved recipe using its approved plan and the installed AEA package."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root for the saved plan's recording paths")
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory for the replay")
    args = parser.parse_args()

    plan = Path(__file__).resolve().with_name("approved-plan.json")
    recipe = json.loads(plan.read_text(encoding="utf-8-sig"))["recipe"]
    command = [sys.executable, "-m", "auto_eeg_analysis", "run-recipe", recipe,
               "--plan", str(plan), "--data", str(args.data), "--output", str(args.output)]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
