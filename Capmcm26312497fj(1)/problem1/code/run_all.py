"""Regenerate all four Question 1 analysis sections."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from inputs import DATA_DIR_ENV, source_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Folder containing the official Data01–11 CSVs.")
    args = parser.parse_args()
    if args.data_dir is not None:
        os.environ[DATA_DIR_ENV] = str(args.data_dir.expanduser().resolve())

    for number in range(1, 12):
        source_file(number)
    print(f"Reading official CSVs from {source_file(1).parent.resolve()}", flush=True)

    here = Path(__file__).resolve().parent
    for script in ("descriptive.py", "classification.py", "paper_classifier_checks.py", "nonparametric.py", "evidence.py"):
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-B", str(here / script)], check=True)


if __name__ == "__main__":
    main()
