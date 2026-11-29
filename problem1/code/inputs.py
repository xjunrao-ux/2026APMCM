"""Read the official CSVs and prepare the Question 1 inputs in memory."""
import os
from itertools import product
from pathlib import Path

import pandas as pd

from common import GROUPS, ROOT


DATA_DIR_ENV = "APMCM_DATA_DIR"
PROPAGATION_MEASURES = ("spectrogram", "amplitude_spectrum", "amplitude_envelope")


def data_directory():
    configured = os.environ.get(DATA_DIR_ENV)
    if configured:
        return Path(configured).expanduser()
    sibling = ROOT.parent / "date"
    if any(sibling.glob("Data01_*.csv")):
        return sibling
    candidates = {path.parent for path in ROOT.parent.glob("*/date/Data01_*.csv")}
    if len(candidates) > 1:
        raise ValueError("Multiple official CSV folders found. Specify --data-dir or APMCM_DATA_DIR.")
    return next(iter(candidates), sibling)


def source_file(number):
    folder = data_directory()
    matches = sorted(folder.glob(f"Data{number:02}_*.csv"))
    if not matches:
        raise FileNotFoundError(
            f"Data{number:02}_*.csv not found in {folder}. "
            f"Use run_all.py --data-dir or set {DATA_DIR_ENV} to the official CSV folder."
        )
    if len(matches) != 1:
        raise ValueError(f"Expected one Data{number:02}_*.csv in {folder}, found {len(matches)}.")
    return matches[0]


def dated_rows(number):
    rows = pd.read_csv(source_file(number), encoding="utf-8-sig")
    rows.insert(0, "source_row", range(1, len(rows) + 1))
    rows["Date"] = pd.to_datetime(rows.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    return rows


def load_acoustics():
    rows = dated_rows(1)
    rows["spectral_IQR_Hz"] = rows.Q75 - rows.Q25
    return rows


def load_playback():
    return dated_rows(2)


def load_propagation():
    frames = []
    for number, (measure, group) in enumerate(product(PROPAGATION_MEASURES, GROUPS), start=3):
        path = source_file(number)
        wide = pd.read_csv(path, encoding="utf-8-sig")
        wide.insert(0, "source_row", range(1, len(wide) + 1))
        long = wide.melt(id_vars="source_row", var_name="distance_m", value_name="correlation")
        long["distance_m"] = long.distance_m.str.removesuffix("m").astype(int)
        frames.append(long.assign(source_file=path.name, call_type=group, measure=measure, reference_m=1))
    columns = ["source_file", "call_type", "measure", "source_row", "distance_m", "correlation", "reference_m"]
    return pd.concat(frames, ignore_index=True)[columns]
