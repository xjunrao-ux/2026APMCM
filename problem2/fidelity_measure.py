# -*- coding: utf-8 -*-
"""
Build an acoustic fidelity index as a function of propagation distance for Question 2.

Inputs: nine CSVs in Data03–11, covering three call types and three correlation measures.
  Spectrogram         Data03 (flat), Data04 (mod), Data05 (tv)
  Amplitude spectrum  Data06 (flat), Data07 (mod), Data08 (tv)
  Amplitude envelope  Data09 (flat), Data10 (mod), Data11 (tv)

Each CSV has columns for 4, 8, 16, 32, 64, 128, and 256 m and one row per call sample.
Entries are correlations with the 1 m reference signal.

Workflow:
  1. Compute the mean and standard deviation by call type, measure, and distance.
  2. Combine the channels with weighted geometric and arithmetic means.
  3. If the three channels for a call have equal sample counts, also combine their rows and report mean ± SD.
  4. Print and export the results.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

DATE_DIR = str(next(Path(__file__).resolve().parents[1].glob("*/date/Code2_AfricanPenguins_signal_degradation.R")).parent)
OUT_DIR = Path(__file__).resolve().parent / "results"
os.makedirs(OUT_DIR, exist_ok=True)

DISTANCES = [4, 8, 16, 32, 64, 128, 256]

# Map call types and measures to source files.
FILES = {
    ("flat", "spectrogram"):       "Data03_correlation1m_flat_call_spectrogram.csv",
    ("mod",  "spectrogram"):       "Data04_correlation1m_modulated_call_spectrogram.csv",
    ("tv",   "spectrogram"):       "Data05_correlation1m_twovoice_call_spectrogram.csv",
    ("flat", "amp_spectrum"):      "Data06_correlation1m_flat_call_amplitude_spectrum.csv",
    ("mod",  "amp_spectrum"):      "Data07_correlation1m_modulated_call_amplitude_spectrum.csv",
    ("tv",   "amp_spectrum"):      "Data08_correlation1m_twovoice_call_amplitude_spectrum.csv",
    ("flat", "envelope"):          "Data09_correlation1m_flat_call_envelope.csv",
    ("mod",  "envelope"):          "Data10_correlation1m_modulated_call_envelope.csv",
    ("tv",   "envelope"):          "Data11_correlation1m_twovoice_call_envelope.csv",
}

CALL_TYPES = ["flat", "mod", "tv"]
MEASURES  = ["spectrogram", "amp_spectrum", "envelope"]

# Channel weights in spectrogram, amplitude spectrum, and envelope order.
W = {"spectrogram": 0.5, "amp_spectrum": 0.3, "envelope": 0.2}
assert abs(sum(W.values()) - 1.0) < 1e-9, "Weights must sum to 1"


def load_all():
    """Read the nine tables and index them by call type and measure."""
    data = {}
    for (ct, meas), fname in FILES.items():
        path = os.path.join(DATE_DIR, fname)
        df = pd.read_csv(path)  # Distance labels form the header.
        df.columns = [str(c).replace("m", "") for c in df.columns]
        df.columns = [int(float(c)) for c in df.columns]  # Convert distance labels to integers.
        data[(ct, meas)] = df.astype(float)
    return data


def main():
    data = load_all()

    # Per-channel statistics.
    print("=" * 100)
    print("Sample counts and missing values by file")
    print("=" * 100)
    rows_info = []
    for (ct, meas), df in data.items():
        rows_info.append({"call_type": ct, "measure": meas,
                          "n_samples": len(df), "n_missing": int(df.isna().sum().sum())})
    info_df = pd.DataFrame(rows_info)
    print(info_df.to_string(index=False))
    print()

    # Mean correlation by measure and distance.
    stat_rows = []
    for ct in CALL_TYPES:
        for d in DISTANCES:
            row = {"call_type": ct, "distance": d}
            for meas in MEASURES:
                col = data[(ct, meas)][d]
                row[f"r_{meas}"] = np.nanmean(col)
                row[f"sd_{meas}"] = np.nanstd(col)
                row[f"n_{meas}"] = int(col.notna().sum())
            stat_rows.append(row)
    stat = pd.DataFrame(stat_rows)

    # Composite fidelity.
    # A low channel value reduces the geometric mean multiplicatively.
    stat["F_geo"] = (
        stat["r_spectrogram"] ** W["spectrogram"]
        * stat["r_amp_spectrum"] ** W["amp_spectrum"]
        * stat["r_envelope"] ** W["envelope"]
    )
    # With the arithmetic mean, higher channel values can compensate for lower ones.
    stat["F_ari"] = (
        W["spectrogram"] * stat["r_spectrogram"]
        + W["amp_spectrum"] * stat["r_amp_spectrum"]
        + W["envelope"] * stat["r_envelope"]
    )

    # Combine matching rows only when the three channel files have equal sample counts.
    sample_rows = []
    for ct in CALL_TYPES:
        n = [len(data[(ct, m)]) for m in MEASURES]
        if len(set(n)) != 1:
            print(f"{ct}: Channel sample counts {n} differ. Combining cell means only.")
            continue
        # Align observations by sample and distance.
        aligned = pd.concat(
            [data[(ct, m)].stack() for m in MEASURES], axis=1
        )
        aligned.columns = MEASURES
        aligned = aligned.dropna()
        geo = (
            aligned["spectrogram"] ** W["spectrogram"]
            * aligned["amp_spectrum"] ** W["amp_spectrum"]
            * aligned["envelope"] ** W["envelope"]
        )
        ari = (
            W["spectrogram"] * aligned["spectrogram"]
            + W["amp_spectrum"] * aligned["amp_spectrum"]
            + W["envelope"] * aligned["envelope"]
        )
        # The index contains the sample number and distance.
        idx = aligned.index.to_frame()
        idx.columns = ["sample", "distance"]
        tmp = pd.DataFrame({
            "call_type": ct,
            "distance": idx["distance"].astype(int),
            "F_geo_sample": geo.values,
            "F_ari_sample": ari.values,
        })
        g = tmp.groupby("distance").agg(
            F_geo_mean=("F_geo_sample", "mean"),
            F_geo_sd=("F_geo_sample", "std"),
            F_ari_mean=("F_ari_sample", "mean"),
            F_ari_sd=("F_ari_sample", "std"),
        ).reset_index()
        g["call_type"] = ct
        sample_rows.append(g)

    # Join sample-level summaries for comparison.
    if sample_rows:
        sample_stat = pd.concat(sample_rows, ignore_index=True)
        stat = stat.merge(sample_stat, on=["call_type", "distance"], how="left")

    # Report results.
    cols = ["call_type", "distance",
            "r_spectrogram", "r_amp_spectrum", "r_envelope",
            "F_geo", "F_ari"]
    print("=" * 100)
    print(f"Acoustic fidelity (spectrogram {W['spectrogram']} / spectrum {W['amp_spectrum']} / envelope {W['envelope']})")
    print("=" * 100)
    for ct in CALL_TYPES:
        sub = stat[stat["call_type"] == ct]
        print(f"\n【{ct}】")
        print(sub[cols].round(4).to_string(index=False))
        if "F_geo_mean" in stat.columns:
            sub2 = sub[["distance", "F_geo_mean", "F_geo_sd"]].copy()
            print("  Sample-level geometric fidelity, mean ± SD:")
            print("  " + sub2.round(4).to_string(index=False).replace("\n", "\n  "))

    # Write the result table.
    stat.to_csv(os.path.join(OUT_DIR, "fidelity_by_distance.csv"), index=False)
    print(f"\nSaved {os.path.join(OUT_DIR, 'fidelity_by_distance.csv')}")

    # Compare a few sets of weights at the endpoints.
    print("\n" + "=" * 100)
    print("Sensitivity of geometric fidelity at 4 m and 256 m to the channel weights")
    print("=" * 100)
    alt_weights = [
        {"name": "Equal (1/3)", "w": {"spectrogram": 1/3, "amp_spectrum": 1/3, "envelope": 1/3}},
        {"name": "Baseline (0.5/0.3/0.2)", "w": W},
        {"name": "Spectral (0.4/0.4/0.2)", "w": {"spectrogram": 0.4, "amp_spectrum": 0.4, "envelope": 0.2}},
        {"name": "Spectrogram emphasis (0.7/0.2/0.1)", "w": {"spectrogram": 0.7, "amp_spectrum": 0.2, "envelope": 0.1}},
    ]
    sens_rows = []
    for alt in alt_weights:
        w = alt["w"]
        for ct in CALL_TYPES:
            sub = stat[stat["call_type"] == ct]
            for d in [4, 256]:
                r = sub[sub["distance"] == d].iloc[0]
                f = (r["r_spectrogram"] ** w["spectrogram"]
                     * r["r_amp_spectrum"] ** w["amp_spectrum"]
                     * r["r_envelope"] ** w["envelope"])
                sens_rows.append({"weight_scheme": alt["name"], "call_type": ct,
                                  "distance": d, "F_geo": f})
    sens = pd.DataFrame(sens_rows)
    piv = sens.pivot_table(index=["weight_scheme", "call_type"], columns="distance",
                           values="F_geo").round(4)
    print(piv.to_string())
    sens.to_csv(os.path.join(OUT_DIR, "fidelity_weight_sensitivity.csv"), index=False)


if __name__ == "__main__":
    main()
