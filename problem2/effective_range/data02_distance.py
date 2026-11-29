from pathlib import Path

# -*- coding: utf-8 -*-
"""Summarize the playback distances and observed response rates in Data02."""
import pandas as pd
import numpy as np

DATA = next(Path(__file__).resolve().parents[2].glob("*/date/Data02_AfricanPenguins_playbacks_data.csv"))
df = pd.read_csv(DATA)

calls = df[df.Type == "call"].copy()
controls = df[df.Type == "control"].copy()

print("== Data02 distances for natural calls ==")
print(calls.Distance.value_counts().sort_index().to_string())

print("\n== Observed response rates by distance and treatment ==")
rows = []
for d, g in calls.groupby("Distance"):
    c = controls[controls.Distance == d]
    rows.append(dict(
        Distance=d, n_call=len(g), n_control=len(c),
        call_resp=g.ResponseYesNo.mean(), ctrl_resp=c.ResponseYesNo.mean(),
        call_head=g.HeadsUpYesNo.mean(), call_vocal=g.VocalYesNo.mean(),
        call_approach=g.ApproachYesNo.mean(),
    ))
res = pd.DataFrame(rows).sort_values("Distance")
print(res.round(3).to_string(index=False))

print("\n== Natural-call response rates by distance and call type ==")
piv = calls.pivot_table(index="Distance", columns="CallType", values="ResponseYesNo", aggfunc="mean")
print(piv.round(3).to_string())
