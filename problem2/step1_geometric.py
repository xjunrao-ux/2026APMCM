# -*- coding: utf-8 -*-
"""
Compare arithmetic and geometric combinations of the three fidelity channels.
Match the team workflow: decreasing isotonic fits, aggregation, log-distance interpolation, and first threshold crossing.
Verify the PAVA implementation against the team’s SciPy fits before comparing the aggregations.
"""
import numpy as np
import pandas as pd
from pathlib import Path
# Channel means, verified against the team data.
MINE = Path(__file__).resolve().parent / "results" / "fidelity_by_distance.csv"
# Team fits used as the reference.
THEIR_CH = MINE.with_name("channel_curves.csv")
THEIR_FK = MINE.with_name("fidelity_knots.csv")

DIST = np.array([4, 8, 16, 32, 64, 128, 256], dtype=float)
CALLS = ["flat", "mod", "tv"]
LEVELS = [0.5, 0.6, 0.7]
METRICS = ["r_spectrogram", "r_amp_spectrum", "r_envelope"]


def pava_noninc(y):
    """Fit decreasing isotonic regression using the pool-adjacent-violators algorithm."""
    y = np.asarray(y, dtype=float)
    means = list(y)
    sizes = [1] * len(y)
    i = 0
    while i < len(means) - 1:
        if means[i] < means[i + 1]:          # Adjacent means violate decreasing order.
            n = sizes[i] + sizes[i + 1]
            m = (means[i] * sizes[i] + means[i + 1] * sizes[i + 1]) / n
            means[i], sizes[i] = m, n
            del means[i + 1]; del sizes[i + 1]
            i = max(0, i - 1)                 # Recheck the preceding block after merging.
        else:
            i += 1
    return np.repeat(means, sizes)


def crossing(x, y, th):
    """Interpolate the first threshold crossing on a log-distance scale."""
    below = np.flatnonzero(y < th)
    if not len(below):
        return np.inf                       # right censored
    j = below[0]
    if j == 0:
        return -np.inf                      # left censored
    f = (th - y[j - 1]) / (y[j] - y[j - 1])
    left, right = x[j - 1], x[j]
    return left * (right / left) ** f


# Fit each channel to the observed means.
mine = pd.read_csv(MINE)
obs = np.zeros((3, 3, 7))
for ci, c in enumerate(CALLS):
    sub = mine[mine.call_type == c].sort_values("distance")
    for mi, m in enumerate(METRICS):
        obs[ci, mi] = sub[m].values
fits = np.array([[pava_noninc(obs[ci, mi]) for mi in range(3)] for ci in range(3)])

# Compare the PAVA fits with the team’s SciPy fits.
their = pd.read_csv(THEIR_CH)
maxdiff = 0.0
for ci, c in enumerate(CALLS):
    for mi, m in enumerate(["spectrogram", "spectrum", "envelope"]):
        tv = their[(their.call == c) & (their.metric == m)].sort_values("d").fitted.values
        maxdiff = max(maxdiff, float(np.max(np.abs(fits[ci, mi] - tv))))
print(f"Maximum absolute PAVA vs SciPy difference = {maxdiff:.2e} (expected near zero)")

# Aggregate the channels using arithmetic and geometric means.
ari = fits.mean(axis=1)                       # Equal-weight arithmetic mean.
geo = np.exp(np.mean(np.log(fits), axis=1))   # Equal-weight geometric mean.

# Compare the arithmetic mean against the team’s fidelity knots.
their_fk = pd.read_csv(THEIR_FK)
maxdiff_ari = 0.0
for ci, c in enumerate(CALLS):
    tv = their_fk[their_fk.call == c].sort_values("d").fitted.values
    maxdiff_ari = max(maxdiff_ari, float(np.max(np.abs(ari[ci] - tv))))
print(f"Maximum difference from the team’s arithmetic fidelity knots = {maxdiff_ari:.2e} (expected near zero)")

# Report both fidelity curves and their threshold crossings.
print("\n" + "=" * 88)
print("Equal-weight arithmetic and geometric fidelity at the seven distances")
print("=" * 88)
for ci, c in enumerate(CALLS):
    print(f"\n【{c}】")
    for i, d in enumerate(DIST):
        print(f"  {d:>4} m   Arithmetic {ari[ci, i]:.4f}   Geometric {geo[ci, i]:.4f}")

print("\n" + "=" * 88)
print("Effective communication distances from isotonic fits and log-distance interpolation")
print("=" * 88)
hdr = f"{'Call':<6}" + "".join(f"{f'D({t}) {method}':>20}" for t in LEVELS for method in ["arithmetic", "geometric"])
print(hdr)
for ci, c in enumerate(CALLS):
    row = f"{c:<6}"
    for T in LEVELS:
        row += f"{crossing(DIST, ari[ci], T):>18.2f}{crossing(DIST, geo[ci], T):>18.2f}"
    print(row)

# Rank calls using the raw means at 256 m.
print("\n" + "=" * 88)
print("Ranking based on the three observed channel means at 256 m")
print("=" * 88)
obs_ari = obs.mean(axis=1)[:, -1]
obs_geo = np.exp(np.mean(np.log(obs), axis=1))[:, -1]
for ci, c in enumerate(CALLS):
    print(f"  {c:<5} Arithmetic {obs_ari[ci]:.4f}   Geometric {obs_geo[ci]:.4f}")
print(f"  Arithmetic ranking: {[CALLS[i] for i in np.argsort(-obs_ari)]}")
print(f"  Geometric ranking: {[CALLS[i] for i in np.argsort(-obs_geo)]}")
