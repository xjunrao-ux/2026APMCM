# -*- coding: utf-8 -*-
"""
Question 2: CRITIC-weighted fidelity and SNR degradation curves.
================================================

Workflow:
  1. Calculate 63 cell means from Data03–11 by call type, channel, and distance.
  2. Calculate CRITIC weights from the three channels across 21 call-by-distance cells.
     Multiply each channel’s standard deviation by the sum of its conflicts (1−correlation).
  3. Compare CRITIC-weighted arithmetic and geometric fidelity.
  4. Fit μ(d)=a/√(1+(d/L)^2) to each channel.
     Share L between spectrogram and spectrum and fit a separate L for the envelope.
  5. Combine the SNR curves using the CRITIC weights.
     Overlay cubic splines fitted to the observed composite means.

Dependencies: NumPy, pandas, SciPy, and matplotlib.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.interpolate import CubicSpline


def setup_cjk_font():
    """Load a Windows CJK font when available for compatibility with legacy labels."""
    for name in ("msyh.ttc", "msyh.ttf", "simhei.ttf", "simsun.ttc"):
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            fm.fontManager.addfont(str(p))
            prop = fm.FontProperties(fname=str(p))
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False

# Configuration.
DATA_DIR = next(Path(__file__).resolve().parents[2].glob("*/date/Code2_AfricanPenguins_signal_degradation.R")).parent
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

DIST = np.array([4, 8, 16, 32, 64, 128, 256], dtype=float)
CALLS = ["flat", "mod", "tv"]
METRICS = ["spectrogram", "spectrum", "envelope"]

# File mapping for Data03–11.
# In order: spectrogram (03–05), spectrum (06–08), and envelope (09–11).
FILE_GRID = np.array([
    [3, 4, 5],   # spectrogram: flat, mod, tv
    [6, 7, 8],   # spectrum
    [9, 10, 11], # envelope
])


def load_means():
    """Read the nine CSVs and return means by call, channel, and distance."""
    means = np.zeros((3, 3, 7))
    for mi in range(3):
        for ci in range(3):
            (path,) = DATA_DIR.glob(f"Data{FILE_GRID[mi, ci]:02d}_*.csv")
            df = pd.read_csv(path)
            df.columns = [int(float(str(c).replace("m", ""))) for c in df.columns]
            means[ci, mi] = df.astype(float).mean(axis=0).to_numpy()
    return means


# CRITIC weighting.
def critic_weights(X):
    """
    X contains 21 call-by-distance rows and three channel columns.
    Return the weights, contrast, conflict, and information scores.
    """
    # Scale correlations to [0, 1]. Higher values represent better fidelity.
    Xn = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    # Contrast is the standard deviation of each channel.
    sigma = Xn.std(axis=0, ddof=0)
    # Conflict is the sum of 1 minus Pearson correlation with the other channels.
    r = np.corrcoef(Xn, rowvar=False)
    conflict = (1 - r).sum(axis=1)
    # Information is contrast times conflict.
    C = sigma * conflict
    w = C / C.sum()
    return w, sigma, conflict, C


def fidelity_arith(channels, w):
    """Return weighted arithmetic fidelity across the channel axis."""
    return np.einsum("m,cmd->cd", w, channels)


def fidelity_geo(channels, w):
    """Return weighted geometric fidelity for positive channel values."""
    c = np.clip(channels, 1e-12, None)
    return np.exp(np.einsum("m,cmd->cd", w, np.log(c)))


# SNR degradation model.
def retention(d, L):
    """Model correlation as sqrt(S/(1+S)) under spherical spreading and stationary noise."""
    return 1.0 / np.sqrt(1.0 + (d / L) ** 2)


def fit_snr(means):
    """
    Fit one L for spectrogram and spectrum and a separate L for the envelope per call.
    Search a grid of L values and solve the bounded near-field amplitude analytically.
    Return a list of (call, metrics_group, L, a_vector) tuples.
    """
    L_grid = np.geomspace(4, 1500, 401)
    groups = [(0, 1), (2,)]  # Spectral channels and envelope.
    parameters = []
    for call in range(3):
        for metrics in groups:
            observed = means[call, metrics]          # (n_metrics, 7)
            basis = retention(DIST[None, :], L_grid[:, None])  # (n_L, 7)
            ss = np.sum(basis ** 2, axis=1)          # (n_L,)
            ceilings = np.clip(observed @ basis.T / ss, 0, 1)  # (n_metrics, n_L)
            resid = ceilings.T[:, :, None] * basis[:, None, :] - observed
            errors = np.sum(resid ** 2, axis=(1, 2))  # (n_L,)
            idx = int(np.argmin(errors))
            parameters.append((call, metrics, float(L_grid[idx]), ceilings[:, idx]))
    return parameters


def predict_snr(parameters, d):
    """Predict SNR-based correlations by call, channel, and distance."""
    est = np.empty((3, 3, len(np.atleast_1d(d))))
    for call, metrics, L, a in parameters:
        est[call, metrics] = a[:, None] * retention(np.atleast_1d(d), L)
    return est


def main():
    setup_cjk_font()
    means = load_means()  # (3,3,7)

    # Estimate weights from the 21 cells and three channels.
    X = means.transpose(0, 2, 1).reshape(-1, 3)  # (21,3)
    w, sigma, conflict, C = critic_weights(X)

    crit = pd.DataFrame({
        "metric": METRICS,
        "weight": w,
        "contrast_sigma": sigma,
        "conflict": conflict,
        "information_C": C,
    })
    crit.to_csv(OUT / "critic_weights.csv", index=False, encoding="utf-8-sig")
    print("== CRITIC weights ==")
    print(crit.round(4).to_string(index=False))

    # Combine observed channel means into fidelity at the seven measured distances.
    f_ari = fidelity_arith(means, w)   # (3,7)
    f_geo = fidelity_geo(means, w)     # (3,7)
    rows = []
    for ci, c in enumerate(CALLS):
        for k, d in enumerate(DIST):
            rows.append(dict(call=c, distance=int(d),
                             F_arith_critic=f_ari[ci, k], F_geo_critic=f_geo[ci, k]))
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "fidelity_critic_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n== CRITIC-weighted fidelity by call (first rows) ==")
    print(comp.head(7).round(4).to_string(index=False))

    # Fit the SNR degradation model.
    params = fit_snr(means)
    snr_rows = []
    for call, metrics, L, a in params:
        for j, mi in enumerate(metrics):
            snr_rows.append(dict(call=CALLS[call], metric=METRICS[mi],
                                 length_L_m=L, ceiling_a=a[j]))
    snr = pd.DataFrame(snr_rows)
    snr.to_csv(OUT / "snr_parameters.csv", index=False, encoding="utf-8-sig")
    print("\n== SNR model parameters ==")
    print(snr.round(4).to_string(index=False))

    # Combine and plot the predicted channel curves on a fine grid.
    grid = np.geomspace(4, 256, 400)
    est = predict_snr(params, grid)     # Channel predictions by call and distance.
    F_ari = fidelity_arith(est, w)      # Weighted arithmetic fidelity.
    F_geo = fidelity_geo(est, w)        # Weighted geometric fidelity for the export.

    # Fit comparison splines to arithmetic fidelity at the seven measured distances.
    spline_curves = np.empty_like(F_ari)
    for ci in range(3):
        spline_curves[ci] = CubicSpline(DIST, f_ari[ci])(grid)

    # Export SNR and spline predictions.
    spline_df = pd.DataFrame({"distance": np.round(grid, 4)})
    for ci, c in enumerate(CALLS):
        spline_df[f"F_snr_{c}"] = F_ari[ci]
        spline_df[f"F_spline_{c}"] = spline_curves[ci]
    spline_df.to_csv(OUT / "spline_vs_snr.csv", index=False, encoding="utf-8-sig")

    colors = {"flat": "#7CCD7C", "mod": "#8B4726", "tv": "#27408B"}
    labels = {"flat": "Flat", "mod": "Modulated", "tv": "Two-voice"}

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=200)
    for ci, c in enumerate(CALLS):
        ax.plot(grid, F_ari[ci], color=colors[c], lw=2.4,
                label=f"{labels[c]} SNR")
        ax.plot(grid, spline_curves[ci], color=colors[c], lw=1.5, ls="--",
                label=f"{labels[c]} cubic spline")
        ax.scatter(DIST, f_ari[ci], color=colors[c], s=26, zorder=5, edgecolor="white")
    ax.set_xscale("log")
    ax.set_xticks(DIST)
    ax.set_xticklabels([str(int(d)) for d in DIST])
    ax.set_xlabel("Propagation distance (m)")
    ax.set_ylabel("Acoustic fidelity F (CRITIC-weighted arithmetic mean)")
    ax.set_ylim(0, 1)
    ax.set_title("Fidelity decay by call type: SNR model and cubic splines")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "degradation_curves.png")
    fig.savefig(OUT / "degradation_curves.pdf")
    print(f"\nSaved {OUT / 'degradation_curves.png'}")

    # Check for spline predictions outside the possible fidelity range.
    print("\n== Cubic spline range check (fidelity is bounded by [0, 1]) ==")
    for ci, c in enumerate(CALLS):
        print(f"  {c:<5} spline min={spline_curves[ci].min():.3f}  max={spline_curves[ci].max():.3f}")

    print("\n== Effective communication distances: first crossing with log-distance interpolation ==")
    for ci, c in enumerate(CALLS):
        for T in (0.5, 0.6, 0.7):
            below = np.flatnonzero(F_ari[ci] < T)
            if not len(below):
                print(f"  {c:<5} D({T}) ≥ 256 m (no crossing)")
            elif below[0] == 0:
                print(f"  {c:<5} D({T}) < 4 m")
            else:
                j = below[0]
                f = (T - F_ari[ci, j - 1]) / (F_ari[ci, j] - F_ari[ci, j - 1])
                left, right = grid[j - 1], grid[j]
                D = left * (right / left) ** f
                print(f"  {c:<5} D({T}) = {D:6.1f} m")


if __name__ == "__main__":
    main()
