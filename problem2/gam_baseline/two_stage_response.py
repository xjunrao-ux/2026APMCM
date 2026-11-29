# -*- coding: utf-8 -*-
"""
Two-stage response model with a baseline response probability below the recognition threshold.

    P(response) = P(recognition|F) · p_rec + (1 − P(recognition|F)) · p_base
    P(recognition|F) = 1 / (1 + exp(−k(F−τ)))

    τ      = 0.5   (recognition midpoint)
    k      = 20    (higher values approach a hard threshold)
    p_rec  = 0.647 (response after recognition, approximated by the observed natural-call rate)
    p_base = 0.129 (baseline response, approximated by the observed control rate)

As fidelity drops below τ, the response probability approaches p_base.
This allows for responses at 200 m, where F is about 0.4.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

DATA_DIR = next(Path(__file__).resolve().parents[2].glob("*/date/Code2_AfricanPenguins_signal_degradation.R")).parent
GAM_CSV = Path(__file__).resolve().parents[1] / "results/gam_predictions.csv"
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

DIST = np.array([4, 8, 16, 32, 64, 128, 256], dtype=float)
CALLS = ["flat", "mod", "tv"]
METRICS = ["spectrogram", "spectrum", "envelope"]
FILE_GRID = np.array([[3, 4, 5], [6, 7, 8], [9, 10, 11]])

TAU, K, P_REC, P_BASE = 0.5, 20.0, 0.647, 0.129


def setup_font():
    for name in ("msyh.ttc", "msyh.ttf", "simhei.ttf", "simsun.ttc"):
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            fm.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = fm.FontProperties(fname=str(p)).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return


def load_gam():
    df = pd.read_csv(GAM_CSV)
    full = df[df.hold == 0]
    grid = np.sort(full.d.unique())
    gam = np.empty((3, 3, len(grid)))
    for ci, c in enumerate(CALLS):
        for mi, m in enumerate(METRICS):
            gam[ci, mi] = full[(full.call == c) & (full.metric == m)].sort_values("d").estimate.to_numpy()
    return grid, gam


def critic_weights(X):
    Xn = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    sigma = Xn.std(axis=0, ddof=0)
    r = np.corrcoef(Xn, rowvar=False)
    return (sigma * (1 - r).sum(axis=1)) / (sigma * (1 - r).sum(axis=1)).sum()


def sigmoid(F, tau=TAU, k=K):
    return 1.0 / (1.0 + np.exp(-k * (F - tau)))


def response_rate(F, tau=TAU, k=K, p_rec=P_REC, p_base=P_BASE):
    P = sigmoid(F, tau, k)
    return P * p_rec + (1 - P) * p_base


def main():
    setup_font()
    grid, gam = load_gam()
    means = np.zeros((3, 3, 7))
    for mi in range(3):
        for ci in range(3):
            (p,) = DATA_DIR.glob(f"Data{FILE_GRID[mi, ci]:02d}_*.csv")
            df = pd.read_csv(p)
            df.columns = [int(float(str(c).replace("m", ""))) for c in df.columns]
            means[ci, mi] = df.astype(float).mean(axis=0).to_numpy()
    w = critic_weights(means.transpose(0, 2, 1).reshape(-1, 3))
    F = np.einsum("m,cmd->cd", w, gam)          # CRITIC-weighted fidelity by call and grid point.

    # Calculate fidelity and response at the observed distances.
    print(f"Two-stage model parameters: τ={TAU}, k={K}, p_rec={P_REC}, p_base={P_BASE}")
    print(f"\nCRITIC weights: spectrogram {w[0]:.3f} / spectrum {w[1]:.3f} / envelope {w[2]:.3f}\n")
    print("Fidelity and predicted response probabilities at the observed distances")
    print(f"{'Distance':<10}{'Call':<6}{'F':>8}{'P(recognition|F)':>18}{'P(response)':>14}")
    play_dists = [50, 100, 150, 200]
    rows = []
    for d in play_dists:
        for ci, c in enumerate(CALLS):
            f = float(np.interp(d, grid, F[ci]))
            pr = response_rate(f)
            rows.append(dict(distance=d, call=c, F=f, P_ident=sigmoid(f), P_response=pr))
            print(f"{d:<8}{c:<6}{f:>8.3f}{sigmoid(f):>10.3f}{pr:>10.3f}")
    pd.DataFrame(rows).to_csv(OUT / "two_stage_response.csv", index=False, encoding="utf-8-sig")

    # Plot model predictions and observed response rates.
    pb = pd.read_csv(DATA_DIR / "Data02_AfricanPenguins_playbacks_data.csv")
    calls = pb[pb.Type == "call"]
    ctrl = pb[pb.Type == "control"]
    rc = calls.groupby("Distance").ResponseYesNo.mean()
    rc0 = ctrl.groupby("Distance").ResponseYesNo.mean()

    colors = {"flat": "#7CCD7C", "mod": "#8B4726", "tv": "#27408B"}
    labels = {"flat": "Flat", "mod": "Modulated", "tv": "Two-voice"}
    fig, ax = plt.subplots(figsize=(9, 6), dpi=200)
    for ci, c in enumerate(CALLS):
        ax.plot(grid, response_rate(F[ci]), color=colors[c], lw=2.2,
                label=f"{labels[c]} P(response)")
    ax.axhline(P_REC, color="k", ls="--", lw=1)
    ax.text(4.2, P_REC + 0.01, f"p_rec={P_REC}", fontsize=9)
    ax.axhline(P_BASE, color="gray", ls="--", lw=1)
    ax.text(4.2, P_BASE + 0.01, f"Baseline p_base={P_BASE}", fontsize=9, color="gray")
    ax.axvline(200, color="gray", ls=":", lw=1)
    ax.scatter(rc.index, rc.values, s=60, color="#C00000", marker="o",
               zorder=5, edgecolor="white", label="Observed natural-call response")
    ax.scatter(rc0.index, rc0.values, s=40, color="gray", marker="x",
               zorder=5, label="Observed control response")
    ax.set_xscale("log")
    ax.set_xticks(DIST); ax.set_xticklabels([str(int(d)) for d in DIST])
    ax.set_xlabel("Propagation distance (m)")
    ax.set_ylabel("Response probability")
    ax.set_ylim(0, 1)
    ax.grid(ls=":", alpha=0.4)
    ax.legend(fontsize=9, frameon=False, loc="center right")
    ax.set_title("Two-stage response model with soft recognition and baseline response")
    fig.tight_layout()
    fig.savefig(OUT / "two_stage_response.png")
    print(f"\nSaved {OUT / 'two_stage_response.png'}")


if __name__ == "__main__":
    main()
