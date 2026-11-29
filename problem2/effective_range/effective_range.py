# -*- coding: utf-8 -*-
"""
Question 2: effective communication ranges, uncertainty, and sensitivity.

This analysis uses propagation correlations from Data03–11.

Workflow:
  1. Compute 63 cell means by call, channel, and distance.
  2. Derive CRITIC envelope weight w_env and divide 1−w_env equally between the spectral channels.
  3. Fit μ(d)=a/√(1+(d/L)²) with one shared scale for the spectral channels and one envelope scale.
  4. Find the first threshold crossing of F(d) for potential (0.5) and reliable (0.7) recognition.
  5. Refit after omitting each distance and replace missing values with Q25 or zero in stress tests.
  6. Sweep recognition thresholds and envelope weights.
  7. Compare rankings for robustness.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

DATA_DIR = next(Path(__file__).resolve().parents[2].glob("*/date/Code2_AfricanPenguins_signal_degradation.R")).parent
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

DIST = np.array([4, 8, 16, 32, 64, 128, 256], dtype=float)
CALLS = ["flat", "mod", "tv"]
METRICS = ["spectrogram", "spectrum", "envelope"]
FILE_GRID = np.array([[3, 4, 5], [6, 7, 8], [9, 10, 11]])
GRID = np.geomspace(4, 256, 2000)
TAUS = (0.5, 0.6, 0.7)


def setup_font():
    for name in ("msyh.ttc", "msyh.ttf", "simhei.ttf", "simsun.ttc"):
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            fm.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = fm.FontProperties(fname=str(p)).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return


def load_raw():
    """Return raw correlations (3 calls, 3 channels, 300 samples, 7 distances), including NaNs."""
    raw = np.full((3, 3, 300, 7), np.nan)
    for mi in range(3):
        for ci in range(3):
            (path,) = DATA_DIR.glob(f"Data{FILE_GRID[mi, ci]:02d}_*.csv")
            df = pd.read_csv(path)
            df.columns = [int(float(str(c).replace("m", ""))) for c in df.columns]
            raw[ci, mi] = df.astype(float).to_numpy()
    return raw


def critic_weights(X):
    Xn = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    sigma = Xn.std(axis=0, ddof=0)
    r = np.corrcoef(Xn, rowvar=False)
    conflict = (1 - r).sum(axis=1)
    C = sigma * conflict
    return C / C.sum()


def retention(d, L):
    return 1.0 / np.sqrt(1.0 + (d / L) ** 2)


def fit_snr(means, keep):
    """Fit the SNR model to means (3, 3, 7) using a seven-element distance mask."""
    L_grid = np.geomspace(4, 1500, 401)
    groups = [(0, 1), (2,)]
    d = DIST[keep]
    obs = means[:, :, keep]
    params = []
    for call in range(3):
        for metrics in groups:
            o = obs[call, metrics]
            basis = retention(d[None, :], L_grid[:, None])
            ss = np.sum(basis ** 2, axis=1)
            ceilings = np.clip(o @ basis.T / ss, 0, 1)
            resid = ceilings.T[:, :, None] * basis[:, None, :] - o
            errs = np.sum(resid ** 2, axis=(1, 2))
            idx = int(np.argmin(errs))
            params.append((call, metrics, float(L_grid[idx]), ceilings[:, idx]))
    return params


def predict_snr(params, d):
    d = np.atleast_1d(d)
    est = np.empty((3, 3, len(d)))
    for call, metrics, L, a in params:
        est[call, metrics] = a[:, None] * retention(d, L)
    return est


def fidelity(channels, w_env):
    """Combine channel curves using w_env and two equal spectral weights of (1−w_env)/2."""
    w = np.array([(1 - w_env) / 2, (1 - w_env) / 2, w_env])
    return np.einsum("m,cmd->cd", w, channels)


def crossing(d, y, tau):
    below = np.flatnonzero(y < tau)
    if not len(below):
        return np.inf                    # At or above threshold through 256 m.
    j = below[0]
    if j == 0:
        return -np.inf                   # Below threshold at 4 m.
    f = (tau - y[j - 1]) / (y[j] - y[j - 1])
    l, r = d[j - 1], d[j]
    return l * (r / l) ** f


def D_of(params, w_env, tau):
    F = fidelity(predict_snr(params, GRID), w_env)
    return np.array([crossing(GRID, F[ci], tau) for ci in range(3)])


def fmt(x):
    if np.isinf(x):
        return "≥256" if x > 0 else "<4"
    return f"{x:.1f}"


def main():
    setup_font()
    raw = load_raw()
    means = np.nanmean(raw, axis=2)                      # (3,3,7)
    X = means.transpose(0, 2, 1).reshape(-1, 3)          # (21,3)
    w_crit = critic_weights(X)
    w_env = w_crit[2]
    print(f"CRITIC weights: spectrogram {w_crit[0]:.4f} / spectrum {w_crit[1]:.4f} / envelope {w_crit[2]:.4f}")

    params_full = fit_snr(means, np.ones(7, dtype=bool))

    # Main threshold crossings.
    print("\n== Effective communication ranges D(τ), SNR with CRITIC weights ==")
    D_full = {t: D_of(params_full, w_env, t) for t in TAUS}
    print(f"{'Call':<6}{'D(0.5)':>12}{'D(0.6)':>10}{'D(0.7)':>12}")
    for ci, c in enumerate(CALLS):
        print(f"{c:<6}{D_full[0.5][ci]:>10.1f} m{D_full[0.6][ci]:>8.1f} m{D_full[0.7][ci]:>10.1f} m")

    # Refit after leaving out each distance.
    loo_rows, range_rows = [], []
    for omit in range(7):
        keep = np.ones(7, dtype=bool); keep[omit] = False
        p = fit_snr(means, keep)
        for t in (0.5, 0.7):
            d = D_of(p, w_env, t)
            for ci, c in enumerate(CALLS):
                loo_rows.append(dict(omitted_m=int(DIST[omit]), threshold=t, call=c, D=d[ci]))
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(OUT / "leave_one_out.csv", index=False, encoding="utf-8-sig")
    print("\n== Leave-one-distance-out range bounds ==")
    print(f"{'Call':<6}{'Threshold':<10}{'Full-data D':>12}{'Min':>10}{'Max':>10}{'Censored':>10}")
    for ci, c in enumerate(CALLS):
        for t in (0.5, 0.7):
            sub = loo[(loo.call == c) & (loo.threshold == t)].D
            fin = sub[np.isfinite(sub)]
            cen = int((~np.isfinite(sub)).sum())
            full = D_full[t][ci]
            range_rows.append(dict(call=c, threshold=t, D_full=full,
                                   loo_min=fin.min(), loo_max=fin.max(), censored=c))
            print(f"{c:<6}{t:<6}{full:>8.1f} m{fin.min():>8.1f} m{fin.max():>8.1f} m{cen:>8}")
    pd.DataFrame(range_rows).to_csv(OUT / "effective_range.csv", index=False, encoding="utf-8-sig")

    # Sensitivity to missing propagation correlations.
    print("\n== Range D(τ) with missing values set to Q25 or zero ==")
    q25 = np.nanquantile(raw, 0.25, axis=2)              # (3,3,7)
    scen = {
        "available": means,
        "missing_at_q25": np.where(np.isnan(raw), q25[:, :, None, :], raw).mean(axis=2),
        "missing_at_zero": np.where(np.isnan(raw), 0.0, raw).mean(axis=2),
    }
    miss_rows = []
    for name, m in scen.items():
        p = fit_snr(m, np.ones(7, dtype=bool))
        for t in (0.5, 0.7):
            d = D_of(p, w_env, t)
            for ci, c in enumerate(CALLS):
                miss_rows.append(dict(scenario=name, threshold=t, call=c, D=d[ci]))
    miss = pd.DataFrame(miss_rows)
    miss.to_csv(OUT / "missingness_sensitivity.csv", index=False, encoding="utf-8-sig")
    for name in ("available", "missing_at_q25", "missing_at_zero"):
        sub = miss[miss.scenario == name]
        line = f"  {name:<16}"
        for t in (0.5, 0.7):
            d = {r.call: r.D for r in sub[sub.threshold == t].itertuples()}
            line += f"  {t}: " + "/".join(f"{c}={fmt(d[c])}" for c in CALLS)
        print(line)

    # Threshold sweep.
    tau_grid = np.linspace(0.05, 0.95, 91)
    F_full = fidelity(predict_snr(params_full, GRID), w_env)
    sweep = []
    for t in tau_grid:
        for ci, c in enumerate(CALLS):
            sweep.append(dict(threshold=t, call=c, D=crossing(GRID, F_full[ci], t)))
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "threshold_sweep.csv", index=False, encoding="utf-8-sig")

    # Envelope weight sweep.
    w_grid = np.linspace(0, 1, 101)
    wsweep = []
    for w in w_grid:
        for t in (0.5, 0.7):
            d = D_of(params_full, w, t)
            for ci, c in enumerate(CALLS):
                wsweep.append(dict(envelope_weight=w, threshold=t, call=c, D=d[ci]))
    wsweep = pd.DataFrame(wsweep)
    wsweep.to_csv(OUT / "weight_sweep.csv", index=False, encoding="utf-8-sig")

    # Find where the tv/mod ranking reverses at thresholds 0.5 and 0.7.
    print("\n== Envelope weight at which the tv/mod ranking changes ==")
    for t in (0.5, 0.7):
        sub = wsweep[wsweep.threshold == t].pivot(index="envelope_weight", columns="call", values="D")
        diff = sub["tv"] - sub["mod"]
        flip = w_grid[np.where(np.diff(np.signbit(diff)))[0]]
        if len(flip):
            print(f"  τ={t}: tv−mod changes sign near w={flip[0]:.3f}")
        else:
            print(f"  τ={t}: tv/mod ranking is constant in [0, 1]")

    # Compare fidelity and rankings at the observed distances.
    F_at_dist = fidelity(predict_snr(params_full, DIST), w_env)  # (3,7)
    print("\n== CRITIC-weighted fidelity at observed distances ==")
    print(f"{'distance':<10}" + "".join(f"{c:>10}" for c in CALLS))
    for k, dd in enumerate(DIST):
        print(f"{int(dd):<10}" + "".join(f"{F_at_dist[ci, k]:>10.3f}" for ci in range(3)))
    for dd, k in [(128, 5), (256, 6)]:
        order = [CALLS[i] for i in np.argsort(-F_at_dist[:, k])]
        print(f"  {dd} m ranking: {' > '.join(order)}")

    # Plot threshold and weight sensitivity.
    colors = {"flat": "#7CCD7C", "mod": "#8B4726", "tv": "#27408B"}
    labels = {"flat": "Flat", "mod": "Modulated", "tv": "Two-voice"}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5), dpi=200)
    for ci, c in enumerate(CALLS):
        s = sweep[sweep.call == c]
        d = s.D.replace([np.inf, -np.inf], [256, 4]).to_numpy()
        a1.plot(s.threshold, d, color=colors[c], lw=2, label=labels[c])
    a1.set_xlabel("Recognition threshold τ")
    a1.set_ylabel("Effective communication distance D (m)")
    a1.set_title("Threshold sensitivity (CRITIC weights)")
    a1.grid(ls=":", alpha=0.4); a1.legend(frameon=False)

    for t, ls in [(0.5, "-"), (0.7, "--")]:
        for ci, c in enumerate(CALLS):
            s = wsweep[(wsweep.threshold == t) & (wsweep.call == c)].sort_values("envelope_weight")
            d = s.D.replace([np.inf, -np.inf], [256, 4]).to_numpy()
            a2.plot(s.envelope_weight, d, color=colors[c], lw=2, ls=ls,
                    label=f"{labels[c]} τ={t}" if t == 0.5 else None)
    a2.axvline(w_env, color="k", ls=":", lw=1)
    a2.text(w_env, 245, f"CRITIC w={w_env:.2f}", rotation=90, fontsize=8, va="top")
    a2.axvline(1 / 3, color="gray", ls=":", lw=1)
    a2.text(1 / 3, 245, "Equal weights", rotation=90, fontsize=8, va="top")
    a2.set_xlabel("Envelope weight w (equal remaining spectral weights)")
    a2.set_ylabel("Effective communication distance D (m)")
    a2.set_title("Weight sensitivity")
    a2.grid(ls=":", alpha=0.4); a2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity.png")
    print(f"\nSaved {OUT / 'sensitivity.png'}")


if __name__ == "__main__":
    main()
