"""Build the Q2 manuscript figures and audit ranges from the saved GAM fits."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
import numpy as np
import pandas as pd

from gam_baseline.gam_fidelity import CALLS, METRICS, TAUS, crossing, load_gam

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASE = ROOT / "gam_baseline" / "results"
FIGURES = RESULTS / "figures"
COLORS = ["#32648e", "#ad522d", "#12786e"]
LABELS = ["Flat", "Modulated", "Two-voice"]
STYLES = ["-", "--", "-."]


def export(fig, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + suffix), dpi=240)
    plt.close(fig)


def threshold_panel(ax, grid, curves):
    thresholds = np.linspace(.05, .95, 181)
    for curve, color, label, style in zip(curves, COLORS, LABELS, STYLES):
        limits = np.array([crossing(grid, curve, t) for t in thresholds])
        ax.plot(thresholds, np.where(np.isfinite(limits), limits, np.nan),
                color=color, label=label, ls=style)
        for mask, distance, marker in [(np.isposinf(limits), 256, "^"), (np.isneginf(limits), 4, "x")]:
            ax.scatter(thresholds[mask][::5], np.full(mask.sum(), distance)[::5],
                       color=color, s=10, marker=marker)
        ax.scatter(TAUS, [crossing(grid, curve, t) for t in TAUS], color=color, s=20)
    for t in TAUS:
        ax.axvline(t, color=".8", lw=.8, zorder=0)
    ax.set(xlabel="Required acoustic fidelity", ylabel="Threshold distance (m)", ylim=(-8, 280))
    ax.text(.95, 259, "▲ At least 256 m", ha="right", fontsize=8)
    ax.text(.05, 12, "× Below threshold at 4 m", fontsize=8)


def fidelity_panel(ax, grid, curves, se, ranges):
    for i, (curve, color, label, style) in enumerate(zip(curves, COLORS, LABELS, STYLES)):
        ax.plot(grid, curve, color=color, label=label, ls=style)
        ax.fill_between(grid, curve-se[i], curve+se[i], color=color, alpha=.15)
        rows = ranges[ranges.call == CALLS[i]]
        ax.scatter(rows.D, rows.threshold, color=color, s=18, zorder=3)
    for t in TAUS:
        ax.axhline(t, ls=":", color=".5", lw=.8)
    ax.set(xscale="log", xlim=(4, 256), ylim=(.1, .88), xlabel="Distance (m, log scale)",
           ylabel="Acoustic fidelity (CRITIC)")
    knots = [4, 8, 16, 32, 64, 128, 256]
    ax.set_xticks(knots, labels=knots)


def main():
    grid, gam = load_gam()
    weights = pd.read_csv(BASE / "weights_comparison.csv").set_index("metric").loc[METRICS, "critic"].to_numpy()
    curves = np.einsum("m,cmd->cd", weights, gam)
    ranges = pd.read_csv(BASE / "gam_effective_range.csv").query("weight.str.startswith('critic')", engine="python")
    audit = pd.read_csv(RESULTS / "audit_63.csv")
    se = []
    for call in CALLS:
        errors = []
        for metric, w in zip(METRICS, weights):
            group = audit.query("call == @call and metric == @metric").sort_values("d")
            sd = group.sd * np.sqrt((group.valid - 1) / group.valid)
            errors.append(w * np.interp(np.log2(grid), np.log2(group.d), sd / np.sqrt(group.valid)))
        se.append(np.linalg.norm(errors, axis=0))
    for row in ranges.itertuples():
        i = CALLS.index(row.call)
        np.testing.assert_allclose(
            [crossing(grid, values, row.threshold) for values in
             (curves[i], curves[i]-se[i], curves[i]+se[i])],
            [row.D, row.D_lo, row.D_hi], atol=1e-6)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    fidelity_panel(ax, grid, curves, se, ranges)
    ax.legend(title="Shading: ±1 SE", frameon=False)
    export(fig, FIGURES / "02_fidelity")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    threshold_panel(ax, grid, curves)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, .9))
    export(fig, FIGURES / "03_threshold_distance")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    fidelity_panel(axes[0], grid, curves, se, ranges)
    threshold_panel(axes[1], grid, curves)
    axes[0].legend(title="Shading: ±1 SE", frameon=False, fontsize=8)
    ax = axes[2]
    weight_grid = np.linspace(0, 1, 101)
    for curve, color in zip(gam, COLORS):
        for t, style in [(.5, "-"), (.7, "--")]:
            distances = np.array([crossing(grid, ((1-w)/2)*(curve[0]+curve[1])+w*curve[2], t)
                                  for w in weight_grid])
            ax.plot(weight_grid, np.where(np.isfinite(distances), distances, np.nan), ls=style, color=color)
            mask = ~np.isfinite(distances)
            ax.scatter(weight_grid[mask][::4], np.where(distances[mask][::4] > 0, 256, 4),
                       color=color, s=10, marker="x")
    ax.axvspan(.45, .46, color=".8", alpha=.6)
    ax.annotate("Rank switch at 0.45–0.46", xy=(.455, 56), xytext=(.52, 78),
                arrowprops={"arrowstyle": "-", "color": ".35"}, fontsize=8)
    for t, style in [(.5, "-"), (.7, "--")]:
        ax.plot([], [], color=".35", ls=style, label=f"Threshold {t}")
    ax.scatter([], [], color=".35", marker="x", label="Below threshold at 4 m")
    ax.legend(frameon=False, fontsize=8)
    ax.set(xlabel="Envelope weight (other weights equal)", ylabel="Threshold distance (m)")
    for i, (ax, title) in enumerate(zip(axes, ["Acoustic fidelity", "Threshold sensitivity", "Weight sensitivity"])):
        ax.set_title(f"{chr(97+i)}   {title}", loc="left")
    export(fig, BASE / "gam_fidelity")

    data = next(ROOT.parents[1].glob("*/date/Data02_AfricanPenguins_playbacks_data.csv")).parent
    trials = pd.read_csv(next(data.glob("Data02*.csv")))
    counts = trials.groupby(["Type", "Distance"]).ResponseYesNo.agg(["sum", "size"]).reset_index()
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    fidelity_panel(axes[0], grid, curves, se, ranges)
    axes[0].set_xlabel("")
    axes[0].legend(frameon=False)
    ax = axes[1]
    for sound, color, marker, offset in [("call", "#a23d3f", "o", 8), ("control", "#404b59", "x", -12)]:
        rows = counts[counts.Type == sound]
        rate = rows["sum"]/rows["size"]
        ax.scatter(rows.Distance, rate, color=color, marker=marker,
                   label="Natural calls pooled" if sound == "call" else "Control")
        for distance, y, events, size in zip(rows.Distance, rate, rows["sum"], rows["size"]):
            ax.annotate(f"{events}/{size}", (distance, y), xytext=(0, offset),
                        textcoords="offset points", ha="center", fontsize=8, color=color)
    ax.set(xlabel="Distance (m, log scale)", ylabel="Observed response fraction", ylim=(-.13, 1.16))
    ax.legend(frameon=False, loc="center left")
    export(fig, BASE / "fidelity_vs_playback")

    # Stress-test the saved GAM baseline with observed-scale shifts at the measured knots.
    # This sensitivity calculation keeps the fitted GAM and CRITIC weights fixed.
    output = []
    for i, call in enumerate(CALLS):
        groups = [audit.query("call == @call and metric == @metric").sort_values("d") for metric in METRICS]
        for scenario, column in [("missing_at_q25", "q25"), ("missing_at_zero", None)]:
            shifts = []
            for group, weight in zip(groups, weights):
                replacement = group[column] if column else 0
                shift = group.missing_fraction * (replacement - group["mean"])
                shifts.append(weight * np.interp(np.log2(grid), np.log2(group.d), shift))
            fidelity = curves[i] + np.sum(shifts, axis=0)
            for t in TAUS:
                limit = crossing(grid, fidelity, t)
                status = "crossing" if np.isfinite(limit) else "below_at_4m" if limit < 0 else "at_least_256m"
                output.append((scenario, call, t, limit if np.isfinite(limit) else np.nan, status))
    sensitivity = pd.DataFrame(output, columns=["scenario", "call", "threshold", "distance_m", "status"])
    sensitivity.to_csv(RESULTS / "gam_critic_distance_sensitivity.csv", index=False)
    print(sensitivity.round(2).to_string(index=False))

if __name__ == "__main__":
    main()
