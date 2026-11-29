"""Plot the seven rank-test results and their joint Holm adjustment."""

from common import ROOT, holm

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SECTION = ROOT / "03_nonparametric"
FEATURES = ("Duration", "F01", "Fpeak", "Q25", "Q50", "Q75", "PulseRate")
LABELS = ("Duration", "F01", "Fpeak", "Q25", "Q50", "Q75", "Pulse rate")
POSITIONS = np.array([8, 7, 6, 5, 4, 3, 0])
ALPHA = 0.05

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})


def load_results():
    original = pd.read_csv(SECTION / "tables" / "univariate_tests.csv").set_index("feature")
    if not original.index.is_unique or set(original.index) != set(FEATURES):
        raise ValueError("Expected the seven acoustic-feature tests used in the paper.")
    tests = original.loc[list(FEATURES)]
    if tests.test.tolist() != ["KWH"] * 6 + ["MWU"]:
        raise ValueError("Unexpected test assignments in the results table.")
    p_values = tests[["p", "p_holm7"]].to_numpy()
    if not np.all((p_values > 0) & (p_values <= 1)):
        raise ValueError("Log-scale p values must be in the interval (0, 1].")
    np.testing.assert_allclose(tests.p_holm7, holm(tests.p), rtol=1e-12)
    return tests


def main():
    tests = load_results()
    color = "#086788"
    neutral = "#526775"
    fig = plt.figure(figsize=(4.65, 3.35), facecolor="white")
    axis = fig.add_axes([0.205, 0.17, 0.752, 0.712])
    axis.set_xscale("log")
    axis.set(xlim=(1.19, 0.001), ylim=(-0.56, 9.2), xlabel="P value (log scale)")
    axis.set_xticks([1.0, 0.1, ALPHA, 0.01, 0.001], labels=["1", "0.1", "0.05", "0.01", "0.001"])
    axis.set_yticks(POSITIONS, labels=LABELS)
    axis.minorticks_off()
    axis.tick_params(axis="x", length=3, width=0.6, pad=3, color="#7d8d97")
    axis.tick_params(axis="y", length=0, pad=7)
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.spines["bottom"].set(color="#9baab2", linewidth=0.6)
    axis.axhline(2.05, color="#dce4e8", linewidth=0.8, zorder=0)
    axis.axvline(ALPHA, color="#6d7982", linestyle=(0, (3, 3)), linewidth=0.85, zorder=0)
    axis.hlines(POSITIONS, tests.p, tests.p_holm7, color="#b8c7cf", linewidth=1, zorder=1)
    dots = axis.scatter(
        tests.p, POSITIONS, facecolors="white", edgecolors=neutral, linewidths=1,
        s=24, marker="o", label="Unadjusted", zorder=3,
    )
    squares = axis.scatter(
        tests.p_holm7, POSITIONS, color=color, s=25, marker="s",
        linewidths=0, label="Holm-adjusted", zorder=4,
    )
    axis.legend(
        handles=[dots, squares], ncols=2, frameon=False, loc="lower left",
        bbox_to_anchor=(0.0, 1.035), borderaxespad=0, columnspacing=1.5, handletextpad=0.35,
    )

    group_transform = axis.get_yaxis_transform()
    axis.text(0.0, 8.83, "Kruskal–Wallis", transform=group_transform, weight="bold", color="#203645")
    axis.text(0.0, 1.17, "Mann–Whitney U", transform=group_transform, weight="bold", color="#203645")
    adjusted_peak = tests.loc["Fpeak", "p_holm7"]
    axis.annotate(
        f"{adjusted_peak:.4f}", (adjusted_peak, POSITIONS[FEATURES.index("Fpeak")]),
        xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", color=color,
    )

    output = SECTION / "figures" / "q1_nonparametric_tests_en"
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".svg"))
    fig.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
