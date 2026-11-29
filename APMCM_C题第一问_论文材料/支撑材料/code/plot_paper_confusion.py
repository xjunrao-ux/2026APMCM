"""Plot the Question 1 paper model's out-of-fold confusion matrix."""

from common import GROUPS, ROOT

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


SECTION = ROOT / "02_classification"
LABELS = ("Flat", "Modulated", "Two-voice")
MODEL = "Fpeak_pulse_full"
STEM = "q1_confusion_matrix_en"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})


def load_verified_counts():
    predictions = pd.read_csv(SECTION / "tables" / "classification_oof.csv")
    if not predictions.source_row.is_unique:
        raise ValueError("Expected one out-of-fold prediction per call.")
    counts = pd.crosstab(predictions.CallType, predictions[MODEL])
    counts = counts.reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    expected = pd.read_csv(SECTION / "tables" / "paper_model_confusion.csv", index_col="actual")
    pd.testing.assert_frame_equal(counts, expected, check_names=False)
    if counts.to_numpy().sum() != len(predictions):
        raise ValueError("Some observed or predicted labels were outside the three call types.")
    return counts.to_numpy()


def main():
    counts = load_verified_counts()
    max_count = int(counts.max())
    scale_limit = int(np.ceil(max_count / 10)) * 10
    tones = LinearSegmentedColormap.from_list(
        "call_counts", ["#f3f7fa", "#4383a8", "#123c59"]
    )
    fig = plt.figure(figsize=(3.52, 3.26), facecolor="white")
    axis = fig.add_axes([0.275, 0.185, 0.545, 0.595])
    color_axis = fig.add_axes([0.856, 0.185, 0.031, 0.595])
    centers = np.arange(len(LABELS)) + 0.5
    edges = np.arange(len(LABELS) + 1)
    tiles = axis.pcolormesh(
        edges, edges, counts, cmap=tones, vmin=0, vmax=scale_limit,
        edgecolors="white", linewidth=1.15,
    )
    axis.set(
        xlim=(0, len(LABELS)), ylim=(len(LABELS), 0),
        xticks=centers, yticks=centers, xticklabels=LABELS, yticklabels=LABELS,
        xlabel="Predicted call type", ylabel="Observed call type", aspect="equal",
    )
    axis.tick_params(axis="both", length=0, pad=4)
    for spine in axis.spines.values():
        spine.set_visible(False)

    for (row, column), count in np.ndenumerate(counts):
        shade = "#ffffff" if count / scale_limit >= 0.45 else "#18364a"
        axis.text(
            column + 0.5, row + 0.5, str(count),
            ha="center", va="center", color=shade, fontsize=12,
            fontweight="bold" if count else "normal",
        )

    key = fig.colorbar(tiles, cax=color_axis, ticks=MaxNLocator(nbins=5, integer=True))
    key.set_label("Number of calls", labelpad=4)
    key.ax.tick_params(length=2.5, width=0.5, pad=2)
    key.outline.set_visible(False)

    fig.text(0.058, 0.936, "Out-of-fold confusion matrix", fontsize=11, weight="bold", color="#173246")
    fig.text(0.058, 0.877, f"Leave-one-batch-out validation ({counts.sum()} calls)",
             fontsize=7.5, color="#4b6270")

    output = SECTION / "figures" / STEM
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".svg"))
    fig.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
