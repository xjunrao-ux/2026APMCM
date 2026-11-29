"""Render the English playback figure from the Q3 latency predictions CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
CSV_NAME = "q3_latency_predictions.csv"
PROJECT_CSV = HERE.parent / "Capmcm26312497fj(1)/problem3/team_results" / CSV_NAME
DISTANCES = (50, 100, 150)
SOUNDS = {
    "control": ("Control", "#8C97A6"),
    "flat": ("Flat", "#3D7EAF"),
    "mod": ("Modulated", "#BA6A46"),
    "tv": ("Two-voice", "#39877D"),
}
INK = "#223142"
MEDIAN = "median_if_event_s"


def load_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source)
                if row["Context"] == "standardized" and row["Npenguins"] == "8"]
    index = {(row["CallType"], int(row["Distance"]), row["behavior"]): row for row in rows}
    expected = {(sound, distance, behavior) for sound in SOUNDS for distance in DISTANCES
                for behavior in ("Any", "HeadsUp", "Vocal", "Approach")}
    if index.keys() != expected or len(rows) != len(expected):
        raise ValueError("Expected one standardized prediction per sound, distance, and behavior.")
    return index


def interval(row, metric):
    estimate, lower, upper = (float(row[metric + suffix]) for suffix in ("", "_lo", "_hi"))
    if not 0 <= lower <= estimate <= upper:
        raise ValueError(f"Invalid interval for {metric}: {lower}, {estimate}, {upper}")
    return estimate, lower, upper


def draw_bar(ax, x, row, metric, color, width, *, pooled=False):
    estimate, lower, upper = interval(row, metric)
    zero_observed = (not pooled and int(row["n_at_distance_any_size"]) > 0
                     and int(row["events_at_distance_any_size"]) == 0)
    ax.bar(x, estimate, width=width, color="white" if zero_observed else color,
           edgecolor=color, linewidth=0.75 if zero_observed else 0,
           hatch="///" if zero_observed else None,
           yerr=[[estimate - lower], [upper - estimate]],
           error_kw={"ecolor": INK, "elinewidth": 0.85, "capsize": 2.4, "capthick": 0.85})
    return estimate, upper


def plot(predictions, output):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9BA8B6",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "hatch.linewidth": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(7.205, 4.0), facecolor="white")
    layout = fig.add_gridspec(2, 2, left=0.115, right=0.986, bottom=0.165, top=0.83,
                              width_ratios=(1.02, 1), wspace=0.36, hspace=0.30)
    probability = fig.add_subplot(layout[0, 0])
    first_response = fig.add_subplot(layout[1, 0], sharex=probability)
    behaviors = fig.add_subplot(layout[:, 1])
    for label, ax in zip("abc", (probability, first_response, behaviors)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.65, color="#E0E7EE")
        ax.tick_params(length=2.5, width=0.7, pad=3)
        ax.annotate(label, (0, 1), xycoords="axes fraction", xytext=(-23, 6),
                    textcoords="offset points", weight="bold", fontsize=10,
                    ha="left", va="bottom")

    offsets = (-0.30, -0.10, 0.10, 0.30)
    for group, distance in enumerate(DISTANCES):
        for (sound, (_, color)), offset in zip(SOUNDS.items(), offsets):
            row = predictions[sound, distance, "Any"]
            draw_bar(probability, group + offset, row, "p_event_60", color, 0.17)
            draw_bar(first_response, group + offset, row, MEDIAN, color, 0.17)

    probability.set_ylabel("Response probability\nwithin 60 s")
    probability.set_ylim(0, 1)
    probability.set_yticks((0, 0.25, 0.5, 0.75, 1))
    probability.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    probability.tick_params(axis="x", bottom=False, labelbottom=False)
    first_response.set_ylabel("First response\nMedian time (s)")
    first_response.set_xlabel("Playback distance (m)")
    first_response.set_ylim(0, 3.65)
    first_response.set_yticks((0, 1, 2, 3))
    first_response.set_xticks(range(len(DISTANCES)), DISTANCES)
    first_response.set_xlim(-0.48, 2.48)
    fig.align_ylabels([probability, first_response])

    behavior_bars = (
        (0.00, "flat", "HeadsUp"),
        (1.25, "flat", "Vocal"),
        (2.00, "mod", "Vocal"),
        (2.75, "tv", "Vocal"),
        (4.00, "flat", "Approach"),
    )
    for x, sound, behavior in behavior_bars:
        pooled = behavior != "Vocal"
        if pooled and len({interval(predictions[key, 100, behavior], MEDIAN)
                           for key in ("flat", "mod", "tv")}) != 1:
            raise ValueError(f"Expected a common latency estimate for {behavior}.")
        color = "#53657A" if pooled else SOUNDS[sound][1]
        estimate, upper = draw_bar(behaviors, x, predictions[sound, 100, behavior], MEDIAN,
                                   color, 0.58, pooled=pooled)
        behaviors.text(x, upper + 0.20, f"{estimate:.2f}", ha="center", va="bottom", fontsize=8)

    behaviors.set_xticks((0, 2, 4), ("Heads-up", "Vocalization", "Approach"))
    behaviors.set_xlim(-0.52, 4.52)
    behaviors.set_ylim(0, 12)
    behaviors.set_yticks(range(0, 13, 2))
    behaviors.set_xlabel("Behavior at 100 m", labelpad=6)
    behaviors.set_ylabel("Median latency (s)")

    legend = [Patch(facecolor=color, label=label) for label, color in SOUNDS.values()]
    legend.append(Patch(facecolor="white", edgecolor=SOUNDS["mod"][1],
                        hatch="///", label="0/5 responses observed"))
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.54, 0.975),
               ncol=5, frameon=False, handlelength=1.25, handletextpad=0.45,
               columnspacing=1.55, fontsize=8)

    for extension in (".png", ".pdf", ".svg"):
        fig.savefig(output.with_suffix(extension), dpi=600)
    plt.close(fig)


def main():
    local_csv = HERE / CSV_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=local_csv if local_csv.exists() else PROJECT_CSV)
    parser.add_argument("--output", type=Path, default=HERE / "q3_latency_conclusion_en")
    args = parser.parse_args()
    plot(load_predictions(args.source), args.output)


if __name__ == "__main__":
    main()
