"""Render point-estimate figures for Q3 factor effects and behavior combinations."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "Capmcm26312497fj(1)/problem3/team_results"
INK = "#223142"
MUTED = "#506279"
GRID = "#E1E8EF"
BEHAVIORS = {"HeadsUp": "Heads-up", "Vocal": "Vocalization", "Approach": "Approach"}
SOUNDS = {
    "control": ("Control", "#8C97A6"),
    "flat": ("Flat", "#3D7EAF"),
    "mod": ("Modulated", "#BA6A46"),
    "tv": ("Two-voice", "#39877D"),
}
COMBINATIONS = {
    "000": ("None", "#E6EBF0"),
    "H": ("H", "#ACCAE1"),
    "V": ("V", "#6D9FC8"),
    "A": ("A", "#E6C2A7"),
    "HV": ("H+V", "#326799"),
    "HA": ("H+A", "#D9A077"),
    "VA": ("V+A", "#BD7850"),
    "HVA": ("H+V+A", "#894927"),
}


def read_values(directory, filename, keys, metric):
    path = directory / filename
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    values = {tuple(row[key] for key in keys): float(row[metric]) for row in rows}
    if len(values) != len(rows) or not all(np.isfinite(value) for value in values.values()):
        raise ValueError(f"Duplicate keys or non-finite estimates in {filename}.")
    return values


def factor_figure(directory):
    calls = read_values(directory, "q3_response_contrasts.csv", ("contrast", "behavior"), "difference")
    other = read_values(directory, "q3_factor_effects.csv", ("comparison", "group", "behavior"), "difference")
    groups = (
        ("Call type", [(f"{SOUNDS[sound][0]} vs control", [calls[f"{sound}-control", b] for b in BEHAVIORS])
                       for sound in ("flat", "mod", "tv")]),
        ("Context", [("Searching vs commuting", [other["searching-commuting", "natural_equal", b] for b in BEHAVIORS]),
                     ("After feeding vs commuting", [other["after-commuting", "natural_equal", b] for b in BEHAVIORS])]),
        ("Distance", [("100 m vs 50 m", [other["100m-50m", "natural_equal", b] for b in BEHAVIORS])]),
        ("Group size", [("8 vs 4 penguins", [other["8penguins-4penguins", "natural_equal", b] for b in BEHAVIORS])]),
    )
    fig = plt.figure(figsize=(7.205, 3.65), facecolor="white")
    ax = fig.add_axes([0.055, 0.26, 0.90, 0.66])
    ax.set_xlim(0, 7.87)
    ax.set_ylim(7.4, -0.72)
    ax.axis("off")
    cmap = LinearSegmentedColormap.from_list("probability_change", ["#A6542F", "#F6F8FB", "#205D90"])
    norm = TwoSlopeNorm(vmin=-50, vcenter=0, vmax=50)
    columns = (4.24, 5.46, 6.68)
    for x, heading in zip(columns, BEHAVIORS.values()):
        ax.text(x + 0.57, -0.31, heading, ha="center", va="center", weight="bold", fontsize=9)
    ax.text(0.02, -0.31, "Input", va="center", weight="bold", fontsize=9)
    ax.text(1.52, -0.31, "Comparison", va="center", weight="bold", fontsize=9)
    ax.hlines(0.10, 0, 7.87, color=GRID, linewidth=0.8)

    y = 0.62
    for group, rows in groups:
        ax.text(0.02, y, group, ha="left", va="center", weight="bold", fontsize=8.5)
        for label, values in rows:
            ax.text(1.52, y, label, ha="left", va="center", fontsize=8.2)
            for x, estimate in zip(columns, values):
                difference = 100 * estimate
                fill = cmap(norm(difference))
                ax.add_patch(Rectangle((x, y - 0.35), 1.14, 0.70, color=fill, linewidth=0))
                luminance = sum(component * weight for component, weight in zip(fill, (0.213, 0.715, 0.072)))
                ax.text(x + 0.57, y, f"{difference:+.1f}".replace("-", "−"), color="white" if luminance < 0.53 else INK,
                        ha="center", va="center", fontsize=9.2, weight="semibold")
            y += 0.90
        ax.hlines(y - 0.43, 0, 7.87, color=GRID, linewidth=0.70)
        y += 0.12

    color_axis = fig.add_axes([0.54, 0.16, 0.412, 0.034])
    color_key = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
                            orientation="horizontal", ticks=(-50, -25, 0, 25, 50))
    color_key.outline.set_visible(False)
    color_axis.tick_params(length=2.3, pad=2, labelsize=7.5)
    color_axis.set_xlabel("Change in response probability (pp)", labelpad=3)
    fig.text(0.055, 0.129, "Context, distance and group size\ncontrasts are for natural calls.",
             fontsize=7.5, color=MUTED, va="top", linespacing=1.32)
    return fig


def combination_figure(directory):
    probabilities = read_values(directory, "q3_standardized_combos.csv", ("CallType", "combo"), "probability")
    contrasts = read_values(directory, "q3_combo_contrasts.csv", ("contrast", "combo"), "difference")
    for sound in SOUNDS:
        values = [probabilities[sound, combo] for combo in COMBINATIONS]
        if min(values) < 0 or not np.isclose(sum(values), 1, rtol=0, atol=1e-8):
            raise ValueError(f"The probabilities for {sound} must sum to one.")
        if sound != "control":
            for combo in COMBINATIONS:
                difference = probabilities[sound, combo] - probabilities["control", combo]
                if not np.isclose(contrasts[f"{sound}-control", combo], difference, rtol=0, atol=1e-8):
                    raise ValueError(f"Inconsistent probability contrast for {sound} and {combo}.")

    fig = plt.figure(figsize=(7.205, 4.25), facecolor="white")
    stack = fig.add_axes([0.105, 0.30, 0.343, 0.58])
    x = np.arange(len(SOUNDS))
    bottom = np.zeros(len(SOUNDS))
    for combo, (_, color) in COMBINATIONS.items():
        values = np.array([probabilities[sound, combo] for sound in SOUNDS])
        stack.bar(x, values, bottom=bottom, width=0.70, color=color, edgecolor="white", linewidth=0.45)
        if combo == "000":
            for i, probability in enumerate(values):
                stack.text(i, probability / 2, f"{probability:.1%}", ha="center", va="center", fontsize=7.5)
        bottom += values
    stack.set_xlim(-0.53, 3.53)
    stack.set_ylim(0, 1)
    stack.set_yticks((0, 0.25, 0.5, 0.75, 1))
    stack.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    stack.set_xticks(x, [label for label, _ in SOUNDS.values()], fontsize=7.0)
    stack.set_ylabel("Modeled share of playbacks")
    stack.tick_params(length=2.5, pad=3)
    stack.set_axisbelow(True)
    stack.grid(axis="y", color=GRID, linewidth=0.65)
    stack.legend(handles=[Patch(facecolor=color, label=label) for label, color in COMBINATIONS.values()],
                 loc="upper center", bbox_to_anchor=(0.49, -0.149), ncol=4, frameon=False,
                 handlelength=1.15, columnspacing=0.77, handletextpad=0.39, fontsize=7.1)

    bars = fig.add_axes([0.455, 0.14, 0.505, 0.80], projection="3d", computed_zorder=False)
    nonempty = tuple(combo for combo in COMBINATIONS if combo != "000")
    natural = ("tv", "mod", "flat")
    depth = np.array([0, 1.70, 3.40])
    for order, (sound, y) in enumerate(zip(reversed(natural), reversed(depth))):
        color = SOUNDS[sound][1]
        values = [100 * contrasts[f"{sound}-control", combo] for combo in nonempty]
        bars.bar3d(np.arange(len(nonempty)) - 0.24, np.full(len(nonempty), y - 0.27), np.zeros(len(nonempty)),
                   0.48, 0.54, values, color=color, edgecolor="white", linewidth=0.33,
                   alpha=0.88, shade=True, zorder=2 + order)
        if sound in ("tv", "flat"):
            peak = int(np.argmax(values))
            bars.text(peak, y, values[peak] + 1.1, f"+{values[peak]:.1f}",
                      ha="center", va="bottom", fontsize=7.5, color=INK, zorder=10)
    bars.set_xlim(-0.55, len(nonempty) - 0.45)
    bars.set_ylim(-0.52, depth[-1] + 0.52)
    bars.set_zlim(0, 28)
    bars.set_xticks(range(len(nonempty)), [COMBINATIONS[combo][0] for combo in nonempty])
    bars.set_yticks(depth, [SOUNDS[sound][0] for sound in natural])
    bars.set_zticks((0, 5, 10, 15, 20, 25))
    bars.tick_params(axis="x", labelsize=7, pad=-1)
    bars.tick_params(axis="y", labelsize=7, pad=0)
    bars.tick_params(axis="z", labelsize=7, pad=0)
    bars.set_xlabel("Response combination", labelpad=4)
    bars.set_box_aspect((1.45, 1.03, 0.93), zoom=0.97)
    bars.set_proj_type("ortho")
    bars.view_init(elev=28, azim=-59)
    for axis in (bars.xaxis, bars.yaxis, bars.zaxis):
        axis.set_pane_color((0.96, 0.97, 0.98, 0.45))
        axis.line.set_color("#A1ACBA")
    fig.text(0.055, 0.91, "a", weight="bold", fontsize=10)
    fig.text(0.49, 0.91, "b", weight="bold", fontsize=10)
    fig.text(0.979, 0.60, "Difference vs control (pp)", ha="center", va="center", rotation=90,
             rotation_mode="anchor", fontsize=8)
    fig.text(0.105, 0.075, "H, heads-up    V, vocalization    A, approach", fontsize=7.3, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#A1ACBA",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "xtick.color": INK, "ytick.color": INK, "grid.color": GRID, "grid.linewidth": 0.65,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    for name, make_figure in (("q3_factor_effects_en", factor_figure), ("q3_combinations_en", combination_figure)):
        fig = make_figure(args.results_dir)
        for extension in (".png", ".pdf", ".svg"):
            fig.savefig(args.output_dir / (name + extension), dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
