"""Plot the Q3 delivery model's representative latency predictions."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "Capmcm26312497fj(1)/problem3/team_results/q3_latency_predictions.csv"
FONT = ROOT / (
    "T3_1.0.0/C题第三问_综合汇总/_q3_analysis/vivid_q3/_utils/NotoSansSC-Regular.ttf"
)
DISTANCES = (50, 100, 150)
SOUNDS = {
    "control": ("对照声", "#8993A1"),
    "flat": ("平直声", "#3385AA"),
    "mod": ("调频声", "#C46941"),
    "tv": ("双声型", "#329283"),
}
INK = "#222C38"
MUTED = "#536171"
GRID = "#E1E7EC"


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    selected = {
        (row["CallType"], int(row["Distance"]), row["behavior"]): row
        for row in rows
        if row["Context"] == "standardized" and row["Npenguins"] == "8"
    }
    expected = {
        (sound, distance, behavior)
        for sound in SOUNDS
        for distance in DISTANCES
        for behavior in ("Any", "HeadsUp", "Vocal", "Approach")
    }
    if selected.keys() != expected or len(rows) != len(expected):
        raise ValueError("Expected one standardized estimate per sound, distance, and behavior.")
    return selected


def point_interval(row, metric):
    point = float(row[metric])
    lower = float(row[f"{metric}_lo"])
    upper = float(row[f"{metric}_hi"])
    if not 0 <= lower <= point <= upper:
        raise ValueError(f"Invalid interval for {metric}: {lower}, {point}, {upper}")
    return point, lower, upper


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.tick_params(length=2.5, pad=3, color=MUTED)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#9DAAB5")


def draw_interval_bar(ax, x, row, metric, color, width):
    point, lower, upper = point_interval(row, metric)
    zero_observed = (int(row["n_at_distance_any_size"]) > 0
                     and int(row["events_at_distance_any_size"]) == 0)
    ax.bar(x, point, width=width, color="white" if zero_observed else color,
           edgecolor=color, linewidth=0.65, hatch="///" if zero_observed else None,
           yerr=[[point - lower], [upper - point]],
           error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2.2, "capthick": 0.8},
           zorder=2)
    return point, upper


def draw_distance(ax, predictions, metric):
    style_axis(ax)
    offsets = (-0.30, -0.10, 0.10, 0.30)
    for group, distance in enumerate(DISTANCES):
        for (sound, (_, color)), offset in zip(SOUNDS.items(), offsets):
            row = predictions[sound, distance, "Any"]
            draw_interval_bar(ax, group + offset, row, metric, color, width=0.17)
    ax.set_xlim(-0.5, len(DISTANCES) - 0.5)
    ax.set_xticks(range(len(DISTANCES)), DISTANCES)


def draw_behaviors(ax, predictions):
    style_axis(ax)
    for behavior in ("HeadsUp", "Approach"):
        pooled = {
            point_interval(predictions[sound, distance, behavior], "median_if_event_s")
            for sound in ("flat", "mod", "tv")
            for distance in DISTANCES
        }
        if len(pooled) != 1:
            raise ValueError(f"Expected a shared timing estimate for {behavior}.")

    rows = [
        ("抬头", "tv", "HeadsUp"),
        ("鸣叫\n平直声", "flat", "Vocal"),
        ("鸣叫\n调频声", "mod", "Vocal"),
        ("鸣叫\n双声型", "tv", "Vocal"),
        ("靠近", "tv", "Approach"),
    ]
    for x, (_, sound, behavior) in enumerate(rows):
        color = SOUNDS[sound][1] if behavior == "Vocal" else "#56677C"
        row = predictions[sound, 100, behavior]
        point, upper = draw_interval_bar(ax, x, row, "median_if_event_s", color, width=0.64)
        ax.text(x, upper + 0.23, f"{point:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xlim(-0.60, len(rows) - 0.40)
    ax.set_ylim(0, 12)
    ax.set_xticks(range(len(rows)), [label for label, _, _ in rows])
    ax.set_yticks(range(0, 13, 2))
    ax.set_xlabel("响应行为", labelpad=5)
    ax.set_ylabel("中位潜伏期（秒）", labelpad=5)


def export(predictions, output):
    font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans SC", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.labelcolor": MUTED,
        "ytick.labelcolor": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "hatch.linewidth": 0.60,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.205, 5.236), facecolor="white")
    layout = fig.add_gridspec(2, 2, left=0.106, right=0.975, top=0.745, bottom=0.267,
                              height_ratios=(1.22, 1), width_ratios=(1.10, 1),
                              hspace=0.44, wspace=0.40)
    ax_probability = fig.add_subplot(layout[0, 0])
    ax_latency = fig.add_subplot(layout[1, 0], sharex=ax_probability)
    ax_behaviors = fig.add_subplot(layout[:, 1])

    fig.text(0.065, 0.957, "非洲企鹅的回放响应与潜伏期", fontsize=15, weight="bold", va="top")
    fig.text(0.066, 0.890, "固定群体大小为 8 只 · 按样本情境比例标准化 · 60 秒观察窗",
             fontsize=8.5, color=MUTED, va="top")
    handles = [Patch(facecolor=color, edgecolor=color, label=label)
               for label, color in SOUNDS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.061, 0.840),
               ncol=4, handlelength=1.65, columnspacing=1.45, fontsize=8)

    draw_distance(ax_probability, predictions, "p_event_60")
    ax_probability.set_title("a   60 秒内出现任一响应", loc="left", weight="bold", fontsize=9.4, pad=6)
    ax_probability.set_ylabel("响应概率")
    ax_probability.set_ylim(0, 1)
    ax_probability.set_yticks((0, 0.25, 0.50, 0.75, 1))
    ax_probability.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax_probability.tick_params(axis="x", labelbottom=False)

    draw_distance(ax_latency, predictions, "median_if_event_s")
    ax_latency.set_title("b   有响应时的首次响应时间", loc="left", weight="bold", fontsize=9.4, pad=6)
    ax_latency.set_ylabel("中位时间（秒）")
    ax_latency.set_xlabel("回放距离（米）", labelpad=5)
    ax_latency.set_ylim(0, 3.6)
    ax_latency.set_yticks((0, 1, 2, 3))

    draw_behaviors(ax_behaviors, predictions)
    ax_behaviors.set_title("c   各行为的首次发生时间（100 米）", loc="left",
                           weight="bold", fontsize=9.4, pad=6)

    fig.add_artist(Line2D([0.066, 0.974], [0.151, 0.151], transform=fig.transFigure,
                          linewidth=0.65, color=GRID))
    fig.text(0.066, 0.120, "柱高为模型预测，误差线为 95% 逐项区间。潜伏期以相应行为在 60 秒内发生为条件。",
             fontsize=7.2, color=MUTED)
    fig.text(0.066, 0.082, "斜线柱标出调频声 100 米实测 0/5 次响应（含 8 只组 0/1）。150 米处没有恰好 8 只的回放。",
             fontsize=7.2, color=MUTED)
    fig.text(0.066, 0.044, "抬头和靠近使用合并的时间分布，分别基于 68 次和 23 次事件。模型使用 139 对回放。",
             fontsize=7.2, color=MUTED)

    fig.savefig(output.with_suffix(".png"), dpi=600)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "q3_latency_conclusion")
    args = parser.parse_args()
    export(read_predictions(args.source), args.output)


if __name__ == "__main__":
    main()
