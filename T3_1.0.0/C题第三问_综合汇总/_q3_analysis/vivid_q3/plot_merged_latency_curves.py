"""Compare observed-profile standardized latency curves from the merged model."""

import argparse
import json

from figure_data import ANALYSIS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from _fit_q3_work import CALLS, CTX, D, N, W, design
from q3_latency_model import conditional_cdf, time_parameters
from q3_merged import features, marginals, mix_predict
from _utils.plot_utils import save_fig, setup_style
from plot_latency_scenario_matrix import INK, MUTED


BEHAVIORS = ("首次抬头", "首次鸣叫", "首次靠近")
COLORS = ("#A96230", "#286C58")
STYLES = ("--", "-")
TIMES = np.linspace(0.0, W, 2401)


def standardized_curves(model):
    coefs = tuple(map(np.asarray, model["occurrence_coefficients"]))
    structures = [s["structure"] for s in model["occurrence_selection"]]
    declared = np.asarray(model["estimates"]["standardized_response"])[..., 0][:, 1:]
    curves = np.full((len(CALLS), len(BEHAVIORS), TIMES.size), np.nan)
    for i, _sound in enumerate(CALLS):
        x = [features(i, CTX, D, N, name) for name in structures]
        p = marginals(mix_predict(x, coefs))[:, 1:]
        np.testing.assert_allclose(p.mean(axis=0), declared[i])
        z = design(i, CTX, D, N)
        for j, (terms, fit) in enumerate(model["timing_coefficients"][:len(BEHAVIORS)]):
            if i == 0 and j == 2:
                continue
            mu, sigma = time_parameters(z[:, terms], np.asarray(fit))
            cdf = conditional_cdf(TIMES, mu[:, None], sigma)
            curve = np.mean(p[:, j, None] * cdf, axis=0)
            np.testing.assert_allclose(curve[-1], declared[i, j])
            assert np.all(np.diff(curve) >= -1e-12)
            curves[i, j] = curve
    cumulative = np.stack([curves[0], curves[1:].mean(axis=0)])
    probability = np.stack([declared[0], declared[1:].mean(axis=0)])
    conditional = cumulative / probability[..., None]
    return cumulative, conditional, probability


def curve_panel(ax, curves, ymax, conditional):
    ax.fill_between(TIMES, curves[1], color=COLORS[1], alpha=.075, linewidth=0, zorder=1)
    for i in (1, 0):
        if np.isfinite(curves[i]).all():
            ax.plot(TIMES, curves[i], color=COLORS[i], linestyle=STYLES[i],
                    linewidth=2.25 if i else 1.5, zorder=3 if i else 4)
    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ticks = (0, 1, 2, 5, 10, 20, 60)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(0, W)
    ax.set_ylim(0, ymax)
    ax.set_yticks((0, .5, 1) if conditional else (0, .2, .4, .6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(True, color="#DFE7E1", linewidth=.55, alpha=.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)


def median_label(ax, curves, behavior, english=False):
    ax.axhline(.5, color="#9CAAA0", linestyle=":", linewidth=.9, zorder=2)
    medians = [np.interp(.5, series, TIMES) if np.isfinite(series).all() else None for series in curves]
    if behavior == 0:
        label = f"两组共用 {medians[1]:.2f} 秒"
    elif behavior == 1:
        label = f"自然声 {medians[1]:.2f} 秒\n对照声 {medians[0]:.2f} 秒"
    else:
        label = f"自然声 {medians[1]:.2f} 秒\n对照声无靠近事件"
    if english:
        if behavior == 0:
            label = f"Shared median {medians[1]:.2f} s"
        elif behavior == 1:
            label = f"Natural {medians[1]:.2f} s\nControl {medians[0]:.2f} s"
        else:
            label = f"Natural {medians[1]:.2f} s\nNo control events"
    for i, median in enumerate(medians):
        if median is not None:
            ax.scatter(median, .5, color=COLORS[i], s=31 if i else 18,
                       edgecolor="white", linewidth=.65, zorder=5 if i else 6)
    ax.annotate(label, xy=(medians[1], .5), xytext=(.97, .11), textcoords="axes fraction",
                ha="right", va="bottom", fontsize=8.1, color=INK,
                arrowprops={"arrowstyle": "-", "color":COLORS[1], "lw":.85}, zorder=7,
                bbox={"facecolor":"white","alpha":.84,"edgecolor":"none","pad":2})
    return medians


def main(english=False):
    setup_style()
    model = json.loads((ANALYSIS / "q3_merged_results.json").read_text(encoding="utf-8"))
    cumulative, conditional, probability = standardized_curves(model)
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.25), facecolor="white")
    fig.subplots_adjust(left=.105, right=.965, top=.75, bottom=.177, wspace=.32, hspace=.32)
    fig.text(.075,.954,"Cumulative responses and latency" if english else "三种行为的累积响应概率与等待时间",
             fontsize=19,weight="bold",va="top",color=INK)
    fig.text(.077,.878,"Standardized over 278 playback profiles" if english else "各声型代入同一批 278 次回放的情境、距离和企鹅数量",
             fontsize=9.2,va="top",color=MUTED)
    names = ("Control", "Natural calls (equal weights)") if english else ("对照声", "自然声（三类等权）")
    handles = [Line2D([0], [0], color=COLORS[i], lw=2, linestyle=STYLES[i], label=names[i])
               for i in (1, 0)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.975,.874),
               ncol=2, frameon=False, fontsize=8.4)
    behaviors = ("Head raise", "Vocal response", "Approach") if english else BEHAVIORS
    for j, name in enumerate(behaviors):
        ax, below = axes[:, j]
        ax.set_title(name, fontsize=12, loc="left", fontweight="bold", color=INK, pad=9)
        curve_panel(ax, cumulative[:, j], .635, False)
        curve_panel(below, conditional[:, j], 1.075, True)
        if j == 2:
            ax.scatter(W, probability[0,j], s=27, facecolor="white", edgecolor=COLORS[0],
                       zorder=5, clip_on=False)
        for i in (1,0):
            ax.annotate(f"{probability[i,j]:.1%}", xy=(W,probability[i,j]),
                        xytext=(-4,6), textcoords="offset points", ha="right", va="bottom",
                        color=COLORS[i], fontsize=8.3, weight="bold")
        medians = median_label(below,conditional[:,j],j,english)
        below.set_xlabel("Time from playback onset (s)" if english else "回放开始后的时间（秒）", fontsize=8.8)
        print(name, "p60",probability[:,j], "conditional medians",medians,
              "p5",cumulative[:,j,int(round(5/W*(TIMES.size-1)))])
    axes[0,0].set_ylabel("Cumulative probability" if english else "全部回放中的累计比例",fontsize=8.9)
    axes[1,0].set_ylabel("Conditional cumulative probability" if english else "有该行为回放中的累计比例",fontsize=8.9)
    note = ("Time axis expands early events. Open marker shows a predicted 60 s probability."
            if english else "横轴放大早期，刻度为原始秒数。曲线为模型点估计，空心点为仅可估计的窗末发生概率。")
    fig.text(.076,.073,note,
             fontsize=8.2,color=MUTED,va="center")
    path = "figures/q3_english/04_latency_curves" if english else "figures/q3_merged_latency_model"
    save_fig(fig,str(ANALYSIS.parent/path),formats=("pdf",) if english else ("pdf","png","svg"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english", action="store_true", help="Export English PDF for the manuscript.")
    main(parser.parse_args().english)
