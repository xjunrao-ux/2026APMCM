"""Draw three paired prediction matrices for Npenguins at its median."""

import argparse
import json

from figure_data import ANALYSIS
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from _utils.palette_maps import contrast_text
from _utils.plot_utils import save_fig, setup_style
from plot_latency_scenario_matrix import INK, MUTED, PROBABILITY, LATENCY


SOUNDS = ("control","flat","mod","tv")
LABELS = ("对照声","flat","mod","tv")
DISTANCES = (50,100,150)
ENDPOINTS = (("HeadsUp","抬头"),("Vocal","鸣叫"),("Approach","靠近"))
EDGE = "#136651"


def read_estimates(model):
    lookup = {(r["sound"],r["distance"]):r["response"] for r in model["scenarios"]}
    assert len(lookup) == 12
    values = np.full((3,2,4,3,3),np.nan)
    raw_zero = np.zeros((4,3),dtype=bool)
    for i, sound in enumerate(SOUNDS):
        for j, distance in enumerate(DISTANCES):
            cell=lookup[sound,distance]
            any_result=cell["Any"]
            raw_zero[i,j] = any_result["distance_sample"]>0 and any_result["distance_events"]==0
            for b,(key,_) in enumerate(ENDPOINTS):
                values[b,0,i,j] = cell[key]["p"]
                if cell[key]["median"] is not None:
                    values[b,1,i,j] = cell[key]["median"]
    assert np.count_nonzero(raw_zero)==1 and raw_zero[2,1]
    assert np.all(values[:,0,2,1,0] > 0) and np.all(np.isfinite(values[:,1,2,1,0]))
    return values,raw_zero


def draw_matrix(ax, estimates, raw_zero, stops, scale, percent, labels):
    cmap = LinearSegmentedColormap.from_list("prediction",stops)
    sns.heatmap(estimates[:,:,0],cmap=cmap,vmin=scale[0],vmax=scale[1],
                xticklabels=("50 m","100 m","150 m*"),yticklabels=labels,
                linewidths=1.25,linecolor="white",ax=ax,cbar=False)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, labelsize=8.8, pad=5, colors=MUTED)
    ax.set_yticklabels(ax.get_yticklabels(),rotation=0)
    ax.set_xticklabels(ax.get_xticklabels(),rotation=0)
    surface=ax.collections[0]
    for row,col in np.ndindex(estimates.shape[:2]):
        center,lo,hi=estimates[row,col]
        if np.isnan(center):
            ax.add_patch(Rectangle((col+.013,row+.025),.974,.95,facecolor="#F4F4F1",edgecolor="none"))
            ax.text(col+.5,row+.5,"—",ha="center",va="center",fontsize=13,color=MUTED)
        else:
            color=contrast_text(surface.cmap(surface.norm(center)))
            point=f"{center:.1%}" if percent else f"{center:.2f}"
            interval=f"{100*lo:.1f}–{100*hi:.1f}%" if percent else f"{lo:.2f}–{hi:.2f}"
            ax.text(col+.5,row+.355,point,ha="center",va="center",fontsize=13.5,weight="bold",color=color)
            ax.text(col+.5,row+.72,interval,ha="center",va="center",fontsize=7.35,color=color)
        if raw_zero[row,col]:
            ax.add_patch(Rectangle((col+.032,row+.065),.936,.87,facecolor="none",edgecolor=EDGE,
                                   linewidth=1.0,linestyle=(0,(3.4,2.1)),zorder=5))
    return surface


def main(english=False):
    setup_style()
    model=json.loads((ANALYSIS/"q3_merged_results.json").read_text(encoding="utf-8"))
    values,raw_zero=read_estimates(model)
    fig,axes=plt.subplots(3,2,figsize=(10.8,9.45),facecolor="white")
    fig.subplots_adjust(left=.157,right=.969,bottom=.176,top=.819,wspace=.135,hspace=.31)
    group_size = model["group_size"]
    title = f"Response predictions for {group_size:g} penguins" if english else f"固定为 {group_size:g} 只时的响应概率与潜伏期"
    fig.text(.048,.962,title,
             fontsize=20,weight="bold",va="top",color=INK)
    fig.text(.049,.908,"Context-weighted estimates and pointwise 95% intervals" if english else "按实验情境比例加权，显示模型预测及逐项 95% 区间",
             fontsize=9.7,va="top",color=MUTED)
    titles = ("Response probability by 60 s","Conditional median latency (s)") if english else ("60 秒内出现该行为的概率","有该行为时的中位潜伏期（秒）")
    behaviors = ("Head\nraise", "Vocal\nresponse", "Approach") if english else tuple(name for _,name in ENDPOINTS)
    labels = ("Control", "flat", "mod", "tv") if english else LABELS
    stops=(PROBABILITY,LATENCY)
    scales=((0,.64),(1.5,8.5))
    for j,title in enumerate(titles):
        x=axes[0,j].get_position()
        fig.text(x.x0,.875,title,fontsize=11.8,weight="bold",color=INK,va="top")
    for i,behavior in enumerate(behaviors):
        box=axes[i,0].get_position()
        fig.text(.025 if english else .045,(box.y0+box.y1)/2,behavior,va="center",ha="left",
                 fontsize=10.4 if english else 12,weight="bold",color=INK)
        for j in range(2):
            surface=draw_matrix(axes[i,j],values[i,j],raw_zero,stops[j],scales[j],j==0,labels if j==0 else False)
            if i==2:
                box=axes[i,j].get_position()
                cax=fig.add_axes([box.x0+.065,.135,box.width-.13,.011])
                cb=fig.colorbar(surface,cax=cax,orientation="horizontal")
                cb.set_ticks(scales[j],labels=[f"{v:.0%}" if j==0 else f"{v:g}" for v in scales[j]])
                cb.outline.set_visible(False)
                cb.ax.tick_params(length=0,labelsize=7.5,pad=3,colors=MUTED)
    fig.add_artist(Rectangle((.049,.084),.019,.015,transform=fig.transFigure,facecolor="none",
                             edgecolor=EDGE,linewidth=.9,linestyle=(0,(3.4,2.1))))
    note = ("Dashed cells: mod at 100 m yielded 0/5 observed responses (0/1 with eight penguins)."
            if english else "虚框标记 mod 在 100 m 实测 0/5（恰好 8 只为 0/1），格内为模型预测。")
    fig.text(.076,.092,note,
             fontsize=8.6,va="center",color=MUTED)
    note = ("* No playbacks with eight penguins at 150 m.  --  Control approach latency lacks observed events."
            if english else "* 150 m 无恰好 8 只的回放。— 对照声全样本未见靠近，条件时间无观测支持。")
    fig.text(.049,.053,note,
             fontsize=8.4,va="center",color=MUTED)
    path = "figures/q3_english/05_latency_scenarios" if english else "figures/q3_merged_latency_median"
    save_fig(fig,str(ANALYSIS.parent/path),formats=("pdf",) if english else ("pdf","png","svg"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english", action="store_true", help="Export English PDF for the manuscript.")
    main(parser.parse_args().english)
