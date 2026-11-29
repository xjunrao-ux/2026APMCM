"""Render the integrated Q3 answer from the verified model outputs."""
import numpy as np
import pandas as pd

from report import table

BEHAVIORS = {"Any": "任一响应", "HeadsUp": "抬头", "Vocal": "鸣叫", "Approach": "靠近"}
SOUNDS = ["control", "flat", "mod", "tv"]


def band(values):
    value, low, high = values
    return "—" if pd.isna(value) else f"{value:.2f} [{low:.2f}, {high:.2f}]"


def interval(row, key, scale=1):
    return band([row[key] * scale, row[key + "_lo"] * scale, row[key + "_hi"] * scale])


def effect_rows(frame, groups):
    rows = []
    for key, block in frame.groupby(groups, sort=False):
        labels = list(key) if isinstance(key, tuple) else [key]
        by = block.set_index("behavior")
        rows.append([*labels, *[band(100 * by.loc[h, ["difference", "sim_lo", "sim_hi"]]) for h in BEHAVIORS]])
    return rows


def write_report(output, result):
    def read(name, **kwargs):
        return pd.read_csv(output / (name + ".csv"), **kwargs)

    exp = result["experiment"]
    oof = read("grouped_oof")
    n = exp["pairs"]
    natural = exp["response_natural"] / n
    control = exp["response_control"] / n
    adjusted = result["estimates"]["response_contrasts"][3, 0]
    selected = result["occurrence_selection"]
    sections = [
        "# 第三问答案",
        "## 1. 自然声与对照声的总体响应",
        f"自然声响应 {exp['response_natural']}/{n}（{natural:.2%}），"
        f"对照声响应 {exp['response_control']}/{n}（{control:.2%}）。"
        f"实测相差 {100*(natural-control):.2f} 个百分点。仅自然声响应 {exp['only_natural']} 对，"
        f"仅对照声响应 {exp['only_control']} 对，精确 McNemar 检验 p={exp['mcnemar_p']:.3g}。",
        f"用同一批实验的情境、距离和群体规模做调整后，三类自然声等权相对对照声的概率差为 "
        f"{band(100*adjusted)} 个百分点，方括号为 95% 同时区间。",
        "## 2. 情境、声型、距离和群体规模",
        "第一阶段用二元 Logistic 估计任一响应，第二阶段用多项 Logistic 估计发生响应后的组合。"
        "两阶段保留声型与情境交互。发生阶段的距离和群体规模用对数尺度，组合阶段用中心化线性尺度，"
        "各系数按定稿设置收缩。概率差的单位为百分点。",
        table(["声型比较", *BEHAVIORS.values()], effect_rows(read("q3_response_contrasts"), ["contrast"])),
        "情境比较使用共同覆盖范围内的 126 次回放。“两者差距的变化”指自然声与对照声的差距如何随条件改变。",
    ]
    factors = read("q3_factor_effects")
    factors["comparison"] = factors.comparison.replace({
        "searching-commuting": "搜寻－赶路", "after-commuting": "进食后－赶路",
        "100m-50m": "100 米－50 米", "8penguins-4penguins": "8 只－4 只",
    })
    factors["group"] = factors.group.replace({
        "control": "对照声", "natural_equal": "自然声等权", "difference_of_differences": "两者差距的变化",
    })
    sections.append(table(["条件对比", "声组", *BEHAVIORS.values()], effect_rows(factors, ["comparison", "group"])))
    sections.append(table(["情境下自然声－对照", *BEHAVIORS.values()],
                          effect_rows(read("q3_context_contrasts"), ["Context"])))
    combos = read("q3_standardized_combos", dtype={"combo": str}).pivot(
        index="combo", columns="CallType", values="probability"
    )
    differences = read("q3_combo_contrasts", dtype={"combo": str}).query(
        "contrast=='natural_equal-control'"
    ).set_index("combo")
    names = ["000", "A", "V", "VA", "H", "HA", "HV", "HVA"]
    counts = np.array(exp["combination_counts"])
    sections.extend([
        "## 3. 单次回放的八种行为组合",
        f"八类由抬头 H、鸣叫 V 和靠近 A 编码。无响应概率为 1−p，其他组合的无条件概率为 p×q。"
        f"实测组合分布的总变差距离为 {exp['combination_tv']:.3f}，配对置换 p={exp['combination_permutation_p']:.5f}。",
        table(["组合", "实测自然／对照", *[c+" %" for c in SOUNDS], "自然声－对照（百分点）"], [
            [name, f"{counts[1:, i].sum()}/{counts[0, i]}",
             *[f"{100*combos.at[name, c]:.2f}" for c in SOUNDS],
             band(100 * differences.loc[name, ["difference", "sim_lo", "sim_hi"]])]
            for i, name in enumerate(names)
        ]),
        "## 4. 首次响应时间与强度",
        "代表表固定为 8 只，按进食后 36、赶路 65、搜寻 38 对实验的比例加权。"
        "给定 60 秒内出现的行为组合，主模型假定组合内各起点条件独立，再取最早的起点。"
        "各单项使用队友定稿的条件时间模型。若实测无响应，表中主时间留空，条件预测见 CSV。",
    ])
    latency = read("q3_latency_predictions")
    rows = []
    for (call, distance), group in latency.groupby(["CallType", "Distance"], sort=False):
        by = group.set_index("behavior")
        cells = []
        for endpoint in BEHAVIORS:
            row = by.loc[endpoint]
            timing = "—" if pd.isna(row.median_main_s) else f"{row.median_main_s:.2f}"
            cells.append(f"{100*row.p_event_60:.2f}%／{timing}")
        any_row = by.loc["Any"]
        exact = f"{int(any_row.events_exact)}/{int(any_row.n_exact)}" if any_row.n_exact else "无匹配"
        at_distance = (f"{int(any_row.events_at_distance_any_size)}/{int(any_row.n_at_distance_any_size)}"
                       if any_row.n_at_distance_any_size else "无匹配")
        rows.append([call, distance, *cells, exact, at_distance])
    example = latency.query("CallType=='mod' and Distance==100 and behavior=='Any'").iloc[0]
    sections.extend([
        "每格为 60 秒内发生概率／有响应时的中位秒数。最右两列为任一响应的实测次数。",
        table(["声型", "距离（米）", *BEHAVIORS.values(), "恰好 8 只", "同距全部规模"], rows),
        f"mod 在 100 米的实测为 0/5，其中 8 只时为 0/1。代表条件的窗内发生率为 "
        f"{interval(example, 'p_event_60', 100)}%，有响应时模型中位为 {interval(example, 'median_if_event_s')} 秒。"
        f"如果改用同一组合内共用时间分位数，中位为 {example.median_shared_percentile_s:.2f} 秒。",
        "[分终点实测覆盖、逐项区间和等待时间](q3_latency_predictions.csv) · [四条累计曲线](q3_latency_curves.csv)",
    ])
    intensity = read("q3_standardized_intensity").query("Distance==100")
    sections.extend([
        "在 100 米、8 只、播放前鸣叫数为 0 时，下表给出每次回放的期望强度及逐项区间。"
        "三项强度可在 50、100、150 米的完整表中核对。[强度表](q3_standardized_intensity.csv)",
        table(["声型", "抬头秒数", "播后鸣叫次数", "靠近秒数"], [
            [call, *[interval(r, "expected_all") for _, r in g.iterrows()]]
            for call, g in intensity.groupby("CallType", sort=False)
        ]),
        "## 核验",
        f"共 {oof.fold.nunique()} 折留自然声轨道验证，{len(oof)} 次回放各获得一次折外预测。"
        f"内层只用训练轨道选择结构与收缩强度，任一响应的外层 Brier 分数为 "
        f"{((oof.observed_response-oof.overall_probability)**2).mean():.4f}。"
        f"定稿两个选中模型的候选验证损失分别为 {selected[0]['gate_nll']:.4f}、"
        f"{selected[1]['mix_nll_given_event']:.4f}。区间使用 {result['repeats']:,} 次整轨道重抽样。",
        "累计概率检查覆盖分情境、综合情境及全部重抽样。检查包括曲线单调、每项曲线在 60 秒达到其发生率、"
        "任一响应累计概率不低于最大的单项，且不高于单项概率之和。",
        "Code1 的原脚本用于 R 数据准备与基准拟合。"
        "[补充三参数](q3_supplementary3_parameters.csv) · [108 项 Code1 预测](q3_code1_comparison.csv) · "
        "[9 项补充四声学对照](q3_supplementary4.csv)",
    ])
    (output / "第三问答案.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
