"""Render the Q4 answer from the acoustic and behavior calculations."""
import pandas as pd

from report import table

CALLS = ["flat", "mod", "tv"]


def percent(probability):
    return f"{100*probability:.2f}%"


def metres(value):
    return f"{value:g} 米" if pd.notna(value) else "—"


def count_interval(row):
    return f"{row.expected_union:.2f} [{row.count_lo95:.2f}, {row.count_hi95:.2f}]"


def write_report(output, info):
    def read(stem):
        return pd.read_csv(output / (stem + ".csv"))

    effects = read("effects")
    at100 = effects.query("Context=='standardized' and Npenguins==8 and Distance==100").set_index("CallType")
    u = read("unified_scenarios")
    representative = u.query("context=='standardized' and N==8 and distance==100 and participation=='half_on_average'")
    baseline = representative.query("scenario=='baseline'").set_index("call")
    radius = read("radius").query("context=='standardized' and N==8 and F_shift_SE==0")
    pooled = radius.query("scope=='pooled_distance' and loss==0").pivot(index="call", columns="T", values="radius_m")
    hull = radius.query("scope=='joint_hull' and loss==0 and T==.5").set_index("call")
    nrows = []
    for call in CALLS:
        row = at100.loc[call]
        supported = hull.loc[call]
        domain = (f"{supported.start_m:g}–{supported.limit_m:g} 米" if pd.notna(supported.start_m)
                  else "无三情境共同覆盖")
        nrows.append([call, *[metres(pooled.at[call, t]) for t in (.5, .6, .7)],
                      domain, metres(supported.radius_m), percent(row.EI), count_interval(baseline.loc[call])])
    sections = [
        "# 第四问答案",
        "## 1. 通信有效性指标",
        "用第二问的 GAM 估计声谱图、幅度谱和幅度包络在距离 d 处的保真度，"
        "再用 CRITIC 权重 0.275187、0.263609、0.461204 加权为 F(d)。这些权重表示三个通道在本数据内的信息贡献。",
        "行为指标定义为 EI=P(鸣叫或靠近)=P(鸣叫)+P(靠近)−P(两者同时)。"
        "第三问八类组合中，含鸣叫或靠近的组合记 1，其余记 0。只抬头代表注意或警觉。"
        "同距离、情境、群体规模下以自然声 EI 减去对照声 EI 得到 ΔEI。"
        "综合情境按进食后 36/139、赶路 65/139、搜寻 38/139 加权。",
        "## 2. 典型群体的有效半径和预计人数",
        "在 5–200 米按 1 米步长检查。每个点要求保真度达到阈值 T，且 ΔEI 的 95% 距离同时带下界大于零。"
        "从近端起取连续达标的最后一米。典型群体为 8 只。下表无额外保真度损失，"
        "人数列取 100 米并假设发生群体响应时平均半群参与。方括号为逐项 95% 区间。",
        table(["声型", "T=0.5", "T=0.6", "T=0.7", "三情境共同覆盖",
               "共同覆盖内最远达标点（T=0.5）", "100 米群体响应", "100 米期望人数"], nrows),
        f"100 米处同条件对照声的群体响应概率为 {percent(at100.control.iloc[0])}。"
        "双声型在 44–110 米的共同覆盖区间内全段达标。更远的模型半径依赖部分情境外推。"
        "调制型在搜寻情境下只有 1–4 只的观测，因此 8 只群体没有三情境共同覆盖。",
        "预计人数等于群体规模乘以响应概率，再乘以响应时的平均参与比例。"
        "分别计算恰一只参与、平均半群参与和全群参与三种情景，同一只企鹅只计一次。",
    ]
    participation = u.query("call=='tv' and context=='standardized' and N==8 and distance==100 and scenario=='baseline'")
    labels = {"one_participant": "恰一只参与", "half_on_average": "平均半群参与", "all": "全群参与"}
    sections.append(table(["双声型在 100 米的参与假设", "期望人数"], [
        [labels[r.participation], count_interval(r)] for r in participation.itertuples()
    ]))
    scales = effects.query("CallType=='tv' and Context=='standardized' and Distance==100").sort_values("Npenguins")
    weight = effects.query("CallType=='tv' and Npenguins==8 and Distance==100").set_index("Context")
    sections.append(
        "双声型在 100 米时，群体规模为 3、8、15 只的净行为增幅分别为 "
        + "、".join(f"{100*x:.2f}" for x in scales.delta)
        + " 个百分点。固定 8 只，三情境等权的净增幅为 "
        + f"{100*weight.at['equal_weight','delta']:.2f} 个百分点。"
    )
    scenario_names = {"baseline": "基线", "stricter_evaluation": "仅提高评价阈值",
                      "harder_recognition": "评价阈值和识别门槛同时提高",
                      "signal_loss": "保真度下降", "combined_stress": "联合作用"}
    tv = representative.query("call=='tv' and T in [.5,.7] and loss in [0,.2]")
    tv = tv[tv.scenario.isin(scenario_names)]
    sections.extend([
        "## 3. 阈值、传播损失和识别能力",
        "海况情景将三个通道的综合保真度统一降低 5%–20%。评价阈值 T 控制达标判定。"
        "模拟识别能力下降时，使用以 τ 为中点、斜率为 20 的 Logistic 识别曲线。"
        "同距离下保持控制声背景响应，并按识别概率的比例衰减自然声净增幅。"
        "下表是双声型、8 只、100 米且平均半群参与的情景。",
        table(["情景", "T", "τ", "保真度损失", "群体响应概率", "期望人数", "模型半径"], [
            [scenario_names[r.scenario], f"{r.T:g}", f"{r.tau:g}", f"{r.loss:.0%}", percent(r.EI),
             count_interval(r), metres(r.pooled_distance_radius_m)] for r in tv.itertuples()
        ]),
        f"零损失基线的行为区间复用第三问 {info['shared_resamples']:,} 组系数。"
        f"留轨道验证覆盖 {info['held_out_tracks']} 条自然声录音，联合事件 Brier 分数为 {info['EI_brier']:.4f}。"
        "海况、识别和参与比例是情景参数。现场噪声分贝和真实参与比例需要另行测量。",
        "## 4. 实验改进与保护建议",
        "增加独立控制录音，随机化自然声和对照声的播放顺序，尽量在相近距离完成实验对，"
        "逐次测量接收距离、声级和背景声。优先补测搜寻时的中大型群体及 110 米以外的响应。"
        "用同步视频和录音标识参加鸣叫、靠近和两者重叠的个体，估计实际参与比例。",
        "在已确认的觅食热点，可试行船只绕避聚集群体并减少反复近距离接近，"
        "同步记录船流、声谱和企鹅响应，与同期对照海域比较。"
        "半径适合用来布设监测距离。制定航行管理范围还需要当地船噪、风浪、航道和群体活动数据。",
        "[完整半径](radius.csv) · [传播与行为曲线](effects.csv) · [环境与人数情景](unified_scenarios.csv) · "
        "[第三问来源和对齐核验](q3_model_source.json)",
    ])
    (output / "第四问答案.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
