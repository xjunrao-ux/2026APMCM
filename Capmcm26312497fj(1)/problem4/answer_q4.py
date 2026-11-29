"""Render the Q4 answer from the acoustic and behavior calculations."""
import pandas as pd

from report import table

CALLS = ["flat", "mod", "tv"]


def percent(probability):
    return f"{100*probability:.2f}%"


def metres(value):
    return f"{value:g} m" if pd.notna(value) else "—"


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
        domain = (f"{supported.start_m:g}–{supported.limit_m:g} m" if pd.notna(supported.start_m)
                  else "No overlap across all three contexts")
        nrows.append([call, *[metres(pooled.at[call, t]) for t in (.5, .6, .7)],
                      domain, metres(supported.radius_m), percent(row.EI), count_interval(baseline.loc[call])])
    sections = [
        "# Question 4 Results",
        "## 1. Communication effectiveness",
        "The Question 2 GAM estimates fidelity at distance d for the spectrogram, amplitude spectrum, and amplitude envelope. "
        "CRITIC combines them into F(d) with weights 0.275187, 0.263609, and 0.461204, reflecting their information contributions in these data.",
        "Define the behavioral index EI as P(vocalization or approach), equal to the sum of the two marginal probabilities minus their overlap. "
        "Sum the probabilities of all Question 3 combinations that include either behavior. Heads-up alone represents attention or alertness. "
        "At the same distance, context, and group size, ΔEI is the natural-call EI minus the control EI. "
        "Context weights are 36/139 for after feeding, 65/139 for commuting, and 38/139 for searching.",
        "## 2. Effective radius and expected number of participants",
        "Evaluate distances from 5 to 200 m in 1 m increments. A distance qualifies when fidelity meets T and the lower 95% simultaneous distance band for ΔEI is positive. "
        "The radius is the last qualifying metre in the continuous range from the near end. The representative group has eight penguins. "
        "The table applies no additional fidelity loss. Counts at 100 m assume that half the group participates on average when a group responds. Brackets give pointwise 95% intervals.",
        table(["Call type", "T=0.5", "T=0.6", "T=0.7", "Overlap across all contexts",
               "Farthest qualifying point in overlap (T=0.5)", "Group response at 100 m", "Expected count at 100 m"], nrows),
        f"The matching control group response probability at 100 m is {percent(at100.control.iloc[0])}. "
        "Two-voice calls meet both criteria throughout the 44–110 m common range. The longer model radius extrapolates for some contexts. "
        "Searching playbacks of modulated calls included only groups of one to four, leaving no overlap across all contexts at eight penguins.",
        "The expected count equals group size times the response probability times the average fraction participating given a response. "
        "The scenarios assume one participant, half the group on average, or the entire group. Each penguin is counted once.",
    ]
    participation = u.query("call=='tv' and context=='standardized' and N==8 and distance==100 and scenario=='baseline'")
    labels = {"one_participant": "One participant", "half_on_average": "Half on average", "all": "Entire group"}
    sections.append(table(["Participation for two-voice calls at 100 m", "Expected count"], [
        [labels[r.participation], count_interval(r)] for r in participation.itertuples()
    ]))
    scales = effects.query("CallType=='tv' and Context=='standardized' and Distance==100").sort_values("Npenguins")
    weight = effects.query("CallType=='tv' and Npenguins==8 and Distance==100").set_index("Context")
    sections.append(
        "For two-voice calls at 100 m, the net behavioral gains for groups of 3, 8, and 15 are "
        + ", ".join(f"{100*x:.2f}" for x in scales.delta)
        + " percentage points, respectively. At eight penguins, the equal-context net gain is "
        + f"{100*weight.at['equal_weight','delta']:.2f} percentage points."
    )
    scenario_names = {"baseline": "Baseline", "stricter_evaluation": "Higher evaluation threshold only",
                      "harder_recognition": "Higher evaluation and recognition thresholds",
                      "signal_loss": "Fidelity loss", "combined_stress": "Combined stress"}
    tv = representative.query("call=='tv' and T in [.5,.7] and loss in [0,.2]")
    tv = tv[tv.scenario.isin(scenario_names)]
    sections.extend([
        "## 3. Thresholds, propagation loss, and recognition",
        "Sea-state scenarios decrease composite fidelity by 5%–20%. The evaluation threshold T sets the qualifying fidelity. "
        "To simulate reduced recognition, use a logistic recognition curve with midpoint τ and slope 20. "
        "Keep the matched control response and scale the natural-call gain by the ratio of recognition probabilities. "
        "The table illustrates two-voice calls for eight penguins at 100 m, with half participating on average.",
        table(["Scenario", "T", "τ", "Fidelity loss", "Group response probability", "Expected count", "Model radius"], [
            [scenario_names[r.scenario], f"{r.T:g}", f"{r.tau:g}", f"{r.loss:.0%}", percent(r.EI),
             count_interval(r), metres(r.pooled_distance_radius_m)] for r in tv.itertuples()
        ]),
        f"The no-loss behavioral intervals reuse {info['shared_resamples']:,} Question 3 coefficient resamples. "
        f"Validation held out {info['held_out_tracks']} natural tracks and gave a Brier score of {info['EI_brier']:.4f} for vocalization or approach. "
        "Sea state, recognition, and participation are scenario parameters. Field noise levels and actual participation require measurements.",
        "## 4. Experimental improvements and conservation",
        "Add independent control recordings, randomize playback order, match distances within pairs, and measure receiver distance, sound level, and background noise for each trial. "
        "Prioritize medium and large searching groups and distances beyond 110 m. "
        "Synchronize video and audio to identify vocalizing and approaching penguins, including their overlap, and estimate actual participation.",
        "At confirmed foraging hotspots, consider piloting vessel routes that avoid aggregations and limit repeated close approaches. "
        "Record traffic, acoustic spectra, and penguin behavior for comparison with concurrent control areas. "
        "The radius can guide monitoring distances. Navigation management also requires local vessel noise, sea-state, route, and group activity data.",
        "[Full radii](radius.csv) · [Acoustic and behavioral curves](effects.csv) · [Environmental and participation scenarios](unified_scenarios.csv) · "
        "[Question 3 model source and alignment checks](q3_model_source.json)",
    ])
    (output / "q4_answer.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
