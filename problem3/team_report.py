"""Render the integrated Q3 answer from the verified model outputs."""
import numpy as np
import pandas as pd

from report import table

BEHAVIORS = {"Any": "Any response", "HeadsUp": "Heads-up", "Vocal": "Vocalization", "Approach": "Approach"}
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
        "# Question 3 Results",
        "## 1. Overall response to natural and control sounds",
        f"Natural sounds elicited responses in {exp['response_natural']}/{n} trials ({natural:.2%}), "
        f"and control sounds in {exp['response_control']}/{n} ({control:.2%}). "
        f"The observed difference was {100*(natural-control):.2f} percentage points. Only the natural sound elicited a response in {exp['only_natural']} pairs. "
        f"Only the control sound elicited a response in {exp['only_control']} pairs. The exact McNemar p-value was {exp['mcnemar_p']:.3g}.",
        "After standardizing to the same contexts, distances, and group sizes, the equally weighted average for the three natural calls exceeded the control by "
        f"{band(100*adjusted)} percentage points, with a simultaneous 95% interval in brackets.",
        "## 2. Context, call type, distance, and group size",
        "Binary logistic regression estimates the probability of any response. Multinomial logistic regression estimates the combination conditional on a response. "
        "Both stages include call type by context interactions. The occurrence stage uses log-transformed distance and group size. The combination stage uses centered linear terms. "
        "Both use coefficient shrinkage. Differences are in percentage points.",
        table(["Call contrast", *BEHAVIORS.values()], effect_rows(read("q3_response_contrasts"), ["contrast"])),
        "Context contrasts use the 126 playbacks within common support. The difference of differences shows how the natural-control gap changes across conditions.",
    ]
    factors = read("q3_factor_effects")
    factors["comparison"] = factors.comparison.replace({
        "searching-commuting": "Searching − commuting", "after-commuting": "After feeding − commuting",
        "100m-50m": "100 m − 50 m", "8penguins-4penguins": "8 − 4 penguins",
    })
    factors["group"] = factors.group.replace({
        "control": "Control", "natural_equal": "Natural, equal weights", "difference_of_differences": "Difference of differences",
    })
    sections.append(table(["Condition contrast", "Sound group", *BEHAVIORS.values()], effect_rows(factors, ["comparison", "group"])))
    sections.append(table(["Natural − control by context", *BEHAVIORS.values()],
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
        "## 3. Eight behavioral combinations per playback",
        "The combinations encode heads-up (H), vocalization (V), and approach (A). No response has probability 1−p. Each other combination has unconditional probability p×q. "
        f"The observed total variation distance was {exp['combination_tv']:.3f}, with paired permutation p={exp['combination_permutation_p']:.5f}.",
        table(["Combination", "Observed natural/control", *[c+" %" for c in SOUNDS], "Natural − control (pp)"], [
            [name, f"{counts[1:, i].sum()}/{counts[0, i]}",
             *[f"{100*combos.at[name, c]:.2f}" for c in SOUNDS],
             band(100 * differences.loc[name, ["difference", "sim_lo", "sim_hi"]])]
            for i, name in enumerate(names)
        ]),
        "## 4. Time to first response and response intensity",
        "The representative table fixes group size at eight and weights contexts by experiment counts: 36 after feeding, 65 commuting, and 38 searching. "
        "For each response combination within 60 seconds, the main model assumes conditionally independent onset times and takes the earliest onset. "
        "Each behavior uses the conditional time model from the team analysis. Main timing cells are blank where no response was observed. Conditional predictions remain available in the CSV.",
    ])
    latency = read("q3_latency_predictions")
    rows = []
    for (call, distance), group in latency.groupby(["CallType", "Distance"], sort=False):
        by = group.set_index("behavior")
        cells = []
        for endpoint in BEHAVIORS:
            row = by.loc[endpoint]
            timing = "—" if pd.isna(row.median_main_s) else f"{row.median_main_s:.2f}"
            cells.append(f"{100*row.p_event_60:.2f}% / {timing}")
        any_row = by.loc["Any"]
        exact = f"{int(any_row.events_exact)}/{int(any_row.n_exact)}" if any_row.n_exact else "No match"
        at_distance = (f"{int(any_row.events_at_distance_any_size)}/{int(any_row.n_at_distance_any_size)}"
                       if any_row.n_at_distance_any_size else "No match")
        rows.append([call, distance, *cells, exact, at_distance])
    example = latency.query("CallType=='mod' and Distance==100 and behavior=='Any'").iloc[0]
    sections.extend([
        "Each cell gives the probability within 60 seconds and the conditional median in seconds. The last two columns give observed counts for any response.",
        table(["Call type", "Distance (m)", *BEHAVIORS.values(), "Exactly 8 penguins", "All sizes at this distance"], rows),
        "At 100 m, modulated calls elicited 0/5 observed responses, including 0/1 with exactly eight penguins. The representative predicted 60-second response rate is "
        f"{interval(example, 'p_event_60', 100)}%, with a conditional median of {interval(example, 'median_if_event_s')} seconds. "
        f"With a shared time percentile within each combination, the median is {example.median_shared_percentile_s:.2f} seconds.",
        "[Observed support, intervals, and waiting times by endpoint](q3_latency_predictions.csv) · [Four cumulative response curves](q3_latency_curves.csv)",
    ])
    intensity = read("q3_standardized_intensity").query("Distance==100")
    sections.extend([
        "At 100 m, with eight penguins and zero pre-playback calls, the table gives the expected intensity per playback and pointwise intervals. "
        "The full table covers all three intensity outcomes at 50, 100, and 150 m. [Intensity table](q3_standardized_intensity.csv)",
        table(["Call type", "Heads-up duration (s)", "Post-playback calls", "Approach duration (s)"], [
            [call, *[interval(r, "expected_all") for _, r in g.iterrows()]]
            for call, g in intensity.groupby("CallType", sort=False)
        ]),
        "## Validation and benchmarks",
        f"Leave-one-natural-track-out validation used {oof.fold.nunique()} folds and generated one out-of-fold prediction for each of {len(oof)} playbacks. "
        "The inner folds used only training tracks to select the model structure and shrinkage. The outer-fold Brier score for any response was "
        f"{((oof.observed_response-oof.overall_probability)**2).mean():.4f}. "
        f"The selected models had validation losses of {selected[0]['gate_nll']:.4f} for occurrence and "
        f"{selected[1]['mix_nll_given_event']:.4f} for the conditional combination. Intervals use {result['repeats']:,} whole-track resamples.",
        "We checked monotonicity and agreement at 60 seconds for each context, the standardized curves, and all resamples. "
        "The cumulative probability of any response is bounded by the largest individual probability and the sum of individual probabilities.",
        "The original Code1 script supports R data preparation and benchmark fits. "
        "[Supplementary 3 estimates](q3_supplementary3_parameters.csv) · [108 Code1 predictions](q3_code1_comparison.csv) · "
        "[Nine Supplementary 4 acoustic comparisons](q3_supplementary4.csv)",
    ])
    (output / "q3_answer.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
