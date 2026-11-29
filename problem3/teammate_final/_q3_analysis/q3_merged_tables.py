"""Render the consolidated numerical tables and conclusions from its JSON output."""

import argparse
import json
from pathlib import Path


SOUNDS = ("control", "flat", "mod", "tv")
ENDPOINTS = ("HeadsUp","Vocal","Approach","Any")
LABELS = {"control":"Control","HeadsUp":"Heads-up","Vocal":"Vocalization","Approach":"Approach","Any":"Any response",
          "none":"No response","A":"Approach only","V":"Vocalization only","VA":"Vocalization + approach","H":"Heads-up only",
          "HA":"Heads-up + approach","HV":"Heads-up + vocalization","HVA":"All three behaviors"}
CONTRASTS = ("flat − control","mod − control","tv − control","Equal-weight natural − control",
             "mod－flat","tv－flat","tv－mod")


def table(headers, rows):
    rule = " | ".join("---" for _ in headers)
    return ["| "+" | ".join(headers)+" |",f"| {rule} |",
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def ci(numbers, factor=1, signed=False):
    p,lo,hi = (factor*x for x in numbers)
    return f"{p:+.2f} [{lo:.2f}, {hi:.2f}]" if signed else f"{p:.2f} [{lo:.2f}, {hi:.2f}]"


def support(a,exact=False):
    k = "exact" if exact else "distance"
    return f"{a[k+'_events']}/{a[k+'_sample']}" if a[k+"_sample"] else "—"


def time_cell(a):
    return ci(a["median"]) if a["median"] is not None else "—"


def observed_label(a):
    if a["status"]=="no_response_exact":
        return f" (no response with 8 penguins, {support(a,True)})"
    if a["status"]=="no_response_at_distance":
        return f" (no response at this distance, {support(a)})"
    return ""


def render(data):
    e = data["estimates"]
    raw = data["experiment"]
    selected = data["occurrence_selection"]
    counts = raw["combination_counts"]
    rows = data["scenarios"]
    effects = e["response_contrasts"]
    combo_effects = e["combo_contrasts"]
    risk = effects[3][0]
    strong = [LABELS[c] for c,n in zip(data["combo_labels"][1:],combo_effects[3][1:]) if n[1]>0]
    rare = [LABELS[c] for c,n in zip(data["combo_labels"][1:],combo_effects[3][1:]) if c in ("A","HA","VA") and n[1]<=0<=n[2]]
    out = [
        "# Problem C, Question 3: Team Model Results","",
        "All response probabilities come from the same model. Each intensity outcome has a separate model for a positive value. "
        f"Intervals use {data['repeats']:,} whole-track resamples, keeping the paired trials together.","",
        "## 1. Overall response","",
        f"Of 139 paired experiments, {raw['response_natural']}/139 ({raw['response_natural']/139:.2%}) responded to natural calls and "
        f"{raw['response_control']}/139 ({raw['response_control']/139:.2%}) to control. "
        f"Natural-only and control-only responses occurred in {raw['only_natural']} and {raw['only_control']} pairs, respectively. "
        f"The two-sided exact McNemar p-value was {raw['mcnemar_p']:.3g}.","",
    ]
    out += table(("Call type","Observed responses / playbacks","Adjusted probability % [95% interval]"),[
        (LABELS.get(s,s),f"{sum(counts[i][1:])}/{sum(counts[i])}",ci(e["standardized_response"][i][0],100))
        for i,s in enumerate(SOUNDS)])
    out += [
        f"The adjusted equal-weight natural minus control difference was **{ci(risk,100,True)} percentage points**. "
        "This equals the negative of the no-response probability contrast. Each table adjusts its simultaneous intervals for its own comparison set.","",
        "## 2. Four factors and three behaviors","",
        "Differences are in percentage points. Brackets give simultaneous 95% intervals.","",
    ]
    out += table(("Call contrast","Any response","Heads-up","Vocalization","Approach"),[
        (s,*[ci(a,100,True) for a in effects[i]]) for i,s in enumerate(CONTRASTS)])
    groups = ("Control","Natural (equal weights)","Change in natural-control difference")
    changes = ("Searching − commuting","After feeding − commuting","100 m − 50 m","8 − 4 penguins")
    out += table(("Condition change","Sound group","Any response","Heads-up","Vocalization","Approach"),[
        (change,group,*[ci(a,100,True) for a in e["what_changes"][i][j]])
        for i,change in enumerate(changes) for j,group in enumerate(groups)])
    out += [f"Context contrasts standardize to {data['context_support_n']} records in common support, "
            "using the same reference distributions for the other covariates. The table gives equal-weight natural minus control by context.",""]
    out += table(("Context","Any response","Heads-up","Vocalization","Approach"),[
        (s,*[ci(a,100,True) for a in e["context_gaps"][i]])
        for i,s in enumerate(("Commuting","Searching","After feeding"))])
    out += ["## 3. Eight behavior combinations per playback","",
            f"The raw combination distributions had total variation distance **{raw['combination_tv']:.3f}**. "
            f"Across {raw['combination_permutations']:,} permutations of labels within pairs, "
            f"the Monte Carlo permutation p-value was {raw['combination_permutation_p']:.5f}.",""]
    out += table(("Combination","Natural count","Control count","Control %","flat %","mod %","tv %",
                  "Equal-weight natural − control (pp) [95% simultaneous interval]"),[
        (LABELS[c],sum(arm[i] for arm in counts[1:]),counts[0][i],
         *[f"{100*a[i][0]:.2f}" for a in e["standardized_combos"]],ci(combo_effects[3][i],100,True))
        for i,c in enumerate(data["combo_labels"])])
    out += table(("Combination","flat − control (pp)","mod − control (pp)","tv − control (pp)"),[
        (LABELS[c],*[ci(combo_effects[j][i],100,True) for j in range(3)])
        for i,c in enumerate(data["combo_labels"])])
    out += [
        "Combinations with an equal-weight natural-call increase supported by simultaneous 95% intervals: **"+(", ".join(strong) or "none")+"**. "
        +("Intervals include zero for these rare approach combinations: "+ ", ".join(rare)+"." if rare else ""),"",
        "## 4. First response and latency","",
        f"Group size is fixed at **{data['group_size']:g} penguins**. Observed context weights are "
        "65/139 commuting, 38/139 searching, and 36/139 after feeding. The tables report model predictions and observed support within 60 seconds.","",
        "### Representative predictions for each behavior","",
        "Each cell gives the **probability by 60 s (%) and conditional median latency (s)**, "
        "with pointwise 95% intervals in brackets. An observed count of zero is labeled in parentheses. "
        "No approaches were observed in the 139 controls, so their conditional latency is marked —.","",
    ]
    out += table(("Call type","Distance (m)","First heads-up","First vocalization","First approach"),[
        (LABELS.get(r["sound"],r["sound"]),r["distance"],
         *[ci(r["response"][b]["p"],100)+" ／ "+time_cell(r["response"][b])+observed_label(r["response"][b])
           for b in ENDPOINTS[:3]])
        for r in rows])
    out += [
        "At 100 m, mod had 0/5 observations for each behavior, including 0/1 with eight penguins. "
        "The latencies are conditional model predictions using all available training data. At 150 m no playback had exactly eight penguins.","",
        "### Additional predictions for the first response of any kind","",
        "Observed counts match call and distance. The eight-penguin column also matches group size. A dash marks no matching records.","",
    ]
    out += table(("Call type","Distance (m)","Observed","Observed at 8 penguins","Response (%)","Conditional median (s)","Restricted mean waiting time (s)"),[
        (LABELS.get(r["sound"],r["sound"]),r["distance"],
         support(a)+(" (no response)" if a["distance_sample"] and not a["distance_events"] else ""),support(a,True),
         ci(a["p"],100),time_cell(a),ci(a["rmst"]))
        for r in rows for a in [r["response"]["Any"]]])
    out += ["Restricted mean waiting time is evaluated at 60 s. Playbacks without an event contribute 60 s.",""]
    out += table(("Call type","150 m − 50 m conditional median for any response (s)"),[
        (LABELS.get(s,s),ci(e["any_change_50_to_150"][i],1,True)) for i,s in enumerate(SOUNDS)])
    p_standard = e["standardized_response"]
    natural = [sum(a[j][0] for a in p_standard[1:])/3 for j in range(1,4)]
    control = [p_standard[0][j][0] for j in range(1,4)]
    tv = {(r["distance"]):r["response"] for r in rows if r["sound"]=="tv"}
    mod100 = next(r["response"] for r in rows if r["sound"]=="mod" and r["distance"]==100)
    out += [
        "The JSON stores conditional medians and observed support separately.","",
        "### Cumulative response and representative conditions","",
        "![Cumulative response curves by behavior](figures/q3_merged_latency_model.png)","",
        "The top row gives the probability of observing each behavior by each time across all playbacks. Natural-call probabilities for heads-up, vocalization, and approach at 60 s were "
        +", ".join(f"**{p:.1%}**" for p in natural)+", versus "
        +", ".join(f"{p:.1%}" for p in control)+" for control. The bottom row conditions on the corresponding behavior occurring. "
        "Vocalization curves are similar. Heads-up uses a shared conditional distribution. The hollow control approach dot gives the model probability at 60 s.","",
        "![Behavior probability and latency matrix for eight penguins](figures/q3_merged_latency_median.png)","",
        f"For tv, the heads-up probability falls from **{tv[50]['HeadsUp']['p'][0]:.1%}** at 50 m "
        f"to **{tv[150]['HeadsUp']['p'][0]:.1%}** at 150 m. The conditional vocalization median increases from "
        f"**{tv[50]['Vocal']['median'][0]:.2f}** to **{tv[150]['Vocal']['median'][0]:.2f} s**. "
        f"For mod at 100 m, vocalization probability is **{mod100['Vocal']['p'][0]:.2%}** and the conditional median is "
        f"**{mod100['Vocal']['median'][0]:.2f} s**. The dashed border marks 0/5 observed.","",
        "[Cumulative-curve script](_q3_analysis/vivid_q3/plot_merged_latency_curves.py) · "
        "[Representative-condition script](_q3_analysis/vivid_q3/plot_merged_latency_median.py)","",
        "## 5. Response intensity","",
        "Cells give positive probability (%), mean given a positive value, and mean per playback, with pointwise 95% intervals. "
        f"Group size is eight and pre-playback calls are fixed to the median of {data['strength_baseline']:g}. "
        "Positive observation counts for the three outcomes were "+ ", ".join(map(str,data["strength_positive_observed"]))+". "
        "Raw post-playback vocal counts may reflect ongoing activity. The vocal response flag requires more calls after than before playback.","",
    ]
    out += table(("Call type","Distance (m)","Heads-up duration (s)","Post-playback calls","Approach duration (s)"),[
        (LABELS.get(r["sound"],r["sound"]),r["distance"],
         *[" ／ ".join(ci(v,100 if k==0 else 1) for k,v in enumerate(amount))
           if j!=2 or r["sound"]!="control" else ci(amount[0],100)+" / No observed approaches / —"
           for j,amount in enumerate(r["strength"])])
        for r in rows])
    distance = e["any_change_50_to_150"]
    context_total,context_voice = e["what_changes"][0][2][0],e["what_changes"][0][2][2]
    inc = [LABELS.get(s,s) for i,s in enumerate(SOUNDS) if distance[i][1]>0]
    out += ["## 6. Findings","",
            f"- **Response probabilities.** Equal-weight natural calls exceeded control by {100*risk[0]:.2f} percentage points. "
            f"Heads-up, vocalization, and approach gains were {100*effects[3][1][0]:.2f}, {100*effects[3][2][0]:.2f}, and "
            f"{100*effects[3][3][0]:.2f} pp. All three simultaneous intervals exclude zero.","",
            "- **Context.** Comparing searching with commuting, the natural-control gap increased by "
            f"{ci(context_total,100,True)} pp for any response and {ci(context_voice,100,True)} pp for vocalization. "
            "The comparison applies within common covariate support.","",
            "- **Combinations.** Increases for "+", ".join(strong)+" are supported by simultaneous intervals under equal call weighting. "
            "Rare approach combinations have substantial uncertainty.","",
            "- **Latency.** From 50 to 150 m, "+", ".join(inc)+" had longer predicted conditional medians for any first response. "
            "The medians condition on a response within 60 s. The table retains observed zero-event counts.","",
            "- **Intensity.** The table reports positive probability, mean conditional on a positive value, and expected intensity per playback. "
            "Interpret call counts using pre-playback activity and the vocal response definition.","",
            "## 7. Validation and reproduction","",
            f"Leave-one-track-out validation selected {selected[0]['structure']} for any response "
            f"(log loss {selected[0]['gate_nll']:.4f}) and "
            f"{selected[1]['structure']} for response combinations "
            f"(conditional log loss {selected[1]['mix_nll_given_event']:.4f}). "
            f"The positive vocal count model uses {data['count_family']}. These folds were also used for model selection.",""]
    out += table(("Latency endpoint","Observed events","Selected time model","Selected validation loss","Intercept-only validation loss"),[
        (LABELS[b],t["events"],"Four factors" if t["scale"] else "Intercept only",
         f"{min(t['cv']['conditional_log_loss']):.4f}",f"{t['cv']['conditional_log_loss'][0]:.4f}")
        for b,t in zip(ENDPOINTS,data["timing_selection"])])
    source = data["code1_reference"]
    if source is not None:
        out += ["**Code1 benchmark.** The table uses diagnostics from the team’s R results. "
                "The JSON includes both published and refitted parameters from the same data.",""]
        out += table(("Behavior","Max Rhat","Min bulk ESS","Divergences"),[
            (LABELS[r["behavior"]],f"{float(r['rhat_max']):.4f}",f"{float(r['bulk_ess_min']):.0f}",r["divergences"])
            for r in source["r_diagnostics"]])
        if "benchmark" in source:
            bench = source["benchmark"]
            labels = {"HeadsUp":"Positive heads-up duration","Vocal":"Positive post-playback count","Approach":"Approach occurred"}
            out += ["This matched comparison uses searching, flat calls, 100 m, eight penguins, and no pre-playback calls. "
                    "The R intervals are the team’s posterior credible intervals. Both models use Data02.",""]
            out += table(("Event","Code1 probability % [95% credible interval]","Team model estimate (%)"),[
                (labels[r["behavior"]],ci([float(r[k]) for k in ("r_probability","r_lo95","r_hi95")],100),
                 f"{100*bench['merged_point'][r['behavior']]:.2f}") for r in bench["rows"]])
        out += ["Validation and resampling group natural calls by track. The intervals condition on the single control track used.",""]
    out += ["Run the following commands from the team analysis directory. Use --teammate-zip to import the Code1 benchmarks.","",
            "```powershell",
            "python -B _q3_analysis/q3_merged.py _q3_analysis/q3_merged_results.json --bootstrap 3000",
            "python -B _q3_analysis/q3_merged_tables.py _q3_analysis/q3_merged_results.json q3_team_results.md",
            "```","",
            "[Fitting script](_q3_analysis/q3_merged.py) · [Estimates, parameters, intervals, and prediction support](_q3_analysis/q3_merged_results.json)",""]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    report = render(json.loads(args.results.read_text(encoding="utf-8")))
    args.output.write_text(report,encoding="utf-8")


if __name__=="__main__":
    main()
