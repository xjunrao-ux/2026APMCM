from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from models import BEHAVIORS, CALLS, COMBOS, CONTEXTS

OUT=Path(__file__).resolve().parent/"results"


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                       *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def report(d,avg,val,times,scores,cont,st,effects,structure,family,n_boot,plus,minus,
           paired_p,combo_p,score_p,glmm_sd,glmm,intensity,context_effects,curves,output=OUT):
    def interval(r,key,k=1):
        return f"{k*r[key]:.2f} [{k*r[key+'_lo']:.2f}, {k*r[key+'_hi']:.2f}]"
    natural=cont[cont["first"]=="natural_equal"].iloc[0]
    rates=d.groupby("Type").ResponseYesNo.agg(["sum","size","mean"])
    pairs=d.expID.nunique()
    size=d.Npenguins.median()
    context_counts=d.drop_duplicates("expID").Context.value_counts()
    weights="、".join(f"{name} {context_counts[c]}/{pairs}" for c,name in
                     zip(CONTEXTS,["after feeding","commuting","searching"]))
    against_control=cont[(cont["second"]=="control") & cont["first"].isin(CALLS)]
    example=avg.query("CallType=='flat' and Distance==100 and behavior=='HeadsUp'").iloc[0]
    example_curve=curves.query("CallType=='flat' and Distance==100 and Context=='standardized' and behavior=='HeadsUp'")
    diagnostics=pd.read_csv(output/"r_baseline_diagnostics.csv")
    coefficients=pd.read_csv(output/"q3_supplementary3_parameters.csv")
    baseline=pd.read_csv(output/"q3_code1_comparison.csv")
    acoustic=pd.read_csv(output/"q3_supplementary4.csv")
    selected_terms=[("HeadsUp","hu_CallTypeflat"),("HeadsUp","scaleNpenguins"),
                    ("Vocal","VocalNcallsBefore"),("Approach","CallTypetv")]
    selected_coef=coefficients.set_index(["behavior","term"]).loc[selected_terms].reset_index()
    def interval_direction(low, high):
        return np.select([low>0,high<0], [1,-1], default=0)
    published_direction=interval_direction(coefficients.published_lo95,coefficients.published_hi95)
    refit_direction=interval_direction(coefficients.lo95,coefficients.hi95)
    different=coefficients.loc[published_direction!=refit_direction]
    agreement=f"Using whether each 95% interval is above zero, below zero, or contains zero, {len(coefficients)-len(different)}/{len(coefficients)} classifications agree. "
    if not different.empty:
        agreement+="Classifications differ for "+ ", ".join(f"{r.behavior}: {r.term}" for r in different.itertuples())+". "
    agreement+="The source table rounds to two decimals. Interval endpoints near zero are sensitive to rounding and sampling variation. "
    res=["# Question 3 reference results",
         f"Among {pairs} paired experiments, {rates.loc['call','sum']}/{pairs} ({100*rates.loc['call','mean']:.1f}%) responded to the natural call and {rates.loc['control','sum']}/{pairs} ({100*rates.loc['control','mean']:.1f}%) to the control. Natural-only and control-only responses occurred in {plus} and {minus} pairs, respectively. The two-sided exact McNemar p-value was {paired_p:.3g}.",
         f"Standardizing to the same context, distance, and group size distributions, the three natural calls averaged {interval(natural,'risk_difference',100)} percentage points above control at equal weights. The marginal odds ratio was {interval(natural,'marginal_OR')}. The reference model uses pointwise 95% intervals from paired experiment resampling.",
         "## Conditions associated with response",
         table(["Call","Observed responses / experiments","Standardized probability (%)"],
               [[r.CallType,f"{d.loc[d.CallType==r.CallType,'ResponseYesNo'].sum()}/{sum(d.CallType==r.CallType)}",
                 interval(r,"p_response",100)] for _,r in st.iterrows()]),
         table(["Contrast","Adjusted difference (pp)","Marginal odds ratio"],
               [[r["first"]+" vs "+r["second"],interval(r,"risk_difference",100),interval(r,"marginal_OR")]
                for _,r in cont.iterrows() if r["first"]!="natural_equal"]),
         table(["Context","Natural responses / experiments","Control responses / experiments"],
               [[c,*[f"{g.ResponseYesNo.sum()}/{len(g)}" for typ in ["call","control"]
                      for g in [d[(d.Context==c)&(d.Type==typ)]]]] for c in CONTEXTS]),
         "All contexts use the same pooled distance and group size distributions and equal weights for the natural calls. [Context contrasts](q3_context_contrasts.csv) gives the call-specific comparisons.",
         table(["Context","Natural probability (%)","Control probability (%)","Adjusted difference (pp), with 95% interval"],
               [[r.Context,f"{100*r.p_call:.2f}",f"{100*r.p_control:.2f}",interval(r,"risk_difference",100)]
                for _,r in context_effects[context_effects.CallType=="natural_equal"].iterrows()]),
         f"The joint score test for the six call-by-context terms gives p={score_p:.3g}. Five-fold grouped selection chose {structure}. The average predicted change was {interval(effects.iloc[0],'risk_difference',100)} pp per 10 m and {interval(effects.iloc[1],'risk_difference',100)} pp per additional penguin, using only rows inside the overall observed range after the change.",
         "## Behavior combinations within one playback",
         f"H means heads-up, V vocalization, and A approach. In each of 50,000 permutations, complete combination labels could swap within each of {pairs} pairs. The global test of equal eight-category distributions gives p={combo_p:.5f}, with a Monte Carlo lower bound of 1/50,001.",
         table(["Combination","Natural count","Control count","Equal-weight natural minus control (pp)"],
               [[c,sum((d.Type=="call")&(d.code==j)),sum((d.Type=="control")&(d.code==j)),
                 interval(natural,"difference_"+c,100)] for j,c in enumerate(COMBOS)]),
         table(["Call vs control","Heads-up only (pp)","Heads-up + vocalization (pp)"],
               [[r["first"],interval(r,"difference_H",100),interval(r,"difference_HV",100)]
                for _,r in against_control.iterrows()]),
         "See [combination contrasts](q3_contrasts.csv) for all eight differences by call. Shrinkage affects rare combinations, and pointwise intervals use no multiplicity correction. The permutation test assumes exchangeability within pairs. The adjusted model uses the observed distance for each playback.",
         f"## Response timing in groups of {size:g} penguins",
         f"Cells show 60-second probability (%) / median onset among responding playbacks (s). Context weights are {weights}. The median comes from mixing context-specific time distributions weighted by event probabilities. The approach model pools {int(d.ApproachYesNo.sum())} events. The last column gives matching playbacks and heads-up, vocalization, and approach counts."]
    rows=[]
    for (c,dist),grp in avg.groupby(["CallType","Distance"],sort=False):
        if c=="control":
            continue
        g=grp.set_index("behavior")
        n=int(g.n_exact.iloc[0])
        status=(f"{n} trials, "+"/".join(str(int(g.loc[h,"events_exact"])) for h in BEHAVIORS)) if n else "No matching playback"
        cells=[]
        for h in BEHAVIORS:
            estimate=f"{100*g.loc[h,'p_event_60']:.1f}／{g.loc[h,'median_if_event_s']:.1f}"
            cells.append("No response observed (model: "+estimate+")" if n and not g.loc[h,"events_exact"] else estimate)
        rows.append([c,dist,*cells,status])
    res.extend([table(["Call","Distance (m)","Heads-up (% / s)","Vocalization (% / s)","Approach (% / s)","Trials and H/V/A counts"],rows),
                "Zero events means no behavior of that type was observed in the matching playbacks. The [latency table](q3_latency_predictions.csv) flags predictions outside the call and context distance range. Conditional medians require at least one event of the behavior for that call. Playback data alone do not establish whether the penguins heard the sound.",
                f"For heads-up with flat calls at 100 m and {size:g} penguins, the 60-second probability is {100*example.p_event_60:.2f}%. Half of the responding playbacks corresponds to {50*example.p_event_60:.2f}% of all playbacks. The cumulative probability reaches this level at about {example.median_if_event_s:.2f} s. The observed count is {example.events_exact}/{example.n_exact}.",
                table(["Time since playback (s)","All playbacks (%)","Responding playbacks (%)"],
                      [[f"{r.time_s:g}",f"{100*r.p_event_by_t:.2f}",f"{100*r.p_by_t_given_event:.2f}"]
                       for r in example_curve[example_curve.time_s.isin([1,1.5,1.75,2,60])].itertuples()]),
                "The [cumulative curves](q3_latency_curves.csv) give intervals over time for all representative conditions. [Playback rows](q3_trial_responses.csv) list the earliest observed event and its time, retaining ties.",
                "## Response intensity",
                f"The table fixes searching, 100 m, {size:g} penguins, and the median number of calls in the pre-playback 60 s. Each cell gives the probability of a positive outcome (%), conditional mean, and expectation per playback.",
                table(["Call","Heads-up (% / s / s)","Vocalization (% / count / count)","Approach (% / s / s)"],
                      [[c,*[f"{100*r.p_positive:.1f}／{r.mean_if_positive:.1f}／{r.expected_all:.2f}"
                             for _,r in intensity[(intensity.CallType==c)&(intensity.Distance==100)&
                                                 (intensity.Context=="searching")].iterrows()]] for c in CALLS]),
                f"The positive approach mean pools {d.ApproachDuration.gt(0).sum()} recorded durations. Post-playback counts include groups already vocalizing before playback, so the probability of a positive count can differ from the probability of a vocal response.",
                "## Reproduction and model exports",
                f"Run python run_q3.py --reference to execute Code1 in R and generate these predictions and reference comparisons. This run resampled expID {n_boot} times with Python seed 20261127.",
                "Column p_all in q3_behavior_combo_predictions.csv gives the eight probabilities per group playback. In q3_latency_predictions.csv, Context=standardized denotes pooled predictions. Response and intensity outputs are in q3_overall_response_predictions.csv and q3_intensity_predictions.csv. The suffixes _lo and _hi denote pointwise 95% intervals. The group playback is the unit of analysis."])
    ref=diagnostics.iloc[0]
    subset=baseline.query("Context=='searching' and Distance==100 and CallType=='flat'")
    flat=acoustic.loc[acoustic.CallType.eq("flat")].sort_values("Distance")
    res.extend(["## Comparison with published benchmarks",
        f"Code1 reads Data02 and builds the behavior combinations and natural/control counts. It uses the three brms models, priors, and random effects selected by the authors. Each fit used {int(ref.chains)} chains with {int(ref.iterations)} iterations and {int(ref.warmup)} warmup draws per chain. Supplementary 3 uses the same experiments. The table compares posterior means and 95% credible intervals. [Full coefficients and source pages](q3_supplementary3_parameters.csv)",
        table(["Behavior","Parameter","Supplementary 3","R fit"],[[r.behavior,r.term,
            f"{r.published_mean:.2f} [{r.published_lo95:.2f}, {r.published_hi95:.2f}]",
            f"{r['mean']:.2f} [{r.lo95:.2f}, {r.hi95:.2f}]"] for _,r in selected_coef.iterrows()]),
        agreement+"hu is the log-odds of a zero. A negative heads-up hu_CallTypeflat implies a higher probability of a positive duration than the control. For positive durations, scaleNpenguins measures the effect of a one-SD increase in group size. The approach model’s call main effects use the after-feeding context.",
        f"The table compares searching, flat calls, 100 m, {size:g} penguins, and median pre-playback calls. The R benchmark shows posterior means and 95% credible intervals. The reference model shows point estimates and paired-resampling 95% intervals. [All scenarios](q3_code1_comparison.csv)",
        table(["Event","R benchmark (%)","Question 3 reference (%)"],[[r.endpoint,
            f"{100*r.r_probability:.1f} [{100*r.r_lo95:.1f}, {100*r.r_hi95:.1f}]",
            f"{100*r.q3_probability:.1f} [{100*r.q3_lo95:.1f}, {100*r.q3_hi95:.1f}]"] for r in subset.itertuples()]),
        "Code1 uses only call type in the heads-up and vocalization hurdle terms, so for each call type their positive probabilities are constant across distances and contexts. Approach probabilities integrate over the new-experiment intercept. Differences reflect both model structure and estimation.",
        "Supplementary 4 relates distance to signal similarity. Flat-call spectrogram correlations at 50, 100, and 150 m were "+
        ", ".join(f"{v:.3f}" for v in flat.spectrogram_estimate)+". Using observed context weights, the corresponding 60-second heads-up probabilities were "+
        ", ".join(f"{100*v:.1f}%" for v in flat.HeadsUp_p_event_60)+". The acoustic measures come from the Code2 GAM checked in Question 2, and the behaviors from Data02. The two sets align by call and distance without shared playback records. [Nine acoustic and behavior comparisons](q3_supplementary4.csv)"])
    (output/"q3_results_summary.md").write_text("\n\n".join(res)+"\n",encoding="utf-8")

    y=val.ResponseYesNo.to_numpy()
    p=val.overall_probability.to_numpy()
    auc=(rankdata(p)[y==1].sum()-sum(y)*(sum(y)+1)/2)/(sum(y)*sum(1-y))
    candidate=scores.copy()
    surv=times.copy()
    def weighted_rows(a,by):
        a["total"]=a.n*a.validation_nll
        b=a.groupby(by)[["n","total"]].sum().reset_index()
        return [[*[r[c] for c in by],f"{r.total/r.n:.4f}"] for _,r in b.iterrows()]
    rows=[]
    for h,c in zip(BEHAVIORS,["HeadsUpDuration","VocalNcalls","ApproachDuration"]):
        obs=val[c+"_observed"]; est=val[c+"_expected"]
        rows.append([h,*[f"{np.mean((val[h+f'_observed_{n}']-val[h+f'_predicted_{n}'])**2):.3f}" for n in [5,15,60]],
                     f"{(obs>0).mean():.3f}／{val[c+'_p_positive'].mean():.3f}",f"{obs.mean():.2f}／{est.mean():.2f}",
                     f"{np.abs(obs-est).mean():.2f}"])
    cal=val.assign(bin=pd.qcut(val.overall_probability,5,duplicates="drop"))
    calibration=cal.groupby("bin",observed=True).agg(n=("expID","size"),pred=("overall_probability","mean"),obs=("ResponseYesNo","mean"))
    diag=["# Grouped validation, intervals, and model scope",
          f"The outer five folds hold out whole experiments. A separate five-fold split within each training set selects the overall response structure and positive call-count family. All {len(val)} rows have out-of-fold predictions and the {pairs} pairs stay intact. The overall response Brier score is {np.mean((p-y)**2):.3f}, AUC is {auc:.3f}, and mean combination log loss is {val.combo_logloss.mean():.3f}. See grouped_oof.csv for selections. Independent experiments are needed to evaluate external performance.",
          table(["Overall response prediction bin","Count","Mean prediction","Observed rate"],
                [[j+1,int(r.n),f"{r.pred:.3f}",f"{r.obs:.3f}"] for j,(_,r) in enumerate(calibration.iterrows())]),
          "## Model selection and sensitivity",
          table(["Endpoint","Candidate structure","Out-of-fold mean negative log-likelihood ↓"],weighted_rows(candidate,["endpoint","model"])),
          f"The selected overall structure is {structure}, fitted with working-independence marginal logistic regression and paired resampling. A weak ridge penalty mitigates near separation. The random-intercept logistic comparison uses 24-point Gauss–Hermite quadrature and experiment-intercept SD {glmm_sd:.3f}. Its integrated probabilities for control, flat, mod, and tv were "+", ".join(f"{x:.3f}" for x in glmm)+". With one control track, the intervals are conditional on the stimuli used.",
          f"The conditional combination model is seven-category ridge multinomial logistic regression. It shares a natural-call effect with one tenth of the slope penalty. The control and equal-weight natural reference designs add 0.25 pseudo-counts per category. The default remaining penalty is 2. Sensitivity outputs use 1 and 4 and also code events from nonmissing latency. Marginal behavior probabilities sum corresponding combination probabilities. Pointwise percentile intervals resample {pairs} whole expIDs after fixing the target covariates, selected model, and context weights. Shrinkage affects rare combinations.",
          table(["Behavior","Latency model","Out-of-fold negative log-likelihood ↓"],weighted_rows(surv,["behavior","model"])),
          "All three latency models use the same window, immediate-event interval, and folds. The Weibull and lognormal AFT comparisons right-censor unobserved events. The reference survival function is S(t)=1−p·F(t)/F(60), where p is 60-second occurrence and F the lognormal CDF. The likelihood is 1−p for no response, p·f(t)/F(60) for an observed response, and p·F(0.5)/F(60) for a zero-second record. Approach times are pooled. RMST is 60(1−p)+p·E[T | T≤60]. The time model applies within 0–60 s.",
          table(["Behavior","5 s Brier","15 s Brier","60 s Brier","Positive intensity observed/predicted","Mean intensity observed/predicted","Intensity MAE"],rows),
          f"The Code1 benchmarks refit the three selected R models. Rhat and ESS summarize fixed effects, random-intercept SDs, and negative binomial shape. Divergence and tree-depth counts cover all post-warmup draws. The positive vocal count uses {family}. The log(1+x) pre-playback count enters both the positive probability and count models.",
          table(["R benchmark","Max Rhat","Min bulk ESS","Min tail ESS","Divergences","At tree-depth limit"],
                [[r.behavior,f"{r.rhat_max:.3f}",int(r.bulk_ess_min),int(r.tail_ess_min),
                  r.divergences,r.treedepth_hits] for r in diagnostics.itertuples()]),
          f"All primary fits, five-fold fits, and {n_boot} paired resamples require successful optimization. Export checks cover combination totals, conditional totals, event complements, intensity product identities, and latency bounds. Results apply to group playbacks."]
    head=val[val.HeadsUpDuration_observed>0]
    timing_errors=[]
    for h in BEHAVIORS:
        responders=val[val[h+"_observed_latency_s"].notna()]
        observed=responders[h+"_observed_latency_s"]
        prediction=responders[h+"_predicted_median_if_event_s"]
        errors=np.where(observed.eq(0),np.maximum(prediction-.5,0),abs(prediction-observed))
        timing_errors.append([h,len(errors),f"{np.mean(errors):.2f}",f"{np.median(errors):.2f}"])
    head_mae=[(head[c]-head.HeadsUpDuration_observed).abs().mean() for c in
              ["heads_positive_mean_nb","heads_positive_mean_bounded"]]
    diag.insert(-1,f"As a benchmark, fit the count family from the source study to positive heads-up durations. For {len(head)} positive observations, the out-of-fold MAEs were {head_mae[0]:.2f} s for a zero-truncated negative binomial and {head_mae[1]:.2f} s for the bounded mean model. The main table uses the bounded mean to respect the observation window.")
    diag.extend(["For held-out responding playbacks, compare the conditional median with the observed onset. Treat zero-second events as intervals covering the first half-second, and measure distance to that interval. The Brier scores above assess occurrence within the window.",
                 table(["Behavior","Held-out observed events","Mean absolute time error (s)","Median absolute time error (s)"],timing_errors)])
    flagged=diagnostics.loc[(diagnostics.rhat_max>=1.01)|(diagnostics.bulk_ess_min<400)|
                            (diagnostics.tail_ess_min<400)|(diagnostics.divergences>0)|
                            (diagnostics.treedepth_hits>0),"behavior"]
    if len(flagged):
        diag.append("Review the diagnostics for "+", ".join(flagged)+". Criteria are max Rhat ≥ 1.01, min ESS < 400, a divergence, or a draw reaching the tree-depth limit.")
    (output/"q3_model_diagnostics.md").write_text("\n\n".join(diag)+"\n",encoding="utf-8")
