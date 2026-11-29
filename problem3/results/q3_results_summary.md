# Question 3 reference results

Among 139 paired experiments, 90/139 (64.7%) responded to the natural call and 18/139 (12.9%) to the control. Natural-only and control-only responses occurred in 74 and 2 pairs, respectively. The two-sided exact McNemar p-value was 7.75e-20.

Standardizing to the same context, distance, and group size distributions, the three natural calls averaged 49.36 [41.50, 55.85] percentage points above control at equal weights. The marginal odds ratio was 10.60 [6.93, 16.71]. The reference model uses pointwise 95% intervals from paired experiment resampling.

## Conditions associated with response

| Call | Observed responses / experiments | Standardized probability (%) |
|---|---|---|
| control | 18/139 | 14.06 [8.79, 19.58] |
| flat | 29/48 | 60.04 [47.68, 70.71] |
| mod | 21/33 | 61.98 [48.67, 75.24] |
| tv | 40/58 | 68.24 [55.98, 76.91] |

| Contrast | Adjusted difference (pp) | Marginal odds ratio |
|---|---|---|
| flat vs control | 45.98 [34.78, 56.21] | 9.19 [5.46, 16.04] |
| mod vs control | 47.92 [34.44, 61.01] | 9.97 [5.38, 20.09] |
| tv vs control | 54.18 [41.27, 62.97] | 13.14 [7.14, 23.00] |
| flat vs mod | -1.94 [-17.90, 15.00] | 0.92 [0.46, 1.90] |
| flat vs tv | -8.20 [-21.42, 6.40] | 0.70 [0.37, 1.35] |
| mod vs tv | -6.26 [-21.91, 11.06] | 0.76 [0.38, 1.67] |

| Context | Natural responses / experiments | Control responses / experiments |
|---|---|---|
| after | 19/36 | 7/36 |
| commuting | 35/65 | 6/65 |
| searching | 36/38 | 5/38 |

All contexts use the same pooled distance and group size distributions and equal weights for the natural calls. [Context contrasts](q3_context_contrasts.csv) gives the call-specific comparisons.

| Context | Natural probability (%) | Control probability (%) | Adjusted difference (pp), with 95% interval |
|---|---|---|---|
| after | 57.81 | 18.41 | 39.40 [27.79, 48.70] |
| commuting | 55.90 | 12.10 | 43.81 [32.35, 54.16] |
| searching | 85.83 | 13.20 | 72.63 [62.01, 80.32] |

The joint score test for the six call-by-context terms gives p=0.00201. Five-fold grouped selection chose full_interaction. The average predicted change was -0.32 [-2.07, 0.74] pp per 10 m and -0.82 [-1.41, -0.31] pp per additional penguin, using only rows inside the overall observed range after the change.

## Behavior combinations within one playback

H means heads-up, V vocalization, and A approach. In each of 50,000 permutations, complete combination labels could swap within each of 139 pairs. The global test of equal eight-category distributions gives p=0.00002, with a Monte Carlo lower bound of 1/50,001.

| Combination | Natural count | Control count | Equal-weight natural minus control (pp) |
|---|---|---|---|
| 000 | 49 | 121 | -49.36 [-55.85, -41.50] |
| A | 1 | 0 | 0.74 [0.19, 1.89] |
| V | 29 | 5 | 16.15 [9.12, 21.69] |
| VA | 5 | 0 | 3.64 [0.82, 7.07] |
| H | 10 | 13 | -1.60 [-7.36, 4.56] |
| HA | 3 | 0 | 1.97 [0.21, 4.26] |
| HV | 28 | 0 | 19.27 [13.09, 25.56] |
| HVA | 14 | 0 | 9.19 [5.28, 14.49] |

| Call vs control | Heads-up only (pp) | Heads-up + vocalization (pp) |
|---|---|---|
| flat | -4.21 [-10.32, 1.87] | 27.15 [15.34, 37.64] |
| mod | 1.04 [-6.74, 10.79] | 17.58 [8.60, 28.15] |
| tv | -1.62 [-7.63, 5.38] | 13.07 [6.51, 21.29] |

See [combination contrasts](q3_contrasts.csv) for all eight differences by call. Shrinkage affects rare combinations, and pointwise intervals use no multiplicity correction. The permutation test assumes exchangeability within pairs. The adjusted model uses the observed distance for each playback.

## Response timing in groups of 8 penguins

Cells show 60-second probability (%) / median onset among responding playbacks (s). Context weights are after feeding 36/139、commuting 65/139、searching 38/139. The median comes from mixing context-specific time distributions weighted by event probabilities. The approach model pools 23 events. The last column gives matching playbacks and heads-up, vocalization, and approach counts.

| Call | Distance (m) | Heads-up (% / s) | Vocalization (% / s) | Approach (% / s) | Trials and H/V/A counts |
|---|---|---|---|---|---|
| flat | 50 | 49.0／1.6 | 56.2／2.7 | 13.3／8.1 | No matching playback |
| flat | 100 | No response observed (model: 41.7／1.8) | 56.9／3.2 | No response observed (model: 9.7／8.1) | 1 trials, 0/1/0 |
| flat | 150 | 34.0／1.9 | 56.9／3.8 | 6.9／8.1 | No matching playback |
| mod | 50 | 49.3／1.6 | No response observed (model: 50.7／2.4) | 23.7／8.1 | 1 trials, 1/0/1 |
| mod | 100 | No response observed (model: 42.3／1.8) | No response observed (model: 52.9／2.9) | No response observed (model: 19.4／8.1) | 1 trials, 0/0/0 |
| mod | 150 | 34.7／1.9 | 54.4／3.4 | 15.4／8.1 | No matching playback |
| tv | 50 | 42.9／1.7 | 59.4／3.2 | 22.8／8.1 | No matching playback |
| tv | 100 | 33.4／1.9 | 61.9／3.7 | 16.5／8.1 | No matching playback |
| tv | 150 | 24.5／2.1 | 63.4／4.4 | 11.4／8.1 | No matching playback |

Zero events means no behavior of that type was observed in the matching playbacks. The [latency table](q3_latency_predictions.csv) flags predictions outside the call and context distance range. Conditional medians require at least one event of the behavior for that call. Playback data alone do not establish whether the penguins heard the sound.

For heads-up with flat calls at 100 m and 8 penguins, the 60-second probability is 41.72%. Half of the responding playbacks corresponds to 20.86% of all playbacks. The cumulative probability reaches this level at about 1.75 s. The observed count is 0/1.

| Time since playback (s) | All playbacks (%) | Responding playbacks (%) |
|---|---|---|
| 1 | 10.51 | 25.20 |
| 1.5 | 17.81 | 42.69 |
| 1.75 | 20.85 | 49.99 |
| 2 | 23.49 | 56.32 |
| 60 | 41.72 | 100.00 |

The [cumulative curves](q3_latency_curves.csv) give intervals over time for all representative conditions. [Playback rows](q3_trial_responses.csv) list the earliest observed event and its time, retaining ties.

## Response intensity

The table fixes searching, 100 m, 8 penguins, and the median number of calls in the pre-playback 60 s. Each cell gives the probability of a positive outcome (%), conditional mean, and expectation per playback.

| Call | Heads-up (% / s / s) | Vocalization (% / count / count) | Approach (% / s / s) |
|---|---|---|---|
| control | 10.9／18.1／1.97 | 12.9／2.4／0.31 | 3.4／38.1／1.29 |
| flat | 37.5／20.5／7.70 | 62.7／3.3／2.08 | 7.2／38.1／2.74 |
| mod | 36.7／27.0／9.89 | 57.0／5.7／3.24 | 18.2／38.1／6.93 |
| tv | 28.2／28.1／7.95 | 70.7／3.5／2.49 | 16.8／38.1／6.41 |

The positive approach mean pools 23 recorded durations. Post-playback counts include groups already vocalizing before playback, so the probability of a positive count can differ from the probability of a vocal response.

## Reproduction and model exports

Run python run_q3.py --reference to execute Code1 in R and generate these predictions and reference comparisons. This run resampled expID 499 times with Python seed 20261127.

Column p_all in q3_behavior_combo_predictions.csv gives the eight probabilities per group playback. In q3_latency_predictions.csv, Context=standardized denotes pooled predictions. Response and intensity outputs are in q3_overall_response_predictions.csv and q3_intensity_predictions.csv. The suffixes _lo and _hi denote pointwise 95% intervals. The group playback is the unit of analysis.

## Comparison with published benchmarks

Code1 reads Data02 and builds the behavior combinations and natural/control counts. It uses the three brms models, priors, and random effects selected by the authors. Each fit used 4 chains with 20000 iterations and 5000 warmup draws per chain. Supplementary 3 uses the same experiments. The table compares posterior means and 95% credible intervals. [Full coefficients and source pages](q3_supplementary3_parameters.csv)

| Behavior | Parameter | Supplementary 3 | R fit |
|---|---|---|---|
| HeadsUp | hu_CallTypeflat | -2.03 [-2.86, -1.23] | -2.03 [-2.86, -1.24] |
| HeadsUp | scaleNpenguins | -0.31 [-0.58, -0.03] | -0.31 [-0.58, -0.03] |
| Vocal | VocalNcallsBefore | 0.18 [0.03, 0.33] | 0.18 [0.03, 0.32] |
| Approach | CallTypetv | 3.57 [0.72, 8.21] | 3.54 [0.71, 8.12] |

Using whether each 95% interval is above zero, below zero, or contains zero, 50/51 classifications agree. Classifications differ for Approach: CallTypemod. The source table rounds to two decimals. Interval endpoints near zero are sensitive to rounding and sampling variation. hu is the log-odds of a zero. A negative heads-up hu_CallTypeflat implies a higher probability of a positive duration than the control. For positive durations, scaleNpenguins measures the effect of a one-SD increase in group size. The approach model’s call main effects use the after-feeding context.

The table compares searching, flat calls, 100 m, 8 penguins, and median pre-playback calls. The R benchmark shows posterior means and 95% credible intervals. The reference model shows point estimates and paired-resampling 95% intervals. [All scenarios](q3_code1_comparison.csv)

| Event | R benchmark (%) | Question 3 reference (%) |
|---|---|---|
| ApproachYesNo = 1 | 7.9 [0.7, 24.5] | 13.4 [6.1, 21.9] |
| HeadsUpDuration > 0 | 44.0 [30.5, 58.0] | 37.5 [19.2, 53.8] |
| VocalNcalls > 0 | 54.4 [40.3, 68.0] | 62.7 [45.1, 75.6] |

Code1 uses only call type in the heads-up and vocalization hurdle terms, so for each call type their positive probabilities are constant across distances and contexts. Approach probabilities integrate over the new-experiment intercept. Differences reflect both model structure and estimation.

Supplementary 4 relates distance to signal similarity. Flat-call spectrogram correlations at 50, 100, and 150 m were 0.747, 0.558, 0.403. Using observed context weights, the corresponding 60-second heads-up probabilities were 49.0%, 41.7%, 34.0%. The acoustic measures come from the Code2 GAM checked in Question 2, and the behaviors from Data02. The two sets align by call and distance without shared playback records. [Nine acoustic and behavior comparisons](q3_supplementary4.csv)
