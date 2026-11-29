# Grouped validation, intervals, and model scope

The outer five folds hold out whole experiments. A separate five-fold split within each training set selects the overall response structure and positive call-count family. All 278 rows have out-of-fold predictions and the 139 pairs stay intact. The overall response Brier score is 0.159, AUC is 0.828, and mean combination log loss is 1.108. See grouped_oof.csv for selections. Independent experiments are needed to evaluate external performance.

| Overall response prediction bin | Count | Mean prediction | Observed rate |
|---|---|---|---|
| 1 | 56 | 0.077 | 0.107 |
| 2 | 55 | 0.148 | 0.164 |
| 3 | 56 | 0.280 | 0.268 |
| 4 | 55 | 0.535 | 0.564 |
| 5 | 56 | 0.854 | 0.839 |

## Model selection and sensitivity

| Endpoint | Candidate structure | Out-of-fold mean negative log-likelihood ↓ |
|---|---|---|
| count | nb | 2.2219 |
| count | poisson | 2.6311 |
| overall | additive | 0.5117 |
| overall | full_interaction | 0.4860 |
| overall | pooled_interaction | 0.4972 |
| overall | quadratic | 0.4995 |

The selected overall structure is full_interaction, fitted with working-independence marginal logistic regression and paired resampling. A weak ridge penalty mitigates near separation. The random-intercept logistic comparison uses 24-point Gauss–Hermite quadrature and experiment-intercept SD 1.093. Its integrated probabilities for control, flat, mod, and tv were 0.143, 0.596, 0.610, 0.679. With one control track, the intervals are conditional on the stimuli used.

The conditional combination model is seven-category ridge multinomial logistic regression. It shares a natural-call effect with one tenth of the slope penalty. The control and equal-weight natural reference designs add 0.25 pseudo-counts per category. The default remaining penalty is 2. Sensitivity outputs use 1 and 4 and also code events from nonmissing latency. Marginal behavior probabilities sum corresponding combination probabilities. Pointwise percentile intervals resample 139 whole expIDs after fixing the target covariates, selected model, and context weights. Shrinkage affects rare combinations.

| Behavior | Latency model | Out-of-fold negative log-likelihood ↓ |
|---|---|---|
| Approach | lognormal | 0.5794 |
| Approach | weibull | 0.5933 |
| Approach | window_two_part | 0.5021 |
| HeadsUp | lognormal | 1.1536 |
| HeadsUp | weibull | 1.1656 |
| HeadsUp | window_two_part | 0.9750 |
| Vocal | lognormal | 1.3138 |
| Vocal | weibull | 1.3580 |
| Vocal | window_two_part | 1.1094 |

All three latency models use the same window, immediate-event interval, and folds. The Weibull and lognormal AFT comparisons right-censor unobserved events. The reference survival function is S(t)=1−p·F(t)/F(60), where p is 60-second occurrence and F the lognormal CDF. The likelihood is 1−p for no response, p·f(t)/F(60) for an observed response, and p·F(0.5)/F(60) for a zero-second record. Approach times are pooled. RMST is 60(1−p)+p·E[T | T≤60]. The time model applies within 0–60 s.

| Behavior | 5 s Brier | 15 s Brier | 60 s Brier | Positive intensity observed/predicted | Mean intensity observed/predicted | Intensity MAE |
|---|---|---|---|---|---|---|
| HeadsUp | 0.149 | 0.156 | 0.156 | 0.245／0.241 | 5.86／5.85 | 7.27 |
| Vocal | 0.125 | 0.124 | 0.126 | 0.306／0.302 | 1.15／1.03 | 1.08 |
| Approach | 0.027 | 0.060 | 0.071 | 0.083／0.077 | 3.15／2.95 | 5.38 |

The Code1 benchmarks refit the three selected R models. Rhat and ESS summarize fixed effects, random-intercept SDs, and negative binomial shape. Divergence and tree-depth counts cover all post-warmup draws. The positive vocal count uses nb. The log(1+x) pre-playback count enters both the positive probability and count models.

| R benchmark | Max Rhat | Min bulk ESS | Min tail ESS | Divergences | At tree-depth limit |
|---|---|---|---|---|---|
| HeadsUp | 1.001 | 3261 | 5092 | 0 | 0 |
| Vocal | 1.000 | 10640 | 22147 | 0 | 0 |
| Approach | 1.001 | 4788 | 8304 | 0 | 0 |

As a benchmark, fit the count family from the source study to positive heads-up durations. For 68 positive observations, the out-of-fold MAEs were 13.21 s for a zero-truncated negative binomial and 12.74 s for the bounded mean model. The main table uses the bounded mean to respect the observation window.

All primary fits, five-fold fits, and 499 paired resamples require successful optimization. Export checks cover combination totals, conditional totals, event complements, intensity product identities, and latency bounds. Results apply to group playbacks.

For held-out responding playbacks, compare the conditional median with the observed onset. Treat zero-second events as intervals covering the first half-second, and measure distance to that interval. The Brier scores above assess occurrence within the window.

| Behavior | Held-out observed events | Mean absolute time error (s) | Median absolute time error (s) |
|---|---|---|---|
| HeadsUp | 68 | 1.39 | 1.01 |
| Vocal | 81 | 3.07 | 1.70 |
| Approach | 23 | 5.32 | 4.42 |
