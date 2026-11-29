# Question 4 Results

## 1. Communication effectiveness

The Question 2 GAM estimates fidelity at distance d for the spectrogram, amplitude spectrum, and amplitude envelope. CRITIC combines them into F(d) with weights 0.275187, 0.263609, and 0.461204, reflecting their information contributions in these data.

Define the behavioral index EI as P(vocalization or approach), equal to the sum of the two marginal probabilities minus their overlap. Sum the probabilities of all Question 3 combinations that include either behavior. Heads-up alone represents attention or alertness. At the same distance, context, and group size, ΔEI is the natural-call EI minus the control EI. Context weights are 36/139 for after feeding, 65/139 for commuting, and 38/139 for searching.

## 2. Effective radius and expected number of participants

Evaluate distances from 5 to 200 m in 1 m increments. A distance qualifies when fidelity meets T and the lower 95% simultaneous distance band for ΔEI is positive. The radius is the last qualifying metre in the continuous range from the near end. The representative group has eight penguins. The table applies no additional fidelity loss. Counts at 100 m assume that half the group participates on average when a group responds. Brackets give pointwise 95% intervals.

| Call type | T=0.5 | T=0.6 | T=0.7 | Overlap across all contexts | Farthest qualifying point in overlap (T=0.5) | Group response at 100 m | Expected count at 100 m |
|---|---|---|---|---|---|---|---|
| flat | 76 m | 50 m | 26 m | 76–91 m | 76 m | 50.02% | 2.00 [1.11, 2.68] |
| mod | 148 m | 103 m | 55 m | No overlap across all three contexts | — | 49.81% | 1.99 [1.39, 2.73] |
| tv | 175 m | 133 m | 53 m | 44–110 m | 110 m | 56.52% | 2.26 [1.74, 2.81] |

The matching control group response probability at 100 m is 4.64%. Two-voice calls meet both criteria throughout the 44–110 m common range. The longer model radius extrapolates for some contexts. Searching playbacks of modulated calls included only groups of one to four, leaving no overlap across all contexts at eight penguins.

The expected count equals group size times the response probability times the average fraction participating given a response. The scenarios assume one participant, half the group on average, or the entire group. Each penguin is counted once.

| Participation for two-voice calls at 100 m | Expected count |
|---|---|
| One participant | 0.57 [0.43, 0.70] |
| Half on average | 2.26 [1.74, 2.81] |
| Entire group | 4.52 [3.48, 5.63] |

For two-voice calls at 100 m, the net behavioral gains for groups of 3, 8, and 15 are 57.83, 51.88, 46.88 percentage points, respectively. At eight penguins, the equal-context net gain is 51.20 percentage points.

## 3. Thresholds, propagation loss, and recognition

Sea-state scenarios decrease composite fidelity by 5%–20%. The evaluation threshold T sets the qualifying fidelity. To simulate reduced recognition, use a logistic recognition curve with midpoint τ and slope 20. Keep the matched control response and scale the natural-call gain by the ratio of recognition probabilities. The table illustrates two-voice calls for eight penguins at 100 m, with half participating on average.

| Scenario | T | τ | Fidelity loss | Group response probability | Expected count | Model radius |
|---|---|---|---|---|---|---|
| Baseline | 0.5 | 0.5 | 0% | 56.52% | 2.26 [1.74, 2.81] | 175 m |
| Higher evaluation threshold only | 0.7 | 0.5 | 0% | 56.52% | 2.26 [1.74, 2.81] | 53 m |
| Fidelity loss | 0.5 | 0.5 | 20% | 38.26% | 1.53 [1.18, 1.90] | 119 m |
| Higher evaluation and recognition thresholds | 0.7 | 0.7 | 0% | 20.47% | 0.82 [0.62, 1.03] | 53 m |
| Combined stress | 0.7 | 0.7 | 20% | 6.21% | 0.25 [0.14, 0.37] | — |

The no-loss behavioral intervals reuse 3,000 Question 3 coefficient resamples. Validation held out 28 natural tracks and gave a Brier score of 0.1312 for vocalization or approach. Sea state, recognition, and participation are scenario parameters. Field noise levels and actual participation require measurements.

## 4. Experimental improvements and conservation

Add independent control recordings, randomize playback order, match distances within pairs, and measure receiver distance, sound level, and background noise for each trial. Prioritize medium and large searching groups and distances beyond 110 m. Synchronize video and audio to identify vocalizing and approaching penguins, including their overlap, and estimate actual participation.

At confirmed foraging hotspots, consider piloting vessel routes that avoid aggregations and limit repeated close approaches. Record traffic, acoustic spectra, and penguin behavior for comparison with concurrent control areas. The radius can guide monitoring distances. Navigation management also requires local vessel noise, sea-state, route, and group activity data.

[Full radii](radius.csv) · [Acoustic and behavioral curves](effects.csv) · [Environmental and participation scenarios](unified_scenarios.csv) · [Question 3 model source and alignment checks](q3_model_source.json)
