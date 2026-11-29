# Question 2: Acoustic Fidelity and Effective Communication Range

The primary analysis fits Gaussian GAMs to the three acoustic channels for flat, modulated, and two-voice calls. CRITIC combines the channels using common weights. Effective distances are the first crossings of the 0.5, 0.6, and 0.7 fidelity thresholds. At 0.5, the estimates for the three call types are 76.1, 148.3, and 175.1 m, respectively.

## Reproduction

Run the following commands from this directory. Python requires NumPy, pandas, SciPy, and Matplotlib. Full estimation also requires R with the mgcv package. The scripts locate the shared Data02–11 directory in the project tree.

```sh
python -B run_q2.py
python -B gam_baseline/gam_fidelity.py
python -B update_q2_figures.py
```

If Rscript is outside the executable search path, pass its path to the first command using the --rscript option. To rebuild the current main figures and missing-data sensitivity table from the supplied fits, run only update_q2_figures.py.

The model comparison and validation tables retain the isotonic and signal-to-noise-ratio alternatives used to assess the primary model. They are supporting analyses. The main acoustic figure and thresholds use GAM with CRITIC weights. The missing-data stress test perturbs the fitted curve while keeping the weights fixed.

## Outputs

The English LaTeX section is in [question2_en.tex](question2_en.tex). It is intended for inclusion in the existing manuscript and uses the seven publication assets in [figures](figures).

Primary ranges and channel weights are in [gam_effective_range.csv](gam_baseline/results/gam_effective_range.csv) and [weights_comparison.csv](gam_baseline/results/weights_comparison.csv). The stored [GAM predictions](results/gam_predictions.csv) and those two tables are inputs to Question 4. Supplementary outputs include the [held-distance comparison](results/cv_scores.csv), [model and weight comparison](gam_baseline/results/model_weight_comparison.csv), and [missing-data stress test](results/gam_critic_distance_sensitivity.csv).
