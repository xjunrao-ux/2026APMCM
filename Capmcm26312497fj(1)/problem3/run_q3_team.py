"""Run the teammate's Q3 model, export coherent latencies and supply Q4."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit

from run_q3 import DATA, publish_results, staged_results, support
from supplements import acoustic_comparison, analysis_data, model_comparisons, run_code1

HERE = Path(__file__).resolve().parent
TEAM = HERE / "teammate_final"
OUT = HERE / "team_results"
sys.path.insert(0, str(TEAM / "_q3_analysis"))

import q3_merged as team
from q3_latency_model import conditional_cdf

ENDPOINTS = [*team.BEHAVIORS, "Any"]
COMBINATIONS = ["000", *team.COMBOS[1:]]
KEYS = ["CallType", "Distance", "Context", "Npenguins"]
HORIZONS = np.array([0, .5, 1, 1.5, 1.75, 2, 5, 10, 15, 30, 45, 60])
COMMUNICATION = team.INDICATORS[:, 1:].any(axis=1)


def behavior_design(grid, selection):
    calls = grid.CallType.map(dict(zip(team.CALLS, range(len(team.CALLS))))).to_numpy()
    contexts = grid.Context.map(dict(zip(team.CONTEXTS, range(len(team.CONTEXTS))))).to_numpy()
    return [team.features(calls, contexts, grid.Distance.to_numpy(), grid.Npenguins.to_numpy(),
                          candidate["structure"]) for candidate in selection]


def write_csv(output, name, frame):
    frame.to_csv(output / (name + ".csv"), index=False, encoding="utf-8-sig",
                 float_format="%.10g")


def write_json(output, name, data):
    (output / (name + ".json")).write_text(
        json.dumps(data, default=team.serialize, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def interval(point, samples):
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return np.stack([point, lo, hi], axis=-1)


def cumulative(probabilities, mu, sigma, seconds, shared_percentile=False):
    """Within each final combination, compute the first time from the member CDFs."""
    local = conditional_cdf(np.asarray(seconds)[..., None], mu[:, None, :], sigma)
    marginal = (probabilities @ team.INDICATORS)[:, None, :] * local
    members = local[:, :, None, :] * team.INDICATORS
    within_combo = members.max(axis=-1) if shared_percentile else 1 - (1 - members).prod(axis=-1)
    any_event = (probabilities[:, None, :] * within_combo).sum(axis=-1)
    return np.concatenate([marginal, any_event[..., None]], axis=-1)


def context_mean(values):
    return np.einsum("ic...,c->i...", values.reshape(-1, 3, *values.shape[1:]), team.CONTEXT_WEIGHT)


def first_median(probabilities, mu, sigma, shared_percentile=False):
    half_event = context_mean(1 - probabilities[:, 0]) / 2
    low = np.zeros_like(half_event)
    high = low + team.W
    for _ in range(26):
        mid = (low + high) / 2
        cdf = cumulative(probabilities, mu, sigma, np.repeat(mid, 3)[:, None], shared_percentile)
        below = context_mean(cdf[:, 0, -1]) < half_event
        low, high = np.where(below, mid, low), np.where(below, high, mid)
    median = (low + high) / 2
    check = cumulative(probabilities, mu, sigma, np.repeat(median, 3)[:, None], shared_percentile)
    np.testing.assert_allclose(context_mean(check[:, 0, -1]), half_event, atol=4e-7)
    return median


class Predictions:
    def __init__(self):
        self.fits = []
        self.cells = []
        self.positive = []
        self.curves = []
        self.any_time = []
        self.any_rmst = []
        nodes, self.integration_weights = np.polynomial.legendre.leggauss(48)
        self.integration_times = (1 + nodes) * team.W / 2

    def capture(self, selection, occurrence, timings, strength, size, baseline):
        if not self.fits:
            _, _, scenario, time_x = team.prepare_grids(selection, size)
            self.scenario = [x.reshape(-1, x.shape[-1]) for x in scenario]
            self.time_x = time_x.reshape(-1, time_x.shape[-1])
            self.strength_x = self.time_x[:, :8]
            self.voice_x = np.column_stack([
                self.strength_x, np.full(len(self.strength_x), np.log1p(baseline)),
            ])
        probabilities = team.mix_predict(self.scenario, occurrence)
        self.fits.append(occurrence)
        self.cells.append(probabilities)
        self.positive.append(np.column_stack([
            expit(self.strength_x @ strength[0][0]),
            expit(self.voice_x @ strength[1][0]),
            probabilities @ team.INDICATORS[:, 2],
        ]))
        parameters = [team.time_parameters(self.time_x[:, cols], beta) for cols, beta in timings[:3]]
        mu = np.column_stack([pair[0] for pair in parameters])
        sigma = np.array([pair[1] for pair in parameters])
        curves = cumulative(probabilities, mu, sigma, HORIZONS)
        self.curves.append(np.concatenate([curves, context_mean(curves)], axis=0))
        self.any_time.append(first_median(probabilities, mu, sigma))
        integral = context_mean(cumulative(probabilities, mu, sigma, self.integration_times))[:, :, -1]
        self.any_rmst.append(team.W * (1 - (integral @ self.integration_weights) / 2))
        if len(self.fits) == 1:
            self.shared_median = first_median(probabilities, mu, sigma, shared_percentile=True)

    def behavior(self, output, grid, result, source_hash):
        write_json(output, "behavior_spec", {
            "source": "teammate_consolidated", "data02_sha256": source_hash,
            "selection": result["occurrence_selection"], "bootstrap": result["repeats"],
        })
        beta, gamma = self.fits[0]
        boot_beta, boot_gamma = zip(*self.fits[1:])
        np.savez_compressed(output / "behavior_fits.npz", gate=beta, classes=gamma,
                            boot_gate=boot_beta, boot_classes=boot_gamma)
        q4_check = team.mix_predict(behavior_design(grid, result["occurrence_selection"]), (beta, gamma))
        np.testing.assert_allclose(q4_check, self.cells[0], atol=1e-12)
        table = grid.merge(pd.DataFrame({"combo": COMBINATIONS}), how="cross")
        table[["p_all", "p_all_lo", "p_all_hi"]] = interval(q4_check, self.cells[1:]).reshape(-1, 3)
        write_csv(output, "q3_behavior_combo_predictions", table)

    def latency(self, output, grid, d, result):
        standardized = grid.drop_duplicates(["CallType", "Distance"]).assign(Context="standardized")
        events = pd.DataFrame({"behavior": ENDPOINTS})
        meta = pd.concat([grid, standardized], ignore_index=True)
        probability = np.stack(self.curves)
        assert np.all(np.diff(probability, axis=-2) >= -1e-12)
        assert np.all(probability[..., 3] >= probability[..., :3].max(axis=-1) - 1e-12)
        assert np.all(probability[..., 3] <= probability[..., :3].sum(axis=-1) + 1e-12)
        endpoints = np.column_stack([team.INDICATORS, np.arange(8) > 0])
        windows = np.asarray(self.cells) @ endpoints
        expected = np.concatenate([windows, np.stack([context_mean(x) for x in windows])], axis=1)
        np.testing.assert_allclose(probability[:, :, -1, :], expected, atol=1e-12)
        np.testing.assert_allclose(
            probability[0, -len(standardized):, -1, :], result["estimates"]["scenario_p"][:, :, 0], atol=1e-12,
        )
        table = meta.merge(pd.DataFrame({"time_s": HORIZONS}), how="cross").merge(events, how="cross")
        table[["p_event_by_t", "p_event_by_t_lo", "p_event_by_t_hi"]] = interval(
            probability[0], probability[1:]
        ).reshape(-1, 3)
        write_csv(output, "q3_latency_curves", table)

        reps = support(d, standardized.merge(events, how="cross"))
        estimates = result["estimates"]
        reps[["p_event_60", "p_event_60_lo", "p_event_60_hi"]] = estimates["scenario_p"].reshape(-1, 3)
        median = estimates["scenario_median"].copy()
        rmst = estimates["scenario_rmst"].copy()
        median[:, -1] = interval(self.any_time[0], self.any_time[1:])
        rmst[:, -1] = interval(self.any_rmst[0], self.any_rmst[1:])
        median_cols = ["median_if_event_s", "median_if_event_s_lo", "median_if_event_s_hi"]
        reps[median_cols] = median.reshape(-1, 3)
        reps[["rmst_60_s", "rmst_60_s_lo", "rmst_60_s_hi"]] = rmst.reshape(-1, 3)
        reps.loc[reps.behavior.eq("Any"), "median_shared_percentile_s"] = self.shared_median
        statuses = [row["response"][h]["status"] for row in result["scenarios"] for h in ENDPOINTS]
        reps["support_status"] = statuses
        reps["observed_status"] = reps.support_status.map({
            "exact_observed": "Response observed with exactly 8 penguins", "no_response_exact": "No response with exactly 8 penguins",
            "no_response_at_distance": "No response at this distance", "prediction_only": "No playback with exactly 8 penguins",
        })
        reps.loc[reps.events_in_call_context_all_distances.eq(0), median_cols] = np.nan
        reps["median_main_s"] = reps.median_if_event_s.mask(reps.support_status.str.startswith("no_response"))
        write_csv(output, "q3_latency_predictions", reps)
        return reps

    def supplements(self, output, grid, latency, q2_results):
        positive = interval(self.positive[0], self.positive[1:])
        measures = pd.DataFrame({"measure": ["HeadsUpDuration", "VocalNcalls"]})
        intensity = grid.merge(measures, how="cross")
        intensity[["p_positive", "p_positive_lo", "p_positive_hi"]] = positive[:, :2].reshape(-1, 3)
        approach = grid.assign(behavior="Approach")
        approach[["p_event_60", "p_event_60_lo", "p_event_60_hi"]] = positive[:, 2]
        parameters, comparisons = model_comparisons(DATA, output, intensity, approach)
        acoustic = acoustic_comparison(HERE.parent, latency, q2_results)
        assert (len(parameters), len(comparisons), len(acoustic)) == (51, 108, 9)
        write_csv(output, "q3_supplementary3_parameters", parameters)
        write_csv(output, "q3_code1_comparison", comparisons)
        write_csv(output, "q3_supplementary4", acoustic)


def exported_contrasts(output, result):
    estimates = result["estimates"]
    for key, levels, columns, filename in [
        ("what_changes", [result["factor_labels"], result["factor_groups"], result["response_labels"]],
         ["comparison", "group", "behavior"], "q3_factor_effects"),
        ("context_gaps", [team.CONTEXTS, result["response_labels"]],
         ["Context", "behavior"], "q3_context_contrasts"),
        ("response_contrasts", [result["contrast_labels"], result["response_labels"]],
         ["contrast", "behavior"], "q3_response_contrasts"),
        ("combo_contrasts", [result["contrast_labels"], COMBINATIONS],
         ["contrast", "combo"], "q3_combo_contrasts"),
    ]:
        table = pd.MultiIndex.from_product(levels, names=columns).to_frame(index=False)
        table[["difference", "sim_lo", "sim_hi"]] = estimates[key].reshape(-1, 3)
        write_csv(output, filename, table)

    combos = pd.MultiIndex.from_product([team.CALLS, COMBINATIONS], names=["CallType", "combo"]).to_frame(index=False)
    combos[["probability", "lo", "hi"]] = estimates["standardized_combos"].reshape(-1, 3)
    write_csv(output, "q3_standardized_combos", combos)

    intensity = pd.DataFrame([(team.CALLS[c], d) for c, d in team.CONDITIONS], columns=["CallType", "Distance"])
    intensity = intensity.merge(pd.DataFrame({"measure": ["HeadsUpDuration", "VocalNcalls", "ApproachDuration"]}), how="cross")
    for i, col in enumerate(("p_positive", "mean_if_positive", "expected_all")):
        intensity[[col, col + "_lo", col + "_hi"]] = estimates["strength"][:, :, i].reshape(-1, 3)
    unsupported = intensity.CallType.eq("control") & intensity.measure.eq("ApproachDuration")
    intensity.loc[unsupported, intensity.columns[6:]] = np.nan
    write_csv(output, "q3_standardized_intensity", intensity)


def export_holdouts(output, d):
    natural = d.loc[d.Type.eq("call")].set_index("expID")
    labels = d.expID.map(natural.CallType + "/" + natural.PlaybackTrack)
    records = []
    for fold, held in enumerate(team.HELD_OUT):
        keep = np.ones(len(d), dtype=bool)
        keep[held] = False
        selection, specs, _ = team.select_occurrence(keep)
        coefficients = team.fit_occurrence(keep.astype(float), specs)
        probabilities = team.mix_predict([x[held] for x, _ in specs], coefficients)
        record = d.iloc[held][["expID", "Type"]].assign(
            fold=fold, held_out_track=labels.iloc[held].to_numpy(),
            observed_response=d.ResponseYesNo.iloc[held].to_numpy(),
            overall_probability=1-probabilities[:, 0], predicted_EI=probabilities[:, COMMUNICATION].sum(axis=1),
            gate_structure=selection[0]["structure"], gate_sd_scale=selection[0]["scale"],
            combo_structure=selection[1]["structure"], combo_sd_scale=selection[1]["scale"],
        )
        assert record.held_out_track.nunique() == 1
        records.append(record)
        if (fold + 1) % 7 == 0:
            print(f"Completed {fold + 1}/{len(team.HELD_OUT)} nested track holdouts", flush=True)
    held_out = pd.concat(records, ignore_index=True)
    assert len(held_out) == len(d) and not held_out.duplicated(["expID", "Type"]).any()
    assert held_out.groupby("expID").fold.nunique().eq(1).all()
    write_csv(output, "grouped_oof", held_out)


def main(repeats, rscript=None, stan_profile="published", q2_results=None):
    for f in (DATA, DATA.with_name("Code1_AfricanPenguins_playbacks_analyses.R")):
        if f.read_bytes() != (TEAM / "problem_materials/date" / f.name).read_bytes():
            raise ValueError(f"Team and workspace copies differ: {f.name}")
    with staged_results(OUT, ".q3-team-") as work:
        run_code1(DATA, work, "prepare", rscript, stan_profile)
        d = analysis_data(DATA, work).sort_values(["expID", "Type"]).reset_index(drop=True)
        np.testing.assert_array_equal(d.code, team.YCODE)
        pd.testing.assert_frame_equal(d[team.DATA.columns], team.DATA, check_dtype=False)
        d["AnyYesNo"] = d.ResponseYesNo
        d["AnyLatency"] = pd.concat(
            [d[h + "Latency"].where(d[h + "YesNo"].eq(1)) for h in team.BEHAVIORS], axis=1
        ).min(axis=1)
        predictions = Predictions()
        result = team.calculate(repeats, TEAM / "references/code1_reference.zip", capture=predictions.capture)
        grid = pd.DataFrame([(team.CALLS[c], distance, context, result["group_size"])
                             for c, distance in team.CONDITIONS for context in team.CONTEXTS], columns=KEYS)
        predictions.behavior(work, grid, result, sha256(DATA.read_bytes()).hexdigest())
        exported_contrasts(work, result)
        latency = predictions.latency(work, grid, d, result)
        run_code1(DATA, work, "fit", rscript, stan_profile)
        predictions.supplements(work, grid, latency, q2_results)
        export_holdouts(work, d)
        from team_report import write_report
        write_report(work, result)
        publish_results(work, OUT)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=3000)
    parser.add_argument("--rscript", help="Rscript executable, also configurable with RSCRIPT")
    parser.add_argument("--stan-profile", choices=("short", "published"), default="published",
                        help="4 chains: 2000/1000 or the published 20000/5000 iterations/warmup")
    parser.add_argument("--q2-results", type=Path,
                        help="Directory containing the Code2 GAM and Supplementary 4 check CSVs")
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("At least two resamples are required")
    main(args.bootstrap, args.rscript, args.stan_profile, args.q2_results)


if __name__ == "__main__":
    cli()
