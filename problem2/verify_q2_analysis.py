"""Cross-check the Question 2 model choices using the original CSVs and print the results."""

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = next(ROOT.glob("*/date/Code2_AfricanPenguins_signal_degradation.R")).parent
DISTANCE = np.array([4, 8, 16, 32, 64, 128, 256], dtype=float)
CALLS = ("flat", "mod", "tv")
LENGTHS = np.geomspace(4, 1500, 401)
EXCESS = np.linspace(0, 0.045, 91)


def load_correlations():
    by_metric = []
    for first_file in (3, 6, 9):
        by_call = []
        for file_number in range(first_file, first_file + 3):
            (path,) = DATA.glob(f"Data{file_number:02}_*.csv")
            with path.open(encoding="utf-8-sig") as source:
                header = source.readline().strip().split(",")
                assert header == [f"{d:g}m" for d in DISTANCE], path
                values = np.genfromtxt(source, delimiter=",", missing_values="NA")
            assert values.shape == (300, 7), path
            by_call.append(values)
        by_metric.append(by_call)
    return np.array(by_metric).transpose(1, 0, 2, 3)


def retention(distance, length, excess):
    inverse_ratio = (distance / length) ** 2 * np.exp(excess * (distance - length))
    return 1 / np.sqrt(1 + inverse_ratio)


def fit(means, training, groups, excess_grid):
    # Solve the three bounded least-squares amplitudes analytically for each length and decay rate.
    best_error = np.inf
    for excess in excess_grid:
        basis = retention(DISTANCE[None, training], LENGTHS[:, None], excess)
        sum_squares = np.sum(basis**2, axis=1)
        error = 0.0
        parameters = []
        for call in range(len(CALLS)):
            for metrics in groups:
                observed = means[call, metrics][:, training]
                ceilings = np.clip(observed @ basis.T / sum_squares, 0, 1)
                residuals = ceilings.T[:, :, None] * basis[:, None, :] - observed
                errors = np.sum(residuals**2, axis=(1, 2))
                index = np.argmin(errors)
                error += errors[index]
                parameters.append((call, metrics, LENGTHS[index], ceilings[:, index]))
        if error < best_error:
            best_error = error
            best = excess, parameters
    return best


def predict(model, distance):
    excess, parameters = model
    estimates = np.empty((3, 3, len(distance)))
    for call, metrics, length, ceilings in parameters:
        estimates[call, metrics] = ceilings[:, None] * retention(distance, length, excess)
    return estimates


def crossing_ranges(model, weights):
    grid = np.linspace(4, 256, 25201)
    fidelity = np.einsum("m,cmd->cd", weights, predict(model, grid))
    result = []
    for curve in fidelity:
        crossings = []
        for threshold in (0.5, 0.6, 0.7):
            if curve[0] < threshold:
                crossings.append(-np.inf)
            elif curve[-1] >= threshold:
                crossings.append(np.inf)
            else:
                crossings.append(float(np.interp(threshold, curve[::-1], grid[::-1])))
        result.append(crossings)
    return result


def main():
    values = load_correlations()
    valid = np.isfinite(values)
    assert np.all(valid == valid[:, :1])
    assert 0 < values[valid].min() < values[valid].max() < 1
    means = np.nanmean(values, axis=2)
    print("Valid correlations, minimum, and maximum", valid.sum(), values[valid].min(), values[valid].max())
    print("Valid counts by call and channel (flat, mod, tv)", valid[:, 0].sum(axis=1), sep="\n")
    print("Observed mean composite fidelity", means.mean(axis=1).round(4), sep="\n")
    print("Channel means at 256 m", means[:, :, -1].round(4), sep="\n")
    delta = means[2, :, -1] - means[1, :, -1]
    spectral_delta = np.mean(delta[:2])
    print("Envelope weight reversing the two-voice/modulated ranking at 256 m", spectral_delta / (spectral_delta - delta[2]))

    equal = np.full(3, 1 / 3)
    training = np.ones(len(DISTANCE), dtype=bool)
    for groups in (([0, 1, 2],), ([0, 1], [2])):
        for excess_grid in ([0.0], EXCESS):
            model = fit(means, training, groups, excess_grid)
            residuals = []
            fold_ranges = []
            for i in range(len(DISTANCE)):
                take = training.copy()
                take[i] = False
                fold = fit(means, take, groups, excess_grid)
                residuals.append(predict(fold, DISTANCE[i:i + 1])[:, :, 0] - means[:, :, i])
                fold_ranges.append(crossing_ranges(fold, equal))
            print("\nChannel groups", groups, "shared additional decay rate", model[0])
            print("Leave-one-distance-out RMSE", np.sqrt(np.mean(np.square(residuals))))
            print("RMSE holding out 256 m", np.sqrt(np.mean(np.square(residuals[-1]))))
            print("Distances at thresholds 0.5, 0.6, and 0.7", np.round(crossing_ranges(model, equal), 1), sep="\n")
            # Infinite values denote censoring below the nearest or at least the farthest distance.
            limits = np.array(fold_ranges, dtype=float)
            print("Leave-one-distance-out lower bounds (-inf denotes <4 m)", limits.min(axis=0).round(1), sep="\n")
            print("Leave-one-distance-out upper bounds (inf denotes ≥256 m)", limits.max(axis=0).round(1), sep="\n")


if __name__ == "__main__":
    main()
