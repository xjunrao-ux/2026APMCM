"""Verify the paper's target cascade and tabulate fixed-threshold sensitivity."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from classification import existing
from common import GROUPS, ROOT, save_table
from inputs import load_acoustics

SECTION = "02_classification"
FEATURES = ["Fpeak", *existing.PULSE_TERMS]
MODEL = "Fpeak_pulse_full"
THRESHOLDS = (0.08, 0.10, 0.12, 0.125, 0.13, 0.15, 0.20, 0.35, 0.50, 0.65)


def fit_and_score(training, testing):
    center = training.PulseRate.mean()
    design = existing.design(training, center)[FEATURES]
    model = existing.logistic().fit(design, training.CallType)
    if testing is None:
        return center, model
    test_design = existing.design(testing, center)[FEATURES]
    return model.predict_proba(test_design)[:, 1]


def threshold_table(oof):
    third = oof.stage.eq(3)
    truth = oof.CallType
    records = []
    for name in (MODEL, "blank6_stack"):
        scores = oof.loc[third, f"{name}_score_mod"]
        for threshold in THRESHOLDS:
            predicted = oof.rules.copy()
            predicted.loc[third] = np.where(scores > threshold, "mod", "flat")
            recovered = int((third & truth.eq("mod") & predicted.eq("mod")).sum())
            false_positive = int((third & truth.eq("flat") & predicted.eq("mod")).sum())
            records.append({
                "model": name, "threshold": threshold,
                "blank_mod_recovered": recovered, "flat_false_positives": false_positive,
                "stage3_correct": int(predicted[third].eq(truth[third]).sum()),
                "stage3_balanced_accuracy": (recovered / 6 + (44 - false_positive) / 44) / 2,
                "cascade_correct": int(predicted.eq(truth).sum()),
                "cascade_macro_f1": f1_score(truth, predicted, average="macro"),
            })
    return pd.DataFrame(records)


def main():
    rows = load_acoustics().set_index("source_row")
    oof = pd.read_csv(ROOT / SECTION / "tables/classification_oof.csv").set_index("source_row")
    stage = existing.route(rows)
    pd.testing.assert_series_equal(stage, oof.stage, check_names=False)
    assert rows.Fpeak.eq(oof.Fpeak).all()

    eligible = rows[stage.ne(1)]
    recomputed = pd.Series(index=eligible.index, dtype=float)
    for train, test in existing.grouped_folds(eligible):
        testing = eligible.iloc[test]
        recomputed.loc[testing.index] = fit_and_score(eligible.iloc[train], testing)
    np.testing.assert_allclose(recomputed, oof.loc[eligible.index, f"{MODEL}_score_mod"], atol=1e-10)

    third = stage.eq(3)
    y = rows.CallType
    predicted = oof[MODEL]
    matrix = confusion_matrix(y, predicted, labels=GROUPS)
    expected = np.diag([44, 34, 24])
    expected[1, 0] = 6
    np.testing.assert_array_equal(matrix, expected)
    save_table(pd.DataFrame(matrix, columns=GROUPS).assign(actual=GROUPS)[["actual", *GROUPS]],
               SECTION, "paper_model_confusion.csv")
    thresholds = threshold_table(oof)
    save_table(thresholds, SECTION, "paper_threshold_sensitivity.csv")

    pulse_first = np.where(rows.PulseRate.notna(), "mod",
                           np.where(rows.F02.notna(), "tv", predicted))
    order = pd.DataFrame([{
        "rule_order": name,
        "correct": int(y.eq(labels).sum()),
        "tv_correct": int((y.eq("tv") & y.eq(labels)).sum()),
        "tv_misclassified_as_mod": int((y.eq("tv") & (labels == "mod")).sum()),
    } for name, labels in (("F02_then_PulseRate", predicted), ("PulseRate_then_F02", pulse_first))])
    save_table(order, SECTION, "paper_rule_order_sensitivity.csv")

    center, model = fit_and_score(eligible, None)
    scaler, logistic = model.steps[0][1], model.steps[1][1]
    original_coefficients = logistic.coef_[0] / scaler.scale_
    original_intercept = logistic.intercept_[0] - original_coefficients @ scaler.mean_
    fit = pd.DataFrame({"term": ["intercept", *FEATURES],
                        "coefficient_original_scale": [original_intercept, *original_coefficients],
                        "coefficient_standardized_scale": [logistic.intercept_[0], *logistic.coef_[0]],
                        "training_observed_pulse_center": center})
    save_table(fit, SECTION, "paper_model_refit_coefficients.csv")

    auc = pd.DataFrame([{
        "model": name, "scope": scope, "n": len(indices),
        "auc": roc_auc_score(y.loc[indices].eq("mod"), oof.loc[indices, f"{name}_score_mod"]),
    } for name, scope, indices in (
        (MODEL, "flat_mod_84", eligible.index),
        (MODEL, "actual_stage3_50", rows.index[third]),
        ("blank6_stack", "actual_stage3_50", rows.index[third]),
    )])
    save_table(auc, SECTION, "paper_model_auc.csv")
    print(auc.to_string(index=False))
    print(thresholds.to_string(index=False))
    print(fit.to_string(index=False))


if __name__ == "__main__":
    main()
