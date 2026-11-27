"""Step 10 (hybrid plan, Tier 2): weekly rainfall trigger model.

Question: given a district's rainfall this week (and before it), how likely
is at least one reported landslide incident (BIPAD) in that district?

Data: trigger_weekly.csv (6 districts x 809 Monday-start weeks, 2011-2026).
Model: ONE pooled logistic regression (L2) for all districts,
class_weight="balanced", rain features log1p-transformed and standardised,
plus a 0/1 column per district (own base rate per district; the rain effect
is shared).
Extra checks: test score per district, and a transfer test (rain-only
model trained on 5 districts, tested on the 6th).
Validation: time split, train 2011-2022, test 2023-2026 (no shuffling).
The decision threshold is chosen on the TRAINING weeks only (max F1).

Variants (fixed in advance, the test set is not used to choose between them):
  monsoon_only  1 if June-September, else 0 (seasonal baseline, no rain)
  rain_core     this week's total + 3-day max + prior 30 days  <- main model
  rain_core_year rain_core + year (BIPAD reporting increases over time)
  rain_all      all 9 rain features
  rain_all_year rain_all + year

Main model choice: rain_all was planned first; rain_core was made main
(2026-11-18) because the 9 nested rain windows are collinear (coefficients
flip sign, not interpretable) and 3 features are easier to explain. Note it
also scored best on the test period, so the choice is not fully blind.

Probabilities from a class-weighted model are inflated (the model sees
"balanced" classes). Therefore the final model is also fitted WITHOUT class
weights on all weeks (p_final).

BIPAD reporting rises over time, so p_final (average of all years) is about
half the observed rate in 2024-2025. p_adjusted fixes this: the unweighted
main model + year, fitted on all weeks, predicted with year set to
REPORTING_YEAR (2025 = last complete year; reporting steady since 2024; a
later year would extrapolate the linear trend). It adjusts for REPORTING,
not for any change in hazard. p_adjusted is the probability step 11 uses.

Outputs (data/processed/):
  trigger_metrics.csv            test-period metrics per variant
  trigger_coefficients.csv       main model, standardised coefficients
  trigger_weekly_predictions.csv per-week scores, alert flag and p_final
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config

WEEKLY_FILE = config.PROCESSED / "trigger_weekly.csv"
OUT_METRICS = config.PROCESSED / "trigger_metrics.csv"
OUT_COEF = config.PROCESSED / "trigger_coefficients.csv"
OUT_PRED = config.PROCESSED / "trigger_weekly_predictions.csv"

TRAIN_END_YEAR = 2022            # train <= 2022, test >= 2023
TARGET = "any_incident"
RAIN_ALL = ["rain_total_mm", "rain_max_1d_mm", "rain_max_point_1d_mm",
            "rain_max_3d_mm", "rain_prior_7d_mm", "rain_prior_14d_mm",
            "rain_prior_30d_mm", "rain_prior_60d_mm", "rain_prior_90d_mm"]
RAIN_CORE = ["rain_total_mm", "rain_max_3d_mm", "rain_prior_30d_mm"]
# one 0/1 column per district: lets each district have its own base rate
# (BIPAD reporting and exposure differ between districts)
DIST = [f"dist_{name}" for name in config.DISTRICTS]
VARIANTS = {
    "rain_core": RAIN_CORE + DIST,
    "rain_core_no_district": RAIN_CORE,
    "rain_core_year": RAIN_CORE + DIST + ["year"],
    "rain_all": RAIN_ALL + DIST,
    "rain_all_year": RAIN_ALL + DIST + ["year"],
}


def load_weekly():
    """Weekly panel with the district dummy columns added."""
    df = pd.read_csv(WEEKLY_FILE, parse_dates=["week_start"])
    for name, col in zip(config.DISTRICTS, DIST):
        df[col] = (df["district"] == name).astype(float)
    return df
MAIN = "rain_core"
REPORTING_YEAR = 2025      # year value used for p_adjusted (see docstring)


def make_model(features, weighted=True):
    """log1p on rain columns (skewed), then standardise, then logistic."""
    rain_idx = [i for i, f in enumerate(features) if f.endswith("_mm")]

    def log_rain(X):
        X = np.array(X, dtype=float)
        X[:, rain_idx] = np.log1p(X[:, rain_idx])
        return X

    return make_pipeline(
        FunctionTransformer(log_rain),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000,
                           class_weight="balanced" if weighted else None))


def best_f1_threshold(y, score):
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def evaluate(name, y_test, s_test, threshold, prevalence_train):
    alert = s_test >= threshold
    return {
        "variant": name,
        "roc_auc": roc_auc_score(y_test, s_test),
        "pr_auc": average_precision_score(y_test, s_test),
        "threshold": threshold,
        "precision": precision_score(y_test, alert, zero_division=0),
        "recall": recall_score(y_test, alert, zero_division=0),
        "alert_weeks": int(alert.sum()),
        "hit_weeks": int((alert & (y_test == 1)).sum()),
        "incident_weeks": int(y_test.sum()),
        "test_weeks": len(y_test),
        "train_prevalence": prevalence_train,
    }


def main():
    df = load_weekly()
    train = df[df.year <= TRAIN_END_YEAR]
    test = df[df.year > TRAIN_END_YEAR]
    y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    print(f"Train {train.year.min()}-{train.year.max()}: {len(train)} "
          f"district-weeks, {y_tr.sum()} with incidents ({y_tr.mean():.1%})")
    print(f"Test  {test.year.min()}-{test.year.max()}: {len(test)} "
          f"district-weeks, {y_te.sum()} with incidents ({y_te.mean():.1%})")

    rows, models = [], {}
    # --- seasonal baseline: alert in every monsoon week
    monsoon = lambda d: d.month.between(*config.MONSOON_MONTHS).astype(float)
    rows.append(evaluate("monsoon_only", y_te, monsoon(test).to_numpy(), 1.0,
                         y_tr.mean()))
    # --- logistic variants
    for name, feats in VARIANTS.items():
        model = make_model(feats).fit(train[feats], y_tr)
        thr = best_f1_threshold(y_tr, model.predict_proba(train[feats])[:, 1])
        s_te = model.predict_proba(test[feats])[:, 1]
        rows.append(evaluate(name, y_te, s_te, thr, y_tr.mean()))
        models[name] = (model, thr)

    # --- main model, test period scored per district
    main_model, main_thr = models[MAIN]
    for name, part in test.groupby("district"):
        s = main_model.predict_proba(part[VARIANTS[MAIN]])[:, 1]
        rows.append(evaluate(f"{MAIN} | {name}", part[TARGET].to_numpy(), s,
                             main_thr, y_tr.mean()))
    # --- transfer: rain-only model trained on the other 5 districts
    #     (train years), tested on the held-out district (test years)
    for name in config.DISTRICTS:
        tr = train[train.district != name]
        te = test[test.district == name]
        m = make_model(RAIN_CORE).fit(tr[RAIN_CORE], tr[TARGET])
        thr = best_f1_threshold(tr[TARGET],
                                m.predict_proba(tr[RAIN_CORE])[:, 1])
        rows.append(evaluate(f"leave_out | {name}", te[TARGET].to_numpy(),
                             m.predict_proba(te[RAIN_CORE])[:, 1], thr,
                             tr[TARGET].mean()))

    metrics = pd.DataFrame(rows)
    metrics["test_prevalence"] = y_te.mean()
    metrics.to_csv(OUT_METRICS, index=False)
    print(f"\nTest 2023-2026 (PR-AUC of a random guess = "
          f"{y_te.mean():.3f}; thresholds chosen on training weeks):")
    show = ["variant", "roc_auc", "pr_auc", "precision", "recall",
            "alert_weeks", "hit_weeks", "incident_weeks"]
    print(metrics[show].round(3).to_string(index=False))

    # --- main model: coefficients (refit on all weeks)
    feats = VARIANTS[MAIN]
    y_all = df[TARGET].to_numpy()
    final_w = make_model(feats).fit(df[feats], y_all)
    thr_all = best_f1_threshold(y_all, final_w.predict_proba(df[feats])[:, 1])
    final_p = make_model(feats, weighted=False).fit(df[feats], y_all)
    coef = pd.DataFrame({
        "feature": feats,
        "coef_std_weighted": final_w[-1].coef_[0],
        "coef_std_unweighted": final_p[-1].coef_[0],
    })
    coef["odds_ratio_per_sd"] = np.exp(coef.coef_std_unweighted)
    coef.to_csv(OUT_COEF, index=False)
    print(f"\nMain model ({MAIN}) fitted on all weeks, standardised "
          "coefficients (log1p rain):")
    print(coef.round(3).to_string(index=False))

    # --- reporting-adjusted probability: main + year, year fixed
    feats_y = feats + ["year"]
    final_y = make_model(feats_y, weighted=False).fit(df[feats_y], y_all)
    p_adjusted = final_y.predict_proba(
        df[feats_y].assign(year=REPORTING_YEAR))[:, 1]

    # --- per-week predictions
    eval_model, eval_thr = models[MAIN]
    p_final = final_p.predict_proba(df[feats])[:, 1]
    pred = pd.DataFrame({
        "district": df.district,
        "week_start": df.week_start.dt.date,
        "year": df.year, "month": df.month,
        "split": np.where(df.year <= TRAIN_END_YEAR, "train", "test"),
        "rain_total_mm": df.rain_total_mm,
        "incidents": df.incidents, TARGET: y_all,
        # train-only model: honest out-of-sample score for test weeks
        "score_eval": eval_model.predict_proba(df[feats])[:, 1],
        "alert_eval": (eval_model.predict_proba(df[feats])[:, 1]
                       >= eval_thr).astype(int),
        # all-weeks, unweighted model: probability for step 11
        "p_final": p_final,
        # all-weeks, unweighted, year fixed at REPORTING_YEAR: for step 11
        "p_adjusted": p_adjusted,
    })
    pred.to_csv(OUT_PRED, index=False)
    print(f"\nYearly mean probability vs observed share of incident weeks "
          f"(p_adjusted uses year={REPORTING_YEAR}):")
    print(pred.groupby("year")[[TARGET, "p_final", "p_adjusted"]].mean()
          .rename(columns={TARGET: "observed"}).round(3).T.to_string())
    print("\nBy district (all weeks):")
    print(pred.groupby("district")[[TARGET, "p_final", "p_adjusted"]].mean()
          .rename(columns={TARGET: "observed"}).round(3).to_string())
    print(f"\np_final (unweighted, all weeks): mean {p_final.mean():.3f} vs "
          f"observed rate {y_all.mean():.3f}; Brier "
          f"{brier_score_loss(y_all, p_final):.4f}")
    print(f"Weighted all-weeks alert threshold (max F1): {thr_all:.3f}")
    print(f"\nSaved {OUT_METRICS.name}, {OUT_COEF.name}, {OUT_PRED.name} "
          f"to {config.PROCESSED}")


if __name__ == "__main__":
    main()
