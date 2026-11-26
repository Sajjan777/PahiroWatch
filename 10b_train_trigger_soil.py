"""Step 10b (soil variant): weekly trigger model with ERA5-Land soil moisture.

Same data split, scaling, class weights and threshold rule as
10_train_trigger.py; make_model, best_f1_threshold and evaluate are imported
from 10 unchanged. Train 2011-2022, test 2023-2026, threshold = max F1 on
TRAINING weeks, no shuffling across time.

Variants (fixed in advance, not chosen on the test period):
  monsoon_only      seasonal baseline (as in 10)
  rain_core         main model, re-run as a reproducibility check
                    (must give test ROC-AUC 0.833)
  a_core_plus_sm    rain_core + sm_root_before_week
  b_core_sm_for_30d rain_core with rain_prior_30d_mm replaced by
                    sm_root_before_week
  c_sm_only         sm_root_before_week + district terms
sm_root_before_week = ERA5-Land root-zone (0-100 cm) moisture on the Sunday
before the week (known before the week starts). sm_root_week_mean is NOT used
as a predictor (partly caused by that week's rain); only its correlations are
reported.

Soil moisture is not log-transformed (only *_mm columns are, as in 10); it is
standardised like every other column.

Odds ratios follow 10's convention: unweighted fit on all weeks, per SD.

Outputs (data/processed/):
  trigger_metrics_soil.csv       test metrics per variant and per district
  trigger_coefficients_soil.csv  odds ratios per SD, every variant
  soil_comparison.csv            Tier 1 + Tier 2 comparison (needs 09b output)
"""
import importlib

import numpy as np
import pandas as pd

import config

t10 = importlib.import_module("10_train_trigger")

WEEKLY_SOIL = config.PROCESSED / "trigger_weekly_soil.csv"
OUT_METRICS = config.PROCESSED / "trigger_metrics_soil.csv"
OUT_COEF = config.PROCESSED / "trigger_coefficients_soil.csv"
SUS_METRICS_SOIL = config.PROCESSED / "susceptibility_cv_metrics_soil.csv"
OUT_COMPARISON = config.PROCESSED / "soil_comparison.csv"

SM = "sm_root_before_week"
CORE, DIST, TARGET = t10.RAIN_CORE, t10.DIST, t10.TARGET
VARIANTS = {
    "rain_core": CORE + DIST,
    "a_core_plus_sm": CORE + [SM] + DIST,
    "b_core_sm_for_30d": [f for f in CORE if f != "rain_prior_30d_mm"]
                         + [SM] + DIST,
    "c_sm_only": [SM] + DIST,
}


def load_weekly():
    """As 10.load_weekly(), but from the soil table."""
    df = pd.read_csv(WEEKLY_SOIL, parse_dates=["week_start"])
    for name, col in zip(config.DISTRICTS, DIST):
        df[col] = (df["district"] == name).astype(float)
    return df


def tier2(df):
    train = df[df.year <= t10.TRAIN_END_YEAR]
    test = df[df.year > t10.TRAIN_END_YEAR]
    y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    print(f"Train {len(train)} district-weeks ({y_tr.mean():.1%} incident), "
          f"test {len(test)} ({y_te.mean():.1%})")

    rows, coefs = [], []
    monsoon = test.month.between(*config.MONSOON_MONTHS).astype(float)
    rows.append(t10.evaluate("monsoon_only", y_te, monsoon.to_numpy(), 1.0,
                             y_tr.mean()))
    for name, part in test.groupby("district"):
        m = part.month.between(*config.MONSOON_MONTHS).astype(float)
        rows.append(t10.evaluate(f"monsoon_only | {name}",
                                 part[TARGET].to_numpy(), m.to_numpy(), 1.0,
                                 y_tr.mean()))

    y_all = df[TARGET].to_numpy()
    for name, feats in VARIANTS.items():
        model = t10.make_model(feats).fit(train[feats], y_tr)
        thr = t10.best_f1_threshold(
            y_tr, model.predict_proba(train[feats])[:, 1])
        rows.append(t10.evaluate(name, y_te,
                                 model.predict_proba(test[feats])[:, 1],
                                 thr, y_tr.mean()))
        for d, part in test.groupby("district"):
            rows.append(t10.evaluate(
                f"{name} | {d}", part[TARGET].to_numpy(),
                model.predict_proba(part[feats])[:, 1], thr, y_tr.mean()))
        # odds ratios: unweighted, all weeks (10's convention)
        final = t10.make_model(feats, weighted=False).fit(df[feats], y_all)
        coefs.append(pd.DataFrame({
            "variant": name, "feature": feats,
            "coef_std_unweighted": final[-1].coef_[0],
            "odds_ratio_per_sd": np.exp(final[-1].coef_[0])}))

    metrics = pd.DataFrame(rows)
    metrics["test_prevalence"] = y_te.mean()
    return metrics, pd.concat(coefs, ignore_index=True)


def comparison(t2, coefs):
    """One wide table: a row per variant, columns per metric (blank where a
    metric does not apply to that tier)."""
    out = []
    if SUS_METRICS_SOIL.exists():
        sm = pd.read_csv(SUS_METRICS_SOIL)
        for v, part in sm.groupby("variant", sort=False):
            get = part.set_index(["cv", "fold"])["auc"]
            row = {"tier": "1 where (susceptibility)", "variant": v,
                   "spatial_cv_auc": get["spatial_groupkfold", "mean"],
                   "spatial_cv_auc_sd": get["spatial_groupkfold", "std"],
                   "random_cv_auc": get["random_kfold", "mean"],
                   "spatial_no2015_auc": get["spatial_no2015", "mean"],
                   "lodo_auc_mean": get["leave_one_district_out", "mean"],
                   "lodo_auc_sd": get["leave_one_district_out", "std"]}
            for d in sorted(config.DISTRICTS):
                row[f"lodo_auc_{d}"] = get["leave_one_district_out", d]
            for k in (10, 20, 30):
                row[f"capture_top{k}pct"] = get["spatial_groupkfold",
                                                f"capture_top{k}pct"]
            out.append(row)
    else:
        print(f"{SUS_METRICS_SOIL.name} not found: Tier 1 rows left out")

    main_rows = t2[~t2.variant.str.contains(r"\|")].set_index("variant")
    for v in ["monsoon_only"] + list(VARIANTS):
        r = main_rows.loc[v]
        row = {"tier": "2 when (weekly trigger)", "variant": v,
               "test_roc_auc": r.roc_auc, "test_pr_auc": r.pr_auc,
               "test_precision": r.precision, "test_recall": r.recall,
               "alert_weeks": r.alert_weeks, "hit_weeks": r.hit_weeks}
        for d in sorted(config.DISTRICTS):
            row[f"test_pr_auc_{d}"] = t2.set_index("variant").loc[
                f"{v} | {d}", "pr_auc"]
        c = coefs[coefs.variant == v].set_index("feature")["odds_ratio_per_sd"]
        for f in CORE + [SM]:
            row[f"or_{f}"] = c.get(f, np.nan)
        out.append(row)
    return pd.DataFrame(out)


def main():
    df = load_weekly()
    r = df[SM].corr(df["rain_prior_30d_mm"])
    print(f"Correlation {SM} vs rain_prior_30d_mm: {r:.2f}")
    for col in ("rain_total_mm", "rain_prior_30d_mm", SM):
        print(f"Correlation sm_root_week_mean vs {col}: "
              f"{df['sm_root_week_mean'].corr(df[col]):.2f}  (not a predictor)")

    metrics, coefs = tier2(df)

    # reproducibility check against the stored main metrics
    main = pd.read_csv(t10.OUT_METRICS).set_index("variant")
    for v in ("monsoon_only", "rain_core"):
        new = metrics.set_index("variant").loc[v]
        print(f"{v:13s} re-run ROC-AUC {new.roc_auc:.4f} PR-AUC "
              f"{new.pr_auc:.4f} | stored {main.loc[v, 'roc_auc']:.4f} "
              f"{main.loc[v, 'pr_auc']:.4f}")

    metrics.to_csv(OUT_METRICS, index=False)
    coefs.to_csv(OUT_COEF, index=False)

    show = ["variant", "roc_auc", "pr_auc", "precision", "recall",
            "alert_weeks", "hit_weeks", "incident_weeks"]
    pooled = metrics[~metrics.variant.str.contains(r"\|")]
    print(f"\nTest 2023-2026 (random-guess PR-AUC "
          f"{metrics.test_prevalence.iloc[0]:.3f}):")
    print(pooled[show].round(3).to_string(index=False))
    per = metrics[metrics.variant.str.contains(r"\|")].copy()
    per[["model", "district"]] = per.variant.str.split(r" \| ", expand=True)
    print("\nTest PR-AUC per district:")
    print(per.pivot(index="district", columns="model", values="pr_auc")
          [["monsoon_only"] + list(VARIANTS)].round(3).to_string())
    print("\nOdds ratio per SD (unweighted, all weeks; district terms "
          "omitted):")
    print(coefs[~coefs.feature.str.startswith("dist_")]
          .pivot(index="feature", columns="variant",
                 values="odds_ratio_per_sd")[list(VARIANTS)]
          .round(2).to_string())

    comp = comparison(metrics, coefs)
    comp.round(4).to_csv(OUT_COMPARISON, index=False)
    print(f"\nSaved {OUT_METRICS.name}, {OUT_COEF.name}, "
          f"{OUT_COMPARISON.name}")


if __name__ == "__main__":
    main()
