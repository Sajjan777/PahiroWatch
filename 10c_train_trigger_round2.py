"""Step 10c (round-2 variants): Tier 2 rainfall source and forecast tests.

Same split, scaling, class weights and threshold rule as 10_train_trigger.py;
make_model, best_f1_threshold, evaluate, RAIN_CORE, DIST, load_weekly are
imported from 10 unchanged (train 2011-2022, test 2023-2026, threshold = max
F1 on TRAINING weeks).

Checks first: rain_core re-fitted exactly as in 10 must give test ROC-AUC
0.833 (stored in trigger_metrics.csv); the script stops otherwise.

  e) rain_core from GPM IMERG (trigger_weekly_imerg.csv) instead of CHIRPS,
     trained and tested the same way. Compared with CHIRPS rain_core re-fitted
     on EXACTLY the same district-weeks: weeks both sources fully cover (the
     CHIRPS table's last week, 2026-09-28, holds only 3 days and is left out).
  f) the EXISTING rain_core model (fitted on CHIRPS 2011-2022 as in 10, same
     threshold, nothing re-trained) scored on the test weeks with GFS forecast
     inputs: rain_total_mm and rain_max_3d_mm from the Sunday 00 UTC GFS run,
     rain_prior_30d_mm observed CHIRPS (trigger_weekly_forecast.csv). Compared
     with the same model on observed rain for the same 1,176 test weeks.

Differences: paired bootstrap over test district-weeks (2,000 resamples with
replacement, seed 42), 95 % percentile interval for the change in ROC-AUC and
PR-AUC.

Outputs (data/processed/):
  trigger_metrics_imerg.csv      e) and its CHIRPS reference, pooled + per district
  trigger_metrics_forecast.csv   f) and the observed-rain reference
  features_comparison_round2.csv Tier 1 (09c) + Tier 2 summary, one row per variant
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config

t10 = importlib.import_module("10_train_trigger")

IMERG_WEEKLY = config.PROCESSED / "trigger_weekly_imerg.csv"
FORECAST_WEEKLY = config.PROCESSED / "trigger_weekly_forecast.csv"
SUS_METRICS = config.PROCESSED / "susceptibility_cv_metrics_quake.csv"
OUT_IMERG = config.PROCESSED / "trigger_metrics_imerg.csv"
OUT_FORECAST = config.PROCESSED / "trigger_metrics_forecast.csv"
OUT_COMPARISON = config.PROCESSED / "features_comparison_round2.csv"

CORE, DIST, TARGET = t10.RAIN_CORE, t10.DIST, t10.TARGET
FEATS = CORE + DIST
KEY = ["district", "week_start"]
N_BOOT, SEED = 2000, 42


def add_dummies(df):
    for name, col in zip(config.DISTRICTS, DIST):
        df[col] = (df["district"] == name).astype(float)
    return df


def fit_eval(df, name):
    """Fit rain_core on train years, score test years (10's procedure)."""
    train, test = df[df.year <= t10.TRAIN_END_YEAR], df[df.year > t10.TRAIN_END_YEAR]
    model = t10.make_model(FEATS).fit(train[FEATS], train[TARGET])
    thr = t10.best_f1_threshold(train[TARGET],
                                model.predict_proba(train[FEATS])[:, 1])
    return model, thr, train, test


def per_district(name, test, score, thr, prev):
    rows = []
    for d in sorted(config.DISTRICTS):
        m = (test.district == d).to_numpy()
        rows.append(t10.evaluate(f"{name} | {d}", test[TARGET].to_numpy()[m],
                                 score[m], thr, prev))
    return rows


def paired_bootstrap(y, s_ref, s_new):
    """Change new - ref in ROC-AUC and PR-AUC, 95 % interval."""
    rng = np.random.default_rng(SEED)
    d_roc, d_pr = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d_roc.append(roc_auc_score(y[i], s_new[i]) - roc_auc_score(y[i], s_ref[i]))
        d_pr.append(average_precision_score(y[i], s_new[i])
                    - average_precision_score(y[i], s_ref[i]))
    return {"d_roc_auc": roc_auc_score(y, s_new) - roc_auc_score(y, s_ref),
            "d_roc_lo": np.percentile(d_roc, 2.5), "d_roc_hi": np.percentile(d_roc, 97.5),
            "d_pr_auc": average_precision_score(y, s_new) - average_precision_score(y, s_ref),
            "d_pr_lo": np.percentile(d_pr, 2.5), "d_pr_hi": np.percentile(d_pr, 97.5),
            "n_boot": len(d_roc)}


def main():
    chirps = t10.load_weekly()
    stored = pd.read_csv(t10.OUT_METRICS).set_index("variant").loc["rain_core"]

    # --- reproducibility: the main model exactly as in 10
    main_model, main_thr, train, test = fit_eval(chirps, "rain_core")
    s_obs = main_model.predict_proba(test[FEATS])[:, 1]
    check = t10.evaluate("rain_core", test[TARGET].to_numpy(), s_obs, main_thr,
                         train[TARGET].mean())
    print(f"rain_core re-run: test ROC-AUC {check['roc_auc']:.4f} PR-AUC "
          f"{check['pr_auc']:.4f} | stored {stored.roc_auc:.4f} {stored.pr_auc:.4f}")
    if abs(check["roc_auc"] - stored.roc_auc) > 1e-9 or round(check["roc_auc"], 3) != 0.833:
        raise SystemExit("Main model not reproduced - stopping")

    # --- e) IMERG vs CHIRPS on weeks both fully cover
    imerg = add_dummies(pd.read_csv(IMERG_WEEKLY, parse_dates=["week_start"]))
    common = chirps[KEY].merge(imerg[KEY], on=KEY)
    common = common[common.week_start != chirps.week_start.max()]   # partial CHIRPS week
    ch_c = chirps.merge(common, on=KEY).sort_values(KEY).reset_index(drop=True)
    im_c = imerg.merge(common, on=KEY).sort_values(KEY).reset_index(drop=True)
    assert (ch_c[TARGET].to_numpy() == im_c[TARGET].to_numpy()).all()
    n_tr = int((ch_c.year <= t10.TRAIN_END_YEAR).sum())
    print(f"\ne) weeks both sources cover: {len(common):,} district-weeks "
          f"({common.week_start.min().date()} to {common.week_start.max().date()}; "
          f"{n_tr:,} train, {len(common) - n_tr:,} test)")
    rows_e, scores = [], {}
    for name, df in (("rain_core_chirps_common", ch_c), ("e_rain_core_imerg", im_c)):
        model, thr, tr, te = fit_eval(df, name)
        s = model.predict_proba(te[FEATS])[:, 1]
        scores[name] = s
        prev = tr[TARGET].mean()
        rows_e.append(t10.evaluate(name, te[TARGET].to_numpy(), s, thr, prev))
        rows_e += per_district(name, te, s, thr, prev)
        final = t10.make_model(FEATS, weighted=False).fit(df[FEATS], df[TARGET])
        for f, c in zip(CORE, final[-1].coef_[0][:len(CORE)]):
            rows_e[-len(config.DISTRICTS) - 1][f"or_{f}"] = np.exp(c)
    y_e = te[TARGET].to_numpy()
    boot_e = paired_bootstrap(y_e, scores["rain_core_chirps_common"],
                              scores["e_rain_core_imerg"])
    met_e = pd.DataFrame(rows_e)
    met_e["n_common_weeks"] = len(common)
    met_e.to_csv(OUT_IMERG, index=False)

    # --- f) existing model, GFS forecast inputs
    fc = add_dummies(pd.read_csv(FORECAST_WEEKLY, parse_dates=["week_start"]))
    fc = test[KEY].merge(fc, on=KEY, how="left")          # same row order as test
    if fc[CORE].isna().any().any() or len(fc) != len(test):
        raise SystemExit("Forecast inputs missing for some test weeks")
    if not np.allclose(fc.rain_prior_30d_mm, test.rain_prior_30d_mm, atol=0.01):
        raise SystemExit("prior-30-day rain differs from trigger_weekly.csv")
    s_fc = main_model.predict_proba(fc[FEATS])[:, 1]
    y_f = test[TARGET].to_numpy()
    prev = train[TARGET].mean()
    print(f"\nf) {len(fc):,} test district-weeks with a Sunday 00 UTC GFS run")
    rows_f = [check, t10.evaluate("f_rain_core_gfs_forecast", y_f, s_fc, main_thr, prev)]
    rows_f[0]["variant"] = "rain_core_observed"
    rows_f += per_district("rain_core_observed", test, s_obs, main_thr, prev)
    rows_f += per_district("f_rain_core_gfs_forecast", test, s_fc, main_thr, prev)
    boot_f = paired_bootstrap(y_f, s_obs, s_fc)
    met_f = pd.DataFrame(rows_f)
    met_f.to_csv(OUT_FORECAST, index=False)
    # same model, but with the alert threshold re-set so the forecast flags the
    # same number of weeks as observed rain (diagnostic only, not a variant)
    n_alert = int((s_obs >= main_thr).sum())
    thr_eq = np.sort(s_fc)[::-1][n_alert - 1]
    eq = t10.evaluate("diag_same_alert_count", y_f, s_fc, thr_eq, prev)

    show = ["variant", "roc_auc", "pr_auc", "precision", "recall", "alert_weeks",
            "hit_weeks", "incident_weeks", "test_weeks"]
    print("\nTest 2023-2026, pooled:")
    pooled = pd.concat([met_e, met_f])
    print(pooled[~pooled.variant.str.contains(r"\|")][show].round(3).to_string(index=False))
    print(f"  (diagnostic: forecast with threshold giving the same {n_alert} alerts as "
          f"observed: precision {eq['precision']:.3f}, recall {eq['recall']:.3f})")
    for label, b in (("e) IMERG - CHIRPS", boot_e), ("f) forecast - observed", boot_f)):
        print(f"{label:24s} ROC-AUC {b['d_roc_auc']:+.3f} ({b['d_roc_lo']:+.3f} to "
              f"{b['d_roc_hi']:+.3f})  PR-AUC {b['d_pr_auc']:+.3f} ({b['d_pr_lo']:+.3f} "
              f"to {b['d_pr_hi']:+.3f})  [{b['n_boot']} resamples]")
    per = pooled[pooled.variant.str.contains(r"\|")].copy()
    per[["model", "district"]] = per.variant.str.split(r" \| ", expand=True)
    print("\nTest PR-AUC per district:")
    print(per.pivot(index="district", columns="model", values="pr_auc").round(3).to_string())
    print("\nOdds ratio per SD (unweighted, all common weeks):")
    print(met_e[~met_e.variant.str.contains(r"\|")][["variant"] + [f"or_{f}" for f in CORE]]
          .round(2).to_string(index=False))

    # --- one comparison table
    out = []
    sm = pd.read_csv(SUS_METRICS)
    base = sm[sm.variant == "current_13"].set_index(["cv", "fold"])["auc"]
    base15 = sm[sm.variant == "current_13_no2015"].set_index(["cv", "fold"])["auc"]
    for v, part in sm.groupby("variant", sort=False):
        get = part.set_index(["cv", "fold"])["auc"]
        ref = base15 if v.endswith("_no2015") else base
        folds = [str(i) for i in range(1, 6)]
        diff = (get["spatial_groupkfold"].loc[folds].to_numpy()
                - ref["spatial_groupkfold"].loc[folds].to_numpy())
        row = {"tier": "1 where (susceptibility)", "variant": v,
               "samples": "without 2015 landslides" if v.endswith("_no2015") else "all",
               "spatial_cv_auc": get["spatial_groupkfold", "mean"],
               "spatial_cv_auc_sd": get["spatial_groupkfold", "std"],
               "d_auc_vs_current_paired_folds": diff.mean(),
               "folds_better_of_5": int((diff > 0).sum()),
               "random_cv_auc": get["random_kfold", "mean"],
               "spatial_no2015_auc": get["spatial_no2015", "mean"],
               "lodo_auc_mean": get["leave_one_district_out", "mean"],
               "lodo_auc_sd": get["leave_one_district_out", "std"]}
        for d in sorted(config.DISTRICTS):
            row[f"lodo_auc_{d}"] = get["leave_one_district_out", d]
        for k in (10, 20, 30):
            row[f"capture_top{k}pct"] = get["spatial_groupkfold", f"capture_top{k}pct"]
        out.append(row)
    for met, ref, new, boot, weeks in (
            (met_e, "rain_core_chirps_common", "e_rain_core_imerg", boot_e, len(common)),
            (met_f, "rain_core_observed", "f_rain_core_gfs_forecast", boot_f, len(fc))):
        m = met.set_index("variant")
        for v in (ref, new):
            r = m.loc[v]
            row = {"tier": "2 when (weekly trigger)", "variant": v,
                   "samples": f"{weeks} district-weeks" + (" (both sources)" if met is met_e
                                                           else " (test only)"),
                   "test_roc_auc": r.roc_auc, "test_pr_auc": r.pr_auc,
                   "test_precision": r.precision, "test_recall": r.recall,
                   "alert_weeks": r.alert_weeks, "hit_weeks": r.hit_weeks,
                   "test_weeks": r.test_weeks}
            for d in sorted(config.DISTRICTS):
                row[f"test_pr_auc_{d}"] = m.loc[f"{v} | {d}", "pr_auc"]
            if v == new:
                row.update({k: boot[k] for k in ("d_roc_auc", "d_roc_lo", "d_roc_hi",
                                                  "d_pr_auc", "d_pr_lo", "d_pr_hi")})
            out.append(row)
    pd.DataFrame(out).round(4).to_csv(OUT_COMPARISON, index=False)
    print(f"\nSaved {OUT_IMERG.name}, {OUT_FORECAST.name}, {OUT_COMPARISON.name}")


if __name__ == "__main__":
    main()
