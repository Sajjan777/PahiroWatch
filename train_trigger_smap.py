"""
train_trigger_smap.py - EXTRA (SMAP test): does SMAP soil moisture improve the
weekly trigger model? Main model unchanged.

Input: trigger_weekly.csv (main CHIRPS table), smap_l4_daily.csv
(smap_history.py), trigger_weekly_soil.csv (ERA5-Land, for comparison).

New columns (moisture on the Sunday before each Monday-start week, i.e. known
before the week starts; UTC days, the 5:45 h offset is ignored as for ERA5):
  smap_root_before_week   SMAP L4 root zone 0-100 cm, m3/m3
  smap_surf_before_week   SMAP L4 surface 0-5 cm
  era5_root_before_week   ERA5-Land root zone 0-100 cm (from the soil table)

SMAP starts 2015-03-31, so the SMAP variants train on 2015-2022 only. To keep
the comparison fair, rain_core is ALSO refitted on exactly those weeks
(rain_core_2015). Test = 2023-2026 for every variant (same weeks). Split,
scaling, class weights and threshold rule as train_trigger.py (functions
imported unchanged).

Variants (fixed in advance, not chosen on the test period):
  monsoon_only           seasonal baseline
  rain_core              main model, train 2011-2022 (must reproduce 0.833)
  rain_core_2015         rain_core, train 2015-2022 (reference for the rest)
  a_core_plus_smap       rain_core + smap_root_before_week
  b_core_smap_for_30d    rain_core with rain_prior_30d_mm replaced by SMAP root
  c_smap_only            smap_root_before_week + district terms
  a_core_plus_era5_2015  rain_core + era5_root_before_week (same weeks; SMAP vs ERA5)

Paired bootstrap over test district-weeks (2,000 resamples, seed 42, as
train_trigger_round2.py): change vs rain_core_2015, and a vs rain_core.

Outputs (data/processed/):
  trigger_weekly_smap.csv        weekly table + the 3 moisture columns
  trigger_metrics_smap.csv       test metrics per variant and per district
  trigger_coefficients_smap.csv  odds ratios per SD (unweighted, all usable weeks)
  smap_comparison.csv            pooled metrics + bootstrap differences
"""
import numpy as np
import pandas as pd

import config
import train_trigger as t10
import train_trigger_round2 as r2

SMAP_CSV = config.GEE_SOIL / "smap_l4_daily.csv"
SOIL_WEEKLY = config.PROCESSED / "trigger_weekly_soil.csv"
OUT_WEEKLY = config.PROCESSED / "trigger_weekly_smap.csv"
OUT_METRICS = config.PROCESSED / "trigger_metrics_smap.csv"
OUT_COEF = config.PROCESSED / "trigger_coefficients_smap.csv"
OUT_COMPARISON = config.PROCESSED / "smap_comparison.csv"

CORE, DIST, TARGET = t10.RAIN_CORE, t10.DIST, t10.TARGET
SM, SM_SURF, ERA5 = "smap_root_before_week", "smap_surf_before_week", "era5_root_before_week"
KEY = ["district", "week_start"]
VARIANTS = {   # name: (features, uses SMAP-era rows only)
    "rain_core": (CORE + DIST, False),
    "rain_core_2015": (CORE + DIST, True),
    "a_core_plus_smap": (CORE + [SM] + DIST, True),
    "b_core_smap_for_30d": ([f for f in CORE if f != "rain_prior_30d_mm"] + [SM] + DIST, True),
    "c_smap_only": ([SM] + DIST, True),
    "a_core_plus_era5_2015": (CORE + [ERA5] + DIST, True),
}
REF = "rain_core_2015"


def build_table():
    sm = pd.read_csv(SMAP_CSV, parse_dates=["date"])
    full = sm[sm.n_images == 8]
    print(f"SMAP: {sm.date.min().date()} to {sm.date.max().date()}, {len(sm):,} "
          f"district-days ({len(sm) - len(full)} incomplete days dropped)")
    before = (full.assign(week_start=full.date + pd.Timedelta(days=1))
              .rename(columns={"sm_rootzone": SM, "sm_surface": SM_SURF})
              [KEY + [SM, SM_SURF]])
    era5 = (pd.read_csv(SOIL_WEEKLY, parse_dates=["week_start"])
            .rename(columns={"sm_root_before_week": ERA5})[KEY + [ERA5]])
    wk = t10.load_weekly()
    out = wk.merge(before, on=KEY, how="left").merge(era5, on=KEY, how="left")
    if len(out) != len(wk):
        raise SystemExit("Merge changed the number of district-weeks")
    out[[SM, SM_SURF, ERA5]] = out[[SM, SM_SURF, ERA5]].round(4)
    save = out.drop(columns=DIST).copy()
    save["week_start"] = save.week_start.dt.date
    save.to_csv(OUT_WEEKLY, index=False)
    return out


def main():
    df = build_table()
    smap_rows = df[SM].notna() & df[ERA5].notna()
    test = df[df.year > t10.TRAIN_END_YEAR]
    if test[SM].isna().any() or test[ERA5].isna().any():
        print(f"Test weeks without SMAP: {test[SM].isna().sum()}, "
              f"without ERA5: {test[ERA5].isna().sum()}")
        raise SystemExit("Every test week needs both moisture values")
    print(f"First week with SMAP: {df.loc[df[SM].notna(), 'week_start'].min().date()}")
    use = df[smap_rows]
    print(f"Correlation (weeks with SMAP, n={len(use):,}): "
          f"SMAP root vs ERA5 root {use[SM].corr(use[ERA5]):.2f}, "
          f"SMAP root vs prior 30 d rain {use[SM].corr(use['rain_prior_30d_mm']):.2f}, "
          f"ERA5 root vs prior 30 d rain {use[ERA5].corr(use['rain_prior_30d_mm']):.2f}")

    y_te = test[TARGET].to_numpy()
    rows, coefs, scores = [], [], {}
    monsoon = test.month.between(*config.MONSOON_MONTHS).astype(float).to_numpy()
    rows.append(t10.evaluate("monsoon_only", y_te, monsoon, 1.0, np.nan))
    rows += r2.per_district("monsoon_only", test, monsoon, 1.0, np.nan)

    for name, (feats, smap_era) in VARIANTS.items():
        data = df[smap_rows] if smap_era else df
        train = data[data.year <= t10.TRAIN_END_YEAR]
        y_tr = train[TARGET].to_numpy()
        model = t10.make_model(feats).fit(train[feats], y_tr)
        thr = t10.best_f1_threshold(y_tr, model.predict_proba(train[feats])[:, 1])
        s = model.predict_proba(test[feats])[:, 1]
        scores[name] = s
        res = t10.evaluate(name, y_te, s, thr, y_tr.mean())
        res.update(train_weeks=len(train), train_first_week=str(train.week_start.min().date()))
        rows.append(res)
        rows += r2.per_district(name, test, s, thr, y_tr.mean())
        final = t10.make_model(feats, weighted=False).fit(data[feats], data[TARGET])
        coefs.append(pd.DataFrame({
            "variant": name, "feature": feats,
            "coef_std_unweighted": final[-1].coef_[0],
            "odds_ratio_per_sd": np.exp(final[-1].coef_[0])}))

    metrics = pd.DataFrame(rows)
    metrics["test_prevalence"] = y_te.mean()
    coefs = pd.concat(coefs, ignore_index=True)

    stored = pd.read_csv(t10.OUT_METRICS).set_index("variant").loc["rain_core"]
    new = metrics.set_index("variant").loc["rain_core"]
    print(f"Reproducibility rain_core: ROC {new.roc_auc:.4f} PR {new.pr_auc:.4f} | "
          f"stored {stored.roc_auc:.4f} {stored.pr_auc:.4f}")

    pooled = metrics[~metrics.variant.str.contains(r"\|")].set_index("variant")
    comp = []
    for name in ["monsoon_only"] + list(VARIANTS):
        r = pooled.loc[name]
        row = {"variant": name, "train_weeks": r.get("train_weeks"),
               "test_roc_auc": r.roc_auc, "test_pr_auc": r.pr_auc,
               "precision": r.precision, "recall": r.recall,
               "alert_weeks": r.alert_weeks, "hit_weeks": r.hit_weeks}
        for ref in (REF, "rain_core"):
            if name in scores and name != ref and not (ref == "rain_core" and name == REF):
                b = r2.paired_bootstrap(y_te, scores[ref], scores[name])
                row.update({f"vs_{ref}_{k}": v for k, v in b.items()})
        c = coefs[coefs.variant == name].set_index("feature")["odds_ratio_per_sd"]
        for f in CORE + [SM, ERA5]:
            row[f"or_{f}"] = c.get(f, np.nan)
        comp.append(row)
    comp = pd.DataFrame(comp)

    metrics.to_csv(OUT_METRICS, index=False)
    coefs.to_csv(OUT_COEF, index=False)
    comp.round(4).to_csv(OUT_COMPARISON, index=False)

    print(f"\nTest 2023-2026: {len(test):,} district-weeks, {int(y_te.sum())} with "
          f"incident (random-guess PR-AUC {y_te.mean():.3f})")
    show = ["variant", "train_weeks", "test_roc_auc", "test_pr_auc", "precision",
            "recall", "alert_weeks"]
    print(comp[show].round(3).to_string(index=False))
    print(f"\nChange vs {REF} (95 % paired bootstrap):")
    cols = [f"vs_{REF}_{k}" for k in ("d_roc_auc", "d_roc_lo", "d_roc_hi",
                                      "d_pr_auc", "d_pr_lo", "d_pr_hi")]
    print(comp.dropna(subset=[cols[0]])[["variant"] + cols].round(3)
          .rename(columns=lambda c: c.replace(f"vs_{REF}_", "")).to_string(index=False))
    a = comp.set_index("variant").loc["a_core_plus_smap"]
    print(f"\na_core_plus_smap vs main rain_core: dROC {a.vs_rain_core_d_roc_auc:+.3f} "
          f"({a.vs_rain_core_d_roc_lo:+.3f}..{a.vs_rain_core_d_roc_hi:+.3f}), "
          f"dPR {a.vs_rain_core_d_pr_auc:+.3f} "
          f"({a.vs_rain_core_d_pr_lo:+.3f}..{a.vs_rain_core_d_pr_hi:+.3f})")
    print("\nOdds ratio per SD (unweighted):")
    print(coefs[~coefs.feature.str.startswith("dist_")]
          .pivot(index="feature", columns="variant", values="odds_ratio_per_sd")
          .round(2).to_string())
    per = metrics[metrics.variant.str.contains(r"\|")].copy()
    per[["model", "district"]] = per.variant.str.split(r" \| ", expand=True)
    print("\nTest PR-AUC per district:")
    print(per.pivot(index="district", columns="model", values="pr_auc")
          [["monsoon_only"] + list(VARIANTS)].round(3).to_string())
    print(f"\nSaved {OUT_WEEKLY.name}, {OUT_METRICS.name}, {OUT_COEF.name}, "
          f"{OUT_COMPARISON.name}")


if __name__ == "__main__":
    main()
