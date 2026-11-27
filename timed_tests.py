"""EXTRA (timed-landslide test, step 3): three tests fixed in advance by the
user (2026-11-25). Nothing is retrained or tuned; main outputs unchanged.

Inputs: landslides_timed.gpkg (timed_landslides), chirps_daily_timed.csv (chirps_at_timed),
trigger_weekly_predictions.csv + trigger_weekly.csv (train_trigger, trigger_series),
susceptibility_30m.tif + susceptibility_samples.csv (09, 07), terrain_30m.tif.

Test A - case-crossover at the real slide location.
  Per timed landslide (own year), Monday-start weeks starting June-September
  (same week and month rule as trigger_series/train_trigger). Features exactly as trigger_series but from the
  slide's own CHIRPS pixel: rain_total_mm (this week), rain_max_3d_mm
  (wettest 3-day sum ending in the week), rain_prior_30d_mm (30 days before
  the week). Failure weeks = weeks overlapping the S1 window [S1_date1,
  S1_date2]; control weeks = the other monsoon weeks of that year at the
  same place. Score = the existing p_adjusted model of step 10 (rain_core +
  district dummies + year fixed at 2025, unweighted, all weeks) refitted with
  step 10's own code (checked against trigger_weekly_predictions.csv).
  Metric: pooled ROC-AUC failure vs control weeks, 95 % CI from 2,000
  bootstrap resamples of landslides (seed 42). Also reported: mean
  within-landslide AUC (each landslide's failure weeks ranked against its own
  control weeks; the usual case-crossover summary).
  Main: windows <= 14 days. Sensitivity: all windows.
Test B - existing weekly model vs timed weeks (consistency check: 2015-2019
  are inside the Tier 2 training period). Monsoon district-weeks of
  2015/2017/2018/2019; a week is "timed" if a timed landslide (window <= 14 d)
  of that district overlaps it. Elevated = p_adjusted >= 67th percentile of
  all district-weeks (rule of step 12). Same numbers with BIPAD weeks.
Test C - independent Tier 1 test with Burrows 2019 polygons (not in the BGS
  inventory, which ends 2018). Polygons within 250 m of any training
  landslide point are excluded. Crest = highest 30 m DEM cell in the polygon
  (all touched). Capture = share of crests in the top 10/20/30 % of the map
  area (cut-offs = quantiles of all valid map cells); AUC = crests vs 10,000
  random valid map cells (seed 42), CI by bootstrap of both.
  West-extension polygons: none inside the study area (reported as 0).

Outputs (new files only):
  data/processed/timed_landslide_tests.csv     all results (long format)
  data/processed/case_crossover_weeks_timed.csv Test A week table
  data/processed/test_b_weeks_timed.csv         Test B district-weeks
  data/processed/burrows2019_crests_timed.gpkg  Test C crest points
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rio_mask
from sklearn.metrics import roc_auc_score

import config

P = config.PROCESSED
TIMED = P / "landslides_timed.gpkg"
CHIRPS = P / "chirps_daily_timed.csv"
SUS = P / "susceptibility_30m.tif"
DEM = config.RAW / "gee" / "terrain_30m.tif"
OUT = P / "timed_landslide_tests.csv"
OUT_A = P / "case_crossover_weeks_timed.csv"
OUT_B = P / "test_b_weeks_timed.csv"
OUT_C = P / "burrows2019_crests_timed.gpkg"
YEARS = (2015, 2017, 2018, 2019)
MAX_WINDOW = 14
N_BOOT = 2000
SEED = 42
N_RANDOM = 10_000
EXCLUDE_M = 250
FEATS = ["rain_total_mm", "rain_max_3d_mm", "rain_prior_30d_mm"]

import train_trigger as t10
rows = []


def add(test, subset, metric, value, lo=np.nan, hi=np.nan, n=np.nan,
        note=""):
    rows.append(dict(test=test, subset=subset, metric=metric, value=value,
                     ci_low=lo, ci_high=hi, n=n, note=note))


def overlaps(week_start, d1, d2):
    return (week_start <= d2) & (week_start + pd.Timedelta(days=6) >= d1)


# ---------------------------------------------------------------- Test A
def weekly_at_point(daily, year):
    s = daily.asfreq("D")
    roll3 = s.rolling(3).sum()
    cum = s.cumsum()
    mondays = pd.date_range(f"{year}-06-01", f"{year}-09-30", freq="W-MON")
    out = []
    for w in mondays:
        week = slice(w, w + pd.Timedelta(days=6))
        out.append({
            "week_start": w,
            "rain_total_mm": s[week].sum(),
            "rain_max_3d_mm": roll3[week].max(),
            "rain_prior_30d_mm": cum[w - pd.Timedelta(days=1)]
            - cum[w - pd.Timedelta(days=31)],
        })
    return pd.DataFrame(out)


def p_adjusted_model():
    """Refit step 10's p_adjusted model with step 10's own functions."""
    df = t10.load_weekly()
    feats = t10.VARIANTS[t10.MAIN] + ["year"]
    model = t10.make_model(feats, weighted=False).fit(df[feats],
                                                      df[t10.TARGET])
    check = model.predict_proba(df[feats].assign(year=t10.REPORTING_YEAR))[:, 1]
    saved = pd.read_csv(t10.OUT_PRED).p_adjusted.to_numpy()
    diff = np.abs(check - saved).max()
    print(f"p_adjusted refit vs saved predictions: max abs diff {diff:.2e}")
    assert diff < 1e-3
    return model, feats


def per_landslide_auc(d, col):
    vals = []
    for _, g in d.groupby("landslide_id"):
        f, c = g.loc[g.failure, col].to_numpy(), g.loc[~g.failure, col].to_numpy()
        gt = (f[:, None] > c[None, :]).mean()
        eq = (f[:, None] == c[None, :]).mean()
        vals.append(gt + 0.5 * eq)
    return np.array(vals)


def within_auc(d, col):
    return float(per_landslide_auc(d, col).mean())


def boot_auc(d, col, rng):
    """Cluster bootstrap: resample landslides (with all their weeks)."""
    groups = [(g.failure.to_numpy(), g[col].to_numpy())
              for _, g in d.groupby("landslide_id")]
    per = per_landslide_auc(d, col)
    pooled, within = [], []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([groups[i][0] for i in pick])
        x = np.concatenate([groups[i][1] for i in pick])
        pooled.append(roc_auc_score(y, x))
        within.append(per[pick].mean())
    return np.percentile(pooled, [2.5, 97.5]), np.percentile(within, [2.5, 97.5])


def test_a(timed):
    rain = pd.read_csv(CHIRPS, parse_dates=["date"])
    model, feats = p_adjusted_model()
    parts, dropped = [], []
    for r in timed.itertuples():
        daily = rain[rain.landslide_id == r.landslide_id].set_index("date"
                                                                     ).precip_mm
        w = weekly_at_point(daily, r.year)
        w["failure"] = overlaps(w.week_start, r.s1_date1, r.s1_date2)
        if not w.failure.any():
            dropped.append(r.landslide_id)
            continue
        w.insert(0, "landslide_id", r.landslide_id)
        w["year"], w["district"] = r.year, r.district
        w["window_days"] = r.window_days
        w["s1_date1"], w["s1_date2"] = r.s1_date1, r.s1_date2
        parts.append(w)
    d = pd.concat(parts, ignore_index=True)
    X = d.assign(**{c: (d.district == n).astype(float)
                    for n, c in zip(config.DISTRICTS, t10.DIST)},
                 year=t10.REPORTING_YEAR)
    d["p_adjusted_score"] = model.predict_proba(X[feats])[:, 1]
    d.to_csv(OUT_A, index=False)
    print(f"Test A: {d.landslide_id.nunique()} landslides with a failure week"
          f" in June-September; dropped (window outside monsoon weeks): "
          f"{dropped}")

    rng = np.random.default_rng(SEED)
    for subset, sel in ((f"window<={MAX_WINDOW}d (main)",
                         d.window_days <= MAX_WINDOW),
                        ("all windows (sensitivity)", d.window_days > 0)):
        s = d[sel]
        n_ls = s.landslide_id.nunique()
        n_px = s.groupby(["year", "s1_date1", "s1_date2"]).ngroups
        note = (f"{n_ls} landslides, {int(s.failure.sum())} failure / "
                f"{int((~s.failure).sum())} control weeks")
        add("A", subset, "n_landslides", n_ls, n=n_ls, note=note)
        add("A", subset, "n_distinct_windows", n_px,
            note="landslides sharing a window are not independent")
        for col in FEATS + ["p_adjusted_score"]:
            auc = roc_auc_score(s.failure, s[col])
            wauc = within_auc(s, col)
            (lo, hi), (wlo, whi) = boot_auc(s, col, rng)
            add("A", subset, f"roc_auc_pooled | {col}", auc, lo, hi, n_ls, note)
            add("A", subset, f"auc_within_landslide | {col}", wauc, wlo, whi,
                n_ls, "mean per-landslide AUC (own control weeks)")
            med = s.groupby("failure")[col].median()
            add("A", subset, f"median_failure_weeks | {col}", med[True], n=n_ls)
            add("A", subset, f"median_control_weeks | {col}", med[False],
                n=n_ls)
        # rank of the wettest week: is the failure week the year's wettest?
        top = s.loc[s.groupby("landslide_id").rain_total_mm.idxmax()]
        add("A", subset, "share_landslides_failure_week_is_wettest_week",
            top.failure.mean(), n=n_ls)
    return d


# ---------------------------------------------------------------- Test B
def test_b(timed):
    pred = pd.read_csv(t10.OUT_PRED, parse_dates=["week_start"])
    cut = float(pred.p_adjusted.quantile(config.TRIGGER_QUANTILE))
    pred["elevated"] = pred.p_adjusted >= cut
    m = pred[pred.year.isin(YEARS) & pred.month.between(
        *config.MONSOON_MONTHS)].copy()
    tm = timed[timed.window_days <= MAX_WINDOW]
    m["timed_landslides"] = 0
    for r in tm.itertuples():
        hit = (m.district == r.district) & overlaps(m.week_start, r.s1_date1,
                                                    r.s1_date2)
        m.loc[hit, "timed_landslides"] += 1
    m["timed_week"] = m.timed_landslides > 0
    m.to_csv(OUT_B, index=False)
    print(f"Test B: Elevated cut p_adjusted >= {cut:.3f}; "
          f"{len(m)} monsoon district-weeks, {int(m.timed_week.sum())} with a "
          f"timed landslide, {int(m.any_incident.sum())} with BIPAD incident")
    note = ("consistency check only: 2015-2019 are inside the Tier 2 "
            "training period (2011-2022)")
    add("B", "all", "elevated_cut_p_adjusted", cut,
        note="67th percentile of all district-weeks (step 12)")
    for label, flag in (("timed landslides (window<=14d)", "timed_week"),
                        ("BIPAD incidents", "any_incident")):
        for yr in ("all",) + YEARS:
            s = m if yr == "all" else m[m.year == yr]
            f = s[flag].astype(bool)
            add("B", f"{label} | {yr}", "share_elevated_event_weeks",
                s.loc[f, "elevated"].mean() if f.any() else np.nan,
                n=int(f.sum()), note=note)
            add("B", f"{label} | {yr}", "share_elevated_other_weeks",
                s.loc[~f, "elevated"].mean(), n=int((~f).sum()), note=note)
    both = m.timed_week & (m.any_incident == 1)
    add("B", "all", "weeks_timed_and_bipad", int(both.sum()),
        note="district-weeks with both a timed landslide and a BIPAD incident")
    return m


# ---------------------------------------------------------------- Test C
def dem_crest(polys):
    pts = []
    with rasterio.open(DEM) as src:
        for geom in polys.geometry:
            arr, tr = rio_mask(src, [geom], crop=True, all_touched=True,
                               indexes=1, filled=True, nodata=np.nan)
            r, c = np.unravel_index(np.nanargmax(arr), arr.shape)
            pts.append(rasterio.transform.xy(tr, r, c))
    return gpd.points_from_xy(*zip(*pts), crs=config.TARGET_CRS)


def test_c():
    polys = gpd.read_file(TIMED, layer="burrows_polygons_in_area")
    for src in ("Burrows-2015-west-extension", "Burrows-2017-west-extension",
                "Burrows-2018-west-extension", "Burrows-2019-west-extension"):
        add("C", src, "n_polygons_in_area", int((polys.source == src).sum()),
            note="west-extension polygons inside the six districts")
    p19 = polys[polys.source == "Burrows-2019"].copy()
    samp = pd.read_csv(P / "susceptibility_samples.csv")
    train = gpd.GeoSeries(gpd.points_from_xy(
        samp.loc[samp.label == 1, "x"], samp.loc[samp.label == 1, "y"]),
        crs=config.TARGET_CRS)
    near = gpd.sjoin_nearest(p19[["geometry"]], gpd.GeoDataFrame(
        geometry=train), distance_col="d")
    p19["dist_training_m"] = near.groupby(level=0).d.min()
    keep = p19[p19.dist_training_m > EXCLUDE_M].copy()
    print(f"Test C: {len(p19)} Burrows-2019 polygons in area, "
          f"{len(p19) - len(keep)} within {EXCLUDE_M} m of a training "
          f"landslide -> {len(keep)} used")

    keep["geometry_crest"] = dem_crest(keep)
    crest = gpd.GeoDataFrame(keep.drop(columns="geometry"),
                             geometry="geometry_crest", crs=config.TARGET_CRS)
    with rasterio.open(SUS) as src:
        sus = src.read(1)
        crest["susceptibility"] = [v[0] for v in src.sample(
            zip(crest.geometry.x, crest.geometry.y))]
        valid = sus[np.isfinite(sus)]
        rng = np.random.default_rng(SEED)
        rand = rng.choice(valid, size=N_RANDOM, replace=False)
    del sus
    qs = np.quantile(valid, [0.9, 0.8, 0.7])
    srt = np.sort(valid)
    crest["percentile"] = np.searchsorted(srt, crest.susceptibility) / len(srt)
    del valid, srt
    crest = crest.rename_geometry("geometry")
    crest.to_file(OUT_C, layer="burrows2019_crests_timed", driver="GPKG")

    cv = pd.read_csv(P / "susceptibility_cv_metrics.csv")
    cvv = cv[cv.cv == "spatial_groupkfold"].set_index("fold").auc
    s = crest.susceptibility.dropna().to_numpy()
    n = len(s)
    note = (f"{len(p19)} polygons in area, {len(p19) - len(keep)} excluded "
            f"(<= {EXCLUDE_M} m from a training landslide)")
    add("C", "Burrows-2019", "n_polygons_in_area", len(p19), n=len(p19))
    add("C", "Burrows-2019", "n_used", n, n=n, note=note)
    rng = np.random.default_rng(SEED)
    for top, q in zip((10, 20, 30), qs):
        share = (s >= q).mean()
        boot = [(rng.choice(s, n) >= q).mean() for _ in range(N_BOOT)]
        add("C", "Burrows-2019", f"capture_top{top}pct_area", share,
            *np.percentile(boot, [2.5, 97.5]), n=n,
            note=f"spatial CV: {cvv[f'capture_top{top}pct']:.3f} (vs held-out"
                 " random cells)")
    y = np.r_[np.ones(n), np.zeros(N_RANDOM)]
    auc = roc_auc_score(y, np.r_[s, rand])
    boot = []
    for _ in range(N_BOOT):
        bs, br = rng.choice(s, n), rng.choice(rand, N_RANDOM)
        boot.append(roc_auc_score(y, np.r_[bs, br]))
    add("C", "Burrows-2019", "auc_vs_10000_random_cells", auc,
        *np.percentile(boot, [2.5, 97.5]), n=n,
        note=f"spatial CV AUC {cvv['mean']:.3f} +/- {cvv['std']:.3f}")
    add("C", "Burrows-2019", "median_percentile", float(np.median(
        crest.percentile)), n=n, note="50 % = random")
    return crest


def main():
    for f in (OUT, OUT_A, OUT_B, OUT_C):
        if f.exists():
            raise SystemExit(f"{f} exists; not overwriting")
    timed = gpd.read_file(TIMED, layer="timed_points")
    for k in ("s1_date1", "s1_date2"):
        timed[k] = pd.to_datetime(timed[k])
    test_a(timed)
    test_b(timed)
    test_c()
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns="note").round(3).to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
