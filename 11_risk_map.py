"""Step 11 (hybrid plan): combine Tier 1 and Tier 2 into a weekly risk map.

    risk (cell, week) = susceptibility index (cell)
                        x p_adjusted (the cell's district, week)

susceptibility_30m.tif  where landslides tend to happen (relative index 0-1)
p_adjusted              probability that the district has >= 1 reported
                        landslide incident in that week, given its own
                        rainfall (pooled rain_core model with a district
                        term, reporting fixed at year 2025;
                        see 10_train_trigger.py)

The product is a RELATIVE risk index: it ranks cells within a week and lets
weeks be compared (a dry week scales the whole map down). It is not the
probability that a given cell fails, because the susceptibility index is not
a probability.

Only weeks in trigger_weekly_predictions.csv (observed CHIRPS rain, up to
2026-09) can be mapped. Future weeks would need a rainfall forecast.

Usage:
    python 11_risk_map.py               # default week 2026-07-13
    python 11_risk_map.py 2025-08-10    # any date; snapped to its Monday

Output: data/processed/risk_<week_start>.tif (float32, NaN outside district)
Also prints a sanity check: susceptibility percentile at the BIPAD incidents
of that week (BIPAD points are mostly ward centroids, so this is rough).
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

import config

SUS_FILE = config.PROCESSED / "susceptibility_30m.tif"
PRED_FILE = config.PROCESSED / "trigger_weekly_predictions.csv"
DEFAULT_WEEK = "2026-07-13"
TOP_SHARES = (0.10, 0.20, 0.30)   # report area thresholds of the risk index
CELL_KM2 = 0.03 * 0.03


def week_start(date_text):
    day = pd.Timestamp(date_text).normalize()
    return (day - pd.Timedelta(days=day.weekday())).date()


def bipad_in_week(start):
    df = pd.read_csv(config.BIPAD_FILE)
    local = pd.to_datetime(df.incident_on.str[:10])   # date in Nepal time
    monday = (local - pd.to_timedelta(local.dt.weekday, unit="D")).dt.date
    df = df[monday == start]
    return gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df.longitude, df.latitude),
        crs="EPSG:4326").to_crs(config.TARGET_CRS)


def week_rows(pred, week):
    """p_adjusted etc. of every district for one week (indexed by district)."""
    rows = pred[pred.week_start == week].set_index("district")
    if rows.empty:
        raise SystemExit(f"Week {week} not in {PRED_FILE.name} (covers "
                         f"{pred.week_start.min()} to {pred.week_start.max()}"
                         "). Future weeks need a rainfall forecast.")
    return rows


def main():
    week = week_start(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_WEEK)
    pred = pd.read_csv(PRED_FILE, parse_dates=["week_start"])
    pred["week_start"] = pred.week_start.dt.date
    rows = week_rows(pred, week)
    print(f"Week {week} (median district-week p_adjusted "
          f"{pred.p_adjusted.median():.3f}):")
    for name, r in rows.iterrows():
        rank = int((pred.p_adjusted > r.p_adjusted).sum()) + 1
        print(f"  {name:15s} rain {r.rain_total_mm:5.0f} mm, "
              f"{int(r.incidents)} incident(s), p_adjusted {r.p_adjusted:.3f}"
              f" (rank {rank} of {len(pred)})")

    with rasterio.open(SUS_FILE) as src:
        sus = src.read(1)
        profile = src.profile.copy()
        transform = src.transform
    # each cell takes the trigger probability of its own district
    codes = config.district_codes(sus.shape, transform, profile["crs"])
    p_by_code = np.full(len(config.DISTRICTS) + 1, np.nan, dtype="float32")
    for i, name in enumerate(config.DISTRICTS, start=1):
        p_by_code[i] = rows.loc[name, "p_adjusted"]
    risk = (sus * p_by_code[codes]).astype("float32")
    del codes
    out = config.PROCESSED / f"risk_{week}.tif"
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(risk, 1)
        dst.set_band_description(1, f"risk_index_week_{week}")
        dst.update_tags(week_start=str(week),
                        formula="susceptibility_index * p_adjusted(district)",
                        **{f"p_adjusted_{n}": f"{rows.loc[n, 'p_adjusted']:.4f}"
                           for n in config.DISTRICTS})

    valid = risk[~np.isnan(risk)]
    print(f"\nRisk index: median {np.median(valid):.3f}, "
          f"max {valid.max():.3f} ({valid.size:,} cells)")
    for share in TOP_SHARES:
        thr = np.quantile(valid, 1 - share)
        print(f"  top {share:.0%} of area ({share * valid.size * CELL_KM2:,.0f}"
              f" km²): risk >= {thr:.3f}")

    # --- sanity check against BIPAD incidents of the same week
    inc = bipad_in_week(week)
    if len(inc):
        sus_valid = np.sort(sus[~np.isnan(sus)])
        rows, cols = rasterio.transform.rowcol(transform, inc.geometry.x,
                                               inc.geometry.y)
        print(f"\nBIPAD incidents this week ({len(inc)}), susceptibility "
              "percentile at reported point (ward centroids, rough):")
        for (_, r), i, j in zip(inc.iterrows(), rows, cols):
            inside = 0 <= i < sus.shape[0] and 0 <= j < sus.shape[1]
            v = sus[i, j] if inside else np.nan
            pct = (f"{np.searchsorted(sus_valid, v) / sus_valid.size:.0%}"
                   if not np.isnan(v) else "outside map")
            print(f"  {r.incident_on[:10]}  {r.district[:8]:8s} "
                  f"{str(r.title)[:40]:40s} {pct}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
