"""
08d_gfs_forecast_weekly.py - forecast inputs for the Tier 2 test weeks.

For every test week 2023-2026 (Monday start) the GFS 0.25 deg run issued on
the Sunday 00 UTC before it (02c export) gives the week's rain as 28
non-overlapping 6-hour totals (forecast hours 30, 36, ..., 192 = Monday 00 UTC
to the next Monday 00 UTC). From these:

  rain_total_mm      forecast weekly total (sum of the 28 buckets)
  rain_max_3d_mm     wettest 3-day total, computed like 08_trigger_series:
                     rolling 3-day sums ENDING on each day of the week, so the
                     windows that end on Monday/Tuesday also use the 1-2 days
                     before the week; those days are taken from observed
                     CHIRPS (as rain_prior_30d_mm), the week's days from GFS
  rain_prior_30d_mm  observed CHIRPS, copied from trigger_weekly.csv (the 30
                     days before the week, known before the forecast is used)

The observed values (_obs) and the target (any_incident, incidents) are copied
from trigger_weekly.csv for comparison. As for prior_30d, the Sunday right
before the week is treated as observed although the Sunday 00 UTC run is
issued at its start.

Output: data/processed/trigger_weekly_forecast.csv
"""
import importlib

import numpy as np
import pandas as pd

import config

s08 = importlib.import_module("08_trigger_series")

GFS_FILE = config.GEE_ROUND2 / "gfs_sunday_runs_6h.csv"
WEEKLY = config.PROCESSED / "trigger_weekly.csv"
OUT = config.PROCESSED / "trigger_weekly_forecast.csv"
FIRST_HOUR, LAST_HOUR, STEP = 30, 192, 6


def main():
    g = pd.read_csv(GFS_FILE)
    g["run_date"] = config.parse_dates(g["run_date"])
    expected = set(range(FIRST_HOUR, LAST_HOUR + 1, STEP))
    counts = g.groupby(["run_date", "district"]).forecast_hours.apply(set)
    bad = counts[counts.apply(lambda s: s != expected)]
    if len(bad):
        raise SystemExit(f"{len(bad)} run-districts lack some 6-hour buckets")
    print(f"GFS: {g.run_date.nunique()} Sunday runs "
          f"({g.run_date.min().date()} to {g.run_date.max().date()}), "
          f"{len(g):,} rows, all 28 buckets present")

    # day of the week 0..6: hours 30-48 -> Monday, ..., 174-192 -> Sunday
    g["week_start"] = g.run_date + pd.Timedelta(days=1)
    g["day"] = (g.forecast_hours.astype(int) - 1) // 24 - 1
    g["date"] = g.week_start + pd.to_timedelta(g.day, unit="D")
    fc_daily = g.groupby(["district", "date"]).gfs_mm.sum()

    obs = s08.daily_rainfall()                    # CHIRPS {district: daily}
    wk = pd.read_csv(WEEKLY, parse_dates=["week_start"])
    rows = []
    for (district, week), part in g.groupby(["district", "week_start"]):
        days = pd.date_range(week, periods=7)
        before = obs[district]["rain"].reindex(
            pd.date_range(week - pd.Timedelta(days=2), periods=2))
        series = pd.concat([before, fc_daily[district].reindex(days)])
        rows.append({"district": district, "week_start": week,
                     "rain_total_mm": series[days].sum(),
                     "rain_max_3d_mm": series.rolling(3).sum()[days].max(),
                     "chirps_days_used_in_3d": int(before.notna().sum())})
    fc = pd.DataFrame(rows)
    keep = ["district", "week_start", "year", "month", "rain_prior_30d_mm",
            "rain_total_mm", "rain_max_3d_mm", "incidents", "any_incident"]
    out = fc.merge(wk[keep], on=["district", "week_start"], how="left",
                   suffixes=("", "_obs"))
    if out.rain_prior_30d_mm.isna().any():
        raise SystemExit("Some forecast weeks are not in trigger_weekly.csv")
    out = out[["district", "week_start", "year", "month", "rain_prior_30d_mm",
               "rain_total_mm", "rain_max_3d_mm", "rain_total_mm_obs",
               "rain_max_3d_mm_obs", "incidents", "any_incident",
               "chirps_days_used_in_3d"]]

    for col in ("rain_total_mm", "rain_max_3d_mm"):
        r = out[col].corr(out[f"{col}_obs"])
        rl = np.log1p(out[col]).corr(np.log1p(out[f"{col}_obs"]))
        print(f"  {col:15s} median forecast {out[col].median():6.1f}  observed "
              f"{out[f'{col}_obs'].median():6.1f}  r = {r:.2f} (log1p r = {rl:.2f})")
    print("  median weekly total, incident vs other weeks: forecast "
          f"{out.groupby('any_incident').rain_total_mm.median().round(1).to_dict()}, "
          f"observed {out.groupby('any_incident').rain_total_mm_obs.median().round(1).to_dict()}")
    out["week_start"] = out.week_start.dt.date
    out.round(2).to_csv(OUT, index=False)
    print(f"Saved {len(out):,} district-weeks to {OUT}")


if __name__ == "__main__":
    main()
