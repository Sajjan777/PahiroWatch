"""
08b_soil_moisture_weekly.py - add ERA5-Land soil moisture to the Tier 2 weekly table.

New columns in trigger_weekly_soil.csv:
  sm_root_before_week     root-zone (0-100 cm) moisture on the day before the
                          week starts: how wet the ground is going in, known
                          before the week, so it can be used for forecasting
  sm_surface_before_week  same for the top 0-7 cm
  sm_root_week_mean       mean root-zone moisture during the week (for comparison;
                          partly caused by that week's rain)

ERA5-Land days are UTC; the 5:45 h offset to Nepal time is ignored at this
daily, ~9 km scale.
"""
import pandas as pd

import config

SM_CSV = config.GEE_SOIL / "era5land_soilmoisture_daily.csv"
WEEKLY_IN = config.PROCESSED / "trigger_weekly.csv"
WEEKLY_OUT = config.PROCESSED / "trigger_weekly_soil.csv"
WEEK_COL = "week_start"      # Monday date column in trigger_weekly.csv
DIST_COL = "district"
# 02b exports config.DISTRICTS names; this only matters if a geoBoundaries
# shapeName ever ends up in the file instead
NAME_FIX = {"Kabherepalanchok": "Kavrepalanchok"}


def parse_dates(series):
    """GEE writes YYYY-MM-DD; a copy re-saved by Excel has M/D/YYYY
    (same rule as 08_trigger_series.py)."""
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.to_datetime(series, format=fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognised date format in {SM_CSV.name}")


sm = pd.read_csv(SM_CSV)
sm["date"] = parse_dates(sm["date"])
sm[DIST_COL] = sm[DIST_COL].replace(NAME_FIX)
wk = pd.read_csv(WEEKLY_IN, parse_dates=[WEEK_COL])

missing = set(wk[DIST_COL]) - set(sm[DIST_COL])
if missing:
    raise SystemExit(f"District names not found in soil-moisture file: "
                     f"{missing}. Fill NAME_FIX.")
dupes = sm.duplicated([DIST_COL, "date"]).sum()
if dupes:
    raise SystemExit(f"{dupes} duplicate district-days in {SM_CSV.name}")
print(f"Soil moisture: {sm['date'].min().date()} to {sm['date'].max().date()}, "
      f"{sm[DIST_COL].nunique()} districts, {len(sm):,} rows")

# moisture on the Sunday before each Monday-start week
before = sm.assign(**{WEEK_COL: sm["date"] + pd.Timedelta(days=1)}).rename(columns={
    "sm_root_0_100cm": "sm_root_before_week",
    "sm_surface_0_7cm": "sm_surface_before_week",
})[[DIST_COL, WEEK_COL, "sm_root_before_week", "sm_surface_before_week"]]

# mean moisture during the week
sm[WEEK_COL] = sm["date"] - pd.to_timedelta(sm["date"].dt.weekday, unit="D")
during = (sm.groupby([DIST_COL, WEEK_COL], as_index=False)["sm_root_0_100cm"].mean()
            .rename(columns={"sm_root_0_100cm": "sm_root_week_mean"}))

out = wk.merge(before, on=[DIST_COL, WEEK_COL], how="left").merge(during, on=[DIST_COL, WEEK_COL], how="left")

if len(out) != len(wk):
    raise SystemExit("Merge changed the number of district-weeks")
new_cols = ["sm_root_before_week", "sm_surface_before_week", "sm_root_week_mean"]
n_missing = out[new_cols].isna().sum()
print(f"{len(out):,} district-weeks; missing values per new column:")
print(n_missing.to_string())
print(out[new_cols].describe().round(3))
r = out["sm_root_before_week"].corr(out["rain_prior_30d_mm"])
print(f"Correlation sm_root_before_week vs rain_prior_30d_mm: {r:.2f}  "
      "(high = mostly the same signal)")
# sm_root_week_mean is NOT a predictor (partly caused by that week's rain);
# its correlations are reported for comparison only
for col in ("rain_total_mm", "rain_prior_30d_mm", "sm_root_before_week"):
    print(f"Correlation sm_root_week_mean vs {col}: "
          f"{out['sm_root_week_mean'].corr(out[col]):.2f}")

out[new_cols] = out[new_cols].round(4)
out[WEEK_COL] = out[WEEK_COL].dt.date
out.to_csv(WEEKLY_OUT, index=False)
print("Wrote", WEEKLY_OUT)
