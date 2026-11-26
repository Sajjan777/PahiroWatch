"""
08c_imerg_weekly.py - Tier 2 weekly table with GPM IMERG instead of CHIRPS.

Daily district-mean IMERG V07 rainfall (02c exports, mm/day, UTC days like
CHIRPS) is turned into weekly rows with EXACTLY the same function as the main
table (08_trigger_series.build: Monday-start weeks, prior-N-day windows with no
overlap, BIPAD incidents by the district they are filed under, Nepal date).

Days with fewer than 48 half-hour images are set to missing (only the last,
partial export day, 2026-11-24, outside the weekly table's range).
rain_max_point_1d_mm is left empty: IMERG was exported as district means only
(the rain_core model does not use it).

Output: data/processed/trigger_weekly_imerg.csv (same columns as
trigger_weekly.csv). IMERG covers 2010-12-01 to 2026-11-24, i.e. every CHIRPS
week; weeks after the CHIRPS table's last week are kept in the file but
are not used in the comparison (10c uses only weeks both sources cover).
"""
import importlib

import pandas as pd

import config

s08 = importlib.import_module("08_trigger_series")

IMERG_FILES = sorted(config.GEE_ROUND2.glob("imerg_daily_*.csv"))
OUT = config.PROCESSED / "trigger_weekly_imerg.csv"
CHIRPS_WEEKLY = config.PROCESSED / "trigger_weekly.csv"
FULL_DAY = 48                      # half-hour images per complete UTC day


def main():
    d = pd.concat([pd.read_csv(f) for f in IMERG_FILES], ignore_index=True)
    d["date"] = s08.parse_dates(d["date"])
    if d.duplicated(["date", "district"]).any():
        raise SystemExit("Duplicate district-days in the IMERG files")
    partial = d.n_images < FULL_DAY
    print(f"IMERG: {len(IMERG_FILES)} files, {d.date.min().date()} to "
          f"{d.date.max().date()}, {len(d):,} district-days; "
          f"{partial.sum()} with < {FULL_DAY} images set to missing "
          f"({sorted(d.loc[partial, 'date'].dt.date.unique())})")
    d.loc[partial, "imerg_mm"] = float("nan")

    bp = s08.incidents()
    tables = []
    for name, part in d.groupby("district"):
        daily = (part.set_index("date")["imerg_mm"].rename("rain").to_frame()
                 .asfreq("D"))
        daily = daily.loc[:daily["rain"].last_valid_index()]
        daily["rain_point_max"] = float("nan")
        tables.append(s08.build(daily, bp[bp["district"] == name], "W-SUN",
                                "week").assign(district=name))
    out = pd.concat(tables, ignore_index=True)
    out.insert(0, "district", out.pop("district"))
    out = out.round(2)

    # check against the CHIRPS table on the weeks both cover
    ch = pd.read_csv(CHIRPS_WEEKLY)
    out["week_start"] = out["week_start"].astype(str)
    m = ch.merge(out, on=["district", "week_start"], suffixes=("_chirps", "_imerg"))
    # CHIRPS daily data end 2026-09-30, so the CHIRPS table's last week
    # (2026-09-28) holds only 3 days of rain and misses later incidents; it is
    # not a week both sources fully cover and is excluded from the checks
    # (10c excludes it from the comparison too)
    last = ch.week_start.max()
    print(f"{len(out):,} IMERG district-weeks ({out.week_start.min()} to "
          f"{out.week_start.max()}); {len(m):,} of {len(ch):,} CHIRPS "
          f"district-weeks matched; CHIRPS week {last} is partial (3 days)")
    m = m[m.week_start != last]
    same_target = (m.incidents_chirps == m.incidents_imerg).all()
    print(f"Incident counts identical on the {len(m):,} fully covered "
          f"district-weeks: {same_target}")
    if not same_target:
        raise SystemExit("Incident counts differ from trigger_weekly.csv")
    for col in ("rain_total_mm", "rain_max_3d_mm", "rain_prior_30d_mm"):
        r = m[f"{col}_chirps"].corr(m[f"{col}_imerg"])
        print(f"  {col:18s} median CHIRPS {m[f'{col}_chirps'].median():6.1f}  "
              f"IMERG {m[f'{col}_imerg'].median():6.1f}  r = {r:.2f}")
    yearly = m.groupby("year_chirps")[["rain_total_mm_chirps", "rain_total_mm_imerg"]].sum() / 6
    print("Mean annual district total (mm), CHIRPS vs IMERG:")
    print(yearly.round(0).astype(int).T.to_string())

    out.to_csv(OUT, index=False)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
