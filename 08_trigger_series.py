"""Step 8 (hybrid plan, Tier 2): weekly and monthly rainfall-trigger tables.

Rainfall: CHIRPS daily values at the points inside each district, averaged to
one series per district (plus the wettest single point each day).
Target: BIPAD landslide incidents filed under that district, by local
(Nepal) date.

Outputs (one row per district and period, `district` column first):
  data/processed/trigger_weekly.csv    one row per district-week (Mon-Sun)
  data/processed/trigger_monthly.csv   one row per district-month

Rainfall columns:
  rain_total_mm          total in the period (district mean)
  rain_max_1d_mm         wettest day in the period (district mean)
  rain_max_point_1d_mm   wettest day at any single CHIRPS point
  rain_max_3d_mm         wettest 3-day total in the period
  rain_prior_{N}d_mm     total over the N days BEFORE the period starts
                         (antecedent wetness; no overlap with the period)
Target columns: incidents, any_incident, deaths, missing, injured.

Caveat: BIPAD reporting grows over time (more records since 2020), so keep
`year` as a feature or validate on later years only.
"""
import geopandas as gpd
import pandas as pd
from shapely.geometry import shape
import json

import config

DAILY_FILE = config.RAW / "gee" / "rain_daily_points.csv"
WEEKLY_FILE = config.PROCESSED / "trigger_weekly.csv"
MONTHLY_FILE = config.PROCESSED / "trigger_monthly.csv"
PRIOR_DAYS = (7, 14, 30, 60, 90)


def parse_dates(series):
    """GEE writes YYYY-MM-DD; a copy re-saved by Excel has M/D/YYYY."""
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.to_datetime(series, format=fmt)
        except ValueError:
            continue
    raise ValueError("unrecognised date format in rain_daily_points.csv")


def daily_rainfall():
    """One daily series per district: {district: DataFrame(rain, rain_point_max)}."""
    df = pd.read_csv(DAILY_FILE, usecols=["date", "precipitation", ".geo"])
    df["date"] = parse_dates(df["date"])
    geo = df[".geo"].drop_duplicates()
    pts = gpd.GeoDataFrame({".geo": geo.values}, geometry=geo.map(
        lambda g: shape(json.loads(g))).values, crs="EPSG:4326")
    district = gpd.read_file(config.BOUNDARY_FILE).to_crs("EPSG:4326")
    lookup = gpd.sjoin(pts, district[["district", "geometry"]],
                       predicate="within").set_index(".geo")["district"]
    df["district"] = df[".geo"].map(lookup)
    df = df.dropna(subset=["district"])
    print("CHIRPS points per district:")
    print(lookup.value_counts().to_string())
    out = {}
    for name, part in df.groupby("district"):
        daily = part.groupby("date")["precipitation"].agg(["mean", "max"])
        daily.columns = ["rain", "rain_point_max"]
        out[name] = daily.asfreq("D")
    return out


def incidents():
    bp = pd.read_csv(config.BIPAD_FILE)
    local = pd.to_datetime(bp["incident_on"], utc=True).dt.tz_convert(
        "Asia/Kathmandu")
    bp["date"] = local.dt.tz_localize(None).dt.normalize()
    return bp


def build(daily, bp, freq, label):
    rain = daily["rain"]
    period = rain.resample(freq)
    out = pd.DataFrame({
        "rain_total_mm": period.sum(),
        "rain_max_1d_mm": period.max(),
        "rain_max_point_1d_mm": daily["rain_point_max"].resample(freq).max(),
        "rain_max_3d_mm": rain.rolling(3).sum().resample(freq).max(),
    })
    starts = out.index if label == "week" else out.index.to_period(
        "M").to_timestamp()
    if label == "week":                       # resample labels week END
        starts = out.index - pd.Timedelta(days=6)
    cum = rain.cumsum()
    for n in PRIOR_DAYS:
        end = starts - pd.Timedelta(days=1)
        begin = starts - pd.Timedelta(days=n + 1)
        out[f"rain_prior_{n}d_mm"] = (cum.reindex(end).values
                                      - cum.reindex(begin).values)

    ev = bp.set_index("date").sort_index()
    ev = ev[(ev.index >= daily.index.min()) & (ev.index <= daily.index.max())]
    grouped = ev.resample(freq)
    out["incidents"] = grouped["id"].count().reindex(out.index).fillna(0)
    for col in ("deaths", "missing", "injured"):
        out[col] = grouped[col].sum().reindex(out.index).fillna(0)
    out["any_incident"] = (out["incidents"] > 0).astype(int)

    out.insert(0, f"{label}_start", starts.date)
    out.insert(1, "year", starts.year)
    out.insert(2, "month", starts.month)
    out = out.reset_index(drop=True)
    out = out.dropna(subset=[f"rain_prior_{max(PRIOR_DAYS)}d_mm"])
    int_cols = ["incidents", "deaths", "missing", "injured"]
    out[int_cols] = out[int_cols].astype(int)
    return out


def main():
    daily_by_district = daily_rainfall()
    bp = incidents()
    any_daily = next(iter(daily_by_district.values()))
    print(f"Rainfall {any_daily.index.min().date()} to "
          f"{any_daily.index.max().date()}; BIPAD incidents: {len(bp)}")

    for freq, label, path in (("W-SUN", "week", WEEKLY_FILE),
                              ("MS", "month", MONTHLY_FILE)):
        # incidents are matched to the BIPAD district they are filed under
        table = pd.concat([
            build(daily, bp[bp["district"] == name], freq, label)
            .assign(district=name)
            for name, daily in daily_by_district.items()], ignore_index=True)
        table.insert(0, "district", table.pop("district"))
        table.round(2).to_csv(path, index=False)
        print(table.groupby("district")["any_incident"]
              .agg(["size", "sum"]).rename(columns={
                  "size": f"{label}s", "sum": "with incident"}).to_string())
        pos = table["any_incident"].sum()
        print(f"Saved {len(table):,} {label}s to {path}: {pos} with at least "
              f"one incident ({pos / len(table):.1%}), "
              f"{table['incidents'].sum()} incidents in total")
        if label == "week":
            print("  Median rainfall, weeks with vs without incidents:")
            cols = ["rain_total_mm", "rain_max_1d_mm", "rain_max_3d_mm",
                    "rain_prior_30d_mm", "rain_prior_60d_mm"]
            print(table.groupby("any_incident")[cols].median().T
                  .rename(columns={0: "no incident", 1: "incident"})
                  .round(1).to_string())


if __name__ == "__main__":
    main()
