"""
live_update.py - LIVE daily update (runs by itself at 6 AM, see run_live_update.bat).

Fetches the newest data with NO manual download (Earth Engine values come
straight back with getInfo, nothing goes through Google Drive) and scores
(a) the LAST 7 DAYS (nowcast) and (b) the NEXT 7 DAYS (GFS outlook). Writes
ONLY to data/live/; the files behind the published results (data/raw,
data/processed) are read, never changed. Each part runs on its own: if one
source fails, the others still run and the error goes to data/live/live_update.log.

1. IMERG V07 rain, daily district means (same method as gee_round2.py:
   mean of the half-hour images x 24, UTC days, districts simplified 0.0005 deg,
   reduceRegions at 5 km). The last REFRESH_DAYS are fetched again every run,
   because NASA replaces quick ("provisional") IMERG days with final ones later.
   -> imerg_daily_live.csv
2. SMAP L4 soil moisture (NASA/SMAP/SPL4SMGP/008, 3-hourly, 9 km), daily
   district means of sm_surface (0-5 cm) and sm_rootzone (0-100 cm), m3/m3.
   Model + satellite product (see README), shown for information only: it is
   NOT used by the trigger model (soil test: no clear gain).
   -> smap_daily_live.csv
3. GFS 0.25 deg forecast (NOAA/GFS0P25, as gee_round2.py): the newest 00 UTC
   run that has all 32 six-hour buckets (forecast hours 6..192 = the run day
   and the 7 days after it), plus hours 6..24 of the GFS_LOOKBACK earlier 00 UTC
   runs (used only to fill days IMERG has not delivered yet, see 7).
   -> gfs_runs_live.csv
4. BIPAD landslide incidents, full refresh from the public API (bipad.py
   functions). -> bipad_incidents_live.csv
5. Weekly IMERG table (trigger_series.build, unchanged) with IMERG history from
   data/raw/gee_round2 + the live days. Only complete weeks (all 7 days with
   >= USABLE_DAY of 48 half-hour images). Kept as weekly history for the
   dashboard chart.
   -> trigger_weekly_imerg_live.csv, trigger_predictions_live.csv
6. NOWCAST, rolling 7 days: for every day E, the window E-6..E gets the same
   three features as a Monday-Sunday week (total, wettest 3 days incl. the 2
   days before the window, the 30 days before the window), from usable IMERG
   days only. The newest window ends on the newest usable IMERG day (about
   1-2 days ago) instead of last Sunday. Same model as the weekly table; a
   window that ends on a Sunday reproduces that week's row exactly (checked
   every run). -> rolling_7d_live.csv
7. OUTLOOK, next 7 days: rain this week and wettest 3 days from the newest
   GFS run (forecast hours 30..192 = the 7 UTC days after the run day, the same
   lead times as round-2 variant f), the 30 days before from IMERG. Days in the
   30-day / 3-day lead-in that IMERG has not delivered yet are filled with the
   GFS 0-24 h forecast of that day's own 00 UTC run (counted in gap_days_gfs),
   else with a partial IMERG day (gap_days_partial).
   NOT validated for this model: variant f tested GFS inputs with the CHIRPS
   model (test ROC 0.830 vs 0.833 observed, about twice as many alerts).
   -> outlook_live.csv
8. LIVE trigger model = round-2 variant e) refitted like p_adjusted:
   rain_core + district + year, unweighted, year fixed at 2025, trained on the
   FROZEN data/processed/trigger_weekly_imerg.csv (weeks before 2026-09-28,
   the same weeks round 2 compared). Elevated if p >= 67th percentile of its
   own training predictions (same rule as classes_exposure.py).
   Weaker than the main CHIRPS model (test ROC 0.815 vs 0.834); used because
   CHIRPS v2 in Earth Engine stopped at 2026-09-30.
9. Maps, rewritten every run (so a later IMERG correction also reaches them):
   risk_now_live.tif + risk_class_now_live.tif (last 7 days) and
   risk_class_outlook_live.tif (next 7 days), like risk_map.py /
   classes_exposure.py. -> latest_status.csv (one row per district, both).

Usage:  python live_update.py          (normally started by Task Scheduler)
"""
import json
import logging
import sys
import traceback
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config

LIVE = config.ROOT / "data" / "live"
LIVE.mkdir(parents=True, exist_ok=True)
IMERG_LIVE = LIVE / "imerg_daily_live.csv"
SMAP_LIVE = LIVE / "smap_daily_live.csv"
GFS_LIVE = LIVE / "gfs_runs_live.csv"
BIPAD_LIVE = LIVE / "bipad_incidents_live.csv"
WEEKLY_LIVE = LIVE / "trigger_weekly_imerg_live.csv"
PRED_LIVE = LIVE / "trigger_predictions_live.csv"
ROLLING_LIVE = LIVE / "rolling_7d_live.csv"
OUTLOOK_LIVE = LIVE / "outlook_live.csv"
NOW_IDX = LIVE / "risk_now_live.tif"
NOW_CLS = LIVE / "risk_class_now_live.tif"
OUTLOOK_CLS = LIVE / "risk_class_outlook_live.tif"
STATUS = LIVE / "latest_status.csv"
LOG = LIVE / "live_update.log"

IMERG_ID = "NASA/GPM_L3/IMERG_V07"
SMAP_ID = "NASA/SMAP/SPL4SMGP/008"
GFS_ID = "NOAA/GFS0P25"
GFS_BAND = "total_precipitation_surface"
GFS_HOURS = list(range(6, 193, 6))      # 32 six-hour buckets: run day + 7 days
GFS_GAP_HOURS = list(range(6, 25, 6))   # run day only (fills IMERG gap days)
GFS_LOOKBACK = 3                        # earlier 00 UTC runs searched / used
LIVE_START = "2026-11-01"      # first live day (raw IMERG files end 2026-11-24)
SMAP_START = "2026-01-01"      # soil moisture history kept in the live file
REFRESH_DAYS = 60              # re-fetch window (provisional -> final IMERG)
CHUNK_DAYS = 10                # days per Earth Engine request (30 hit "Too many concurrent aggregations")
FULL_DAY = 48                  # half-hour IMERG images in a complete UTC day
# A day with >= USABLE_DAY images (18 h) is used: the daily value is the MEAN
# rate x 24, so a few missing half-hours do not bias it. Earth Engine's IMERG
# has such short days that stay short (2026-11-24/25/26: 46/38/45 images);
# requiring all 48 would stop every 7-day window at the first one.
USABLE_DAY = 36
REDUCE_SCALE = 5000            # m, as gee_round2.py
SMAP_SCALE = 9000              # m, native SMAP L4 grid
TRAIN_BEFORE = "2026-09-28"    # round-2 comparison weeks (last full CHIRPS week)
FEATS_RAIN = ["rain_total_mm", "rain_max_3d_mm", "rain_prior_30d_mm"]

log = logging.getLogger("live")


def setup_log():
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(LOG, encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


# ---- Earth Engine helpers ------------------------------------------------------
def ee_districts():
    import ee
    ee.Initialize(project=config.GEE_PROJECT)
    # config.read_boundary works even when Smart App Control blocks pyproj
    gdf = config.read_boundary(4326)[["district", "geometry"]]
    gdf["geometry"] = gdf.geometry.simplify(0.0005)   # as gee_round2.py
    return ee, ee.FeatureCollection(json.loads(gdf.to_json()))


def get_info_retry(obj, tries=6):
    """getInfo with waits of 30, 60, 120 ... s when Earth Engine says it is
    busy (HTTP 429 'Too many concurrent aggregations' / quota)."""
    import time
    for k in range(tries):
        try:
            return obj.getInfo()
        except Exception as e:                       # ee.EEException
            busy = any(s in str(e) for s in ("Too many concurrent", "429", "quota"))
            if not busy or k == tries - 1:
                raise
            wait = 30 * 2 ** k
            log.info(f"    Earth Engine busy ({str(e)[:60]}); retry in {wait} s")
            time.sleep(wait)


def fetch_daily(ee, districts, begin, end, one_day, chunk_days=CHUNK_DAYS):
    """Run one_day(date) for every day in [begin, end) and return a table;
    one getInfo per chunk_days days."""
    rows = []
    day = pd.Timestamp(begin)
    end = pd.Timestamp(end)
    while day < end:
        stop = min(day + pd.Timedelta(days=chunk_days), end)
        n = (stop - day).days
        d0s = ee.List.sequence(0, n - 1).map(
            lambda i: ee.Date(str(day.date())).advance(i, "day"))
        fc = ee.FeatureCollection(d0s.map(lambda d: one_day(ee.Date(d)))).flatten()
        rows += [f["properties"] for f in get_info_retry(fc)["features"]]
        log.info(f"    fetched {day.date()} to {(stop - pd.Timedelta(days=1)).date()}")
        day = stop
    return pd.DataFrame(rows)


def merge_save(new, path, key=("date", "district")):
    """New rows replace old rows with the same key; returns the merged table."""
    str_cols = {k: str for k in key if k.endswith("date")}
    if path.exists() and len(new):
        old = pd.read_csv(path, dtype=str_cols)
        new = pd.concat([old[~old.set_index(list(key)).index.isin(
            new.set_index(list(key)).index)], new], ignore_index=True)
    elif path.exists():
        new = pd.read_csv(path, dtype=str_cols)
    new = new.sort_values(list(key)).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def fetch_start(path, first, complete_col=None, complete_value=None):
    """Start of the fetch window: the first live day if there is no file yet,
    otherwise the earlier of (first missing/incomplete day, today - REFRESH_DAYS)."""
    if not path.exists():
        return first
    d = pd.read_csv(path, dtype={"date": str})
    if complete_col:
        d = d[d[complete_col] >= complete_value]
    last = pd.Timestamp(d.date.max()) if len(d) else pd.Timestamp(first)
    refresh = pd.Timestamp(date.today()) - pd.Timedelta(days=REFRESH_DAYS)
    return str(max(pd.Timestamp(first), min(last + pd.Timedelta(days=1), refresh)).date())


# ---- 1. IMERG ------------------------------------------------------------------
def update_imerg():
    ee, districts = ee_districts()
    col = ee.ImageCollection(IMERG_ID).select("precipitation")

    def one_day(d0):
        day = col.filterDate(d0, d0.advance(1, "day"))
        mm = ee.Image(ee.Algorithms.If(
            day.size().gt(0), day.mean().multiply(24),
            ee.Image.constant(0).updateMask(0))).rename("imerg_mm")
        stats = mm.reduceRegions(collection=districts, reducer=ee.Reducer.mean(),
                                 scale=REDUCE_SCALE)
        n_final = day.filter(ee.Filter.eq("status", "permanent")).size()
        return stats.map(lambda f: ee.Feature(None, {
            "date": d0.format("YYYY-MM-dd"), "district": f.get("district"),
            "imerg_mm": f.get("mean"), "n_images": day.size(),
            "n_final": n_final}))

    begin = fetch_start(IMERG_LIVE, LIVE_START, "n_images", FULL_DAY)
    end = str(date.today() + timedelta(days=1))
    log.info(f"IMERG: fetching {begin} to today")
    new = fetch_daily(ee, districts, begin, end, one_day)
    if len(new):
        new = new[new.n_images > 0][["date", "district", "imerg_mm",
                                     "n_images", "n_final"]]
    d = merge_save(new, IMERG_LIVE)
    full = d[d.n_images >= FULL_DAY]
    log.info(f"IMERG: {len(d)} live district-days, last complete day "
             f"{full.date.max() if len(full) else 'none'}")


# ---- 2. SMAP soil moisture -----------------------------------------------------
def update_smap():
    ee, districts = ee_districts()
    col = ee.ImageCollection(SMAP_ID).select(["sm_surface", "sm_rootzone"])

    def one_day(d0):
        day = col.filterDate(d0, d0.advance(1, "day"))
        img = ee.Image(ee.Algorithms.If(
            day.size().gt(0), day.mean(),
            ee.Image.constant([0, 0]).rename(["sm_surface", "sm_rootzone"])
            .updateMask(0)))
        stats = img.reduceRegions(collection=districts, reducer=ee.Reducer.mean(),
                                  scale=SMAP_SCALE)
        return stats.map(lambda f: ee.Feature(None, {
            "date": d0.format("YYYY-MM-dd"), "district": f.get("district"),
            "sm_surface": f.get("sm_surface"), "sm_rootzone": f.get("sm_rootzone"),
            "n_images": day.size()}))

    begin = fetch_start(SMAP_LIVE, SMAP_START, "n_images", 8)
    end = str(date.today() + timedelta(days=1))
    log.info(f"SMAP: fetching {begin} to today")
    new = fetch_daily(ee, districts, begin, end, one_day)
    if len(new):
        new = new[new.n_images > 0][["date", "district", "sm_surface",
                                     "sm_rootzone", "n_images"]]
    d = merge_save(new, SMAP_LIVE)
    log.info(f"SMAP: {len(d)} district-days, last day {d.date.max()}")


# ---- 3. GFS forecast -------------------------------------------------------------
def update_gfs():
    ee, districts = ee_districts()
    col = ee.ImageCollection(GFS_ID).select(GFS_BAND)
    have = (pd.read_csv(GFS_LIVE, dtype={"run_date": str}) if GFS_LIVE.exists()
            else pd.DataFrame(columns=["run_date", "forecast_hours"]))
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    runs = [today - pd.Timedelta(days=k) for k in range(GFS_LOOKBACK + 2)]

    def buckets(run, hours):
        return (col.filter(ee.Filter.eq("creation_time", int(run.timestamp() * 1000)))
                   .filter(ee.Filter.inList("forecast_hours", hours)))

    # newest 00 UTC run with all buckets (a run takes some hours to arrive)
    latest = next((r for r in runs if get_info_retry(
        buckets(r, GFS_HOURS).size()) == len(GFS_HOURS)), None)
    if latest is None:
        raise RuntimeError(f"no complete 00 UTC GFS run since {runs[-1].date()}")
    want = {latest: GFS_HOURS}
    want.update({r: GFS_GAP_HOURS for r in runs
                 if latest - pd.Timedelta(days=GFS_LOOKBACK) <= r < latest})

    rows = []
    for run, hours in want.items():
        rd = str(run.date())
        got = set(have.loc[have.run_date == rd, "forecast_hours"].astype(int))
        need = [h for h in hours if h not in got]
        if not need:
            continue

        def one_step(img, rd=rd):
            stats = img.rename("gfs_mm").reduceRegions(
                collection=districts, reducer=ee.Reducer.mean(), scale=REDUCE_SCALE)
            return stats.map(lambda f: ee.Feature(None, {
                "run_date": rd, "forecast_hours": img.get("forecast_hours"),
                "district": f.get("district"), "gfs_mm": f.get("mean")}))
        fc = buckets(run, need).map(one_step).flatten()
        rows += [f["properties"] for f in get_info_retry(fc)["features"]]
        log.info(f"    GFS run {rd} 00 UTC: {len(need)} buckets fetched")
    new = pd.DataFrame(rows, columns=["run_date", "forecast_hours", "district", "gfs_mm"])
    new["forecast_hours"] = new["forecast_hours"].astype(int)
    merge_save(new, GFS_LIVE, key=("run_date", "district", "forecast_hours"))
    log.info(f"GFS: newest complete 00 UTC run {latest.date()}")


# ---- 4. BIPAD ------------------------------------------------------------------
def update_bipad():
    import bipad
    hazard_id, _ = bipad.lookup_id("hazard", "landslide")
    frames = []
    for name, (_, match) in config.DISTRICTS.items():
        district_id, _ = bipad.lookup_id("district", match)
        part = pd.DataFrame([bipad.to_row(r) for r in bipad.fetch(hazard_id, district_id)])
        if len(part):
            frames.append(part.assign(district=name))
    if not frames:
        raise RuntimeError("BIPAD returned no incidents; kept the old file")
    df = pd.concat(frames, ignore_index=True)
    dates = pd.to_datetime(df["incident_on"], errors="coerce", utc=True)
    df = df[dates >= pd.Timestamp(config.DAILY_START, tz="UTC")]
    df = df.drop_duplicates("id").sort_values("incident_on")
    df.to_csv(BIPAD_LIVE, index=False)
    log.info(f"BIPAD: {len(df)} incidents, newest {df.incident_on.max()[:10]}")


# ---- shared inputs -------------------------------------------------------------
def daily_imerg():
    """IMERG daily district rain: history (data/raw/gee_round2) + live days,
    with n_images; incomplete days are kept here, callers decide."""
    hist = pd.concat([pd.read_csv(f) for f in sorted(config.GEE_ROUND2.glob(
        "imerg_daily_*.csv"))], ignore_index=True)
    live = pd.read_csv(IMERG_LIVE)
    d = pd.concat([hist[~hist.date.isin(live.date)], live], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    return d


def load_bipad():
    bp_file = BIPAD_LIVE if BIPAD_LIVE.exists() else config.BIPAD_FILE
    bp = pd.read_csv(bp_file)
    local = pd.to_datetime(bp["incident_on"], utc=True).dt.tz_convert("Asia/Kathmandu")
    bp["date"] = local.dt.tz_localize(None).dt.normalize()
    return bp, bp_file.name


def complete_rain(d):
    """date x district table of usable IMERG days (NaN where too incomplete)."""
    full = d[d.n_images >= USABLE_DAY]
    short = sorted(full.loc[full.n_images < FULL_DAY, "date"].dt.date.unique())
    if short:
        log.info(f"IMERG days used with < {FULL_DAY} images: {[str(s) for s in short]}")
    return full.pivot(index="date", columns="district", values="imerg_mm").asfreq("D")


# ---- 5. weekly table -----------------------------------------------------------
def build_weekly(d, bp, bp_name):
    import trigger_series as ts
    d = d.copy()
    d.loc[d.n_images < USABLE_DAY, "imerg_mm"] = np.nan
    tables = []
    for name, part in d.groupby("district"):
        daily = part.set_index("date")["imerg_mm"].rename("rain").to_frame().asfreq("D")
        last = daily["rain"].last_valid_index()
        last_sunday = last - pd.Timedelta(days=(last.weekday() + 1) % 7)
        daily = daily.loc[:last_sunday]            # complete weeks only
        daily["rain_point_max"] = np.nan
        tables.append(ts.build(daily, bp[bp["district"] == name]).assign(district=name))
    out = pd.concat(tables, ignore_index=True)
    out.insert(0, "district", out.pop("district"))
    out = out.dropna(subset=FEATS_RAIN)
    out.round(2).to_csv(WEEKLY_LIVE, index=False)
    log.info(f"Weekly: {len(out)} district-weeks, newest complete week "
             f"{out.week_start.max()} (incidents from {bp_name})")
    return out


# ---- 8. live trigger model ------------------------------------------------------
def live_model():
    """Returns score(df) -> p and the Elevated cut-off."""
    import train_trigger as tt
    train = pd.read_csv(config.PROCESSED / "trigger_weekly_imerg.csv",
                        parse_dates=["week_start"])
    train = train[train.week_start < TRAIN_BEFORE].dropna(subset=tt.RAIN_CORE)
    feats = tt.RAIN_CORE + tt.DIST + ["year"]

    def design(df):
        x = df[tt.RAIN_CORE].copy()
        for name, col in zip(config.DISTRICTS, tt.DIST):
            x[col] = (df["district"] == name).astype(float).to_numpy()
        x["year"] = tt.REPORTING_YEAR
        return x[feats]

    x_train = design(train).assign(year=train["year"].to_numpy())
    model = tt.make_model(feats, weighted=False).fit(x_train, train[tt.TARGET])
    p_cut = float(np.quantile(model.predict_proba(design(train))[:, 1],
                              config.TRIGGER_QUANTILE))
    log.info(f"Trigger model: trained on {len(train)} IMERG district-weeks, "
             f"Elevated if p >= {p_cut:.3f}")
    return (lambda df: model.predict_proba(design(df))[:, 1]), p_cut


def predict_weekly(weekly, score, p_cut):
    first_week = pd.Timestamp(config.week_start(LIVE_START))
    wk = weekly[pd.to_datetime(weekly.week_start) >= first_week].copy()
    wk["p_live"] = score(wk)
    wk["trigger_level"] = np.where(wk.p_live >= p_cut, "Elevated", "Low")
    wk["trigger_cutoff"] = round(p_cut, 4)
    cols = ["district", "week_start"] + FEATS_RAIN + [
        "incidents", "p_live", "trigger_level", "trigger_cutoff"]
    wk[cols].round(4).to_csv(PRED_LIVE, index=False)
    log.info(f"Weekly: {len(wk)} live district-weeks predicted")


# ---- 6. nowcast, rolling 7 days ---------------------------------------------------
def rolling_nowcast(d, bp, weekly, score, p_cut):
    rain = complete_rain(d)
    frames = []
    for name in config.DISTRICTS:
        r = rain[name].loc[:rain[name].last_valid_index()]
        f = pd.DataFrame({
            "rain_total_mm": r.rolling(7).sum(),
            # wettest 3-day sum ending on any day of the window (as trigger_series)
            "rain_max_3d_mm": r.rolling(3).sum().rolling(7).max(),
            # the 30 days before the window (window = E-6..E)
            "rain_prior_30d_mm": r.rolling(30).sum().shift(7)})
        inc = (bp[bp.district == name].groupby("date").size()
               .reindex(r.index, fill_value=0))
        f["incidents"] = inc.rolling(7).sum()
        f = f.dropna(subset=FEATS_RAIN)
        f = f[f.index >= pd.Timestamp(LIVE_START)]
        frames.append(f.rename_axis("window_end").reset_index().assign(district=name))
    out = pd.concat(frames, ignore_index=True)

    # check: a window ending on a Sunday must equal that week's weekly row
    wk = weekly.assign(window_end=pd.to_datetime(weekly.week_start) + pd.Timedelta(days=6))
    both = out.merge(wk, on=["district", "window_end"], suffixes=("", "_wk"))
    cols = FEATS_RAIN + ["incidents"]
    bad = ~np.isclose(both[cols].to_numpy(float),
                      both[[c + "_wk" for c in cols]].to_numpy(float), atol=0.01)
    if bad.any():
        raise RuntimeError(f"rolling windows differ from the weekly table in "
                           f"{int(bad.any(axis=1).sum())} of {len(both)} Sunday windows")

    out["window_start"] = out.window_end - pd.Timedelta(days=6)
    out["p_live"] = score(out)
    out["trigger_level"] = np.where(out.p_live >= p_cut, "Elevated", "Low")
    out["trigger_cutoff"] = round(p_cut, 4)
    out = out[["district", "window_start", "window_end"] + cols +
              ["p_live", "trigger_level", "trigger_cutoff"]]
    out["incidents"] = out["incidents"].astype(int)
    for c in ("window_start", "window_end"):
        out[c] = out[c].dt.date
    out.round(4).sort_values(["window_end", "district"]).to_csv(ROLLING_LIVE, index=False)
    log.info(f"Nowcast: {len(out)} rolling windows ({len(both)} Sunday windows "
             f"match the weekly table), newest ends {out.window_end.max()}")
    # newest window that every district has
    end = out.groupby("district").window_end.max().min()
    return out[out.window_end == end].set_index("district")


# ---- 7. outlook, next 7 days -------------------------------------------------------
def gfs_by_day(g, run_date, hours):
    """{(district, date): mm} for the given forecast hours of one run;
    hours 6..24 -> run day, 30..48 -> next day, ..."""
    part = g[(g.run_date == run_date) & g.forecast_hours.isin(hours)]
    days = pd.Timestamp(run_date) + pd.to_timedelta((part.forecast_hours - 1) // 24, unit="D")
    return part.assign(date=days).groupby(["district", "date"]).gfs_mm.sum().to_dict()


def outlook(d, score, p_cut):
    g = pd.read_csv(GFS_LIVE, dtype={"run_date": str})
    size = g.groupby("run_date").size()
    full = size[size == len(GFS_HOURS) * len(config.DISTRICTS)].index
    if not len(full):
        raise RuntimeError("no complete GFS run in gfs_runs_live.csv")
    run = max(full)
    R = pd.Timestamp(run)
    future = gfs_by_day(g, run, GFS_HOURS)
    gap = {}
    for k in range(GFS_LOOKBACK + 1):                  # day-0 forecasts per run
        gap.update(gfs_by_day(g, str((R - pd.Timedelta(days=k)).date()), GFS_GAP_HOURS))
    obs = d.set_index(["district", "date"])[["imerg_mm", "n_images"]]

    lead = pd.date_range(R - pd.Timedelta(days=29), R)          # 30 days before
    days = pd.date_range(R + pd.Timedelta(days=1), periods=7)   # the outlook week
    rows = []
    for name in config.DISTRICTS:
        s, n_gfs, n_part = {}, 0, 0
        for day in lead:
            key = (name, day)
            if key in obs.index and obs.loc[key, "n_images"] >= USABLE_DAY:
                s[day] = obs.loc[key, "imerg_mm"]
            elif key in gap:
                s[day], n_gfs = gap[key], n_gfs + 1
            elif key in obs.index:
                s[day], n_part = obs.loc[key, "imerg_mm"], n_part + 1
            else:
                raise RuntimeError(f"{name}: no IMERG or GFS rain for {day.date()}")
        for day in days:
            s[day] = future[(name, day)]
        s = pd.Series(s).sort_index()
        rows.append({"district": name, "gfs_run": run,
                     "outlook_start": days[0].date(), "outlook_end": days[-1].date(),
                     "rain_total_mm": s[days].sum(),
                     "rain_max_3d_mm": s.rolling(3).sum()[days].max(),
                     "rain_prior_30d_mm": s[lead].sum(),
                     "gap_days_gfs": n_gfs, "gap_days_partial": n_part})
    out = pd.DataFrame(rows)
    out["p_outlook"] = score(out)
    out["outlook_level"] = np.where(out.p_outlook >= p_cut, "Elevated", "Low")
    merge_save(out.round(4), OUTLOOK_LIVE, key=("gfs_run", "district"))
    log.info(f"Outlook: GFS run {run} 00 UTC, {days[0].date()} to {days[-1].date()}; "
             f"lead-in days filled with GFS {out.gap_days_gfs.max()}, "
             f"partial IMERG {out.gap_days_partial.max()}")
    return out.set_index("district")


# ---- 9. maps + status -----------------------------------------------------------------
def write_maps(p, levels, label, idx_path, cls_path):
    """Risk index (optional) and risk class maps for one set of district
    probabilities p / trigger levels (Series indexed by district)."""
    import rasterio
    import classes_exposure as ce
    with rasterio.open(config.PROCESSED / "susceptibility_30m.tif") as src:
        sus, profile, transform = src.read(1), src.profile.copy(), src.transform
    codes = config.district_codes(sus.shape, transform, profile["crs"])
    tags = {f"p_{n}": f"{p[n]:.4f}" for n in config.DISTRICTS}
    if idx_path is not None:
        p_by_code = np.full(len(config.DISTRICTS) + 1, np.nan, dtype="float32")
        for i, name in enumerate(config.DISTRICTS, start=1):
            p_by_code[i] = p[name]
        risk = (sus * p_by_code[codes]).astype("float32")
        with rasterio.open(idx_path, "w", **profile) as dst:
            dst.write(risk, 1)
            dst.set_band_description(1, f"live_risk_index_{label}")
            dst.update_tags(window=label, formula="susceptibility_index * p(district)", **tags)
        del risk
    del sus
    with rasterio.open(config.PROCESSED / "susceptibility_class_30m.tif") as src:
        sus_cls = src.read(1)
    risk_cls = np.zeros(sus_cls.shape, dtype="uint8")
    for d_code, name in enumerate(config.DISTRICTS, start=1):
        mapping = (ce.SUS_TO_RISK_ELEVATED if levels[name] == "Elevated"
                   else {k: 1 for k in config.SUS_LABELS})
        in_d = codes == d_code
        for s, rc in mapping.items():
            risk_cls[in_d & (sus_cls == s)] = rc
    ce.write_class(cls_path, risk_cls, profile, f"live_risk_class_{label}")
    with rasterio.open(cls_path, "r+") as dst:
        dst.update_tags(window=label, **tags)
    log.info(f"Map saved: {cls_path.name}" + (f", {idx_path.name}" if idx_path else ""))


def write_status(now, out):
    status = now.reset_index()[["district", "window_start", "window_end"] + FEATS_RAIN +
                               ["incidents", "p_live", "trigger_level", "trigger_cutoff"]]
    if out is not None:
        o = out[["gfs_run", "outlook_start", "outlook_end", "rain_total_mm",
                 "rain_max_3d_mm", "rain_prior_30d_mm", "gap_days_gfs", "p_outlook",
                 "outlook_level"]].rename(columns={c: "outlook_" + c for c in FEATS_RAIN})
        status = status.merge(o, left_on="district", right_index=True, how="left")
    smap = pd.read_csv(SMAP_LIVE) if SMAP_LIVE.exists() else pd.DataFrame()
    if len(smap):
        last = smap[smap.date == smap.date.max()].set_index("district")
        status["smap_date"] = smap.date.max()
        status["sm_surface"] = status.district.map(last.sm_surface)
        status["sm_rootzone"] = status.district.map(last.sm_rootzone)
    status["updated"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    status.round(4).to_csv(STATUS, index=False)
    for _, r in status.iterrows():
        msg = (f"  {r.district:15s} last 7 d {r.rain_total_mm:6.1f} mm "
               f"p {r.p_live:.3f} {r.trigger_level}")
        if out is not None:
            msg += (f" | next 7 d {r.outlook_rain_total_mm:6.1f} mm "
                    f"p {r.p_outlook:.3f} {r.outlook_level}")
        log.info(msg)


def run(name, func, *args):
    try:
        return func(*args)
    except Exception as err:
        log.error(f"{name} FAILED: {err}")
        log.debug(traceback.format_exc())
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        return None


def main():
    setup_log()
    log.info("==== live update start ====")
    run("IMERG", update_imerg)
    run("SMAP", update_smap)
    run("GFS", update_gfs)
    run("BIPAD", update_bipad)
    if not IMERG_LIVE.exists():
        log.error("No IMERG data; stopping before the model")
        return
    d = daily_imerg()
    bp, bp_name = load_bipad()
    weekly = run("Weekly table", build_weekly, d, bp, bp_name)
    model = run("Trigger model", live_model)
    if model is None:
        return
    score, p_cut = model
    if weekly is not None:
        run("Weekly predictions", predict_weekly, weekly, score, p_cut)
    now = (run("Nowcast", rolling_nowcast, d, bp, weekly, score, p_cut)
           if weekly is not None else None)
    out = run("Outlook", outlook, d, score, p_cut) if GFS_LIVE.exists() else None
    if now is None:
        log.error("No nowcast; status and maps not updated")
    else:
        run("Status", write_status, now, out)
        end = str(now.window_end.iloc[0])
        run("Nowcast maps", write_maps, now.p_live, now.trigger_level,
            f"7d_ending_{end}", NOW_IDX, NOW_CLS)
    if out is not None:
        run("Outlook map", write_maps, out.p_outlook, out.outlook_level,
            f"7d_from_{out.outlook_start.iloc[0]}", None, OUTLOOK_CLS)
    log.info("==== live update end ====")


if __name__ == "__main__":
    main()
