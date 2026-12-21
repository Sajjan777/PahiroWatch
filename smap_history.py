"""
smap_history.py - EXTRA (SMAP test): daily SMAP L4 soil moisture per district,
whole record, straight from Earth Engine (getInfo, no Drive export).

Dataset NASA/SMAP/SPL4SMGP/008 (3-hourly, 9 km, starts 2015-03-31).
Per district and UTC day: mean of the 8 three-hourly images, then mean over
the district polygon (same method as live_update.update_smap).
Columns: date, district, sm_surface (0-5 cm), sm_rootzone (0-100 cm), m3/m3,
n_images (8 = full day).

Output: data/raw/gee_soil/smap_l4_daily.csv. Saved after every year, and a
rerun continues after the last complete day, so an interrupted run loses
little.
"""
import logging
import sys
from datetime import date, timedelta

import pandas as pd

import config
import live_update as lu

OUT = config.GEE_SOIL / "smap_l4_daily.csv"
FIRST_DAY = "2015-03-31"
FULL_DAY = 8
CHUNK_DAYS = 10    # smaller than live_update's 30: 30 days x 8 images hit the GEE 429 limit


def main():
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    lu.log.addHandler(h)
    lu.log.setLevel(logging.INFO)

    ee, districts = lu.ee_districts()
    col = ee.ImageCollection(lu.SMAP_ID).select(["sm_surface", "sm_rootzone"])

    def one_day(d0):
        day = col.filterDate(d0, d0.advance(1, "day"))
        img = ee.Image(ee.Algorithms.If(
            day.size().gt(0), day.mean(),
            ee.Image.constant([0, 0]).rename(["sm_surface", "sm_rootzone"])
            .updateMask(0)))
        stats = img.reduceRegions(collection=districts, reducer=ee.Reducer.mean(),
                                  scale=lu.SMAP_SCALE)
        return stats.map(lambda f: ee.Feature(None, {
            "date": d0.format("YYYY-MM-dd"), "district": f.get("district"),
            "sm_surface": f.get("sm_surface"), "sm_rootzone": f.get("sm_rootzone"),
            "n_images": day.size()}))

    start = pd.Timestamp(FIRST_DAY)
    if OUT.exists():
        old = pd.read_csv(OUT, dtype={"date": str})
        full = old[old.n_images >= FULL_DAY]
        if len(full):
            start = pd.Timestamp(full.date.max()) + pd.Timedelta(days=1)
    end = pd.Timestamp(date.today() + timedelta(days=1))
    print(f"SMAP history: fetching {start.date()} to {date.today()}", flush=True)

    while start < end:
        stop = min(pd.Timestamp(f"{start.year + 1}-01-01"), end)
        new = lu.fetch_daily(ee, districts, str(start.date()), str(stop.date()), one_day,
                             chunk_days=CHUNK_DAYS)
        if len(new):
            new = new[new.n_images > 0][["date", "district", "sm_surface",
                                         "sm_rootzone", "n_images"]]
        d = lu.merge_save(new, OUT)
        print(f"  saved {start.year}: {len(d):,} district-days in file", flush=True)
        start = stop

    d = pd.read_csv(OUT)
    print(f"Done: {d.date.min()} to {d.date.max()}, {d.district.nunique()} districts, "
          f"{len(d):,} rows, incomplete days {(d.n_images < FULL_DAY).sum()}, "
          f"missing values {d[['sm_surface', 'sm_rootzone']].isna().sum().sum()}")


if __name__ == "__main__":
    main()
