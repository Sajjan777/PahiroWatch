"""EXTRA (timed-landslide test, step 3 input): CHIRPS daily rainfall at the
pixel of every timed landslide crest point.

Pulled straight from Earth Engine with getInfo (one request per year, no Drive
export): UCSB-CHG/CHIRPS/DAILY, 25 Apr - 8 Oct of 2015/2017/2018/2019, so
every Monday-start week starting in June-September has its 30 prior days and
the 2 days before it needed for the 3-day maximum.
The value is the CHIRPS pixel that contains the point (Reducer.first at the
native CHIRPS projection).

Output: data/processed/chirps_daily_timed.csv  (landslide_id, date, precip_mm)
"""
import ee
import geopandas as gpd
import pandas as pd

import config

TIMED = config.PROCESSED / "landslides_timed.gpkg"
OUT = config.PROCESSED / "chirps_daily_timed.csv"
YEARS = (2015, 2017, 2018, 2019)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    ee.Initialize(project=config.GEE_PROJECT)
    pts = gpd.read_file(TIMED, layer="timed_points").to_crs(4326)
    fc = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([p.x, p.y]), {"landslide_id": i})
        for i, p in zip(pts.landslide_id, pts.geometry)])
    col = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    proj = col.first().projection()

    rows = []
    for year in YEARS:
        start, end = f"{year}-04-25", f"{year}-10-09"
        days = col.filterDate(start, end)
        n = days.size().getInfo()
        dates = [d[:10] for d in days.aggregate_array("system:index").map(
            lambda s: ee.Date.parse("yyyyMMdd", s).format("YYYY-MM-dd")
        ).getInfo()]
        stack = days.toBands().rename(dates)
        res = stack.reduceRegions(collection=fc, reducer=ee.Reducer.first(),
                                  crs=proj, scale=proj.nominalScale()
                                  ).getInfo()
        for f in res["features"]:
            props = f["properties"]
            for d in dates:
                rows.append((props["landslide_id"], d, props.get(d)))
        print(f"{year}: {n} days x {len(res['features'])} points")

    df = pd.DataFrame(rows, columns=["landslide_id", "date", "precip_mm"])
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows to {OUT}; missing values: "
          f"{df.precip_mm.isna().sum()}")


if __name__ == "__main__":
    main()
