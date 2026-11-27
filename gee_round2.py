"""
gee_round2.py - Earth Engine exports for the round-2 extra variants.

Starts exports to Google Drive (folder PahiroWatch_round2):
  1. hansen_lossyear_30m.tif
        Hansen Global Forest Change (newest release found, see HANSEN_IDS),
        band `lossyear` (0 = no loss, 1..N = loss in 2000+N), uint8, written
        on EXACTLY the terrain_30m.tif grid (same CRS, same pixel corners), so
        quake_features needs no resampling. Everything outside the forest data mask is 0.
  2. imerg_daily_<years>.csv   (4 files, split by period to keep tasks small)
        GPM IMERG V07 daily district-mean rainfall in mm/day.
        The band `precipitation` is a RATE in mm/hr for each 30-min image, so
        daily total = mean rate of that UTC day's images x 24 h
        (= sum of rate x 0.5 h when all 48 half-hours exist). n_images is
        kept so incomplete days can be found later.
  3. gfs_sunday_runs_6h.csv
        GFS 0.25 deg forecast issued every Sunday 00 UTC before a test week
        (weeks 2023-2026), district-mean total_precipitation_surface for each
        6-hour bucket of the week. GFS precipitation is accumulated from the
        last 6-hourly reset (checked: hours 1..6 rise, hour 7 drops; after
        120 h output is 3-hourly and 126 still holds 120-126), so ONLY
        forecast hours that are multiples of 6 are exported: each is one
        non-overlapping 6-h total. The week (Mon 00 UTC to next Mon 00 UTC)
        = forecast hours 24-192 -> buckets ending at 30, 36, ..., 192 (28).

Days are UTC days, as for CHIRPS in trigger_series.py.
District means use reduceRegions at a 5 km scale, i.e. the 0.1 / 0.25 deg
grids are split into 5 km sub-cells so a district mean is close to an
area-weighted mean (the districts are only a few grid cells wide).
District names come from the boundary GPKG `district` column
(config.DISTRICTS keys), as in gee_soil.

Download the files by hand into data/raw/gee_round2/ when the tasks finish
(https://code.earthengine.google.com/tasks).

Usage:  python gee_round2.py              (all exports)
        python gee_round2.py hansen gfs   (only some)
"""
import json
import sys

import ee
import geopandas as gpd
import rasterio

import config

DISTRICT_COL = "district"
DRIVE_FOLDER = config.ROUND2_DRIVE_FOLDER
CRS = config.TARGET_CRS
REDUCE_SCALE = 5000                      # m, see docstring
HANSEN_IDS = [                           # tried in order, newest first
    "UMD/hansen/global_forest_change_2025_v1_13",
    "UMD/hansen/global_forest_change_2024_v1_12",
]
IMERG_ID = "NASA/GPM_L3/IMERG_V07"
GFS_ID = "NOAA/GFS0P25"
GFS_BAND = "total_precipitation_surface"
# periods of the IMERG daily exports (end date exclusive)
IMERG_PERIODS = [(config.IMERG_START, "2015-01-01"), ("2015-01-01", "2019-01-01"),
                 ("2019-01-01", "2023-01-01"), ("2023-01-01", config.END_DATE)]
# first and last Sunday 00 UTC run: weeks starting 2023-01-02 ... 2026-09-28
# (the last week in trigger_weekly.csv)
GFS_FIRST_RUN = config.FORECAST_TEST_START     # Sunday 2023-01-01
GFS_LAST_RUN = "2026-09-27"
GFS_HOURS = list(range(30, 193, 6))            # 28 six-hour buckets

ee.Initialize(project=config.GEE_PROJECT)

gdf = gpd.read_file(config.BOUNDARY_FILE).to_crs(4326)[[DISTRICT_COL, "geometry"]]
if sorted(gdf[DISTRICT_COL]) != sorted(config.DISTRICTS):
    raise SystemExit(f"Boundary districts {sorted(gdf[DISTRICT_COL])} do not "
                     f"match config.DISTRICTS")
gdf["geometry"] = gdf.geometry.simplify(0.0005)          # ~50 m, keeps requests small
districts = ee.FeatureCollection(json.loads(gdf.to_json()))


def start(task, name):
    task.start()
    print(f"Started export: {name}")


# 1. Hansen lossyear on the terrain grid ------------------------------------
def export_hansen():
    for hid in HANSEN_IDS:
        try:
            img = ee.Image(hid)
            img.bandNames().getInfo()
            break
        except ee.EEException:
            continue
    else:
        raise SystemExit("No Hansen Global Forest Change image found")
    print(f"Using {hid}")
    with rasterio.open(config.RAW / "gee" / "terrain_30m.tif") as src:
        t, (h, w) = src.transform, src.shape
        if src.crs.to_string() != CRS:
            raise SystemExit("terrain_30m.tif is not in config.TARGET_CRS")
    left, top = t.c, t.f
    right, bottom = left + w * t.a, top + h * t.e
    # half-pixel inset so EE does not add an extra row/column at the edges
    region = ee.Geometry.Rectangle(
        [left + t.a / 2, bottom - t.e / 2, right - t.a / 2, top + t.e / 2],
        proj=CRS, geodesic=False)
    lossyear = img.select("lossyear").unmask(0).toByte()
    start(ee.batch.Export.image.toDrive(
        image=lossyear, description="hansen_lossyear_30m", folder=DRIVE_FOLDER,
        fileNamePrefix="hansen_lossyear_30m", region=region, crs=CRS,
        crsTransform=[t.a, t.b, t.c, t.d, t.e, t.f], maxPixels=1e10),
        f"hansen_lossyear_30m ({hid}, grid {w}x{h})")


# 2. IMERG daily district means ---------------------------------------------
def export_imerg():
    col = ee.ImageCollection(IMERG_ID).select("precipitation")
    for begin, end in IMERG_PERIODS:
        n_days = ee.Date(end).difference(ee.Date(begin), "day").round()

        def one_day(i):
            d0 = ee.Date(begin).advance(i, "day")
            day = col.filterDate(d0, d0.advance(1, "day"))
            # mm/hr -> mm/day; a day with no images gives an empty (masked)
            # value instead of an error
            mm = ee.Image(ee.Algorithms.If(
                day.size().gt(0), day.mean().multiply(24),
                ee.Image.constant(0).updateMask(0))).rename("imerg_mm")
            stats = mm.reduceRegions(collection=districts,
                                     reducer=ee.Reducer.mean(), scale=REDUCE_SCALE)
            return stats.map(lambda f: ee.Feature(None, {
                "date": d0.format("YYYY-MM-dd"),
                DISTRICT_COL: f.get(DISTRICT_COL),
                "imerg_mm": f.get("mean"),
                "n_images": day.size()}))

        table = ee.FeatureCollection(
            ee.List.sequence(0, n_days.subtract(1)).map(one_day)).flatten()
        last_year = int(end[:4]) - 1 if end[5:] == "01-01" else int(end[:4])
        name = f"imerg_daily_{begin[:4]}_{last_year}"
        start(ee.batch.Export.table.toDrive(
            collection=table, description=name, folder=DRIVE_FOLDER,
            fileNamePrefix=name, fileFormat="CSV",
            selectors=["date", DISTRICT_COL, "imerg_mm", "n_images"]), name)


# 3. GFS Sunday 00 UTC runs, 6-hour buckets of the following week -----------
def export_gfs():
    col = ee.ImageCollection(GFS_ID).select(GFS_BAND)
    n_runs = ee.Date(GFS_LAST_RUN).difference(ee.Date(GFS_FIRST_RUN), "week").round()

    def one_run(i):
        run = ee.Date(GFS_FIRST_RUN).advance(i, "week")
        imgs = (col.filter(ee.Filter.eq("creation_time", run.millis()))
                   .filter(ee.Filter.inList("forecast_hours", GFS_HOURS)))

        def one_step(img):
            stats = img.rename("gfs_mm").reduceRegions(
                collection=districts, reducer=ee.Reducer.mean(), scale=REDUCE_SCALE)
            return stats.map(lambda f: ee.Feature(None, {
                "run_date": run.format("YYYY-MM-dd"),
                "forecast_hours": img.get("forecast_hours"),
                DISTRICT_COL: f.get(DISTRICT_COL),
                "gfs_mm": f.get("mean")}))
        return imgs.map(one_step).flatten()

    table = ee.FeatureCollection(
        ee.List.sequence(0, n_runs).map(one_run)).flatten()
    name = "gfs_sunday_runs_6h"
    start(ee.batch.Export.table.toDrive(
        collection=table, description=name, folder=DRIVE_FOLDER,
        fileNamePrefix=name, fileFormat="CSV",
        selectors=["run_date", "forecast_hours", DISTRICT_COL, "gfs_mm"]), name)


EXPORTS = {"hansen": export_hansen, "imerg": export_imerg, "gfs": export_gfs}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(EXPORTS)
    unknown = set(wanted) - set(EXPORTS)
    if unknown:
        raise SystemExit(f"Unknown export(s) {unknown}; choose from {list(EXPORTS)}")
    for key in wanted:
        EXPORTS[key]()
    print(f"\nTrack the tasks at https://code.earthengine.google.com/tasks; "
          f"then download from Drive folder {DRIVE_FOLDER} into {config.GEE_ROUND2}")
