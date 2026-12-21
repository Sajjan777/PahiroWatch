"""
gee_round2.py - Earth Engine export of the IMERG daily rain history.

(Named after the round-2 extra test it was written for; the Hansen forest-loss
and GFS exports of that test were removed in the 2026-12-21 cleanup. The
IMERG history is still needed: imerg_weekly.py, live_update.py and the
dashboard read it.)

Starts exports to Google Drive (folder PahiroWatch_round2):
  imerg_daily_<years>.csv   (4 files, split by period to keep tasks small)
        GPM IMERG V07 daily district-mean rainfall in mm/day.
        The band `precipitation` is a RATE in mm/hr for each 30-min image, so
        daily total = mean rate of that UTC day's images x 24 h
        (= sum of rate x 0.5 h when all 48 half-hours exist). n_images is
        kept so incomplete days can be found later.

Days are UTC days, as for CHIRPS in trigger_series.py.
District means use reduceRegions at a 5 km scale, i.e. the 0.1 deg grid is
split into 5 km sub-cells so a district mean is close to an area-weighted
mean (the districts are only a few grid cells wide).
District names come from the boundary GPKG `district` column
(config.DISTRICTS keys).

Download the files by hand into data/raw/gee_round2/ when the tasks finish
(https://code.earthengine.google.com/tasks).

Usage:  python gee_round2.py
"""
import json

import ee
import geopandas as gpd

import config

DISTRICT_COL = "district"
DRIVE_FOLDER = config.ROUND2_DRIVE_FOLDER
REDUCE_SCALE = 5000                      # m, see docstring
IMERG_ID = "NASA/GPM_L3/IMERG_V07"
# periods of the IMERG daily exports (end date exclusive)
IMERG_PERIODS = [(config.IMERG_START, "2015-01-01"), ("2015-01-01", "2019-01-01"),
                 ("2019-01-01", "2023-01-01"), ("2023-01-01", config.END_DATE)]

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


# IMERG daily district means ---------------------------------------------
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


if __name__ == "__main__":
    export_imerg()
    print(f"\nTrack the tasks at https://code.earthengine.google.com/tasks; "
          f"then download from Drive folder {DRIVE_FOLDER} into {config.GEE_ROUND2}")