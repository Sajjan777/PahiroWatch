"""Step 2: export terrain, land cover and rainfall from Google Earth Engine.

Exports go to the Google Drive folder set in config.DRIVE_FOLDER. When the
tasks finish (check https://code.earthengine.google.com/tasks), download the
files into data/raw/gee/.
"""
import ee

import config

DEM_IDS = [  # tried in order; newest Copernicus release first
    "COPERNICUS/DEM/GLO30_2024_1",
    "COPERNICUS/DEM/GLO30",
]


def init():
    if config.GEE_PROJECT == "your-gee-project-id":
        raise SystemExit("Set GEE_PROJECT in config.py to your Cloud "
                         "project ID first.")
    try:
        ee.Initialize(project=config.GEE_PROJECT)
    except ee.EEException as err:
        if "authorize" not in str(err).lower():
            raise  # e.g. API not enabled / project not registered
        ee.Authenticate()
        ee.Initialize(project=config.GEE_PROJECT)


def district_geometry():
    """Union of all study districts."""
    return ee.Geometry(config.study_area("EPSG:4326").__geo_interface__)


def load_dem():
    for dataset_id in DEM_IDS:
        try:
            col = ee.ImageCollection(dataset_id)
            if col.limit(1).size().getInfo() > 0:
                print(f"Using DEM: {dataset_id}")
                # mosaic() drops the native projection; restore it so that
                # ee.Terrain computes slope/aspect on the 30 m grid.
                proj = col.first().select("DEM").projection()
                return (col.select("DEM").mosaic()
                        .setDefaultProjection(proj).rename("elevation"))
        except Exception:
            continue
    raise RuntimeError("No Copernicus DEM collection found; check the "
                       "Earth Engine catalog for the current ID.")


def export_image(image, name, roi, scale):
    task = ee.batch.Export.image.toDrive(
        image=image.clip(roi), description=name, folder=config.DRIVE_FOLDER,
        fileNamePrefix=name, region=roi, scale=scale, crs=config.TARGET_CRS,
        maxPixels=1e10)
    task.start()
    print(f"Started export: {name}")


def export_table(collection, name):
    task = ee.batch.Export.table.toDrive(
        collection=collection, description=name, folder=config.DRIVE_FOLDER,
        fileNamePrefix=name, fileFormat="CSV")
    task.start()
    print(f"Started export: {name}")


def main():
    init()
    roi = district_geometry()
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")

    # 1. Terrain: elevation, slope, aspect at 30 m
    dem = load_dem()
    terrain = ee.Terrain.products(dem).select(["elevation", "slope", "aspect"])
    export_image(terrain.toFloat(), "terrain_30m", roi, 30)

    # 2. Land cover: ESA WorldCover 2021 at 10 m, resampled to 30 m by mode
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    landcover = (worldcover.reduceResolution(ee.Reducer.mode(), maxPixels=64)
                 .reproject(crs=config.TARGET_CRS, scale=30))
    export_image(landcover.rename("landcover").toByte(), "landcover_30m",
                 roi, 30)

    # 3. Monsoon-season rainfall total for each year (for the BGS model)
    m0, m1 = config.MONSOON_MONTHS
    end_year = int(config.END_DATE[:4])
    seasonal = ee.Image.cat([
        chirps.filter(ee.Filter.calendarRange(y, y, "year"))
              .filter(ee.Filter.calendarRange(m0, m1, "month"))
              .sum().rename(f"monsoon_{y}")
        for y in range(config.SEASONAL_START_YEAR, end_year + 1)
    ])
    export_image(seasonal.toFloat(), "rain_monsoon_totals", roi,
                 config.CHIRPS_SCALE)

    # 4. Monthly climatology: average total rain per calendar month
    y0, y1 = config.CLIMATOLOGY_YEARS
    n_years = y1 - y0 + 1
    climatology = ee.Image.cat([
        chirps.filter(ee.Filter.calendarRange(y0, y1, "year"))
              .filter(ee.Filter.calendarRange(m, m, "month"))
              .sum().divide(n_years).rename(f"month_{m:02d}")
        for m in range(1, 13)
    ])
    export_image(climatology.toFloat(), "rain_monthly_climatology", roi,
                 config.CHIRPS_SCALE)

    # 5. Daily rainfall at every CHIRPS pixel (for weekly and monthly models)
    def sample_day(img):
        day = img.date().format("YYYY-MM-dd")
        return img.sample(region=roi, scale=config.CHIRPS_SCALE,
                          geometries=True).map(lambda f: f.set("date", day))

    daily = (chirps.filterDate(config.DAILY_START, config.END_DATE)
             .map(sample_day).flatten())
    export_table(daily, "rain_daily_points")

    print("\nAll tasks started. Track them at "
          "https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
