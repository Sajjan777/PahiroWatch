"""
gee_soil.py - Earth Engine exports for soil and wetness layers (PahiroWatch).

Starts three exports to Google Drive (folder PahiroWatch_soil):
  1. soilgrids_250m.tif   4 bands, depth-weighted 0-30 cm topsoil:
                          clay %, sand %, silt %, bulk density (g/cm3)
  2. twi_90m.tif          Topographic Wetness Index = ln(a / tan(slope)),
                          from MERIT Hydro upstream area and elevation
  3. era5land_soilmoisture_daily.csv
                          daily district-mean soil moisture (m3/m3),
                          surface 0-7 cm and root zone 0-100 cm

Download the files by hand into data/raw/gee_soil/ when the tasks finish
(check https://code.earthengine.google.com/tasks).
Masked pixels are written as config.GEE_NODATA (-9999).

District names in the soil-moisture CSV come from the boundary GPKG's
`district` column, i.e. the config.DISTRICTS keys ("Kavrepalanchok", not
geoBoundaries' "Kabherepalanchok"), so they match trigger_weekly.csv.
"""
import json

import ee
import geopandas as gpd

import config

DISTRICT_COL = "district"                 # column in config.BOUNDARY_FILE
DRIVE_FOLDER = config.SOIL_DRIVE_FOLDER
CRS = config.TARGET_CRS
NODATA = config.GEE_NODATA
# a month before the weekly table starts (antecedent values) up to today,
# so the last table week (starting 2026-09-28) is complete
START, END = config.SOIL_MOISTURE_START, config.END_DATE


def main():
    """Start the three soil/wetness exports."""
    ee.Initialize(project=config.GEE_PROJECT)

    gdf = gpd.read_file(config.BOUNDARY_FILE).to_crs(4326)[[DISTRICT_COL, "geometry"]]
    if sorted(gdf[DISTRICT_COL]) != sorted(config.DISTRICTS):
        raise SystemExit(f"Boundary districts {sorted(gdf[DISTRICT_COL])} do not "
                         f"match config.DISTRICTS")
    gdf["geometry"] = gdf.geometry.simplify(0.0005)          # ~50 m, keeps requests small
    districts = ee.FeatureCollection(json.loads(gdf.to_json()))
    region = districts.geometry().buffer(2000).bounds()


    # 1. SoilGrids topsoil (0-30 cm, weighted by layer thickness 5/10/15 cm)
    def topsoil(prop, factor):
        img = ee.Image(f"projects/soilgrids-isric/{prop}_mean")
        band = lambda depth: img.select(f"{prop}_{depth}_mean")
        weighted = (band("0-5cm").multiply(5)
                    .add(band("5-15cm").multiply(10))
                    .add(band("15-30cm").multiply(15))
                    .divide(30))
        return weighted.multiply(factor).rename(f"{prop}_0_30cm")


    soil = ee.Image.cat([
        topsoil("clay", 0.1),    # g/kg  -> %
        topsoil("sand", 0.1),    # g/kg  -> %
        topsoil("silt", 0.1),    # g/kg  -> %
        topsoil("bdod", 0.01),   # cg/cm3 -> g/cm3
    ]).toFloat().unmask(NODATA)

    ee.batch.Export.image.toDrive(
        image=soil, description="soilgrids_250m", folder=DRIVE_FOLDER,
        fileNamePrefix="soilgrids_250m", region=region, scale=250, crs=CRS,
        maxPixels=1e10, formatOptions={"noData": NODATA},
    ).start()


    # 2. Topographic Wetness Index from MERIT Hydro (90 m)
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    slope_rad = ee.Terrain.slope(merit.select("elv")).multiply(3.141592653589793 / 180)
    # cell width of MERIT's native 3-arcsec grid (not of the 90 m export grid)
    cell_width = ee.Image.pixelArea().reproject(merit.projection()).sqrt()
    specific_area = merit.select("upa").multiply(1e6).divide(cell_width)   # km2 -> m2, per m of contour
    twi = (specific_area.divide(slope_rad.tan().max(0.001))   # avoid divide-by-zero on flat cells
           .log().rename("twi").toFloat().unmask(NODATA))

    ee.batch.Export.image.toDrive(
        image=twi, description="twi_90m", folder=DRIVE_FOLDER,
        fileNamePrefix="twi_90m", region=region, scale=90, crs=CRS,
        maxPixels=1e10, formatOptions={"noData": NODATA},
    ).start()


    # 3. ERA5-Land daily soil moisture, mean per district
    era5 = (ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
            .filterDate(START, END)
            .select(["volumetric_soil_water_layer_1",     # 0-7 cm
                     "volumetric_soil_water_layer_2",     # 7-28 cm
                     "volumetric_soil_water_layer_3"]))   # 28-100 cm


    def per_day(img):
        l1, l2, l3 = img.select(0), img.select(1), img.select(2)
        root = l1.multiply(7).add(l2.multiply(21)).add(l3.multiply(72)).divide(100)
        out = l1.rename("sm_surface_0_7cm").addBands(root.rename("sm_root_0_100cm"))
        date = img.date().format("YYYY-MM-dd")
        stats = out.reduceRegions(collection=districts, reducer=ee.Reducer.mean(), scale=11132)
        return stats.map(lambda f: ee.Feature(None, f.toDictionary()).set("date", date))


    table = era5.map(per_day).flatten()

    ee.batch.Export.table.toDrive(
        collection=table, description="era5land_soilmoisture_daily", folder=DRIVE_FOLDER,
        fileNamePrefix="era5land_soilmoisture_daily", fileFormat="CSV",
        selectors=["date", DISTRICT_COL, "sm_surface_0_7cm", "sm_root_0_100cm"],
    ).start()

    print("Started 3 exports to Drive folder", DRIVE_FOLDER)


if __name__ == "__main__":
    main()
