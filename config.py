"""Shared settings for the PahiroWatch data-collection scripts."""
from datetime import date
from pathlib import Path

# ---- Study area -------------------------------------------------------------
# Six neighbouring districts (all in Bagmati Province). Each entry:
#   name: (substring in geoBoundaries shapeName, substring in BIPAD title)
# matched case-insensitively; spellings differ between the two sources.
# The Sindhupalchok-only run is archived in data/processed_sindhupalchok/,
# figures_sindhupalchok/ and data/raw/gee_sindhupalchok/.
DISTRICTS = {
    "Sindhupalchok": ("sindhupal", "sindhupal"),
    "Dolakha": ("dolakha", "dolakha"),
    "Rasuwa": ("rasuwa", "rasuwa"),
    "Nuwakot": ("nuwakot", "nuwakot"),
    "Kavrepalanchok": ("kabherepalanchok", "kavrepalanchok"),
    "Dhading": ("dhading", "dhading"),
}
STUDY_AREA_NAME = "six districts of Bagmati Province"
TARGET_CRS = "EPSG:32645"             # WGS 84 / UTM zone 45N (metres)

# ---- Time ranges ------------------------------------------------------------
SEASONAL_START_YEAR = 1988            # BGS monsoon inventory starts in 1988
DAILY_START = "2011-01-01"            # dated incident records (BIPAD era)
END_DATE = date.today().isoformat()
CLIMATOLOGY_YEARS = (1991, 2020)      # standard 30-year normal
MONSOON_MONTHS = (6, 9)               # June to September

# ---- Google Earth Engine ----------------------------------------------------
GEE_PROJECT = "pahirowatch"          # Earth Engine Cloud project ID
DRIVE_FOLDER = "pahirowatch_gee"      # Google Drive folder for GEE exports
CHIRPS_SCALE = 5566                   # native CHIRPS pixel size in metres

# ---- Soil / wetness extras (02b, 06b, 08b; outputs carry a _soil suffix) ----
SOIL_DRIVE_FOLDER = "PahiroWatch_soil"   # Drive folder for the 02b exports
SOIL_MOISTURE_START = "2010-12-01"       # a month before the weekly table starts
GEE_NODATA = -9999                       # value written for masked GEE pixels

# ---- Round-2 extras (02c, 03c, 06c-10c; outputs carry _quake / _imerg /
#      _forecast suffixes; main model unchanged) ------------------------------
ROUND2_DRIVE_FOLDER = "PahiroWatch_round2"   # Drive folder for the 02c exports
IMERG_START = "2010-12-01"                   # same antecedent margin as soil
FORECAST_TEST_START = "2023-01-01"           # first Sunday run before 2023 weeks

# ---- Folders ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
GEE_SOIL = RAW / "gee_soil"           # hand-downloaded 02b exports
GEE_ROUND2 = RAW / "gee_round2"       # hand-downloaded 02c exports
SHAKEMAP_DIR = RAW / "usgs_shakemap"  # 03c downloads (USGS ShakeMap grids)
FAULTS_DIR = RAW / "gem_faults"       # 03c downloads (GEM active faults)
for folder in (RAW, PROCESSED, RAW / "bgs_landslides", RAW / "bgs_geology",
               RAW / "gee", GEE_SOIL, GEE_ROUND2, SHAKEMAP_DIR, FAULTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

BOUNDARY_FILE = PROCESSED / "district_boundary.gpkg"   # one row per district


OSM_FILE = PROCESSED / "osm_features.gpkg"
BIPAD_FILE = RAW / "bipad_landslide_incidents.csv"


def study_area(crs=TARGET_CRS):
    """Union of all study districts as one shapely geometry."""
    import geopandas as gpd
    return gpd.read_file(BOUNDARY_FILE).to_crs(crs).union_all()


def district_codes(shape, transform, crs=TARGET_CRS):
    """uint8 raster on the given grid: 1..6 = position of the district in
    DISTRICTS (+1), 0 = outside the study area."""
    import geopandas as gpd
    from rasterio.features import rasterize
    gdf = gpd.read_file(BOUNDARY_FILE).to_crs(crs)
    code = {name: i + 1 for i, name in enumerate(DISTRICTS)}
    return rasterize(((g, code[d]) for g, d in zip(gdf.geometry, gdf.district)),
                     out_shape=shape, transform=transform, fill=0,
                     dtype="uint8")
