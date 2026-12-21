"""Shared settings and small helpers for all PahiroWatch scripts."""
from datetime import date
from pathlib import Path

# ---- Study area -------------------------------------------------------------
# Six neighbouring districts (all in Bagmati Province). Each entry:
#   name: (substring in geoBoundaries shapeName, substring in BIPAD title)
# matched case-insensitively; spellings differ between the two sources.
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
MONSOON_MONTHS = (6, 9)               # June to September

# ---- Predictors (features.py writes them in this order) ---------------
FEATURE_BANDS = ["elevation", "slope", "eastness", "northness", "plan_curv",
                 "profile_curv", "relief_330m", "landcover", "geology",
                 "dist_road_m", "dist_river_m", "buildings_per_km2",
                 "rain_monsoon_mean_mm"]
# OSM highway values that are NOT motorable (features: distance, classes_exposure: road km)
NOT_MOTORABLE = {"path", "footway", "steps", "pedestrian", "bridleway",
                 "cycleway", "corridor", "via_ferrata", "proposed", "None"}

# ---- Classes and maps (classes_exposure, figures, dashboard, timed_tests) ----
DEFAULT_WEEK = "2026-07-13"           # example week for risk map, classes, figures, dashboard
SUS_AREA_CUTS = (0.40, 0.70, 0.80, 0.90)   # cumulative area shares, classes 1-5
SUS_LABELS = {1: "Very low", 2: "Low", 3: "Moderate", 4: "High",
              5: "Very high"}
RISK_LABELS = {1: "Low", 2: "Moderate", 3: "High", 4: "Very high"}
TRIGGER_QUANTILE = 0.67               # Elevated if p_adjusted >= this quantile
RAMP = ["#fee5d9", "#fcae91", "#ef3b2c", "#b21218", "#67000d"]  # classes 1-5
RISK_COLORS = [RAMP[0], RAMP[2], RAMP[3], RAMP[4]]              # risk 1-4

# ---- Google Earth Engine ----------------------------------------------------
GEE_PROJECT = "pahirowatch"          # Earth Engine Cloud project ID
DRIVE_FOLDER = "pahirowatch_gee"      # Google Drive folder for GEE exports
CHIRPS_SCALE = 5566                   # native CHIRPS pixel size in metres

# ---- Soil / wetness extras (outputs carry a _soil suffix) ----------------
SOIL_DRIVE_FOLDER = "PahiroWatch_soil"   # Drive folder for the gee_soil exports
SOIL_MOISTURE_START = "2010-12-01"       # a month before the weekly table starts
GEE_NODATA = -9999                       # value written for masked GEE pixels

# ---- Round-2 extras (outputs carry _quake / _imerg /
#      _forecast suffixes; main model unchanged) ------------------------------
ROUND2_DRIVE_FOLDER = "PahiroWatch_round2"   # Drive folder for the gee_round2 exports
IMERG_START = "2010-12-01"                   # same antecedent margin as soil
FORECAST_TEST_START = "2023-01-01"           # first Sunday run before 2023 weeks

# ---- Folders ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
GEE_SOIL = RAW / "gee_soil"           # hand-downloaded gee_soil exports
GEE_ROUND2 = RAW / "gee_round2"       # hand-downloaded gee_round2 exports
SHAKEMAP_DIR = RAW / "usgs_shakemap"  # hazard_downloads downloads (USGS ShakeMap grids)
FAULTS_DIR = RAW / "gem_faults"       # hazard_downloads downloads (GEM active faults)
for folder in (RAW, PROCESSED, RAW / "bgs_landslides", RAW / "bgs_geology",
               RAW / "gee", GEE_SOIL, GEE_ROUND2, SHAKEMAP_DIR, FAULTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

BOUNDARY_FILE = PROCESSED / "district_boundary.gpkg"   # one row per district
OSM_FILE = PROCESSED / "osm_features.gpkg"
BIPAD_FILE = RAW / "bipad_landslide_incidents.csv"


def week_start(date_text):
    """Monday of the week containing the date (weeks run Monday-Sunday)."""
    import pandas as pd
    day = pd.Timestamp(date_text).normalize()
    return (day - pd.Timedelta(days=day.weekday())).date()


def parse_dates(series):
    """GEE writes YYYY-MM-DD; a copy re-saved by Excel has M/D/YYYY."""
    import pandas as pd
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.to_datetime(series, format=fmt)
        except ValueError:
            continue
    raise ValueError("unrecognised date format")


def read_bgs_points(folder=RAW / "bgs_landslides"):
    """BGS landslide inventory as points (EPSG:32645), or None if missing.
    BGS ships a tab-delimited .txt (title line, then a header) with
    POINT_X/POINT_Y in UTM 45N; a vector file is used as a fallback."""
    import geopandas as gpd
    import pandas as pd
    for txt in sorted(folder.rglob("*.txt")):
        df = pd.read_csv(txt, sep="\t", skiprows=1, encoding="latin-1")
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
        if {"POINT_X", "POINT_Y"} <= set(df.columns):
            return gpd.GeoDataFrame(
                df, geometry=gpd.points_from_xy(df.POINT_X, df.POINT_Y),
                crs=TARGET_CRS)
    for pattern in ("*.shp", "*.gpkg", "*.geojson"):
        files = sorted(folder.rglob(pattern))
        if files:
            return gpd.read_file(files[0])
    return None


def read_boundary(crs=TARGET_CRS):
    """District boundary GeoDataFrame in `crs`.
    Normally geopandas/pyproj reprojects. If Windows Smart App Control blocks
    pyproj's DLL (ImportError, seen 2026-12-09), GDAL (rasterio) reprojects
    instead; the frame then has no .crs set and boundary cells of rasters
    made from it can differ slightly from the pyproj version."""
    import geopandas as gpd
    gdf = gpd.read_file(BOUNDARY_FILE)
    try:
        return gdf.to_crs(crs)
    except ImportError:
        import pyogrio
        import shapely
        from rasterio.warp import transform_geom
        src = pyogrio.read_info(BOUNDARY_FILE)["crs"]
        gdf["geometry"] = [shapely.geometry.shape(transform_geom(
            src, crs, shapely.geometry.mapping(g))) for g in gdf.geometry]
        return gdf


def study_area(crs=TARGET_CRS):
    """Union of all study districts as one shapely geometry."""
    return read_boundary(crs).union_all()


def district_codes(shape, transform, crs=TARGET_CRS):
    """uint8 raster on the given grid: 1..6 = position of the district in
    DISTRICTS (+1), 0 = outside the study area."""
    from rasterio.features import rasterize
    gdf = read_boundary(crs)
    code = {name: i + 1 for i, name in enumerate(DISTRICTS)}
    return rasterize(((g, code[d]) for g, d in zip(gdf.geometry, gdf.district)),
                     out_shape=shape, transform=transform, fill=0,
                     dtype="uint8")
