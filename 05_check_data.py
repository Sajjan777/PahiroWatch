"""Step 5: report which datasets are ready and run the Week 1 data check.

The key question: are there enough landslide records inside the district?
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

import config

GEE_FILES = ["terrain_30m.tif", "landcover_30m.tif", "rain_monsoon_totals.tif",
             "rain_monthly_climatology.tif", "rain_daily_points.csv"]


def status(ok, label, detail=""):
    print(f"[{'OK' if ok else '--'}] {label}{'  ' + detail if detail else ''}")


def first_vector(folder: Path):
    for pattern in ("*.shp", "*.gpkg", "*.geojson"):
        files = sorted(folder.rglob(pattern))
        if files:
            return files[0]
    return None


def read_bgs_points(folder: Path):
    """BGS ships the inventory as a tab-delimited .txt (title line, then a
    header) with POINT_X/POINT_Y in UTM 45N. Fall back to vector files."""
    for txt in sorted(folder.rglob("*.txt")):
        df = pd.read_csv(txt, sep="\t", skiprows=1, encoding="latin-1")
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
        if {"POINT_X", "POINT_Y"} <= set(df.columns):
            return gpd.GeoDataFrame(
                df, geometry=gpd.points_from_xy(df.POINT_X, df.POINT_Y),
                crs=config.TARGET_CRS)
    path = first_vector(folder)
    return None if path is None else gpd.read_file(path)


def check_bgs(district):
    points = read_bgs_points(config.RAW / "bgs_landslides")
    if points is None:
        status(False, "BGS monsoon landslide inventory", "not downloaded yet")
        return
    points = points.to_crs(district.crs)
    inside = gpd.sjoin(points, district[["district", "geometry"]],
                       predicate="within")
    status(len(inside) > 0, "BGS monsoon landslide inventory",
           f"{len(inside):,} of {len(points):,} landslides inside the study area")
    print("     landslides per district:")
    print(inside["district"].value_counts().to_string())
    year_col = next((c for c in inside.columns if "year" in c.lower()), None)
    if year_col and len(inside):
        print("     landslides per year:")
        print(inside[year_col].value_counts().sort_index().to_string())


def check_bipad():
    if not config.BIPAD_FILE.exists():
        status(False, "BIPAD landslide incidents", "not downloaded yet")
        return
    df = pd.read_csv(config.BIPAD_FILE)
    date_col = next((c for c in df.columns if "incident_on" in c.lower()
                     or "date" in c.lower()), None)
    has_location = any(k in c.lower() for c in df.columns
                       for k in ("lat", "point", "geometry"))
    status(True, "BIPAD landslide incidents", f"{len(df):,} records")
    if "district" in df.columns:
        print(df["district"].value_counts().to_string())
    status(date_col is not None, "     has dates", date_col or "")
    status(has_location, "     has locations")
    if date_col:
        years = pd.to_datetime(df[date_col], errors="coerce").dt.year
        print(years.value_counts().sort_index().to_string())
    tier = 2 if (date_col and has_location and len(df) >= 50) else 1
    print(f"\n     => Plan for Tier {tier} "
          f"({'weekly/monthly' if tier == 2 else 'seasonal'} model)")


def main():
    print("PahiroWatch data check\n" + "-" * 40)
    if not config.BOUNDARY_FILE.exists():
        status(False, "District boundary", "run 01_boundary.py first")
        return
    district = gpd.read_file(config.BOUNDARY_FILE).to_crs(config.TARGET_CRS)
    status(True, "District boundaries", ", ".join(district["district"]))

    for name in GEE_FILES:
        status((config.RAW / "gee" / name).exists(), f"GEE: {name}")

    status(config.OSM_FILE.exists(), "OpenStreetMap features")
    status(first_vector(config.RAW / "bgs_geology") is not None
           or any((config.RAW / "bgs_geology").rglob("*.tif")),
           "BGS geology map (optional)")
    check_bgs(district)
    check_bipad()


if __name__ == "__main__":
    main()
