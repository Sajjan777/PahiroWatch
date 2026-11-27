"""Step 1: get the district boundaries from geoBoundaries (open, CC BY 4.0).

Saves one row per district in config.DISTRICTS, with a `district` column.
"""
import io

import geopandas as gpd
import pandas as pd
import requests

import config

URL = ("https://github.com/wmgeolab/geoBoundaries/raw/main/releaseData/"
       "gbOpen/NPL/ADM2/geoBoundaries-NPL-ADM2.geojson")


def main():
    print("Downloading Nepal district boundaries (geoBoundaries ADM2)...")
    # Download with requests instead of letting GDAL stream the URL: GDAL's
    # /vsicurl handler left a thread open that stopped Python from exiting.
    resp = requests.get(URL, timeout=120)
    resp.raise_for_status()
    districts = gpd.read_file(io.BytesIO(resp.content))

    rows = []
    for name, (geob_match, _) in config.DISTRICTS.items():
        match = districts[districts["shapeName"].str.lower()
                          .str.contains(geob_match)]
        if len(match) != 1:
            print(f"'{geob_match}' did not match exactly one district. "
                  "Available names:")
            print(sorted(districts["shapeName"].tolist()))
            raise SystemExit(1)
        rows.append(match.assign(district=name))

    out = gpd.GeoDataFrame(
        pd.concat(rows, ignore_index=True)[
            ["district", "shapeName", "shapeID", "geometry"]],
        crs=districts.crs).to_crs("EPSG:4326")
    out.to_file(config.BOUNDARY_FILE, driver="GPKG")
    area = out.to_crs(config.TARGET_CRS).area / 1e6
    for name, a in zip(out.district, area):
        print(f"  {name:15s} {a:7,.0f} km²")
    print(f"Saved {len(out)} districts ({area.sum():,.0f} km²) "
          f"to {config.BOUNDARY_FILE}")


if __name__ == "__main__":
    main()
