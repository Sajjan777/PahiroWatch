"""Step 3: download roads, rivers, buildings and settlements from OpenStreetMap.

Each layer is saved into one GeoPackage (data/processed/osm_features.gpkg).
Public Overpass servers are often overloaded, so each layer is retried with
exponential backoff, rotating through mirror servers.
"""
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd
import pyogrio

import config

LAYERS = {
    "roads": {"highway": True},
    "rivers": {"waterway": ["river", "stream"]},
    "buildings": {"building": True},
    "settlements": {"place": ["city", "town", "village", "hamlet"]},
    "facilities": {"amenity": ["school", "hospital", "clinic", "health_post"]},
}

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.private.coffee/api",
]
MAX_ATTEMPTS = 6

ox.settings.requests_timeout = 600
ox.settings.max_query_area_size = 500e6  # split district into ~500 km² parts


def download(polygon, tags):
    wait = 30
    for attempt in range(MAX_ATTEMPTS):
        url = OVERPASS_MIRRORS[attempt % len(OVERPASS_MIRRORS)]
        ox.settings.overpass_url = url
        # only the main server has the /status endpoint used for rate limits
        ox.settings.overpass_rate_limit = "overpass-api.de" in url
        try:
            return ox.features_from_polygon(polygon, tags)
        except ox._errors.InsufficientResponseError:
            raise  # server answered: there are no such features
        except Exception as err:
            print(f"  attempt {attempt + 1} on {url} failed: "
                  f"{str(err).splitlines()[0][:120]}")
            if attempt < MAX_ATTEMPTS - 1:
                print(f"  waiting {wait}s before retrying...")
                time.sleep(wait)
                wait *= 2
    raise RuntimeError("all Overpass attempts failed")


TAG_COLUMNS = ("name", "highway", "waterway", "building", "place", "amenity")
OTHER_TAG = re.compile(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"')


def read_pbf(pbf, polygon):
    """Read every OSM feature intersecting the district from a local .osm.pbf
    extract (e.g. Geofabrik's Nepal file), as an alternative to Overpass.
    Returns one frame with element/id, the tag columns and geometry."""
    parts = []
    for gdal_layer in ("points", "lines", "multipolygons"):
        print(f"  reading {gdal_layer} from {pbf.name}...", flush=True)
        gdf = pyogrio.read_dataframe(pbf, layer=gdal_layer,
                                     bbox=tuple(polygon.bounds))
        gdf = gdf[gdf.intersects(polygon)]
        extra = gdf["other_tags"].fillna("").map(
            lambda s: dict(OTHER_TAG.findall(s)))
        for col in TAG_COLUMNS:
            from_tags = extra.map(lambda d, c=col: d.get(c))
            gdf[col] = (gdf[col].fillna(from_tags) if col in gdf.columns
                        else from_tags)
        if gdal_layer == "points":
            gdf["element"], gdf["id"] = "node", gdf["osm_id"]
        elif gdal_layer == "lines":
            gdf["element"], gdf["id"] = "way", gdf["osm_id"]
        else:  # closed ways have osm_way_id, relations have osm_id
            is_rel = gdf["osm_id"].notna()
            gdf["element"] = is_rel.map({True: "relation", False: "way"})
            gdf["id"] = gdf["osm_id"].fillna(gdf["osm_way_id"])
        parts.append(gdf[["element", "id", *TAG_COLUMNS, "geometry"]])
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True),
                            crs="EPSG:4326")


def select(features, tags):
    """Apply an osmnx-style tag filter ({key: True | [values]})."""
    keep = pd.Series(False, index=features.index)
    for key, value in tags.items():
        col = features[key]
        keep |= col.notna() if value is True else col.isin(value)
    return features[keep].set_index(["element", "id"])


def main():
    polygon = config.study_area("EPSG:4326")   # union of all districts
    counts = {}
    # optional: `python 03_osm.py roads rivers` downloads only those layers;
    # `--pbf FILE` reads a local OSM extract instead of querying Overpass.
    args = sys.argv[1:]
    pbf_features = None
    if "--pbf" in args:
        i = args.index("--pbf")
        pbf_features = read_pbf(Path(args[i + 1]), polygon)
        del args[i:i + 2]
    wanted = args or list(LAYERS)

    for layer, tags in LAYERS.items():
        if layer not in wanted:
            continue
        print(f"Downloading {layer}...", flush=True)
        try:
            gdf = (download(polygon, tags) if pbf_features is None
                   else select(pbf_features, tags))
        except Exception as err:
            print(f"  skipped ({str(err).splitlines()[0][:200]})")
            counts[layer] = None
            continue

        # keep simple columns so the GeoPackage writes cleanly
        keep = [c for c in TAG_COLUMNS if c in gdf.columns]
        gdf = gdf[keep + ["geometry"]].reset_index()
        gdf = gdf.astype({c: str for c in gdf.columns if c != "geometry"})
        gdf.to_file(config.OSM_FILE, layer=layer, driver="GPKG")
        counts[layer] = len(gdf)
        print(f"  saved {len(gdf):,} features", flush=True)

    print("\nSummary:")
    for layer, n in counts.items():
        print(f"  {layer:12s} {'FAILED' if n is None else f'{n:,}'}")
    if any(n is None for n in counts.values()):
        print("Some layers failed; rerun this script later to retry them.")
    else:
        print(f"Done: {config.OSM_FILE}")


if __name__ == "__main__":
    main()
