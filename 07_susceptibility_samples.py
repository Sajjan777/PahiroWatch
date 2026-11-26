"""Step 7 (hybrid plan, Tier 1): training samples for the 30 m susceptibility
model.

Positives: BGS ASM-inventory landslides inside the district (1988-2018).
Negatives: random 30 m cells inside the district, at least NEG_BUFFER_M from
any BGS landslide, NEG_RATIO times as many as the positives.
Each row gets every band of features_30m.tif, plus x/y and a spatial block ID
(BLOCK_KM squares) so the model can be validated with spatial
cross-validation instead of a random split.

Output: data/processed/susceptibility_samples.csv
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask

import config

FEATURES_FILE = config.PROCESSED / "features_30m.tif"
SAMPLES_FILE = config.PROCESSED / "susceptibility_samples.csv"
NEG_RATIO = 3          # negatives per positive
NEG_BUFFER_M = 250     # keep negatives away from known landslides
BLOCK_KM = 5           # spatial CV block size
SEED = 42


def read_bgs_points():
    """Same reader as 05_check_data.py: tab-delimited .txt, UTM 45N."""
    folder = config.RAW / "bgs_landslides"
    for txt in sorted(folder.rglob("*.txt")):
        df = pd.read_csv(txt, sep="\t", skiprows=1, encoding="latin-1")
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
        if {"POINT_X", "POINT_Y"} <= set(df.columns):
            return gpd.GeoDataFrame(
                df, geometry=gpd.points_from_xy(df.POINT_X, df.POINT_Y),
                crs=config.TARGET_CRS)
    raise SystemExit("BGS inventory not found in data/raw/bgs_landslides/")


def sample_features(src, xs, ys):
    values = np.array(list(src.sample(zip(xs, ys))), dtype="float32")
    return pd.DataFrame(values, columns=list(src.descriptions))


def main():
    rng = np.random.default_rng(SEED)
    district = gpd.read_file(config.BOUNDARY_FILE).to_crs(config.TARGET_CRS)
    bgs = read_bgs_points()
    pos = gpd.sjoin(bgs, district[["district", "geometry"]],
                    predicate="within").drop(columns="index_right")
    print(f"BGS landslides inside the study area: {len(pos):,}")

    with rasterio.open(FEATURES_FILE) as src:
        # --- positives
        p = sample_features(src, pos.geometry.x, pos.geometry.y)
        p["x"], p["y"] = pos.geometry.x.values, pos.geometry.y.values
        p["year"] = pos["Year"].values
        p["bgs_id"] = pos["ID"].values
        p["district"] = pos["district"].values
        p["label"] = 1

        # --- candidate negatives: district cells away from any landslide
        shape, transform = src.shape, src.transform
        inside = ~geometry_mask(district.geometry, shape, transform)
        near = geometry_mask(bgs.buffer(NEG_BUFFER_M), shape, transform,
                             invert=True)
        rows, cols = np.nonzero(inside & ~near)
        n_neg = NEG_RATIO * len(p)
        pick = rng.choice(len(rows), size=n_neg, replace=False)
        xs, ys = rasterio.transform.xy(transform, rows[pick], cols[pick])
        n = sample_features(src, xs, ys)
        n["x"], n["y"] = np.asarray(xs), np.asarray(ys)
        n["year"], n["bgs_id"], n["label"] = np.nan, np.nan, 0
        n_pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xs, ys),
                                 crs=config.TARGET_CRS)
        n["district"] = gpd.sjoin(n_pts, district[["district", "geometry"]],
                                  how="left", predicate="within"
                                  ).groupby(level=0)["district"].first().values

    df = pd.concat([p, n], ignore_index=True)
    before = len(df)
    df = df.dropna(subset=list(src.descriptions))
    if len(df) < before:
        print(f"Dropped {before - len(df)} samples with missing features")

    block = BLOCK_KM * 1000
    df["block_id"] = ((df.x // block).astype(int).astype(str) + "_"
                      + (df.y // block).astype(int).astype(str))
    df.to_csv(SAMPLES_FILE, index=False)

    print(f"Saved {len(df):,} samples ({int(df.label.sum()):,} landslide, "
          f"{int((df.label == 0).sum()):,} non-landslide, "
          f"{df.block_id.nunique()} spatial blocks) to {SAMPLES_FILE}")
    print(df.groupby(["district", "label"]).size().unstack()
          .rename(columns={0: "non-landslide", 1: "landslide"}).to_string())
    print("\nMedian feature value, landslide vs non-landslide:")
    print(df.groupby("label")[list(src.descriptions)].median().T
          .rename(columns={0: "non-landslide", 1: "landslide"})
          .round(2).to_string())


if __name__ == "__main__":
    main()
