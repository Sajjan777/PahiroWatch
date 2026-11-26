"""Step 6 (hybrid plan, Tier 1): stack every predictor on one 30 m grid.

The reference grid is terrain_30m.tif (UTM 45N, 30 m). Output:
  data/processed/features_30m.tif   one float32 band per feature, NaN outside
                                    the district
  data/processed/feature_legend.csv codes for the categorical bands

Bands (in order):
  elevation, slope           metres, degrees (Copernicus DEM)
  eastness, northness        sin/cos of aspect (-1..1)
  plan_curv, profile_curv    1/100 m; computed from the DEM here
  relief_330m                max-min elevation in a 11x11 window (330 m)
  landcover                  ESA WorldCover class code (categorical)
  geology                    BGS class code 1-9 (categorical)
  dist_road_m                distance to motorable OSM roads (incl. tracks)
  dist_river_m               distance to OSM rivers and streams
  buildings_per_km2          OSM building density in a ~510 m window
  rain_monsoon_mean_mm       mean Jun-Sep CHIRPS total, 1988-2018
                             (the BGS inventory years), bilinear to 30 m

Note: OSM layers are clipped to the district, so distances near the
boundary can be overestimated.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.warp import reproject
from scipy import ndimage

import config

GEE = config.RAW / "gee"
FEATURES_FILE = config.PROCESSED / "features_30m.tif"
LEGEND_FILE = config.PROCESSED / "feature_legend.csv"
NOT_MOTORABLE = {"path", "footway", "steps", "pedestrian", "bridleway",
                 "cycleway", "corridor", "via_ferrata", "proposed", "None"}
BGS_YEARS = (1988, 2018)
WORLDCOVER = {10: "Tree cover", 20: "Shrubland", 30: "Grassland",
              40: "Cropland", 50: "Built-up", 60: "Bare / sparse",
              70: "Snow and ice", 80: "Water", 90: "Herbaceous wetland",
              95: "Mangroves", 100: "Moss and lichen"}


def curvatures(z, cell, strip=512, halo=4):
    """Curvatures computed in row strips (with a halo so strip edges match a
    whole-grid computation) to keep memory low on the 6-district grid."""
    plan = np.empty(z.shape, dtype="float32")
    prof = np.empty(z.shape, dtype="float32")
    for r0 in range(0, z.shape[0], strip):
        r1 = min(r0 + strip, z.shape[0])
        a, b = max(r0 - halo, 0), min(r1 + halo, z.shape[0])
        pl, pr = _curvatures(z[a:b].astype("float64"), cell)
        plan[r0:r1], prof[r0:r1] = pl[r0 - a:r1 - a], pr[r0 - a:r1 - a]
    return plan, prof


def _curvatures(z, cell):
    """Plan and profile curvature (Zevenbergen & Thorne style, y = north)."""
    zy, zx = np.gradient(z, cell)
    zy = -zy                                   # rows run south
    zxy, zxx = np.gradient(zx, cell)
    zyy = -np.gradient(zy, cell, axis=0)
    zxy = -zxy
    p2, q2 = zx ** 2, zy ** 2
    g2 = p2 + q2
    with np.errstate(divide="ignore", invalid="ignore"):
        prof = (zxx * p2 + 2 * zxy * zx * zy + zyy * q2) / (
            g2 * (1 + g2) ** 1.5)
        plan = (zyy * p2 - 2 * zxy * zx * zy + zxx * q2) / g2 ** 1.5
    flat = g2 < 1e-8
    prof[flat], plan[flat] = 0, 0
    # convert 1/m to 1/(100 m), clip extreme values at DEM artefacts
    return (np.clip(plan * 100, -10, 10).astype("float32"),
            np.clip(prof * 100, -10, 10).astype("float32"))


def fill_nearest(arr):
    """Replace NaN cells with the value of the nearest valid cell."""
    missing = np.isnan(arr)
    if not missing.any():
        return arr
    idx = ndimage.distance_transform_edt(
        missing, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def warp_to_grid(path, band_indexes, profile, resampling):
    out = np.full((len(band_indexes), profile["height"], profile["width"]),
                  np.nan, dtype="float32")
    with rasterio.open(path) as src:
        for k, b in enumerate(band_indexes):
            reproject(rasterio.band(src, b), out[k],
                      dst_transform=profile["transform"],
                      dst_crs=profile["crs"], resampling=resampling,
                      src_nodata=src.nodata, dst_nodata=np.nan)
    return out


def distance_to(geoms, shape, transform, cell):
    lines = rasterize(((g, 1) for g in geoms), out_shape=shape,
                      transform=transform, all_touched=True, dtype="uint8")
    if not lines.any():
        return np.full(shape, np.nan, dtype="float32")
    return (ndimage.distance_transform_edt(lines == 0) * cell).astype(
        "float32")


BANDS = ["elevation", "slope", "eastness", "northness", "plan_curv",
         "profile_curv", "relief_330m", "landcover", "geology", "dist_road_m",
         "dist_river_m", "buildings_per_km2", "rain_monsoon_mean_mm"]


def main():
    # Each band is written as soon as it is computed and then freed, so the
    # 6-district grid (~24 M cells) fits in little free memory.
    with rasterio.open(GEE / "terrain_30m.tif") as src:
        profile = src.profile.copy()
    shape = (profile["height"], profile["width"])
    transform, cell = profile["transform"], profile["transform"].a
    print(f"Grid: {shape[1]} x {shape[0]} cells of {cell:.0f} m, "
          f"{profile['crs']}", flush=True)

    district = gpd.read_file(config.BOUNDARY_FILE).to_crs(profile["crs"])
    outside = geometry_mask(district.geometry, shape, transform)

    out_profile = profile.copy()
    out_profile.update(count=len(BANDS), dtype="float32", nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True,
                       blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
    dst = rasterio.open(FEATURES_FILE, "w", **out_profile)

    def write(name, arr):
        i = BANDS.index(name) + 1
        arr = np.asarray(arr, dtype="float32")
        arr[outside] = np.nan
        dst.write(arr, i)
        dst.set_band_description(i, name)
        valid = arr[~np.isnan(arr)]
        print(f"  {i:2d} {name:22s} min {valid.min():9.2f}  "
              f"mean {valid.mean():9.2f}  max {valid.max():9.2f}  "
              f"missing {np.isnan(arr[~outside]).mean():.1%}", flush=True)

    print("Terrain derivatives...", flush=True)
    with rasterio.open(GEE / "terrain_30m.tif") as src:
        write("slope", src.read(2).astype("float32"))
        aspect = np.radians(src.read(3).astype("float32"))
        write("eastness", np.sin(aspect))
        write("northness", np.cos(aspect))
        del aspect
        elevation = src.read(1).astype("float32")
    # nearest-value fill outside the district avoids fake cliffs at the edge
    z = fill_nearest(elevation)
    write("elevation", elevation)
    del elevation
    plan, prof = curvatures(z, cell)
    write("plan_curv", plan)
    write("profile_curv", prof)
    del plan, prof
    relief = ndimage.maximum_filter(z, 11)
    relief -= ndimage.minimum_filter(z, 11)
    del z
    write("relief_330m", relief)
    del relief

    print("Land cover and geology...", flush=True)
    with rasterio.open(GEE / "landcover_30m.tif") as src:
        if src.transform != transform or src.shape != shape:
            raise SystemExit("landcover_30m.tif is not on the terrain grid")
        landcover = src.read(1).astype("float32")
    landcover[landcover == 0] = np.nan          # 0 = outside the export
    write("landcover", landcover)
    del landcover
    geology = warp_to_grid(config.RAW / "bgs_geology" / "GeologyData.tif",
                           [1], profile, Resampling.nearest)[0]
    geology[(geology < 1) | (geology > 9)] = np.nan
    write("geology", geology)
    del geology

    print("OSM distances and building density...", flush=True)
    osm = config.OSM_FILE
    roads = gpd.read_file(osm, layer="roads").to_crs(profile["crs"])
    roads = roads[~roads["highway"].isin(NOT_MOTORABLE)
                  & roads.geom_type.str.contains("Line")]
    write("dist_road_m", distance_to(roads.geometry, shape, transform, cell))
    del roads
    rivers = gpd.read_file(osm, layer="rivers").to_crs(profile["crs"])
    write("dist_river_m", distance_to(rivers.geometry, shape, transform, cell))
    del rivers
    centroids = gpd.read_file(osm, layer="buildings",
                              columns=[]).to_crs(profile["crs"]).centroid
    counts = rasterize(((g, 1) for g in centroids),
                       out_shape=shape, transform=transform,
                       merge_alg=rasterio.enums.MergeAlg.add, dtype="float32")
    del centroids
    window = 17                                  # 17 x 30 m = 510 m
    density = ndimage.uniform_filter(counts, window) * window ** 2 / (
        (window * cell / 1000) ** 2)
    del counts
    write("buildings_per_km2", density)
    del density

    print("Monsoon rainfall...", flush=True)
    with rasterio.open(GEE / "rain_monsoon_totals.tif") as src:
        bands = [i + 1 for i, d in enumerate(src.descriptions)
                 if BGS_YEARS[0] <= int(d[-4:]) <= BGS_YEARS[1]]
    # bilinear-warp one year at a time and average, instead of 31 full grids
    rain = np.zeros(shape, dtype="float32")
    for b in bands:
        rain += warp_to_grid(GEE / "rain_monsoon_totals.tif", [b], profile,
                             Resampling.bilinear)[0]
    rain /= len(bands)
    rain = fill_nearest(rain)   # edge cells beyond the clipped CHIRPS grid
    write("rain_monsoon_mean_mm", rain)
    del rain
    dst.close()

    vat = pyogrio.read_dataframe(
        config.RAW / "bgs_geology" / "GeologyData.tif.vat.dbf",
        read_geometry=False)
    legend = pd.concat([
        pd.DataFrame({"band": "landcover", "code": list(WORLDCOVER),
                      "label": list(WORLDCOVER.values())}),
        pd.DataFrame({"band": "geology", "code": vat["VALUE"],
                      "label": vat["TYPE"]}),
    ])
    legend.to_csv(LEGEND_FILE, index=False)
    print(f"\nSaved {FEATURES_FILE}\nSaved {LEGEND_FILE}")


if __name__ == "__main__":
    main()
