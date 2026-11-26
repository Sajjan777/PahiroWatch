"""
06c_quake_features.py - round-2 Tier 1 layers added to the 30 m predictor stack.

Reads features_30m.tif (13 bands, NOT changed) and writes
features_30m_quake.tif = the 13 original bands + 6 new ones:

  pga_2015_max_pctg      USGS ShakeMap peak ground acceleration (%g), the
                         maximum of the 25 Apr 2015 M7.8 mainshock (us20002926)
                         and the 12 May 2015 M7.3 aftershock (us20002ejl);
                         preferred ShakeMap versions (03c), bilinear to 30 m
  dist_fault_m           Euclidean distance to the nearest GEM active fault,
                         using faults within 50 km of the study area (fold axes
                         - anticline/syncline traces - are not faults and are
                         left out). Computed from the fault lines densified to
                         15 m vertices with a KD-tree, so faults outside the
                         raster extent still count.
  forest_loss_before_2015  1 if Hansen lossyear is 2001-2014 in the cell, else 0
  forest_loss_density_300m share of cells with 2001-2014 loss within a 300 m
                         radius (circular window, 10 cells)
  dist_major_road_m      distance to OSM motorway/trunk/primary/secondary/
                         tertiary (+ their _link ramps)
  dist_minor_road_m      distance to OSM track/unclassified/residential/path/
                         service
Road distances use the same rasterise + distance-transform method as
dist_road_m in 06_features.py (roads are clipped to the study area there and
here, so distances near the boundary can be overestimated).

Forest loss uses a FIXED 2001-2014 window, not "loss before each landslide":
829 of the 2,789 BGS landslides are from 1988-2000 (Hansen starts in 2001),
the random non-landslide cells have no date, and the map needs one layer.

Bands are written one at a time (low memory).
"""
import importlib
import re
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.spatial import cKDTree

import config

s06 = importlib.import_module("06_features")

FEATURES = config.PROCESSED / "features_30m.tif"
OUT = config.PROCESSED / "features_30m_quake.tif"
FAULTS_OUT = config.PROCESSED / "active_faults_quake.gpkg"
SHAKEMAPS = [config.SHAKEMAP_DIR / f"{e}_grid.xml" for e in ("us20002926", "us20002ejl")]
FAULTS = config.FAULTS_DIR / "gem_active_faults_harmonized.gpkg"
HANSEN = config.GEE_ROUND2 / "hansen_lossyear_30m.tif"

FAULT_BUFFER_M = 50_000
FOLD_TYPES = {"Anticline", "Syncline"}
DENSIFY_M = 15
LOSS_LAST_YEAR = 14                 # lossyear 1..14 = 2001-2014
LOSS_RADIUS_CELLS = 10              # 10 x 30 m = 300 m
MAJOR = {"motorway", "trunk", "primary", "secondary", "tertiary"}
MAJOR |= {f"{h}_link" for h in MAJOR}
MINOR = {"track", "unclassified", "residential", "path", "service"}
NEW_BANDS = ["pga_2015_max_pctg", "dist_fault_m", "forest_loss_before_2015",
             "forest_loss_density_300m", "dist_major_road_m", "dist_minor_road_m"]


def read_shakemap(path):
    """ShakeMap grid.xml -> (PGA %g array, transform) on its lon/lat grid."""
    root = ET.parse(path).getroot()
    ns = re.match(r"\{.*\}", root.tag).group(0) if root.tag.startswith("{") else ""
    spec = root.find(f"{ns}grid_specification").attrib
    fields = {f.attrib["name"]: int(f.attrib["index"]) - 1
              for f in root.findall(f"{ns}grid_field")}
    data = np.array(root.find(f"{ns}grid_data").text.split(), dtype="float64")
    data = data.reshape(-1, len(fields))
    nlon, nlat = int(spec["nlon"]), int(spec["nlat"])
    lon0, lat1 = float(spec["lon_min"]), float(spec["lat_max"])
    # the header's nominal spacing is rounded (0.0167 for 1/60 deg), so take
    # the exact spacing from the extent and the cell count
    dx = (float(spec["lon_max"]) - lon0) / (nlon - 1)
    dy = (lat1 - float(spec["lat_min"])) / (nlat - 1)
    col = np.rint((data[:, fields["LON"]] - lon0) / dx).astype(int)
    row = np.rint((lat1 - data[:, fields["LAT"]]) / dy).astype(int)
    grid = np.full((nlat, nlon), np.nan, dtype="float32")
    grid[row, col] = data[:, fields["PGA"]]
    print(f"  {path.name}: {nlon} x {nlat} cells, PGA {np.nanmin(grid):.1f}-"
          f"{np.nanmax(grid):.1f} %g, {np.isnan(grid).sum()} empty cells")
    return grid, from_origin(lon0 - dx / 2, lat1 + dy / 2, dx, dy)


def pga_layer(shape, transform, crs):
    out = np.full(shape, -np.inf, dtype="float32")
    for path in SHAKEMAPS:
        grid, src_t = read_shakemap(path)
        warped = np.full(shape, np.nan, dtype="float32")
        reproject(grid, warped, src_transform=src_t, src_crs="EPSG:4326",
                  src_nodata=np.nan, dst_transform=transform, dst_crs=crs,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
        out = np.fmax(out, warped)
    return out


def fault_distance(shape, transform, crs, inside):
    faults = gpd.read_file(FAULTS).to_crs(crs)
    area = config.study_area(crs)
    near = faults[faults.intersects(area.buffer(FAULT_BUFFER_M))]
    folds = near["slip_type"].isin(FOLD_TYPES)
    near = near[~folds]
    print(f"  GEM faults within {FAULT_BUFFER_M / 1000:.0f} km: {len(near) + folds.sum()}"
          f" ({folds.sum()} fold axes dropped, {len(near)} faults kept, "
          f"{near.intersects(area).sum()} cross the study area)")
    print(near[["slip_type"]].value_counts().to_string())
    clipped = near.copy()
    clipped["geometry"] = near.geometry.intersection(area.buffer(FAULT_BUFFER_M))
    clipped.to_file(FAULTS_OUT, driver="GPKG")
    pts = []
    for geom in clipped.geometry.explode(index_parts=False):
        n = max(int(np.ceil(geom.length / DENSIFY_M)), 1)
        d = np.linspace(0, geom.length, n + 1)
        pts.append(np.column_stack([[geom.interpolate(v).x for v in d],
                                    [geom.interpolate(v).y for v in d]]))
    tree = cKDTree(np.vstack(pts))
    out = np.full(shape, np.nan, dtype="float32")
    rows, cols = np.nonzero(inside)
    for i in range(0, len(rows), 2_000_000):            # chunks for memory
        r, c = rows[i:i + 2_000_000], cols[i:i + 2_000_000]
        xs, ys = rasterio.transform.xy(transform, r, c)
        out[r, c] = tree.query(np.column_stack([xs, ys]))[0]
    return out


def main():
    with rasterio.open(FEATURES) as src:
        profile = src.profile.copy()
        shape, transform, crs = src.shape, src.transform, src.crs
        n_old, old_names = src.count, list(src.descriptions)
    cell = transform.a
    district = gpd.read_file(config.BOUNDARY_FILE).to_crs(crs)
    outside = geometry_mask(district.geometry, shape, transform)
    profile.update(count=n_old + len(NEW_BANDS), dtype="float32", nodata=np.nan,
                   compress="deflate", predictor=3, tiled=True, blockxsize=256,
                   blockysize=256, BIGTIFF="IF_SAFER")
    dst = rasterio.open(OUT, "w", **profile)

    with rasterio.open(FEATURES) as src:        # copy the 13 bands one by one
        for i in range(1, n_old + 1):
            dst.write(src.read(i), i)
            dst.set_band_description(i, old_names[i - 1])
    print(f"Copied {n_old} original bands", flush=True)

    def write(name, arr):
        i = n_old + NEW_BANDS.index(name) + 1
        arr = np.asarray(arr, dtype="float32")
        arr[outside] = np.nan
        dst.write(arr, i)
        dst.set_band_description(i, name)
        valid = arr[~outside]
        print(f"  {i:2d} {name:26s} min {np.nanmin(valid):9.3f}  mean "
              f"{np.nanmean(valid):9.3f}  max {np.nanmax(valid):9.3f}  "
              f"missing {np.isnan(valid).mean():.1%}", flush=True)

    print("Earthquake shaking...", flush=True)
    write("pga_2015_max_pctg", pga_layer(shape, transform, crs))
    print("Distance to active faults...", flush=True)
    write("dist_fault_m", fault_distance(shape, transform, crs, ~outside))

    print("Forest loss...", flush=True)
    with rasterio.open(HANSEN) as h:
        if h.transform != transform or h.shape != shape:
            raise SystemExit("hansen_lossyear_30m.tif is not on the terrain grid")
        lossyear = h.read(1)
    loss = ((lossyear >= 1) & (lossyear <= LOSS_LAST_YEAR)).astype("float32")
    del lossyear
    write("forest_loss_before_2015", loss.copy())
    r = LOSS_RADIUS_CELLS
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = ((xx ** 2 + yy ** 2) <= r ** 2).astype("float32")
    disk /= disk.sum()
    write("forest_loss_density_300m", ndimage.convolve(loss, disk, mode="nearest"))
    del loss

    print("Road type distances...", flush=True)
    roads = gpd.read_file(config.OSM_FILE, layer="roads").to_crs(crs)
    roads = roads[roads.geom_type.str.contains("Line")]
    for name, classes in (("dist_major_road_m", MAJOR), ("dist_minor_road_m", MINOR)):
        part = roads[roads["highway"].isin(classes)]
        print(f"  {name}: {len(part):,} road segments", flush=True)
        write(name, s06.distance_to(part.geometry, shape, transform, cell))
    dst.close()
    print(f"\nWrote {OUT} ({n_old + len(NEW_BANDS)} bands) and {FAULTS_OUT.name}")


if __name__ == "__main__":
    main()
