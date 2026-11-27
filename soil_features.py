"""
soil_features.py - add soil and wetness layers to the Tier 1 predictor stack.

Reads features_30m.tif (13 bands) and writes features_30m_soil.tif (17 bands):
the original 13 plus clay %, sand %, bulk density (SoilGrids, 0-30 cm) and TWI.
Silt is left out: clay + sand + silt = 100 %, so it adds no new information.

Each new layer is resampled bilinearly onto the exact 30 m grid, small gaps
(SoilGrids has none for some built-up or water pixels) are filled from
neighbours, and everything outside the study area is set to NaN.
The original features_30m.tif is not changed.
"""
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.fill import fillnodata
from rasterio.warp import Resampling, reproject

import config

FEATURES = config.PROCESSED / "features_30m.tif"
OUT = config.PROCESSED / "features_30m_soil.tif"
SOIL = config.GEE_SOIL / "soilgrids_250m.tif"
TWI = config.GEE_SOIL / "twi_90m.tif"
SRC_NODATA = config.GEE_NODATA
# (file, band number in that file, new band name)
NEW_BANDS = [
    (SOIL, 1, "clay_pct_0_30cm"),
    (SOIL, 2, "sand_pct_0_30cm"),
    (SOIL, 4, "bulk_density_0_30cm"),
    (TWI, 1, "twi"),
]


def main():
    """Build features_30m_soil.tif."""
    with rasterio.open(FEATURES) as src:
        n_old = src.count
        # same study-area mask as features.py
        district = gpd.read_file(config.BOUNDARY_FILE).to_crs(src.crs)
        outside = geometry_mask(district.geometry, src.shape, src.transform)
        profile = src.profile.copy()
        profile.update(count=n_old + len(NEW_BANDS), dtype="float32",
                       nodata=np.nan, BIGTIFF="IF_SAFER")

        with rasterio.open(OUT, "w", **profile) as dst:
            # copy the original bands one by one to keep memory low
            for i in range(1, n_old + 1):
                dst.write(src.read(i).astype("float32"), i)
                dst.set_band_description(i, src.descriptions[i - 1] or f"band_{i}")

            for j, (path, band, name) in enumerate(NEW_BANDS, start=n_old + 1):
                grid = np.full((src.height, src.width), np.nan, dtype="float32")
                with rasterio.open(path) as layer:
                    reproject(
                        source=rasterio.band(layer, band), destination=grid,
                        src_transform=layer.transform, src_crs=layer.crs, src_nodata=SRC_NODATA,
                        dst_transform=src.transform, dst_crs=src.crs, dst_nodata=np.nan,
                        resampling=Resampling.bilinear,
                    )
                gaps_before = int(np.isnan(grid[~outside]).sum())
                grid = fillnodata(grid, mask=~np.isnan(grid), max_search_distance=100)
                grid[outside] = np.nan
                gaps_after = int(np.isnan(grid[~outside]).sum())

                dst.write(grid.astype("float32"), j)
                dst.set_band_description(j, name)
                print(f"{name:22s} min {np.nanmin(grid):9.3f}  "
                      f"mean {np.nanmean(grid):9.3f}  max {np.nanmax(grid):9.3f}  "
                      f"gaps filled {gaps_before - gaps_after:,}  "
                      f"still missing {gaps_after:,}", flush=True)

    print("Wrote", OUT, f"({n_old + len(NEW_BANDS)} bands)")


if __name__ == "__main__":
    main()
