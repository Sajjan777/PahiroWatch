"""EXTRA (timed-landslide test, step 2): join Burrows et al. Sentinel-1
landslide timing to landslide polygons and keep those inside the study area.

Sources (both downloaded to data/raw/, see README for full citations):
- Burrows, Marc & Andermann (2023), Zenodo 10.5281/zenodo.7970874, CC-BY-4.0:
  timing CSVs for 2015/2017/2018 (Jones polygons) and 2019 + "west-extension"
  (polygons in the Zenodo record).        -> data/raw/burrows_s1_timing/
- Jones et al. (2021) 12,920-polygon ASM inventory, NGDC accession 166966, OGL
  ("Contains data supplied by UKRI").      -> data/raw/bgs_polygons_166966/

Link rules (no shared ID between Burrows and Jones):
- 2015/2017/2018 main CSVs: crest point (long/lat_highpoint) -> nearest Jones
  polygon of the same monsoon year (distance and area ratio kept as checks).
- 2019 and west-extension CSVs: object_id -> polygon in the matching Zenodo
  shapefile (2017 west CSV has no coordinates; its shapefile has no .prj and
  is read as EPSG:4326, which its bounds confirm).
Timing window = S1_date1 .. S1_date2 (failure between two Sentinel-1
acquisitions, Burrows et al. 2022 NHESS). Inside-area test uses the crest
point (polygon centroid when no crest given).

Output: data/processed/landslides_timed.gpkg, layers
  timed_polygons, timed_points  (one row per timed landslide in the area)
  burrows_polygons_in_area      (all 2019 + west polygons in the area,
                                 timed or not; used by Test C)
"""
import re

import geopandas as gpd
import numpy as np
import pandas as pd

import config

RAW = config.RAW / "burrows_s1_timing"
CSV_DIR = RAW / "landslide-timing-info-15_17_18_19"
WEST_DIR = (RAW / "Nepal_monsoon-polygons-west-extensions_15_17_18_19"
            / "Nepal_monsoon-polygons-west-extensions_15_17_18_19")
P2019 = RAW / "Nepal_monsoon_2019_2000" / "Nepal_monsoon_2019_2000.shp"
JONES = config.RAW / "bgs_polygons_166966" / "DataFile5_-_12920ASMinventory.shp"
WEST_SHP = {2015: "LS_2015_west_2000", 2017: "LS_2017_west_2000",
            2018: "LS_2018_w_2000", 2019: "LS_2019_w_2000"}
OUT = config.PROCESSED / "landslides_timed.gpkg"
CRS = config.TARGET_CRS


def lower_cols(df):
    return df.rename(columns={c: c.lower() for c in df.columns})


def read_timing(year, west):
    name = f"{year}-timed-landslides{'-west-extension' if west else ''}.csv"
    c = lower_cols(pd.read_csv(CSV_DIR / name))
    c = c[c.object_id.notna()].copy()          # 2017 file ends with a count row
    c = c.rename(columns={"long_high": "long_highpoint",
                          "lat_high": "lat_highpoint",
                          "n_sar_images": "n_sar_methods"})
    c["year"] = year
    c["source"] = (f"Burrows-{year}-west-extension" if west else
                   "Burrows-2019" if year == 2019 else "Jones")
    c["csv_file"] = name
    c["csv_row"] = c.index
    for k in ("s1_date1", "s1_date2"):
        c[k] = pd.to_datetime(c[k].astype("int64").astype(str), format="%Y%m%d")
    c["window_days"] = (c.s1_date2 - c.s1_date1).dt.days
    if "time_window_days" in c:
        bad = (c.time_window_days != c.window_days).sum()
        if bad:
            print(f"  {name}: {bad} rows where time_window_days != date2-date1")
    inc = c["included_in_analysis"].astype(str).str.strip()
    c["included_in_analysis"] = inc
    c["included_flag"] = inc.str.match(r"^(Y|Yes|1)$", flags=re.I)
    return c


def link_jones(c, jones):
    pts = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(
        c.long_highpoint, c.lat_highpoint), crs=4326).to_crs(CRS)
    jy = jones[jones.yr == c.year.iloc[0]][["OBJECTID", "SHAPE_Area",
                                            "geometry"]]
    m = gpd.sjoin_nearest(pts, jy, distance_col="link_dist_m")
    m = m[~m.index.duplicated()]
    m["polygon_id"] = "Jones166966_" + m.OBJECTID.astype(str)
    m["link_area_ratio"] = m["area"] / m["SHAPE_Area"]
    poly = jy.set_index("OBJECTID").geometry.reindex(m.OBJECTID).values
    m["link_method"] = "crest point -> nearest same-year Jones polygon"
    return m.drop(columns=["index_right", "SHAPE_Area", "OBJECTID"]), poly


def link_by_id(c, shp_path, label):
    shp = gpd.read_file(shp_path)
    if shp.crs is None:
        shp = shp.set_crs(4326)
    shp = shp.to_crs(CRS)
    dup = shp.object_id.duplicated().sum()
    if dup:
        print(f"  {shp_path.name}: {dup} duplicated object_id in shapefile")
    shp = shp.drop_duplicates("object_id")
    c = c[c.object_id.isin(shp.object_id)].copy() if label else c
    poly = shp.set_index("object_id").geometry.reindex(c.object_id).values
    if "long_highpoint" in c and c.long_highpoint.notna().all():
        pt = gpd.GeoSeries(gpd.points_from_xy(c.long_highpoint,
                                               c.lat_highpoint), crs=4326
                           ).to_crs(CRS).values
        c["link_dist_m"] = gpd.GeoSeries(poly, crs=CRS).distance(
            gpd.GeoSeries(pt, crs=CRS)).values
        c["point_type"] = "crest (highpoint)"
    else:
        pt = gpd.GeoSeries(poly, crs=CRS).centroid.values
        c["link_dist_m"] = np.nan
        c["point_type"] = "polygon centroid (no crest in CSV)"
    c["polygon_id"] = f"{shp_path.stem}_" + c.object_id
    c["link_area_ratio"] = np.nan
    c["link_method"] = "object_id -> Zenodo shapefile"
    return gpd.GeoDataFrame(c, geometry=pt, crs=CRS), poly, shp


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    area = gpd.read_file(config.BOUNDARY_FILE).to_crs(CRS)[["district",
                                                            "geometry"]]
    jones = gpd.read_file(JONES).to_crs(CRS)
    jones["yr"] = jones.Monsoon_Ye.astype(str).str[:4].astype(int)

    parts, all_polys = [], []
    for year in (2015, 2017, 2018, 2019):
        for west in (False, True):
            c = read_timing(year, west)
            if not west and year != 2019:
                g, poly = link_jones(c, jones)
                g["point_type"] = "crest (highpoint)"
            else:
                path = (WEST_DIR / f"{WEST_SHP[year]}.shp") if west else P2019
                g, poly, shp = link_by_id(c, path, label=True)
                shp = shp.assign(year=year, source=c.source.iloc[0],
                                 polygon_id=f"{path.stem}_" + shp.object_id,
                                 timed=shp.object_id.isin(c.object_id))
                all_polys.append(shp[["polygon_id", "object_id", "year",
                                      "source", "timed", "geometry"]])
            g["polygon_wkb"] = gpd.GeoSeries(poly, crs=CRS).to_wkb()
            print(f"{year} {'west' if west else 'main'}: {len(c)} timing rows,"
                  f" {len(g)} linked, link dist max "
                  f"{np.nanmax(g.link_dist_m) if g.link_dist_m.notna().any() else np.nan}")
            parts.append(g)

    t = pd.concat(parts, ignore_index=True)
    t = gpd.GeoDataFrame(t, geometry="geometry", crs=CRS)
    t = gpd.sjoin(t, area, predicate="within").drop(columns="index_right")
    t = t.sort_values(["year", "source", "csv_row"]).reset_index(drop=True)
    t.insert(0, "landslide_id", [f"T{y}_{i:04d}" for i, y in
                                 enumerate(t.year)])
    t["crest_lon"] = t.to_crs(4326).geometry.x
    t["crest_lat"] = t.to_crs(4326).geometry.y

    keep = ["landslide_id", "object_id", "polygon_id", "year", "source",
            "district", "s1_date1", "s1_date2", "window_days",
            "included_in_analysis", "included_flag", "n_sar_methods",
            "multiple_sar_tracks", "point_type", "crest_lon", "crest_lat",
            "link_method", "link_dist_m", "link_area_ratio", "scar_area",
            "mean_scar_slope", "drainage_90", "csv_file", "csv_row"]
    keep = [k for k in keep if k in t]
    for k in ("s1_date1", "s1_date2"):
        t[k] = t[k].dt.strftime("%Y-%m-%d")
    pts = t[keep + ["geometry"]]
    polys = gpd.GeoDataFrame(t[keep], geometry=gpd.GeoSeries.from_wkb(
        t.polygon_wkb, crs=CRS), crs=CRS)

    allp = gpd.GeoDataFrame(pd.concat(all_polys, ignore_index=True), crs=CRS)
    cen = gpd.GeoDataFrame(allp.drop(columns="geometry"),
                           geometry=allp.centroid, crs=CRS)
    inside = gpd.sjoin(cen, area, predicate="within")
    allp = allp.loc[inside.index].assign(district=inside.district)

    polys.to_file(OUT, layer="timed_polygons", driver="GPKG")
    pts.to_file(OUT, layer="timed_points", driver="GPKG")
    allp.to_file(OUT, layer="burrows_polygons_in_area", driver="GPKG")

    print(f"\nSaved {OUT}: {len(t)} timed landslides in study area")
    print(pd.crosstab([t.year, t.source], t.district, margins=True).to_string())
    print("\nWindow length (days), all timed in area:")
    print(t.window_days.describe(percentiles=[.25, .5, .75, .9]).round(1)
          .to_string())
    print(t.groupby("year").window_days.agg(
        n="size", le14=lambda s: (s <= 14).sum(), median="median",
        max="max").to_string())
    print("\nWindow length counts:", t.window_days.value_counts()
          .sort_index().to_dict())
    print("Included_in_analysis flag Y:", int(t.included_flag.sum()),
          "| reasons for N:", t.loc[~t.included_flag, "included_in_analysis"]
          .str.replace(r"\s+", " ", regex=True).value_counts().to_dict())
    print("Jones link: dist max", t.loc[t.source == "Jones", "link_dist_m"]
          .max(), "area ratio range",
          t.loc[t.source == "Jones", "link_area_ratio"].agg(["min", "max"])
          .round(3).tolist())
    print("2019 crest far from own polygon (>50 m):",
          t.loc[(t.year == 2019) & (t.link_dist_m > 50),
                ["landslide_id", "object_id", "link_dist_m"]].to_dict("records"))
    print("\nAll Burrows 2019 / west polygons in area (by centroid):")
    print(pd.crosstab([allp.source, allp.timed], allp.district,
                      margins=True).to_string())


if __name__ == "__main__":
    main()
