"""Step 12: readable classes, exposure and a check against BIPAD incidents.

1. Susceptibility classes (by share of the whole six-district area, one set
   of cut-offs so classes mean the same in every district; matches the
   spatial-CV capture rates of step 9: top 10 % of area held 62 % of
   held-out landslides, top 20 % held 79 %, top 30 % held 86 %):
       1 Very low  bottom 40 % of area
       2 Low       40-70 %
       3 Moderate  70-80 %
       4 High      80-90 %
       5 Very high top 10 %

2. Weekly risk class for one week (default 2026-07-13, or a date argument).
   Trigger level from each district's p_adjusted (10_train_trigger.py), so
   districts can differ in the same week:
       Low       p_adjusted below the 67th percentile of all district-weeks
       Elevated  at or above it
   (incident rates per level are printed.) In the Sindhupalchok-only run,
   more levels were tested: the top 5-10 % of weeks had almost the same
   incident rate as the rest of the Elevated weeks, so two levels are used.
   Risk class = 1 Low everywhere in a Low week; in an Elevated week
       susceptibility Very high -> 4 Very high, High -> 3 High,
       Moderate -> 2 Moderate, Low / Very low -> 1 Low.
   The continuous risk index (11_risk_map.py) keeps finer detail.

3. Exposure per class, for "All" and per district: area, OSM buildings
   (centroids), schools, health
   facilities (clinics + hospitals; health posts are not in OSM),
   settlements, motorable road km (same road filter as 06_features.py).

4. BIPAD check: susceptibility percentile and class at each BIPAD incident
   (mostly ward centroids, so only a rough check).

Usage:  python 12_classes_exposure.py [DATE]
Outputs (data/processed/):
  susceptibility_class_30m.tif   uint8 1-5, 0 = outside district
  risk_class_<week>.tif          uint8 1-4, 0 = outside district
  class_legend.csv               class codes and labels for both rasters
  exposure_by_class.csv          exposure per class (both schemes)
  bipad_susceptibility_check.csv one row per BIPAD incident
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely

import config

SUS_FILE = config.PROCESSED / "susceptibility_30m.tif"
PRED_FILE = config.PROCESSED / "trigger_weekly_predictions.csv"
OUT_SUS_CLASS = config.PROCESSED / "susceptibility_class_30m.tif"
OUT_LEGEND = config.PROCESSED / "class_legend.csv"
OUT_EXPOSURE = config.PROCESSED / "exposure_by_class.csv"
OUT_BIPAD = config.PROCESSED / "bipad_susceptibility_check.csv"

DEFAULT_WEEK = "2026-07-13"
SUS_AREA_CUTS = (0.40, 0.70, 0.80, 0.90)       # cumulative area shares
SUS_LABELS = {1: "Very low", 2: "Low", 3: "Moderate", 4: "High",
              5: "Very high"}
TRIGGER_QUANTILE = 0.67
RISK_LABELS = {1: "Low", 2: "Moderate", 3: "High", 4: "Very high"}
SUS_TO_RISK_ELEVATED = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4}
# same filter as 06_features.py
NOT_MOTORABLE = {"path", "footway", "steps", "pedestrian", "bridleway",
                 "cycleway", "corridor", "via_ferrata", "proposed", "None"}
ROAD_STEP_M = 30.0
CELL_KM2 = 0.03 * 0.03


def week_start(date_text):
    day = pd.Timestamp(date_text).normalize()
    return (day - pd.Timedelta(days=day.weekday())).date()


def write_class(path, data, profile, description):
    prof = profile.copy()
    prof.update(dtype="uint8", nodata=0, count=1)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(data.astype("uint8"), 1)
        dst.set_band_description(1, description)


def sample_class(cls, transform, xs, ys):
    """Class value at points (0 if outside the raster)."""
    cols, rows = ~transform * (np.asarray(xs), np.asarray(ys))
    rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
    ok = (rows >= 0) & (rows < cls.shape[0]) & (cols >= 0) & (cols < cls.shape[1])
    out = np.zeros(len(rows), dtype="uint8")
    out[ok] = cls[rows[ok], cols[ok]]
    return out


def road_points(roads):
    """Points every ROAD_STEP_M along each road line (for km per class)."""
    lines = roads.geometry.explode(index_parts=False)
    lines = lines[lines.geom_type == "LineString"]
    n = np.maximum(np.ceil(lines.length / ROAD_STEP_M).astype(int), 1)
    geoms = np.repeat(lines.values, n)
    frac = np.concatenate([(np.arange(k) + 0.5) / k for k in n])
    pts = shapely.line_interpolate_point(geoms, frac, normalized=True)
    seg_km = np.repeat(lines.length.values / n / 1000, n)
    return shapely.get_x(pts), shapely.get_y(pts), seg_km


def load_osm(crs):
    read = lambda layer: gpd.read_file(config.OSM_FILE, layer=layer).to_crs(crs)
    roads = read("roads")
    roads = roads[~roads["highway"].isin(NOT_MOTORABLE)
                  & roads.geom_type.str.contains("Line")]
    fac = read("facilities")
    pts = {
        "buildings": read("buildings").geometry.centroid,
        "schools": fac[fac.amenity == "school"].geometry.centroid,
        "health_facilities": fac[fac.amenity.isin(["clinic", "hospital"])]
        .geometry.centroid,
        "settlements": read("settlements").geometry.centroid,
    }
    return pts, road_points(roads)


def exposure(scheme, cls, labels, transform, pts, road, codes):
    """Exposure per class, for the whole study area ("All") and per district
    (`codes` = config.district_codes raster)."""
    rows = []
    sampled = {k: (sample_class(cls, transform, g.x, g.y),
                   sample_class(codes, transform, g.x, g.y))
               for k, g in pts.items()}
    road_cls = sample_class(cls, transform, road[0], road[1])
    road_dist = sample_class(codes, transform, road[0], road[1])
    areas = ["All"] + list(config.DISTRICTS)
    for d_code, d_name in enumerate(areas):
        in_d = (codes > 0) if d_code == 0 else (codes == d_code)
        for code, label in labels.items():
            row = {"scheme": scheme, "district": d_name, "class": code,
                   "label": label, "area_km2": round(float(
                       ((cls == code) & in_d).sum() * CELL_KM2), 1)}
            for k, (v, d) in sampled.items():
                sel = (v == code) & ((d > 0) if d_code == 0 else (d == d_code))
                row[k] = int(sel.sum())
            sel = (road_cls == code) & ((road_dist > 0) if d_code == 0
                                        else (road_dist == d_code))
            row["road_km"] = round(float(road[2][sel].sum()), 1)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    week = week_start(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_WEEK)
    with rasterio.open(SUS_FILE) as src:
        sus, profile, transform = src.read(1), src.profile, src.transform
    valid = ~np.isnan(sus)

    # --- 1. susceptibility classes
    cuts = np.quantile(sus[valid], SUS_AREA_CUTS)
    sus_cls = np.zeros(sus.shape, dtype="uint8")
    sus_cls[valid] = np.digitize(sus[valid], cuts) + 1
    write_class(OUT_SUS_CLASS, sus_cls, profile, "susceptibility_class")
    print("Susceptibility class cut-offs (index): "
          + ", ".join(f"{c:.3f}" for c in cuts))

    # --- 2. weekly risk class (trigger level set per district)
    pred = pd.read_csv(PRED_FILE, parse_dates=["week_start"])
    pred["week_start"] = pred.week_start.dt.date
    rows = pred[pred.week_start == week].set_index("district")
    if rows.empty:
        raise SystemExit(f"Week {week} not in {PRED_FILE.name} (covers "
                         f"{pred.week_start.min()} to {pred.week_start.max()}).")
    p_cut = float(pred.p_adjusted.quantile(TRIGGER_QUANTILE))
    pred["elevated"] = pred.p_adjusted >= p_cut
    rates = pred.groupby("elevated").any_incident.agg(["size", "mean"])
    print(f"\nTrigger cut-off p_adjusted >= {p_cut:.3f} "
          f"({TRIGGER_QUANTILE:.0%} percentile of all district-weeks):")
    print(f"  Low weeks      {rates.loc[False, 'size']:5d}, "
          f"{rates.loc[False, 'mean']:.1%} had an incident")
    print(f"  Elevated weeks {rates.loc[True, 'size']:5d}, "
          f"{rates.loc[True, 'mean']:.1%} had an incident")
    print(pred.groupby(["district", "elevated"]).any_incident.mean().unstack()
          .rename(columns={False: "incident rate, Low",
                           True: "incident rate, Elevated"})
          .round(3).to_string())

    codes = config.district_codes(sus.shape, transform, profile["crs"])
    risk_cls = np.zeros(sus.shape, dtype="uint8")
    tags = {}
    print(f"Week {week}:")
    for d_code, name in enumerate(config.DISTRICTS, start=1):
        p = float(rows.loc[name, "p_adjusted"])
        elevated = p >= p_cut
        print(f"  {name:15s} p_adjusted {p:.3f} -> "
              f"{'ELEVATED' if elevated else 'LOW'}")
        tags[f"p_adjusted_{name}"] = f"{p:.4f}"
        tags[f"trigger_{name}"] = "elevated" if elevated else "low"
        mapping = (SUS_TO_RISK_ELEVATED if elevated
                   else {k: 1 for k in SUS_LABELS})
        in_d = codes == d_code
        for s, r in mapping.items():
            risk_cls[in_d & (sus_cls == s)] = r
    out_risk = config.PROCESSED / f"risk_class_{week}.tif"
    write_class(out_risk, risk_cls, profile, f"risk_class_week_{week}")
    with rasterio.open(out_risk, "r+") as dst:
        dst.update_tags(week_start=str(week), trigger_cutoff=f"{p_cut:.4f}",
                        **tags)

    legend = pd.concat([
        pd.DataFrame({"raster": "susceptibility_class", "class": list(SUS_LABELS),
                      "label": list(SUS_LABELS.values())}),
        pd.DataFrame({"raster": "risk_class", "class": list(RISK_LABELS),
                      "label": list(RISK_LABELS.values())})])
    legend.to_csv(OUT_LEGEND, index=False)

    # --- 3. exposure
    print("\nReading OSM layers for exposure ...")
    pts, road = load_osm(profile["crs"])
    exp = pd.concat([
        exposure("susceptibility", sus_cls, SUS_LABELS, transform, pts, road,
                 codes),
        exposure(f"risk_{week}", risk_cls, RISK_LABELS, transform, pts, road,
                 codes)])
    exp.to_csv(OUT_EXPOSURE, index=False)
    print("\nExposure by class (whole study area):")
    print(exp[exp.district == "All"].drop(columns="district")
          .to_string(index=False))
    top3 = exp[(exp.scheme == "susceptibility") & (exp["class"] >= 3)
               & (exp.district != "All")].groupby("district")[
        ["area_km2", "buildings", "schools", "health_facilities", "road_km"]
    ].sum()
    print("\nIn the top 3 susceptibility classes, per district:")
    print(top3.to_string())

    # --- 4. BIPAD incidents vs susceptibility
    bip = pd.read_csv(config.BIPAD_FILE)
    g = gpd.GeoDataFrame(bip, geometry=gpd.points_from_xy(bip.longitude,
                         bip.latitude), crs="EPSG:4326").to_crs(profile["crs"])
    cls_at = sample_class(sus_cls, transform, g.geometry.x, g.geometry.y)
    cols, rows = ~transform * (g.geometry.x.values, g.geometry.y.values)
    rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
    inside = cls_at > 0
    sus_at = np.full(len(g), np.nan)
    sus_at[inside] = sus[rows[inside], cols[inside]]
    sorted_sus = np.sort(sus[valid])
    pct = np.where(inside, np.searchsorted(sorted_sus, np.nan_to_num(sus_at))
                   / sorted_sus.size, np.nan)
    check = pd.DataFrame({
        "id": bip.id, "district": bip.district,
        "incident_on": bip.incident_on.str[:10],
        "longitude": bip.longitude, "latitude": bip.latitude,
        "susceptibility": sus_at.round(4), "percentile": pct.round(3),
        "class": np.where(inside, cls_at, 0),
    })
    check.to_csv(OUT_BIPAD, index=False)

    ins = check[check["class"] > 0]
    loc = ins.drop_duplicates(["longitude", "latitude"])
    area_share = exp[(exp.scheme == "susceptibility")
                     & (exp.district == "All")].set_index("class").area_km2
    area_share = area_share / area_share.sum()
    summary = pd.DataFrame({
        "label": pd.Series(SUS_LABELS),
        "area_share": area_share,
        "incidents_share": ins["class"].value_counts(normalize=True),
        "locations_share": loc["class"].value_counts(normalize=True),
    }).fillna(0)
    print(f"\nBIPAD incidents on the map: {len(ins)} of {len(check)} "
          f"({len(loc)} distinct locations). Share per susceptibility class:")
    print(summary.round(3).to_string())
    print(f"  median percentile: incidents {ins.percentile.median():.0%}, "
          f"distinct locations {loc.percentile.median():.0%} (50% = random)")
    by_d = loc.groupby("district").agg(
        locations=("percentile", "size"),
        median_percentile=("percentile", "median"),
        share_class_4_5=("class", lambda c: (c >= 4).mean()))
    print("\nDistinct BIPAD locations per district (20% of area is class 4-5):")
    print(by_d.round(3).to_string())

    print(f"\nSaved {OUT_SUS_CLASS.name}, {out_risk.name}, {OUT_LEGEND.name}, "
          f"{OUT_EXPOSURE.name}, {OUT_BIPAD.name} to {config.PROCESSED}")


if __name__ == "__main__":
    main()
