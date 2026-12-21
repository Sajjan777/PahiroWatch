"""Step 14: interactive dashboard for presenting results and predictions.

Runs locally (nothing is uploaded). Map backgrounds are OpenStreetMap tiles
that the browser loads from the internet; offline, maps show on a blank
background (everything else works offline). Start with:
    .venv\\Scripts\\python -X utf8 dashboard.py
then open http://127.0.0.1:8050 in a browser. Stop with Ctrl+C.
Optional: --tab live|forecast|where|when|exposure|data  to open on another tab
(default: overview).

Reads only existing outputs of steps 9-12 and data/live/ (no files are written).
A district selector at the top switches every tab between all six
districts and one district.
Tabs:
  0 Overview         six key charts with one-line captions (season, rain vs
                     incident rate, incidents per year, people affected per year, rain in
                     the days before a landslide, wet-ground model curve)
                     New 2026-12-10 elsewhere: warning trade-off (When),
                     slope/elevation frequency ratio (Where), deadliest
                     incidents vs trigger level (Exposure)
  Live               latest daily run of live_update.py: last 7 days (nowcast)
                     and next 7 days (GFS outlook), trigger per district, live
                     risk-class maps (toggle), last 26 weeks
                     of rain, SMAP soil moisture (re-read when files change)
  1 Weekly forecast  pick an observed week, or set a rain scenario with
                     sliders; shows trigger probability, risk map, exposure,
                     per-district trigger bars, this week vs all past weeks
  2 Where            susceptibility map, landslide vs random-cell predictor
                     distributions, land cover / geology frequency ratio,
                     class mix per district, feature importance, spatial CV,
                     leave-one-district-out test
  3 When             trigger model on unseen test years, warning trade-off,
                     lift by score quintile, per-district PR-AUC, model
                     comparison, odds ratios (charts already on Overview are
                     not repeated here, user 2026-12-21)
  4 Exposure & check exposure per class (count and per km²), High/Very
                     high exposure per district, BIPAD vs susceptibility
  5 Data sources     data sources table

Maps: the 30 m grid is averaged to 120 m (4 x 4 blocks), reprojected to Web
Mercator and drawn as a see-through image over OpenStreetMap; the
all-district view uses every 2nd cell (240 m) so the browser stays fast. Class
cut-offs are the same as in step 12. Each cell uses the trigger probability
of its own district. The scenario mode refits the step 10 model
(rain_core + district + year, unweighted, year fixed at 2025) at start-up,
so its probability equals p_adjusted.
"""
import base64
import functools
import io
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
from PIL import Image
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, dcc, html

import config

import train_trigger as trig   # same model code as step 10

P = config.PROCESSED
DISPLAY_FACTOR = 4                       # 30 m -> 120 m for display
ALL_STEP = 2                             # all-district view: 240 m
ALL = "All"
NAMES = list(config.DISTRICTS)
CODE = {n: i + 1 for i, n in enumerate(NAMES)}

# ---- design tokens (dashboard only; figures.py keeps config.RAMP) -----------
# All palettes checked with the dataviz skill's validate_palette.js (light mode):
# categorical slots pass CVD/normal-vision separation; the class ramp is one hue
# (spread 15 deg), lightness monotone, light end 2.1:1 on white.
RAMP = ["#f79a7c", "#ee6744", "#d63a26", "#a31f1c", "#650d14"]   # classes 1-5
RISK_COLORS = [RAMP[0], RAMP[2], RAMP[3], RAMP[4]]                  # risk 1-4
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
# categorical palette slots 1-6, fixed per district (colour follows the entity)
DIST_COLOR = dict(zip(config.DISTRICTS, ["#257de0", "#f47230", "#00b894",
                                         "#f2a600", "#ee7fac", "#008a17"]))
# map index / heatmap: same hue, lightest step may recede to near-white (sequential)
INDEX_SCALE = [[0, "#fff3ee"], [0.25, RAMP[0]], [0.5, RAMP[1]], [0.7, RAMP[2]],
               [0.85, RAMP[3]], [1, RAMP[4]]]
# ink and chrome: cool slate instead of grey-beige
INK, INK2, MUTED, GRID, AXIS = "#0f1b2d", "#3d4b60", "#7b8798", "#e2e8f0", "#b9c4d3"
PAGE, CARD, TINT = "#eef2f7", "#ffffff", "#f5f8fc"
HEADER_BG = "linear-gradient(120deg, #0f2a44 0%, #164e6e 55%, #137a72 100%)"
SHADOW = "0 1px 2px rgba(15,27,45,0.06), 0 4px 14px rgba(15,27,45,0.06)"
SUS_LABELS = list(config.SUS_LABELS.values())
RISK_LABELS = list(config.RISK_LABELS.values())
FONT = "Segoe UI, system-ui, -apple-system, Arial, sans-serif"


# =========================================================== load data ======
def block_mean(a, f):
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    blocks = a[:h, :w].reshape(h // f, f, w // f, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))


with rasterio.open(P / "susceptibility_30m.tif") as src:
    SUS30 = src.read(1)
    T = src.transform
CUTS = np.quantile(SUS30[~np.isnan(SUS30)], config.SUS_AREA_CUTS)
SUS = block_mean(SUS30, DISPLAY_FACTOR).astype("float32")
_codes30 = config.district_codes(SUS30.shape, T)
del SUS30
_c = DISPLAY_FACTOR // 2                 # centre cell of each 4 x 4 block
CODES = _codes30[_c::DISPLAY_FACTOR, _c::DISPLAY_FACTOR][:SUS.shape[0], :SUS.shape[1]]
del _codes30
SUS[CODES == 0] = np.nan
SUS_CLASS = np.where(np.isnan(SUS), np.nan, np.digitize(SUS, CUTS) + 1)

DISTRICT = config.read_boundary(config.TARGET_CRS)   # works if pyproj is blocked


# ---- web map (OpenStreetMap background) -------------------------------------
# Web maps use Web Mercator (EPSG:3857). The 120 m display grid (EPSG:32645) is
# reprojected ONCE as a lookup table: WEB_IDX[r, c] = flat index of the source
# cell (-1 = outside). Any display-grid array then becomes a web-map image with
# one take(). rasterio/GDAL does the reprojection (pyproj may be blocked).
def _web_index():
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    h, w = SUS.shape
    src_t = T * rasterio.Affine.scale(DISPLAY_FACTOR)
    bounds = (src_t.c, src_t.f + h * src_t.e, src_t.c + w * src_t.a, src_t.f)
    dst_t, dw, dh = calculate_default_transform(config.TARGET_CRS, "EPSG:3857", w, h, *bounds)
    idx = np.full((dh, dw), -1, dtype="int32")
    reproject(np.arange(h * w, dtype="int32").reshape(h, w), idx,
              src_transform=src_t, src_crs=config.TARGET_CRS, dst_transform=dst_t,
              dst_crs="EPSG:3857", resampling=Resampling.nearest, src_nodata=-1, dst_nodata=-1)
    return idx, dst_t


WEB_IDX, WEB_T = _web_index()
WEB_CODE = np.where(WEB_IDX >= 0, CODES.ravel()[np.maximum(WEB_IDX, 0)], 0)
EARTH_R = 6378137.0                      # Web Mercator sphere radius (m)


def merc_to_lonlat(x, y):
    return (np.degrees(np.asarray(x) / EARTH_R),
            np.degrees(2 * np.arctan(np.exp(np.asarray(y) / EARTH_R)) - np.pi / 2))


def outline(geoms):
    lon, lat = [], []
    for geom in geoms:
        for poly in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
            x, y = poly.exterior.xy
            lon += list(x) + [None]
            lat += list(y) + [None]
    return lon, lat


_dll = config.read_boundary(4326)       # lon/lat for outlines and labels
OUTLINES = {ALL: outline(_dll.geometry)}
OUTLINES.update({n: outline(_dll[_dll.district == n].geometry) for n in NAMES})
LABEL_PTS = {n: p for n, p in zip(_dll.district, _dll.geometry.representative_point())}


WEEKLY = trig.load_weekly()              # adds the district 0/1 columns
PRED = pd.read_csv(P / "trigger_weekly_predictions.csv", parse_dates=["week_start"])
PRED = PRED.merge(WEEKLY[["district", "week_start", "rain_max_3d_mm", "rain_prior_30d_mm"]],
                  on=["district", "week_start"], how="left")
P_CUT = float(PRED.p_adjusted.quantile(config.TRIGGER_QUANTILE))
_elev = PRED.p_adjusted >= P_CUT
RATE_ELEV, RATE_LOW = PRED.any_incident[_elev].mean(), PRED.any_incident[~_elev].mean()
METRICS = pd.read_csv(P / "trigger_metrics.csv")
COEF = pd.read_csv(P / "trigger_coefficients.csv")
CV = pd.read_csv(P / "susceptibility_cv_metrics.csv")
IMP = pd.read_csv(P / "susceptibility_importance.csv")
EXPO = pd.read_csv(P / "exposure_by_class.csv")
EXPO_SUS = EXPO[EXPO.scheme == "susceptibility"].reset_index(drop=True)
CHECK = pd.read_csv(P / "bipad_susceptibility_check.csv")
SAMPLES = pd.read_csv(P / "susceptibility_samples.csv", usecols=[
    "label", "district", "slope", "elevation", "dist_river_m", "northness",
    "relief_330m", "rain_monsoon_mean_mm", "landcover", "geology"])
_leg = pd.read_csv(P / "feature_legend.csv")
CAT_NAMES = {b: dict(zip(g.code.astype(int), g.label)) for b, g in _leg.groupby("band")}
N_BGS = int(SAMPLES.label.sum())
N_NEG = int((SAMPLES.label == 0).sum())

# BIPAD incidents with lon/lat and Monday week start (Nepal date)
_b = pd.read_csv(config.BIPAD_FILE)
_local = pd.to_datetime(_b.incident_on.str[:10])
BIPAD = pd.DataFrame({
    "lon": _b.longitude, "lat": _b.latitude, "date": _local.dt.date,
    "district": _b.district,
    "week_start": (_local - pd.to_timedelta(_local.dt.weekday, unit="D")),
    "title": _b.title.astype(str), "deaths": _b.deaths.fillna(0).astype(int),
})

# Scenario model = step 10 p_adjusted model (rain_core + district + year)
FEATS_Y = trig.VARIANTS[trig.MAIN] + ["year"]
SCEN_MODEL = trig.make_model(FEATS_Y, weighted=False).fit(
    WEEKLY[FEATS_Y], WEEKLY[trig.TARGET])


def scenario_p(total, max3d, prior30, district):
    row = {"rain_total_mm": total, "rain_max_3d_mm": max3d,
           "rain_prior_30d_mm": prior30, "year": trig.REPORTING_YEAR}
    row.update({f"dist_{n}": float(n == district) for n in NAMES})
    return float(SCEN_MODEL.predict_proba(pd.DataFrame([row])[FEATS_Y])[0, 1])


def cv_value(cv, fold):
    r = CV[(CV.cv == cv) & (CV.fold == fold)]
    return float(r.auc.iloc[0])


SP_AUC, SP_SD = cv_value("spatial_groupkfold", "mean"), cv_value("spatial_groupkfold", "std")
LODO_AUC, LODO_SD = (cv_value("leave_one_district_out", "mean"),
                     cv_value("leave_one_district_out", "std"))
LODO = {n: cv_value("leave_one_district_out", n) for n in NAMES}
MET = METRICS.set_index("variant")
TOP3_ALL = EXPO_SUS[(EXPO_SUS["class"] >= 3) & (EXPO_SUS.district == ALL)]
Q = WEEKLY[["rain_total_mm", "rain_prior_30d_mm"]].quantile([0.5, 0.9])


# ============================================================ figures =======
def base_layout(fig, height=460, title=None):
    # "main<br>sub": the part after <br> becomes a native subtitle (a multi-line
    # title text gets clipped at the top of the figure)
    main, _, sub = (title or "").partition("<br>")
    t = None
    if title:
        t = dict(text=main, x=0, y=0.99, yref="container", yanchor="top",
                 font=dict(size=18, color=INK))
        if sub:
            t["subtitle"] = dict(text=sub, font=dict(size=13, color=INK2))
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, color=INK2, size=14),
        # title pinned to the top; legend sits between title and plot area
        margin=dict(l=10, r=10, t=(115 if sub else 100) if title else 40, b=10),
        title=t,
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=INK2, size=13)),
        hoverlabel=dict(font=dict(family=FONT, color=INK, size=13), bgcolor="white",
                        bordercolor=AXIS),
        barcornerradius=4,               # rounded bar ends
    )
    # no grid lines; no dragging/zooming (axes fixed, drag does nothing)
    fig.update_layout(dragmode=False)
    axis = dict(showgrid=False, linecolor=AXIS, linewidth=1, zeroline=False, fixedrange=True,
                ticks="outside", tickcolor=AXIS, ticklen=4,
                tickfont=dict(color=MUTED, size=12), title_font=dict(color=INK2, size=13))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _rgb(c):
    """'#rrggbb' or 'rgb(r, g, b)' -> (r, g, b)."""
    if c.startswith("#"):
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    return tuple(int(float(v)) for v in c[c.index("(") + 1:-1].split(",")[:3])


INDEX_LUT = np.array([_rgb(c) for c in sample_colorscale(INDEX_SCALE, np.linspace(0, 1, 256))],
                     dtype="uint8")
MAP_W, MAP_H = 820, 600                  # approx. plot area (px), for the start zoom


def map_figure(grid, district, kind, labels=None, colors=None, title=None,
               points=None, zmax=None):
    """grid: an array on the 120 m display grid. It is drawn as a see-through
    image over OpenStreetMap tiles (tiles need internet; offline the colours,
    outlines and labels still show on a blank background)."""
    vals = np.full(WEB_IDX.shape, np.nan, dtype="float32")
    ok = WEB_IDX >= 0
    vals[ok] = grid.ravel()[WEB_IDX[ok]]
    if district != ALL:
        vals[WEB_CODE != CODE[district]] = np.nan
    rows, cols = np.nonzero(np.isfinite(vals))
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    step = ALL_STEP if district == ALL else 1          # smaller image for the big view
    vals = vals[r0:r1:step, c0:c1:step]

    # colour the cells: RGBA image, transparent where there is no data
    rgba = np.zeros(vals.shape + (4,), dtype="uint8")
    fin = np.isfinite(vals)
    if kind == "class":
        lut = np.array([_rgb(c) for c in colors], dtype="uint8")
        idx = np.clip(vals[fin].astype(int) - 1, 0, len(colors) - 1)
        rgba[fin, :3] = lut[idx]
        # lowest class lets more of the base map through (calm background)
        rgba[fin, 3] = np.where(idx == 0, 130, 255)
        opacity = 0.7
    else:
        zmax = zmax or float(np.nanmax(vals))
        rgba[fin, :3] = INDEX_LUT[np.clip(vals[fin] / zmax * 255, 0, 255).astype(int)]
        rgba[fin, 3] = 255
        opacity = 0.75
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    # image corners in lon/lat (Web Mercator metres -> degrees)
    x0, y0 = WEB_T.c + c0 * WEB_T.a, WEB_T.f + r0 * WEB_T.e
    x1 = x0 + vals.shape[1] * step * WEB_T.a
    y1 = y0 + vals.shape[0] * step * WEB_T.e
    (lon0, lon1), (lat0, lat1) = merc_to_lonlat([x0, x1], [y0, y1])
    corners = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1]]
    # MapLibre: the world is 512 px wide at zoom 0
    zoom = min(np.log2(2 * np.pi * EARTH_R * MAP_W / (512 * (x1 - x0))),
               np.log2(2 * np.pi * EARTH_R * MAP_H / (512 * (y0 - y1)))) - 0.1
    cx, cy = merc_to_lonlat((x0 + x1) / 2, (y0 + y1) / 2)

    fig = go.Figure()
    lon, lat = OUTLINES[district]
    fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode="lines", hoverinfo="skip",
                                line=dict(color=INK, width=2), showlegend=False))
    if kind == "class":                  # legend entries for the classes
        for lab, colr in zip(labels, colors):
            fig.add_trace(go.Scattermap(lon=[None], lat=[None], mode="markers", name=lab,
                                        marker=dict(size=14, color=colr)))
    else:                                # colour bar for the continuous index
        fig.add_trace(go.Scattermap(
            lon=[float(cx)] * 2, lat=[float(cy)] * 2, mode="markers", hoverinfo="skip",
            showlegend=False,
            marker=dict(size=0, color=[0, zmax], colorscale=INDEX_SCALE, cmin=0, cmax=zmax,
                        showscale=True, colorbar=dict(thickness=14, len=0.6, outlinewidth=0,
                                                      bgcolor="rgba(255,255,255,0.85)",
                                                      tickfont=dict(color=INK2),
                                                      title=dict(text="index", side="right")))))
    if district == ALL:
        fig.add_trace(go.Scattermap(
            lon=[p.x for p in LABEL_PTS.values()], lat=[p.y for p in LABEL_PTS.values()],
            mode="text", text=list(LABEL_PTS), showlegend=False,
            textfont=dict(size=15, color=INK), hoverinfo="skip"))
    if points is not None and len(points):
        fig.add_trace(go.Scattermap(
            lon=points.lon, lat=points.lat, mode="markers", name="BIPAD incident this week",
            marker=dict(size=13, color=BLUE, opacity=0.95),
            text=points.date.astype(str) + " · " + points.district + "<br>"
            + points.title.str[:60] + "<br>deaths: " + points.deaths.astype(str),
            hovertemplate="%{text}<extra></extra>"))
    base_layout(fig, height=720, title=title)
    fig.update_layout(
        dragmode="pan",                  # maps only: drag moves the map (wheel zooms)
        map=dict(style="open-street-map", center=dict(lon=float(cx), lat=float(cy)),
                 zoom=float(zoom),
                 layers=[dict(sourcetype="image", source=uri, coordinates=corners,
                              opacity=opacity, below="traces")]),
        legend=dict(y=0.02, yanchor="bottom", x=0.01, bgcolor="rgba(255,255,255,0.92)",
                    bordercolor=GRID, borderwidth=1),
        margin=dict(l=0, r=0, b=0, t=60))
    return fig


def district_series(district):
    """Weekly series for one district, or the six-district mean for All."""
    if district != ALL:
        return PRED[PRED.district == district]
    return (PRED.groupby("week_start", as_index=False)
            .agg(rain_total_mm=("rain_total_mm", "mean"),
                 p_adjusted=("p_adjusted", "mean"),
                 any_incident=("any_incident", "max")))


def fig_year_series(week, mark, district):
    """Two stacked panels sharing the date axis (no dual y-axis)."""
    year = week.year
    d = district_series(district)
    d = d[d.week_start.dt.year == year]
    inc = d[d.any_incident == 1]
    where = district if district != ALL else "mean of 6 districts"
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.35, 0.65],
                        vertical_spacing=0.06)
    fig.add_trace(go.Bar(x=d.week_start, y=d.rain_total_mm, name="Weekly rain",
                         marker_color=AXIS, showlegend=False,
                         hovertemplate="%{x|%d %b}: %{y:.0f} mm<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=d.week_start, y=d.p_adjusted, name="Trigger probability",
                             line=dict(color=BLUE, width=2),
                             hovertemplate="%{x|%d %b}: p = %{y:.2f}<extra></extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=inc.week_start, y=inc.p_adjusted, mode="markers",
                             name="Week with BIPAD incident" + (" (any district)"
                                                                if district == ALL else ""),
                             marker=dict(size=9, color=ORANGE, line=dict(color="white", width=1.5)),
                             hovertemplate="%{x|%d %b}: incident(s)<extra></extra>"), 2, 1)
    if mark:
        for r in (1, 2):
            fig.add_vline(x=pd.Timestamp(week), line=dict(color=INK, width=1), row=r, col=1)
    base_layout(fig, height=480,
                title=f"Weekly rain and trigger probability, {year} ({where})")
    fig.update_yaxes(title_text="rain (mm)", row=1, col=1)
    fig.update_yaxes(title_text="probability", range=[0, 1], row=2, col=1)
    return fig


def fig_importance():
    d = IMP.sort_values("auc_drop_mean")
    fig = go.Figure(go.Bar(
        x=d.auc_drop_mean, y=d.feature, orientation="h", marker_color=BLUE,
        error_x=dict(type="data", array=d.auc_drop_std, color=MUTED, thickness=1, width=0),
        hovertemplate="%{y}: AUC drop %{x:.3f}<extra></extra>"))
    base_layout(fig, height=520, title="Feature importance (AUC drop when shuffled)")
    fig.update_xaxes(title="AUC drop on held-out spatial folds")
    return fig


def fig_capture():
    tops = [10, 20, 30]
    vals = [cv_value("spatial_groupkfold", f"capture_top{t}pct") for t in tops]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"Top {t}% of area" for t in tops], y=vals, marker_color=BLUE,
                         name="Held-out landslides captured", text=[f"{v:.0%}" for v in vals],
                         textposition="outside",
                         hovertemplate="%{x}: %{y:.0%} of landslides<extra></extra>"))
    fig.add_trace(go.Scatter(x=[f"Top {t}% of area" for t in tops], y=[t / 100 for t in tops],
                             mode="markers+lines", name="Random map would capture",
                             line=dict(color=MUTED, dash="dot"), marker=dict(size=9, color=MUTED)))
    base_layout(fig, height=430, title="Landslides captured by most susceptible area")
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    return fig


def fig_lodo():
    fig = go.Figure(go.Bar(
        x=NAMES, y=[LODO[n] for n in NAMES], marker_color=BLUE,
        text=[f"{LODO[n]:.2f}" for n in NAMES], textposition="outside",
        hovertemplate="test on %{x}: AUC %{y:.3f}<extra></extra>"))
    base_layout(fig, height=520,
                title="Transfer test: trained on 5 districts, tested on the 6th")
    fig.update_yaxes(range=[0, 1.05], title="AUC on unseen district")
    return fig


def fig_test_period():
    """Small multiples: one panel per district, same axes."""
    te = PRED[PRED.split == "test"]
    thr = float(MET.loc["rain_core", "threshold"])
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, shared_yaxes=True,
                        vertical_spacing=0.09, horizontal_spacing=0.04,
                        subplot_titles=list(NAMES))
    for k, n in enumerate(NAMES):
        r, c = k // 2 + 1, k % 2 + 1
        d = te[te.district == n]
        inc = d[d.any_incident == 1]
        fig.add_trace(go.Scatter(x=d.week_start, y=d.score_eval, line=dict(color=BLUE, width=1.5),
                                 name="Danger score of the week", showlegend=k == 0,
                                 hovertemplate="week of %{x|%d %b %Y}: danger score "
                                               "%{y:.2f}<extra></extra>"), r, c)
        fig.add_trace(go.Scatter(x=inc.week_start, y=inc.score_eval, mode="markers",
                                 name="A landslide was reported that week", showlegend=k == 0,
                                 marker=dict(size=7, color=ORANGE,
                                             line=dict(color="white", width=1)),
                                 hovertemplate="week of %{x|%d %b %Y}: landslide "
                                               "reported<extra></extra>"), r, c)
    base_layout(fig, height=760,
                title="Did the danger score go up when landslides happened?"
                      "<br>2023–2026, years the model never saw while learning · "
                      "blue line = danger score (0 calm, 1 very dangerous) · "
                      "orange dot = landslide reported")
    fig.update_layout(showlegend=False)          # explained in the subtitle and caption
    fig.update_yaxes(range=[0, 1])
    fig.update_annotations(font=dict(size=13, color=INK))
    return fig


def fig_variants():
    order = ["monsoon_only", "rain_core_no_district", "rain_core", "rain_core_year",
             "rain_all", "rain_all_year"]
    names = ["Warn every<br>monsoon week", "Rain model,<br>no district", "Rain model<br>(USED)",
             "Rain model<br>+ year trend", "9 rain<br>measures", "9 rain measures<br>+ year trend"]
    d = MET.loc[order]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=d.pr_auc, name="How well it picks out landslide weeks",
                         marker_color=BLUE, text=d.pr_auc.round(2), textposition="outside",
                         hovertemplate="%{x}: skill %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Bar(x=names, y=d.recall, name="Share of landslide weeks it warned about",
                         marker_color=ORANGE, text=[f"{v:.0%}" for v in d.recall],
                         textposition="outside",
                         hovertemplate="%{x}: warned %{y:.0%} of landslide weeks<extra></extra>"))
    prev = float(d.test_prevalence.iloc[0])
    fig.add_trace(go.Scatter(x=[names[0], names[-1]], y=[prev, prev], mode="lines",
                             name=f"Skill of pure guessing ({prev:.2f})",
                             line=dict(color=INK2, dash="dot", width=1.5), hoverinfo="skip"))
    base_layout(fig, height=500, title="Which warning method works best?"
                                       "<br>tested on 2023–2026 · higher is better")
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(range=[0, 1.05])
    return fig


def fig_district_trigger():
    pooled = [MET.loc[f"rain_core | {n}", "pr_auc"] for n in NAMES]
    left = [MET.loc[f"leave_out | {n}", "pr_auc"] for n in NAMES]
    prev = [MET.loc[f"rain_core | {n}", "incident_weeks"]
            / MET.loc[f"rain_core | {n}", "test_weeks"] for n in NAMES]
    fig = go.Figure()
    for vals, name, colr in [(pooled, "Our model", BLUE),
                             (left, "Model that never saw this district", ORANGE),
                             (prev, "Pure guessing", MUTED)]:
        fig.add_trace(go.Bar(x=NAMES, y=vals, name=name, marker_color=colr,
                             hovertemplate="%{x}: skill %{y:.2f}<extra></extra>"))
    base_layout(fig, height=480, title="How good is the warning in each district?"
                                       "<br>skill at picking out landslide weeks, "
                                       "2023–2026 · higher is better")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(range=[0, 1])
    return fig


def fig_odds():
    names = {"rain_total_mm": "Rain this week", "rain_max_3d_mm": "Heaviest 3 days of rain",
             "rain_prior_30d_mm": "Rain in the month before<br>(how wet the ground is)"}
    d = (COEF[COEF.feature.isin(names)].assign(name=lambda x: x.feature.map(names))
         .sort_values("odds_ratio_per_sd"))
    fig = go.Figure(go.Bar(x=d.odds_ratio_per_sd, y=d.name, orientation="h", marker_color=BLUE,
                           text=["×%.1f" % v for v in d.odds_ratio_per_sd], textposition="outside",
                           hovertemplate="%{y}: odds ×%{x:.2f} when it is clearly "
                                         "wetter than usual<extra></extra>"))
    base_layout(fig, height=380, title="Which rain matters most?"
                                       "<br>how much the odds of a landslide week go up "
                                       "when this rain is clearly higher than usual")
    fig.update_xaxes(range=[0, max(3.2, d.odds_ratio_per_sd.max() * 1.25)],
                     title="times higher odds (×1 = no change)")
    return fig


EXPO_FIELDS = {"buildings": "Buildings", "schools": "Schools",
               "health_facilities": "Clinics + hospitals", "settlements": "Settlements",
               "road_km": "Motorable road (km)"}


def fig_exposure(field, district):
    """Left: count per class. Right: the same per km² (removes the area effect:
    the Very low class is 40 % of the area, Very high only 10 %)."""
    d = EXPO_SUS[EXPO_SUS.district == district]
    where = "all 6 districts" if district == ALL else district
    dens = d[field] / d.area_km2.where(d.area_km2 > 0)
    per = "per km²" if field in ("buildings", "road_km") else "per 100 km²"
    if per == "per 100 km²":
        dens = dens * 100
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["Total in class", f"Density ({per})"])
    for k, (vals, fmt) in enumerate([(d[field], "{:,.0f}"), (dens, "{:,.1f}")]):
        fig.add_trace(go.Bar(x=d.label, y=vals, marker_color=RAMP,
                             marker_line=dict(color="white", width=2), showlegend=False,
                             text=[fmt.format(v) for v in vals], textposition="outside",
                             cliponaxis=False,
                             hovertemplate="%{x}: %{y:,.2f}<extra></extra>"), 1, k + 1)
        fig.update_yaxes(range=[0, max(np.nanmax(vals), 1e-9) * 1.18], row=1, col=k + 1)
    base_layout(fig, height=480,
                title=f"{EXPO_FIELDS[field]} per susceptibility class, {where}")
    fig.update_annotations(font=dict(size=14, color=INK))
    return fig


def fig_expo_districts(field, district):
    """Per district: how much of the chosen exposure sits in High + Very high."""
    d = EXPO_SUS[EXPO_SUS.district != ALL]
    tot = d.groupby("district")[field].sum().reindex(NAMES)
    hv = d[d["class"] >= 4].pivot(index="district", columns="class", values=field).reindex(NAMES)
    names = NAMES[::-1]
    opac = [1.0 if district in (ALL, n) else 0.3 for n in names]
    fig = go.Figure()
    for cls in (4, 5):
        share = hv[cls] / tot
        fig.add_trace(go.Bar(
            y=names, x=hv.loc[names, cls], orientation="h", name=SUS_LABELS[cls - 1],
            marker=dict(color=RAMP[cls - 1], opacity=opac, line=dict(color="white", width=2)),
            customdata=share.loc[names],
            hovertemplate="%{y}, " + SUS_LABELS[cls - 1]
            + ": %{x:,.0f} (%{customdata:.0%} of district)<extra></extra>"))
    total_hv = hv.sum(axis=1)
    for n in names:
        fig.add_annotation(x=total_hv[n], y=n, text=f"  {total_hv[n]:,.0f} · "
                           f"{total_hv[n] / tot[n]:.0%} of district",
                           xanchor="left", showarrow=False, font=dict(size=13, color=INK2))
    base_layout(fig, height=460,
                title=f"{EXPO_FIELDS[field]} in High + Very high susceptibility, per district")
    fig.update_layout(barmode="stack", bargap=0.3)
    fig.update_xaxes(range=[0, total_hv.max() * 1.35])
    return fig


def fig_bipad_check(district):
    c = CHECK[CHECK["class"] > 0]
    if district != ALL:
        c = c[c.district == district]
    loc = c.drop_duplicates(["longitude", "latitude"])
    a = EXPO_SUS[EXPO_SUS.district == district].area_km2.to_numpy()
    area = a / a.sum()
    inc = c["class"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
    lo = loc["class"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
    fig = go.Figure()
    for vals, name, colr in [(area, "Share of area", MUTED),
                             (inc.values, f"Share of BIPAD incidents (n={len(c)})", BLUE),
                             (lo.values, f"Share of distinct locations (n={len(loc)})", ORANGE)]:
        fig.add_trace(go.Bar(x=SUS_LABELS, y=vals, name=name, marker_color=colr,
                             hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480, title=f"BIPAD incidents vs susceptibility class, {where}")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(tickformat=".0%")
    return fig


# ---- forecast tab extras ----------------------------------------------------
def fig_week_districts(rows, district, observed):
    """Trigger probability of every district for the chosen week / scenario."""
    names = NAMES[::-1]
    d = rows.reindex(names)
    elev = d.p_adjusted >= P_CUT
    opac = [1.0 if district in (ALL, n) else 0.3 for n in names]
    text = [f"  {p:.2f} · {'ELEVATED' if e else 'Low'} · {r:.0f} mm"
            + (f" · {int(i)} incident(s)" if observed and i > 0 else "")
            for p, e, r, i in zip(d.p_adjusted, elev, d.rain_total_mm, d.incidents.fillna(0))]
    fig = go.Figure(go.Bar(
        y=names, x=d.p_adjusted, orientation="h",
        marker=dict(color=[ORANGE if e else BLUE for e in elev], opacity=opac),
        text=text, textposition="outside", cliponaxis=False, showlegend=False,
        hovertemplate="%{y}: p = %{x:.3f}<extra></extra>"))
    base_layout(fig, height=440,
                title="Trigger probability per district "
                      f"<span style='font-size:13px;color:{INK2}'>· orange = Elevated, "
                      "blue = Low · label: p · level · rain this week</span>")
    fig.update_xaxes(range=[0, 1.25], tickvals=[0, 0.25, 0.5, 0.75, 1],
                     title="trigger probability (p_adjusted)")
    return fig


def fig_rain_space(rows, shown, observed):
    """This week's rain against every district-week since 2011."""
    d = PRED[PRED.district.isin(shown)]
    fig = go.Figure()
    for flag, name, colr, size, op in [(0, "Week without incident", MUTED, 5, 0.35),
                                       (1, "Week with BIPAD incident", ORANGE, 8, 0.85)]:
        s = d[d.any_incident == flag]
        fig.add_trace(go.Scattergl(
            x=s.rain_total_mm.clip(lower=1), y=s.rain_prior_30d_mm.clip(lower=1),
            mode="markers", name=f"{name} (n={len(s):,})",
            marker=dict(size=size, color=colr, opacity=op,
                        line=dict(color="white", width=0.5)),
            customdata=np.stack([s.district, s.week_start.dt.strftime("%d %b %Y")], axis=1),
            hovertemplate="%{customdata[0]}, %{customdata[1]}<br>week %{x:.0f} mm · "
                          "previous 30 d %{y:.0f} mm<extra></extra>"))
    cur = rows.loc[shown]
    fig.add_trace(go.Scatter(
        x=cur.rain_total_mm.clip(lower=1), y=cur.rain_prior_30d_mm.clip(lower=1),
        mode="markers", name="This week" if observed else "Scenario",
        text=list(cur.index),
        marker=dict(size=15, color=INK, symbol="diamond", line=dict(color="white", width=2)),
        hovertemplate="%{text}: week %{x:.0f} mm · previous 30 d %{y:.0f} mm<extra></extra>"))
    where = "all 6 districts" if len(shown) > 1 else shown[0]
    base_layout(fig, height=440,
                title=f"{'This week' if observed else 'Scenario'} vs every week 2011–2026, {where}")
    fig.update_xaxes(type="log", title="rain this week (mm, log scale; < 1 shown at 1)")
    fig.update_yaxes(type="log", title="rain in previous 30 days (mm, log)")
    return fig


# ---- where tab extras -------------------------------------------------------
FEATURE_PANELS = [("slope", "Slope (°)"), ("elevation", "Elevation (m)"),
                  ("dist_river_m", "Distance to river (m)"),
                  ("northness", "Northness (−1 south … +1 north)"),
                  ("relief_330m", "Local relief within 330 m (m)"),
                  ("rain_monsoon_mean_mm", "Mean monsoon rain (mm)")]


def samples_for(district):
    return SAMPLES if district == ALL else SAMPLES[SAMPLES.district == district]


def fig_feature_compare(district):
    s = samples_for(district)
    n1, n0 = int(s.label.sum()), int((s.label == 0).sum())
    fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.07, vertical_spacing=0.14,
                        subplot_titles=[t for _, t in FEATURE_PANELS])
    for k, (f, _) in enumerate(FEATURE_PANELS):
        r, c = k // 3 + 1, k % 3 + 1
        for lab, name, colr in [(0, "Random cell", BLUE), (1, "BGS landslide", ORANGE)]:
            fig.add_trace(go.Box(y=s.loc[s.label == lab, f], name=name, marker_color=colr,
                                 boxpoints=False, line=dict(width=2), legendgroup=name,
                                 showlegend=k == 0), r, c)
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=680,
                title=f"Where landslides happen vs random cells, {where} "
                      f"<span style='font-size:13px;color:{INK2}'>· {n1:,} landslides, "
                      f"{n0:,} random cells · box = middle 50 %, line = median</span>")
    fig.update_xaxes(showticklabels=False)
    fig.update_annotations(font=dict(size=14, color=INK))
    fig.update_layout(margin=dict(t=130), legend=dict(y=1.09))   # clear of panel titles
    return fig


def freq_ratio(s, band, min_random=30):
    t = pd.crosstab(s[band].round().astype(int), s.label)
    share = t / t.sum()
    out = pd.DataFrame({"fr": share[1] / share[0], "n1": t[1], "n0": t[0]})
    out = out[out.n0 >= min_random]
    out["name"] = [CAT_NAMES[band].get(c, str(c)) for c in out.index]
    return out.sort_values("fr")


def fig_freq_ratio(district):
    s = samples_for(district)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.22,
                        subplot_titles=["Land cover (ESA WorldCover)", "Geology (BGS)"])
    for k, band in enumerate(["landcover", "geology"]):
        d = freq_ratio(s, band)
        fig.add_trace(go.Bar(
            y=d.name, x=d.fr, orientation="h", showlegend=False,
            marker_color=[ORANGE if v > 1 else BLUE for v in d.fr],
            text=[f"×{v:.2f}" for v in d.fr], textposition="outside", cliponaxis=False,
            customdata=np.stack([d.n1, d.n0], axis=1),
            hovertemplate="%{y}: ×%{x:.2f}<br>%{customdata[0]} landslides, "
                          "%{customdata[1]} random cells<extra></extra>"), 1, k + 1)
        fig.update_xaxes(range=[0, max(2.0, d.fr.max() * 1.3)], row=1, col=k + 1)
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"How much more often landslides occur in each class"
                      f"<br><span style='font-size:13px;color:{INK2}'>{where} · frequency "
                      "ratio: ×1 = as often as by chance · orange = more often</span>")
    fig.update_annotations(font=dict(size=14, color=INK))
    return fig


def fig_class_mix():
    d = EXPO_SUS.pivot(index="district", columns="class", values="area_km2")
    share = d.div(d.sum(axis=1), axis=0)
    order = NAMES[::-1] + [ALL]
    labels = [n if n != ALL else "All 6 districts" for n in order]
    fig = go.Figure()
    for cls in range(1, 6):
        v = share.loc[order, cls]
        fig.add_trace(go.Bar(
            y=labels, x=v, orientation="h", name=SUS_LABELS[cls - 1],
            marker=dict(color=RAMP[cls - 1], line=dict(color="white", width=2)),
            text=[f"{x:.0%}" if x >= 0.06 else "" for x in v], textposition="inside",
            insidetextanchor="middle",
            insidetextfont=dict(color=INK if cls <= 2 else "white", size=12),
            customdata=d.loc[order, cls],
            hovertemplate="%{y}, " + SUS_LABELS[cls - 1]
            + ": %{x:.0%} (%{customdata:,.0f} km²)<extra></extra>"))
    base_layout(fig, height=480, title="Share of each district's area per susceptibility class")
    fig.update_layout(barmode="stack", bargap=0.3, legend=dict(traceorder="normal"))
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    return fig


# ---- when tab extras --------------------------------------------------------
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
RAIN_BINS, RAIN_LBL = [0, 10, 25, 50, 100, 150, np.inf], ["<10", "10–25", "25–50",
                                                           "50–100", "100–150", "≥150"]
PRIOR_BINS, PRIOR_LBL = [0, 50, 150, 300, 500, np.inf], ["<50", "50–150", "150–300",
                                                         "300–500", "≥500"]


def pred_for(district):
    return PRED if district == ALL else PRED[PRED.district == district]


def fig_lift(district):
    """Out-of-sample: test weeks ranked by the model score, in five equal groups."""
    te = pred_for(district)
    te = te[te.split == "test"].copy()
    te["q"] = pd.qcut(te.score_eval.rank(method="first"), 5,
                      labels=["Lowest 20 %", "2nd", "3rd", "4th", "Highest 20 %"])
    r = te.groupby("q", observed=True).any_incident.agg(["mean", "sum", "count"])
    prev = te.any_incident.mean()
    fig = go.Figure(go.Bar(
        x=r.index.astype(str), y=r["mean"], marker_color=BLUE,
        text=[f"{m:.0%} ({s}/{c})" for m, s, c in zip(r["mean"], r["sum"], r["count"])],
        textposition="outside", cliponaxis=False, showlegend=False,
        hovertemplate="%{x}: %{y:.0%} of weeks had an incident<extra></extra>"))
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"Do high-danger weeks really have more landslides?"
                      f"<br><span style='font-size:13px;color:{INK2}'>{where} · 2023–2026 "
                      "· % of weeks with a reported landslide</span>")
    fig.update_xaxes(title="weeks sorted by danger score, split into 5 equal groups")
    fig.update_yaxes(tickformat=".0%", range=[0, max(r["mean"].max() * 1.2, 0.1)])
    return fig


def fig_rain_matrix(district):
    """Observed (model-free) incident rate by weekly rain × previous-30-day rain."""
    d = pred_for(district).copy()
    d["rb"] = pd.cut(d.rain_total_mm, RAIN_BINS, right=False, labels=RAIN_LBL)
    d["pb"] = pd.cut(d.rain_prior_30d_mm, PRIOR_BINS, right=False, labels=PRIOR_LBL)
    g = d.groupby(["pb", "rb"], observed=False).any_incident.agg(["mean", "count"])
    rate = g["mean"].unstack().reindex(index=PRIOR_LBL, columns=RAIN_LBL)
    n = g["count"].unstack().reindex(index=PRIOR_LBL, columns=RAIN_LBL).fillna(0).astype(int)
    z = rate.where(n >= 10)
    fig = go.Figure(go.Heatmap(
        z=z.values, x=RAIN_LBL, y=PRIOR_LBL, colorscale=INDEX_SCALE, zmin=0, zmax=0.8,
        xgap=2, ygap=2, hoverongaps=False, customdata=n.values,
        hovertemplate="week %{x} mm, previous 30 d %{y} mm<br>"
                      "%{z:.0%} of %{customdata} weeks had an incident<extra></extra>",
        colorbar=dict(tickformat=".0%", thickness=14, len=0.8, outlinewidth=0,
                      title=dict(text="weeks with<br>incident", side="right"))))
    for i, pl in enumerate(PRIOR_LBL):
        for j, rl in enumerate(RAIN_LBL):
            v, c = z.iloc[i, j], n.iloc[i, j]
            txt = "–" if c == 0 else (f"n={c}" if pd.isna(v) else f"<b>{v:.0%}</b><br>n={c}")
            fig.add_annotation(x=rl, y=pl, text=txt, showarrow=False,
                               font=dict(size=12, color="white" if (v or 0) > 0.4 else INK))
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"Weeks with an incident, by rain, 2011–2026"
                      f"<br><span style='font-size:13px;color:{INK2}'>{where} · observed, "
                      "no model · blank = fewer than 10 weeks</span>")
    fig.update_xaxes(title="rain this week (mm)", showgrid=False)
    fig.update_yaxes(title="rain in previous 30 days (mm)", showgrid=False)
    return fig


def fig_season(district):
    d = pred_for(district)
    m = (d.groupby("month").agg(rain=("rain_total_mm", "mean"), inc=("incidents", "sum"))
         .reindex(range(1, 13), fill_value=0))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=["Mean weekly rain (mm)", "BIPAD incidents, 2011–2026"])
    fig.add_trace(go.Bar(x=MONTHS, y=m.rain, marker_color=BLUE, showlegend=False,
                         text=[f"{v:.0f}" for v in m.rain], textposition="outside",
                         cliponaxis=False,
                         hovertemplate="%{x}: %{y:.0f} mm per week<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(x=MONTHS, y=m.inc, marker_color=ORANGE, showlegend=False,
                         text=[f"{v:.0f}" if v else "" for v in m.inc], textposition="outside",
                         cliponaxis=False,
                         hovertemplate="%{x}: %{y} incidents<extra></extra>"), 2, 1)
    share = m.inc.loc[6:9].sum() / max(m.inc.sum(), 1)
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"Season: rain and incidents by month, {where} "
                      f"<span style='font-size:13px;color:{INK2}'>· {share:.0%} of "
                      "incidents in Jun–Sep</span>")
    fig.update_yaxes(range=[0, m.rain.max() * 1.25], row=1, col=1)
    fig.update_yaxes(range=[0, max(m.inc.max(), 1) * 1.3], row=2, col=1)
    fig.update_annotations(font=dict(size=14, color=INK))
    return fig


def fig_yearly(district):
    t = PRED.groupby(["year", "district"]).incidents.sum().unstack(fill_value=0)
    names = NAMES if district == ALL else [district]
    fig = go.Figure()
    for n in names:
        fig.add_trace(go.Bar(x=t.index, y=t[n], name=n,
                             marker=dict(color=DIST_COLOR[n], line=dict(color="white", width=1)),
                             hovertemplate=n + ", %{x}: %{y} incidents<extra></extra>"))
    tot = t[names].sum(axis=1)
    fig.add_trace(go.Scatter(x=t.index, y=tot, mode="text", text=[f"{v}" for v in tot],
                             textposition="top center", showlegend=False, hoverinfo="skip",
                             textfont=dict(size=12, color=INK2)))
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"BIPAD incidents per year"
                      f"<br><span style='font-size:13px;color:{INK2}'>{where} · reporting "
                      "grows over time · 2011 from April, 2026 to September</span>")
    fig.update_layout(barmode="stack", bargap=0.2, margin=dict(t=125))
    fig.update_xaxes(dtick=1, tickangle=-45)
    fig.update_yaxes(range=[0, tot.max() * 1.18])
    return fig


def fig_impact(district):
    """BIPAD human impact per year: deaths, missing, injured (stacked)."""
    d = WEEKLY if district == ALL else WEEKLY[WEEKLY.district == district]
    y = d.groupby("year")[["deaths", "missing", "injured"]].sum()
    fig = go.Figure()
    for col_, name, colr in [("deaths", "Deaths", RAMP[4]), ("missing", "Missing", RAMP[2]),
                             ("injured", "Injured", RAMP[0])]:
        fig.add_trace(go.Bar(x=y.index, y=y[col_], name=f"{name} ({int(y[col_].sum()):,})",
                             marker=dict(color=colr, line=dict(color="white", width=1)),
                             hovertemplate=name + ", %{x}: %{y}<extra></extra>"))
    tot = y.sum(axis=1)
    fig.add_trace(go.Scatter(x=y.index, y=tot, mode="text",
                             text=[f"{v:.0f}" if v else "" for v in tot],
                             textposition="top center", showlegend=False, hoverinfo="skip",
                             textfont=dict(size=12, color=INK2)))
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"People affected by landslides per year<br>{where} · BIPAD, "
                      "2011 from April, 2026 to September")
    fig.update_layout(barmode="stack", bargap=0.2, legend=dict(traceorder="normal"))
    fig.update_xaxes(dtick=1, tickangle=-45)
    fig.update_yaxes(range=[0, max(tot.max(), 1) * 1.18])
    return fig


# ---- insight charts (2026-12-10) ---------------------------------------------
# Daily district rain from IMERG (gee_round2 export, Dec 2010 - Nov 2026): used
# only for the day-by-day "rain before a landslide" chart (CHIRPS is stored
# per point, not per district-day).
def _load_imerg_daily():
    files = sorted(config.GEE_ROUND2.glob("imerg_daily_*.csv"))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d.n_images >= 48]                              # complete days only
    d["date"] = pd.to_datetime(d.date)
    return d.pivot_table(index="date", columns="district", values="imerg_mm")


IMERG_DAY = _load_imerg_daily()
# one "event" = a district-day with >= 1 BIPAD incident (Nepal date)
EVENTS = (pd.DataFrame({"district": _b.district, "date": _local.dt.normalize()})
          .drop_duplicates().reset_index(drop=True))
OFFSETS = np.arange(-30, 4)


def _buildup(district):
    """Mean daily rain on days -30..+3 around each event, and the normal rain
    for those calendar days (same district, all years, 15-day smoothed)."""
    ev = EVENTS if district == ALL else EVENTS[EVENTS.district == district]
    ev = ev[(ev.date >= IMERG_DAY.index.min() + pd.Timedelta(days=31))
            & (ev.date <= IMERG_DAY.index.max() - pd.Timedelta(days=3))]
    clim = (IMERG_DAY.groupby(IMERG_DAY.index.dayofyear).mean()
            .rolling(15, center=True, min_periods=1).mean())
    obs, nor = [], []
    for o in OFFSETS:
        days = ev.date + pd.Timedelta(days=int(o))
        obs.append(np.nanmean([IMERG_DAY.at[x, dd] if x in IMERG_DAY.index else np.nan
                               for x, dd in zip(days, ev.district)]))
        nor.append(np.nanmean([clim.at[min(x.dayofyear, 365), dd]
                               for x, dd in zip(days, ev.district)]))
    return np.array(obs), np.array(nor), len(ev)


@functools.lru_cache(maxsize=None)        # data are fixed: compute once per district
def fig_buildup(district):
    where = "all 6 districts" if district == ALL else district
    if IMERG_DAY is None:
        return base_layout(go.Figure(), title="Daily IMERG rain not found")
    obs, nor, n = _buildup(district)
    k0 = int(np.where(OFFSETS == 0)[0][0])
    burst = obs[k0 - 2:k0 + 1].sum() / max(nor[k0 - 2:k0 + 1].sum(), 1e-9)
    month = obs[:k0 - 7].sum() / max(nor[:k0 - 7].sum(), 1e-9)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=OFFSETS, y=obs, name="rain around landslide days",
                         marker_color=[ORANGE if -2 <= o <= 0 else AXIS for o in OFFSETS],
                         hovertemplate="day %{x}: %{y:.1f} mm<extra></extra>"))
    fig.add_trace(go.Scatter(x=OFFSETS, y=nor, name="normal rain for those dates",
                             mode="lines", line=dict(color=INK, width=2, dash="dot"),
                             hovertemplate="day %{x}: normal %{y:.1f} mm<extra></extra>"))
    base_layout(fig, height=480,
                title=f"Rain in the days before a landslide<br>{where} · {n} landslide days "
                      f"(BIPAD), IMERG daily rain · last 3 days ×{burst:.1f} normal, "
                      f"days −30…−8 ×{month:.1f}")
    fig.update_xaxes(title="days before (−) / after (+) the landslide day (0)", dtick=5)
    fig.update_yaxes(title="mean rain per day (mm)")
    return fig


@functools.lru_cache(maxsize=None)
def fig_wet_ground(district):
    """Model curve: chance of a reported landslide vs this week's rain, for
    dry / typical / very wet previous 30 days (monsoon weeks' 25/50/90th pct)."""
    names = NAMES if district == ALL else [district]
    mon = WEEKLY[WEEKLY.month.between(*config.MONSOON_MONTHS) & WEEKLY.district.isin(names)]
    ratio = float((mon.rain_max_3d_mm / mon.rain_total_mm)[mon.rain_total_mm >= 20].median())
    levels = mon.rain_prior_30d_mm.quantile([0.25, 0.5, 0.9]).to_numpy()
    xs = np.arange(0, 251, 5)
    fig = go.Figure()
    curves = []
    for lv, lab, colr in zip(levels, ["drier", "typical", "very wet"], [BLUE, AQUA, ORANGE]):
        p = np.array([np.mean([scenario_p(x, x * ratio, lv, n) for n in names]) for x in xs])
        curves.append(p)
        fig.add_trace(go.Scatter(x=xs, y=p, mode="lines", line=dict(color=colr, width=3),
                                 name=f"previous 30 days {lab} ({lv:.0f} mm)",
                                 hovertemplate=f"{lab}: %{{x}} mm this week → p %{{y:.0%}}<extra></extra>"))
    i100 = int(np.where(xs == 100)[0][0])
    where = "all 6 districts (mean)" if district == ALL else district
    base_layout(fig, height=480,
                title=f"Same storm, wetter ground, higher danger<br>{where} · model · "
                      f"100 mm in a week: {curves[0][i100]:.0%} after a drier month, "
                      f"{curves[2][i100]:.0%} after a very wet one")
    fig.update_xaxes(title="rain this week (mm)")
    fig.update_yaxes(title="chance of a reported landslide that week", tickformat=".0%",
                     range=[0, 1])
    return fig


def fig_tradeoff(district):
    """Out-of-sample: how many landslide weeks are caught for a given number of
    warning weeks per year (test 2023-26), vs warning every monsoon week."""
    te = pred_for(district)
    te = te[te.split == "test"]
    n_d = te.district.nunique()
    yrs = te.week_start.nunique() / 52.18
    y = te.any_incident.to_numpy() == 1
    s = te.score_eval.to_numpy()
    thr = np.unique(np.quantile(s, np.linspace(0, 0.995, 200)))[::-1]
    per_yr = [(s >= t).sum() / n_d / yrs for t in thr]
    caught = [(y & (s >= t)).sum() / max(y.sum(), 1) for t in thr]
    mon = te.month.between(*config.MONSOON_MONTHS).to_numpy()
    m_x, m_y = mon.sum() / n_d / yrs, (y & mon).sum() / max(y.sum(), 1)
    t_main = float(MET.loc["rain_core", "threshold"])
    a_x, a_y = (s >= t_main).sum() / n_d / yrs, (y & (s >= t_main)).sum() / max(y.sum(), 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=per_yr, y=caught, mode="lines", line=dict(color=BLUE, width=3),
                             name="rain model, at different alarm levels",
                             hovertemplate="%{x:.1f} warning weeks/yr → %{y:.0%} caught<extra></extra>"))
    fig.add_trace(go.Scatter(x=[a_x], y=[a_y], mode="markers+text", name="our chosen alarm level",
                             marker=dict(size=14, color=BLUE, line=dict(color="white", width=2)),
                             text=[f"{a_x:.0f} warnings/yr → {a_y:.0%} caught"], textposition="middle right",
                             hovertemplate="model threshold: %{x:.1f} weeks/yr, %{y:.0%} caught<extra></extra>"))
    fig.add_trace(go.Scatter(x=[m_x], y=[m_y], mode="markers+text", name="warn every Jun–Sep week",
                             marker=dict(size=14, color=ORANGE, symbol="diamond",
                                         line=dict(color="white", width=2)),
                             text=[f"{m_x:.0f} warnings/yr → {m_y:.0%} caught"], textposition="bottom right",
                             hovertemplate="season rule: %{x:.1f} weeks/yr, %{y:.0%} caught<extra></extra>"))
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"More warnings catch more landslides, but cost more false alarms"
                      f"<br>{where} · 2023–2026 · per district per year")
    fig.update_xaxes(title="warning weeks per district per year", range=[0, max(per_yr) * 1.02])
    fig.update_yaxes(title="share of landslide weeks warned", tickformat=".0%", range=[0, 1.05])
    return fig


SLOPE_BINS, SLOPE_LBL = [0, 10, 20, 30, 40, 50, 90], ["0–10°", "10–20°", "20–30°", "30–40°",
                                                     "40–50°", "≥50°"]
ELEV_BINS = [0, 1000, 2000, 3000, 4000, 5000, 9000]
ELEV_LBL = ["<1,000 m", "1–2,000 m", "2–3,000 m", "3–4,000 m", "4–5,000 m", "≥5,000 m"]


def fig_terrain_fr(district):
    """Frequency ratio by slope and elevation band: share of landslides / share
    of random cells (random cells stand for the area)."""
    s = samples_for(district)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["Slope", "Elevation"])
    for k, (f, bins, lbl) in enumerate([("slope", SLOPE_BINS, SLOPE_LBL),
                                        ("elevation", ELEV_BINS, ELEV_LBL)]):
        band = pd.cut(s[f], bins, right=False, labels=lbl)
        t = pd.crosstab(band, s.label).reindex(lbl, fill_value=0)
        share = t / t.sum()
        fr = (share[1] / share[0]).where(t[0] >= 30)
        fig.add_trace(go.Bar(
            x=lbl, y=fr, showlegend=False,
            marker_color=[ORANGE if v > 1 else BLUE for v in fr.fillna(0)],
            text=[f"×{v:.1f}" if pd.notna(v) else "few cells" for v in fr],
            textposition="outside", cliponaxis=False,
            customdata=np.stack([t[1], t[0]], axis=1),
            hovertemplate="%{x}: ×%{y:.2f}<br>%{customdata[0]} landslides, "
                          "%{customdata[1]} random cells<extra></extra>"), 1, k + 1)
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"Which slopes and heights fail most<br>{where} · ×1 = as often as "
                      "the area share · orange = more landslides than expected")
    fig.update_yaxes(title_text="frequency ratio", row=1, col=1)
    fig.update_annotations(font=dict(size=14, color=INK))
    return fig


# deadliest incidents (BIPAD) and whether that district-week was rated Elevated
_dead = pd.DataFrame({"district": _b.district, "date": _local,
                      "week_start": BIPAD.week_start, "title": _b.title.astype(str),
                      "toll": _b.deaths.fillna(0) + _b.missing.fillna(0),
                      "deaths": _b.deaths.fillna(0).astype(int),
                      "missing": _b.missing.fillna(0).astype(int)})
_dead = _dead.merge(PRED[["district", "week_start", "p_adjusted", "rain_total_mm"]],
                    on=["district", "week_start"], how="left")


def fig_deadliest(district):
    d = _dead if district == ALL else _dead[_dead.district == district]
    d = d[d.toll > 0].sort_values(["toll", "date"], ascending=[False, True]).head(10)
    d = d.iloc[::-1]
    elev = d.p_adjusted >= P_CUT
    lab = [f"{r.date:%d %b %Y} · {r.district}" for r in d.itertuples()]
    fig = go.Figure(go.Bar(
        x=d.toll, y=lab, orientation="h",
        marker_color=[ORANGE if e else BLUE for e in elev],
        text=[f"{int(t)}  ·  p {p:.2f}" if pd.notna(p) else f"{int(t)}"
              for t, p in zip(d.toll, d.p_adjusted)],
        textposition="outside", cliponaxis=False,
        customdata=np.stack([d.title.str[:70], d.deaths, d.missing,
                             d.rain_total_mm.fillna(np.nan)], axis=1),
        hovertemplate="%{y}<br>%{customdata[0]}<br>deaths %{customdata[1]}, missing "
                      "%{customdata[2]}<br>rain that week %{customdata[3]:.0f} mm"
                      "<extra></extra>"))
    where = "all 6 districts" if district == ALL else district
    n_e = int(elev.sum())
    base_layout(fig, height=480,
                title=f"Deadliest landslides and the forecast that week<br>{where} · deaths + "
                      f"missing · orange = trigger Elevated ({n_e} of {len(d)}) · blue = Low · "
                      "model fitted on all years")
    fig.update_xaxes(title="people dead or missing", range=[0, d.toll.max() * 1.35 if len(d) else 1])
    fig.update_layout(margin=dict(l=10))
    return fig


# ======================================================== live data =========
LIVE = config.ROOT / "data" / "live"     # written daily by live_update.py
_live_cache = {}


def load_live():
    """Latest outputs of live_update.py, re-read when latest_status.csv
    changes (the 6 AM task rewrites it); None if the live update never ran."""
    status_file = LIVE / "latest_status.csv"
    if not status_file.exists():
        return None
    stamp = status_file.stat().st_mtime
    if _live_cache.get("stamp") == stamp:
        return _live_cache["data"]
    st = pd.read_csv(status_file)
    if "window_end" not in st.columns:       # status from before the rolling nowcast
        return None
    has_outlook = "p_outlook" in st.columns and st.p_outlook.notna().all()
    d = {"status": st.set_index("district"), "has_outlook": has_outlook,
         "now_start": pd.Timestamp(st.window_start.iloc[0]),
         "now_end": pd.Timestamp(st.window_end.iloc[0]),
         "pred": pd.read_csv(LIVE / "trigger_predictions_live.csv", parse_dates=["week_start"]),
         "rolling": pd.read_csv(LIVE / "rolling_7d_live.csv", parse_dates=["window_end"]),
         "weekly": pd.read_csv(LIVE / "trigger_weekly_imerg_live.csv", parse_dates=["week_start"]),
         "imerg": pd.read_csv(LIVE / "imerg_daily_live.csv", parse_dates=["date"]),
         "smap": pd.read_csv(LIVE / "smap_daily_live.csv", parse_dates=["date"]),
         "bipad": pd.read_csv(LIVE / "bipad_incidents_live.csv", usecols=["incident_on"]),
         "grid_now": _live_grid(LIVE / "risk_class_now_live.tif"),
         "grid_outlook": _live_grid(LIVE / "risk_class_outlook_live.tif") if has_outlook else None}
    if has_outlook:
        d["out_start"] = pd.Timestamp(st.outlook_start.iloc[0])
        d["out_end"] = pd.Timestamp(st.outlook_end.iloc[0])
    _live_cache.update(stamp=stamp, data=d)
    return d


def _live_grid(cls_file):
    """Live risk-class GeoTIFF on the display grid (None if missing)."""
    if not cls_file.exists():
        return None
    with rasterio.open(cls_file) as src:
        a = src.read(1)
    g = a[_c::DISPLAY_FACTOR, _c::DISPLAY_FACTOR][:SUS.shape[0], :SUS.shape[1]]
    return np.where((g == 0) | (CODES == 0), np.nan, g).astype("float32")


def fig_live_districts(lv, district):
    st = lv["status"]
    cut = float(st.trigger_cutoff.iloc[0])
    names = NAMES if district == ALL else [district]
    series = [("p_live", "trigger_level", "last 7 days", 1.0, None)]
    if lv["has_outlook"]:
        series.append(("p_outlook", "outlook_level", "next 7 days (GFS outlook)", 0.55, "/"))
    fig = go.Figure()
    for col_p, col_lvl, label, opacity, pattern in series:
        fig.add_trace(go.Bar(
            x=names, y=st.loc[names, col_p], name=label, opacity=opacity,
            marker_color=[ORANGE if st.loc[n, col_lvl] == "Elevated" else BLUE for n in names],
            marker_pattern_shape=pattern,
            text=[f"{st.loc[n, col_p]:.3f}" for n in names], textposition="outside",
            hovertemplate="%{x}, " + label + ": p = %{y:.3f}<extra></extra>"))
    top = max(cut, st.p_live.max(), st.p_outlook.max() if lv["has_outlook"] else 0)
    base_layout(fig, title="Trigger probability per district<br>solid = last 7 days, "
                           "hatched = next 7 days; orange = Elevated, blue = Low")
    fig.update_layout(barmode="group", showlegend=False)
    fig.update_yaxes(title="probability", range=[0, top * 1.3])
    return fig


def fig_live_weeks(lv, district):
    """Weekly rain (bars, last 26 weeks) and live trigger probability (line)."""
    names = NAMES if district == ALL else [district]
    wk = lv["weekly"][lv["weekly"].district.isin(names)]
    wk = wk[wk.week_start >= wk.week_start.max() - pd.Timedelta(weeks=25)]
    rain = wk.groupby("week_start").rain_total_mm.mean()
    # daily line: p of the 7 days ending on that day (highest shown district)
    pr = lv["rolling"][lv["rolling"].district.isin(names)].groupby("window_end").p_live.max()
    cut = float(lv["status"].trigger_cutoff.iloc[0])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    # bar centred on its Monday-Sunday week
    fig.add_trace(go.Bar(x=rain.index + pd.Timedelta(days=3), y=rain.values, width=6 * 86400000,
                         name="rain per week (mm)", marker_color=AQUA,
                         customdata=[f"{w:%d %b}" for w in rain.index],
                         hovertemplate="week of %{customdata}: %{y:.0f} mm<extra></extra>"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=pr.index, y=pr.values, name="trigger probability, last 7 days",
                             mode="lines", line=dict(color=ORANGE, width=3),
                             hovertemplate="7 days to %{x|%d %b}: p = %{y:.3f}<extra></extra>"),
                  secondary_y=True)
    top = pr.max() if len(pr) else 0
    if lv["has_outlook"] and len(pr):
        po = lv["status"].loc[names, "p_outlook"].max()
        top = max(top, po)
        fig.add_trace(go.Scatter(
            x=[pr.index[-1], lv["out_end"]], y=[pr.iloc[-1], po],
            name="GFS outlook, next 7 days", mode="lines+markers",
            line=dict(color=ORANGE, width=2, dash="dash"),
            marker=dict(size=[0, 11], symbol="diamond"),
            hovertemplate="7 days to %{x|%d %b} (forecast): p = %{y:.3f}<extra></extra>"),
            secondary_y=True)
    where = "mean of 6 districts (line: highest district)" if district == ALL else district
    base_layout(fig, title=f"Last 26 weeks: rain and trigger probability<br>IMERG satellite "
                           f"rain, {where}; dashed = GFS outlook")
    fig.update_yaxes(title="mm per week", secondary_y=False)
    fig.update_yaxes(title="probability", range=[0, max(cut * 2, top * 1.2)],
                     secondary_y=True, showgrid=False, tickformat=".2f", nticks=6)
    return fig


def fig_live_soil(lv, district):
    names = NAMES if district == ALL else [district]
    sm = lv["smap"][lv["smap"].district.isin(names)]
    fig = go.Figure()
    for n in names:
        s = sm[sm.district == n]
        fig.add_trace(go.Scatter(x=s.date, y=s.sm_rootzone, name=n, mode="lines",
                                 line=dict(color=DIST_COLOR[n], width=2),
                                 hovertemplate=n + " %{x|%d %b}: %{y:.3f} m³/m³<extra></extra>"))
    base_layout(fig, title="Soil moisture this year (SMAP satellite, root zone 0–100 cm)"
                           "<br>shown for information; tested, it did not improve the forecast")
    fig.update_yaxes(title="m³ water per m³ soil")
    return fig


# ============================================================ layout ========
def card(children, style=None):
    s = {"background": CARD, "borderRadius": "14px", "padding": "18px",
         "border": f"1px solid {GRID}", "boxShadow": SHADOW, "marginBottom": "18px"}
    s.update(style or {})
    return html.Div(children, style=s)


def kpi(value, label, sub=None, style=None, accent=None):
    """Stat tile. accent = colour of the top stripe (a status colour passed via
    style['color'] also tints the value, as before)."""
    st = dict(style or {})
    value_color = st.pop("color", INK)
    st.pop("borderLeft", None)           # old side stripe -> top stripe + tint
    stripe = accent or (value_color if value_color != INK else BLUE)
    bg = f"linear-gradient(180deg, {value_color}14 0%, {CARD} 70%)" if value_color != INK else CARD
    s = {"background": bg, "borderRadius": "14px", "padding": "16px 18px",
         "border": f"1px solid {GRID}", "borderTop": f"4px solid {stripe}",
         "boxShadow": SHADOW, "flex": "1 1 150px"}
    s.update(st)
    return html.Div([
        html.Div(label, style={"fontSize": "13px", "color": INK2, "fontWeight": 600,
                               "textTransform": "uppercase", "letterSpacing": "0.04em"}),
        html.Div(value, style={"fontSize": "32px", "fontWeight": 700, "color": value_color,
                               "lineHeight": "1.25", "margin": "4px 0 2px"}),
        html.Div(sub or "", style={"fontSize": "12px", "color": MUTED}),
    ], style=s)


def row(*children, gap="16px"):
    return html.Div(list(children), style={"display": "flex", "gap": gap,
                                           "flexWrap": "wrap", "alignItems": "stretch"})


def col(children, flex="1 1 420px"):
    return html.Div(children, style={"flex": flex, "minWidth": "0"})


def graph(fig_or_id, zoom=False, **kw):
    # no toolbar (camera/zoom/pan/reset icons), no scroll- or double-click zoom;
    # hover tooltips still work. zoom=True (the OSM maps): mouse-wheel zoom,
    # drag to pan, double-click to go back to the start view.
    cfg = {"displayModeBar": False, "scrollZoom": zoom, "doubleClick": "reset" if zoom else False,
           "showTips": False}
    if isinstance(fig_or_id, str):
        return dcc.Graph(id=fig_or_id, config=cfg, **kw)
    return dcc.Graph(figure=fig_or_id, config=cfg, **kw)


_weeks = (PRED.groupby("week_start")
          .agg(rain=("rain_total_mm", "mean"), incidents=("incidents", "sum"))
          .reset_index().sort_values("week_start", ascending=False))
WEEK_OPTIONS = [{"label": f"{r.week_start:%Y-%m-%d} · {r.rain:.0f} mm (mean)"
                 + (f" · {int(r.incidents)} incident(s)" if r.incidents else ""),
                 "value": f"{r.week_start:%Y-%m-%d}"} for r in _weeks.itertuples()]
DISTRICT_OPTIONS = ([{"label": "All 6 districts", "value": ALL}]
                    + [{"label": n, "value": n} for n in NAMES])

label_style = {"fontSize": "13px", "color": INK2, "fontWeight": 600, "marginBottom": "4px"}

header = html.Div([
    html.Div(row(
        html.Div([
            html.Div("PahiroWatch", style={"fontSize": "44px", "fontWeight": 800,
                                           "color": "white", "lineHeight": "1.2"}),
        ], style={"flex": "3 1 500px", "alignSelf": "center"}),
        html.Div([
            html.Div("District", style={**label_style, "color": "#d3e3ef"}),
            dcc.Dropdown(id="district", options=DISTRICT_OPTIONS, value=ALL,
                         clearable=False, searchable=False, style={"color": INK}),
        ], style={"flex": "1 1 220px", "alignSelf": "center"}),
    ), style={"background": HEADER_BG, "borderRadius": "16px", "padding": "22px 26px",
              "boxShadow": "0 6px 20px rgba(15,42,68,0.25)"}),
    html.Div(style={"height": "16px"}),
    row(
        kpi(f"{SP_AUC:.3f}", "Susceptibility AUC", accent=BLUE),
        kpi(f"{LODO_AUC:.2f}", "AUC on an unseen district", accent=AQUA),
        kpi(f"{MET.loc['rain_core', 'pr_auc']:.2f}", "Trigger PR-AUC, test 2023–26",
            accent=VIOLET),
        kpi(f"{TOP3_ALL.buildings.sum():,.0f}", "buildings in top 30 % susceptible area",
            accent=RAMP[2]),
    ),
], style={"marginBottom": "8px"})

def chart_card(graph_id, caption):
    """A chart plus a one-line plain-language note on what it shows."""
    return card([graph(graph_id),
                 html.Div(caption, style={"fontSize": "14px", "color": INK2,
                                          "background": TINT, "borderLeft": f"3px solid {AQUA}",
                                          "borderRadius": "6px", "padding": "10px 12px",
                                          "marginTop": "6px"})])


OVERVIEW = [
    ("ov-season", "When: almost all landslides come with the monsoon. Rain peaks in "
                  "July, and so do reported incidents."),
    ("ov-rain", "Why rain matters: the wetter the week and the month before it, the more "
                "often a landslide is reported. Read left to right and bottom to top."),
    ("ov-yearly", "Reporting: BIPAD records many more incidents in recent years. The "
                  "forecast fixes reporting at the 2025 level so years are comparable."),
    ("ov-impact", "Impact: deaths, missing and injured people reported with these "
                  "incidents, per year."),
    ("ov-buildup", "Trigger: the month before a landslide is about normal for the season; "
                   "the danger comes from a burst of heavy rain in the last 2–3 days "
                   "(orange)."),
    ("ov-wet", "How much rain is dangerous? The chance rises steeply with this week's rain, "
               "and a wetter month before adds about a quarter on top (soil already full "
               "of water)."),
]

tab_overview = html.Div([
    *[row(*[col(chart_card(gid, cap)) for gid, cap in OVERVIEW[k:k + 2]])
      for k in range(0, len(OVERVIEW), 2)],
])

tab_forecast = html.Div([
    row(
        col(card([
            html.Div("Mode", style=label_style),
            dcc.RadioItems(id="mode", value="observed", inline=True,
                           options=[{"label": " Observed week", "value": "observed"},
                                    {"label": " Rain scenario", "value": "scenario"}],
                           inputStyle={"marginLeft": "12px"}),
            html.Div(id="observed-box", children=[
                html.Div("Week (Monday start · mean rain · incidents)",
                         style={**label_style, "marginTop": "12px"}),
                dcc.Dropdown(id="week", options=WEEK_OPTIONS, value=config.DEFAULT_WEEK,
                             clearable=False, searchable=True),
            ]),
            html.Div(id="scenario-box", children=[
                html.Div("Rain this week (mm)", style={**label_style, "marginTop": "12px"}),
                dcc.Slider(id="s-total", min=0, max=350, step=5, value=150,
                           marks={0: "0", 100: "100", 200: "200", 300: "300"}),
                html.Div("Wettest 3 days (mm)", style={**label_style, "marginTop": "14px"}),
                dcc.Slider(id="s-3d", min=0, max=300, step=5, value=100,
                           marks={0: "0", 100: "100", 200: "200", 300: "300"}),
                html.Div("Rain in previous 30 days (mm)",
                         style={**label_style, "marginTop": "14px"}),
                dcc.Slider(id="s-30", min=0, max=900, step=10, value=400,
                           marks={0: "0", 300: "300", 600: "600", 900: "900"}),
                html.Div(f"Same rain applied to the selected district(s). For reference "
                         f"(all district-weeks): median week "
                         f"{Q.loc[0.5, 'rain_total_mm']:.0f} mm, wettest 10 % > "
                         f"{Q.loc[0.9, 'rain_total_mm']:.0f} mm; previous-30-day rain "
                         f"median {Q.loc[0.5, 'rain_prior_30d_mm']:.0f} mm, wettest 10 % > "
                         f"{Q.loc[0.9, 'rain_prior_30d_mm']:.0f} mm.",
                         style={"fontSize": "12px", "color": MUTED, "marginTop": "10px"}),
            ]),
            html.Div("Map", style={**label_style, "marginTop": "14px"}),
            dcc.RadioItems(id="maptype", value="class", inline=True,
                           options=[{"label": " Risk classes", "value": "class"},
                                    {"label": " Risk index", "value": "index"}],
                           inputStyle={"marginLeft": "12px"}),
        ]), flex="1 1 320px"),
        col(html.Div(id="week-kpis"), flex="2 1 520px"),
    ),
    row(
        col(card(dcc.Loading(graph("risk-map", zoom=True), type="circle", color=BLUE)),
            flex="3 1 560px"),
        col([card(html.Div(id="week-exposure")),
             card(dcc.Markdown(
                 "**How to read this.** Risk = susceptibility × the weekly trigger "
                 "probability of the cell's own district. Where a district's trigger is "
                 "**Low**, the whole district is Low risk; where it is **Elevated**, risk "
                 "classes follow susceptibility. The risk index is relative (for ranking "
                 "cells and comparing weeks), not the chance that a given slope fails.",
                 style={"fontSize": "13px", "color": INK2}))],
            flex="1 1 300px"),
    ),
    row(col(card(graph("week-districts"))), col(card(graph("rain-space")))),
    card(graph("year-series")),
])

tab_where = html.Div([
    row(
        col(card(dcc.Loading(graph("sus-map", zoom=True), type="circle", color=BLUE)),
            flex="3 1 560px"),
        col([card(graph(fig_capture()))], flex="1 1 340px"),
    ),
    card(graph("feature-compare")),
    chart_card("terrain-fr", "Landslides crowd onto slopes steeper than 30° and onto the "
                             "1,000–3,000 m belt where most villages, farms and roads are; "
                             "above 4,000 m (rock, snow, ice) almost none were mapped."),
    row(col(card(graph("freq-ratio")), flex="3 1 600px"),
        col(card(graph(fig_class_mix())), flex="2 1 420px")),
    row(col(card(graph(fig_importance()))), col(card(graph(fig_lodo())))),
    card(dcc.Markdown(
        f"**Model.** Random Forest (500 trees) on {N_BGS:,} BGS landslides (1988–2018) "
        f"and {N_NEG:,} random non-landslide cells in six districts, 13 predictors at 30 m.\n\n"
        "**Validation.** Spatial cross-validation: 5 km blocks, so test landslides "
        "never sit next to training landslides. The transfer test trains on five "
        f"districts and predicts the sixth: AUC {min(LODO.values()):.2f}–"
        f"{max(LODO.values()):.2f}, so the model carries over to districts it never saw.\n\n"
        "**Findings.** Aspect (north/east-facing) and elevation matter most, then slope, "
        "relief and distance to rivers. Removing the 2015 earthquake year changes AUC "
        f"only slightly ({SP_AUC:.3f} → {cv_value('spatial_no2015', 'mean'):.3f}).",
        style={"fontSize": "14px", "color": INK2})),
])

_OR = dict(zip(COEF.feature, COEF.odds_ratio_per_sd))

tab_when = html.Div([
    chart_card(fig_test_period(),
               "Each blue line is the weekly danger score for one district. Orange dots are "
               "weeks when a landslide was reported. Most dots sit on the high monsoon peaks: "
               "the score was high when landslides really happened."),
    row(col(chart_card("w-tradeoff",
                       "Early-warning trade-off: more warning weeks catch more landslide "
                       "weeks. The rain model and a simple 'warn all monsoon' rule are "
                       "compared on years the model never saw.")),
        col(chart_card("lift", "Does the forecast work? On years the model never saw, its "
                               "highest-scored weeks had far more incidents than its "
                               "lowest-scored weeks."))),
    row(col(chart_card(fig_district_trigger(),
                       "Blue and orange are well above grey in every district: the warning is "
                       "much better than guessing everywhere, even in a district the model "
                       "never learned from (orange).")),
        col(chart_card(fig_variants(),
                       "Warning in every monsoon week catches many landslide weeks "
                       f"({MET.loc['monsoon_only', 'recall']:.0%}) but raises far too many "
                       "alarms, so its skill is low. The rain model we use has more skill "
                       "with far fewer, better-timed warnings."))),
    row(col(chart_card(fig_odds(),
                       "A wet month before matters most: when it is clearly wetter than "
                       "usual, the odds of a landslide week are about "
                       f"{_OR['rain_prior_30d_mm']:.1f} times higher. Heavy rain this week "
                       f"adds about ×{_OR['rain_total_mm']:.1f}.")),
        col(card(dcc.Markdown(
            "**How the warning works.** Every week, for each of the six districts, the model "
            "looks at three numbers: rain this week, the heaviest 3 days of rain, and rain in "
            "the month before. From these it gives a danger score from 0 (calm) to 1 (very "
            "dangerous). It learned from 2011–2022 and was then checked on 2023–2026, years "
            "it had never seen.\n\n"
            "**What we found.** Looking at the rain warns better than just knowing it is "
            f"monsoon season (skill {MET.loc['rain_core', 'pr_auc']:.2f} vs "
            f"{MET.loc['monsoon_only', 'pr_auc']:.2f}). One rain rule works for all six "
            "districts. Landslide reports have grown in recent years, so the score is set to "
            "the 2025 reporting level to keep years comparable.\n\n"
            "*Skill = how well the model puts real landslide weeks at the top of its list "
            "(technical name: PR-AUC). 1 is perfect; pure guessing scores about "
            f"{MET.loc['rain_core', 'test_prevalence']:.2f}.*",
            style={"fontSize": "14px", "color": INK2})))),
])

tab_exposure = html.Div([
    row(
        col(card([
            html.Div("Show", style=label_style),
            dcc.Dropdown(id="expo-field", value="buildings", clearable=False,
                         options=[{"label": v, "value": k} for k, v in EXPO_FIELDS.items()]),
            graph("expo-graph"),
        ]), flex="3 1 600px"),
        col(card(graph("bipad-graph")), flex="2 1 440px"),
    ),
    card(graph("expo-districts")),
    chart_card("deadliest", "The ten deadliest reported landslides and the trigger level "
                            "the model gives that district-week. Hover for the BIPAD title "
                            "and the week's rain."),
    card(html.Div(id="expo-text")),
])

# (what, source, detail, used for) - plain words for a general audience
DATA_MAIN = [
    ("District boundaries", "geoBoundaries (ADM2)",
     f"6 districts · {DISTRICT.area.sum() / 1e6:,.0f} km²",
     "Outline of the study area; every map is cut to it"),
    ("Terrain (height and steepness)", "Copernicus DEM GLO-30 (via Google Earth Engine)",
     "30 m grid",
     "Height, slope, which way a slope faces, slope shape and local relief"),
    ("Land cover", "ESA WorldCover v200 (via Google Earth Engine)", "10 m, resampled to 30 m",
     "What covers the ground: forest, grassland, farmland, built-up, snow"),
    ("Geology (rock type)", "British Geological Survey (BGS) geology map", "about 100 m",
     "Type of rock under each place"),
    ("Rainfall history", "CHIRPS daily rainfall (via Google Earth Engine)",
     "about 5.5 km · 2011 – Sep 2026 (monsoon totals from 1988)",
     "Average monsoon rain map, and weekly rain per district to train the warning model"),
    ("Roads, rivers, buildings, schools, health facilities", "OpenStreetMap (Geofabrik extract)",
     "downloaded 19 Nov 2026",
     "Distance to roads and rivers, building density, and counting what is exposed"),
    ("Past landslides (mapped)", "BGS landslide inventory (from satellite images)",
     f"1988–2018 · {N_BGS:,} landslides in the 6 districts",
     "Teaches the model WHERE landslides happen"),
    ("Reported landslide incidents", "BIPAD, Government of Nepal disaster portal",
     f"2011–2026 · {len(_b):,} incidents",
     "Teaches the model WHEN landslides happen; deaths, missing and injured"),
]
DATA_LIVE = [
    ("Satellite rain (last days)", "NASA IMERG V07 (via Google Earth Engine)",
     "about 10 km · daily", "Rain of the last 7 days for the live warning"),
    ("Rain forecast (next 7 days)", "NOAA GFS weather model (via Google Earth Engine)",
     "about 25 km · newest daily run", "Rain expected in the next 7 days for the outlook"),
    ("Soil moisture", "NASA SMAP Level 4 (via Google Earth Engine)",
     "9 km · daily", "Shows how wet the ground is (for information; not a model input)"),
    ("New landslide reports", "BIPAD portal", "checked every day",
     "Newest reported landslides shown on the live view"),
]


def data_table(rows):
    head = ["Data", "Where it comes from", "Detail", "What we use it for"]
    th = {"textAlign": "left", "padding": "10px 14px", "fontSize": "13px", "fontWeight": 600,
          "color": INK, "background": TINT, "borderBottom": f"2px solid {GRID}"}
    td = {"padding": "10px 14px", "fontSize": "14px", "color": INK2, "verticalAlign": "top",
          "borderBottom": f"1px solid {GRID}"}
    widths = ["22%", "26%", "20%", "32%"]
    return html.Table([
        html.Thead(html.Tr([html.Th(h, style={**th, "width": w}) for h, w in zip(head, widths)])),
        html.Tbody([html.Tr([html.Td(r[0], style={**td, "color": INK, "fontWeight": 600}),
                             *[html.Td(v, style=td) for v in r[1:]]]) for r in rows]),
    ], style={"width": "100%", "borderCollapse": "collapse", "tableLayout": "fixed"})


_h = {"color": INK, "fontSize": "18px", "fontWeight": 600, "margin": "0 0 4px 0"}
_p = {"color": INK2, "fontSize": "14px", "margin": "0 0 14px 0"}
tab_data = html.Div([
    card([html.H3("Data used to build the models", style=_h),
          html.P("All sources are free and public. Maps are worked on a 30 m grid "
                 "(about 11.6 million cells).", style=_p),
          data_table(DATA_MAIN)]),
    card([html.H3("Data fetched every morning for the live update", style=_h),
          html.P("Downloaded automatically at 6:00 AM by live_update.py.", style=_p),
          data_table(DATA_LIVE)]),
])

tab_live = html.Div([
    dcc.Interval(id="live-refresh", interval=30 * 60 * 1000),   # re-check files every 30 min
    card(html.Div(id="live-info")),
    html.Div(id="live-kpis", style={"marginBottom": "16px"}),
    row(col(card([
            dcc.RadioItems(id="live-when", value="now", inline=True,
                           options=[{"label": " Last 7 days (satellite rain)", "value": "now"},
                                    {"label": " Next 7 days (GFS outlook)", "value": "outlook"}],
                           inputStyle={"marginLeft": "12px"},
                           style={"fontSize": "14px", "color": INK2, "marginBottom": "6px"}),
            graph("live-map", zoom=True)]), flex="3 1 640px"),
        col(card(graph("live-districts")), flex="2 1 420px")),
    row(col(card(graph("live-weeks"))), col(card(graph("live-soil")))),
    card(dcc.Markdown(
        "**How the live view works.** Every day at 6:00 AM the scheduled task "
        "*PahiroWatch live update* runs `live_update.py`. It fetches **IMERG** satellite rain "
        "and **SMAP** soil moisture from Google Earth Engine, the newest **GFS** weather "
        "forecast, and new incidents from **BIPAD**. It then scores two 7-day windows with the "
        "IMERG version of the trigger model (rain in the 7 days, wettest 3 days, rain in the "
        "30 days before; reporting fixed at 2025):\n\n"
        "- **Last 7 days (nowcast):** the 7 days ending on the newest day of satellite rain. "
        "IMERG arrives about 1–2 days late, so this is about 1–2 days old (before, it waited "
        "for a full Monday–Sunday week and could be up to 2 weeks old).\n"
        "- **Next 7 days (outlook):** rain for the coming 7 days from the GFS forecast run of "
        "that morning (00 UTC), plus satellite rain of the 30 days before. Days satellite rain "
        "has not reached yet are filled with that day's own GFS forecast. **Not validated with "
        "this model:** tested with the CHIRPS model, GFS inputs ranked weeks almost as well as "
        "observed rain (ROC-AUC 0.830 vs 0.833) but raised about twice as many alerts. Treat "
        "it as a heads-up, not a warning.\n\n"
        "The maps use the same susceptibility classes as the other tabs. Differences from the "
        "other tabs: they use CHIRPS rain (ends Sept 2026); IMERG is the live source and "
        "scored slightly lower on the test years (ROC-AUC 0.815 vs 0.834). The model works on "
        "7-day totals per district, so a few hours of very heavy rain are not seen on their own. "
        "Soil moisture is shown for information only: adding it did not improve the model "
        "(test PR-AUC 0.483 with vs 0.499 without).",
        style={"fontSize": "14px", "color": INK2})),
])

tab_style = {"padding": "9px 16px", "fontWeight": 600, "color": INK2,
             "border": "none", "background": "transparent", "borderRadius": "999px",
             "margin": "4px 3px"}
tab_sel = {**tab_style, "color": "white", "background": "#164e6e",
           "boxShadow": "0 2px 8px rgba(22,78,110,0.3)"}

TABS = ["overview", "live", "forecast", "where", "when", "exposure", "data"]
_args = sys.argv[1:]
START_TAB = _args[_args.index("--tab") + 1] if "--tab" in _args else "overview"
if START_TAB not in TABS:
    raise SystemExit(f"--tab must be one of: {', '.join(TABS)}")

app = Dash(__name__, title="PahiroWatch dashboard")
app.layout = html.Div([
    header,
    dcc.Tabs(value=START_TAB, children=[
        dcc.Tab(label="Overview", value="overview", children=tab_overview,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Live (daily update)", value="live", children=tab_live,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Weekly forecast", value="forecast", children=tab_forecast,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Where: susceptibility", value="where", children=tab_where,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="When: rainfall trigger", value="when", children=tab_when,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Exposure & validation", value="exposure", children=tab_exposure,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Data sources", value="data", children=tab_data,
                style=tab_style, selected_style=tab_sel),
    ], style={"marginBottom": "18px", "background": CARD, "borderRadius": "14px",
              "padding": "4px", "border": f"1px solid {GRID}", "boxShadow": SHADOW}),
], style={"fontFamily": FONT, "padding": "20px 24px",
          "maxWidth": "1500px", "margin": "0 auto", "minHeight": "100vh"})
# page background behind the centred column (whole window, not only the column)
app.index_string = app.index_string.replace(
    "<head>", "<head><style>body{margin:0;background:" + PAGE + ";}</style>", 1)


# ========================================================== callbacks =======
@app.callback(Output("observed-box", "style"), Output("scenario-box", "style"),
              Input("mode", "value"))
def toggle_mode(mode):
    show, hide = {"display": "block"}, {"display": "none"}
    return (show, hide) if mode == "observed" else (hide, show)


def big_line(value, label):
    return html.Div([html.Span(value, style={"fontSize": "22px", "fontWeight": 700,
                                             "color": INK, "marginRight": "8px"}),
                     html.Span(label, style={"color": INK2})], style={"marginBottom": "4px"})


@app.callback(Output("risk-map", "figure"), Output("week-kpis", "children"),
              Output("week-exposure", "children"), Output("year-series", "figure"),
              Output("week-districts", "figure"), Output("rain-space", "figure"),
              Input("district", "value"), Input("mode", "value"), Input("week", "value"),
              Input("s-total", "value"), Input("s-3d", "value"), Input("s-30", "value"),
              Input("maptype", "value"))
def update_forecast(district, mode, week, s_total, s_3d, s_30, maptype):
    week_ts = pd.Timestamp(week)
    shown = NAMES if district == ALL else [district]
    # one row per district: p, rain, incidents
    if mode == "observed":
        rows = PRED[PRED.week_start == week_ts].set_index("district")
        pts = BIPAD[(BIPAD.week_start == week_ts) & BIPAD.district.isin(shown)]
        what = f"Week of {week_ts:%d %b %Y}"
    else:
        rows = pd.DataFrame([{
            "district": n, "p_adjusted": scenario_p(s_total, s_3d, s_30, n),
            "rain_total_mm": s_total, "rain_max_3d_mm": s_3d,
            "rain_prior_30d_mm": s_30, "incidents": np.nan} for n in NAMES]
        ).set_index("district")
        pts = None
        what = "Rain scenario"
    p_code = np.full(len(NAMES) + 1, np.nan)
    for n in NAMES:
        p_code[CODE[n]] = rows.loc[n, "p_adjusted"]
    elev_code = p_code >= P_CUT
    p_grid = p_code[CODES]
    elev_grid = elev_code[CODES]

    sel = rows.loc[shown]
    n_elev = int((sel.p_adjusted >= P_CUT).sum())
    if district == ALL:
        title = (f"{what}: trigger ELEVATED in {n_elev} of {len(NAMES)} districts "
                 f"(p {sel.p_adjusted.min():.2f}–{sel.p_adjusted.max():.2f})")
    else:
        p = float(sel.p_adjusted.iloc[0])
        title = (f"{what}, {district}: {'ELEVATED' if n_elev else 'LOW'} trigger "
                 f"(p = {p:.2f})")

    if maptype == "class":
        mapped = np.select([SUS_CLASS == 5, SUS_CLASS == 4, SUS_CLASS == 3], [4, 3, 2], 1)
        risk_class = np.where(np.isnan(SUS_CLASS), np.nan,
                              np.where(elev_grid, mapped, 1)).astype("float32")
        fig = map_figure(risk_class, district, "class", RISK_LABELS, RISK_COLORS, title, pts)
    else:
        fig = map_figure(SUS * p_grid, district, "index", title=title, points=pts,
                         zmax=float(np.nanmax(SUS)) * 0.85)

    # --- KPI cards
    level_color = ORANGE if n_elev else BLUE
    level_sub = (f"Elevated if p ≥ {P_CUT:.2f}: {RATE_ELEV:.0%} of such district-weeks "
                 f"had an incident vs {RATE_LOW:.0%} otherwise")
    if district == ALL:
        top = sel.p_adjusted.idxmax()
        cards = [
            kpi(f"{sel.p_adjusted.max():.2f}", "Highest trigger probability",
                f"{top} · median district-week {PRED.p_adjusted.median():.2f}"),
            kpi(f"{n_elev} of {len(NAMES)}", "Districts with ELEVATED trigger", level_sub,
                style={"borderLeft": f"5px solid {level_color}", "color": level_color}),
            kpi(f"{sel.rain_total_mm.mean():.0f} mm", "Rain this week (district mean)",
                f"range {sel.rain_total_mm.min():.0f}–{sel.rain_total_mm.max():.0f} mm"),
            kpi(f"{int(sel.incidents.sum())}" if mode == "observed" else "–",
                "BIPAD incidents",
                "reported this week, all districts" if mode == "observed"
                else "not available for a scenario"),
        ]
    else:
        r = sel.iloc[0]
        d_pred = PRED[PRED.district == district]
        rank = int((d_pred.p_adjusted > r.p_adjusted).sum()) + 1
        cards = [
            kpi(f"{r.p_adjusted:.2f}", "Trigger probability",
                f"rank {rank} of {len(d_pred)} weeks in {district}"),
            kpi("ELEVATED" if n_elev else "LOW", "Trigger level", level_sub,
                style={"borderLeft": f"5px solid {level_color}", "color": level_color}),
            kpi(f"{r.rain_total_mm:.0f} mm", "Rain this week",
                f"wettest 3 days {r.rain_max_3d_mm:.0f} mm · previous 30 days "
                f"{r.rain_prior_30d_mm:.0f} mm"),
            kpi(f"{int(r.incidents)}" if mode == "observed" else "–", "BIPAD incidents",
                "reported this week" if mode == "observed" else "not available for a scenario"),
        ]
    kpis = row(*cards)

    # --- exposure in High + Very high risk (class 4-5 of elevated districts)
    elevated_names = [n for n in shown if rows.loc[n, "p_adjusted"] >= P_CUT]
    if elevated_names:
        hv = EXPO_SUS[(EXPO_SUS["class"] >= 4) & EXPO_SUS.district.isin(elevated_names)]
        expo = [html.Div("In High + Very high risk this week",
                         style={"fontWeight": 700, "color": INK, "marginBottom": "8px"}),
                *[big_line(f"{v:,.0f}", lbl) for v, lbl in [
                    (hv.area_km2.sum(), "km² of land"), (hv.buildings.sum(), "buildings"),
                    (hv.schools.sum(), "schools"),
                    (hv.health_facilities.sum(), "clinics / hospitals"),
                    (hv.road_km.sum(), "km of motorable road")]]]
        if district == ALL and len(elevated_names) < len(NAMES):
            expo.append(html.Div("Elevated: " + ", ".join(elevated_names),
                                 style={"fontSize": "12px", "color": MUTED}))
    else:
        expo = [html.Div("Low trigger week", style={"fontWeight": 700, "color": INK}),
                html.Div("No area is flagged High or Very high risk.", style={"color": INK2})]

    series = fig_year_series(week_ts if mode == "observed" else PRED.week_start.max(),
                             mode == "observed", district)
    observed = mode == "observed"
    return (fig, kpis, expo, series, fig_week_districts(rows, district, observed),
            fig_rain_space(rows, shown, observed))


@app.callback(Output("live-info", "children"), Output("live-kpis", "children"),
              Output("live-map", "figure"), Output("live-districts", "figure"),
              Output("live-weeks", "figure"), Output("live-soil", "figure"),
              Input("district", "value"), Input("live-when", "value"),
              Input("live-refresh", "n_intervals"))
def update_live(district, when, _n):
    lv = load_live()
    if lv is None:
        msg = dcc.Markdown("**No live data yet.** Run `run_live_update.bat` once (or wait for "
                           "the 6:00 AM task), then reload this page.")
        empty = base_layout(go.Figure(), title="No live data")
        return msg, None, empty, empty, empty, empty
    st = lv["status"]
    shown = NAMES if district == ALL else [district]
    sel = st.loc[shown]
    bipad_to = str(lv["bipad"].incident_on.max())[:10]
    a, b = lv["now_start"], lv["now_end"]
    outlook_txt = (f" Outlook: **{lv['out_start']:%d %b} – {lv['out_end']:%d %b %Y}** "
                   f"(GFS run of {pd.Timestamp(st.gfs_run.iloc[0]):%d %b}, 00 UTC)."
                   if lv["has_outlook"] else " Outlook: not available (GFS fetch failed).")
    info = dcc.Markdown(
        f"**Live update, last run {st.updated.iloc[0]}.** Last 7 days: "
        f"**{a:%d %b} – {b:%d %b %Y}** (newest satellite rain).{outlook_txt} "
        f"Soil moisture (SMAP) to {pd.Timestamp(st.smap_date.iloc[0]):%d %b %Y} · "
        f"newest BIPAD incident {bipad_to}.",
        style={"fontSize": "15px", "color": INK2})

    cut = st.trigger_cutoff.iloc[0]

    def level_tile(col_p, col_lvl, label):
        n = int((sel[col_lvl] == "Elevated").sum())
        color = ORANGE if n else BLUE
        if district == ALL:
            return kpi(f"{n} of {len(NAMES)}", f"Districts ELEVATED, {label}",
                       f"highest p = {sel[col_p].max():.3f} ({sel[col_p].idxmax()}); "
                       f"Elevated if ≥ {cut:.3f}",
                       style={"borderLeft": f"5px solid {color}", "color": color})
        return kpi("ELEVATED" if n else "LOW", f"Trigger level, {label}",
                   f"p = {sel[col_p].iloc[0]:.3f} (Elevated if ≥ {cut:.3f})",
                   style={"borderLeft": f"5px solid {color}", "color": color})

    tiles = [level_tile("p_live", "trigger_level", "last 7 days")]
    if lv["has_outlook"]:
        tiles.append(level_tile("p_outlook", "outlook_level", "next 7 days"))
    tiles.append(kpi(f"{sel.rain_total_mm.mean():.0f} mm", "Rain last 7 days (district mean)",
                     f"30 days before {sel.rain_prior_30d_mm.mean():.0f} mm"))
    if lv["has_outlook"]:
        tiles.append(kpi(f"{sel.outlook_rain_total_mm.mean():.0f} mm",
                         "Forecast rain next 7 days (GFS)",
                         f"wettest 3 days {sel.outlook_rain_max_3d_mm.mean():.0f} mm"))
    tiles += [kpi(f"{sel.sm_rootzone.mean():.2f}", "Soil moisture, root zone (m³/m³)",
                  f"SMAP, {pd.Timestamp(st.smap_date.iloc[0]):%d %b} · surface "
                  f"{sel.sm_surface.mean():.2f}"),
              kpi(f"{int(sel.incidents.sum())}", "BIPAD incidents, last 7 days",
                  "reported so far")]
    kpis = row(*tiles)

    where = "all 6 districts" if district == ALL else district
    if when == "outlook" and lv["has_outlook"]:
        grid, lvl = lv["grid_outlook"], sel.outlook_level
        span = f"next 7 days ({lv['out_start']:%d %b} – {lv['out_end']:%d %b}, GFS outlook)"
    else:
        grid, lvl = lv["grid_now"], sel.trigger_level
        span = f"last 7 days ({a:%d %b} – {b:%d %b})"
    n_elev = int((lvl == "Elevated").sum())
    title = (f"Live risk, {span}, {where}: "
             f"{'ELEVATED in ' + str(n_elev) if n_elev else 'LOW everywhere'}")
    if grid is not None:
        m = map_figure(grid, district, "class", RISK_LABELS, RISK_COLORS, title)
    else:
        m = base_layout(go.Figure(), title="Risk map not found (run run_live_update.bat)")
    return (info, kpis, m, fig_live_districts(lv, district), fig_live_weeks(lv, district),
            fig_live_soil(lv, district))


@app.callback(Output("sus-map", "figure"), Output("feature-compare", "figure"),
              Output("freq-ratio", "figure"), Output("terrain-fr", "figure"),
              Input("district", "value"))
def update_where(district):
    where = "all 6 districts" if district == ALL else district
    return (map_figure(SUS_CLASS, district, "class", SUS_LABELS, RAMP,
                       f"Landslide susceptibility, {where} (5 classes by share of area)"),
            fig_feature_compare(district), fig_freq_ratio(district), fig_terrain_fr(district))


@app.callback(*[Output(gid, "figure") for gid, _ in OVERVIEW], Input("district", "value"))
def update_overview(district):
    return (fig_season(district), fig_rain_matrix(district), fig_yearly(district),
            fig_impact(district), fig_buildup(district), fig_wet_ground(district))


@app.callback(Output("lift", "figure"), Output("w-tradeoff", "figure"),
              Input("district", "value"))
def update_when(district):
    return fig_lift(district), fig_tradeoff(district)


@app.callback(Output("expo-graph", "figure"), Output("bipad-graph", "figure"),
              Output("expo-text", "children"), Output("expo-districts", "figure"),
              Output("deadliest", "figure"),
              Input("expo-field", "value"), Input("district", "value"))
def update_exposure(field, district):
    top3 = EXPO_SUS[(EXPO_SUS["class"] >= 3) & (EXPO_SUS.district == district)]
    c = CHECK[CHECK["class"] > 0]
    if district != ALL:
        c = c[c.district == district]
    loc = c.drop_duplicates(["longitude", "latitude"])
    where = "the six districts" if district == ALL else district
    text = dcc.Markdown(
        f"**Exposure (OpenStreetMap), {where}.** The Moderate–Very high susceptibility "
        f"classes ({top3.area_km2.sum():,.0f} km²) hold about {top3.buildings.sum():,.0f} buildings, "
        f"{top3.schools.sum():,} schools, {top3.health_facilities.sum()} clinics/hospitals "
        f"and {top3.road_km.sum():,.0f} km of motorable road. Health posts are not in OSM.\n\n"
        f"**BIPAD check.** {len(c)} incidents at {len(loc)} distinct locations; "
        f"{(loc['class'] >= 4).mean():.0%} of the locations fall in High or Very high "
        f"susceptibility (20 % of the whole area), median percentile "
        f"{loc.percentile.median():.0%} (random = 50 %). Most BIPAD points are ward or "
        "municipality centroids, so this is weak support only.",
        style={"fontSize": "14px", "color": INK2})
    return (fig_exposure(field, district), fig_bipad_check(district), text,
            fig_expo_districts(field, district), fig_deadliest(district))


if __name__ == "__main__":
    print("PahiroWatch dashboard: open http://127.0.0.1:8050 (Ctrl+C to stop)")
    app.run(debug=False, host="127.0.0.1", port=8050)
