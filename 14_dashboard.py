"""Step 14: interactive dashboard for presenting results and predictions.

Runs locally (nothing is uploaded) and works offline:
    .venv\\Scripts\\python -X utf8 14_dashboard.py
then open http://127.0.0.1:8050 in a browser. Stop with Ctrl+C.
Optional: --tab forecast|where|when|exposure|data  to open on another tab
(default: overview).

Reads only existing outputs of steps 9-12 (no files are written).
A district selector at the top switches every tab between all six
districts and one district.
Tabs:
  0 Overview         six key charts with one-line captions (season, rain vs
                     incident rate, test-year lift, frequency ratio,
                     incidents per year, people affected per year)
  1 Weekly forecast  pick an observed week, or set a rain scenario with
                     sliders; shows trigger probability, risk map, exposure,
                     per-district trigger bars, this week vs all past weeks
  2 Where            susceptibility map, landslide vs random-cell predictor
                     distributions, land cover / geology frequency ratio,
                     class mix per district, feature importance, spatial CV,
                     leave-one-district-out test
  3 When             trigger model on unseen test years, lift by score
                     quintile, incident rate by rain band, seasonality,
                     incidents per year, model comparison
  4 Exposure & check exposure per class (count and per km²), High/Very
                     high exposure per district, BIPAD vs susceptibility
  5 Data & limits    data sources and limitations

Maps: the 30 m grid is averaged to 120 m (4 x 4 blocks); the all-district
view shows every 2nd of those cells (240 m) so the browser stays fast. Class
cut-offs are the same as in step 12. Each cell uses the trigger probability
of its own district. The scenario mode refits the step 10 model
(rain_core + district + year, unweighted, year fixed at 2025) at start-up,
so its probability equals p_adjusted.
"""
import importlib
import sys
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, dash_table, dcc, html

import config

trig = importlib.import_module("10_train_trigger")   # same model code as step 10

P = config.PROCESSED
DEFAULT_WEEK = "2026-07-13"
DISPLAY_FACTOR = 4                       # 30 m -> 120 m for display
ALL_STEP = 2                             # all-district view: 240 m
SUS_AREA_CUTS = (0.40, 0.70, 0.80, 0.90)  # as in 12_classes_exposure.py
TRIGGER_QUANTILE = 0.67
ALL = "All"
NAMES = list(config.DISTRICTS)
CODE = {n: i + 1 for i, n in enumerate(NAMES)}

# colours (same as 13_figures.py)
RAMP = ["#fee5d9", "#fcae91", "#ef3b2c", "#b21218", "#67000d"]
RISK_COLORS = [RAMP[0], RAMP[2], RAMP[3], RAMP[4]]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
# categorical palette slots 1-6, fixed per district (colour follows the entity)
DIST_COLOR = dict(zip(config.DISTRICTS, ["#2a78d6", "#eb6834", "#1baf7a",
                                         "#eda100", "#e87ba4", "#008300"]))
RAMP_SCALE = [[k / 4, c] for k, c in enumerate(RAMP)]   # continuous version of RAMP
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
PAGE, CARD = "#f9f9f7", "#ffffff"
SUS_LABELS = ["Very low", "Low", "Moderate", "High", "Very high"]
RISK_LABELS = ["Low", "Moderate", "High", "Very high"]
FONT = "Segoe UI, Arial, sans-serif"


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
CUTS = np.quantile(SUS30[~np.isnan(SUS30)], SUS_AREA_CUTS)
SUS = block_mean(SUS30, DISPLAY_FACTOR).astype("float32")
_codes30 = config.district_codes(SUS30.shape, T)
del SUS30
_c = DISPLAY_FACTOR // 2                 # centre cell of each 4 x 4 block
CODES = _codes30[_c::DISPLAY_FACTOR, _c::DISPLAY_FACTOR][:SUS.shape[0], :SUS.shape[1]]
del _codes30
SUS[CODES == 0] = np.nan
SUS_CLASS = np.where(np.isnan(SUS), np.nan, np.digitize(SUS, CUTS) + 1)
cell = T.a * DISPLAY_FACTOR
XS = T.c + cell * (np.arange(SUS.shape[1]) + 0.5)
YS = T.f - cell * (np.arange(SUS.shape[0]) + 0.5)

DISTRICT = gpd.read_file(config.BOUNDARY_FILE).to_crs(config.TARGET_CRS)


def outline(geoms):
    bx, by = [], []
    for geom in geoms:
        for poly in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
            x, y = poly.exterior.xy
            bx += list(x) + [None]
            by += list(y) + [None]
    return bx, by


OUTLINES = {ALL: outline(DISTRICT.geometry)}
OUTLINES.update({n: outline(DISTRICT[DISTRICT.district == n].geometry) for n in NAMES})
LABEL_PTS = {n: p for n, p in zip(DISTRICT.district,
                                  DISTRICT.geometry.representative_point())}


def view(district):
    """Row/column slices (and a mask) of the 120 m display grid for a view."""
    if district == ALL:
        rs = cs = slice(None, None, ALL_STEP)
        return rs, cs, None
    rows, cols = np.nonzero(CODES == CODE[district])
    rs, cs = slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)
    return rs, cs, CODES[rs, cs] == CODE[district]


WEEKLY = trig.load_weekly()              # adds the district 0/1 columns
PRED = pd.read_csv(P / "trigger_weekly_predictions.csv", parse_dates=["week_start"])
PRED = PRED.merge(WEEKLY[["district", "week_start", "rain_max_3d_mm", "rain_prior_30d_mm"]],
                  on=["district", "week_start"], how="left")
P_CUT = float(PRED.p_adjusted.quantile(TRIGGER_QUANTILE))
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

# BIPAD incidents with UTM coordinates and Monday week start (Nepal date)
_b = pd.read_csv(config.BIPAD_FILE)
_g = gpd.GeoDataFrame(_b, geometry=gpd.points_from_xy(_b.longitude, _b.latitude),
                      crs="EPSG:4326").to_crs(config.TARGET_CRS)
_local = pd.to_datetime(_b.incident_on.str[:10])
BIPAD = pd.DataFrame({
    "x": _g.geometry.x, "y": _g.geometry.y, "date": _local.dt.date,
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
CAP20 = cv_value("spatial_groupkfold", "capture_top20pct")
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
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def discrete_scale(colors):
    n, scale = len(colors), []
    for k, c in enumerate(colors):
        scale += [[k / n, c], [(k + 1) / n, c]]
    return scale


def map_figure(grid, district, kind, labels=None, colors=None, title=None,
               points=None, zmax=None):
    """grid: an array on the 120 m display grid; cropped to the view here."""
    rs, cs, mask = view(district)
    z = grid[rs, cs]
    if mask is not None:
        z = np.where(mask, z, np.nan)
    xs, ys = XS[cs], YS[rs]
    fig = go.Figure()
    if kind == "class":
        n = len(colors)
        fig.add_trace(go.Heatmap(
            z=z, x=xs, y=ys, colorscale=discrete_scale(colors), zmin=0.5,
            zmax=n + 0.5, hoverongaps=False,
            hovertemplate="class %{z:.0f}<extra></extra>",
            colorbar=dict(tickvals=list(range(1, n + 1)), ticktext=labels,
                          thickness=14, len=0.6, outlinewidth=0)))
    else:
        fig.add_trace(go.Heatmap(
            z=np.round(z, 3), x=xs, y=ys, colorscale="Reds", zmin=0,
            zmax=zmax or float(np.nanmax(z)), hoverongaps=False,
            hovertemplate="index %{z:.3f}<extra></extra>",
            colorbar=dict(thickness=14, len=0.6, outlinewidth=0,
                          title=dict(text="index", side="right"))))
    bx, by = OUTLINES[district]
    fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color=INK, width=1.2),
                             hoverinfo="skip", showlegend=False))
    if district == ALL:
        for name, pt in LABEL_PTS.items():
            fig.add_annotation(x=pt.x, y=pt.y, text=f"<b>{name}</b>", showarrow=False,
                               font=dict(size=12, color=INK, family=FONT),
                               bgcolor="rgba(255,255,255,0.85)", borderpad=2,
                               yshift=-14)
    if points is not None and len(points):
        fig.add_trace(go.Scatter(
            x=points.x, y=points.y, mode="markers", name="BIPAD incident this week",
            marker=dict(size=12, color=BLUE, symbol="diamond",
                        line=dict(color="white", width=2)),
            text=points.date.astype(str) + " · " + points.district + "<br>"
            + points.title.str[:60] + "<br>deaths: " + points.deaths.astype(str),
            hovertemplate="%{text}<extra></extra>"))
    base_layout(fig, height=720, title=title)
    fig.update_xaxes(visible=False, showgrid=False)
    fig.update_yaxes(visible=False, showgrid=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(legend=dict(y=0.0, yanchor="bottom", x=0.0))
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
    fig.add_hline(y=P_CUT, line=dict(color=INK2, dash="dash", width=1), row=2, col=1,
                  annotation_text=f"Elevated ≥ {P_CUT:.2f}", annotation_position="top left",
                  annotation_font=dict(size=11, color=INK2))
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
    fig.add_hline(y=0.5, line=dict(color=MUTED, dash="dot", width=1.5))
    base_layout(fig, height=520,
                title="Transfer test: trained on 5 districts, tested on the 6th "
                      f"<span style='font-size:13px;color:{INK2}'>· dotted = random "
                      "(0.5)</span>")
    fig.update_yaxes(range=[0, 1.05], title="AUC on unseen district")
    return fig


def fig_test_period():
    """Small multiples: one panel per district, same axes."""
    te = PRED[PRED.split == "test"]
    thr = float(MET.loc["rain_core", "threshold"])
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, shared_yaxes=True,
                        vertical_spacing=0.09, horizontal_spacing=0.04,
                        subplot_titles=[f"{n} (PR-AUC {MET.loc[f'rain_core | {n}', 'pr_auc']:.2f})"
                                        for n in NAMES])
    for k, n in enumerate(NAMES):
        r, c = k // 2 + 1, k % 2 + 1
        d = te[te.district == n]
        inc = d[d.any_incident == 1]
        fig.add_trace(go.Scatter(x=d.week_start, y=d.score_eval, line=dict(color=BLUE, width=1.5),
                                 name="Model score (trained 2011–2022)", showlegend=k == 0,
                                 hovertemplate="%{x|%d %b %Y}: %{y:.2f}<extra></extra>"), r, c)
        fig.add_trace(go.Scatter(x=inc.week_start, y=inc.score_eval, mode="markers",
                                 name="Week with BIPAD incident", showlegend=k == 0,
                                 marker=dict(size=7, color=ORANGE,
                                             line=dict(color="white", width=1)),
                                 hovertemplate="%{x|%d %b %Y}: incident(s)<extra></extra>"), r, c)
        fig.add_hline(y=thr, line=dict(color=INK2, dash="dash", width=1), row=r, col=c)
    base_layout(fig, height=720,
                title=f"Trigger model on unseen test years 2023–2026 "
                      f"<span style='font-size:13px;color:{INK2}'>· blue = model score "
                      f"(trained 2011–2022) · orange = week with BIPAD incident · "
                      f"dashed = alert threshold {thr:.2f}</span>")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(range=[0, 1])
    fig.update_annotations(font=dict(size=13, color=INK))
    return fig


def fig_variants():
    order = ["monsoon_only", "rain_core_no_district", "rain_core", "rain_core_year",
             "rain_all", "rain_all_year"]
    names = ["Monsoon months only", "rain_core, no district", "rain_core (main)",
             "rain_core + year", "All 9 rain features", "All 9 + year"]
    d = MET.loc[order]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=d.pr_auc, name="PR-AUC", marker_color=BLUE,
                         text=d.pr_auc.round(2), textposition="outside"))
    fig.add_trace(go.Bar(x=names, y=d.recall, name="Recall", marker_color=ORANGE,
                         text=d.recall.round(2), textposition="outside"))
    prev = float(d.test_prevalence.iloc[0])
    fig.add_trace(go.Scatter(x=[names[0], names[-1]], y=[prev, prev], mode="lines",
                             name=f"Random guess PR-AUC ({prev:.2f})",
                             line=dict(color=INK2, dash="dot", width=1.5), hoverinfo="skip"))
    base_layout(fig, height=480, title="Model comparison on test years (all districts)")
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(range=[0, 1.05])
    return fig


def fig_district_trigger():
    pooled = [MET.loc[f"rain_core | {n}", "pr_auc"] for n in NAMES]
    left = [MET.loc[f"leave_out | {n}", "pr_auc"] for n in NAMES]
    prev = [MET.loc[f"rain_core | {n}", "incident_weeks"]
            / MET.loc[f"rain_core | {n}", "test_weeks"] for n in NAMES]
    fig = go.Figure()
    for vals, name, colr in [(pooled, "Pooled model (all 6 districts)", BLUE),
                             (left, "Trained without this district", ORANGE),
                             (prev, "Random guess", MUTED)]:
        fig.add_trace(go.Bar(x=NAMES, y=vals, name=name, marker_color=colr,
                             hovertemplate="%{x}: PR-AUC %{y:.2f}<extra></extra>"))
    base_layout(fig, height=480, title="Trigger PR-AUC per district, test 2023–2026")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(range=[0, 1])
    return fig


def fig_odds():
    names = {"rain_total_mm": "Weekly rain total", "rain_max_3d_mm": "Wettest 3 days",
             "rain_prior_30d_mm": "Rain in previous 30 days"}
    d = COEF[COEF.feature.isin(names)].assign(name=lambda x: x.feature.map(names))
    fig = go.Figure(go.Bar(x=d.odds_ratio_per_sd, y=d.name, orientation="h", marker_color=BLUE,
                           text=["×%.1f" % v for v in d.odds_ratio_per_sd], textposition="outside",
                           hovertemplate="%{y}: odds ×%{x:.2f} per SD<extra></extra>"))
    fig.add_vline(x=1, line=dict(color=INK2, width=1))
    base_layout(fig, height=360, title="Change in odds of an incident week per SD more rain")
    fig.update_xaxes(range=[0, max(3.2, d.odds_ratio_per_sd.max() * 1.25)],
                     title="odds ratio (1 = no effect)")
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
    fig.add_vline(x=P_CUT, line=dict(color=INK2, dash="dash", width=1.5),
                  annotation_text=f"Elevated ≥ {P_CUT:.2f}", annotation_position="top",
                  annotation_font=dict(size=12, color=INK2))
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
        fig.add_vline(x=1, line=dict(color=INK2, width=1.5, dash="dot"), row=1, col=k + 1)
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
    fig.add_hline(y=prev, line=dict(color=INK2, dash="dot", width=1.5),
                  annotation_text=f"all test weeks {prev:.0%}", annotation_position="top left",
                  annotation_font=dict(size=12, color=INK2))
    where = "all 6 districts" if district == ALL else district
    base_layout(fig, height=480,
                title=f"Unseen years 2023–26: weeks with an incident, by model score"
                      f"<br><span style='font-size:13px;color:{INK2}'>{where} · model "
                      "trained on 2011–2022 only</span>")
    fig.update_xaxes(title="test weeks ranked by model score (5 equal groups)")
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
        z=z.values, x=RAIN_LBL, y=PRIOR_LBL, colorscale=RAMP_SCALE, zmin=0, zmax=0.8,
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
                             ("injured", "Injured", RAMP[1])]:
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


# ============================================================ layout ========
def card(children, style=None):
    s = {"background": CARD, "borderRadius": "10px", "padding": "16px",
         "boxShadow": "0 1px 3px rgba(0,0,0,0.08)", "marginBottom": "16px"}
    s.update(style or {})
    return html.Div(children, style=s)


def kpi(value, label, sub=None, style=None):
    s = {"background": CARD, "borderRadius": "10px", "padding": "14px 16px",
         "boxShadow": "0 1px 3px rgba(0,0,0,0.08)", "flex": "1 1 150px"}
    s.update(style or {})
    return html.Div([
        html.Div(value, style={"fontSize": "30px", "fontWeight": 700,
                               "color": (style or {}).get("color", INK)}),
        html.Div(label, style={"fontSize": "14px", "color": INK2}),
        html.Div(sub or "", style={"fontSize": "12px", "color": MUTED, "marginTop": "2px"}),
    ], style={k: v for k, v in s.items() if k != "color"})


def row(*children, gap="16px"):
    return html.Div(list(children), style={"display": "flex", "gap": gap,
                                           "flexWrap": "wrap", "alignItems": "stretch"})


def col(children, flex="1 1 420px"):
    return html.Div(children, style={"flex": flex, "minWidth": "0"})


def graph(fig_or_id, **kw):
    cfg = {"displaylogo": False, "toImageButtonOptions": {"scale": 2}}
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
    row(
        html.Div([
            html.Div("PahiroWatch", style={"fontSize": "28px", "fontWeight": 700, "color": INK}),
            html.Div(f"Landslide risk forecasting for {config.STUDY_AREA_NAME}, Nepal — "
                     "where (30 m susceptibility) × when (weekly rainfall trigger)",
                     style={"fontSize": "15px", "color": INK2}),
        ], style={"flex": "3 1 500px"}),
        html.Div([
            html.Div("District", style=label_style),
            dcc.Dropdown(id="district", options=DISTRICT_OPTIONS, value=ALL,
                         clearable=False, searchable=False),
        ], style={"flex": "1 1 220px", "alignSelf": "center"}),
    ),
    html.Div(style={"height": "14px"}),
    row(
        kpi(f"{SP_AUC:.3f}", "Susceptibility AUC", f"spatial cross-validation (± {SP_SD:.3f})"),
        kpi(f"{LODO_AUC:.2f}", "AUC on an unseen district",
            f"trained on 5, tested on the 6th (± {LODO_SD:.2f})"),
        kpi(f"{MET.loc['rain_core', 'pr_auc']:.2f}", "Trigger PR-AUC, test 2023–26",
            f"season-only {MET.loc['monsoon_only', 'pr_auc']:.2f} · "
            f"random {MET.loc['rain_core', 'test_prevalence']:.2f}"),
        kpi(f"{TOP3_ALL.buildings.sum():,.0f}", "buildings in top 30 % susceptible area",
            f"{TOP3_ALL.schools.sum():,} schools · "
            f"{TOP3_ALL.health_facilities.sum()} clinics/hospitals"),
    ),
], style={"marginBottom": "8px"})

def chart_card(graph_id, caption):
    """A chart plus a one-line plain-language note on what it shows."""
    return card([graph(graph_id),
                 html.Div(caption, style={"fontSize": "14px", "color": INK2,
                                          "borderTop": f"1px solid {GRID}",
                                          "paddingTop": "10px", "marginTop": "4px"})])


OVERVIEW = [
    ("ov-season", "When: almost all landslides come with the monsoon. Rain peaks in "
                  "July, and so do reported incidents."),
    ("ov-rain", "Why rain matters: the wetter the week and the month before it, the more "
                "often a landslide is reported. Read left to right and bottom to top."),
    ("ov-lift", "Does the forecast work? On years the model never saw, its highest-scored "
                "weeks had far more incidents than its lowest-scored weeks."),
    ("ov-freq", "Where: landslides are over-represented on grassland (often terraced "
                "slopes) and on some rock types; snow, ice and cropland have fewer."),
    ("ov-yearly", "Reporting: BIPAD records many more incidents in recent years. The "
                  "forecast fixes reporting at the 2025 level so years are comparable."),
    ("ov-impact", "Impact: deaths, missing and injured people reported with these "
                  "incidents, per year."),
]

tab_overview = html.Div([
    card(dcc.Markdown(
        "**Overview: six key charts.** Every chart follows the **District** selector at "
        "the top right. Hover over bars or cells for exact numbers. The other tabs have "
        "the maps and more detail; scroll down in each tab to see all charts.",
        style={"fontSize": "15px", "color": INK2})),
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
                dcc.Dropdown(id="week", options=WEEK_OPTIONS, value=DEFAULT_WEEK,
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
        col(card(dcc.Loading(graph("risk-map"), type="circle", color=BLUE)),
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
        col(card(dcc.Loading(graph("sus-map"), type="circle", color=BLUE)),
            flex="3 1 560px"),
        col([card(graph(fig_capture())),
             card(dash_table.DataTable(
                 data=[{"Validation": "Spatial CV (5 km blocks)",
                        "AUC": f"{SP_AUC:.3f} ± {SP_SD:.3f}"},
                       {"Validation": "Leave one district out",
                        "AUC": f"{LODO_AUC:.3f} ± {LODO_SD:.3f}"},
                       {"Validation": "Random CV (comparison only)",
                        "AUC": f"{cv_value('random_kfold', 'mean'):.3f}"},
                       {"Validation": "Spatial, without 2015 landslides",
                        "AUC": f"{cv_value('spatial_no2015', 'mean'):.3f}"}],
                 style_cell={"fontFamily": FONT, "fontSize": 13, "padding": "6px",
                             "textAlign": "left", "border": f"1px solid {GRID}"},
                 style_header={"fontWeight": 700, "background": "#f0efec"}))],
            flex="1 1 340px"),
    ),
    card(graph("feature-compare")),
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

tab_when = html.Div([
    card(graph(fig_test_period())),
    row(col(card(graph("lift"))), col(card(graph("rain-matrix")))),
    row(col(card(graph("season"))), col(card(graph("yearly")))),
    row(col(card(graph(fig_district_trigger()))), col(card(graph(fig_variants())))),
    row(col(card(graph(fig_odds()))),
        col(card(dcc.Markdown(
            "**Model.** One weekly logistic regression for all six districts: did BIPAD "
            "record ≥ 1 landslide in the district this week? Predictors (rain_core): the "
            "district's rain this week, wettest 3 days, rain in the previous 30 days "
            "(CHIRPS), plus a district term. Trained 2011–2022, tested 2023–2026.\n\n"
            "**Findings.** Rain ranks weeks better than knowing the season alone "
            f"(PR-AUC {MET.loc['rain_core', 'pr_auc']:.2f} vs "
            f"{MET.loc['monsoon_only', 'pr_auc']:.2f}). The district term adds almost "
            f"nothing ({MET.loc['rain_core_no_district', 'pr_auc']:.2f} without it), and "
            "a model trained without a district scores about the same there: one rainfall "
            "rule works across the area. BIPAD reports far more incidents in recent years, "
            "so the forecast probability fixes reporting at the 2025 level.",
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
    card(html.Div(id="expo-text")),
])

tab_data = card(dcc.Markdown(f"""
### Data
| Data | Source | Use |
|---|---|---|
| District boundaries | geoBoundaries ADM2 | 6 districts, {DISTRICT.to_crs(config.TARGET_CRS).area.sum() / 1e6:,.0f} km² |
| Terrain 30 m | Copernicus DEM GLO-30 | elevation, slope, aspect, curvature, relief |
| Land cover | ESA WorldCover v200 | predictor |
| Geology | BGS geology map | predictor |
| Rainfall | CHIRPS daily | monsoon mean; weekly trigger series per district |
| Roads, rivers, buildings, facilities | OpenStreetMap (Geofabrik, 19 Nov 2026) | distances, exposure |
| Landslides 1988–2018 | BGS inventory ({N_BGS:,} in the 6 districts) | susceptibility labels |
| Incidents 2011–2026 | BIPAD portal ({len(_b):,}) | trigger labels |

### Limitations
- Susceptibility and risk are **relative indices**, not probabilities (1 landslide : 3 random cells).
- Aspect and elevation dominate; partly physical (monsoon-facing slopes), possibly partly how BGS mapped landslides from imagery.
- BIPAD locations are mostly ward or municipality centroids ({CHECK.drop_duplicates(['longitude', 'latitude']).shape[0]} distinct points) and reporting grows over time.
- The main trigger model was chosen after seeing test results (Sindhupalchok-only run).
- CHIRPS underestimates mountain rain; the trigger is district-wide (same probability for all cells of a district).
- OSM is clipped to the study area (distances slightly too large near the outer edge); no health posts.
- Only weeks with observed rain (to Sept 2026) can be mapped; real forecasts need a rainfall forecast.
- Maps in this dashboard are shown at 120 m (one district) or 240 m (all); the GeoTIFFs are 30 m.
""", style={"fontSize": "14px", "color": INK2}))

tab_style = {"padding": "10px 16px", "fontWeight": 600, "color": INK2,
             "border": "none", "background": "transparent"}
tab_sel = {**tab_style, "color": INK, "borderBottom": f"3px solid {BLUE}"}

TABS = ["overview", "forecast", "where", "when", "exposure", "data"]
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
        dcc.Tab(label="Weekly forecast", value="forecast", children=tab_forecast,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Where: susceptibility", value="where", children=tab_where,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="When: rainfall trigger", value="when", children=tab_when,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Exposure & validation", value="exposure", children=tab_exposure,
                style=tab_style, selected_style=tab_sel),
        dcc.Tab(label="Data & limitations", value="data", children=tab_data,
                style=tab_style, selected_style=tab_sel),
    ], style={"marginBottom": "16px", "borderBottom": f"1px solid {GRID}"}),
], style={"fontFamily": FONT, "background": PAGE, "padding": "20px 24px",
          "maxWidth": "1500px", "margin": "0 auto", "minHeight": "100vh"})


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


@app.callback(Output("sus-map", "figure"), Output("feature-compare", "figure"),
              Output("freq-ratio", "figure"), Input("district", "value"))
def update_where(district):
    where = "all 6 districts" if district == ALL else district
    return (map_figure(SUS_CLASS, district, "class", SUS_LABELS, RAMP,
                       f"Landslide susceptibility, {where} (5 classes by share of area)"),
            fig_feature_compare(district), fig_freq_ratio(district))


@app.callback(*[Output(gid, "figure") for gid, _ in OVERVIEW], Input("district", "value"))
def update_overview(district):
    return (fig_season(district), fig_rain_matrix(district), fig_lift(district),
            fig_freq_ratio(district), fig_yearly(district), fig_impact(district))


@app.callback(Output("lift", "figure"), Output("rain-matrix", "figure"),
              Output("season", "figure"), Output("yearly", "figure"),
              Input("district", "value"))
def update_when(district):
    return (fig_lift(district), fig_rain_matrix(district), fig_season(district),
            fig_yearly(district))


@app.callback(Output("expo-graph", "figure"), Output("bipad-graph", "figure"),
              Output("expo-text", "children"), Output("expo-districts", "figure"),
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
            fig_expo_districts(field, district))


if __name__ == "__main__":
    print("PahiroWatch dashboard: open http://127.0.0.1:8050 (Ctrl+C to stop)")
    app.run(debug=False, host="127.0.0.1", port=8050)
