"""Step 13: report figures (PNG, 300 dpi) in D:\\PahiroWatch\\figures\\.

  fig1_susceptibility_classes.png   5-class susceptibility map
  fig2_risk_class_<week>.png        weekly risk classes (default 2026-07-13)
  fig3_feature_importance.png       permutation importance, spatial CV
  fig4_trigger_test_period.png      trigger score 2023-2026 vs incident weeks
  fig5_bipad_check.png              BIPAD incidents per susceptibility class

Run after steps 9-12. Usage: python 13_figures.py [DATE]
Colour: one red hue, light -> dark, for ordered classes (validated: monotone
lightness, single hue). The lightest step is deliberately very light (below
2:1 contrast on white): on a map it is an area fill inside a black district
outline, and a darker first step made the whole district read as "red".
"""
import sys

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import config

matplotlib.use("Agg")
FIG = config.ROOT / "figures"
FIG.mkdir(exist_ok=True)
P = config.PROCESSED
DEFAULT_WEEK = "2026-07-13"

RAMP = ["#fee5d9", "#fcae91", "#ef3b2c", "#b21218", "#67000d"]  # classes 1-5
RISK_COLORS = [RAMP[0], RAMP[2], RAMP[3], RAMP[4]]              # risk 1-4
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def week_start(date_text):
    day = pd.Timestamp(date_text).normalize()
    return (day - pd.Timedelta(days=day.weekday())).date()


PLOT_STEP = 2      # draw maps at 60 m (nearest) to keep memory low


def class_map(path, colors, labels, title, subtitle, out):
    with rasterio.open(path) as src:
        full = src.read(1)
        b = src.bounds
    # areas from the full 30 m raster, drawing from a 60 m subsample
    area = [np.sum(full == k + 1) * 0.0009 for k in range(len(colors))]
    data = full[::PLOT_STEP, ::PLOT_STEP].astype("float32")
    del full
    data[data == 0] = np.nan
    n = len(colors)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(0.5, n + 1), n)
    district = gpd.read_file(config.BOUNDARY_FILE).to_crs(config.TARGET_CRS)
    rivers = gpd.read_file(config.OSM_FILE, layer="rivers").to_crs(config.TARGET_CRS)
    rivers = rivers[rivers.waterway == "river"]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(data, cmap=cmap, norm=norm, interpolation="nearest",
              extent=(b.left, b.right, b.bottom, b.top))
    rivers.plot(ax=ax, color=BLUE, linewidth=0.4, alpha=0.8)
    district.boundary.plot(ax=ax, color=INK, linewidth=0.7)
    for name, pt in zip(district.district,
                        district.geometry.representative_point()):
        ax.text(pt.x, pt.y, name, ha="center", va="center", fontsize=8,
                fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                          alpha=0.75))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(""), ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(facecolor=c, edgecolor="white",
                     label=f"{lab}  ({a:,.0f} km²)")
               for c, lab, a in zip(colors, labels, area)]
    handles.append(plt.Line2D([], [], color=BLUE, lw=1, label="Rivers (OSM)"))
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8)
    # scale bar 20 km and north arrow in the bottom-right corner
    x1, y0 = b.right - 3000, b.bottom + 6000
    ax.plot([x1 - 20000, x1], [y0, y0], color=INK, lw=2)
    ax.text(x1 - 10000, y0 + 1500, "20 km", ha="center", fontsize=8)
    ax.annotate("N", xy=(x1 - 10000, y0 + 13000),
                xytext=(x1 - 10000, y0 + 5500), ha="center", fontsize=10,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.set_title(title, pad=18)
    ax.text(0, 1.0, subtitle, transform=ax.transAxes, fontsize=8, color=INK2,
            va="bottom")
    fig.savefig(out)
    plt.close(fig)


def fig_importance(out):
    imp = pd.read_csv(P / "susceptibility_importance.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(imp.feature, imp.auc_drop_mean, color=BLUE, height=0.6,
            xerr=imp.auc_drop_std, error_kw=dict(ecolor=MUTED, lw=1, capsize=0))
    ax.set_xlabel("AUC drop when feature is shuffled (held-out spatial folds)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.set_title("Susceptibility model: feature importance")
    fig.savefig(out)
    plt.close(fig)


def fig_trigger(out):
    """Small multiples: one panel per district, same axes."""
    pr = pd.read_csv(P / "trigger_weekly_predictions.csv",
                     parse_dates=["week_start"])
    te = pr[pr.split == "test"]
    m = pd.read_csv(P / "trigger_metrics.csv").set_index("variant")
    thr = m.loc["rain_core", "threshold"]
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, config.DISTRICTS):
        d = te[te.district == name]
        inc = d[d.any_incident == 1]
        ax.plot(d.week_start, d.score_eval, color=BLUE, lw=1.1)
        ax.scatter(inc.week_start, inc.score_eval, s=16, color=ORANGE,
                   zorder=3, edgecolor="white", linewidth=0.7)
        ax.axhline(thr, color=INK2, lw=0.8, ls="--")
        pr_auc = m.loc[f"rain_core | {name}", "pr_auc"]
        ax.set_title(f"{name}  (PR-AUC {pr_auc:.2f}, "
                     f"{len(inc)} incident weeks)", fontsize=9)
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Trigger score")
    axes[0, 0].xaxis.set_major_locator(matplotlib.dates.YearLocator())
    axes[0, 0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    handles = [plt.Line2D([], [], color=BLUE, lw=1.5,
                          label="Model score (trained 2011-2022)"),
               plt.Line2D([], [], marker="o", ls="", color=ORANGE,
                          markeredgecolor="white",
                          label="Week with BIPAD incident"),
               plt.Line2D([], [], color=INK2, lw=1, ls="--",
                          label=f"Alert threshold {thr:.2f}")]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.01, 0.955))
    fig.suptitle("Rainfall trigger model on unseen test years 2023-2026, "
                 "per district", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def fig_bipad(out):
    chk = pd.read_csv(P / "bipad_susceptibility_check.csv")
    chk = chk[chk["class"] > 0]
    loc = chk.drop_duplicates(["longitude", "latitude"])
    legend = pd.read_csv(P / "class_legend.csv")
    labels = legend[legend.raster == "susceptibility_class"].label.tolist()
    area = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    inc = chk["class"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
    lo = loc["class"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
    x = np.arange(5)
    w = 0.26
    fig, ax = plt.subplots(figsize=(7, 3.6))
    series = [(area, "Share of study area", MUTED),
              (inc.values, f"Share of BIPAD incidents (n={len(chk)})", BLUE),
              (lo.values, f"Share of distinct locations (n={len(loc)})", ORANGE)]
    for i, (vals, lab, c) in enumerate(series):
        ax.bar(x + (i - 1) * w, vals, width=w - 0.03, color=c, label=lab)
    for xi, v in zip(x, inc.values):
        ax.text(xi, v + 0.015, f"{v:.0%}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", colors=INK2, length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Susceptibility class")
    # upper right: the Very low / Low bars reach 30-40 % and sat under an
    # upper-left legend; the right-hand classes stay below ~20 %
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("BIPAD incidents (2011-2026) vs susceptibility class")
    fig.savefig(out)
    plt.close(fig)


def main():
    week = week_start(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_WEEK)
    legend = pd.read_csv(P / "class_legend.csv")
    sus_labels = legend[legend.raster == "susceptibility_class"].label.tolist()
    risk_labels = legend[legend.raster == "risk_class"].label.tolist()
    risk_tif = P / f"risk_class_{week}.tif"
    if not risk_tif.exists():
        raise SystemExit(f"{risk_tif.name} missing: run "
                         f"12_classes_exposure.py {week} first.")
    with rasterio.open(risk_tif) as src:
        tags = src.tags()

    outs = [
        FIG / "fig1_susceptibility_classes.png",
        FIG / f"fig2_risk_class_{week}.png",
        FIG / "fig3_feature_importance.png",
        FIG / "fig4_trigger_test_period.png",
        FIG / "fig5_bipad_check.png",
    ]
    n_bgs = int(pd.read_csv(P / "susceptibility_samples.csv").label.sum())
    class_map(P / "susceptibility_class_30m.tif", RAMP, sus_labels,
              f"Landslide susceptibility, {config.STUDY_AREA_NAME}",
              f"Random Forest on {n_bgs:,} BGS landslides; classes by share "
              "of the whole study area (top 10% = Very high)", outs[0])
    elevated = [n for n in config.DISTRICTS
                if tags.get(f"trigger_{n}") == "elevated"]
    trig = ("all districts ELEVATED" if len(elevated) == len(config.DISTRICTS)
            else "ELEVATED: " + ", ".join(elevated) if elevated
            else "all districts LOW")
    p_vals = [float(tags[f"p_adjusted_{n}"]) for n in config.DISTRICTS]
    class_map(risk_tif, RISK_COLORS, risk_labels,
              f"Landslide risk, week of {week}",
              f"Trigger {trig} (p_adjusted {min(p_vals):.2f}-"
              f"{max(p_vals):.2f}); risk class follows susceptibility class "
              "where the trigger is elevated", outs[1])
    fig_importance(outs[2])
    fig_trigger(outs[3])
    fig_bipad(outs[4])
    for o in outs:
        print(f"Saved {o}")


if __name__ == "__main__":
    main()
