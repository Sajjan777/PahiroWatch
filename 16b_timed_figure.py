"""EXTRA (timed-landslide test): figure for Test A.

Rain at the slide's own CHIRPS pixel in failure weeks vs control weeks
(same place, same monsoon), main set = S1 windows <= 14 days.
Panels: prior 30 days, this week's total. AUC + CI read from
timed_landslide_tests.csv.

Output: figures/fig_rain_failure_vs_control_timed.png (300 dpi)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402

WEEKS = config.PROCESSED / "case_crossover_weeks_timed.csv"
TESTS = config.PROCESSED / "timed_landslide_tests.csv"
OUT = config.ROOT / "figures" / "fig_rain_failure_vs_control_timed.png"
MAX_WINDOW = 14
BLUE, ORANGE = "#2a78d6", "#eb6834"          # same as 13_figures.py
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
})
PANELS = [("rain_prior_30d_mm", "Prior 30 days"),
          ("rain_total_mm", "This week")]


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    d = pd.read_csv(WEEKS)
    d = d[d.window_days <= MAX_WINDOW]
    res = pd.read_csv(TESTS)
    res = res[(res.test == "A") & res.subset.str.startswith("window<=")]
    n_ls = d.landslide_id.nunique()
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax, (col, title) in zip(axes, PANELS):
        groups = [(d.loc[~d.failure, col], "Control weeks", BLUE),
                  (d.loc[d.failure, col], "Failure weeks", ORANGE)]
        for i, (v, _, color) in enumerate(groups):
            x = i + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=7, color=color, alpha=0.35, linewidths=0,
                       zorder=2)
            ax.boxplot(v, positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color=INK, linewidth=2),
                       boxprops=dict(color=INK2, linewidth=1),
                       whiskerprops=dict(color=INK2, linewidth=1),
                       capprops=dict(color=INK2, linewidth=1), zorder=3)
            ax.text(i + 0.3, v.median(), f"{v.median():.0f}", va="center",
                    fontsize=8, color=INK2)
        ax.set_xticks([0, 1], [f"{g[1]}\n(n = {len(g[0])})" for g in groups])
        ax.set_xlim(-0.6, 1.7)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("CHIRPS rain at slide pixel (mm)")
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        r = res[res.metric == f"roc_auc_pooled | {col}"].iloc[0]
        ax.set_title(f"{title}\nROC-AUC {r.value:.2f} "
                     f"(95 % CI {r.ci_low:.2f}–{r.ci_high:.2f})",
                     loc="left", fontsize=10, color=INK)
    fig.suptitle(f"Rain at {n_ls} Sentinel-1-timed landslides (2015, 2017–19, "
                 f"windows ≤ {MAX_WINDOW} days): failure vs control weeks",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.04,
             "Case-crossover: control weeks = other June–September weeks of "
             "the same year at the same place. CI = bootstrap over "
             "landslides.\nAUC 0.5 = no separation. Boxes: median and "
             "quartiles; dots: individual landslide-weeks.",
             fontsize=7.5, color=MUTED, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
