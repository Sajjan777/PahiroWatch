"""Step 9c (round-2 variants): Tier 1 Random Forest with earthquake, fault,
forest-loss and road-type predictors.

Same model and validation as 09_train_susceptibility.py; encode,
cross_validate, capture_rates, RF settings and seed are imported from 09
unchanged (same samples, seed 42, 5 km blocks), only the predictor set and
(for the *_no2015 runs) the sample set differ.

Variants (fixed in advance):
  current_13     the 13 main predictors (reproducibility check: spatial CV
                 AUC must be 0.869)
  a_quake        13 + pga_2015_max_pctg + dist_fault_m
  b_forest       13 + forest_loss_before_2015 + forest_loss_density_300m
  c_roadtype     13 + dist_major_road_m + dist_minor_road_m
  d_all          13 + all 6 new layers
and, because shaking is tied to the 2015 Gorkha landslides, the full
validation repeated WITHOUT the 492 landslides dated 2015 (random cells kept):
  current_13_no2015, a_quake_no2015, d_all_no2015

Each run: spatial CV (GroupKFold by block) + permutation importance, random
CV, spatial CV without 2015 landslides, leave-one-district-out, capture rates.
No map is produced.

Usage (each run takes a few minutes; results are merged into the outputs):
  python 09c_train_susceptibility_quake.py current_13 a_quake
  python 09c_train_susceptibility_quake.py            (all variants)

Outputs (data/processed/, never overwriting the main files):
  susceptibility_cv_metrics_quake.csv    variant, cv, fold, auc
  susceptibility_importance_quake.csv    variant, feature, auc_drop_mean/std
"""
import importlib
import sys

import pandas as pd

import config

s09 = importlib.import_module("09_train_susceptibility")
s09b = importlib.import_module("09b_train_susceptibility_soil")

SAMPLES_FILE = config.PROCESSED / "susceptibility_samples_quake.csv"
OUT_METRICS = config.PROCESSED / "susceptibility_cv_metrics_quake.csv"
OUT_IMPORTANCE = config.PROCESSED / "susceptibility_importance_quake.csv"

BASE = s09b.BASE
QUAKE = ["pga_2015_max_pctg", "dist_fault_m"]
FOREST = ["forest_loss_before_2015", "forest_loss_density_300m"]
ROADS = ["dist_major_road_m", "dist_minor_road_m"]
VARIANTS = {
    "current_13": BASE,
    "a_quake": BASE + QUAKE,
    "b_forest": BASE + FOREST,
    "c_roadtype": BASE + ROADS,
    "d_all": BASE + QUAKE + FOREST + ROADS,
}
NO2015 = ["current_13", "a_quake", "d_all"]
ALL_RUNS = list(VARIANTS) + [f"{v}_no2015" for v in NO2015]


def merge_save(new, path, key="variant"):
    """Replace this run's rows in an existing output, keep the others."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old[key].isin(new[key].unique())], new],
                        ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main():
    runs = sys.argv[1:] or ALL_RUNS
    unknown = set(runs) - set(ALL_RUNS)
    if unknown:
        raise SystemExit(f"Unknown variant(s) {unknown}; choose from {ALL_RUNS}")
    df_all = pd.read_csv(SAMPLES_FILE)
    categories = s09.load_categories()
    is2015 = (df_all.label == 1) & (df_all.year == 2015)
    print(f"Samples: {len(df_all):,} ({int(df_all.label.sum())} landslide, "
          f"{int(is2015.sum())} from 2015), {df_all.block_id.nunique()} blocks")

    for run in runs:
        base_name = run.removesuffix("_no2015")
        df = df_all[~is2015].reset_index(drop=True) if run.endswith("_no2015") else df_all
        # 09b.run_variant = exactly the validation block of 09.main()
        m, i = s09b.run_variant(run, VARIANTS[base_name], df, categories)
        merge_save(m[["variant", "cv", "fold", "auc"]], OUT_METRICS)
        merge_save(i[["variant", "feature", "auc_drop_mean", "auc_drop_std"]],
                   OUT_IMPORTANCE)

        if run == "current_13":     # reproducibility check vs main outputs
            main_m = pd.read_csv(s09.OUT_METRICS).astype({"fold": str})
            merged = main_m.merge(m.astype({"fold": str}), on=["cv", "fold"],
                                  suffixes=("_main", "_rerun"))
            diff = (merged.auc_main - merged.auc_rerun).abs().max()
            print(f"  current_13 vs {s09.OUT_METRICS.name}: {len(merged)} metrics,"
                  f" max abs difference {diff:.2e}")
            if diff > 1e-9:
                raise SystemExit("Re-run does not reproduce the main model - stopping")

    metrics = pd.read_csv(OUT_METRICS)
    wide = metrics.pivot_table(index=["cv", "fold"], columns="variant",
                               values="auc", aggfunc="first", sort=False)
    print("\nAll metrics so far (AUC; capture rows = share of held-out landslides):")
    print(wide[[v for v in ALL_RUNS if v in wide.columns]].round(3).to_string())
    print(f"\nSaved {OUT_METRICS.name}, {OUT_IMPORTANCE.name}")


if __name__ == "__main__":
    main()
