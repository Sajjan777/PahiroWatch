"""Step 9b (soil variant): Tier 1 Random Forest with soil/wetness predictors.

Same model, same validation as 09_train_susceptibility.py; the functions
(encode, cross_validate, capture_rates, RF settings, seed) are imported from
09 unchanged, so only the predictor set differs:

  current_13   the 13 predictors of the main model (re-run here as a
               reproducibility check; must give spatial CV AUC 0.869)
  twi_14       13 + TWI
  with_soil_17 13 + clay %, sand %, bulk density (0-30 cm) + TWI

Data: susceptibility_samples_soil.csv (identical rows/blocks to the main
table, 4 extra columns). No map is produced.

Outputs (data/processed/, never overwriting the main files):
  susceptibility_cv_metrics_soil.csv    same layout as the main file + variant
  susceptibility_importance_soil.csv    same layout as the main file + variant
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

import config

s09 = importlib.import_module("09_train_susceptibility")

SAMPLES_FILE = config.PROCESSED / "susceptibility_samples_soil.csv"
OUT_METRICS = config.PROCESSED / "susceptibility_cv_metrics_soil.csv"
OUT_IMPORTANCE = config.PROCESSED / "susceptibility_importance_soil.csv"

BASE = ["elevation", "slope", "eastness", "northness", "plan_curv",
        "profile_curv", "relief_330m", "landcover", "geology", "dist_road_m",
        "dist_river_m", "buildings_per_km2", "rain_monsoon_mean_mm"]
SOIL = ["clay_pct_0_30cm", "sand_pct_0_30cm", "bulk_density_0_30cm", "twi"]
VARIANTS = {
    "current_13": BASE,
    "twi_14": BASE + ["twi"],
    "with_soil_17": BASE + SOIL,
}


def run_variant(name, bands, df, categories):
    """Exactly the validation block of 09.main(), for one predictor set."""
    rng = np.random.default_rng(s09.SEED)           # same as 09.main()
    X, names, groups_idx = s09.encode(df, bands, categories)
    y = df["label"].to_numpy()
    blocks = df["block_id"].to_numpy()
    print(f"\n=== {name}: {len(bands)} predictors, {len(names)} model "
          "columns", flush=True)

    sp_auc, oof, imp = s09.cross_validate(X, y, blocks, GroupKFold(s09.N_FOLDS),
                                          groups_idx, rng)
    rnd_auc, _, _ = s09.cross_validate(
        X, y, None,
        StratifiedKFold(s09.N_FOLDS, shuffle=True, random_state=s09.SEED))
    keep = ~((df["label"] == 1) & (df["year"] == 2015)).to_numpy()
    no15_auc, _, _ = s09.cross_validate(X[keep], y[keep], blocks[keep],
                                        GroupKFold(s09.N_FOLDS))
    districts = df["district"].to_numpy()
    lodo_auc, lodo_names = [], []
    for d in sorted(set(districts)):
        test = districts == d
        model = s09.new_model().fit(X[~test], y[~test])
        lodo_auc.append(roc_auc_score(y[test],
                                      model.predict_proba(X[test])[:, 1]))
        lodo_names.append(d)
    lodo_auc = np.array(lodo_auc)

    rows = [{"cv": "spatial_groupkfold", "fold": i + 1, "auc": a}
            for i, a in enumerate(sp_auc)]
    for cv, aucs in [("spatial_groupkfold", sp_auc), ("random_kfold", rnd_auc),
                     ("spatial_no2015", no15_auc),
                     ("leave_one_district_out", lodo_auc)]:
        rows.append({"cv": cv, "fold": "mean", "auc": aucs.mean()})
        rows.append({"cv": cv, "fold": "std", "auc": aucs.std()})
    rows += [{"cv": "leave_one_district_out", "fold": n, "auc": a}
             for n, a in zip(lodo_names, lodo_auc)]
    rows.append({"cv": "spatial_groupkfold", "fold": "pooled_oof",
                 "auc": roc_auc_score(y, oof)})
    for top, share in s09.capture_rates(y, oof).items():
        rows.append({"cv": "spatial_groupkfold",
                     "fold": f"capture_top{int(top * 100)}pct", "auc": share})
    metrics = pd.DataFrame(rows).assign(variant=name)

    importance = (pd.DataFrame(
        [{"feature": b, "auc_drop_mean": np.mean(v),
          "auc_drop_std": np.std(v)} for b, v in imp.items()])
        .sort_values("auc_drop_mean", ascending=False).assign(variant=name))

    print(f"  spatial CV {sp_auc.mean():.3f} ± {sp_auc.std():.3f} | random "
          f"{rnd_auc.mean():.3f} | no-2015 {no15_auc.mean():.3f} | LODO "
          f"{lodo_auc.mean():.3f} ± {lodo_auc.std():.3f}", flush=True)
    return metrics, importance


def main():
    df = pd.read_csv(SAMPLES_FILE)
    categories = s09.load_categories()
    print(f"Samples: {len(df):,} ({int(df.label.sum())} landslide), "
          f"{df.block_id.nunique()} blocks")
    out_m, out_i = [], []
    for name, bands in VARIANTS.items():
        m, i = run_variant(name, bands, df, categories)
        out_m.append(m)
        out_i.append(i)
    metrics = pd.concat(out_m, ignore_index=True)
    importance = pd.concat(out_i, ignore_index=True)

    # reproducibility check against the stored main-model metrics
    main = pd.read_csv(s09.OUT_METRICS).astype({"fold": str})
    rerun = metrics[metrics.variant == "current_13"].astype({"fold": str})
    merged = main.merge(rerun, on=["cv", "fold"], suffixes=("_main", "_rerun"))
    max_diff = (merged.auc_main - merged.auc_rerun).abs().max()
    print(f"\ncurrent_13 re-run vs {s09.OUT_METRICS.name}: {len(merged)} "
          f"metrics compared, max abs difference {max_diff:.2e}")

    metrics = metrics[["variant", "cv", "fold", "auc"]]
    importance = importance[["variant", "feature", "auc_drop_mean",
                             "auc_drop_std"]]
    metrics.to_csv(OUT_METRICS, index=False)
    importance.to_csv(OUT_IMPORTANCE, index=False)

    wide = metrics.pivot_table(index=["cv", "fold"], columns="variant",
                               values="auc", aggfunc="first", sort=False)
    print("\nAll metrics (AUC; capture rows = share of held-out landslides):")
    print(wide[list(VARIANTS)].round(3).to_string())
    print("\nPermutation importance (AUC drop, spatial CV):")
    print(importance.pivot_table(index="feature", columns="variant",
                                 values="auc_drop_mean")[list(VARIANTS)]
          .sort_values("with_soil_17", ascending=False).round(4).to_string())
    print(f"\nSaved {OUT_METRICS.name}, {OUT_IMPORTANCE.name}")


if __name__ == "__main__":
    main()
