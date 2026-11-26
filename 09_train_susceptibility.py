"""Step 9 (hybrid plan, Tier 1): train the 30 m landslide susceptibility model.

Model: Random Forest on susceptibility_samples.csv (BGS landslides in the six
districts + 3x as many random non-landslide cells). Landcover and geology are one-hot encoded
using every code in feature_legend.csv, so the raster prediction always gets
the same columns. x, y, year and bgs_id are NOT used as predictors.

Validation: spatial cross-validation, GroupKFold by block_id (5 km blocks),
so test landslides are never in the same block as training landslides.
A random (non-spatial) KFold AUC is printed only for comparison: the gap
shows how optimistic a random split would be.

Also reported:
  * permutation importance on the held-out folds (AUC drop when one feature,
    incl. all its one-hot columns, is shuffled);
  * "capture rate": share of held-out landslides that fall in the top 10 / 20 /
    30 % most susceptible area (area estimated from held-out random cells);
  * sensitivity test without the 2015 (Gorkha earthquake year) landslides;
  * transfer test: leave one district out (train on the other five).

Finally the model is refit on all samples and applied to every district cell.
The output is a RELATIVE susceptibility index (0-1). It is not an absolute
probability: the training set has 1 landslide per 3 random cells.

Outputs (data/processed/):
  susceptibility_30m.tif             float32, NaN outside district
  susceptibility_cv_metrics.csv      per-fold and summary AUCs
  susceptibility_importance.csv      permutation importance (spatial CV)
"""
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

import config

SAMPLES_FILE = config.PROCESSED / "susceptibility_samples.csv"
FEATURES_FILE = config.PROCESSED / "features_30m.tif"
LEGEND_FILE = config.PROCESSED / "feature_legend.csv"
OUT_TIF = config.PROCESSED / "susceptibility_30m.tif"
OUT_METRICS = config.PROCESSED / "susceptibility_cv_metrics.csv"
OUT_IMPORTANCE = config.PROCESSED / "susceptibility_importance.csv"

CATEGORICAL = ["landcover", "geology"]
N_FOLDS = 5
N_PERM_REPEATS = 5
CAPTURE_TOP = (0.10, 0.20, 0.30)
CHUNK_ROWS = 128           # raster rows predicted at a time (memory)
SEED = 42
RF_PARAMS = dict(n_estimators=500, min_samples_leaf=5, max_features="sqrt",
                 class_weight="balanced", n_jobs=-1, random_state=SEED)


# ---------------------------------------------------------------- features --
def load_categories():
    legend = pd.read_csv(LEGEND_FILE)
    return {band: sorted(legend.loc[legend.band == band, "code"].astype(int))
            for band in CATEGORICAL}


def encode(df, bands, categories):
    """Numeric bands as-is + one-hot categorical bands (fixed column set).
    Returns (matrix, column names, list of column indices per original band).
    """
    cols, names, groups = [], [], {}
    for band in bands:
        start = len(names)
        if band in categories:
            values = df[band].to_numpy()
            for code in categories[band]:
                cols.append((values == code).astype("float32"))
                names.append(f"{band}_{code}")
        else:
            cols.append(df[band].to_numpy(dtype="float32"))
            names.append(band)
        groups[band] = list(range(start, len(names)))
    return np.column_stack(cols), names, groups


def new_model():
    return RandomForestClassifier(**RF_PARAMS)


# -------------------------------------------------------------- validation --
def cross_validate(X, y, groups, splitter, perm_groups=None, rng=None):
    """Returns per-fold AUCs, out-of-fold scores and (optionally) permutation
    importance as {band: [AUC drops]}."""
    oof = np.full(len(y), np.nan)
    aucs, importance = [], {b: [] for b in (perm_groups or {})}
    for train, test in splitter.split(X, y, groups):
        model = new_model().fit(X[train], y[train])
        score = model.predict_proba(X[test])[:, 1]
        oof[test] = score
        base = roc_auc_score(y[test], score)
        aucs.append(base)
        for band, idx in (perm_groups or {}).items():
            for _ in range(N_PERM_REPEATS):
                Xp = X[test].copy()
                Xp[:, idx] = Xp[rng.permutation(len(test))][:, idx]
                drop = base - roc_auc_score(y[test],
                                            model.predict_proba(Xp)[:, 1])
                importance[band].append(drop)
    return np.array(aucs), oof, importance


def capture_rates(y, oof):
    """Share of held-out landslides above the score threshold that marks the
    top X % of the district (random cells stand in for district area)."""
    neg, pos = oof[y == 0], oof[y == 1]
    return {top: float((pos >= np.quantile(neg, 1 - top)).mean())
            for top in CAPTURE_TOP}


# -------------------------------------------------------------- prediction --
def predict_raster(model, bands, categories):
    with rasterio.open(FEATURES_FILE) as src:
        if list(src.descriptions) != bands:
            raise SystemExit("Band order in features_30m.tif does not match "
                             "susceptibility_samples.csv columns.")
        profile = src.profile.copy()
        profile.update(count=1, dtype="float32", nodata=np.nan)
        out = np.full((src.height, src.width), np.nan, dtype="float32")
        for row0 in range(0, src.height, CHUNK_ROWS):
            h = min(CHUNK_ROWS, src.height - row0)
            block = src.read(window=Window(0, row0, src.width, h))
            flat = block.reshape(len(bands), -1).T
            valid = ~np.isnan(flat).any(axis=1)
            if valid.any():
                df = pd.DataFrame(flat[valid], columns=bands)
                X, _, _ = encode(df, bands, categories)
                chunk = np.full(flat.shape[0], np.nan, dtype="float32")
                chunk[valid] = model.predict_proba(X)[:, 1]
                out[row0:row0 + h] = chunk.reshape(h, src.width)
            print(f"\r  predicted rows {row0 + h:,}/{src.height:,}", end="")
        print()
    with rasterio.open(OUT_TIF, "w", **profile) as dst:
        dst.write(out, 1)
        dst.set_band_description(1, "susceptibility_index")
    return out


# -------------------------------------------------------------------- main --
def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(SAMPLES_FILE)
    with rasterio.open(FEATURES_FILE) as src:
        bands = list(src.descriptions)
    categories = load_categories()
    X, names, groups_idx = encode(df, bands, categories)
    y = df["label"].to_numpy()
    blocks = df["block_id"].to_numpy()
    print(f"Samples: {len(y):,} ({y.sum()} landslide), {len(names)} model "
          f"columns from {len(bands)} features, {len(set(blocks))} blocks")

    # --- spatial CV (main result) + permutation importance
    print(f"\nSpatial CV: GroupKFold({N_FOLDS}) by 5 km block ...")
    sp_auc, oof, imp = cross_validate(X, y, blocks, GroupKFold(N_FOLDS),
                                      groups_idx, rng)
    # --- random CV (comparison only)
    rnd_auc, _, _ = cross_validate(
        X, y, None, StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED))
    # --- sensitivity: drop 2015 (Gorkha earthquake year) landslides
    keep = ~((df["label"] == 1) & (df["year"] == 2015)).to_numpy()
    no15_auc, _, _ = cross_validate(X[keep], y[keep], blocks[keep],
                                    GroupKFold(N_FOLDS))
    # --- transfer test: leave one district out (train on 5, test on the 6th)
    districts = df["district"].to_numpy()
    lodo_auc, lodo_names = [], []
    for name in sorted(set(districts)):
        test = districts == name
        model = new_model().fit(X[~test], y[~test])
        lodo_auc.append(roc_auc_score(
            y[test], model.predict_proba(X[test])[:, 1]))
        lodo_names.append(name)
    lodo_auc = np.array(lodo_auc)

    rows = [{"cv": "spatial_groupkfold", "fold": i + 1, "auc": a}
            for i, a in enumerate(sp_auc)]
    for name, aucs in [("spatial_groupkfold", sp_auc),
                       ("random_kfold", rnd_auc),
                       ("spatial_no2015", no15_auc),
                       ("leave_one_district_out", lodo_auc)]:
        rows.append({"cv": name, "fold": "mean", "auc": aucs.mean()})
        rows.append({"cv": name, "fold": "std", "auc": aucs.std()})
    rows += [{"cv": "leave_one_district_out", "fold": n, "auc": a}
             for n, a in zip(lodo_names, lodo_auc)]
    rows.append({"cv": "spatial_groupkfold", "fold": "pooled_oof",
                 "auc": roc_auc_score(y, oof)})
    capture = capture_rates(y, oof)
    for top, share in capture.items():
        rows.append({"cv": "spatial_groupkfold",
                     "fold": f"capture_top{int(top * 100)}pct", "auc": share})
    pd.DataFrame(rows).to_csv(OUT_METRICS, index=False)

    print(f"  fold AUCs: {', '.join(f'{a:.3f}' for a in sp_auc)}")
    print(f"  spatial CV AUC      {sp_auc.mean():.3f} ± {sp_auc.std():.3f}")
    print(f"  random  CV AUC      {rnd_auc.mean():.3f} ± {rnd_auc.std():.3f}"
          "   (optimistic, for comparison)")
    print(f"  spatial, no 2015    {no15_auc.mean():.3f} ± {no15_auc.std():.3f}"
          f"   ({int((~keep).sum())} landslides from 2015 removed)")
    print(f"  leave-one-district-out {lodo_auc.mean():.3f} ± "
          f"{lodo_auc.std():.3f}")
    for n, a in zip(lodo_names, lodo_auc):
        print(f"      test on {n:15s} AUC {a:.3f}")
    for top, share in capture.items():
        print(f"  top {top:.0%} of area holds {share:.0%} of held-out "
              "landslides")

    importance = (pd.DataFrame(
        [{"feature": b, "auc_drop_mean": np.mean(v), "auc_drop_std": np.std(v)}
         for b, v in imp.items()])
        .sort_values("auc_drop_mean", ascending=False))
    importance.to_csv(OUT_IMPORTANCE, index=False)
    print("\nPermutation importance (AUC drop on held-out spatial folds):")
    print(importance.round(4).to_string(index=False))

    # --- final model on all samples -> map
    print("\nFitting final model on all samples and predicting every cell ...")
    model = new_model().fit(X, y)
    sus = predict_raster(model, bands, categories)
    valid = sus[~np.isnan(sus)]
    print(f"  {valid.size:,} cells, index min {valid.min():.3f}, "
          f"median {np.median(valid):.3f}, max {valid.max():.3f}")
    print(f"\nSaved {OUT_TIF.name}, {OUT_METRICS.name}, {OUT_IMPORTANCE.name} "
          f"to {config.PROCESSED}")


if __name__ == "__main__":
    main()
