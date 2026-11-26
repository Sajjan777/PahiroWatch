"""Step 17 (EXTRA, main models unchanged): robustness tests for weaknesses
found in the project review (2026-11-26).

Nothing here retrains or replaces a main output. Functions are imported from
09_train_susceptibility.py and 10_train_trigger.py unchanged; only new files
with the suffix _robust are written.

Tier 1 (spatial CV exactly as in 09: GroupKFold(5) by 5 km block, same RF,
same seed; no permutation importance):
  current_13        the main model, reproducibility check (must give 0.869)
  no_high_cells     drop ALL samples (both labels) above 4,500 m or on
                    snow/ice (70) or moss/lichen (100): are "easy" high-
                    mountain negatives inflating the AUC?
  no_northness      12 predictors (aspect bias test, part 1)
  no_aspect         no northness and no eastness (aspect bias test, part 2)
  no_landcover      WorldCover 2021 dropped (possible landslide-scar leakage)
  no_osm            dist_road_m and buildings_per_km2 dropped (2026 OSM vs
                    1988-2018 landslides)
  Capture rate, corrected: the main capture rate uses the random training
  cells as the stand-in for "area", but those exclude everything within
  250 m of a landslide. Here 20,000 UNIFORM random cells (no buffer, seed 42)
  are scored by the fold model whose test blocks contain them, and the top
  10/20/30 % thresholds are taken from those cells instead.

Tier 2 (main rain_core model of 10, train <= 2022, test 2023-2026):
  Confidence intervals by BLOCK bootstrap: whole calendar weeks are resampled
  (all 6 districts of a week together, so one storm stays one unit), in runs
  of 4 consecutive weeks (moving blocks, keeps week-to-week autocorrelation).
  Compared with the naive interval (resampling single district-weeks, as in
  10c). Also: difference rain_core - monsoon_only baseline, block bootstrap.
  Out-of-sample calibration: the unweighted rain_core + year model fitted on
  train weeks only, year fixed at 2022 (last train year), scored on test
  weeks; mean probability vs observed rate, Brier, and by probability decile.
  (p_adjusted itself is fitted on all weeks, so it cannot be tested this way.)

Outputs (data/processed/, never overwriting main files):
  robustness_susceptibility_robust.csv
  robustness_trigger_robust.csv
  robustness_calibration_robust.csv
"""
import importlib

import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold

import config

s09 = importlib.import_module("09_train_susceptibility")
t10 = importlib.import_module("10_train_trigger")

OUT_SUS = config.PROCESSED / "robustness_susceptibility_robust.csv"
OUT_TRIG = config.PROCESSED / "robustness_trigger_robust.csv"
OUT_CAL = config.PROCESSED / "robustness_calibration_robust.csv"

SEED = 42
HIGH_M = 4500
HIGH_LANDCOVER = (70, 100)          # snow/ice, moss/lichen
N_UNIFORM = 20_000
N_BOOT = 2000
BLOCK_WEEKS = 4
BASE = config.FEATURE_BANDS


def drop(*cols):
    return [b for b in BASE if b not in cols]


SUS_VARIANTS = {
    "current_13": (BASE, False),
    "no_high_cells": (BASE, True),
    "no_northness": (drop("northness"), False),
    "no_aspect": (drop("northness", "eastness"), False),
    "no_landcover": (drop("landcover"), False),
    "no_osm": (drop("dist_road_m", "buildings_per_km2"), False),
}


# ------------------------------------------------------------------ Tier 1 --
def uniform_cells(bands):
    """N_UNIFORM random valid cells of features_30m.tif, no buffer."""
    rng = np.random.default_rng(SEED)
    with rasterio.open(s09.FEATURES_FILE) as src:
        elev = src.read(1)
        rows, cols = np.nonzero(~np.isnan(elev))
        del elev
        pick = rng.choice(len(rows), size=N_UNIFORM, replace=False)
        xs, ys = rasterio.transform.xy(src.transform, rows[pick], cols[pick])
        vals = np.array(list(src.sample(zip(xs, ys))), dtype="float32")
        names = list(src.descriptions)
    df = pd.DataFrame(vals, columns=names)
    df["x"], df["y"] = np.asarray(xs), np.asarray(ys)
    df = df.dropna(subset=bands)
    block = 5000
    df["block_id"] = ((df.x // block).astype(int).astype(str) + "_"
                      + (df.y // block).astype(int).astype(str))
    return df


def spatial_cv(df, bands, categories, blocks, uni=None):
    """09's spatial CV loop (GroupKFold, same RF). Also scores uniform cells
    with the fold model whose test blocks contain them (uni = (DataFrame,
    block ids)). Returns per-fold AUCs, out-of-fold scores, uniform scores."""
    X, _, _ = s09.encode(df, bands, categories)
    y = df["label"].to_numpy()
    oof, aucs, u_score = np.full(len(y), np.nan), [], None
    if uni is not None:
        Xu, _, _ = s09.encode(uni[0], bands, categories)
        u_score = np.full(len(Xu), np.nan)
    for train, test in GroupKFold(s09.N_FOLDS).split(X, y, blocks):
        model = s09.new_model().fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y[test], oof[test]))
        if uni is not None:
            in_test = np.isin(uni[1], np.unique(blocks[test]))
            if in_test.any():
                u_score[in_test] = model.predict_proba(Xu[in_test])[:, 1]
    return np.array(aucs), oof, u_score


def run_sus(name, bands, high_filter, df, uni, categories):
    if high_filter:
        keep = ~((df.elevation > HIGH_M) | df.landcover.isin(HIGH_LANDCOVER))
        df = df[keep.to_numpy()].reset_index(drop=True)
    y = df["label"].to_numpy()
    aucs, oof, u_score = spatial_cv(df, bands, categories,
                                    df["block_id"].to_numpy(),
                                    (uni, uni["block_id"].to_numpy()))
    row = {"variant": name, "n_predictors": len(bands),
           "samples": len(y), "landslides": int(y.sum()),
           "spatial_auc_mean": aucs.mean(), "spatial_auc_std": aucs.std(),
           "pooled_oof_auc": roc_auc_score(y, oof)}
    for top, share in s09.capture_rates(y, oof).items():
        row[f"capture_top{int(top * 100)}_main_method"] = share
    ok = ~np.isnan(u_score)
    if high_filter:   # area stand-in must follow the same filter
        ok &= ~((uni.elevation > HIGH_M)
                | uni.landcover.isin(HIGH_LANDCOVER)).to_numpy()
    row["uniform_cells_used"] = int(ok.sum())
    pos = oof[y == 1]
    for top in s09.CAPTURE_TOP:
        thr = np.quantile(u_score[ok], 1 - top)
        row[f"capture_top{int(top * 100)}_uniform_area"] = float(
            (pos >= thr).mean())
    print(f"  {name:15s} AUC {aucs.mean():.3f} ± {aucs.std():.3f}  "
          f"capture10/20/30 main {row['capture_top10_main_method']:.2f}/"
          f"{row['capture_top20_main_method']:.2f}/"
          f"{row['capture_top30_main_method']:.2f}  uniform "
          f"{row['capture_top10_uniform_area']:.2f}/"
          f"{row['capture_top20_uniform_area']:.2f}/"
          f"{row['capture_top30_uniform_area']:.2f}", flush=True)
    return row


# ------------------------------------------------------------------ Tier 2 --
def block_bootstrap(test, scores):
    """Moving-block bootstrap over calendar weeks; returns 95 % intervals of
    ROC/PR-AUC for each score and of the difference score - ref."""
    rng = np.random.default_rng(SEED)
    weeks = np.sort(test.week_start.unique())
    idx_by_week = {w: np.flatnonzero(test.week_start.to_numpy() == w)
                   for w in weeks}
    y = test[t10.TARGET].to_numpy()
    n_blocks = int(np.ceil(len(weeks) / BLOCK_WEEKS))
    res = {k: {"roc": [], "pr": []} for k in scores}
    for _ in range(N_BOOT):
        starts = rng.integers(0, len(weeks) - BLOCK_WEEKS + 1, n_blocks)
        wk = np.concatenate([weeks[s:s + BLOCK_WEEKS] for s in starts])
        i = np.concatenate([idx_by_week[w] for w in wk[:len(weeks)]])
        if y[i].min() == y[i].max():
            continue
        for k, s in scores.items():
            res[k]["roc"].append(roc_auc_score(y[i], s[i]))
            res[k]["pr"].append(average_precision_score(y[i], s[i]))
    return res


def naive_bootstrap(y, s):
    rng = np.random.default_rng(SEED)
    roc, pr = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        roc.append(roc_auc_score(y[i], s[i]))
        pr.append(average_precision_score(y[i], s[i]))
    return np.array(roc), np.array(pr)


def ci(a):
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


def run_trigger():
    df = t10.load_weekly()
    train = df[df.year <= t10.TRAIN_END_YEAR]
    test = df[df.year > t10.TRAIN_END_YEAR].reset_index(drop=True)
    y_tr, y_te = train[t10.TARGET].to_numpy(), test[t10.TARGET].to_numpy()

    feats = t10.VARIANTS[t10.MAIN]
    main = t10.make_model(feats).fit(train[feats], y_tr)
    s_main = main.predict_proba(test[feats])[:, 1]
    s_mons = test.month.between(*config.MONSOON_MONTHS).astype(float).to_numpy()
    stored = pd.read_csv(t10.OUT_METRICS).set_index("variant")
    print(f"\nTier 2 reproducibility: rain_core ROC "
          f"{roc_auc_score(y_te, s_main):.4f} (stored "
          f"{stored.loc['rain_core', 'roc_auc']:.4f}), PR "
          f"{average_precision_score(y_te, s_main):.4f} (stored "
          f"{stored.loc['rain_core', 'pr_auc']:.4f})")

    scores = {"rain_core": s_main, "monsoon_only": s_mons}
    res = block_bootstrap(test, scores)
    rows = []
    for k, s in scores.items():
        n_roc, n_pr = naive_bootstrap(y_te, s)
        for metric, full, b, n in (
                ("roc_auc", roc_auc_score(y_te, s), res[k]["roc"], n_roc),
                ("pr_auc", average_precision_score(y_te, s), res[k]["pr"], n_pr)):
            lo, hi = ci(b)
            nlo, nhi = ci(n)
            rows.append({"model": k, "metric": metric, "value": full,
                         "block_ci_lo": lo, "block_ci_hi": hi,
                         "naive_ci_lo": nlo, "naive_ci_hi": nhi,
                         "n_boot_block": len(b)})
    for metric in ("roc", "pr"):
        d = np.array(res["rain_core"][metric]) - np.array(res["monsoon_only"][metric])
        full = rows[0 if metric == "roc" else 1]["value"] - rows[
            2 if metric == "roc" else 3]["value"]
        lo, hi = ci(d)
        rows.append({"model": "rain_core - monsoon_only",
                     "metric": f"{metric}_auc_difference", "value": full,
                     "block_ci_lo": lo, "block_ci_hi": hi,
                     "naive_ci_lo": np.nan, "naive_ci_hi": np.nan,
                     "n_boot_block": len(d)})
    trig = pd.DataFrame(rows)
    print(f"Block bootstrap ({N_BOOT}, {BLOCK_WEEKS}-week moving blocks of "
          "whole calendar weeks) vs naive district-week bootstrap:")
    print(trig.round(3).to_string(index=False))

    # --- out-of-sample calibration (train-only unweighted model + year)
    feats_y = feats + ["year"]
    cal_model = t10.make_model(feats_y, weighted=False).fit(train[feats_y], y_tr)
    p = cal_model.predict_proba(
        test[feats_y].assign(year=t10.TRAIN_END_YEAR))[:, 1]
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal = (pd.DataFrame({"decile": dec + 1, "p": p, "y": y_te})
           .groupby("decile").agg(weeks=("y", "size"), mean_p=("p", "mean"),
                                  observed=("y", "mean")).reset_index())
    cal.insert(0, "model", f"rain_core_year unweighted, train<=2022, "
               f"year={t10.TRAIN_END_YEAR}")
    summary = {"mean_p": p.mean(), "observed": y_te.mean(),
               "brier": brier_score_loss(y_te, p),
               "brier_climatology": brier_score_loss(
                   y_te, np.full(len(y_te), y_tr.mean()))}
    print("\nOut-of-sample calibration on test weeks (train-only model):")
    print(f"  mean p {summary['mean_p']:.3f} vs observed {summary['observed']:.3f};"
          f" Brier {summary['brier']:.4f} vs {summary['brier_climatology']:.4f} "
          "(always predicting the train rate)")
    print(cal.drop(columns="model").round(3).to_string(index=False))
    cal = pd.concat([cal, pd.DataFrame([{"model": "summary", **summary}])],
                    ignore_index=True)
    return trig, cal


def main():
    df = pd.read_csv(s09.SAMPLES_FILE)
    categories = s09.load_categories()
    print("Tier 1 spatial CV variants:", flush=True)
    uni = uniform_cells(BASE)
    print(f"  {len(uni):,} uniform random cells for the area stand-in")
    rows = [run_sus(n, b, h, df, uni, categories)
            for n, (b, h) in SUS_VARIANTS.items()]
    sus = pd.DataFrame(rows)
    stored = pd.read_csv(s09.OUT_METRICS)
    ref = stored[(stored.cv == "spatial_groupkfold")
                 & (stored.fold == "mean")].auc.iloc[0]
    print(f"  reproducibility: current_13 {sus.spatial_auc_mean[0]:.4f} vs "
          f"stored {ref:.4f}")
    sus.to_csv(OUT_SUS, index=False)

    trig, cal = run_trigger()
    trig.to_csv(OUT_TRIG, index=False)
    cal.to_csv(OUT_CAL, index=False)
    print(f"\nSaved {OUT_SUS.name}, {OUT_TRIG.name}, {OUT_CAL.name}")


if __name__ == "__main__":
    main()
