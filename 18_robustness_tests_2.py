"""Step 18 (EXTRA, main models unchanged): second set of robustness tests
from the project review (2026-11-26).

Nothing is retrained for the maps and no main output is overwritten; the
functions of 09_train_susceptibility.py, 10_train_trigger.py and
17_robustness_tests.py are imported unchanged. New files end in _robust.

Tier 1 (spatial CV as in 09: GroupKFold(5), same RF, same seed):
  1 blocks_5km / 10km / 20km  larger CV blocks: less leakage between
                              neighbouring training and test blocks
  2 dedup_cells               keep one landslide per 30 m cell (17 points
                              share a cell with another landslide)
  4 flat_aspect_fixed         cells with slope < 1 degree get eastness =
                              northness = 0 (aspect is undefined on flat
                              ground; GEE writes 0 = north)
  5 class cut-offs            out-of-fold scores of the main model; area of
                              each class estimated from 20,000 uniform random
                              cells (as in 17); frequency ratio = share of
                              held-out landslides / share of area, for the
                              main scheme 40/30/10/10/10 and an alternative
                              50/25/15/10 (... and 60/20/10/5/5)

Tier 2 (main rain_core model of 10, train <= 2022, test 2023-2026):
  3 test without the last week 2026-09-28 (only 3 days of CHIRPS rain)
  6 one row per calendar week: target = any incident in any district,
    score = highest district score that week (a storm counts once);
    compared with the monsoon-only baseline, block-bootstrap intervals
    (whole weeks, 4-week moving blocks, from 17)

Outputs (data/processed/):
  robustness2_susceptibility_robust.csv
  robustness2_classes_robust.csv
  robustness2_trigger_robust.csv
"""
import importlib

import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import config

s09 = importlib.import_module("09_train_susceptibility")
t10 = importlib.import_module("10_train_trigger")
r17 = importlib.import_module("17_robustness_tests")

OUT_SUS = config.PROCESSED / "robustness2_susceptibility_robust.csv"
OUT_CLS = config.PROCESSED / "robustness2_classes_robust.csv"
OUT_TRIG = config.PROCESSED / "robustness2_trigger_robust.csv"

PARTIAL_WEEK = pd.Timestamp("2026-09-28")
FLAT_SLOPE = 1.0
SCHEMES = {
    "main_40_30_10_10_10": (0.40, 0.70, 0.80, 0.90),
    "alt_50_25_15_10": (0.50, 0.75, 0.90),
    "alt_60_20_10_5_5": (0.60, 0.80, 0.90, 0.95),
}


# ------------------------------------------------------------------ Tier 1 --
def block_ids(df, km):
    b = km * 1000
    return ((df.x // b).astype(int).astype(str) + "_"
            + (df.y // b).astype(int).astype(str)).to_numpy()


def spatial_cv(df, bands, categories, blocks, uni=None):
    """09's spatial CV loop; also scores uniform cells by the fold model whose
    test blocks contain them (uni = (DataFrame, block ids))."""
    X, _, _ = s09.encode(df, bands, categories)
    y = df["label"].to_numpy()
    oof, aucs = np.full(len(y), np.nan), []
    u_score = None
    if uni is not None:
        Xu, _, _ = s09.encode(uni[0], bands, categories)
        u_score = np.full(len(Xu), np.nan)
    for train, test in GroupKFold(s09.N_FOLDS).split(X, y, blocks):
        model = s09.new_model().fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y[test], oof[test]))
        if uni is not None:
            m = np.isin(uni[1], np.unique(blocks[test]))
            if m.any():
                u_score[m] = model.predict_proba(Xu[m])[:, 1]
    return np.array(aucs), oof, u_score


def sus_row(name, df, aucs, oof, note):
    y = df["label"].to_numpy()
    row = {"variant": name, "samples": len(y), "landslides": int(y.sum()),
           "blocks": None, "spatial_auc_mean": aucs.mean(),
           "spatial_auc_std": aucs.std(),
           "pooled_oof_auc": roc_auc_score(y, oof), "note": note}
    for top, share in s09.capture_rates(y, oof).items():
        row[f"capture_top{int(top * 100)}"] = share
    print(f"  {name:20s} AUC {aucs.mean():.3f} ± {aucs.std():.3f}  "
          f"({len(y):,} samples) {note}", flush=True)
    return row


def cell_index(df):
    with rasterio.open(s09.FEATURES_FILE) as src:
        rows, cols = rasterio.transform.rowcol(src.transform, df.x.to_numpy(),
                                               df.y.to_numpy())
    return np.asarray(rows), np.asarray(cols)


def class_table(y, oof, u_score):
    """Frequency ratio per class for each cut-off scheme."""
    pos = oof[y == 1]
    ok = ~np.isnan(u_score)
    rows = []
    for scheme, cuts in SCHEMES.items():
        thr = np.quantile(u_score[ok], cuts)
        area = np.bincount(np.digitize(u_score[ok], thr),
                           minlength=len(cuts) + 1) / ok.sum()
        slides = np.bincount(np.digitize(pos, thr),
                             minlength=len(cuts) + 1) / len(pos)
        for k in range(len(cuts) + 1):
            rows.append({"scheme": scheme, "class": k + 1,
                         "area_share": area[k], "landslide_share": slides[k],
                         "frequency_ratio": slides[k] / area[k]})
    return pd.DataFrame(rows)


def tier1():
    df = pd.read_csv(s09.SAMPLES_FILE)
    with rasterio.open(s09.FEATURES_FILE) as src:
        bands = list(src.descriptions)
    categories = s09.load_categories()
    uni = r17.uniform_cells(bands)
    rows = []

    print("Tier 1 spatial CV:", flush=True)
    stored = pd.read_csv(s09.OUT_METRICS)
    ref = stored[(stored.cv == "spatial_groupkfold")
                 & (stored.fold == "mean")].auc.iloc[0]
    main_auc, main_oof, u_score = spatial_cv(
        df, bands, categories, df.block_id.to_numpy(),
        (uni, uni.block_id.to_numpy()))
    rows.append(sus_row("blocks_5km (main)", df, main_auc, main_oof,
                        f"stored {ref:.4f}"))
    rows[-1]["blocks"] = df.block_id.nunique()

    # 1 larger blocks
    for km in (10, 20):
        b = block_ids(df, km)
        aucs, oof, _ = spatial_cv(df, bands, categories, b)
        rows.append(sus_row(f"blocks_{km}km", df, aucs, oof, ""))
        rows[-1]["blocks"] = len(set(b))

    # 2 one landslide per 30 m cell
    r, c = cell_index(df)
    dup = (df.label == 1).to_numpy() & pd.DataFrame(
        {"r": r, "c": c, "l": df.label}).duplicated().to_numpy()
    d2 = df[~dup].reset_index(drop=True)
    aucs, oof, _ = spatial_cv(d2, bands, categories, d2.block_id.to_numpy())
    rows.append(sus_row("dedup_cells", d2, aucs, oof,
                        f"{int(dup.sum())} duplicate landslides removed"))

    # 4 flat cells: aspect undefined
    d4 = df.copy()
    flat = (d4.slope < FLAT_SLOPE).to_numpy()
    d4.loc[flat, ["eastness", "northness"]] = 0.0
    aucs, oof, _ = spatial_cv(d4, bands, categories, d4.block_id.to_numpy())
    rows.append(sus_row("flat_aspect_fixed", d4, aucs, oof,
                        f"{int(flat.sum())} samples with slope < 1 deg "
                        f"({int((flat & (df.label == 1)).sum())} landslides)"))

    # 5 class cut-offs from the main out-of-fold scores
    cls = class_table(df.label.to_numpy(), main_oof, u_score)
    print("\nClass cut-offs: frequency ratio (held-out landslide share / "
          "area share; 1 = no better than random):")
    print(cls.round(3).to_string(index=False))
    return pd.DataFrame(rows), cls


# ------------------------------------------------------------------ Tier 2 --
def score(model, part, feats):
    return model.predict_proba(part[feats])[:, 1]


def trig_row(name, y, s, note=""):
    return {"test": name, "rows": len(y), "positives": int(y.sum()),
            "prevalence": y.mean(), "roc_auc": roc_auc_score(y, s),
            "pr_auc": average_precision_score(y, s), "note": note}


def tier2():
    df = t10.load_weekly()
    train = df[df.year <= t10.TRAIN_END_YEAR]
    test = df[df.year > t10.TRAIN_END_YEAR].reset_index(drop=True)
    feats = t10.VARIANTS[t10.MAIN]
    model = t10.make_model(feats).fit(train[feats], train[t10.TARGET])
    s = score(model, test, feats)
    y = test[t10.TARGET].to_numpy()
    s_mons = test.month.between(*config.MONSOON_MONTHS).astype(float).to_numpy()
    rows = [trig_row("main test (as stored)", y, s),
            trig_row("monsoon_only", y, s_mons)]

    # 3 without the partial last week
    keep = (test.week_start != PARTIAL_WEEK).to_numpy()
    rows.append(trig_row("main, without week 2026-09-28", y[keep], s[keep],
                         f"{int((~keep).sum())} district-weeks removed, "
                         f"{int(y[~keep].sum())} with incident"))

    # 6 one row per calendar week
    wk = (test.assign(score=s, mons=s_mons)
          .groupby("week_start")
          .agg(any_incident=(t10.TARGET, "max"), score=("score", "max"),
               mons=("mons", "max"), n_districts=(t10.TARGET, "sum"))
          .reset_index())
    yw = wk.any_incident.to_numpy()
    rows.append(trig_row("weekly, any district (max score)", yw,
                         wk.score.to_numpy(),
                         f"mean districts hit in incident weeks "
                         f"{wk.n_districts[yw == 1].mean():.2f}"))
    rows.append(trig_row("weekly, monsoon_only", yw, wk.mons.to_numpy()))
    res = r17.block_bootstrap(wk.rename(columns={"any_incident": t10.TARGET}),
                              {"main": wk.score.to_numpy(),
                               "mons": wk.mons.to_numpy()})
    for metric in ("roc", "pr"):
        a, b = np.array(res["main"][metric]), np.array(res["mons"][metric])
        lo, hi = r17.ci(a)
        rows[-2][f"{metric}_ci_lo"], rows[-2][f"{metric}_ci_hi"] = lo, hi
        lo, hi = r17.ci(b)
        rows[-1][f"{metric}_ci_lo"], rows[-1][f"{metric}_ci_hi"] = lo, hi
        dlo, dhi = r17.ci(a - b)
        rows[-2][f"{metric}_gain_vs_monsoon_lo"] = dlo
        rows[-2][f"{metric}_gain_vs_monsoon_hi"] = dhi
    out = pd.DataFrame(rows)
    print("\nTier 2:")
    print(out.round(3).to_string(index=False))
    return out


def main():
    sus, cls = tier1()
    trig = tier2()
    sus.to_csv(OUT_SUS, index=False)
    cls.to_csv(OUT_CLS, index=False)
    trig.to_csv(OUT_TRIG, index=False)
    print(f"\nSaved {OUT_SUS.name}, {OUT_CLS.name}, {OUT_TRIG.name}")


if __name__ == "__main__":
    main()
