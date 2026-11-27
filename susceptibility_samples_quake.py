"""
susceptibility_samples_quake.py - Tier 1 training table with the 6 round-2
columns added (same approach as susceptibility_samples_soil).

Uses EXACTLY the rows of susceptibility_samples.csv (same BGS landslides, same
random cells drawn with seed 42, same 5 km block IDs). The 6 new bands of
features_30m_quake.tif are sampled at the stored x/y; the 13 original bands are
sampled again as a check (must be identical).

Forest-loss check: Hansen also records fresh landslide scars as "forest loss".
For landslides dated 2001-2014 the script counts how many have loss in their
own cell in or after their landslide year (i.e. loss that may BE the
landslide, which would leak the answer into forest_loss_before_2015).

Output: data/processed/susceptibility_samples_quake.csv
"""
import numpy as np
import pandas as pd
import rasterio

import config

SAMPLES_FILE = config.PROCESSED / "susceptibility_samples.csv"
FEATURES_QUAKE = config.PROCESSED / "features_30m_quake.tif"
HANSEN = config.GEE_ROUND2 / "hansen_lossyear_30m.tif"
OUT_FILE = config.PROCESSED / "susceptibility_samples_quake.csv"


def main():
    df = pd.read_csv(SAMPLES_FILE)
    with rasterio.open(FEATURES_QUAKE) as src:
        bands = list(src.descriptions)
        values = np.array(list(src.sample(zip(df.x, df.y))), dtype="float32")
    old_bands, new_bands = bands[:13], bands[13:]
    if old_bands != [c for c in df.columns if c in bands]:
        raise SystemExit("Band order differs from susceptibility_samples.csv")

    diff = np.nanmax(np.abs(values[:, :13] - df[old_bands].to_numpy(dtype="float32")))
    print(f"Re-sampled 13 original bands: max abs difference {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("Original band values do not match - stopping")
    new = pd.DataFrame(values[:, 13:], columns=new_bands)
    n_nan = int(new.isna().any(axis=1).sum())
    if n_nan:
        raise SystemExit(f"{n_nan} samples have missing new values")

    out = df.copy()
    pos = out.columns.get_loc(old_bands[-1]) + 1
    for i, col in enumerate(new_bands):
        out.insert(pos + i, col, new[col].values)
    out.to_csv(OUT_FILE, index=False)
    same = out.drop(columns=new_bands).equals(df)
    print(f"Saved {len(out):,} rows ({int(out.label.sum()):,} landslide, "
          f"{out.block_id.nunique()} blocks) to {OUT_FILE.name}; all other "
          f"columns identical to {SAMPLES_FILE.name}: {same}")

    print("\nMedian (mean for 0/1 loss) of new columns, landslide vs non-landslide:")
    summary = out.groupby("label")[new_bands].median()
    summary["forest_loss_before_2015"] = out.groupby("label")["forest_loss_before_2015"].mean()
    print(summary.T.rename(columns={0: "non-landslide", 1: "landslide"}).round(3).to_string())
    is15 = (out.label == 1) & (out.year == 2015)
    print("\nMedian PGA (%g): 2015 landslides "
          f"{out.loc[is15, 'pga_2015_max_pctg'].median():.1f}, other landslides "
          f"{out.loc[(out.label == 1) & ~is15, 'pga_2015_max_pctg'].median():.1f}, "
          f"random cells {out.loc[out.label == 0, 'pga_2015_max_pctg'].median():.1f}")

    # forest-loss leakage check
    with rasterio.open(HANSEN) as h:
        lossyear = np.array([v[0] for v in h.sample(zip(out.x, out.y))])
    land = (out.label == 1).to_numpy()
    dated = land & out.year.between(2001, 2014).to_numpy()
    yr = out.year.to_numpy() - 2000
    own_loss = dated & (lossyear >= 1) & (lossyear <= 14)
    same_or_after = own_loss & (lossyear >= yr)
    print(f"\nForest-loss check: {dated.sum()} landslides dated 2001-2014; "
          f"{own_loss.sum()} have 2001-2014 loss in their own cell, "
          f"{same_or_after.sum()} of them in or after the landslide year "
          "(loss that may be the scar itself)")
    print(f"Cells with 2001-2014 loss: landslides {(land & (lossyear >= 1) & (lossyear <= 14)).sum()}"
          f" of {land.sum()}, random cells "
          f"{(~land & (lossyear >= 1) & (lossyear <= 14)).sum()} of {(~land).sum()}")


if __name__ == "__main__":
    main()
