"""Step 7b (soil variant): Tier 1 training table with the 4 soil/wetness
columns added.

Uses EXACTLY the rows of susceptibility_samples.csv (same BGS landslides,
same random cells drawn with seed 42, same block IDs). Nothing is re-drawn:
the 4 new bands of features_30m_soil.tif are sampled at the stored x/y.
As a check, the 13 original bands are sampled again from the soil stack and
compared with the stored values (must be identical).

Output: data/processed/susceptibility_samples_soil.csv
"""
import numpy as np
import pandas as pd
import rasterio

import config

SAMPLES_FILE = config.PROCESSED / "susceptibility_samples.csv"
FEATURES_SOIL = config.PROCESSED / "features_30m_soil.tif"
OUT_FILE = config.PROCESSED / "susceptibility_samples_soil.csv"


def main():
    df = pd.read_csv(SAMPLES_FILE)
    with rasterio.open(FEATURES_SOIL) as src:
        bands = list(src.descriptions)
        values = np.array(list(src.sample(zip(df.x, df.y))), dtype="float32")
    old_bands, new_bands = bands[:13], bands[13:]
    if old_bands != [c for c in df.columns if c in bands]:
        raise SystemExit("Band order differs from susceptibility_samples.csv")

    stored = df[old_bands].to_numpy(dtype="float32")
    diff = np.nanmax(np.abs(values[:, :13] - stored))
    print(f"Re-sampled 13 original bands: max abs difference {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("Original band values do not match - stopping")

    new = pd.DataFrame(values[:, 13:], columns=new_bands)
    n_nan = int(new.isna().any(axis=1).sum())
    if n_nan:
        raise SystemExit(f"{n_nan} samples have missing soil values")

    # 4 new columns right after the 13 original features; all else unchanged
    out = df.copy()
    pos = out.columns.get_loc(old_bands[-1]) + 1
    for i, col in enumerate(new_bands):
        out.insert(pos + i, col, new[col].values)
    out.to_csv(OUT_FILE, index=False)

    same = out.drop(columns=new_bands).equals(df)
    print(f"Saved {len(out):,} rows ({int(out.label.sum()):,} landslide, "
          f"{out.block_id.nunique()} blocks) to {OUT_FILE.name}; all other "
          f"columns identical to {SAMPLES_FILE.name}: {same}")
    print("\nMedian of new columns, landslide vs non-landslide:")
    print(out.groupby("label")[new_bands].median().T
          .rename(columns={0: "non-landslide", 1: "landslide"})
          .round(3).to_string())


if __name__ == "__main__":
    main()
