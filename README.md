# PahiroWatch: landslide risk forecasting for six districts of Bagmati Province, Nepal

Study area: **Sindhupalchok, Dolakha, Rasuwa, Nuwakot, Kavrepalanchok and
Dhading** (10,501 km², UTM 45N / EPSG:32645). Every 30 m cell gets a
landslide risk score from terrain, land cover, geology, rainfall and past
landslide records.

Scripts collect the data (steps 1–5), prepare it (6–8), train the models and
build the risk maps (9–12), make figures (13) and run an interactive
dashboard (14). Run them in order. Steps 1, 2, 3 and 5 are automatic; the BGS
files (and BIPAD, if its API doesn't respond) are downloaded by hand.
A summary of the results is at the end of this file. Shared settings
(districts, paths, class cut-offs, colours, small helpers) live in `config.py`.

**Run order (main pipeline):**
1. `boundary.py` → 2. `gee_layers.py` → 3. `osm.py` → 4. `bipad.py` →
5. `check_data.py` → 6. `features.py` → 7. `susceptibility_samples.py` →
8. `trigger_series.py` → 9. `train_susceptibility.py` → 10. `train_trigger.py` →
11. `risk_map.py` → 12. `classes_exposure.py` → 13. `figures.py` →
14. `dashboard.py` (or `run_dashboard.bat`) → 15. `live_update.py` (daily,
scheduled; or `run_live_update.bat`).
Extra tests (optional, never change the main outputs) are listed further down.

| # | Data | Source | How |
|---|------|--------|-----|
| 1 | District boundaries (6) | geoBoundaries (Nepal ADM2) | `boundary.py` |
| 2 | Elevation, slope, aspect (30 m) | Copernicus DEM GLO-30 | `gee_layers.py` |
| 2 | Land cover (30 m) | ESA WorldCover 2021 | `gee_layers.py` |
| 2 | Rainfall: yearly monsoon totals, daily values | CHIRPS | `gee_layers.py` |
| 3 | Roads, rivers, buildings, settlements, schools, clinics, hospitals | OpenStreetMap | `osm.py` |
| 4 | Dated landslide incidents | BIPAD portal | `bipad.py` or manual |
| M | Landslide inventory 1988–2018 | British Geological Survey | manual |
| M | Geology map | British Geological Survey | manual |
| 5 | Readiness report + landslide counts | — | `check_data.py` |

## One-time setup

1. Install Python 3.10+ and the packages:
   ```
   pip install -r requirements.txt
   ```
   On this PC some versions are pinned because newer builds are blocked by
   Windows Smart App Control (see comments in `requirements.txt`).
2. Set up Google Earth Engine (free for students):
   - Sign up at https://earthengine.google.com and register a noncommercial project.
   - Put your Cloud project ID in `config.py` (`GEE_PROJECT`).
   - The first run of step 2 opens a browser window to log in.

The districts are set in `config.py` (`DISTRICTS`: name → geoBoundaries
match, BIPAD match). To change the study area, edit that dictionary and rerun
from step 1. Note: Kavrepalanchok is spelled "Kabherepalanchok" in
geoBoundaries.

## Steps

**Step 1: boundaries**
```
python boundary.py
```
Writes one polygon per district with a `district` column.

**Step 2: satellite layers (Google Earth Engine)**
```
python gee_layers.py
```
This starts five export tasks. Watch them at
https://code.earthengine.google.com/tasks. When they finish, download the files
from the `pahirowatch_gee` folder in your Google Drive into `data/raw/gee/`.
The daily rainfall table is the slowest and may take an hour or more.

**Step 3: OpenStreetMap**
```
python osm.py
```
**When Overpass is down** (often): download
https://download.geofabrik.de/asia/nepal-latest.osm.pbf and run
`python osm.py --pbf path/to/nepal-latest.osm.pbf`.

**Step 4: BIPAD landslide incidents**
```
python bipad.py
```
Queries the BIPAD public API for hazard = Landslide in each district. If it
can't connect, it prints manual export steps. Save the export as
`data/raw/bipad_landslide_incidents.csv`.

**Manual: BGS landslide inventory and geology map**

Both are open (OGL) and can be downloaded without a form from the BGS
accessions service:
`https://webservices.bgs.ac.uk/accessions/download/<item>?fileName=<name>`
(landslides: item 166946; geology: item 165666).
1. Unzip the landslide files into `data/raw/bgs_landslides/`.
2. Unzip the geology files into `data/raw/bgs_geology/`.

**Step 5: check everything**
```
python check_data.py
```
Lists what's ready, counts BGS landslides per district, and checks whether
the BIPAD records have dates and locations.

## Data preparation (hybrid plan)

The project uses a hybrid model: a 30 m susceptibility map ("where", Tier 1,
trained on BGS landslides) plus a weekly rainfall trigger ("when", Tier 2,
BIPAD incidents vs CHIRPS rainfall, one series per district). A single
per-cell weekly model is not possible because BIPAD coordinates are mostly
ward centroids.

**Step 6: 30 m feature stack** (about 2 minutes; written band by band to
save memory)
```
python features.py
```
Writes `data/processed/features_30m.tif` (13 bands: elevation, slope,
eastness, northness, plan and profile curvature, 330 m relief, land cover,
geology, distance to roads/rivers, building density, mean monsoon rain
1988–2018) and `feature_legend.csv` (land cover and geology codes).
Grid: 6,356 × 3,785 cells, 11.64 million inside the study area.

**Step 7: susceptibility training samples**
```
python susceptibility_samples.py
```
Writes `data/processed/susceptibility_samples.csv`: 2,789 BGS landslides plus
3× random non-landslide cells (at least 250 m away) = 11,132 rows, with every
feature, `district`, and a 5 km `block_id` (487 blocks) for spatial
cross-validation.

**Step 8: rainfall-trigger tables**
```
python trigger_series.py
```
Writes `data/processed/trigger_weekly.csv` (4,854 district-weeks),
`district` column first: district-mean rainfall (weekly totals, wettest 1- and
3-day, 7–90-day
antecedent totals) and BIPAD incident counts matched by district.

## Modelling and maps

Run from `D:\PahiroWatch` with the project venv, e.g.
`.venv\Scripts\python -X utf8 train_susceptibility.py`
(`-X utf8` avoids crashes on Nepali names and `km²` in the Windows console).

**Step 9: susceptibility model (Tier 1, "where")** (about 2 minutes)
```
python train_susceptibility.py
```
Random Forest (500 trees, min. 5 samples per leaf, balanced) on the step 7
samples; land cover and geology one-hot encoded; x, y and year are not
predictors. Validated with spatial cross-validation (GroupKFold by 5 km
block), a no-2015 sensitivity test and leave-one-district-out. Writes
`susceptibility_30m.tif` (relative index 0–1, not a probability),
`susceptibility_cv_metrics.csv` and `susceptibility_importance.csv`.

**Step 10: rainfall trigger model (Tier 2, "when")** (seconds)
```
python train_trigger.py
```
One pooled weekly logistic regression for all districts (shared rain effect +
a 0/1 term per district); train 2011–2022, test 2023–2026. Main model
`rain_core` = this week's rain + wettest 3 days + previous 30 days.
Also scores each district and runs a leave-one-district-out transfer test.
Writes `trigger_metrics.csv`, `trigger_coefficients.csv` and
`trigger_weekly_predictions.csv` (column `p_adjusted` = weekly probability
per district with BIPAD reporting fixed at the 2025 level; used by
steps 11–12).

**Step 11: weekly risk index** (seconds)
```
python risk_map.py [DATE]
```
Risk = susceptibility × `p_adjusted` of the cell's own district for one week
(default 2026-07-13; any date is moved to its Monday). Only weeks with
observed CHIRPS rain can be mapped (to 2026-09); future weeks would need a
rainfall forecast. Writes `risk_<week>.tif`.

**Step 12: classes, exposure, BIPAD check** (seconds)
```
python classes_exposure.py [DATE]
```
Writes `susceptibility_class_30m.tif` (5 classes by share of the whole study
area, same cut-offs in every district), `risk_class_<week>.tif` (4 classes),
`class_legend.csv`, `exposure_by_class.csv` (buildings, schools,
clinics/hospitals, settlements, road km per class, for "All" and each
district) and `bipad_susceptibility_check.csv`.

**Step 13: figures**
```
python figures.py [DATE]
```
Writes five PNG figures (300 dpi) to `figures/`. Run step 12 for the same
date first.

**Step 14: interactive dashboard (for presenting)**
```
python dashboard.py          (or double-click run_dashboard.bat)
```
Opens a local Plotly Dash app at http://127.0.0.1:8050 (runs offline,
nothing is uploaded; takes ~10 s to start; map backgrounds are OpenStreetMap
tiles, so they need internet). A district selector (All / each district) at
the top controls every tab. Four cards at the top show the headline numbers
(susceptibility AUC, AUC on an unseen district, trigger PR-AUC, buildings in
the top 30 % area). Tabs:
- **Overview**: six key charts with one-line captions (season, incident rate
  by rain, incidents per year, people affected per year, rain in the days
  before a landslide, wet-ground model curve).
- **Live (daily update)**: last 7 days and next 7 days (see step 15), live
  risk-class map, trigger per district, last 26 weeks, SMAP soil moisture.
- **Weekly forecast**: pick any observed week, or set a rain scenario with
  sliders; trigger probability, risk map, exposure.
- **Where: susceptibility**: map, capture chart, predictor comparison,
  slope/elevation and land cover/geology frequency ratios, class mix,
  feature importance, leave-one-district-out test.
- **When: rainfall trigger**: written for non-specialists ("danger score",
  "skill" = PR-AUC); test-year score lines, warning trade-off, lift by score
  group, skill per district, method comparison, which rain matters most.
  Charts already on Overview are not repeated here.
- **Exposure & validation**: exposure per class and district, BIPAD check,
  ten deadliest incidents vs trigger level.
- **Data sources**: two full-width tables (data used to build the models;
  data fetched every morning for the live update).

Chart style: no toolbar, no grid lines, no dashed reference lines, no
drag/zoom (only the three OSM maps zoom and pan); hover tooltips kept.
`--tab live` (or `forecast`, `where`, `when`, `exposure`, `data`) opens on
another tab. Stop with Ctrl+C.

**Step 15: live daily update (added 2026-12-09)**
```
python live_update.py        (or run_live_update.bat)
```
Runs by itself every day at **6:00 AM** (Windows Task Scheduler task
"PahiroWatch live update", wakes the PC, runs late if the PC was off; was
4:00 AM until 2026-12-21). Writes only to `data/live/`; the main outputs are
never changed. Takes about 3 minutes; log in `data/live/live_update.log`.
- Fetches from Google Earth Engine (direct `getInfo`, no Drive; 10-day
  chunks, retries on HTTP 429): NASA **IMERG V07** daily district rain
  (`NASA/GPM_L3/IMERG_V07`, from 2026-11-01), NASA **SMAP L4** daily soil
  moisture (`NASA/SMAP/SPL4SMGP/008`, from 2026-01-01, display only) and the
  newest complete 00 UTC **NOAA GFS** run (`NOAA/GFS0P25`). Also fetches new
  BIPAD incidents.
- IMERG is used because CHIRPS in Earth Engine stops at 2026-09-30. The live
  trigger model is rain_core + district + year refitted on
  `trigger_weekly_imerg.csv` (year fixed at 2025); live cut-off for Elevated
  = 67th percentile = 0.173. The IMERG model is a little weaker (test ROC
  0.815 vs 0.834 with CHIRPS).
- **Nowcast:** a rolling 7-day window ending on the newest usable IMERG day
  (usually 1–2 days old). A day counts as usable with at least 36 half-hourly
  images (some IMERG days in Earth Engine stay incomplete).
- **Outlook:** next 7 days from GFS (forecast hours 30–192 = run day +1…+7),
  with the prior 30 days from IMERG (gap days filled with that day's own GFS
  hours 6–24). The outlook has not been validated with the IMERG model. The
  ~2 days between the nowcast end and the outlook start are covered by
  neither.
- Outputs: `latest_status.csv`, `rolling_7d_live.csv`, `gfs_runs_live.csv`,
  `outlook_live.csv`, `trigger_predictions_live.csv`,
  `trigger_weekly_imerg_live.csv`, `imerg_daily_live.csv`,
  `smap_daily_live.csv`, `bipad_incidents_live.csv`, `risk_now_live.tif`,
  `risk_class_now_live.tif`, `risk_class_outlook_live.tif` (fixed names,
  rewritten every run). Older `risk_<week>_live.tif` files are left in place.
- The dashboard re-reads `data/live/` when `latest_status.csv` changes
  (checked every 30 min).
- If `pyproj` is blocked by Smart App Control, `config.read_boundary()` falls
  back to GDAL (same result).

To run it by hand (e.g. before a presentation): `cd D:\PahiroWatch`, then
`.\run_live_update.bat`.

**Extra test: soil and wetness variants (optional, 2026-11-23)**

Separate scripts; they never change the main outputs (all new files end in
`_soil`). The main models were kept (see results below).
```
python gee_soil.py                    3 GEE exports → Drive folder PahiroWatch_soil
                                          (download by hand to data/raw/gee_soil/)
python soil_features.py               17-band stack features_30m_soil.tif (~11 min; deleted
                                          after use to save 1 GB, rerun to rebuild)
python susceptibility_samples_soil.py same sample rows + clay, sand, bulk density, TWI
python soil_moisture_weekly.py        weekly table + ERA5-Land soil moisture
python train_susceptibility_soil.py   Tier 1: current 13 / 13 + TWI / all 17 (~5 min)
python train_trigger_soil.py          Tier 2 variants a-c + soil_comparison.csv
```

**Extra test, round 2: earthquake, faults, forest loss, road type, IMERG,
forecast (optional, 2026-11-25)**

Same approach as the soil test; new files end in `_quake`, `_imerg` or
`_forecast`. The main models were kept (see results below).
```
python gee_round2.py                    GEE exports → Drive folder PahiroWatch_round2:
                                            Hansen loss year, IMERG daily (4 CSVs),
                                            GFS Sunday runs (download to data/raw/gee_round2/)
python hazard_downloads.py              USGS ShakeMaps (2 events) + GEM active faults
python quake_features.py                19-band stack features_30m_quake.tif (~9 min; deleted
                                            after use to save 1.2 GB, rerun to rebuild)
python susceptibility_samples_quake.py  same sample rows + 6 new columns
python imerg_weekly.py                  weekly table from IMERG
python gfs_forecast_weekly.py           GFS forecast inputs for the test weeks
python train_susceptibility_quake.py [variants]   Tier 1 a-d (+ no-2015 runs; ~1 min each)
python train_trigger_round2.py          Tier 2 e-f + features_comparison_round2.csv
```

**Extra test: timed landslide records (optional, 2026-11-25)**

Checks the models against landslides with a known failure window instead of
BIPAD ward centres. New files end in `_timed` (plus `landslides_timed.gpkg`,
`chirps_daily_timed.csv`, `timed_landslide_tests.csv`). Nothing is retrained.
Raw downloads (no login): NGDC 166966 polygons →
`data/raw/bgs_polygons_166966/`, Zenodo 7970874 →
`data/raw/burrows_s1_timing/`.
```
python timed_landslides.py   join Sentinel-1 timing to polygons → landslides_timed.gpkg
python chirps_at_timed.py   CHIRPS daily at each slide pixel (direct GEE pull, ~1 min)
python timed_tests.py        Tests A-C → timed_landslide_tests.csv (~2 min)
python timed_figure.py      figures/fig_rain_failure_vs_control_timed.png
```

**Extra test: robustness checks (optional, 2026-11-26)**

Tests weaknesses found in a project review. Imports the functions of 09 and
10 unchanged; nothing is retrained or overwritten. New files end in `_robust`.
```
python robustness_tests.py   Tier 1 CV variants, uniform-area capture, Tier 2 block bootstrap + calibration (~4 min)
python robustness_tests_2.py larger CV blocks, duplicates, flat aspect, class cut-offs, partial week, one row per week (~3 min)
```

**Extra test: SMAP satellite soil moisture (optional, 2026-12)**

Tests whether NASA SMAP L4 soil moisture improves the weekly trigger model.
New files end in `_smap`. Nothing in the main outputs changes.
```
python smap_history.py       SMAP L4 daily per district from 2015-03-31 → data/raw/gee_soil/smap_l4_daily.csv
python train_trigger_smap.py train 2015–22, test 2023–26 → *_smap.csv, smap_comparison.csv
```

## Folder layout

```
data/
  raw/
    gee/                 terrain, land cover and rainfall exports
    gee_soil/            SoilGrids, TWI, ERA5-Land soil moisture (soil test)
    gee_round2/          Hansen loss year, IMERG daily, GFS 6-hour (round 2)
    usgs_shakemap/, gem_faults/   ShakeMap grids, GEM faults (round 2)
    bgs_polygons_166966/ Jones et al. polygons, NGDC 166966 (timed test)
    burrows_s1_timing/   Zenodo 7970874 timing CSVs + polygons (timed test)
    bgs_landslides/      BGS monsoon landslide inventory
    bgs_geology/         BGS geology map
    bipad_landslide_incidents.csv
  processed/
    district_boundary.gpkg   6 districts
    osm_features.gpkg    roads, rivers, buildings, settlements, facilities
    features_30m.tif     13-band 30 m predictor stack (step 6)
    feature_legend.csv   land cover / geology codes
    susceptibility_samples.csv   Tier 1 training table (step 7)
    trigger_weekly.csv   Tier 2 table (step 8)
    susceptibility_30m.tif, susceptibility_cv_metrics.csv,
      susceptibility_importance.csv            step 9
    trigger_metrics.csv, trigger_coefficients.csv,
      trigger_weekly_predictions.csv           step 10
    risk_<week>.tif                            step 11
    susceptibility_class_30m.tif, risk_class_<week>.tif, class_legend.csv,
      exposure_by_class.csv, bipad_susceptibility_check.csv   step 12
    *_soil.csv, soil_comparison.csv            soil test
    *_quake.*, *_imerg.csv, *_forecast.csv,
      features_comparison_round2.csv           round-2 test
    *_timed.*, landslides_timed.gpkg, timed_landslide_tests.csv   timed test
    robustness*_robust.csv                     robustness tests
    *_smap.csv, smap_comparison.csv            SMAP test
  live/                  daily live update outputs (step 15) + live_update.log
figures/
  fig1_susceptibility_classes.png ... fig5_bipad_check.png    step 13
  fig_rain_failure_vs_control_timed.png                        timed_figure.py
```

## Data in the study area

| District | Area km² | BGS landslides | BIPAD incidents | Incident weeks |
|---|---|---|---|---|
| Sindhupalchok | 2,501 | 810 | 147 | 92 |
| Dolakha | 2,230 | 485 | 99 | 64 |
| Rasuwa | 1,412 | 440 | 99 | 65 |
| Nuwakot | 1,169 | 345 | 155 | 83 |
| Kavrepalanchok | 1,363 | 305 | 139 | 53 |
| Dhading | 1,827 | 404 | 153 | 80 |
| **Total** | **10,501** | **2,789** | **792** | **437** |

OSM (Geofabrik extract, 2026-11-19): 55,117 roads, 4,705 rivers/streams,
643,022 buildings, 1,963 settlements, 3,077 facilities. CHIRPS: 383 points,
daily 2011-01-01 → 2026-09-30.

## Results summary (run of 2026-11-20)

**Susceptibility model (step 9)**, 2,789 BGS landslides + 8,343 random cells:
- Spatial cross-validation AUC **0.869 ± 0.014** (random split 0.878, shown
  only to illustrate how optimistic a non-spatial split is).
- Without the 2015 landslides (Gorkha earthquake year): AUC 0.863.
- Leave one district out (train on 5, test on the 6th): AUC **0.858 ± 0.034**
  (Kavrepalanchok 0.813, Dhading 0.830, Dolakha 0.850, Nuwakot 0.868,
  Sindhupalchok 0.869, Rasuwa 0.919).
- The 10 / 20 / 30 % most susceptible area holds 62 / 79 / 86 % of
  held-out landslides.
- Most important predictors (AUC drop when shuffled): northness 0.094,
  elevation 0.058, eastness 0.022, slope 0.018; then local relief, distance
  to river and land cover (~0.015 each). Geology and building density add
  almost nothing.

**Rainfall trigger model (step 10)**, test weeks 2023–2026 (205 of 1,176
district-weeks with an incident; random-guess PR-AUC 0.17):

| Model | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|
| Monsoon months only (no rain) | 0.78 | 0.36 | 0.40 | 0.82 |
| **rain_core + district** (main) | 0.83 | 0.50 | 0.60 | 0.34 |
| rain_core, no district term | 0.83 | 0.50 | 0.54 | 0.40 |
| rain_core + year | 0.84 | 0.54 | 0.42 | 0.79 |
| all 9 rain features | 0.83 | 0.48 | 0.55 | 0.32 |
| all 9 rain features + year | 0.83 | 0.52 | 0.40 | 0.78 |

- Per district (pooled model, PR-AUC): Sindhupalchok 0.61, Kavrepalanchok
  0.54, Nuwakot 0.53, Dolakha 0.50, Dhading 0.47, Rasuwa 0.40. A model trained
  without a district scores almost the same on it, so the rain–landslide
  relationship is shared and the district term adds very little.
- Odds of an incident week per standard deviation more rain: previous
  30 days ×2.4, weekly total ×2.2, wettest 3 days ×1.2.
- `rain_core` was chosen as main model for simplicity (the 9 rain features
  overlap and their coefficients change sign).
- Recall is low without `year` because BIPAD reports more incidents in
  recent years. `p_adjusted` fixes reporting at the 2025 level (last
  complete year): its 2025 mean is 0.171 vs an observed rate of 0.173.
- Trigger level for risk classes: district-weeks with `p_adjusted` ≥ 0.219
  (top third) are "Elevated": 23.1 % of them had an incident vs 2.1 % of the
  other weeks.

**Example week 2026-07-13**: all six districts Elevated (`p_adjusted`
0.45–0.63); 26 BIPAD incidents that week; 1,048 km² in the Very high risk
class.

**Exposure (OSM), per susceptibility class, whole study area:**

| Class | Area km² | Buildings | Schools | Clinics + hospitals | Road km |
|---|---|---|---|---|---|
| Very low | 4,190 | 110,772 | 273 | 16 | 3,159 |
| Low | 3,143 | 319,803 | 1,292 | 82 | 7,431 |
| Moderate | 1,048 | 124,587 | 706 | 50 | 2,854 |
| High | 1,048 | 69,225 | 496 | 24 | 2,044 |
| Very high | 1,048 | 18,424 | 90 | 1 | 1,063 |

About 212,000 buildings, 1,292 schools and 75 clinics/hospitals sit in the
top three classes (30 % of the area). Per district, see
`exposure_by_class.csv`.

**BIPAD check (step 12):** of the 774 incidents inside the study area, 31 %
fall in High/Very high (20 % of the area). Counting each of the 188 distinct
locations once, 26 % are High/Very high and the median susceptibility
percentile is 62 % (50 % = random).
Varies strongly by district (median: Sindhupalchok 97 %, Rasuwa 12 %), mostly
because many incidents share one ward-centroid coordinate: weak support only.

**Extra test: soil and wetness data (2026-11-23, `soil_comparison.csv`).**
Same samples, splits and settings as the main models; re-running the main
models inside the new scripts reproduces 0.869 and 0.833 exactly.
- Tier 1: adding clay, sand, bulk density (SoilGrids 0–30 cm) and TWI (MERIT
  Hydro) gives spatial-CV AUC 0.870 ± 0.015 (vs 0.869), 13 + TWI 0.869;
  leave-one-district-out 0.861 vs 0.858; capture rates unchanged. Soil layers
  largely repeat elevation (sand r = 0.83 with elevation); TWI adds nothing.
- Tier 2: ERA5-Land root-zone soil moisture the day before each week
  (r = 0.77 with prior-30-day rain). Test 2023–26, ROC-AUC / PR-AUC:
  a) rain_core + soil moisture 0.832 / 0.520; b) soil moisture instead of
  prior-30-day rain 0.832 / 0.512; c) soil moisture + district only
  0.795 / 0.462 (vs rain_core 0.833 / 0.501). Bootstrap 95 % interval for a)'s
  PR-AUC gain: −0.003 to +0.047, so not significant.
- Verdict: no clear gain for "where" or "when"; main models unchanged.

**Extra test, round 2 (2026-11-25, `features_comparison_round2.csv`).**
Same samples, splits and settings; re-runs reproduce 0.869 and 0.833 exactly;
variants a–f fixed in advance.
- Tier 1, spatial-CV AUC (mean per-fold change vs current 0.869): a) + 2015
  shaking (USGS ShakeMap PGA) + distance to GEM active fault 0.871 (+0.002);
  b) + forest loss 2001–2014 (Hansen; 0/1 and 300 m density) 0.871 (+0.001);
  c) + distance to major and to minor roads 0.870 (+0.001); d) all 0.873
  (+0.003). Leave-one-district-out stays 0.857–0.861. Without the 2015
  landslides a)'s gain vanishes (0.864 vs 0.863): shaking explains mainly the
  earthquake-year slides, not monsoon slides. No fault crosses the area
  (nearest 24–85 km away). Forest loss in landslide cells is mostly the scar
  itself (33 of 37 dated cases lost forest in or after the landslide year).
- Tier 2: e) rain_core from GPM IMERG instead of CHIRPS, on the 4,848
  district-weeks both cover: test ROC-AUC 0.815 vs 0.834, PR-AUC 0.470 vs 0.502
  (bootstrap ROC change −0.037 to −0.002); IMERG annual totals jump in 2017.
  f) the existing model with GFS forecast rain for the week (Sunday 00 UTC run)
  and observed prior-30-day rain: ROC-AUC 0.830 vs 0.833, PR-AUC 0.478 vs 0.501
  (bootstrap intervals include 0), but GFS's wet bias doubles the alerts (227 vs
  115; recall 0.55, precision 0.50).
- Verdict: a), c), e) do not help; b) and d) help a little at most, inside the
  uncertainty (b partly leaks scars); f) shows the model keeps most of its skill
  on forecast rain but would need a forecast-specific threshold. Main models
  unchanged.

**Extra test: timed landslide records (2026-11-25,
`timed_landslide_tests.csv`).** Our BGS file (NGDC 166946) is the point
version of the Jones et al. (2021) inventory; its Landsat image dates bracket
a whole monsoon (208–512 days), so they only give the year. Burrows et al.
timed individual landslides with Sentinel-1 (window = time between two
images): 138 inside the six districts (2015: 93, 2017: 20, 2018: 18, 2019: 7;
median window 12 days, 99 ≤ 14 days); none of the "west-extension"
landslides lies in the area. Tests and settings were fixed before running;
nothing was retrained or tuned.
- A) Rain at the slide's own CHIRPS pixel, failure weeks vs the other
  June–September weeks of the same year at the same place (case-crossover;
  98 landslides, windows ≤ 14 days, 244 failure / 1,485 control weeks;
  bootstrap over landslides). ROC-AUC: this week's rain 0.55 (95 % CI
  0.51–0.58), wettest 3 days 0.57 (0.53–0.60), prior 30 days 0.48
  (0.42–0.54), existing model score 0.54 (0.50–0.58). All windows (137): 0.57,
  0.57, 0.57, 0.60. Failure weeks are only slightly wetter than other monsoon
  weeks at the same place (median 68 vs 65 mm this week).
- B) Consistency check only (2015–2019 are in the Tier 2 training period):
  monsoon district-weeks with a timed landslide were rated Elevated 93 % of the
  time (other monsoon weeks 81 %); for BIPAD incident weeks of the same years
  97 % vs 81 %.
- C) Independent Tier 1 test: 118 Burrows 2019 polygons in the area, 27 within
  250 m of a training landslide removed, 91 used (crest = highest DEM cell).
  Top 10 / 20 / 30 % of the map area holds 29 / 48 / 71 % of them (spatial CV:
  62 / 79 / 86 %); AUC vs 10,000 random cells 0.77 (0.73–0.80; spatial CV
  0.869); median percentile 80 %.
- Verdict: at the scale of one CHIRPS pixel and one week, rain does not
  clearly peak in the failure week inside a monsoon; the weekly model's skill
  is mostly "monsoon vs not" plus wet vs dry spells at district level. The
  susceptibility map ranks unseen 2019 landslides well above chance, but
  clearly below the cross-validation numbers. Limits: only four monsoons,
  2015–2019 overlap the training periods (except Test C), many landslides
  share one window and pixel (53 distinct windows), and a 12-day window spans
  2–3 weeks.

**Extra test: robustness checks (2026-11-26, `*_robust.csv`).** Main models
unchanged; reruns reproduce 0.869 (Tier 1) and 0.833 / 0.501 (Tier 2) exactly.
- Tier 1, spatial CV AUC (same folds, RF and seed as step 9): main 0.869;
  without samples above 4,500 m or on snow/ice/moss 0.855; without northness
  0.841; without northness and eastness 0.826; without land cover 0.863;
  without road distance and building density 0.869. The map's skill does
  not depend on easy high-mountain cells or on the 2026 OSM layers. Land
  cover adds little, so possible scar leakage has a small effect. Aspect
  carries real weight: a model without it still reaches 0.826, but how
  much of the aspect signal is mapping bias cannot be tested with these data.
- Capture rate with an unbiased area stand-in (20,000 uniform random cells,
  no 250 m buffer): top 10 / 20 / 30 % of area holds 57 / 78 / 85 % of
  held-out landslides (main method 62 / 79 / 86 %).
- Tier 2, 95 % intervals by block bootstrap (whole calendar weeks, all six
  districts together, 4-week moving blocks, 2,000 resamples): rain_core
  ROC 0.833 (0.780–0.873), PR-AUC 0.501 (0.365–0.636); naive district-week
  intervals were narrower (0.800–0.864, 0.433–0.581). Gain over the
  monsoon-only baseline stays clearly positive: ROC +0.054 (+0.026…+0.083),
  PR-AUC +0.143 (+0.077…+0.226).
- Out-of-sample calibration (unweighted rain_core + year, trained on
  2011–2022, year fixed at 2022, scored on 2023–2026): mean probability 0.092
  vs observed 0.174; Brier 0.121 vs 0.156 for a constant train rate. Ranking
  is good (top decile 0.35 predicted vs 0.58 observed, bottom 0.001 vs 0.025)
  but probabilities are about half the observed rate, because reporting rose
  after 2022. p_adjusted (year 2025, fitted on all weeks) corrects this
  in-sample but cannot be tested out of sample.
- Second set (`robustness_tests_2.py`, `robustness2_*_robust.csv`):
  spatial CV with 10 km / 20 km blocks 0.868 / 0.866; one landslide per 30 m
  cell (17 removed) 0.869; aspect set to 0 on 9 flat samples (slope < 1°,
  none a landslide) 0.869. Trigger without the partial last week
  (2026-09-28, 3 days of rain): ROC 0.834, PR-AUC 0.502. One row per calendar
  week (any incident in any district, highest district score; 84 of 196 test
  weeks, 2.4 districts per incident week): ROC 0.833 (0.744–0.904) vs
  monsoon-only 0.766, gain +0.024…+0.115.
- Class cut-offs (frequency ratio = held-out landslide share / area share,
  area from uniform cells): Very low 0.08, Low 0.39, **Moderate 0.76**, High
  2.0, Very high 5.7. The Moderate class has fewer landslides than an average
  cell; only High and Very high are above average. A 50/25/15/10 % split
  would give ratios 0.11 / 0.49 / 1.67 / 5.75. Classes were not changed.

**Extra test: SMAP soil moisture (2026-12, `*_smap.csv`).** SMAP measures
the natural L-band microwave emission of the soil (about 1.4 GHz; wet soil
emits less); Level 4 combines it with a land model (surface 0–5 cm, root
zone 0–100 cm, 9 km, 3-hourly). SMAP starts 2015-03-31, so all variants were
trained on 2015–2022 and tested on 2023–2026: rain_core PR-AUC 0.499;
rain_core + SMAP 0.483 (change −0.015, 95 % CI −0.036…+0.004); SMAP only
0.374; rain_core + ERA5-Land 0.507. SMAP root-zone moisture correlates 0.79
with prior-30-day rain, so it adds little new information. Verdict: no
gain; the main model stays rain-only. SMAP is still fetched daily and shown
on the dashboard Live tab for information.

**Live system status example (run of 2026-12-21):** nowcast window
2026-12-12…12-18, outlook 2026-12-21…12-27, all six districts Low
(p 0.001–0.003); newest BIPAD incident 2026-10-31.

## Limitations

- Susceptibility and risk maps are **relative indices**, not probabilities
  (training used 1 landslide per 3 random cells).
- Aspect and elevation dominate the model. This fits monsoon exposure, but
  may partly reflect how BGS mapped landslides from imagery (shaded north
  slopes, high snowy areas with few mapped landslides).
- BIPAD locations are mostly ward centroids and reporting increases
  strongly over time.
- CHIRPS underestimates rainfall in high mountains; relative patterns matter
  more than absolute millimetres.
- OSM layers are clipped to the study area, so distances to roads and rivers
  are slightly overestimated near the outer boundary. OSM has no health posts
  (tagged `healthcare=*` in Nepal), so health exposure is undercounted.
- The trigger model works per district: the same weekly probability applies
  to every cell of a district. The weekly risk index (susceptibility ×
  p_adjusted) is therefore **not a per-cell probability of failure**: inside
  one district it ranks cells exactly like the susceptibility map, and the
  week only changes its level. Read it as "susceptibility, weighted by how
  likely the district is to report a landslide this week".
- The trigger model uses rain already observed in the week (a nowcast). With
  GFS forecast rain (round 2) ranking skill is similar but alerts are less
  precise.
- BIPAD casualty figures (dashboard "people affected") count only incidents
  BIPAD filed under hazard = Landslide in the six districts. Floods, glacial
  lake outbursts, the 2015 earthquake and mixed events are filed under other
  hazards, so the real disaster toll is much higher.
- Live system: the IMERG-based model is slightly weaker than the CHIRPS
  model; the GFS outlook is not validated with it; the live run depends on
  this PC being on (a server would be needed for real operation).
- The BGS 2015 landslides include the Gorkha earthquake year (co-seismic plus
  monsoon); a run without them gives AUC 0.863.

## Project rules

- File formats: **GeoTIFF for rasters, GeoPackage for vectors, CSV for
  tables.** Don't change the data plan, folder structure or file formats
  without agreement.
- Never make up data or create placeholder files. If something can't be
  downloaded or done, say so.
- Nothing is uploaded anywhere, with these agreed exceptions: the project
  documentation artifact (https://claude.ai/artifact/JGDxJHxj7WGtazFqcnQP2E),
  the beginner teaching guide (https://claude.ai/artifact/2Hc4J8TNwZ1oxhWS3yxUhR)
  and the presentation prep doc (https://claude.ai/artifact/4N9kfX1Ur7yWHoATvTvHkv).
  The code and docs are in a **local** git repository with no remote (data,
  `.venv` and large files are ignored); never push.
- Extra tests never overwrite main outputs; their files carry a suffix
  (`_soil`, `_quake`, `_imerg`, `_forecast`, `_timed`, `_robust`, `_smap`).
- Instructions for manual steps are written as clear, numbered steps.

## Environment and running notes

- Windows 11, Python 3.11, project venv `D:\PahiroWatch\.venv`. Run scripts
  with `.venv\Scripts\python <script>.py` and set `PYTHONIOENCODING=utf-8`
  (or use `python -X utf8`): the console is cp1252 and Nepali names or `km²`
  otherwise crash prints.
- **Windows Smart App Control** blocks DLLs from very new wheels
  ("DLL load failed … An Application Control policy has blocked this file").
  Pinned workarounds in `requirements.txt`, e.g. `pandas<3`,
  `rasterio==1.4.3`. After installing any compiled package, test the import;
  if blocked, use the previous release and pin it. Smart App Control cannot
  be switched back on once off, so do not switch it off.
- `pyproj` was blocked on 2026-12-09; `config.read_boundary()` falls back to
  GDAL. If `pyogrio` once fails with "GDAL DLL could not be found", rerun; it
  has happened when the PC was low on memory.
- The PC has ~16 GB RAM but is often low on free memory; long background
  jobs have been killed. Prefer foreground runs under 10 minutes.
- Google Earth Engine: project ID `pahirowatch` (noncommercial, already
  authenticated). Drive exports go to folder `pahirowatch_gee` (soil test:
  `PahiroWatch_soil`, round 2: `PahiroWatch_round2`) and are downloaded by
  hand. If re-authentication is ever needed: Windows truncates the OAuth URL
  at `&`, so open it via a local HTML redirect page.
- The Overpass API is often down: `osm.py --pbf <nepal-latest.osm.pbf>`
  builds the OSM layers from a Geofabrik extract instead. The 2026-11-19
  extract used here was not kept; a new one would not match exactly.
- BGS files were downloaded by hand via the BGS accessions API (no form,
  OGL): `https://webservices.bgs.ac.uk/accessions/download/<item>?fileName=<name>`
  (landslides item 166946, geology item 165666). The landslide text file has a
  title line (`skiprows=1`, `encoding="latin-1"`); `POINT_X/POINT_Y` are UTM
  45N (not stated in the file; checked by location).
- BIPAD's 792 incidents have few distinct coordinates (mostly ward or
  municipality centres), which is why the trigger works per district, not
  per cell.
- Headless screenshots of the dashboard need a long virtual-time budget
  (~120 s) or the charts show empty axes.
- Backups: `C:\Users\LOQ\Documents\PahiroWatch_backup_2026-11-19.zip` and
  `…_2026-11-23.zip` (C: and D: are the same physical disk: copy them off
  this PC). Neither includes the later extra tests or the live update.
- Original toolkit copy: `~/Downloads/pahirowatch_data/` (untouched).

## Project history

| Date | Step |
|---|---|
| 2026-11-17 – 11-19 | Data collected; Sindhupalchok-only version built (later archived and then deleted) |
| 2026-11-18 | Hybrid plan chosen: Tier 1 "where" (Random Forest on BGS) + Tier 2 "when" (weekly rain trigger on BIPAD); main trigger model = rain_core; p_adjusted with year fixed at 2025 |
| 2026-11-19 – 11-23 | Extended to six districts; README, report, figures, dashboard |
| 2026-11-23 | Extra test: soil and wetness (no gain) |
| 2026-11-25 | Extra tests: round 2 (earthquake, forest loss, road type, IMERG, GFS) and timed landslides |
| 2026-11-26 | Robustness tests; project cleaned (only files needed to run kept; Word reports removed, still in git history) |
| 2026-11-27 | Scripts renamed without number prefixes; run order kept in this README |
| 2026-12-09 – 12-15 | Live daily update (IMERG, SMAP, GFS, BIPAD); rolling 7-day nowcast + 7-day outlook |
| 2026-12-10 – 12-11 | Dashboard: Overview tab, insight charts, OSM map tiles, restyle, zoomable maps |
| 2026-12 | Extra test: SMAP soil moisture (no gain) |
| 2026-12-21 | Live update moved to 6:00 AM; dashboard simplified for a general audience (duplicate charts removed, reference lines removed, plain-language When tab, Data sources tab, shorter top cards); `CLAUDE.md` merged into this README and removed |

## Licences and citations

- Data licences: CHIRPS (public domain), Copernicus DEM and ESA WorldCover
  (free with attribution), OpenStreetMap (ODbL), geoBoundaries (CC BY 4.0),
  BGS (Open Government Licence). Check the BIPAD terms on its portal.
- Timed-landslide test data, citations required:
  - Jones, J. N., Boulton, S. J., Stokes, M., Bennett, G. L. & Whitworth,
    M. R. Z. (2021). 30-year record of Himalaya mass-wasting reveals landscape
    perturbations by extreme events. *Nature Communications* 12, 6701.
    https://doi.org/10.1038/s41467-021-26964-8
  - Polygon inventory of 12,920 Asia Summer Monsoon (ASM) triggered landslides
    in Nepal (NGDC accession 166966) and Attribute point inventory of 12,838
    ASM triggered landslides in Nepal (NGDC accession 166946), NERC grant
    NE/L002582/1, British Geological Survey National Geoscience Data Centre.
    Open Government Licence: "Contains data supplied by UKRI."
  - Burrows, K., Marc, O. & Andermann, C. (2023). Monsoon triggered landslides
    in Nepal timed with Sentinel-1 for 2015, 2017, 2018 and 2019 [data set].
    Zenodo. https://doi.org/10.5281/zenodo.7970874 (CC BY 4.0).
  - Burrows, K., Marc, O. & Remy, D. (2022). Using Sentinel-1 radar amplitude
    time series to constrain the timings of individual landslides: a step
    towards understanding the controls on monsoon-triggered landsliding.
    *Natural Hazards and Earth System Sciences* 22, 2637–2653.
    https://doi.org/10.5194/nhess-22-2637-2022
