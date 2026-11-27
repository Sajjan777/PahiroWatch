# PahiroWatch — project context for Claude

Capstone ML project: **location-specific landslide risk forecasting for six
districts of Bagmati Province, Nepal** (Sindhupalchok, Dolakha, Rasuwa,
Nuwakot, Kavrepalanchok, Dhading), scoring risk for every 30 m cell from
terrain, land cover, geology, rainfall and past landslide records.

Status (2026-11-26): **six-district version DONE: data, models, maps,
figures, dashboard, README, extra tests.** Project was CLEANED 2026-11-26
(user: "only keep what is needed to run"): see "Cleanup 2026-11-26" at the
end. Notes further down that mention reports, docs HTML, the Sindhupalchok
archive, the monthly table or the climatology raster are history; those
files are gone. Remaining for the user: copy a backup off this PC.

## Working rules (from the user)

- Don't change the data plan, folder structure, or file formats without
  asking: **GeoTIFF for rasters, GeoPackage for vectors, CSV for tables.**
- Fix bugs in scripts directly, but explain each change briefly.
- Never make up data or create placeholder files. If something can't be
  downloaded or done, say so.
- Don't commit or upload anything anywhere. (One exception the user asked
  for, 2026-11-23: project documentation published as a claude.ai artifact,
  shared with the user's org (v10, 2026-11-26),
  https://claude.ai/artifact/JGDxJHxj7WGtazFqcnQP2E. Its local source HTML
  was deleted in the 2026-11-26 cleanup; to update it, read the artifact
  first and publish to its url. Nothing else is uploaded.)
  Second exception (user OK 2026-11-26): a LOCAL git repo for code + docs
  only (data, .venv, cache, large binaries ignored); no remote, never push.
- The user asks for clear, numbered step-by-step instructions whenever they
  have to do something manually.

## Chosen model plan: HYBRID

- **Tier 1, "where":** 30 m susceptibility map trained on BGS landslide points
  (static predictors).
- **Tier 2, "when":** weekly/monthly rainfall trigger trained on BIPAD
  incident dates vs CHIRPS daily rainfall (district level).
- Final risk = combine susceptibility (per cell) with trigger probability
  (per week). Not a pure per-cell weekly model: BIPAD's 147 incidents have only
  37 distinct coordinates (mostly ward centroids), too thin for that.

## Environment (Windows 11)

- Project venv: `D:\PahiroWatch\.venv` (Python 3.11). Run scripts with
  `.venv\Scripts\python <script>.py`. Set `PYTHONIOENCODING=utf-8` (or use
  `python -X utf8`) — the console is cp1252 and Nepali names/`km²` crash prints.
- **Windows Smart App Control blocks DLLs from very new wheels**
  (`ImportError: DLL load failed ... An Application Control policy has blocked
  this file`). Pinned workarounds: `pandas<3` (2.3.3 works, 3.1.1 blocked),
  `rasterio==1.4.3` (1.4.4 blocked). After installing any compiled package
  (e.g. scikit-learn, lightgbm), test the import; if blocked, use the previous
  release and pin it in requirements.txt with a comment.
  Do not tell the user to switch SAC off (it can't be turned back on).
- PC has ~16 GB RAM but is often low on free memory; long background jobs have
  been killed. Prefer foreground runs under 10 min or split work.
- Google Earth Engine: project ID `pahirowatch`, already authenticated and
  registered (noncommercial). Exports go to Drive folder `pahirowatch_gee`.
  Windows auto-open truncates OAuth URLs at `&`; if re-auth is ever needed,
  open the URL via a local HTML redirect page.
- Overpass API is frequently down. `osm.py --pbf <nepal-latest.osm.pbf>`
  builds OSM layers from the Geofabrik extract instead.

## Pipeline (run in order from `D:\PahiroWatch`)

| Script | Does | Output |
|---|---|---|
| `config.py` | shared settings (district, CRS EPSG:32645, dates, paths, GEE project) | — |
| `boundary.py` | geoBoundaries ADM2 → Sindhupalchok (2,501 km²) | `data/processed/district_boundary.gpkg` |
| `gee_layers.py` | starts 5 GEE exports (DEM `COPERNICUS/DEM/GLO30_2024_1`, WorldCover v200, CHIRPS) | Drive → `data/raw/gee/` (manual download) |
| `osm.py` | OSM roads/rivers/buildings/settlements/facilities (Overpass w/ retry+mirrors, or `--pbf FILE`; optional layer names as args) | `data/processed/osm_features.gpkg` |
| `bipad.py` | BIPAD public API, hazard=17 (Landslide), district=24 | `data/raw/bipad_landslide_incidents.csv` |
| `check_data.py` | readiness report, BGS count in district, tier suggestion | console |
| `features.py` | 13-band 30 m predictor stack | `data/processed/features_30m.tif`, `feature_legend.csv` |
| `susceptibility_samples.py` | Tier 1 training table | `data/processed/susceptibility_samples.csv` |
| `trigger_series.py` | Tier 2 weekly table | `data/processed/trigger_weekly.csv` |
| `train_susceptibility.py` | Tier 1 Random Forest, spatial CV (GroupKFold by block), permutation importance, map (~1 min) | `data/processed/susceptibility_30m.tif`, `susceptibility_cv_metrics.csv`, `susceptibility_importance.csv` |
| `train_trigger.py` | Tier 2 weekly logistic, time split 2011–22 / 2023–26, 5 variants (seconds) | `data/processed/trigger_metrics.csv`, `trigger_coefficients.csv`, `trigger_weekly_predictions.csv` |
| `risk_map.py [DATE]` | risk = susceptibility × `p_adjusted` for one week (default 2026-07-13; only weeks with observed rain) | `data/processed/risk_<week_start>.tif` |
| `classes_exposure.py [DATE]` | 5 susceptibility classes (area shares 40/30/10/10/10 %), weekly risk class (trigger Elevated if p_adjusted ≥ 67th pct = 0.259), OSM exposure, BIPAD check | `susceptibility_class_30m.tif`, `risk_class_<week>.tif`, `class_legend.csv`, `exposure_by_class.csv`, `bipad_susceptibility_check.csv` |
| `figures.py [DATE]` | 5 report PNGs (300 dpi), needs matplotlib 3.11.2 | `figures/fig1…fig5*.png` |
| `dashboard.py [--tab X]` / `run_dashboard.bat` | local Dash app http://127.0.0.1:8050 (dash 4.5.0, plotly 7.1.0); 5 tabs; observed-week or rain-scenario mode (refits step 10 rain_core+year model via importlib, matches p_adjusted exactly); maps at 120 m | none (reads outputs) |

BGS files were downloaded manually via the BGS accessions API (no form, OGL):
`https://webservices.bgs.ac.uk/accessions/download/<item>?fileName=<name>`
(landslides item 166946, geology item 165666).

## Data inventory (all present and checked)

- **Boundary:** Sindhupalchok, 2,501 km², EPSG:4326 in the GPKG.
- **GEE (`data/raw/gee/`)**, all EPSG:32645:
  - `terrain_30m.tif`: elevation/slope/aspect, 2024×2181, NaN outside district.
    Elevation 618–6,661 m, mean slope 29.7°.
  - `landcover_30m.tif`: WorldCover codes (mode-resampled to 30 m).
    **0 = outside district, nodata tag not set.** Cropland only 2.5% (terraces
    likely labelled grassland).
  - `rain_monsoon_totals.tif`: 39 bands `monsoon_1988`…`monsoon_2026` (Jun–Sep), 5,566 m.
  - `rain_monthly_climatology.tif`: 12 bands `month_01`…`month_12` (1991–2020 mean).
  - `rain_daily_points.csv`: 529,184 rows = 92 CHIRPS points × 5,752 days,
    2011-01-01 → 2026-09-30, no gaps. **Was re-saved by Excel: dates are
    `M/D/YYYY`**, CRLF. Columns: `system:index, date, precipitation, .geo`.
- **OSM** (`osm_features.gpkg`, from Geofabrik extract of 2026-11-17): roads
  10,841 (60% footpaths), rivers 1,270, buildings 134,110, settlements 273,
  facilities 599 (554 schools, 33 clinics, 12 hospitals; health posts are
  tagged `healthcare=*` in Nepal, not captured).
- **BIPAD** (`bipad_landslide_incidents.csv`): 147 landslide incidents,
  2011-07 → 2026-09, columns incl. `incident_on` (+05:45), `longitude`,
  `latitude`, deaths/missing/injured, houses. 140 fall inside the geoBoundaries
  outline; only 37 unique coordinates; 88% in Jun–Sep; reporting increases
  after 2020 (20–22/yr since 2024).
- **BGS landslides** (`data/raw/bgs_landslides/DataFile2 - ASMInventory_PointAttributes.txt`):
  tab-delimited, first line is a title (use `skiprows=1`, `encoding="latin-1"`),
  `POINT_X/POINT_Y` in UTM 45N (CRS not stated in file; verified by location).
  12,838 points 1988–2018; **810 inside Sindhupalchok** (168 in 2015; 2011–2012
  absent). Has rich attributes (Area, Slope, Geology, Landuse, etc.).
- **BGS geology** (`data/raw/bgs_geology/GeologyData.tif`): EPSG:4326, ~100 m,
  codes 1–9 (names in `.vat.dbf` / `feature_legend.csv`); covers 100% of the
  district (classes 1,2,3,6,7,8 present).

## Prepared datasets

- `features_30m.tif` bands: elevation, slope, eastness, northness, plan_curv,
  profile_curv (1/100 m, clipped ±10), relief_330m, landcover (code),
  geology (code), dist_road_m (motorable incl. tracks), dist_river_m,
  buildings_per_km2 (~510 m window), rain_monsoon_mean_mm (1988–2018).
  NaN outside district. Landcover and geology are **categorical** — one-hot
  or treat as categories.
- `susceptibility_samples.csv`: 3,240 rows = 810 landslides (label 1) +
  2,430 random cells (label 0, ≥250 m from any BGS landslide, seed 42);
  columns = 13 features + x, y, year, bgs_id, label, `block_id` (5 km blocks,
  123 blocks) for **spatial cross-validation**.
  Signal: landslides steeper (37° vs 30°), south-facing, closer to rivers
  (277 vs 501 m) and roads.
- `trigger_weekly.csv` (809 weeks, Mon-start) / `trigger_monthly.csv`
  (185 months): rain_total_mm, rain_max_1d_mm, rain_max_point_1d_mm,
  rain_max_3d_mm, rain_prior_{7,14,30,60,90}d_mm (antecedent, no overlap),
  incidents, deaths, missing, injured, any_incident, year, month.
  92/809 weeks (11.4%) have ≥1 incident. Median weekly rain 77.5 mm in
  incident weeks vs 5.5 mm otherwise; prior 30 d 339 vs 49 mm.

## Next steps (proposed, user hasn't started yet)

1. **DONE 2026-11-18** `train_susceptibility.py`: RF (500 trees, leaf 5,
   balanced), landcover/geology one-hot. Spatial CV AUC 0.865 ± 0.018
   (random CV 0.880; without 2015 landslides 0.850). Top 20% of area holds
   80% of held-out landslides. Top predictors: northness, elevation,
   eastness. Map is a relative index (0–1), not a probability (1:3 sampling).
2. **DONE 2026-11-18** `train_trigger.py`: L2 logistic, log1p rain,
   class-weighted; threshold = max F1 on train. Test 2023–26 (41/196 incident
   weeks, prevalence 20.9% vs 8.3% train): monsoon-only baseline PR-AUC 0.49;
   rain_core (3 feats) 0.63 / ROC 0.89; rain_all (9 feats, main) 0.56 / 0.87;
   rain_all+year 0.58, recall 0.85. rain_all coefficients flip sign
   (collinear). `p_final` = unweighted all-weeks fit, for step 11.
   **Main = rain_core** (user OK'd 2026-11-18; chosen for simplicity, but it
   also scored best on test — say so in write-up). rain_core_year: PR-AUC
   0.635, recall 0.78 (vs 0.51 without year). Odds ratio per SD: weekly
   total 3.6, prior 30 d 3.1, 3-day max 0.72 (overlaps weekly total).
   **`p_adjusted`** (used by step 11) = unweighted rain_core + year, all
   weeks, year fixed at **2025** (user chose; last complete year, reporting
   steady since 2024, no trend extrapolation). Mean for 2025 0.203 vs
   observed 0.212; p_final only 0.114. Adjusts reporting, not hazard.
3. **DONE 2026-11-18** `risk_map.py`: week 2026-07-13 (219 mm, 5
   incidents): p_adjusted 0.637 (rank 40/809), risk max 0.615, top-10% area
   ≥ 0.407. 4 of 5 BIPAD points at 92nd susceptibility percentile (same
   ward centroid), 1 at 24th.
4. **DONE 2026-11-19** `classes_exposure.py`, `figures.py`, README
   (steps 9–13, results summary, limitations). Trigger levels: 3 levels
   tested, top 5–10 % of weeks no better than rest of Elevated → 2 levels.
   Top 3 susceptibility classes (30 % area): ~47,600 buildings, 229 schools,
   16 clinics/hospitals. BIPAD: 67 % of incidents in Very high, but only 11 %
   of 35 distinct locations (one repeated ward centroid); median percentile
   of locations 67 %. User decisions: PNG figures in `figures/` OK; boundary
   distance caveat kept (not fixed); write-up = README summary only (user
   writes the report). Remaining for user: QGIS visual check, report.
5. **DONE 2026-11-19** (user then asked me to do the rest): user viewed the
   figures. Report drafted as `PahiroWatch_report.docx` (12 pages, A4, local
   Word file — not Claude Docs, because of the no-upload rule). Generator
   script lives only in the session scratchpad; edit the .docx directly in
   Word. Placeholders left: author name, institution. Backup zip (no .venv,
   171 MB): `C:\Users\LOQ\Documents\PahiroWatch_backup_2026-11-19.zip` —
   C: and D: are the same physical disk, so user must copy it to USB/cloud.
6. **DONE 2026-11-19** `dashboard.py` + `run_dashboard.bat` for the
   presentation (user asked for Plotly). Local Dash, not an Artifact, because
   of the no-upload rule. All 5 tabs + scenario mode screenshot-checked with
   headless Edge. Backup zip rebuilt afterwards (includes the dashboard).

## IN PROGRESS (2026-11-19): extend to 6 districts
User chose: Sindhupalchok, Dolakha, Rasuwa, Nuwakot, Kavrepalanchok, Dhading
(10,501 km², all Bagmati). Old single-district results archived (user OK'd):
`data/processed_sindhupalchok/`, `figures_sindhupalchok/`,
`data/raw/gee_sindhupalchok/`, `data/raw/bipad_landslide_incidents_sindhupalchok.csv`.
Phase 1 done: config.DISTRICTS {name: (geoBoundaries match, BIPAD match)} —
Kavre is "Kabherepalanchok" in geoBoundaries; `config.study_area()` = union.
01 → 6-row boundary GPKG with `district` col. 04 → 792 BIPAD incidents with
`district` col (Sindhu 147, Dolakha 99, Rasuwa 99, Nuwakot 155, Kavre 139,
Dhading 153). 03 → OSM from fresh Geofabrik pbf (scratchpad, 2026-11-19):
roads 55,117, rivers 4,705, buildings 643,022, settlements 1,963, facilities
3,077. BGS: 2,790 landslides in area (Sindhu 810, Dolakha 486, Rasuwa 440,
Dhading 404, Nuwakot 345, Kavre 305). Geology covers 100 % of all 6.
02 GEE exports started 2026-11-19 → user must download to data/raw/gee/
(files there now are still the OLD Sindhupalchok ones until replaced).
2026-11-20: new GEE files downloaded + checked (grid 6356×3785, 383 CHIRPS
points, ISO dates, not Excel-resaved). 06 rewritten to write band-by-band
(PC had 0.5 GB free; user closed apps → 2.8 GB; run 2 min). 07 → 11,132
samples (2,789 pos), `district` col, 487 blocks. 08 → long panel with
`district` col first: 4,854 district-weeks (437 with incident), 1,110
district-months; incidents matched by BIPAD `district` (781 in date range).
09 DONE (+ leave-one-district-out): spatial CV AUC 0.869±0.014, random
0.878, no-2015 0.863, LODO 0.858±0.034 (Kavre 0.813 … Rasuwa 0.919);
capture top10/20/30 % = 62/79/86 %; top: northness, elevation, eastness,
slope; 11.64 M cells, 2 min. 10 DONE: pooled panel, main = rain_core +
district dummies (`DIST`, `load_weekly()`); test 2023–26 PR-AUC 0.501 /
ROC 0.833 (random 0.174), no-district 0.497, +year 0.537 recall 0.79;
leave-one-district-out transfer ≈ same as pooled → district term adds
~nothing. p_adjusted 2025 mean 0.171 vs obs 0.173. Predictions have
`district` col. config.district_codes() = uint8 raster 1..6.
11 DONE: cell gets its own district's p_adjusted (2026-07-13: 0.45–0.63,
all 6 Elevated, 26 incidents). 12 DONE: one set of class cut-offs for
whole area; trigger cut 0.219 (Low 2.1 % vs Elevated 23.1 % incident
rate); exposure_by_class.csv has `district` col ("All" + 6). BIPAD: 188
distinct locations, median pct 62 %, 26 % in class 4–5 (area 20 %) — weak
support only (ward centroids).
13 DONE: maps 10×7 in landscape, drawn at 60 m (PLOT_STEP 2), district names,
20 km bar; fig4 = 3×2 small multiples per district (year ticks). All 5 PNGs
visually checked 2026-11-20.
14 DONE: rewritten with district selector (All / each district; every
tab follows it); maps 240 m (All) / 120 m (one district, cropped);
per-cell p of own district; scenario applies same rain to selected
district(s); When tab = 3×2 small multiples + per-district PR-AUC
(pooled vs left-out) chart; Where tab adds LODO bars. All numbers in text
read from outputs. Callbacks tested for every district/mode/maptype
(~0.1 s each); 4 tabs screenshot-checked 2026-11-20.
2026-11-25 (user: charts too small, not informative): charts enlarged
(default 460 px, maps 720, font 14) + 9 new district-reactive charts:
forecast = per-district trigger bars, this-week-vs-history rain scatter;
where = landslide vs random box plots (6 predictors), land cover/geology
frequency ratio, class mix per district; when = test lift by score
quintile (top 20 % → 48 % incident weeks vs 3 % bottom), observed incident
rate by weekly × prior-30-d rain bins, seasonality, incidents/year by
district; exposure = count + density per class, High/VH per district.
Titles "main<br>sub" → native Plotly subtitle (multi-line titles clipped).
All tabs screenshot-checked. User still "didn't see new charts" (they sat
below the map / on other tabs) → new default first tab **Overview**: 6
charts in 2×3 grid, each with one-line caption (season, rain-bin incident
rate, test lift, frequency ratio, incidents/year, NEW people affected/year
from BIPAD deaths/missing/injured: 388/187/395). Headless screenshots need
long virtual-time-budget (~120 s) or charts show empty axes.
**Phase 3 DONE 2026-11-23:** README rewritten for 6 districts; new
`PahiroWatch_report.docx` (13 pp, A4, TOC; generator only in session
scratchpad → edit in Word); old one renamed
`PahiroWatch_report_sindhupalchok.docx`; figures fig5 legend moved to
upper right (overlapped bars); backup
`C:\Users\LOQ\Documents\PahiroWatch_backup_2026-11-23.zip` (1.1 GB, no
.venv/cache/__pycache__, testzip OK). Docs: `PahiroWatch_project_documentation.html`
(+ artifact, see working rules), `PahiroWatch_progress_2026-11-23.html/.docx`.
Corrected facts (6 districts): elevation 266–7,216 m, mean slope 29.3°,
weeks Apr 2011–Sep 2026, BIPAD check 188 distinct locations inside area.
Remaining for USER only: name/institution in report, review, copy backup
off PC, rehearse dashboard.
Old note: (per-district trigger panel, pooled
model w/ district term, leave-one-district-out CV, district selector in
dashboard), then report + README.
`scikit-learn==1.9.0` installed (1.9.1 blocked by SAC), `matplotlib==3.11.2`
(imports OK); both pinned in requirements.txt. Once (2026-11-19) pyogrio
failed with "GDAL DLL could not be found" and worked on rerun with no change
(likely low memory) — just rerun if seen.

## Soil/wetness EXTRA variants (2026-11-23, main model unchanged)
Scripts 02b (GEE → Drive `PahiroWatch_soil` → `data/raw/gee_soil/`), 06b
(`features_30m_soil.tif`, 17 bands, ~11 min), 07b (same sample rows + 4
cols), 09b, 10b (import 09/10 functions unchanged; reruns reproduce 0.869 /
0.833 exactly). Settings in config (`GEE_SOIL`, `SOIL_DRIVE_FOLDER`,
`GEE_NODATA`, `SOIL_MOISTURE_START`). Result (`soil_comparison.csv`):
Tier 1 with_soil_17 0.870 vs 0.869, twi_14 0.869 → no gain (sand r=0.83
with elevation). Tier 2: sm_root_before_week r=0.77 with prior 30 d rain;
a) core+sm PR-AUC 0.520 vs 0.501 (bootstrap CI −0.003…+0.047, ROC same),
b) 0.512, c) sm-only 0.462 / ROC 0.795 (worse). Verdict: neither tier
clearly improves → main models stay. 228/11,132 samples (mostly random
cells on snow/ice) sit on gap-filled SoilGrids cells.
Write-up done: README (scripts + results), report Discussion bullet + 3 refs
(SoilGrids, MERIT Hydro, ERA5-Land; edited docx XML directly, 13 pp,
opened in Word OK), docs artifact section 18. New backup zip incl. soil
(~2.6 GB uncompressed) NOT made: killed at ~2 GB for low memory
2026-11-23; partial zip deleted. Old 11-23 zip predates soil work.

## Known caveats

- BGS 2015 spike = Gorkha earthquake year (co-seismic + monsoon); consider
  flagging or sensitivity test.
- OSM layers are clipped to the district → distance features slightly
  overestimated near the boundary.
- CHIRPS underestimates high-mountain rainfall; relative patterns matter more
  than absolute mm.
- Original toolkit copy lives in `~/Downloads/pahirowatch_data/` (untouched).

## Timed-landslide EXTRA test (started 2026-11-25, main model unchanged)
User spec: 3 steps with stops; outputs `_timed` suffix; tests A (case-crossover
rain at slide, windows ≤14 d main), B (existing trigger preds vs timed weeks,
consistency only), C (2019 Burrows polygons vs susceptibility_30m.tif, 250 m
exclusion, 10,000 random cells). No retraining/tuning.
Step 1 done: our BGS txt = NGDC 166946 (point version of Jones 12,838 ASM
inventory); Pre_Sat/Post_Sat Landsat dates for all 2,790 in area but windows
208–512 d → `bgs_landslides_dated.gpkg` written. Step 2 done: Zenodo 7970874
(CC-BY-4.0, no README) → data/raw/burrows_s1_timing/; NGDC 166966 polygons
→ data/raw/bgs_polygons_166966/. `timed_landslides.py` → 
`landslides_timed.gpkg` (layers timed_polygons, timed_points,
burrows_polygons_in_area). Link: Jones years by crest point → same-year
polygon (dist 0, area equal); 2019/west by object_id. 138 timed in area
(2015 93, 2017 20, 2018 18, 2019 7); 99 windows ≤14 d; west-extension 0 in
area; 118 Burrows-2019 polygons in area (Test C). Existing CHIRPS points
cover pixel of 133/138 slides.
**Step 3 DONE 2026-11-25** (user OK'd: CHIRPS via direct GEE getInfo for all
138 → `chirps_at_timed.py` / chirps_daily_timed.csv; crest of untimed
2019 polygons = highest DEM cell; windows w/o monsoon week dropped, 1).
`timed_tests.py` → timed_landslide_tests.csv (+ case_crossover_weeks_timed,
test_b_weeks_timed, burrows2019_crests_timed.gpkg); `timed_figure.py` →
figures/fig_rain_failure_vs_control_timed.png. A (98 slides ≤14 d): AUC
week 0.55, 3-day 0.57, prior30 0.48, p_adjusted 0.54 (CI 0.50–0.58); all
windows 0.57/0.57/0.57/0.60. B: timed weeks Elevated 93 % vs 81 % other;
BIPAD 97 vs 81. C: 91 used (27 within 250 m removed), capture 29/48/71 %,
AUC 0.77 (0.73–0.80). README + docs section 20 (Remaining → 21) + artifact
v9 (new figure; timed test also in sections 1, 4, 5, 15, 16, 17). Not in report.docx; not in backup.

## Round-2 EXTRA variants (started 2026-11-25, main model unchanged)
User spec: variants a–f fixed (a 13+pga+fault, b 13+forest loss, c 13+road
type, d 13+all; e rain_core from IMERG; f existing rain_core with GFS
forecast for this-week rain/3-day max + observed CHIRPS prior 30 d).
Outputs suffixed _quake/_imerg/_forecast; final features_comparison_round2.csv,
docs section + README paragraph like section 18. Stop points: after GEE
scripts (reached 2026-11-25), after Phase A results.
Done: config (ROUND2_DRIVE_FOLDER `PahiroWatch_round2`, GEE_ROUND2 =
data/raw/gee_round2, SHAKEMAP_DIR, FAULTS_DIR, IMERG_START,
FORECAST_TEST_START); `gee_round2.py` (Hansen 2025_v1_13 lossyear on
exact terrain grid; IMERG V07 daily district mean = mean mm/hr × 24, 4 CSVs
by period, data reach 2026-11-24; GFS Sunday 00Z runs 2023-01-01…2026-09-27,
hours 30..192 step 6; dry-run checked, NOT started — user runs it);
`hazard_downloads.py` run: preferred ShakeMaps = atlas v1 (grid.xml, PGA
%g), GEM harmonized gpkg. GFS check: precip resets every 6 h, so multiples of
6 = non-overlapping buckets. Findings: no GEM fault inside area, 8 within
50 km (3 are fold axes); 829 of 2,789 BGS landslides predate 2001 (Hansen
starts 2001) → forest loss uses fixed 2001–2014 window.
2026-11-25 Phase A DONE (stop point 2, waiting for user OK before Phase B):
user downloaded Hansen + 4 IMERG CSVs to Downloads → copied to gee_round2
(IMERG complete 2010-12-01…2026-11-24, last day partial). **gfs_sunday_runs_6h.csv
NOT downloaded yet** (needed for Phase C). Folds dropped (user didn't answer;
my recommendation). Scripts: 06c (features_30m_quake.tif 19 bands, 8.6 min;
ShakeMap spacing taken from extent, header rounded; active_faults_quake.gpkg;
nearest fault ≥23.7 km from every cell), 07c (samples_quake, identical rows;
33/37 dated landslides with own-cell loss have loss in/after slide year =
scar leakage), 09c (variants by CLI arg, merges outputs; current_13
reproduces 0.869 exactly). Spatial CV: current 0.869, a 0.871, b 0.871,
c 0.870, d 0.873; no-2015: current 0.863, a 0.864, d 0.867; paired fold
diffs +0.002/+0.001/+0.001/+0.003, a_no2015 +0.0006; LODO unchanged ~0.858.
**Round 2 DONE 2026-11-25** (user said "go"): gfs_sunday_runs_6h.csv found in
Downloads (2 identical copies) → gee_round2; all 196 runs complete. 08c
(trigger_weekly_imerg.csv; IMERG annual totals jump ~1,600→2,300–3,000 mm in
2017, CHIRPS flat; main table's last week 2026-09-28 has only 3 CHIRPS days →
excluded from e comparison), 08d (trigger_weekly_forecast.csv; GFS median
weekly 21.5 vs CHIRPS 6.0 mm, r 0.76), 10c (reproduces 0.833; bootstrap
2,000, seed 42, resampling test district-weeks). e) IMERG ROC 0.815 vs 0.834
(CI −0.037…−0.002), PR 0.470 vs 0.502; f) GFS ROC 0.830 vs 0.833 (CI
−0.015…+0.008), PR 0.478 vs 0.501, alerts 227 vs 115, recall 0.55 prec 0.50.
features_comparison_round2.csv written. Docs section 19 (Remaining → 20) +
README paragraph + artifact republished (v6; artifact is shared with the org,
not private). Not done: report.docx not updated with round 2; backup zip.

## Robustness EXTRA tests (2026-11-26, main models unchanged)
From a project review. `robustness_tests.py` (imports 09/10 functions,
~4 min) → `robustness_{susceptibility,trigger,calibration}_robust.csv`.
MD5 check: all 38 earlier csv/tif in data/processed unchanged. Tier 1 AUC:
main 0.869, no >4,500 m/snow/moss 0.855, no northness 0.841, no aspect 0.826,
no landcover 0.863, no OSM 0.869; uniform-area capture 57/78/85 % (main
62/79/86). Tier 2 block bootstrap (calendar weeks, 4-wk blocks): ROC 0.833
(0.780–0.873), PR 0.501 (0.365–0.636); vs monsoon-only +0.054 / +0.143, CI > 0.
Train-only calibration (year=2022): mean p 0.092 vs obs 0.174. README updated
(run + results + limitations: risk index not per-cell probability; nowcast).
Dashboard not updated; no new backup zip (report + docs: see next lines).
2026-11-26 second set: `robustness_tests_2.py` → robustness2_*_robust.csv.
10/20 km blocks 0.868/0.866; dedup (17) 0.869; flat aspect (9 samples) 0.869;
class frequency ratios 0.08/0.39/**0.76 (Moderate < 1)**/2.0/5.7 (classes NOT
changed; 50/25/15/10 would be monotonic); trigger w/o partial week 0.834/0.502;
one row per calendar week ROC 0.833 vs monsoon 0.766. Report updated (5
Discussion bullets, 4.4 sentence, 8 refs; old copy
`PahiroWatch_report_before_2026-11-26.docx`; Word COM failed here →
user must open it once and press F9 for TOC). Docs artifact v10 (section 21,
Remaining → 22). Local git repo (code + docs, data ignored), first commit
b779db8. OSM pbf of 2026-11-19 is gone (not archived; not re-downloaded
because a new extract would not match). Checksums: only README, report,
docs html changed.

## Cleanup 2026-11-26 (user: keep only what is needed, remove redundancy)
Deleted: cache/ (old osmnx Overpass cache), __pycache__/, Sindhupalchok
archive (data/processed_sindhupalchok, data/raw/gee_sindhupalchok,
figures_sindhupalchok, bipad_..._sindhupalchok.csv), all Word reports,
progress notes and docs HTML (user: "I do not need report"),
features_30m_soil.tif and features_30m_quake.tif (rebuild with 06b/06c),
bgs_landslides_dated.gpkg, trigger_monthly.csv, rain_monthly_climatology.tif
(none were read by any script). Old reports/docs remain in git history
(commit b779db8).
Code: shared settings/helpers moved to config.py (FEATURE_BANDS,
NOT_MOTORABLE, DEFAULT_WEEK, SUS_AREA_CUTS, SUS_LABELS, RISK_LABELS,
TRIGGER_QUANTILE, RAMP, RISK_COLORS, week_start, parse_dates,
read_bgs_points); 08 writes weekly only (build(daily, bp)); 02 no longer
exports the climatology; 17 has spatial_cv(), reused by 18.
Verified: re-ran 05, 07, 08, 08b, 08c, 08d, 11, 12, 13, 16, 17, 18; all 90
data/figure files byte-identical (16's gpkg identical in content, only the
GPKG timestamp differed, original restored); dashboard: 56 callback calls OK.
Backup zips in C:/Users/LOQ/Documents (11-19, 11-23) are outside the project
and were not touched.

## Rename 2026-11-27 (user: file names must start with letters)
All scripts lost their number prefix (01_boundary.py → boundary.py, ...,
18_robustness_tests_2.py → robustness_tests_2.py); run order is now listed
at the top of README ("Run order"). Notes above were updated by name
(old 2-digit stems replaced); "step N" still means the README order.
importlib workarounds replaced by plain imports (e.g. `import
train_susceptibility as s09`). gee_soil.py, soil_features.py and
soil_moisture_weekly.py now have main() + guard (they ran on import).
Incident while verifying: importing gee_soil.py started its 3 GEE exports;
2 cancelled, soilgrids_250m COMPLETED → an extra copy sits in Drive folder
PahiroWatch_soil (user can delete it); soil_features rebuilt
features_30m_soil.tif on import → deleted again. Verified after rename:
all 90 data/figure files byte-identical; dashboard 56 callback calls OK.
