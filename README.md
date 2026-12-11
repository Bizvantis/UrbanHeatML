# UrbanHeatML

Estimating satellite-derived **land surface temperature (LST)** across central Chennai from Landsat reflectance, land cover and seasonal context, and testing honestly whether the models work in new places and on new dates.

LST is the temperature of roofs, roads, soil and leaves as seen from orbit. It is **not** air temperature, and this project does not forecast weather.

![Reference, prediction and residual on three unseen dates](outputs/figures/maps_temporal.png)

## Results

All 27 clear Landsat 8/9 scenes from 2021–2024, 8,474,508 valid pixels, 284 km².

**New places, known dates.** Whole ~2 km blocks held out, with a 300 m buffer.

<!-- table:comparison_spatial -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 4.04 | 5.00 [4.79, 5.24] | -0.00 | -0.30 | 0.00 | +0.00 °C (+0%) |
| Scene-mean baseline | 1.78 | 2.37 [1.98, 2.77] | 0.77 | -0.29 | 0.00 | +2.27 °C (+56%) |
| Linear regression | 1.82 | 2.43 [2.23, 2.65] | 0.76 | -0.19 | 0.42 | +2.22 °C (+55%) |
| Random Forest | 1.25 | 1.68 [1.46, 1.94] | 0.89 | -0.13 | 0.50 | +2.79 °C (+69%) |
| LightGBM | 1.24 | 1.67 [1.46, 1.93] | 0.89 | -0.13 | 0.50 | +2.80 °C (+69%) |
| **LightGBM, refitted** (final) | 1.24 | 1.65 [1.45, 1.91] | 0.89 | -0.11 | 0.51 | +2.81 °C (+69%) |
<!-- /table -->

**Known places, new dates.** Trained on 2021–22, tuned on 2023, tested on nine 2024 dates.

<!-- table:comparison_temporal -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 4.37 | 5.33 [3.74, 7.05] | -0.02 | -0.67 | 0.00 | +0.00 °C (+0%) |
| Linear regression | 2.40 | 3.01 [2.35, 3.63] | 0.68 | +0.04 | 0.40 | +1.97 °C (+45%) |
| Random Forest | 2.96 | 3.70 [2.55, 4.80] | 0.51 | +1.13 | 0.50 | +1.41 °C (+32%) |
| LightGBM | 3.10 | 3.77 [2.79, 4.81] | 0.49 | +0.76 | 0.48 | +1.26 °C (+29%) |
| **Random Forest, refitted** (final) | 2.58 | 3.29 [2.25, 4.47] | 0.61 | +0.45 | 0.52 | +1.79 °C (+41%) |
<!-- /table -->

How to read this:

- **It works for filling in unseen areas on a date it has seen.** Typical error is 1.2 °C.
- **Much of the 0.89 R² is just knowing the date.** Predicting each date's average already scores 0.77. *Pattern R²* removes that effect: the model explains about half of the hot/cool pattern within a day.
- **It is not reliable on new dates.** The best estimate is 2.2 °C typical error, from 17 dates in 2025–2026 scored once with the model already frozen. Most days are under 2 °C, but the worst are off by 5 to 6 °C.
- **Changing the model does not fix that.** Linear regression looked better on 2024, but the 2025–2026 test found no clear difference (−0.07 °C, 95% interval −0.73 to +0.42). Season alone cannot tell a cool day from a hot one a week later.
- **Going from 10 to 27 scenes did not clearly improve new-date accuracy.** It did make the test far more trustworthy.

Full methods, breakdowns and limitations: [reports/final_report.md](reports/final_report.md). Zoomable map: open `outputs/maps/interactive_map.html` in a browser.

## Run it

Needs Python 3.13 and an internet connection. No accounts or API keys.

Git Bash on Windows:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python main.py all
pytest
```

In PowerShell, activate with `.venv\Scripts\Activate.ps1`. If the project sits in a synced folder such as OneDrive, create the environment somewhere else, or thousands of package files will be uploaded.

A full run takes about 50 minutes on a 16-thread laptop CPU, mostly training. Keep the machine awake. Stages can be run separately:

| Stage | What it does |
|---|---|
| `download` | Fetch the study-area window of each scene, WorldCover and ERA5-Land (`--force` to refetch) |
| `screen` | Measure clear-sky fraction inside the study area for every candidate scene |
| `preprocess` | Scale, quality-mask, clip and align to one 30 m grid |
| `features` | Build the pixel table and assign splits |
| `validate` | 18 automated checks on grids, ranges, alignment and leakage; stops on failure |
| `eda` | Exploratory figures and tables |
| `train` | Fit baselines, tune Random Forest and LightGBM on validation data, refit the winner |
| `evaluate` | Score the models on test data |
| `compare` | Compare the 10-scene and 27-scene models on the same 2024 dates |
| `maps` | Export GeoTIFFs, figures and the web map |
| `report` | Refresh the generated tables in this file and the report |

Browse experiments with `mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db`. The same log is in `experiments/runs.csv`.

`python main.py future` repeats the one-shot 2025–2026 test, whose rules are in `configs/future_test.yaml`. On a fresh clone, run `all` and then `freeze` first.

To use different dates or another area, edit `configs/data.yaml`. Changing the area may also need a different WorldCover tile, UTM zone and coastline.

## First scene

The first milestone scene was `LC08_L2SP_142051_20210216_02_T1` (16 February 2021, 04:58 UTC, Landsat 8, path 142 row 051). Its window was read from the cloud-optimised GeoTIFFs, masked with `QA_PIXEL` and `QA_RADSAT`, converted with `DN × 0.00341802 + 149.0 − 273.15`, and clipped to the boundary. [Notebook 1](notebooks/01_data_exploration.ipynb) walks through it.

## Layout

```
configs/        data.yaml (area, scenes, scaling, QA), model.yaml (splits, tuning), future_test.yaml (locked protocol)
data/           boundary, scene inventory, a 5,400-row sample; rasters are rebuilt, not committed
src/data/       download, preprocess, validation, shared grid
src/features/   spectral indices and the pixel table
src/models/     baselines, random_forest, lightgbm_model, tuning, tracking
src/evaluation/ spatial_split, temporal_split, metrics, test scoring
src/visualization/  EDA figures, temperature maps, error maps
notebooks/      four executed walkthroughs
outputs/        maps (GeoTIFF, HTML), metrics (CSV, JSON), figures (PNG)
experiments/    runs.csv, plus the local MLflow store
reports/        final_report.md
```

## Data and attribution

- Landsat 8/9 Collection 2 Level-2, courtesy of the U.S. Geological Survey, accessed through Microsoft Planetary Computer.
- © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium (CC BY 4.0).
- Contains modified Copernicus Climate Change Service information (ERA5-Land), served by Open-Meteo.com (CC BY 4.0).
