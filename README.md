# UrbanHeatML

Estimating satellite-derived **land surface temperature (LST)** across central Chennai from Landsat reflectance, land cover and seasonal context, and testing honestly whether the models work in new places and on new dates.

LST is the temperature of roofs, roads, soil and leaves as seen from orbit. It is **not** air temperature, and this project does not forecast weather.

![Reference, prediction and residual on two unseen dates](outputs/figures/maps_temporal.png)

## Results

Ten Landsat 8/9 scenes (2021–2024), 3,139,729 valid pixels, 284 km². LightGBM had the best validation score in all three designs.

**New places, known dates.** Whole ~2 km blocks held out, with a 300 m buffer.

<!-- table:comparison_spatial -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 3.43 | 4.08 [3.84, 4.34] | -0.00 | -0.26 | 0.00 | +0.00 °C (+0%) |
| Scene-mean baseline | 1.74 | 2.32 [1.93, 2.72] | 0.68 | -0.27 | 0.00 | +1.69 °C (+49%) |
| Linear regression | 1.56 | 2.05 [1.83, 2.32] | 0.75 | -0.18 | 0.43 | +1.87 °C (+54%) |
| Random Forest | 1.22 | 1.63 [1.41, 1.93] | 0.84 | -0.13 | 0.50 | +2.21 °C (+64%) |
| **LightGBM** (selected) | 1.22 | 1.63 [1.41, 1.92] | 0.84 | -0.13 | 0.51 | +2.21 °C (+64%) |
<!-- /table -->

**Known places, new dates.** Trained on 2021–22, validated on 2023, tested on 2024.

<!-- table:comparison_temporal -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 4.11 | 4.93 [4.79, 5.08] | -0.15 | -1.80 | 0.00 | +0.00 °C (+0%) |
| Linear regression | 3.39 | 4.13 [3.98, 4.27] | 0.19 | -2.04 | 0.54 | +0.72 °C (+18%) |
| Random Forest | 3.43 | 4.29 [4.15, 4.43] | 0.13 | -2.44 | 0.59 | +0.68 °C (+16%) |
| **LightGBM** (selected) | 2.66 | 3.35 [3.19, 3.51] | 0.47 | -2.42 | 0.58 | +1.45 °C (+35%) |
<!-- /table -->

How to read this:

- **It works for filling in unseen areas on a date it has seen.** Typical error is 1.2 °C.
- **Much of the 0.84 R² is just knowing the date.** Predicting each date's average already scores 0.68. *Pattern R²* removes that effect: the model explains about half of the hot/cool pattern within a day.
- **It is not reliable on new dates.** August 2024 was hotter than any training date, and the model ran 4.1 °C too cool. March 2024 was off by only 0.7 °C.
- **The temporal result rests on two test dates.** The intervals reflect variation between blocks, not between dates.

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

A full run takes about 20 minutes on a 16-thread laptop CPU, mostly training. Stages can be run separately:

| Stage | What it does |
|---|---|
| `download` | Fetch the study-area window of each scene, WorldCover and ERA5-Land (`--force` to refetch) |
| `screen` | Measure clear-sky fraction inside the study area for every candidate scene |
| `preprocess` | Scale, quality-mask, clip and align to one 30 m grid |
| `features` | Build the pixel table and assign splits |
| `validate` | 18 automated checks on grids, ranges, alignment and leakage; stops on failure |
| `eda` | Exploratory figures and tables |
| `train` | Fit baselines, tune Random Forest and LightGBM on validation data |
| `evaluate` | Score the chosen models on test data |
| `maps` | Export GeoTIFFs, figures and the web map |
| `report` | Refresh the generated tables in this file and the report |

Browse experiments with `mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db`. The same log is in `experiments/runs.csv`.

To use different dates or another area, edit `configs/data.yaml`. Changing the area may also need a different WorldCover tile, UTM zone and coastline.

## First scene

The first milestone scene was `LC08_L2SP_142051_20210216_02_T1` (16 February 2021, 04:58 UTC, Landsat 8, path 142 row 051). Its window was read from the cloud-optimised GeoTIFFs, masked with `QA_PIXEL` and `QA_RADSAT`, converted with `DN × 0.00341802 + 149.0 − 273.15`, and clipped to the boundary. [Notebook 1](notebooks/01_data_exploration.ipynb) walks through it.

## Layout

```
configs/        data.yaml (area, scenes, scaling, QA) and model.yaml (splits, tuning)
data/           boundary, scene inventory, a 2,000-row sample; rasters are rebuilt, not committed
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
