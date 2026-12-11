# UrbanHeatML: technical report

## Summary

The project estimates Landsat land surface temperature (LST) at 30 m over a 284 km² section of central Chennai, using reflectance, land cover and season. Ten clear scenes from 2021–2024 give 3,139,729 valid pixels.

1. **New places, known dates:** LightGBM reaches MAE 1.22 °C, RMSE 1.63 °C and R² 0.84 on held-out blocks. Random Forest is effectively tied.
2. **That R² overstates the skill.** Guessing each date's mean already gives R² 0.68. Against that fairer baseline, LightGBM cuts RMSE by 30% (2.32 to 1.63 °C) and explains about half of the within-day spatial pattern (pattern R² 0.51).
3. **New dates are much harder:** MAE rises to 2.66 °C and R² falls to 0.47. Nearly all of the extra error is one date, August 2024, which the model put 4.1 °C too cool.
4. **The reference is a satellite product, not ground truth.** Results describe agreement with Landsat LST. No ground measurements were used.

The model is usable for filling gaps or comparing areas on dates it was trained on. It should not be used to estimate absolute temperature on a new date.

## 1. Data

| Source | Use | Access |
|---|---|---|
| Landsat 8/9 Collection 2 Level-2, path 142 row 051 | LST target; bands B2–B6; QA | Microsoft Planetary Computer STAC |
| ESA WorldCover 2021 v200, 10 m | Land-cover fractions and majority class | ESA public bucket |
| ERA5-Land, one ~9 km cell | Air temperature and dew point at overpass | Open-Meteo archive |

**Study area.** A hand-drawn polygon, not an administrative boundary. Its eastern edge stays about 300 m inland, because open sea is uniformly cool and would make the scores look better than they are.

**Scene choice.** All 67 Tier 1 scenes from 2021–2024 with under 30% cloud were screened for clear pixels *inside the study area*. 27 were at least 95% clear. Ten were then picked for seasonal spread, before any model was trained.

<!-- table:scenes -->
| Scene ID | Date | Temporal split | Valid pixels | Valid % | Mean LST °C | SD °C |
|---|---|---|---|---|---|---|
| `LC08_L2SP_142051_20210216_02_T1` | 2021-02-16 | train | 315,737 | 100.0 | 37.0 | 2.2 |
| `LC08_L2SP_142051_20210421_02_T1` | 2021-04-21 | train | 304,206 | 96.3 | 43.7 | 2.5 |
| `LC08_L2SP_142051_20210726_02_T1` | 2021-07-26 | train | 315,304 | 99.9 | 43.3 | 2.6 |
| `LC08_L2SP_142051_20211014_02_T1` | 2021-10-14 | train | 315,470 | 99.9 | 36.9 | 2.9 |
| `LC09_L2SP_142051_20220331_02_T1` | 2022-03-31 | train | 315,756 | 100.0 | 42.3 | 2.4 |
| `LC08_L2SP_142051_20220526_02_T1` | 2022-05-26 | train | 314,840 | 99.7 | 44.8 | 2.4 |
| `LC09_L2SP_142051_20230302_02_T1` | 2023-03-02 | val | 315,725 | 100.0 | 39.2 | 2.3 |
| `LC09_L2SP_142051_20230809_02_T1` | 2023-08-09 | val | 315,476 | 99.9 | 45.7 | 2.6 |
| `LC08_L2SP_142051_20240312_02_T1` | 2024-03-12 | test | 311,751 | 98.7 | 39.2 | 2.1 |
| `LC09_L2SP_142051_20240811_02_T1` | 2024-08-11 | test | 315,464 | 99.9 | 47.0 | 2.7 |
<!-- /table -->

All overpasses are near 04:58 UTC (10:28 local time), so every result describes mid-morning conditions.

## 2. Preprocessing

- **Scaling.** Temperature: `K = DN × 0.00341802 + 149.0`, then minus 273.15. Reflectance: `DN × 0.0000275 − 0.2`. Values outside the documented valid DN ranges are discarded.
- **Masking.** Fill, dilated cloud, cirrus, cloud, cloud shadow and snow flags; saturation in any band used; and temperature uncertainty above 8 K. The last is a safety net and removed nothing.
- **Grid.** 30 m, EPSG:32644, 740 × 496 pixels, snapped to the Landsat pixel lattice. Landsat bands are cropped and never resampled.
- **Land cover.** Each 10 m class is averaged into an area fraction per 30 m pixel. Class codes are never interpolated. The majority class is used only to group results.

18 automated checks run before training, and the pipeline stops if any fail:

<!-- table:validation -->
| Check | Result | Detail |
|---|---|---|
| rasters share CRS, transform, resolution, dimensions and extent | pass | 32 rasters; mismatched: [] |
| land cover holds only documented class codes | pass | [10, 20, 30, 40, 50, 60, 80, 90] |
| features and target are finite | pass | 0 bad values in 3,139,729 rows |
| LST is in deg C and plausible | pass | observed 26.280 to 60.809, allowed 5.0 to 75.0 |
| reflectance is in range | pass | observed 0.000 to 0.970, allowed 0.0 to 1.0 |
| spectral indices are in range | pass | observed -0.942 to 0.969, allowed -1.0 to 1.0 |
| land-cover fractions sum to 1 | pass | 1.0000 to 1.0000 |
| no duplicate pixel-scene samples | pass | 0 duplicates |
| features and target match the rasters at their coordinates | pass | largest difference 0.00e+00 |
| spatial: train and val share no blocks | pass | 0 shared |
| spatial: train pixels are more than 300 m from val | pass | nearest 301 m |
| spatial: train and test share no blocks | pass | 0 shared |
| spatial: train pixels are more than 300 m from test | pass | nearest 301 m |
| spatial: val and test share no blocks | pass | 0 shared |
| spatial: val pixels are more than 300 m from test | pass | nearest 301 m |
| temporal: every scene is in exactly one split | pass | max splits per scene 1 |
| temporal: train, val and test dates are strictly ordered | pass |  |
| combined: splits agree on both block and date | pass | 1,041,456 pixels used |
<!-- /table -->

## 3. Features

| Group | Features |
|---|---|
| Spectral | B2–B6, NDVI, NDBI, NDWI |
| Land cover | Area fraction of 8 WorldCover classes |
| Season | Sun elevation, day of year (sine and cosine) |
| Weather | ERA5-Land 2 m temperature and dew point |

Season and weather take one value per scene. The thermal, emissivity and atmospheric layers are excluded because the LST product is computed from them. Coordinates are excluded so the model cannot memorise locations.

## 4. What the data shows

![LST by scene](../outputs/figures/eda_lst_by_scene.png)

- **Date dominates.** Scene means span 36.9 to 47.0 °C, while the spread within a scene is only 2.1 to 2.9 °C (standard deviation).
- **The spatial pattern is stable.** Guindy National Park, the Adyar river and the lakes are consistently cool. The airport and the Perungudi area are consistently hot.
- **NDBI tracks temperature best within a scene** (r = 0.67), ahead of NDVI (r = −0.45) and NDWI (r = 0.32).
- **One scene looks unusual.** 14 October 2021 has a smooth north–south gradient that land cover does not explain. Haze, thin cloud or recent rain could cause it. It passed the QA rule, so it was kept.

These are associations. They do not show that adding trees would cool a site by any particular amount.

![LST by land cover](../outputs/figures/eda_lst_by_land_cover.png)

## 5. Experimental design

| Design | Training data | Test data | Question |
|---|---|---|---|
| Spatial | 60% of blocks, all dates | 20% of blocks, all dates | Does it work in new places? |
| Temporal | All blocks, 2021–22 | All blocks, 2024 | Does it work on new dates? |
| Combined | Training blocks, 2021–22 | Test blocks, 2024 | Both at once? |

Blocks are 1.98 km squares assigned at random with a fixed seed. Training pixels within 300 m of a validation or test block are dropped, as are validation pixels within 300 m of a test block. Landsat's thermal detectors resolve roughly 100 m, so pixels on either side of a block edge would otherwise share signal.

<!-- table:splits -->
| Design | Split | Pixels | Scenes | Blocks |
|---|---|---|---:|---:|
| spatial | buffer | 546,265 | 10 | 64 |
| spatial | test | 682,982 | 10 | 17 |
| spatial | train | 1,308,164 | 10 | 50 |
| spatial | val | 602,318 | 10 | 17 |
| temporal | test | 627,215 | 2 | 85 |
| temporal | train | 1,881,313 | 6 | 85 |
| temporal | val | 631,201 | 2 | 85 |
| combined | test | 135,919 | 2 | 17 |
| combined | train | 784,412 | 6 | 50 |
| combined | unused | 2,098,273 | 10 | 85 |
| combined | val | 121,125 | 2 | 17 |
<!-- /table -->

**Training sample.** 20,000 pixels per scene. In an early trial, 40,000 pixels per scene and 150 trees improved the default Random Forest's validation RMSE by only 0.008 °C (1.732 against 1.740, spatial design, season features). Validation and test always use every pixel.

**Tuning.** Each family first chose a feature set, then hyperparameters, by validation RMSE. LightGBM also used validation data for early stopping. Test data was scored only after selection, and no modelling choice was changed afterwards. The only later edits were to figure layout, the web base map and a renamed LightGBM argument.

**Baselines.** The global training mean, a linear regression, and, for the spatial design, each date's training mean.

<!-- table:selected -->
| Design | Model | Feature set | Val RMSE °C | Settings |
|---|---|---|---|---|
| spatial | Linear regression | core_season_weather | 2.24 | – |
| spatial | Random Forest | core_season | 1.74 | n_estimators=100, max_depth=None, min_samples_leaf=20, max_features=0.33 |
| spatial | LightGBM | core_season_weather | 1.73 | n_estimators=3000, learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, best_iteration=1022 |
| temporal | Linear regression | core_season_weather | 2.33 | – |
| temporal | Random Forest | core_season_weather | 2.32 | n_estimators=100, max_depth=None, min_samples_leaf=20, max_features=0.5 |
| temporal | LightGBM | core_season_weather | 2.30 | n_estimators=3000, learning_rate=0.05, num_leaves=15, max_depth=4, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, reg_alpha=0.0, best_iteration=85 |
| combined | Linear regression | core_season_weather | 2.40 | – |
| combined | Random Forest | core_season_weather | 2.44 | n_estimators=100, max_depth=None, min_samples_leaf=200, max_features=0.33 |
| combined | LightGBM | core_season_weather | 2.39 | n_estimators=3000, learning_rate=0.05, num_leaves=127, max_depth=-1, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, best_iteration=37 |
<!-- /table -->

## 6. Results

RMSE intervals come from resampling whole test blocks 2,000 times. **Pattern R²** removes each date's mean error before scoring, so it measures only how well hot and cool areas are placed. Bias is prediction minus reference.

### New places, known dates

<!-- table:comparison_spatial -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 3.43 | 4.08 [3.84, 4.34] | -0.00 | -0.26 | 0.00 | +0.00 °C (+0%) |
| Scene-mean baseline | 1.74 | 2.32 [1.93, 2.72] | 0.68 | -0.27 | 0.00 | +1.69 °C (+49%) |
| Linear regression | 1.56 | 2.05 [1.83, 2.32] | 0.75 | -0.18 | 0.43 | +1.87 °C (+54%) |
| Random Forest | 1.22 | 1.63 [1.41, 1.93] | 0.84 | -0.13 | 0.50 | +2.21 °C (+64%) |
| **LightGBM** (selected) | 1.22 | 1.63 [1.41, 1.92] | 0.84 | -0.13 | 0.51 | +2.21 °C (+64%) |
<!-- /table -->

### Known places, new dates

<!-- table:comparison_temporal -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 4.11 | 4.93 [4.79, 5.08] | -0.15 | -1.80 | 0.00 | +0.00 °C (+0%) |
| Linear regression | 3.39 | 4.13 [3.98, 4.27] | 0.19 | -2.04 | 0.54 | +0.72 °C (+18%) |
| Random Forest | 3.43 | 4.29 [4.15, 4.43] | 0.13 | -2.44 | 0.59 | +0.68 °C (+16%) |
| **LightGBM** (selected) | 2.66 | 3.35 [3.19, 3.51] | 0.47 | -2.42 | 0.58 | +1.45 °C (+35%) |
<!-- /table -->

### New places, new dates

<!-- table:comparison_combined -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 4.05 | 4.90 [4.54, 5.26] | -0.20 | -1.99 | 0.00 | +0.00 °C (+0%) |
| Linear regression | 3.40 | 4.17 [3.80, 4.53] | 0.13 | -2.12 | 0.46 | +0.65 °C (+16%) |
| Random Forest | 3.51 | 4.45 [4.09, 4.82] | 0.01 | -2.69 | 0.48 | +0.54 °C (+13%) |
| **LightGBM** (selected) | 2.90 | 3.73 [3.37, 4.10] | 0.30 | -2.44 | 0.49 | +1.15 °C (+28%) |
<!-- /table -->

![Model comparison](../outputs/figures/model_comparison.png)

**The intervals do not cover date-to-date variation.** With two test dates, the temporal and combined figures are closer to two case studies than to a general error rate. LightGBM's lead over the other models there should be read the same way.

### By date (selected model)

<!-- table:by_scene -->
| Design | Date | MAE °C | RMSE °C | R² | Bias °C |
|---|---|---|---|---|---|
| spatial | 2021-02-16 | 1.11 | 1.49 | 0.49 | -0.19 |
| spatial | 2021-04-21 | 1.25 | 1.65 | 0.48 | -0.02 |
| spatial | 2021-07-26 | 1.29 | 1.64 | 0.58 | -0.42 |
| spatial | 2021-10-14 | 1.71 | 2.23 | 0.37 | -0.27 |
| spatial | 2022-03-31 | 1.09 | 1.44 | 0.52 | -0.20 |
| spatial | 2022-05-26 | 1.11 | 1.48 | 0.56 | +0.07 |
| spatial | 2023-03-02 | 1.10 | 1.49 | 0.48 | -0.19 |
| spatial | 2023-08-09 | 1.20 | 1.60 | 0.52 | +0.01 |
| spatial | 2024-03-12 | 0.95 | 1.29 | 0.49 | -0.12 |
| spatial | 2024-08-11 | 1.39 | 1.77 | 0.54 | +0.04 |
| temporal | 2024-03-12 | 1.18 | 1.56 | 0.44 | -0.72 |
| temporal | 2024-08-11 | 4.12 | 4.46 | -1.68 | -4.11 |
| combined | 2024-03-12 | 1.01 | 1.33 | 0.45 | -0.09 |
| combined | 2024-08-11 | 4.74 | 5.08 | -2.79 | -4.73 |
<!-- /table -->

August 2024 drives the temporal error. Its mean of 47.0 °C is above every training date (highest: 44.8 °C). Tree models average the training values they have seen, so they cannot extrapolate beyond them, and six training dates are too few to learn how date affects temperature. The negative R² values mean that the day's own average would have been a better guess.

![Predicted against reference](../outputs/figures/predicted_vs_reference.png)

### By block (selected model)

<!-- table:by_block -->
| Design | Test blocks | Best RMSE °C | Median RMSE °C | Worst RMSE °C |
|---|---:|---:|---:|---:|
| spatial | 16 | 0.99 | 1.48 | 3.05 |
| temporal | 83 | 2.05 | 3.21 | 5.65 |
| combined | 16 | 2.74 | 3.71 | 5.18 |
<!-- /table -->

In the spatial design one block is far worse than the rest (RMSE 3.05 °C against a median of 1.48 °C). It lies in the north-west, where the surface is much hotter than its reflectance suggests. Blocks with fewer than 500 test pixels are left out of this table.

### By land cover (selected model, classes with 500+ test pixels)

<!-- table:by_land_cover -->
| Design | Class | Pixels | Reference °C | Predicted °C | MAE °C | Bias °C |
|---|---|---|---|---|---|---|
| spatial | bare | 3,665 | 42.9 | 43.7 | 1.89 | +0.81 |
| spatial | built | 496,932 | 42.7 | 42.6 | 1.15 | -0.11 |
| spatial | crop | 19,538 | 41.2 | 41.0 | 1.40 | -0.16 |
| spatial | grass | 19,967 | 42.9 | 43.2 | 1.54 | +0.27 |
| spatial | tree | 135,021 | 40.4 | 40.1 | 1.40 | -0.29 |
| spatial | water | 6,321 | 36.3 | 36.2 | 1.22 | -0.14 |
| spatial | wetland | 1,378 | 36.7 | 36.6 | 1.24 | -0.14 |
| temporal | bare | 5,439 | 44.5 | 42.1 | 3.08 | -2.46 |
| temporal | built | 451,446 | 43.9 | 41.3 | 2.69 | -2.51 |
| temporal | crop | 21,704 | 40.8 | 38.7 | 2.43 | -2.06 |
| temporal | grass | 18,374 | 43.5 | 40.9 | 2.99 | -2.53 |
| temporal | tree | 116,508 | 41.3 | 39.1 | 2.54 | -2.19 |
| temporal | water | 10,235 | 38.0 | 35.8 | 2.61 | -2.19 |
| temporal | wetland | 3,201 | 36.7 | 35.3 | 2.09 | -1.44 |
| combined | bare | 731 | 43.8 | 42.4 | 2.95 | -1.38 |
| combined | built | 99,384 | 43.9 | 41.4 | 2.95 | -2.52 |
| combined | crop | 3,869 | 41.7 | 39.4 | 2.75 | -2.33 |
| combined | grass | 3,956 | 43.6 | 40.9 | 3.09 | -2.67 |
| combined | tree | 26,409 | 41.5 | 39.3 | 2.70 | -2.21 |
| combined | water | 1,272 | 38.4 | 36.7 | 2.63 | -1.76 |
<!-- /table -->

![Land cover](../outputs/figures/land_cover_reference_vs_predicted.png)

### What the model relies on

Rise in test RMSE when a group of features is shuffled together:

<!-- table:importance_groups -->
| Design | Feature group | Rise in test RMSE °C |
|---|---|---|
| spatial | scene context (season + weather) | 3.71 |
| spatial | spectral (bands + indices) | 1.01 |
| spatial | land cover | 0.21 |
| temporal | scene context (season + weather) | 2.60 |
| temporal | spectral (bands + indices) | 0.41 |
| temporal | land cover | -0.06 |
| combined | scene context (season + weather) | 1.88 |
| combined | spectral (bands + indices) | 0.01 |
| combined | land cover | -0.07 |
<!-- /table -->

Season and weather set the overall level, mostly through sun elevation. Spectral features place the hot and cool areas. With one value per scene, sun elevation also works as a date label, so its importance should not be read as a physical effect. Land cover adds little once reflectance is known, and slightly hurts on new dates. On new dates the date-level error is so large that it hides most of the spectral contribution, which is why those scores look small there.

### Maps

![Temporal maps](../outputs/figures/maps_temporal.png)

Predictions look sharper than the reference because they inherit detail from the 30 m optical bands. That is not extra thermal resolution. Large residuals cluster at the airport, the north-west and the Perungudi area, all of which the model makes too cool.

GeoTIFFs of reference, prediction and residual (reference minus prediction) are in `outputs/maps/`. Only the outlined blocks in the spatial maps are truly held out; `spatial_split.tif` marks them.

## 7. Limitations

1. **No independent ground truth.** Landsat LST has its own error: the product's median uncertainty for these scenes is 2.0 to 3.8 K, larger than the model's spatial MAE.
2. **Some circularity.** The LST product's emissivity is adjusted using vegetation derived from the same scene's reflectance, so predictors and target are not fully independent.
3. **Few dates.** Six for training, two for validation and two for testing.
4. **Clear mornings only.** Nothing here applies to cloudy days, afternoons or nights.
5. **Grid is finer than the measurement.** LST is delivered at 30 m but measured at roughly 100 m.
6. **Fixed land cover.** The 2021 map is applied to all years, so later construction is missed.
7. **Coarse weather.** One ERA5-Land cell of about 9 km covers the city. Wind and rain were planned, but the endpoint returned no ERA5-Land values for them here.
8. **One random block assignment.** A different seed would change the spatial scores somewhat.

## 8. Next steps

- Use all 27 clear scenes. This is the most direct fix for the temporal weakness and needs only configuration changes.
- Predict each pixel's difference from the scene mean, and estimate the scene mean separately.
- Repeat the spatial test over several block assignments.
- Add neighbourhood averages of the optical features to match the thermal footprint.

## 9. Reproducing this

`python main.py all` rebuilds everything from public data. Every run is recorded in `experiments/runs.csv` and MLflow with its ID, time, Git commit, settings, sample counts and metrics. The optional PyTorch network and SHAP analysis from the project plan were not built.

## References

- USGS, [Landsat Collection 2 Surface Temperature](https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature)
- [ESA WorldCover](https://esa-worldcover.org/)
- [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land)
- [Microsoft Planetary Computer, Landsat C2 L2](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2)
