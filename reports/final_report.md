# UrbanHeatML: technical report

## Summary

The project estimates Landsat land surface temperature (LST) at 30 m over a 284 km² section of central Chennai, using reflectance, land cover and season. All 27 clear scenes from 2021–2024 give 8,474,508 valid pixels. Training uses 2021–22, tuning uses 2023, and 2024 is the test year for new dates.

1. **New places, known dates:** LightGBM reaches MAE 1.24 °C, RMSE 1.65 °C and R² 0.89 on held-out blocks. Random Forest is effectively tied.
2. **That R² overstates the skill.** Guessing each date's mean already gives R² 0.77. Against that fairer baseline, LightGBM cuts RMSE by 30% (2.37 to 1.65 °C) and explains about half of the within-day spatial pattern (pattern R² 0.51).
3. **New dates remain much harder.** On 17 dates from 2025–2026, scored once with the model already frozen, MAE is 2.22 °C (95% interval 1.64 to 2.92) and R² 0.65. This is the best estimate of new-date accuracy. The earlier nine-date 2024 test gave 2.58 °C.
4. **More dates helped less than hoped.** On the same 2024 dates, going from 10 to 27 scenes changed temporal MAE by −0.19 °C, with an interval from −1.18 to +1.07. That is not a demonstrated improvement.
5. **Neither linear regression nor Random Forest is shown to be better on new dates.** Linear regression looked better on 2024, but on 2025–2026 the difference was −0.07 °C, with an interval from −0.73 to +0.42. Both miss badly on largely the same days, because season alone cannot say how hot a particular day is.
6. **The reference is a satellite product, not ground truth.** Results describe agreement with Landsat LST. No ground measurements were used.

The model is usable for filling gaps or comparing areas on dates it was trained on. It should not be used to estimate absolute temperature on a new date.

## 1. Data

| Source | Use | Access |
|---|---|---|
| Landsat 8/9 Collection 2 Level-2, path 142 row 051 | LST target; bands B2–B6; QA | Microsoft Planetary Computer STAC |
| ESA WorldCover 2021 v200, 10 m | Land-cover fractions and majority class | ESA public bucket |
| ERA5-Land, one ~9 km cell | Air temperature and dew point at overpass | Open-Meteo archive |

**Study area.** A hand-drawn polygon, not an administrative boundary. Its eastern edge stays about 300 m inland, because open sea is uniformly cool and would make the scores look better than they are.

**Scene choice.** All 67 Tier 1 scenes from 2021–2024 with under 30% cloud were screened for clear pixels *inside the study area*. 27 were at least 95% clear, and all 27 are used. The first version of this project used 10 of them; section 7 compares the two.

<!-- table:scenes -->
| Scene ID | Date | Temporal split | Valid pixels | Valid % | Mean LST °C | SD °C |
|---|---|---|---|---|---|---|
| `LC08_L2SP_142051_20210216_02_T1` | 2021-02-16 | train | 315,737 | 100.0 | 37.0 | 2.2 |
| `LC08_L2SP_142051_20210304_02_T1` | 2021-03-04 | train | 315,712 | 100.0 | 39.5 | 2.4 |
| `LC08_L2SP_142051_20210421_02_T1` | 2021-04-21 | train | 304,206 | 96.3 | 43.7 | 2.5 |
| `LC08_L2SP_142051_20210726_02_T1` | 2021-07-26 | train | 315,304 | 99.9 | 43.3 | 2.6 |
| `LC08_L2SP_142051_20211014_02_T1` | 2021-10-14 | train | 315,470 | 99.9 | 36.9 | 2.9 |
| `LC09_L2SP_142051_20220331_02_T1` | 2022-03-31 | train | 315,756 | 100.0 | 42.3 | 2.4 |
| `LC08_L2SP_142051_20220526_02_T1` | 2022-05-26 | train | 314,840 | 99.7 | 44.8 | 2.4 |
| `LC09_L2SP_142051_20220603_02_T1` | 2022-06-03 | train | 315,590 | 99.9 | 53.0 | 2.9 |
| `LC09_L2SP_142051_20221025_02_T1` | 2022-10-25 | train | 315,690 | 100.0 | 38.8 | 2.3 |
| `LC08_L2SP_142051_20230206_02_T1` | 2023-02-06 | val | 313,717 | 99.4 | 34.6 | 1.9 |
| `LC08_L2SP_142051_20230222_02_T1` | 2023-02-22 | val | 315,755 | 100.0 | 37.4 | 2.1 |
| `LC09_L2SP_142051_20230302_02_T1` | 2023-03-02 | val | 315,725 | 100.0 | 39.2 | 2.3 |
| `LC08_L2SP_142051_20230411_02_T1` | 2023-04-11 | val | 315,052 | 99.8 | 41.4 | 2.5 |
| `LC09_L2SP_142051_20230419_02_T1` | 2023-04-19 | val | 315,756 | 100.0 | 42.5 | 2.4 |
| `LC08_L2SP_142051_20230529_02_T1` | 2023-05-29 | val | 315,217 | 99.8 | 45.7 | 3.2 |
| `LC09_L2SP_142051_20230606_02_T1` | 2023-06-06 | val | 315,731 | 100.0 | 45.6 | 2.5 |
| `LC09_L2SP_142051_20230809_02_T1` | 2023-08-09 | val | 315,476 | 99.9 | 45.7 | 2.6 |
| `LC08_L2SP_142051_20230902_02_T1` | 2023-09-02 | val | 315,057 | 99.8 | 45.4 | 3.0 |
| `LC09_L2SP_142051_20240116_02_T1` | 2024-01-16 | test | 302,964 | 95.9 | 32.0 | 1.8 |
| `LC08_L2SP_142051_20240312_02_T1` | 2024-03-12 | test | 311,751 | 98.7 | 39.2 | 2.1 |
| `LC09_L2SP_142051_20240405_02_T1` | 2024-04-05 | test | 314,810 | 99.7 | 40.7 | 2.8 |
| `LC08_L2SP_142051_20240429_02_T1` | 2024-04-29 | test | 302,432 | 95.8 | 45.2 | 3.0 |
| `LC08_L2SP_142051_20240531_02_T1` | 2024-05-31 | test | 315,530 | 99.9 | 46.9 | 2.6 |
| `LC09_L2SP_142051_20240710_02_T1` | 2024-07-10 | test | 314,996 | 99.8 | 46.8 | 2.8 |
| `LC09_L2SP_142051_20240811_02_T1` | 2024-08-11 | test | 315,464 | 99.9 | 47.0 | 2.7 |
| `LC09_L2SP_142051_20240912_02_T1` | 2024-09-12 | test | 315,140 | 99.8 | 42.2 | 2.7 |
| `LC08_L2SP_142051_20240920_02_T1` | 2024-09-20 | test | 315,630 | 100.0 | 44.9 | 2.5 |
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
| rasters share CRS, transform, resolution, dimensions and extent | pass | 83 rasters; mismatched: [] |
| land cover holds only documented class codes | pass | [10, 20, 30, 40, 50, 60, 80, 90] |
| features and target are finite | pass | 0 bad values in 8,474,508 rows |
| LST is in deg C and plausible | pass | observed 25.884 to 66.545, allowed 5.0 to 75.0 |
| reflectance is in range | pass | observed 0.000 to 0.996, allowed 0.0 to 1.0 |
| spectral indices are in range | pass | observed -0.996 to 0.991, allowed -1.0 to 1.0 |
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
| combined: splits agree on both block and date | pass | 2,337,273 pixels used |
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

- **Date dominates.** Scene means span 32.0 to 53.0 °C, while the spread within a scene is only 1.8 to 3.2 °C (standard deviation).
- **The spatial pattern is stable.** Guindy National Park, the Adyar river and the lakes are consistently cool. The airport and the Perungudi area are consistently hot.
- **NDBI tracks temperature best within a scene** (r = 0.66), ahead of NDVI (r = −0.43) and NDWI (r = 0.30).
- **Two training scenes look unusual.** 3 June 2022 averages 53.0 °C, 8 °C hotter than the scene eight days earlier, although ERA5-Land air temperature rose by only 1.1 °C. 14 October 2021 has a smooth north–south gradient that land cover does not explain. Both pass the fixed QA rule, so both were kept. The first has a large effect on the results (section 6).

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
| spatial | train | 3,527,314 | 27 | 50 |
| spatial | val | 1,623,984 | 27 | 17 |
| spatial | test | 1,849,854 | 27 | 17 |
| spatial | buffer | 1,473,356 | 27 | 64 |
| temporal | train | 2,828,305 | 9 | 85 |
| temporal | val | 2,837,486 | 9 | 85 |
| temporal | test | 2,808,717 | 9 | 85 |
| combined | train | 1,178,357 | 9 | 50 |
| combined | val | 544,628 | 9 | 17 |
| combined | test | 614,288 | 9 | 17 |
| combined | unused | 6,137,235 | 27 | 85 |
<!-- /table -->

**Training sample.** 20,000 pixels per scene. In an early trial, 40,000 pixels per scene and 150 trees improved the default Random Forest's validation RMSE by only 0.008 °C. Validation and test always use every pixel.

**Tuning.** Each family first chose a feature set, then hyperparameters, by validation RMSE. LightGBM also used validation data for early stopping.

**Final model.** Once the family and settings were fixed, the chosen model was refitted on training plus validation data. For new dates this means 18 dates from 2021–2023.

**Order of decisions.** The 10-scene version was tested first, and its weak temporal result is why more dates were added. Two of the nine 2024 test dates (12 March and 11 August) had therefore been seen before. The scene rule, the split by year, the refit and the date-based intervals were all fixed before any 27-scene result was produced, and no modelling choice changed afterwards. One thing was changed after seeing results: 31 May 2024 was added to the map figures because it is the worst date.

**Baselines.** The global training mean, a linear regression, and, for the spatial design, each date's training mean.

<!-- table:selected -->
| Design | Model | Feature set | Val RMSE °C | Settings |
|---|---|---|---|---|
| spatial | Linear regression | core_season_weather | 2.53 | – |
| spatial | Random Forest | core_season | 1.74 | n_estimators=100, max_depth=None, min_samples_leaf=20, max_features=0.33 |
| spatial | LightGBM | core_season_weather | 1.73 | n_estimators=3000, learning_rate=0.02, num_leaves=63, max_depth=-1, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, best_iteration=2024 |
| temporal | Linear regression | core_season | 2.59 | – |
| temporal | Random Forest | core_season | 2.59 | n_estimators=100, max_depth=None, min_samples_leaf=20, max_features=0.75 |
| temporal | LightGBM | core_season | 2.95 | n_estimators=3000, learning_rate=0.05, num_leaves=63, max_depth=-1, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, best_iteration=25 |
| combined | Linear regression | core_season | 2.55 | – |
| combined | Random Forest | core_season | 2.70 | n_estimators=100, max_depth=None, min_samples_leaf=200, max_features=0.33 |
| combined | LightGBM | core_season | 2.95 | n_estimators=3000, learning_rate=0.02, num_leaves=63, max_depth=-1, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, best_iteration=58 |
<!-- /table -->

## 6. Results

95% intervals come from resampling whatever the design holds out: test blocks for the spatial design, test dates for the other two. **Pattern R²** removes each date's mean error before scoring, so it measures only how well hot and cool areas are placed. Bias is prediction minus reference.

### New places, known dates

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

### Known places, new dates

<!-- table:comparison_temporal -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 4.37 | 5.33 [3.74, 7.05] | -0.02 | -0.67 | 0.00 | +0.00 °C (+0%) |
| Linear regression | 2.40 | 3.01 [2.35, 3.63] | 0.68 | +0.04 | 0.40 | +1.97 °C (+45%) |
| Random Forest | 2.96 | 3.70 [2.55, 4.80] | 0.51 | +1.13 | 0.50 | +1.41 °C (+32%) |
| LightGBM | 3.10 | 3.77 [2.79, 4.81] | 0.49 | +0.76 | 0.48 | +1.26 °C (+29%) |
| **Random Forest, refitted** (final) | 2.58 | 3.29 [2.25, 4.47] | 0.61 | +0.45 | 0.52 | +1.79 °C (+41%) |
<!-- /table -->

### New places, new dates

<!-- table:comparison_combined -->
| Model | MAE °C | RMSE °C [95% CI] | R² | Bias °C | Pattern R² | MAE gain vs mean |
|---|---|---|---|---|---|---|
| Mean baseline | 4.33 | 5.24 [3.64, 6.91] | -0.03 | -0.86 | 0.00 | +0.00 °C (+0%) |
| Linear regression | 2.36 | 2.95 [2.30, 3.62] | 0.67 | -0.14 | 0.33 | +1.96 °C (+45%) |
| Random Forest | 3.08 | 3.77 [2.71, 4.77] | 0.47 | +0.89 | 0.32 | +1.25 °C (+29%) |
| LightGBM | 3.13 | 3.77 [2.80, 4.84] | 0.47 | +0.55 | 0.41 | +1.20 °C (+28%) |
| **Linear regression, refitted** (final) | 1.88 | 2.39 [1.94, 2.85] | 0.79 | -0.32 | 0.41 | +2.45 °C (+57%) |
<!-- /table -->

![Model comparison](../outputs/figures/model_comparison.png)

**The three designs are not directly comparable**, because each selected a different model. The combined design scores better than the temporal one mainly because its final model is linear, not because the task is easier.

**The temporal choice was a near coin-toss.** Random Forest beat linear regression on validation by 0.001 °C RMSE, then lost to it on test (3.70 against 3.01 °C, both before refitting). Switching to linear regression now would mean choosing a model on test data, so the reported final model stays as validation picked it. Section 8 reports a fresh test of exactly this question.

### By date (final model, designs with new dates)

<!-- table:by_scene -->
| Design | Date | MAE °C | RMSE °C | R² | Bias °C |
|---|---|---|---|---|---|
| temporal | 2024-01-16 | 2.99 | 3.22 | -2.22 | +2.94 |
| temporal | 2024-03-12 | 1.13 | 1.46 | 0.51 | +0.52 |
| temporal | 2024-04-05 | 1.84 | 2.27 | 0.33 | +1.07 |
| temporal | 2024-04-29 | 1.89 | 2.49 | 0.31 | -0.94 |
| temporal | 2024-05-31 | 6.15 | 6.50 | -5.11 | +6.12 |
| temporal | 2024-07-10 | 3.53 | 3.87 | -0.98 | -3.51 |
| temporal | 2024-08-11 | 2.02 | 2.49 | 0.17 | -1.76 |
| temporal | 2024-09-12 | 1.70 | 2.12 | 0.38 | +1.34 |
| temporal | 2024-09-20 | 1.92 | 2.34 | 0.13 | -1.71 |
| combined | 2024-01-16 | 2.23 | 2.54 | -0.98 | +2.01 |
| combined | 2024-03-12 | 1.10 | 1.42 | 0.37 | +0.30 |
| combined | 2024-04-05 | 2.17 | 2.59 | -0.06 | +1.65 |
| combined | 2024-04-29 | 1.65 | 2.25 | 0.26 | -0.65 |
| combined | 2024-05-31 | 1.33 | 1.78 | 0.41 | -0.01 |
| combined | 2024-07-10 | 1.48 | 1.96 | 0.36 | -0.74 |
| combined | 2024-08-11 | 2.22 | 2.76 | -0.12 | -1.99 |
| combined | 2024-09-12 | 1.32 | 1.72 | 0.49 | -0.06 |
| combined | 2024-09-20 | 3.36 | 3.70 | -1.73 | -3.32 |
<!-- /table -->

Errors on new dates are mostly one offset shared by the whole scene. The largest shows one way a tree model can fail. For **31 May 2024** the Random Forest predicted a mean of 53.0 °C against an actual 46.9 °C. Its closest match in sun elevation is 3 June 2022, whose mean was also 53.0 °C, so the model in effect copied that scene. Refitting without it, as a diagnostic only, moves the prediction to 46.0 °C. One unusual scene set the answer. Linear regression averages over all dates and was off by less than 0.1 °C that day in the combined design.

Negative R² values mean that the day's own average would have been a better guess than the model.

![Predicted against reference](../outputs/figures/predicted_vs_reference.png)

### By block (final model)

<!-- table:by_block -->
| Design | Test blocks | Best RMSE °C | Median RMSE °C | Worst RMSE °C |
|---|---:|---:|---:|---:|
| spatial | 16 | 0.96 | 1.53 | 2.89 |
| temporal | 83 | 2.9 | 3.25 | 3.99 |
| combined | 16 | 1.95 | 2.35 | 3.25 |
<!-- /table -->

In the spatial design one block is far worse than the rest (RMSE 2.89 °C against a median of 1.53 °C). It lies in the north-west, where the surface is much hotter than its reflectance suggests. Blocks with fewer than 500 test pixels are left out of this table.

### By land cover (final model, classes with 500+ test pixels)

<!-- table:by_land_cover -->
| Design | Class | Pixels | Reference °C | Predicted °C | MAE °C | Bias °C |
|---|---|---|---|---|---|---|
| spatial | bare | 9,913 | 43.3 | 44.0 | 1.88 | +0.67 |
| spatial | built | 1,345,959 | 43.1 | 43.0 | 1.16 | -0.11 |
| spatial | crop | 52,757 | 41.6 | 41.5 | 1.46 | -0.07 |
| spatial | grass | 53,919 | 43.4 | 43.5 | 1.60 | +0.13 |
| spatial | tree | 366,148 | 40.7 | 40.5 | 1.43 | -0.18 |
| spatial | water | 16,990 | 37.0 | 36.9 | 1.23 | -0.09 |
| spatial | wetland | 3,736 | 37.6 | 37.4 | 1.31 | -0.22 |
| temporal | bare | 24,233 | 44.6 | 45.2 | 3.16 | +0.52 |
| temporal | built | 2,021,170 | 43.5 | 44.0 | 2.56 | +0.52 |
| temporal | crop | 96,307 | 40.7 | 41.3 | 2.67 | +0.55 |
| temporal | grass | 82,087 | 43.6 | 44.0 | 2.98 | +0.35 |
| temporal | shrub | 1,367 | 41.8 | 41.8 | 2.93 | +0.00 |
| temporal | tree | 524,172 | 41.0 | 41.2 | 2.56 | +0.17 |
| temporal | water | 45,403 | 37.3 | 37.7 | 2.47 | +0.36 |
| temporal | wetland | 13,978 | 36.3 | 37.2 | 2.48 | +0.88 |
<!-- /table -->

![Land cover](../outputs/figures/land_cover_reference_vs_predicted.png)

### What the models rely on

Rise in test RMSE when a group of features is shuffled together:

<!-- table:importance_groups -->
| Design | Feature group | Rise in test RMSE °C |
|---|---|---|
| spatial | scene context (season + weather) | 5.01 |
| spatial | spectral (bands + indices) | 1.04 |
| spatial | land cover | 0.22 |
| temporal | scene context (season + weather) | 3.53 |
| temporal | spectral (bands + indices) | 0.77 |
| temporal | land cover | 0.10 |
| combined | scene context (season + weather) | 3.97 |
| combined | spectral (bands + indices) | 0.89 |
| combined | land cover | 0.04 |
<!-- /table -->

Season sets the overall level and spectral features place the hot and cool areas. With one value per scene, sun elevation and day of year also work as date labels, so their importance should not be read as a physical effect. Land cover adds little once reflectance is known.

Weather features did not help with new dates. With nine training dates they made validation RMSE worse for all three model families, so they were not selected.

### Maps

![Temporal maps](../outputs/figures/maps_temporal.png)

Predictions look sharper than the reference because they inherit detail from the 30 m optical bands. That is not extra thermal resolution.

GeoTIFFs of reference, prediction and residual (reference minus prediction) are in `outputs/maps/`, covering all nine 2024 dates for the temporal model. Only the outlined blocks in the spatial maps are truly held out; `spatial_split.tif` marks them.

## 7. Did using 27 scenes instead of 10 help?

Both versions are scored here on the same nine 2024 dates. Negative MAE change is better. Its interval comes from resampling the nine paired dates.

<!-- table:scene_counts -->
| Design | Trained on | MAE °C | RMSE °C | R² | Pattern R² | MAE change [95% CI] | Dates improved |
|---|---|---|---|---|---|---|---|
| temporal | 10 scenes (6 training dates) | 2.76 | 3.43 | 0.58 | 0.53 | – | – |
| temporal | 27 scenes (9 training dates) | 2.96 | 3.70 | 0.51 | 0.50 | +0.20 [-0.92, +1.50] | 6 of 9 |
| temporal | 27 scenes, refitted (18 training dates) | 2.58 | 3.29 | 0.61 | 0.52 | -0.19 [-1.18, +1.07] | 5 of 9 |
| combined | 10 scenes (6 training dates) | 2.90 | 3.62 | 0.51 | 0.46 | – | – |
| combined | 27 scenes (9 training dates) | 2.36 | 2.95 | 0.67 | 0.33 | -0.54 [-1.66, +0.61] | 6 of 9 |
| combined | 27 scenes, refitted (18 training dates) | 1.88 | 2.39 | 0.79 | 0.41 | -1.02 [-2.10, +0.01] | 6 of 9 |
<!-- /table -->

- **Temporal: no clear gain.** The final model is slightly better on average, but better on only five of nine dates. Before refitting, the 27-scene model was slightly worse than the 10-scene one.
- **Combined: a likely gain, not a certain one.** MAE fell by about a third, but the interval just touches zero. Part of the gain comes from switching to linear regression, not from the extra dates alone.
- **The original two dates alone would mislead.** On those, temporal MAE fell from 2.66 to 1.58 °C. On the seven added dates it rose slightly, from 2.78 to 2.86 °C.
- **The evaluation itself is the clearest improvement.** Nine test dates exposed the 31 May failure, which two dates could not.
- **New places: no real change.** MAE was 1.22 °C and is now 1.24 °C. R² rose from 0.84 to 0.89 only because the dates now span a wider temperature range. Pattern R² is 0.51 in both.

## 8. One-shot test on 2025–2026

The 2024 results hinted that linear regression handles new dates better than the Random Forest that validation had picked. 2024 data suggested the idea, so it could not also confirm it. This section tests it on dates that had not been used.

**Protocol.** Everything was fixed in `configs/future_test.yaml` and committed (a05c802) before any 2025–2026 scene was downloaded: both models, the scene rule, the metric and the decision rule. Both models were trained on the same 360,000 pixels from 2021–2023. All 17 scenes that passed the rule were used, and the test was run once.

<!-- table:future_test -->
| Model | Mean MAE per date °C | MAE °C [95% CI] | RMSE °C | R² | Bias °C | Pattern R² |
|---|---|---|---|---|---|---|
| Mean baseline | 4.13 | 4.13 [3.15, 5.24] | 5.05 | -0.02 | +0.66 | 0.00 |
| Random Forest, refitted | 2.22 | 2.22 [1.64, 2.92] | 2.96 | 0.65 | +0.90 | 0.45 |
| Linear regression, refitted | 2.15 | 2.15 [1.66, 2.78] | 2.85 | 0.68 | +0.77 | 0.41 |
<!-- /table -->

**Decision: unresolved.** Linear regression's MAE was lower by 0.07 °C per date, but the interval runs from −0.73 to +0.42 and includes zero. It was better on 7 of 17 dates. Under the pre-set rule this does not justify changing the model, so Random Forest stays.

![Error by date](../outputs/figures/future_test_by_date.png)

The observations below were made after scoring. They explain the result and are not further tests.

- **One date carries the average.** On 3 June 2025 Random Forest was 5.7 °C too hot. That date has the same sun elevation as the unusual 3 June 2022 training scene, so the failure from section 6 repeated. Over the other 16 dates, Random Forest was better by 0.20 °C on average.
- **Both models miss on similar days.** 29 July 2025 averaged 40.1 °C and 6 August 2025 averaged 46.4 °C, eight days apart. Season features are nearly identical for the two, so no model using only season can get both right.
- **On a typical date, error is under 2 °C.** Median MAE was 1.66 °C for Random Forest and 1.75 °C for linear regression. A few bad days raise the averages.
- **The missing information is most likely the state of the day**, such as recent rain or wind. That is a hypothesis, not something this test shows. Choosing a different model cannot supply it.

## 9. Limitations

1. **No independent ground truth.** Landsat LST has its own error: the product's median uncertainty for these scenes is 2.0 to 3.8 K, larger than the model's spatial MAE.
2. **Some circularity.** The LST product's emissivity is adjusted using vegetation derived from the same scene's reflectance, so predictors and target are not fully independent.
3. **Still few dates.** Even 17 test dates give wide intervals.
4. **Two of the 2024 test dates were reused** from the first version (section 5). The 2025–2026 dates were not.
5. **Clear mornings only.** Nothing here applies to cloudy days, afternoons or nights.
6. **Grid is finer than the measurement.** LST is delivered at 30 m but measured at roughly 100 m.
7. **Fixed land cover.** The 2021 map is applied to every year up to 2026, so later construction is missed.
8. **Coarse weather.** One ERA5-Land cell of about 9 km covers the city. Wind and rain were planned, but the endpoint returned no ERA5-Land values for them here.
9. **One random block assignment.** A different seed would change the spatial scores somewhat.

## 10. Next steps

- **Give the model information about the day.** Rain over the previous week and wind are the obvious candidates. The weather data tried so far had neither. This needs many more training dates than nine, so it should use all of 2021–2024.
- Predict each pixel's difference from the scene mean, and estimate the scene mean separately. This targets the date-level offset directly.
- Keep new scenes from 2027 onward for the next one-shot test. The 2025–2026 dates have now been used.
- Repeat the spatial test over several block assignments.
- Add neighbourhood averages of the optical features to match the thermal footprint.

## 11. Reproducing this

`python main.py all` rebuilds everything from public data except the section 8 test. `python main.py future` repeats that one with the frozen models. The frozen Random Forest is 44 MB and is not in Git; `python main.py freeze` recreates it after a full run and rewrites `experiments/future_test/manifest.json`, whose committed version holds the original file hashes. Every run is recorded in `experiments/runs.csv` and MLflow with its ID, time, Git commit, settings, sample counts and metrics. Commit messages were edited after the runs, which changed the commit IDs but not the code; `experiments/commit_ids.csv` matches the IDs in logs and map files to the current ones. Runs from the 10-scene version are in `experiments/runs_10_scenes.csv`, and its two temporal models are stored in `experiments/models_10_scenes/`. The optional PyTorch network and SHAP analysis from the project plan were not built.

## References

- USGS, [Landsat Collection 2 Surface Temperature](https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-temperature)
- [ESA WorldCover](https://esa-worldcover.org/)
- [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land)
- [Microsoft Planetary Computer, Landsat C2 L2](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2)
