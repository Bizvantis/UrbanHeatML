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
<!-- /table -->

All overpasses are near 04:58 UTC (10:28 local time), so every result describes mid-morning conditions.

## 2. Preprocessing

- **Scaling.** Temperature: `K = DN × 0.00341802 + 149.0`, then minus 273.15. Reflectance: `DN × 0.0000275 − 0.2`. Values outside the documented valid DN ranges are discarded.
- **Masking.** Fill, dilated cloud, cirrus, cloud, cloud shadow and snow flags; saturation in any band used; and temperature uncertainty above 8 K. The last is a safety net and removed nothing.
- **Grid.** 30 m, EPSG:32644, 740 × 496 pixels, snapped to the Landsat pixel lattice. Landsat bands are cropped and never resampled.
- **Land cover.** Each 10 m class is averaged into an area fraction per 30 m pixel. Class codes are never interpolated. The majority class is used only to group results.

18 automated checks run before training, and the pipeline stops if any fail:

<!-- table:validation -->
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
<!-- /table -->

**Training sample.** 20,000 pixels per scene. Doubling this in a trial changed Random Forest validation RMSE by less than 0.01 °C. Validation and test always use every pixel.

**Tuning.** Each family first chose a feature set, then hyperparameters, by validation RMSE. LightGBM also used validation data for early stopping. Test data was scored only after selection, and no modelling choice was changed afterwards. The only later edits were to figure layout, the web base map and a renamed LightGBM argument.

**Baselines.** The global training mean, a linear regression, and, for the spatial design, each date's training mean.

<!-- table:selected -->
<!-- /table -->

## 6. Results

RMSE intervals come from resampling whole test blocks 2,000 times. **Pattern R²** removes each date's mean error before scoring, so it measures only how well hot and cool areas are placed. Bias is prediction minus reference.

### New places, known dates

<!-- table:comparison_spatial -->
<!-- /table -->

### Known places, new dates

<!-- table:comparison_temporal -->
<!-- /table -->

### New places, new dates

<!-- table:comparison_combined -->
<!-- /table -->

![Model comparison](../outputs/figures/model_comparison.png)

**The intervals do not cover date-to-date variation.** With two test dates, the temporal and combined figures are closer to two case studies than to a general error rate. LightGBM's lead over the other models there should be read the same way.

### By date (selected model)

<!-- table:by_scene -->
<!-- /table -->

August 2024 drives the temporal error. Its mean of 47.0 °C is above every training date (highest: 44.8 °C). Tree models average the training values they have seen, so they cannot extrapolate beyond them, and six training dates are too few to learn how date affects temperature. The negative R² values mean that the day's own average would have been a better guess.

![Predicted against reference](../outputs/figures/predicted_vs_reference.png)

### By block (selected model)

<!-- table:by_block -->
<!-- /table -->

In the spatial design one block is far worse than the rest (RMSE 3.05 °C against a median of 1.48 °C). It lies in the north-west, where the surface is much hotter than its reflectance suggests.

### By land cover (selected model, classes with 500+ test pixels)

<!-- table:by_land_cover -->
<!-- /table -->

![Land cover](../outputs/figures/land_cover_reference_vs_predicted.png)

### What the model relies on

Rise in test RMSE when a group of features is shuffled together:

<!-- table:importance_groups -->
<!-- /table -->

Season and weather set the overall level, mostly through sun elevation. Spectral features place the hot and cool areas. With one value per scene, sun elevation also works as a date label, so its importance should not be read as a physical effect. Land cover adds little once reflectance is known, and slightly hurts on new dates.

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
