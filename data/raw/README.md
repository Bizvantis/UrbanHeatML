# Raw data

Rasters here are not committed. Rebuild them with `python main.py download` (about 100 MB, no account needed).

| Source | What is stored | Licence |
|---|---|---|
| Landsat 8/9 Collection 2 Level-2 (USGS), via the Microsoft Planetary Computer STAC API | `landsat/<scene_id>/*.tif`: study-area window of 5 reflectance bands, surface temperature, its uncertainty, and 2 QA bands, as unmodified digital numbers | Public domain; credit USGS |
| ESA WorldCover 2021 v200 | `worldcover/worldcover_2021_10m.tif`: study-area window at native 10 m | CC BY 4.0 |
| ERA5-Land, via the Open-Meteo archive API | `era5_land/scene_weather.csv`: air temperature and dew point at overpass, one grid cell | CC BY 4.0 |

`scene_inventory.csv` lists every scene ID, acquisition time, cloud cover, sun angle and catalogue link. `grid.json` records the shared grid.

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
Contains modified Copernicus Climate Change Service information. Weather data by Open-Meteo.com.
