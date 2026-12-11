"""Acquire Landsat, WorldCover and ERA5-Land inputs from public endpoints.

Only the study-area window of each cloud-optimised GeoTIFF is transferred. The
files in data/raw are unmodified digital numbers on the native pixel lattice.
No account is required.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import rasterio
import requests
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from src.config import METRICS, RAW, scene_date
from src.data.grid import Grid, make_grid, study_mask, write_boundary

GDAL_HTTP = dict(GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=2,
                 GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")
TIMEOUT = 60


def _token(cfg) -> str:
    r = requests.get(cfg["landsat"]["token_url"], timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["token"]


def _search(cfg, **body) -> list[dict]:
    body = {"collections": [cfg["landsat"]["collection"]], "limit": 250, **body}
    r = requests.post(cfg["landsat"]["stac_search"], json=body, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["features"]


def _read_window(href: str, grid: Grid):
    """Read exactly the target grid from a remote Landsat band, without resampling."""
    with rasterio.Env(**GDAL_HTTP), rasterio.open(href) as src:
        if src.crs != rasterio.crs.CRS.from_string(grid.crs):
            raise ValueError(f"unexpected CRS {src.crs}")
        w = from_bounds(*grid.bounds, src.transform)
        col, row = round(w.col_off), round(w.row_off)
        if abs(w.col_off - col) > 1e-6 or abs(w.row_off - row) > 1e-6:
            raise ValueError("scene is not on the expected pixel lattice")
        win = Window(col, row, grid.width, grid.height)
        data = src.read(1, window=win, boundless=True, fill_value=src.nodata or 0)
        return data, src.nodata


def screen_scenes(cfg, out_path=METRICS / "scene_screening.csv") -> pd.DataFrame:
    """Measure the clear fraction *inside the study area* for all candidates."""
    ls, s = cfg["landsat"], cfg["landsat"]["screening"]
    grid = make_grid(cfg)
    inside = study_mask(cfg, grid)
    bbox = list(transform_bounds(grid.crs, "EPSG:4326", *grid.bounds))
    items = _search(cfg, bbox=bbox, datetime=s["datetime"], query={
        "eo:cloud_cover": {"lt": s["max_scene_cloud_cover"]},
        "platform": {"in": ["landsat-8", "landsat-9"]},
        "landsat:collection_category": {"eq": s["tier"]}})
    token = _token(cfg)
    bits = sum(1 << b for b in ls["quality"]["qa_pixel_reject_bits"].values())
    selected = {x["id"] for x in ls["scenes"]}

    def one(item):
        qa, _ = _read_window(item["assets"]["qa_pixel"]["href"] + "?" + token, grid)
        clear = float(((qa & bits) == 0)[inside].mean())
        return dict(scene_id=item["id"], date=scene_date(item["id"]),
                    scene_cloud_cover=item["properties"]["eo:cloud_cover"],
                    study_area_clear_fraction=round(clear, 4),
                    passes_rule=clear >= s["min_clear_fraction"],
                    selected=item["id"] in selected)

    with ThreadPoolExecutor(8) as pool:
        out = pd.DataFrame(pool.map(one, items)).sort_values("date")
    METRICS.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def download_landsat(cfg, force=False, inventory=RAW / "scene_inventory.csv") -> pd.DataFrame:
    ls = cfg["landsat"]
    grid = make_grid(cfg)
    periods = {s["id"]: s["period"] for s in ls["scenes"]}
    assets = [*ls["reflectance_assets"], ls["st_asset"], ls["st_uncertainty_asset"], *ls["qa_assets"]]
    items = {i["id"]: i for i in _search(cfg, ids=list(periods))}
    missing = set(periods) - set(items)
    if missing:
        raise RuntimeError(f"scenes not found in catalogue: {sorted(missing)}")
    token = _token(cfg)

    def fetch(job):
        sid, asset = job
        path = RAW / "landsat" / sid / f"{asset}.tif"
        if path.exists() and not force:
            return
        data, nodata = _read_window(items[sid]["assets"][asset]["href"] + "?" + token, grid)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with rasterio.open(tmp, "w", **grid.profile(data.dtype, nodata)) as dst:
            dst.write(data, 1)
            dst.update_tags(scene_id=sid, asset=asset, units="raw DN")
        tmp.replace(path)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [(s, a) for s in periods for a in assets]))

    rows = []
    for sid, period in periods.items():
        p = items[sid]["properties"]
        rows.append(dict(
            scene_id=sid, date=scene_date(sid), datetime_utc=p["datetime"],
            platform=p["platform"], period=period,
            wrs_path=p["landsat:wrs_path"], wrs_row=p["landsat:wrs_row"],
            scene_cloud_cover=p["eo:cloud_cover"],
            sun_elevation=p["view:sun_elevation"], sun_azimuth=p["view:sun_azimuth"],
            source=f"{ls['stac_search'].removesuffix('/search')}/collections/{ls['collection']}/items/{sid}"))
    inv = pd.DataFrame(rows).sort_values("date")
    inv.to_csv(inventory, index=False)
    return inv


def download_worldcover(cfg, force=False):
    path = RAW / "worldcover" / "worldcover_2021_10m.tif"
    if path.exists() and not force:
        return path
    grid = make_grid(cfg)
    left, bottom, right, top = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    pad = 0.002
    with rasterio.Env(**GDAL_HTTP), rasterio.open("/vsicurl/" + cfg["worldcover"]["url"]) as src:
        w = from_bounds(left - pad, bottom - pad, right + pad, top + pad,
                        src.transform).round_offsets().round_lengths()
        data = src.read(1, window=w)
        prof = dict(driver="GTiff", crs=src.crs, transform=src.window_transform(w),
                    height=data.shape[0], width=data.shape[1], count=1,
                    dtype=data.dtype, nodata=src.nodata, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(data, 1)
    return path


def download_weather(cfg, force=False) -> pd.DataFrame:
    """One ERA5-Land grid cell per scene: regional context, not street-level weather."""
    path = RAW / "era5_land" / "scene_weather.csv"
    if path.exists() and not force:
        cached = pd.read_csv(path)
        if set(cached["scene_id"]) == {s["id"] for s in cfg["landsat"]["scenes"]}:
            return cached
    w = cfg["weather"]
    rows = []
    for s in cfg["landsat"]["scenes"]:
        t = pd.Timestamp(scene_date(s["id"])) + pd.Timedelta(hours=w["overpass_hour_utc"])
        day = f"{t:%Y-%m-%d}"
        r = requests.get(w["url"], timeout=TIMEOUT, params=dict(
            latitude=w["latitude"], longitude=w["longitude"], models=w["model"],
            start_date=day, end_date=day, timezone="GMT",
            hourly="temperature_2m,dew_point_2m"))
        r.raise_for_status()
        js = r.json()
        h = pd.DataFrame(js["hourly"])
        now = h.loc[pd.to_datetime(h["time"]) == t].iloc[0]
        rows.append(dict(
            scene_id=s["id"], era5_time_utc=t.isoformat(),
            cell_latitude=js["latitude"], cell_longitude=js["longitude"],
            era5_t2m_c=now["temperature_2m"], era5_dewpoint_c=now["dew_point_2m"]))
    out = pd.DataFrame(rows)
    if out.isna().any().any():
        raise RuntimeError("ERA5-Land returned missing values")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def run(cfg, force=False):
    write_boundary(cfg)
    grid = make_grid(cfg)
    print(f"grid: {grid.height} x {grid.width} px, {grid.crs}, bounds {grid.bounds}")
    inv = download_landsat(cfg, force)
    download_worldcover(cfg, force)
    download_weather(cfg, force)
    meta = dict(grid=dict(crs=grid.crs, transform=list(grid.transform)[:6],
                          height=grid.height, width=grid.width, bounds=grid.bounds))
    (RAW / "grid.json").write_text(json.dumps(meta, indent=2))
    print(inv[["scene_id", "period", "scene_cloud_cover", "sun_elevation"]].to_string(index=False))
