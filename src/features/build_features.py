"""Turn aligned rasters into a pixel table: one row = one valid pixel in one scene."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import DATASET, METRICS, PROCESSED, RAW, SAMPLES, scene_date
from src.data.grid import make_grid, read_raster, study_mask
from src.evaluation.spatial_split import block_ids, split_raster

BANDS = ["B2", "B3", "B4", "B5", "B6"]
INDICES = ["ndvi", "ndbi", "ndwi"]
SEASON = ["sun_elevation", "doy_sin", "doy_cos"]
WEATHER = ["era5_t2m_c", "era5_dewpoint_c"]
TARGET = "lst_c"


def land_cover_features(cfg) -> list[str]:
    return [f"lc_{n}" for n in cfg["worldcover"]["classes"].values()]


def feature_sets(cfg) -> dict[str, list[str]]:
    core = BANDS + INDICES + land_cover_features(cfg)
    return {"core": core, "core_season": core + SEASON, "core_season_weather": core + SEASON + WEATHER}


def normalized_difference(a, b):
    """(a - b) / (a + b), NaN where the denominator is zero.

    Landsat surface reflectance can be slightly negative over dark targets, which
    would push the ratio outside [-1, 1], so negatives are floored at zero.
    """
    a, b = np.clip(a, 0, None), np.clip(b, 0, None)
    total = a + b
    return np.divide(a - b, total, out=np.full(np.shape(total), np.nan), where=total > 0)


def spectral_indices(sr: dict) -> dict:
    return {"ndvi": normalized_difference(sr["B5"], sr["B4"]),
            "ndbi": normalized_difference(sr["B6"], sr["B5"]),
            "ndwi": normalized_difference(sr["B3"], sr["B5"])}


def season_features(date: str) -> dict:
    angle = 2 * np.pi * pd.Timestamp(date).day_of_year / 365.25
    return {"doy_sin": np.sin(angle), "doy_cos": np.cos(angle)}


def scene_context(cfg) -> pd.DataFrame:
    """Scene-constant predictors, indexed by scene ID."""
    inv = pd.read_csv(RAW / "scene_inventory.csv").set_index("scene_id")
    ctx = pd.read_csv(RAW / "era5_land" / "scene_weather.csv").set_index("scene_id")[WEATHER]
    ctx["sun_elevation"] = inv["sun_elevation"]
    for sid in ctx.index:
        for k, v in season_features(scene_date(sid)).items():
            ctx.loc[sid, k] = v
    return ctx


def scene_frame(cfg, scene_id, context=None) -> pd.DataFrame:
    """All valid pixels of one scene, with every candidate feature and the target."""
    context = scene_context(cfg) if context is None else context
    grid = make_grid(cfg)
    folder = PROCESSED / scene_id
    rows, cols = np.nonzero(read_raster(folder / "cloud_quality_mask.tif") == 1)
    x, y = grid.xy(rows, cols)
    sr = dict(zip(BANDS, read_raster(folder / "surface_reflectance_bands.tif")[:, rows, cols].astype("float64")))
    lc = read_raster(PROCESSED / "land_cover_fractions.tif")[:, rows, cols]
    cols_out = {"row": rows.astype("int16"), "col": cols.astype("int16"), "x": x, "y": y,
                "land_cover": read_raster(PROCESSED / "land_cover_aligned.tif")[rows, cols],
                TARGET: read_raster(folder / "surface_temperature_celsius.tif")[rows, cols]}
    cols_out |= sr | spectral_indices(sr) | dict(zip(land_cover_features(cfg), lc))
    df = pd.DataFrame(cols_out)
    for name, value in context.loc[scene_id].items():
        df[name] = np.float32(value)
    floats = [c for c in df.select_dtypes("float64") if c not in ("x", "y")]
    df[floats] = df[floats].astype("float32")
    df.insert(0, "scene_id", scene_id)
    df.insert(1, "date", scene_date(scene_id))
    return df


def run(cfg, model_cfg) -> None:
    grid = make_grid(cfg)
    inside = study_mask(cfg, grid)
    sp = model_cfg["splits"]["spatial"]
    blocks = block_ids(grid, inside, sp["block_size_m"])
    splits = split_raster(blocks, inside, sp, grid.transform.a)
    context = scene_context(cfg)
    period = {s["id"]: s["period"] for s in cfg["landsat"]["scenes"]}

    labels = pd.CategoricalDtype(["train", "val", "test", "buffer", "unused"])
    required = [TARGET, *feature_sets(cfg)["core_season_weather"]]
    key_cols = ["scene_id", "block_id", "split_spatial", "split_temporal", "split_combined", "row"]
    keys, samples, writer, n = [], [], None, 0
    # One scene at a time, so memory use does not grow with the number of scenes.
    for sid, p in period.items():
        df = scene_frame(cfg, sid, context)
        n += len(df)
        df.insert(2, "block_id", blocks[df["row"], df["col"]].astype("int16"))
        df.insert(3, "split_spatial", pd.Categorical(splits[df["row"], df["col"]], dtype=labels))
        df.insert(4, "split_temporal", pd.Categorical([p] * len(df), dtype=labels))
        # Combined holdout: a pixel counts only if its block *and* its date agree.
        same = (df["split_spatial"] == p).to_numpy()
        df.insert(5, "split_combined", pd.Categorical(np.where(same, p, "unused"), dtype=labels))
        df = df.dropna(subset=required).reset_index(drop=True)
        df["scene_id"] = pd.Categorical(df["scene_id"], categories=list(period))
        df["date"] = pd.Categorical(df["date"], categories=[scene_date(x) for x in period])
        table = pa.Table.from_pandas(df, preserve_index=False)
        writer = writer or pq.ParquetWriter(DATASET, table.schema)
        writer.write_table(table)
        keys.append(df[key_cols])
        samples.append(df.sample(200, random_state=0))
    writer.close()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    pd.concat(samples).to_csv(SAMPLES / "pixel_samples.csv", index=False, float_format="%.5f")

    df = pd.concat(keys, ignore_index=True)
    counts = pd.concat({d: df.groupby(f"split_{d}", observed=True).agg(
        pixels=("row", "size"), scenes=("scene_id", "nunique"), blocks=("block_id", "nunique"))
        for d in ("spatial", "temporal", "combined")}, names=["design", "split"]).reset_index()
    counts.to_csv(METRICS / "split_counts.csv", index=False)
    print(f"{n:,} valid pixels, {n - len(df):,} dropped for undefined features, {len(df):,} rows written")
    print(counts.to_string(index=False))
