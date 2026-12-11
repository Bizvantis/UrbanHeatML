"""Automated data checks. Any failure stops the pipeline."""
import json

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

from src.config import DATASET, METRICS, PROCESSED
from src.data.grid import make_grid, read_raster
from src.evaluation.temporal_split import check_chronology, scenes_by_period
from src.features.build_features import BANDS, INDICES, TARGET, feature_sets


class Checks:
    def __init__(self):
        self.results = []

    def add(self, name, ok, detail=""):
        self.results.append(dict(check=name, passed=bool(ok), detail=str(detail)))


def check_rasters(c: Checks, cfg, grid):
    want = (rasterio.crs.CRS.from_string(grid.crs), grid.transform, grid.height, grid.width)
    names = ["surface_temperature_celsius.tif", "surface_reflectance_bands.tif", "cloud_quality_mask.tif"]
    paths = [PROCESSED / s["id"] / n for s in cfg["landsat"]["scenes"] for n in names]
    paths += [PROCESSED / "land_cover_aligned.tif", PROCESSED / "land_cover_fractions.tif"]
    bad = []
    for p in paths:
        with rasterio.open(p) as src:
            if (src.crs, src.transform, src.height, src.width) != want:
                bad.append(p.name)
    c.add("rasters share CRS, transform, resolution, dimensions and extent", not bad, f"{len(paths)} rasters; mismatched: {bad}")
    known = set(cfg["worldcover"]["classes"]) | {0}
    found = set(np.unique(read_raster(PROCESSED / "land_cover_aligned.tif")).tolist())
    c.add("land cover holds only documented class codes", found <= known, sorted(found))


def check_table(c: Checks, cfg, df):
    feats = feature_sets(cfg)["core_season_weather"]
    bad = sum(int((~np.isfinite(df[f].to_numpy())).sum()) for f in (*feats, TARGET))
    c.add("features and target are finite", bad == 0, f"{bad} bad values in {len(df):,} rows")
    r = cfg["plausible_ranges"]
    for label, cols, (lo, hi) in (("LST is in deg C and plausible", [TARGET], r["lst_c"]),
                                  ("reflectance is in range", BANDS, r["reflectance"]),
                                  ("spectral indices are in range", INDICES, r["index"])):
        mn, mx = float(df[cols].min().min()), float(df[cols].max().max())
        c.add(label, lo <= mn and mx <= hi, f"observed {mn:.3f} to {mx:.3f}, allowed {lo} to {hi}")
    lc = df[[f for f in feats if f.startswith("lc_")]].sum(axis=1)
    c.add("land-cover fractions sum to 1", np.allclose(lc, 1, atol=1e-3), f"{lc.min():.4f} to {lc.max():.4f}")
    dup = int(df.duplicated(["scene_id", "row", "col"]).sum())
    c.add("no duplicate pixel-scene samples", dup == 0, f"{dup} duplicates")


def check_alignment(c: Checks, df, n=200):
    """Re-read the target and a band by map coordinate, independently of row/col."""
    worst = 0.0
    for sid, g in df.groupby("scene_id", observed=True):
        s = g.sample(n, random_state=1)
        xy = list(zip(s["x"], s["y"]))
        for file, col, band in (("surface_temperature_celsius.tif", TARGET, 1), ("surface_reflectance_bands.tif", "B5", 4)):
            with rasterio.open(PROCESSED / sid / file) as src:
                got = np.array([v[0] for v in src.sample(xy, indexes=band)])
            worst = max(worst, float(np.abs(got - s[col].to_numpy()).max()))
    c.add("features and target match the rasters at their coordinates", worst < 1e-4, f"largest difference {worst:.2e}")


def check_leakage(c: Checks, cfg, df, buffer_m):
    blocks = df.groupby("split_spatial", observed=True)["block_id"].unique()
    xy = {s: g[["x", "y"]].drop_duplicates().to_numpy() for s, g in df.groupby("split_spatial", observed=True)}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = set(blocks[a]) & set(blocks[b])
        c.add(f"spatial: {a} and {b} share no blocks", not shared, f"{len(shared)} shared")
        gap = float(cKDTree(xy[b]).query(xy[a], k=1)[0].min())
        c.add(f"spatial: {a} pixels are more than {buffer_m} m from {b}", gap > buffer_m, f"nearest {gap:.0f} m")
    per_scene = df.groupby("scene_id", observed=True)["split_temporal"].nunique().max()
    c.add("temporal: every scene is in exactly one split", per_scene == 1, f"max splits per scene {per_scene}")
    try:
        check_chronology(scenes_by_period(cfg))
        c.add("temporal: train, val and test dates are strictly ordered", True)
    except ValueError as e:
        c.add("temporal: train, val and test dates are strictly ordered", False, e)
    used = df[df["split_combined"] != "unused"]
    ok = (used["split_combined"].astype(str) == used["split_spatial"].astype(str)).all() and \
         (used["split_combined"].astype(str) == used["split_temporal"].astype(str)).all()
    c.add("combined: splits agree on both block and date", ok, f"{len(used):,} pixels used")


def run(cfg, model_cfg) -> pd.DataFrame:
    df = pd.read_parquet(DATASET)
    c = Checks()
    check_rasters(c, cfg, make_grid(cfg))
    check_table(c, cfg, df)
    check_alignment(c, df)
    check_leakage(c, cfg, df, model_cfg["splits"]["spatial"]["buffer_m"])
    (METRICS / "data_validation.json").write_text(json.dumps(c.results, indent=2))
    for r in c.results:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['check']}  ({r['detail']})")
    failed = [r["check"] for r in c.results if not r["passed"]]
    if failed:
        raise RuntimeError(f"data validation failed: {failed}")
    return pd.DataFrame(c.results)
