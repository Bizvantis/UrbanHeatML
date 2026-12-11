"""Scale, quality-mask, clip and align the raw rasters to the common grid."""
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

from src.config import METRICS, PROCESSED, RAW, scene_date
from src.data.grid import make_grid, read_raster, study_mask, write_raster

F32_NODATA = -9999.0
OUTSIDE = 255  # value used in byte masks for pixels outside the study boundary


def kelvin_to_celsius(k):
    return k - 273.15


def scale_surface_temperature(dn, spec):
    """ST DN -> deg C; DNs outside the documented valid range become NaN."""
    lo, hi = spec["valid_dn"]
    ok = (dn >= lo) & (dn <= hi)
    return np.where(ok, kelvin_to_celsius(dn.astype("float64") * spec["scale"] + spec["offset"]), np.nan)


def scale_reflectance(dn, spec):
    lo, hi = spec["valid_dn"]
    ok = (dn >= lo) & (dn <= hi)
    return np.where(ok, dn.astype("float64") * spec["scale"] + spec["offset"], np.nan)


def bit_set(arr, bit: int):
    return (arr.astype("uint32") >> bit) & 1 == 1


def qa_reject(qa_pixel, qa_radsat, quality) -> dict[str, np.ndarray]:
    """One boolean layer per rejection reason (layers may overlap)."""
    out = {name: bit_set(qa_pixel, b) for name, b in quality["qa_pixel_reject_bits"].items()}
    out["saturated"] = np.any([bit_set(qa_radsat, b) for b in quality["qa_radsat_reject_bits"]], axis=0)
    return out


def process_scene(cfg, scene_id, grid, inside) -> dict:
    ls = cfg["landsat"]
    raw = RAW / "landsat" / scene_id
    out = PROCESSED / scene_id

    def dn(asset):
        with rasterio.open(raw / f"{asset}.tif") as src:
            if (src.transform, src.height, src.width) != (grid.transform, grid.height, grid.width):
                raise ValueError(f"{scene_id}/{asset} is not on the project grid; re-download with --force")
            return src.read(1)

    lst = scale_surface_temperature(dn(ls["st_asset"]), ls["scaling"]["surface_temperature"])
    sr = np.stack([scale_reflectance(dn(a), ls["scaling"]["reflectance"]) for a in ls["reflectance_assets"]])
    unc_spec = ls["scaling"]["st_uncertainty"]
    unc_dn = dn(ls["st_uncertainty_asset"])
    unc = np.where(unc_dn == unc_spec["nodata"], np.nan, unc_dn * unc_spec["scale"])

    reject = qa_reject(dn("qa_pixel"), dn("qa_radsat"), ls["quality"])
    reject["invalid_surface_temperature"] = np.isnan(lst)
    reject["invalid_reflectance"] = np.isnan(sr).any(axis=0)
    reject["high_st_uncertainty"] = ~(unc <= ls["quality"]["max_st_uncertainty_k"])
    valid = inside & ~np.any(list(reject.values()), axis=0)

    tags = dict(scene_id=scene_id, date=scene_date(scene_id), source="USGS Landsat Collection 2 Level-2")
    write_raster(out / "surface_temperature_celsius.tif",
                 np.where(valid, lst, F32_NODATA).astype("float32"), grid, F32_NODATA,
                 ["LST_degC"], {**tags, "units": "degC"})
    write_raster(out / "surface_reflectance_bands.tif",
                 np.where(valid, sr, F32_NODATA).astype("float32"), grid, F32_NODATA,
                 [f"{b}_{a}" for a, b in ls["reflectance_assets"].items()],
                 {**tags, "units": "surface reflectance"})
    mask = np.where(inside, valid.astype("uint8"), OUTSIDE).astype("uint8")
    write_raster(out / "cloud_quality_mask.tif", mask, grid, OUTSIDE, ["1=valid 0=rejected"], tags)

    n = int(inside.sum())
    row = dict(scene_id=scene_id, date=scene_date(scene_id), study_pixels=n, valid_pixels=int(valid.sum()),
               valid_fraction=valid.sum() / n, median_st_uncertainty_k=float(np.nanmedian(unc[valid])))
    row |= {f"rejected_{k}": int((v & inside).sum()) for k, v in reject.items()}
    return row


def process_land_cover(cfg, grid):
    """Aggregate 10 m classes to the 30 m grid.

    Fractions average a 0/1 indicator per class, so class IDs are never
    interpolated; the categorical layer uses the majority (mode) class.
    """
    classes = cfg["worldcover"]["classes"]
    with rasterio.open(RAW / "worldcover" / "worldcover_2021_10m.tif") as src:
        lc, st, sc = src.read(1), src.transform, src.crs
    dst = dict(dst_transform=grid.transform, dst_crs=grid.crs)
    shape = (grid.height, grid.width)

    unknown = set(np.unique(lc)) - set(classes) - {0}
    if unknown:
        raise ValueError(f"WorldCover classes missing from config: {unknown}")
    fractions = []
    for code in classes:
        out = np.zeros(shape, "float32")
        reproject((lc == code).astype("float32"), out, src_transform=st, src_crs=sc,
                  resampling=Resampling.average, **dst)
        fractions.append(out)
    majority = np.zeros(shape, "uint8")
    reproject(lc, majority, src_transform=st, src_crs=sc, src_nodata=0, dst_nodata=0,
              resampling=Resampling.mode, **dst)
    tags = dict(source="ESA WorldCover 10 m 2021 v200 (CC BY 4.0)")
    write_raster(PROCESSED / "land_cover_aligned.tif", majority, grid, 0, ["majority_class"], tags)
    write_raster(PROCESSED / "land_cover_fractions.tif", np.stack(fractions), grid, F32_NODATA,
                 [f"lc_{n}" for n in classes.values()], tags)


def run(cfg) -> pd.DataFrame:
    grid = make_grid(cfg)
    inside = study_mask(cfg, grid)
    process_land_cover(cfg, grid)
    qa = pd.DataFrame([process_scene(cfg, s["id"], grid, inside) for s in cfg["landsat"]["scenes"]])
    METRICS.mkdir(parents=True, exist_ok=True)
    qa.to_csv(METRICS / "scene_quality.csv", index=False)
    print(qa.drop(columns="scene_id").to_string(index=False))
    if read_raster(PROCESSED / "land_cover_aligned.tif")[inside].min() == 0:
        raise ValueError("WorldCover has nodata inside the study boundary")
    return qa
