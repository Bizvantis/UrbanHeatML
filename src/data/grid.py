"""The single target grid that every raster in the project shares."""
import math
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.features import geometry_mask
from shapely.geometry import Polygon

from src.config import ROOT


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: Affine
    height: int
    width: int

    @property
    def bounds(self):
        t = self.transform
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)

    def profile(self, dtype, nodata, count=1) -> dict:
        return dict(driver="GTiff", crs=self.crs, transform=self.transform,
                    height=self.height, width=self.width, count=count,
                    dtype=dtype, nodata=nodata, compress="deflate", tiled=True,
                    blockxsize=256, blockysize=256)

    def xy(self, rows, cols):
        """Pixel-centre coordinates."""
        t = self.transform
        return t.c + (np.asarray(cols) + 0.5) * t.a, t.f + (np.asarray(rows) + 0.5) * t.e


def write_boundary(cfg: dict) -> gpd.GeoDataFrame:
    """Save the study boundary as GeoJSON (WGS 84 lon/lat, per RFC 7946)."""
    area = cfg["study_area"]
    gdf = gpd.GeoDataFrame(
        {"name": [area["name"]],
         "note": ["Hand-drawn analysis section; not an administrative boundary"]},
        geometry=[Polygon(area["polygon_lonlat"])], crs="EPSG:4326")
    path = ROOT / area["boundary_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON")
    return gdf


def load_boundary(cfg: dict) -> gpd.GeoDataFrame:
    return gpd.read_file(ROOT / cfg["study_area"]["boundary_file"])


def make_grid(cfg: dict, boundary: gpd.GeoDataFrame | None = None) -> Grid:
    """Grid covering the boundary, snapped to the native Landsat pixel lattice.

    Snapping means Landsat bands are cropped, never resampled.
    """
    g = cfg["grid"]
    res, off = g["resolution"], g["origin_offset"]
    boundary = load_boundary(cfg) if boundary is None else boundary
    left, bottom, right, top = boundary.to_crs(g["crs"]).total_bounds
    x0 = math.floor((left - off) / res) * res + off
    x1 = math.ceil((right - off) / res) * res + off
    y0 = math.floor((bottom - off) / res) * res + off
    y1 = math.ceil((top - off) / res) * res + off
    return Grid(g["crs"], Affine(res, 0, x0, 0, -res, y1),
                round((y1 - y0) / res), round((x1 - x0) / res))


def study_mask(cfg: dict, grid: Grid) -> np.ndarray:
    """True where a pixel centre is inside the study boundary."""
    geom = load_boundary(cfg).to_crs(grid.crs).geometry
    return geometry_mask(geom, (grid.height, grid.width), grid.transform, invert=True)


def write_raster(path, array, grid: Grid, nodata, descriptions=None, tags=None):
    if array.ndim == 2:
        array = array[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **grid.profile(array.dtype, nodata, len(array))) as dst:
        dst.write(array)
        for i, d in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, d)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})


def read_raster(path) -> np.ndarray:
    """Read a raster; float nodata becomes NaN, single bands come back 2-D."""
    with rasterio.open(path) as src:
        a = src.read()
        if np.issubdtype(a.dtype, np.floating) and src.nodata is not None:
            a = np.where(a == src.nodata, np.nan, a).astype(a.dtype)
    return a[0] if len(a) == 1 else a
